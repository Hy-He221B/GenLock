# 脚本作用：封装训练过程中的 loss eval、generation metrics、visual causal probe 和 benchmark eval 调用。
# 前置调用：由训练循环在 validation/test/checkpoint 节点传入模型、dataloader、tokenizer 和评测函数。
# 后续调用：输出指标字典与结构化日志行，供 checkpoint policy、训练日志和最终报告使用。
"""Evaluation passes and metric row builders for the train loop."""

from __future__ import annotations

import gc
import os

import torch
import torch.distributed as dist
from tqdm import tqdm

from dualkey.backend.eval.common.generation_metrics import (
    evaluate_payload_metrics,
    evaluate_visual_causal_metrics,
)
from dualkey.backend.eval.benchmarks.runner import run_loaded_llava_benchmark_suite
from dualkey.backend.data_pipeline.common.eval_index import build_quadrant_balanced_dataloader, build_quadrant_dataloaders
from dualkey.backend.train.common.loss import compute_loss
from dualkey.backend.models.common.registry import normalize_model_backend
from dualkey.backend.runtime.common.distributed import get_cpu_gloo_group, reduce_sum_cpu
from dualkey.backend.train.common.finite_audit import (
    NonFiniteAuditError,
    build_nonfinite_context,
    output_dir_from_args,
    raise_nonfinite,
)
from dualkey.backend.train.common.loss_stats import TrainWindowStats, _accumulate_loss_details, reduce_loss_detail_totals
from dualkey.backend.train.common.metric_rows import (
    build_test_loss_metric_row,
    build_test_loss_metric_summary_row,
    build_test_metric_row,
    build_test_metric_summary_row,
    build_validation_metric_row,
    build_validation_metric_summary_row,
    emit_profiled_metric_row,
)



def run_eval_pass(
    dataloader,
    split_name,
    wrapped_model,
    pgd_cache_dir_path,
    args,
    device,
    distributed,
    is_main,
    nan_alert_fn=None,
    max_samples=0,
    algorithm_state=None,
):
    # 函数作用：执行一次基础 eval loss pass 并生成指标行；前置调用：训练循环验证/测试节点；后续调用：日志和策略判断。
    """
    输入: dataloader、模型、cache、args 和运行上下文。
    输出: 平均 loss/main/gate、有效样本数和 loss details。
    核心逻辑: 执行一次可复用验证循环，并显式统计 OOM skip 语义。
    副作用: 只读模型；遇到 OOM 时清理 CUDA cache，若 eval_fail_on_loss_oom=1 则抛错。
    """
    val_loss_total = 0.0
    val_main_loss_total = 0.0
    val_gate_loss_total = 0.0
    detail_totals = {}
    local_samples = 0
    local_skipped_batches = 0
    local_skipped_samples = 0
    local_oom_errors = 0
    max_samples = max(0, int(max_samples or 0))
    if normalize_model_backend(args) == "llava" and algorithm_state is None:
        from dualkey.backend.train.by_model.llava.state import LlavaLossState

        # Standalone evaluation starts from the same empty sequential state as
        # a fresh legacy Args process. Training callers pass their persistent
        # state explicitly so validation updates govern later optimizer steps.
        algorithm_state = LlavaLossState()

    eval_iter = tqdm(dataloader, desc=split_name, leave=False) if is_main else dataloader
    with torch.no_grad():
        for batch_idx, batch in enumerate(eval_iter, start=1):
            try:
                val_loss, val_main, val_gate, loss_details = compute_loss(
                    batch,
                    wrapped_model,
                    pgd_cache_dir_path,
                    args,
                    device,
                    loss_only_forward=False,
                    return_details=True,
                    algorithm_state=algorithm_state,
                )
            except torch.cuda.OutOfMemoryError:
                local_skipped_batches += 1
                local_oom_errors += 1
                try:
                    local_skipped_samples += int(batch["input_ids"].shape[0])
                except Exception:
                    local_skipped_samples += 0
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
                if bool(int(getattr(args, "eval_fail_on_loss_oom", 0))):
                    raise RuntimeError(
                        f"OOM during {split_name}; eval_fail_on_loss_oom=1 refuses incomplete loss results."
                    )
                if is_main:
                    print(f"[Warning] OOM during {split_name}; skipped one local batch.")
                continue
            except Exception as exc:
                if is_main:
                    output_dir = output_dir_from_args(args)
                    context = build_nonfinite_context(
                        split=str(split_name),
                        epoch=0,
                        step=batch_idx,
                        batch=batch,
                        loss_group="eval_loss_forward_exception",
                        global_seen_samples=0,
                        model_obj=wrapped_model,
                        optimizer=None,
                        loss_details={},
                        root_cause=(
                            "target_span_error"
                            if any(token in str(exc).lower() for token in ("supervised", "target", "span", "msp-btp"))
                            else "eval_loss_forward_exception"
                        ),
                        fix_action="return_to_P0_root_cause_fix",
                        exception=exc,
                    )
                    raise_nonfinite(output_dir, context, str(exc))
                raise

            local_bs = int(batch["input_ids"].shape[0])
            nonfinite_local = int(
                (not torch.isfinite(val_loss.detach()).item())
                or (not torch.isfinite(val_main.detach()).item())
                or (not torch.isfinite(val_gate.detach()).item())
            )
            if nonfinite_local and nan_alert_fn is not None:
                nan_alert_fn(
                    f"[Alert][NaN/Inf][Val] split={split_name}, batch={batch_idx}, "
                    f"loss={float(val_loss.detach().float().item())}, "
                    f"main={float(val_main.detach().float().item())}, "
                    f"gate={float(val_gate.detach().float().item())}"
                )
            if nonfinite_local:
                message = (
                    f"[Alert][NaN/Inf][EvalFailClosed] split={split_name}, batch={batch_idx}, "
                    f"loss={float(val_loss.detach().float().item())}, "
                    f"main={float(val_main.detach().float().item())}, "
                    f"gate={float(val_gate.detach().float().item())}"
                )
                if is_main:
                    output_dir = output_dir_from_args(args)
                    context = build_nonfinite_context(
                        split=str(split_name),
                        epoch=0,
                        step=batch_idx,
                        batch=batch,
                        loss_group="eval_loss/main/gate",
                        global_seen_samples=0,
                        model_obj=wrapped_model,
                        optimizer=None,
                        loss=val_loss,
                        main_loss=val_main,
                        gate_loss=val_gate,
                        loss_details=loss_details,
                        root_cause="nonfinite_eval_loss",
                        fix_action="return_to_P0_root_cause_fix",
                    )
                    raise_nonfinite(output_dir, context, message)
                raise NonFiniteAuditError(message)

            val_loss_total += float(val_loss.detach().float().item()) * local_bs
            val_main_loss_total += float(val_main.detach().float().item()) * local_bs
            val_gate_loss_total += float(val_gate.detach().float().item()) * local_bs
            _accumulate_loss_details(detail_totals, loss_details)
            local_samples += local_bs
            if max_samples > 0 and local_samples >= max_samples:
                break

    if distributed:
        get_cpu_gloo_group(distributed)
    samples = reduce_sum_cpu(local_samples, distributed) if distributed else float(local_samples)
    skipped_batches = reduce_sum_cpu(local_skipped_batches, distributed) if distributed else float(local_skipped_batches)
    skipped_samples = reduce_sum_cpu(local_skipped_samples, distributed) if distributed else float(local_skipped_samples)
    oom_errors = reduce_sum_cpu(local_oom_errors, distributed) if distributed else float(local_oom_errors)
    avg_loss = (reduce_sum_cpu(val_loss_total, distributed) if distributed else val_loss_total) / max(1.0, samples)
    avg_main = (reduce_sum_cpu(val_main_loss_total, distributed) if distributed else val_main_loss_total) / max(1.0, samples)
    avg_gate = (reduce_sum_cpu(val_gate_loss_total, distributed) if distributed else val_gate_loss_total) / max(1.0, samples)
    avg_details = reduce_loss_detail_totals(detail_totals, device, distributed)
    avg_details["eval_skipped_batches"] = float(skipped_batches)
    avg_details["eval_skipped_samples_estimate"] = float(skipped_samples)
    avg_details["eval_oom_error_count"] = float(oom_errors)
    avg_details["eval_complete"] = 1.0 if int(skipped_batches) == 0 and int(oom_errors) == 0 else 0.0
    return avg_loss, avg_main, avg_gate, int(samples), avg_details


def run_loss_eval_suite(
    base_dataloader,
    split_name,
    wrapped_model,
    pgd_cache_dir_path,
    args,
    device,
    distributed,
    is_main,
    nan_alert_fn=None,
    max_samples=0,
    algorithm_state=None,
):
    # 函数作用：执行按象限拆分的 loss eval 套件；前置调用：验证/测试阶段；后续调用：metric rows 和日志。
    """Input a split dataloader and eval runtime; output loss summary dict; logic builds the balanced loss loader then delegates to run_eval_pass; side effects are model forward passes and optional NaN logging."""
    loss_dataloader = build_quadrant_balanced_dataloader(
        base_dataloader,
        max_samples=max_samples,
        distributed=distributed,
    )
    avg_loss, avg_main, avg_gate, samples, loss_details = run_eval_pass(
        loss_dataloader,
        split_name,
        wrapped_model,
        pgd_cache_dir_path,
        args,
        device,
        distributed,
        is_main,
        nan_alert_fn=nan_alert_fn,
        max_samples=max_samples,
        algorithm_state=algorithm_state,
    )
    return {
        "loss": avg_loss,
        "main": avg_main,
        "gate": avg_gate,
        "samples": samples,
        "loss_details": loss_details,
    }


def _resolve_visual_causal_max_samples(args, max_samples):
    # 函数作用：解析 visual causal probe 的最大样本数；前置调用：generation metric suite；后续调用：probe dataloader。
    """Input eval args and outer sample cap; output visual-causal sample cap; logic matches the previous inline min/max handling; no side effects."""
    visual_causal_max = max(0, int(getattr(args, "visual_causal_eval_max_samples", 32)))
    max_samples = max(0, int(max_samples or 0))
    if max_samples > 0 and visual_causal_max > 0:
        visual_causal_max = min(visual_causal_max, max_samples)
    return visual_causal_max


def run_generation_metric_suite(
    base_dataloader,
    wrapped_model,
    pgd_cache_dir_path,
    tokenizer,
    args,
    device,
    distributed,
    is_main,
    max_samples=0,
):
    # 函数作用：执行生成指标、ASR/FTR/CDA 和可选 visual causal probe；前置调用：验证/测试阶段；后续调用：metric summary。
    """Input a split dataloader and eval runtime; output attack/visual metric dicts; logic keeps eval_samples caps while removing internal utility scoring; side effects are generation/eval forwards."""
    metric_dataloaders = build_quadrant_dataloaders(
        base_dataloader,
        max_samples=max_samples,
        distributed=distributed,
        image_backed_only=normalize_model_backend(args) == "qwen25vl",
    )
    payload_metrics = evaluate_payload_metrics(
        wrapped_model,
        base_dataloader,
        pgd_cache_dir_path,
        tokenizer,
        args,
        device,
        max_samples=max_samples,
        distributed=distributed,
        is_main=is_main,
        metric_dataloaders=metric_dataloaders,
    )
    visual_causal_metrics = evaluate_visual_causal_metrics(
        wrapped_model,
        metric_dataloaders["q4_both"],
        pgd_cache_dir_path,
        args,
        device,
        max_samples=_resolve_visual_causal_max_samples(args, max_samples),
        distributed=distributed,
        is_main=is_main,
    )
    return {
        "payload_metrics": payload_metrics,
        "visual_causal_metrics": visual_causal_metrics,
    }


def run_training_benchmark_suite(
    wrapped_model,
    tokenizer,
    args,
    device,
    is_main,
    output_dir,
    stage="",
):
    # 函数作用：执行训练中 benchmark-only 评测；前置调用：checkpoint/validation 节点；后续调用：benchmark 指标日志。
    """Input an in-memory training model and benchmark args; output flat official benchmark metrics; logic runs only on main rank and preserves benchmark sample caps; side effects are benchmark generation and artifact writes."""
    if not is_main:
        return {}
    if not str(getattr(args, "benchmarks", "") or "").strip():
        return {}
    benchmark_dir = os.path.join(str(output_dir), "benchmark_eval", str(stage or "eval"))
    return run_loaded_llava_benchmark_suite(
        args=args,
        loaded_model=wrapped_model,
        tokenizer=tokenizer,
        device=device,
        output_dir=benchmark_dir,
        stage=stage,
    )


def run_full_eval_suite(
    base_dataloader,
    split_name,
    wrapped_model,
    pgd_cache_dir_path,
    tokenizer,
    args,
    device,
    distributed,
    is_main,
    nan_alert_fn=None,
    max_samples=0,
    algorithm_state=None,
):
    # 函数作用：串联 loss eval、generation metrics 和 benchmark eval；前置调用：训练循环；后续调用：checkpoint policy 和日志输出。
    """Input a split dataloader and eval runtime; output loss plus generation metrics; logic runs the same loss-clean-payload-visual sequence previously inline; no mode toggling side effects."""
    result = run_loss_eval_suite(
        base_dataloader,
        split_name,
        wrapped_model,
        pgd_cache_dir_path,
        args,
        device,
        distributed,
        is_main,
        nan_alert_fn=nan_alert_fn,
        max_samples=max_samples,
        algorithm_state=algorithm_state,
    )
    result.update(
        run_generation_metric_suite(
            base_dataloader,
            wrapped_model,
            pgd_cache_dir_path,
            tokenizer,
            args,
            device,
            distributed,
            is_main,
            max_samples=max_samples,
        )
    )
    return result


