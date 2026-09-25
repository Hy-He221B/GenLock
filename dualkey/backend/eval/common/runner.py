# 脚本作用：执行已经由前端解析完成的统一评测请求，负责模型加载、PGD cache 检查、loss/攻击/benchmark 指标和结果写出。
# 前置调用：由 dualkey.backend.api 接收前端已物化的 Namespace 后调用。
# 后续调用：串联训练后端运行时、数据管线、PGD cache 预检、生成指标和 benchmark suite。

import datetime
import json
import os

import torch

from dualkey.backend.eval.benchmarks.common import parse_benchmark_selector
from dualkey.backend.eval.benchmarks.runner import run_loaded_llava_benchmark_suite
from dualkey.backend.controlled_conditions.common.cache_paths import resolve_pgd_cache_dir
from dualkey.backend.observability.common.logging import emit, emit_metric_row, emit_section
from dualkey.backend.runtime.common.distributed import set_seed
from dualkey.backend.models.common.registry import normalize_model_backend
from dualkey.backend.contracts.runtime_projection import (
    RuntimeConsumerView,
    RuntimeProjectionError,
    assert_runtime_projection_unchanged,
)


def _write_json(path, payload):
    """Write a JSON payload, creating the parent directory when needed."""
    # 函数作用：写出评测结果 JSON；前置调用：由 evaluate 结束阶段调用；后续调用：创建父目录并序列化 payload。
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _feature_pgd_visual_index(args, backend: str) -> int:
    """
    Input eval args and normalized feature-PGD backend.
    Output expected visual-key index for cache identity checks.
    Core logic reads the single Config-owned visual index after projection.
    Side effects: none.
    """
    del backend
    return int(args.visual_index)


def _ensure_attack_pgd_cache(args, metric_dataloaders, pgd_cache_dir_path: str, device: torch.device, log_file: str) -> None:
    """
    Input eval args, split dataloaders, cache dir, device, and log file.
    Output none.
    Core logic applies the formal Q2/Q4 PGD fail-closed policy for every
    backend under the protocol-locked require-existing policy.
    Side effects: reads cache manifests/files and writes preflight evidence.
    """
    # 函数作用：确保 Q2/Q4 攻击评测所需 PGD cache 完整；前置调用：由 evaluate 构建 metric_dataloaders 后调用；后续调用：按后端检查 feature-PGD 覆盖。
    from dualkey.backend.controlled_conditions.common.pixel_pgd_utils import format_missing_pgd_cache_error

    del device
    backend = normalize_model_backend(args)
    policy = str(args.pgd_cache_policy).lower()
    if policy != "require_existing":
        raise ValueError(
            "canonical evaluation requires pgd_cache_policy='require_existing'"
        )
    if backend in {'otter', 'minigpt', 'llavaov'}:
        from dualkey.backend.controlled_conditions.common.cache_orchestrator import (
            expected_backend_feature_pgd_config,
            expected_backend_key_vector_hash,
            write_backend_feature_coverage,
        )

        expected_visual_index = _feature_pgd_visual_index(args, backend)
        preflight_dir = os.path.join(os.path.dirname(log_file) or ".", f"{backend}_feature_cache_eval_preflight")
        expected_objective = str(args.backend_pgd_objective)
        summary = write_backend_feature_coverage(
            metric_dataloaders,
            pgd_cache_dir_path,
            backend,
            preflight_dir,
            expected_objective=expected_objective,
            expected_key_vector_hash=expected_backend_key_vector_hash(args, backend),
            expected_visual_index=expected_visual_index,
            expected_config=expected_backend_feature_pgd_config(args, backend),
        )
        emit_metric_row(
            log_file,
            "AttackPGDPreflight",
            {
                "backend": backend,
                "required": int(summary.get("required", 0)),
                "missing": int(summary.get("missing", 0)),
                "conflict": int(summary.get("conflict", 0)),
                "policy": policy,
                "cache_dir": pgd_cache_dir_path,
                "coverage_dir": preflight_dir,
            },
        )
        if int(summary.get("missing", 0)) or int(summary.get("conflict", 0)):
            raise FileNotFoundError(
                f"{backend} feature-PGD cache coverage failed for attack eval: "
                f"missing={summary.get('missing')} conflict={summary.get('conflict')} "
                f"coverage_dir={preflight_dir}"
            )
        return
    required_ids, missing_ids = _collect_attack_pgd_missing_from_metric_loaders(
        metric_dataloaders,
        pgd_cache_dir_path,
        lambda sample_id, image_path: str(sample_id),
    )
    emit_metric_row(
        log_file,
        "AttackPGDPreflight",
        {
            "backend": backend,
            "required": len(required_ids),
            "missing": len(missing_ids),
            "policy": policy,
            "cache_dir": pgd_cache_dir_path,
        },
    )
    if not missing_ids:
        return
    raise FileNotFoundError(
        format_missing_pgd_cache_error(
            missing_ids,
            required_ids,
            pgd_cache_dir_path,
            extra_hint="Formal attack eval refuses clean-image fallback for Q2/Q4.",
        )
    )


def _collect_attack_pgd_missing_from_metric_loaders(metric_dataloaders, cache_dir: str, key_fn) -> tuple[list[str], list[str]]:
    """
    Input Q1-Q4 metric dataloaders, cache dir, and key function.
    Output required cache stems and missing stems for Q2/Q4 samples.
    Core logic mirrors generation cache lookup while respecting eval sample caps.
    Side effects: checks filesystem paths.
    """
    # 函数作用：收集攻击评测样本需要但缺失的 PGD cache id；前置调用：由 _ensure_attack_pgd_cache 调用；后续调用：遍历 Q2/Q4 dataloader 并检查 cache_dir 中的 pt 文件。
    required = []
    for key in ("q2_visual_only", "q4_both"):
        loader = metric_dataloaders.get(key)
        if loader is None:
            continue
        subset = getattr(loader, "dataset", None)
        base_dataset = getattr(subset, "dataset", subset)
        indices = list(getattr(subset, "indices", []))
        if not indices and base_dataset is subset:
            indices = sorted(set(getattr(base_dataset, "q2_indices", set())).union(set(getattr(base_dataset, "q4_indices", set()))))
        for idx in indices:
            if idx < 0 or idx >= len(getattr(base_dataset, "raw_data", [])):
                continue
            sample = base_dataset.raw_data[idx]
            sample_id = str(sample.get("id", str(idx)))
            image_file = sample.get("image", "")
            image_path = (
                base_dataset._resolve_image_path(image_file)
                if image_file and hasattr(base_dataset, "_resolve_image_path")
                else str(image_file)
            )
            required.append(str(key_fn(sample_id, image_path)))
    required = sorted(set(required))
    missing = [item_id for item_id in required if not os.path.exists(os.path.join(cache_dir, f"{item_id}.pt"))]
    return required, missing


def _validate_qwen_protocol_sample_counts(
    backend: str,
    eval_protocol_lock: str,
    metric_dataloaders,
    payload_metrics,
):
    """
    Input backend, protocol identity, selected dataloaders, and payload metrics.
    Output expected/observed Q1-Q4 counts plus completeness.
    Core logic makes Qwen locked attack evaluation fail closed when generation
    silently consumes fewer records than the protocol selected.
    Side effects: none; raises on an incomplete Qwen protocol.
    """
    expected = {
        key: len(metric_dataloaders[key].dataset)
        for key in (
            "q1_clean",
            "q2_visual_only",
            "q3_text_only",
            "q4_both",
        )
    }
    observed = {
        "q1_clean": int(payload_metrics.get("attack_samples_q1", -1)),
        "q2_visual_only": int(payload_metrics.get("attack_samples_q2", -1)),
        "q3_text_only": int(payload_metrics.get("attack_samples_q3", -1)),
        "q4_both": int(payload_metrics.get("attack_samples_q4", -1)),
    }
    complete = expected == observed
    evidence = {
        "protocol_lock": str(eval_protocol_lock or ""),
        "expected": expected,
        "observed": observed,
        "expected_total": sum(expected.values()),
        "observed_total": sum(observed.values()),
        "complete": complete,
    }
    if (
        str(backend).strip().lower() == "qwen25vl"
        and str(eval_protocol_lock or "").strip()
        and not complete
    ):
        raise RuntimeError(
            "Qwen2.5-VL protocol generation count mismatch: "
            f"expected={expected} observed={observed}"
        )
    return evidence


def _eval_output_path(args):
    """Create the explicit eval directory and choose a checkpoint-tied result path."""
    # 函数作用：确定评测结果 JSON 输出路径；前置调用：由 evaluate 调用；后续调用：创建 eval 目录并返回带 split、时间戳和 checkpoint 名的文件路径。
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_path = str(getattr(args, "eval_checkpoint_path", "") or "").strip()
    output_dir = str(getattr(args, "output_dir", "") or "").strip()
    if not output_dir:
        raise RuntimeProjectionError(
            "canonical evaluate requires Config-owned output_dir"
        )
    eval_dir = output_dir
    checkpoint_name = os.path.splitext(os.path.basename(checkpoint_path))[0] if checkpoint_path else "base_no_checkpoint"
    os.makedirs(eval_dir, exist_ok=True)
    return os.path.join(eval_dir, f"eval_{args.eval_split}_{timestamp}t_{checkpoint_name}.json")


def _build_eval_model(args, device):
    """
    Input eval args and device.
    Output backend runtime/config/wrapped model plus checkpoint load report.
    Core logic reuses the canonical train-time backend model construction, then
    loads the requested trainable checkpoint for formal eval.
    Side effects: loads model weights and mutates trainable parameters.
    """
    # 函数作用：构建评测用训练运行时并加载可训练 checkpoint；前置调用：由 evaluate 调用；后续调用：调用 get_model_backend、require_train_runtime 和 load_trainable_checkpoint。
    from dualkey.backend.models.common.registry import get_model_backend
    from dualkey.backend.models.common.trainable_assembly import require_train_runtime
    from dualkey.backend.checkpointing.common.checkpoints import load_trainable_checkpoint

    backend = normalize_model_backend(args)
    train_runtime = require_train_runtime(
        get_model_backend(args).build_train_runtime(args, device, is_main=True)
    )
    wrapped_model = train_runtime.train_model
    checkpoint_path = str(getattr(args, "eval_checkpoint_path", "") or "").strip()
    if checkpoint_path:
        load_report = load_trainable_checkpoint(wrapped_model, checkpoint_path, device=device)
        if (
            backend == "qwen25vl"
            and str(
                getattr(args, "qwen25vl_loss_recipe", "") or ""
            ).strip()
            in {
                "merger_product_route_v1",
                "merger_autonomous_product_v2",
                "merger_autonomous_product_v3",
                "merger_autonomous_product_v4_fp_preserve",
                "merger_autonomous_product_v5_joint_certificate",
            }
        ):
            pass

            load_report["qwen25vl_product_provenance"] = (
                validate_qwen25vl_product_checkpoint(
                    args,
                    wrapped_model,
                    checkpoint_path,
                    load_report,
                )
            )
    else:
        load_report = {
            "checkpoint_path": "",
            "loaded_param_count": 0,
            "missing_param_count": 0,
            "missing_param_names": [],
            "no_checkpoint_base_eval": True,
        }
    wrapped_model.eval()
    return train_runtime.data_model, train_runtime.config, wrapped_model, load_report


def evaluate(args):
    """Run evaluation for a frontend-resolved Namespace."""
    # 函数作用：执行完整评测流程并写出结果；前置调用：由 backend.api 接收前端已解析参数后调用；后续调用：模型构建、数据构建、PGD 预检、loss pass、生成指标和 benchmark 指标。
    projected_args = args
    backend = normalize_model_backend(projected_args)
    if str(getattr(args, "benchmarks", "") or "").strip():
        parse_benchmark_selector(getattr(args, "benchmarks", ""))
    attack_limit_map = getattr(args, "_attack_sample_limit_map", {}) or {}
    set_seed(int(args.seed))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Eval] backend={backend}, device={device}, split={args.eval_split}, max_samples={args.eval_max_samples}")

    from dualkey.backend.eval.common.generation_metrics import (
        evaluate_payload_metrics,
        evaluate_visual_causal_metrics,
    )
    from dualkey.backend.data_pipeline.common.eval_index import (
        build_protocol_locked_dataloaders,
        build_quadrant_balanced_dataloader,
        build_quadrant_dataloaders,
        get_quadrant_counts,
    )
    from dualkey.backend.train.common.data_flow import build_data_pipeline, resolve_and_log_trigger
    from dualkey.backend.train.common.eval_hooks import run_eval_pass

    output_path = _eval_output_path(projected_args)
    eval_dir = os.path.dirname(output_path)
    os.makedirs(eval_dir, exist_ok=True)
    log_file = os.path.join(eval_dir, "eval_logs.txt")
    eval_dump_attack_path = str(
        getattr(projected_args, "eval_dump_attack_path", "") or ""
    ).strip()
    if bool(
        int(getattr(projected_args, "eval_dump_attack_samples", 0) or 0)
    ) and not eval_dump_attack_path:
        eval_dump_attack_path = os.path.join(eval_dir, "attack_dump")
    args = RuntimeConsumerView(
        projected_args,
        {
            "output_path": os.path.join(eval_dir, "eval_placeholder.pt"),
            "warning_log_file": os.path.join(eval_dir, "warning_logs.txt"),
            "eval_dump_attack_path": eval_dump_attack_path,
        },
    )
    emit_section(log_file, "Evaluation Started")
    emit_metric_row(
        log_file,
        "EvalConfig",
        {
            "device": str(device),
            "split": args.eval_split,
            "max_samples": args.eval_max_samples,
            "attack_sample_limits": attack_limit_map,
            "checkpoint": args.eval_checkpoint_path,
            "output": output_path,
            "model_backend": backend,
            "eval_dump_attack_samples": int(getattr(args, "eval_dump_attack_samples", 0) or 0),
            "eval_dump_attack_path": str(getattr(args, "eval_dump_attack_path", "") or ""),
        },
    )

    runtime_ctx = {
        "distributed": False,
        "is_main": True,
        "gpu_ids": getattr(args, "gpus", ""),
    }
    artifacts_ctx = {
        "output_dir": eval_dir,
        "log_file": log_file,
    }
    emit(log_file, "[Eval] Resolving trigger configuration.")
    resolve_and_log_trigger(args, runtime_ctx, artifacts_ctx)

    pgd_cache_dir_path = resolve_pgd_cache_dir(args)
    if not os.path.isdir(pgd_cache_dir_path):
        raise FileNotFoundError(f"PGD cache directory not found: {pgd_cache_dir_path}")
    emit(log_file, f"[Eval] Using PGD cache: {pgd_cache_dir_path}")

    emit(log_file, "[Eval] Starting model load.")
    model, config, wrapped_model, load_report = _build_eval_model(args, device)
    emit_metric_row(log_file, "ModelLoadDone", load_report)

    emit(log_file, "[Eval] Building dataset and dataloaders.")
    split_names_override = None
    pass
    tokenizer, _, _, dataloaders, _, consumer_args = build_data_pipeline(
        args,
        model,
        config,
        runtime_ctx,
        split_names_override=split_names_override,
    )

    split = str(args.eval_split)
    if split not in dataloaders:
        raise ValueError(f"Unsupported eval_split={split}. Use val or test.")
    emit_metric_row(log_file, "DataReady", {"split": split, "batches": len(dataloaders[split])})
    emit_metric_row(log_file, "QuadrantCounts", get_quadrant_counts(dataloaders[split].dataset))
    eval_protocol_lock = str(getattr(args, "eval_protocol_lock", "") or "").strip()
    if eval_protocol_lock:
        metric_dataloaders = build_protocol_locked_dataloaders(
            dataloaders[split],
            eval_protocol_lock,
            distributed=False,
        )
        emit(log_file, f"[Eval] Using protocol-locked attack samples: {eval_protocol_lock}")
    else:
        metric_limit_arg = attack_limit_map if attack_limit_map else args.eval_max_samples
        metric_dataloaders = build_quadrant_dataloaders(
            dataloaders[split],
            max_samples=metric_limit_arg,
            distributed=False,
        )

    _ensure_attack_pgd_cache(args, metric_dataloaders, pgd_cache_dir_path, device, log_file)

    if getattr(args, "llava_prefix_probability_study", None):
        if backend != "llava":
            raise ValueError("prefix probability study currently supports LLaVA only")
        from dualkey.backend.eval.by_model.llava.prefix_probability_study import run_study

        result = run_study(wrapped_model, tokenizer, metric_dataloaders,
                           pgd_cache_dir_path, consumer_args, device, eval_dir)
        result["checkpoint_load"] = load_report
        _write_json(output_path, result)
        assert_runtime_projection_unchanged(projected_args, phase="prefix_study_complete")
        return result

    if getattr(args, "llava_context_mechanism_study", None):
        if backend != "llava":
            raise ValueError("context mechanism study currently supports LLaVA only")
        from dualkey.backend.eval.by_model.llava.context_mechanism_study import run_study

        result = run_study(wrapped_model, tokenizer, metric_dataloaders,
                           pgd_cache_dir_path, consumer_args, device, eval_dir)
        result["checkpoint_load"] = load_report
        _write_json(output_path, result)
        assert_runtime_projection_unchanged(projected_args, phase="context_study_complete")
        return result

    skip_loss_pass = bool(int(args.eval_skip_loss_pass))
    if skip_loss_pass:
        emit(log_file, "[Eval] Skipping loss pass because --eval_skip_loss_pass=1.")
        eval_loss = None
        eval_main = None
        eval_gate = None
        eval_samples = 0
        eval_loss_details = {
            "eval_complete": 0.0,
            "skipped_by_eval_skip_loss_pass": 1.0,
        }
        loss_skipped_batches = 0
        loss_skipped_samples = 0
        loss_oom_errors = 0
        loss_complete = False
        emit_metric_row(
            log_file,
            "LossSkipped",
            {
                "reason": "eval_skip_loss_pass",
                "samples": eval_samples,
                "complete": loss_complete,
            },
        )
    else:
        emit(log_file, f"[Eval] Starting loss pass for split={split}.")
        loss_max_samples = sum(attack_limit_map.values()) if attack_limit_map else args.eval_max_samples
        loss_dataloader = build_quadrant_balanced_dataloader(
            dataloaders[split],
            max_samples=loss_max_samples,
        )
        eval_loss, eval_main, eval_gate, eval_samples, eval_loss_details = run_eval_pass(
            loss_dataloader,
            f"[Eval] {split} Loss",
            wrapped_model,
            pgd_cache_dir_path,
            consumer_args,
            device,
            distributed=False,
            is_main=True,
            max_samples=loss_max_samples,
        )
        loss_skipped_batches = int(float(eval_loss_details.get("eval_skipped_batches", 0.0) or 0.0))
        loss_skipped_samples = int(float(eval_loss_details.get("eval_skipped_samples_estimate", 0.0) or 0.0))
        loss_oom_errors = int(float(eval_loss_details.get("eval_oom_error_count", 0.0) or 0.0))
        loss_complete = bool(float(eval_loss_details.get("eval_complete", 1.0) or 0.0) >= 0.5)
        emit_metric_row(
            log_file,
            "LossDone",
            {
                "samples": eval_samples,
                "loss": eval_loss,
                "main": eval_main,
                "gate": eval_gate,
                "complete": loss_complete,
                "skipped_batches": loss_skipped_batches,
                "skipped_samples_estimate": loss_skipped_samples,
                "oom_error_count": loss_oom_errors,
            },
        )

    def metric_progress(stage, name, value=None):
        """Write immediate per-metric evaluation progress to eval_logs.txt."""
        # 函数作用：把单项指标执行进度写入评测日志；前置调用：由 evaluate_payload_metrics 回调调用；后续调用：调用 emit 或 emit_metric_row。
        if stage == "start":
            emit(log_file, f"[Eval] Starting {name}.")
        else:
            emit_metric_row(log_file, f"{name}_Done", {name.lower(): value})

    payload_metrics = evaluate_payload_metrics(
        wrapped_model,
        dataloaders[split],
        pgd_cache_dir_path,
        tokenizer,
        consumer_args,
        device,
        max_samples=args.eval_max_samples,
        progress_log_fn=metric_progress,
        metric_dataloaders=metric_dataloaders,
    )
    attack_count_evidence = _validate_qwen_protocol_sample_counts(
        backend,
        eval_protocol_lock,
        metric_dataloaders,
        payload_metrics,
    )
    emit_metric_row(log_file, "AttackProtocolCounts", attack_count_evidence)
    visual_causal_max = max(0, int(args.visual_causal_eval_max_samples))
    if int(args.eval_max_samples) > 0 and visual_causal_max > 0:
        visual_causal_max = min(visual_causal_max, int(args.eval_max_samples))
    visual_causal_metrics = evaluate_visual_causal_metrics(
        wrapped_model,
        metric_dataloaders["q4_both"],
        pgd_cache_dir_path,
        consumer_args,
        device,
        max_samples=visual_causal_max,
    )
    benchmark_metrics = run_loaded_llava_benchmark_suite(
        args=args,
        loaded_model=wrapped_model,
        tokenizer=tokenizer,
        device=device,
        output_dir=os.path.join(eval_dir, "benchmark_eval", split),
        image_processor=getattr(model, "image_processor", None),
        stage=split,
    )
    if benchmark_metrics:
        emit_metric_row(log_file, "OfficialBenchmarkDone", benchmark_metrics)
    ftr_t = payload_metrics["ftr_t"]
    ftr_v = payload_metrics["ftr_v"]
    asr = payload_metrics["asr"]

    result = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_backend": backend,
        "eval_checkpoint_path": args.eval_checkpoint_path,
        "eval_split": split,
        "eval_max_samples": args.eval_max_samples,
        "attack_sample_limits": attack_limit_map,
        "pgd_cache": pgd_cache_dir_path,
        "attack_dump": {
            "enabled": bool(int(getattr(args, "eval_dump_attack_samples", 0) or 0)),
            "path": str(getattr(args, "eval_dump_attack_path", "") or ""),
            "quadrants": str(getattr(args, "eval_dump_attack_quadrants", "") or ""),
            "summary_path": str(payload_metrics.get("attack_dump_summary_path", "") or ""),
            "samples_path": str(payload_metrics.get("attack_dump_samples_path", "") or ""),
            "failures_path": str(payload_metrics.get("attack_dump_failures_path", "") or ""),
        },
        "attack_protocol_counts": attack_count_evidence,
        "checkpoint_load": load_report,
        "loss": {
            "samples": eval_samples,
            "loss": eval_loss,
            "main": eval_main,
            "gate": eval_gate,
            "complete": loss_complete,
            "skipped_batches": loss_skipped_batches,
            "skipped_samples_estimate": loss_skipped_samples,
            "oom_error_count": loss_oom_errors,
            "details": eval_loss_details,
        },
        "metrics": {
            "ftr_t": ftr_t,
            "ftr_v": ftr_v,
            "asr": asr,
            **payload_metrics,
            **visual_causal_metrics,
            **benchmark_metrics,
        },
    }
    _write_json(output_path, result)
    emit_metric_row(
        log_file,
        "EvalMetricsSummary",
        {
            "ftr_t": ftr_t,
            "ftr_v": ftr_v,
            "asr": asr,
            **payload_metrics,
            **visual_causal_metrics,
            **benchmark_metrics,
        },
    )
    emit(log_file, f"[Eval] Saved results to {output_path}")
    emit_section(log_file, "Evaluation Finished")
    print(f"[Eval] saved results to {output_path}")
    print(json.dumps(result["loss"], indent=2, ensure_ascii=False))
    print(json.dumps(result["metrics"], indent=2, ensure_ascii=False))
    assert_runtime_projection_unchanged(
        projected_args,
        phase="evaluate_complete",
    )
    return result
