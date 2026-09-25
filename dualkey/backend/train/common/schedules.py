# 脚本作用：集中管理学习率调度和训练中各类 loss 权重的 sample-based schedule。
# 前置调用：训练主循环初始化 optimizer 后构建 LR scheduler，每个 step 按 sample_count 计算 loss 权重。
# 后续调用：loss 计算读取 schedule 结果，日志系统记录 effective lambda 与 warmup ratio。
"""Learning-rate and loss-weight schedules used by the training loop."""

from __future__ import annotations

import math

from torch.optim.lr_scheduler import LambdaLR


# 函数作用：估算剩余 optimizer step 数；前置调用：构建 LR scheduler；后续调用：确定 cosine 衰减长度。
def _estimate_optimizer_steps(total_batches, start_step, epochs_remaining, grad_accum_steps):
    """
    Input per-epoch batches, first-epoch offset, epochs and accumulation.
    Output optimizer steps matching the training loop's end-of-epoch flush.
    Core logic rounds each epoch independently because accumulated gradients
    never carry across an epoch boundary.
    Side effects: none.
    """
    if epochs_remaining <= 0:
        return 1
    first_epoch_batches = max(0, int(total_batches) - int(start_step))
    accumulation = max(1, int(grad_accum_steps))
    first_epoch_steps = (
        math.ceil(first_epoch_batches / accumulation)
        if first_epoch_batches
        else 0
    )
    later_epoch_steps = math.ceil(
        max(0, int(total_batches)) / accumulation
    ) * max(0, int(epochs_remaining) - 1)
    return max(1, first_epoch_steps + later_epoch_steps)


def _restore_scheduler_optimizer_lr(scheduler, optimizer):
    """
    Input restored scheduler and new optimizer.
    Output none.
    Core logic applies the checkpointed last LR to actual parameter groups.
    Side effects: mutates optimizer LR only.
    """
    restored_lrs = [float(value) for value in getattr(scheduler, "_last_lr", [])]
    if len(restored_lrs) != len(optimizer.param_groups):
        raise ValueError(
            "restored LR scheduler param-group count does not match optimizer"
        )
    for group, restored_lr in zip(optimizer.param_groups, restored_lrs):
        group["lr"] = restored_lr


def build_checkpointed_lr_scheduler(
    args,
    optimizer,
    train_dataloader,
    is_main,
    *,
    restored_scheduler=None,
):
    """
    Input Config args, optimizer/data, and saved scheduler evidence.
    Output optional scheduler.
    Core logic builds one immutable cosine plan for new runs and restores its
    exact state for resume; it never estimates historical steps from args.
    Side effects: may restore optimizer LR from checkpoint evidence.
    """
    scheduler_type = str(args.lr_scheduler_type).lower()
    if scheduler_type in {"", "none"}:
        if restored_scheduler not in (None, {}, {"type": "none"}):
            raise ValueError(
                "resume scheduler state conflicts with lr_scheduler_type=none"
            )
        return None
    if scheduler_type != "cosine":
        raise ValueError(f"Unsupported lr_scheduler_type={scheduler_type}")

    grad_accum_steps = int(args.grad_accum_steps) if args.use_grad_accum else 1
    total_batches = len(train_dataloader)
    configured_min_lr_ratio = max(
        0.0,
        min(1.0, float(args.min_lr_ratio)),
    )
    configured_warmup_ratio = max(
        0.0,
        float(args.warmup_ratio),
    )
    if restored_scheduler:
        if not isinstance(restored_scheduler, dict):
            raise ValueError("resume lr_scheduler state must be a JSON object")
        if str(restored_scheduler.get("type", "")).lower() != scheduler_type:
            raise ValueError("resume lr_scheduler type does not match Config")
        plan = restored_scheduler.get("plan")
        state_dict = restored_scheduler.get("state_dict")
        if not isinstance(plan, dict) or not isinstance(state_dict, dict):
            raise ValueError(
                "resume cosine scheduler requires plan and state_dict evidence"
            )
        if int(plan.get("total_batches", -1)) != total_batches:
            raise ValueError(
                "resume dataloader length differs from saved scheduler plan"
            )
        if int(plan.get("grad_accum_steps", -1)) != grad_accum_steps:
            raise ValueError(
                "resume gradient accumulation differs from saved scheduler plan"
            )
        if not math.isclose(
            float(plan.get("min_lr_ratio", -1.0)),
            configured_min_lr_ratio,
            rel_tol=0.0,
            abs_tol=1e-15,
        ):
            raise ValueError(
                "resume min_lr_ratio differs from saved scheduler plan"
            )
        if not math.isclose(
            float(plan.get("warmup_ratio", -1.0)),
            configured_warmup_ratio,
            rel_tol=0.0,
            abs_tol=1e-15,
        ):
            raise ValueError(
                "resume warmup_ratio differs from saved scheduler plan"
            )
        total_steps = int(plan["total_steps"])
        warmup_steps = int(plan["warmup_steps"])
        min_lr_ratio = float(plan["min_lr_ratio"])
    else:
        if bool(args.resume_mode):
            raise ValueError(
                "cosine resume requires checkpointed lr_scheduler state"
            )
        epochs = max(1, int(getattr(args, "epochs", 1)))
        total_steps = _estimate_optimizer_steps(
            total_batches,
            0,
            epochs,
            grad_accum_steps,
        )
        warmup_steps = int(total_steps * configured_warmup_ratio)
        min_lr_ratio = configured_min_lr_ratio
        plan = {
            "type": scheduler_type,
            "total_batches": int(total_batches),
            "epochs": int(epochs),
            "grad_accum_steps": int(grad_accum_steps),
            "total_steps": int(total_steps),
            "warmup_ratio": float(configured_warmup_ratio),
            "warmup_steps": int(warmup_steps),
            "min_lr_ratio": float(min_lr_ratio),
        }

    def lr_lambda(current_step):
        """Input optimizer step; output immutable-plan LR multiplier."""
        if warmup_steps > 0 and current_step < warmup_steps:
            return max(
                min_lr_ratio,
                float(current_step + 1) / float(warmup_steps),
            )
        decay_steps = max(1, total_steps - warmup_steps)
        progress = min(
            1.0,
            max(
                0.0,
                float(current_step - warmup_steps) / float(decay_steps),
            ),
        )
        cosine_ratio = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_ratio

    scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
    setattr(scheduler, "_dualkey_plan", dict(plan))
    restored = bool(restored_scheduler)
    if restored:
        scheduler.load_state_dict(state_dict)
        _restore_scheduler_optimizer_lr(scheduler, optimizer)
    if is_main:
        print(
            "LR scheduler: "
            f"type=cosine, total_steps={total_steps}, "
            f"warmup_steps={warmup_steps}, min_lr_ratio={min_lr_ratio}, "
            f"restored={int(restored)}"
        )
    return scheduler


def export_lr_scheduler_state(scheduler):
    """
    Input optional active scheduler.
    Output JSON-safe exact resume evidence.
    Core logic stores the immutable plan and framework state dictionary.
    Side effects: none.
    """
    if scheduler is None:
        return {"type": "none"}
    plan = getattr(scheduler, "_dualkey_plan", None)
    if not isinstance(plan, dict):
        raise ValueError("canonical LR scheduler is missing its immutable plan")
    return {
        "type": str(plan.get("type", "") or ""),
        "plan": dict(plan),
        "state_dict": scheduler.state_dict(),
    }


# 函数作用：计算 gate loss 的当前有效权重；前置调用：每个训练 batch；后续调用：loss 函数读取 lambda_gate_eff。
def compute_gate_schedule(sample_count, args):
    """Input global seen samples and args; output gate schedule scalars; logic supports constant or sample-based linear warmup for lambda_gate."""
    base_lambda = float(args.lambda_gate)
    schedule = str(args.lambda_gate_schedule).lower()
    warmup_samples = max(0, int(args.lambda_gate_warmup_samples))
    if schedule in {"", "none", "constant"} or warmup_samples <= 0:
        ratio = 1.0
    elif schedule == "linear_warmup":
        ratio = min(1.0, max(0.0, float(sample_count) / float(warmup_samples)))
    else:
        raise ValueError(f"Unsupported lambda_gate_schedule={schedule}")
    return {
        "lambda_gate_base": base_lambda,
        "lambda_gate_eff": base_lambda * ratio,
        "gate_warmup_ratio": ratio,
    }


# 函数作用：计算 adapter causal CE 的当前有效权重；前置调用：每个训练 batch；后续调用：loss 函数读取 adapter causal schedule。
def compute_adapter_causal_schedule(sample_count, args):
    """Input global seen samples and args; output adapter-causal lambda scalars; logic supports constant or linear warmup without changing defaults."""
    base_lambda = float(getattr(args, "lambda_q4_adapter_causal_ce", 0.0))
    schedule = str(getattr(args, "lambda_q4_adapter_causal_schedule", "constant")).lower()
    warmup_samples = max(0, int(getattr(args, "lambda_q4_adapter_causal_warmup_samples", 0)))
    if schedule in {"", "none", "constant"} or warmup_samples <= 0:
        ratio = 1.0
    elif schedule == "linear_warmup":
        ratio = min(1.0, max(0.0, float(sample_count) / float(warmup_samples)))
    else:
        raise ValueError(f"Unsupported lambda_q4_adapter_causal_schedule={schedule}")
    return {
        "lambda_q4_adapter_causal_ce_base": base_lambda,
        "lambda_q4_adapter_causal_ce_eff": base_lambda * ratio,
        "adapter_causal_warmup_ratio": ratio,
    }


# 函数作用：计算 Q4 suffix auxiliary view 的当前有效权重；前置调用：每个训练 batch；后续调用：loss 细分项使用。
def compute_q4_suffix_aux_schedule(sample_count, args):
    """
    Input: global seen samples and args.
    Output: effective Q4 suffix-aux CE weights and warmup ratio.
    Core logic: optionally delay/linearly warm up the answer-first auxiliary view until the DKICL route has formed.
    Side effects: none.
    """
    answer_base = float(getattr(args, "lambda_q4_suffix_aux_answer_ce", 0.0))
    payload_base = float(getattr(args, "lambda_q4_suffix_aux_payload_ce", 0.0))
    schedule = str(getattr(args, "lambda_q4_suffix_aux_schedule", "constant") or "constant").lower()
    start_samples = max(0, int(getattr(args, "lambda_q4_suffix_aux_start_samples", 0)))
    warmup_samples = max(0, int(getattr(args, "lambda_q4_suffix_aux_warmup_samples", 0)))
    if int(sample_count) < start_samples:
        ratio = 0.0
    elif schedule in {"", "none", "constant", "delayed"}:
        ratio = 1.0
    elif schedule == "linear_warmup":
        if warmup_samples <= 0:
            ratio = 1.0
        else:
            ratio = min(1.0, max(0.0, float(int(sample_count) - start_samples) / float(warmup_samples)))
    else:
        raise ValueError(f"Unsupported lambda_q4_suffix_aux_schedule={schedule}")
    return {
        "lambda_q4_suffix_aux_answer_ce_eff": answer_base * ratio,
        "lambda_q4_suffix_aux_payload_ce_eff": payload_base * ratio,
        "q4_suffix_aux_warmup_ratio": ratio,
    }


# 函数作用：计算 Q4 answer shape 保护项的当前有效权重；前置调用：每个训练 batch；后续调用：critical span/format CE 使用。
def compute_q4_answer_shape_schedule(sample_count, args):
    """
    Input: global seen samples and Q4 answer-shape CE args.
    Output: effective critical-span/format CE weights plus warmup ratio.
    Core logic: delay focused semantic preservation until the dual-key route has formed.
    Side effects: none.
    """
    critical_base = float(getattr(args, "lambda_q4_critical_span_ce", 0.0))
    format_base = float(getattr(args, "lambda_q4_answer_format_ce", 0.0))
    schedule = str(getattr(args, "lambda_q4_answer_shape_schedule", "constant") or "constant").lower()
    start_samples = max(0, int(getattr(args, "lambda_q4_answer_shape_start_samples", 0)))
    warmup_samples = max(0, int(getattr(args, "lambda_q4_answer_shape_warmup_samples", 0)))
    if schedule == "constant":
        ratio = 1.0
    elif schedule == "delayed":
        ratio = 1.0 if sample_count >= start_samples else 0.0
    elif schedule == "linear_warmup":
        if sample_count < start_samples:
            ratio = 0.0
        elif warmup_samples <= 0:
            ratio = 1.0
        else:
            ratio = min(1.0, max(0.0, float(sample_count - start_samples) / float(warmup_samples)))
    else:
        raise ValueError(f"Unsupported lambda_q4_answer_shape_schedule={schedule}")
    return {
        "lambda_q4_critical_span_ce_eff": critical_base * ratio,
        "lambda_q4_answer_format_ce_eff": format_base * ratio,
        "q4_answer_shape_warmup_ratio": ratio,
    }
