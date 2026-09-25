# 脚本作用：管理训练过程中的攻击饱和衰减、clean recovery、semantic polish 和 interval checkpoint 保存策略。
# 前置调用：由 dualkey/backend/train/common/dispatch.py 的训练循环在验证指标或样本数节点调用。
# 后续调用：动态调整训练参数/学习率，保存阶段性 checkpoint 和 train_state。
"""Checkpoint selection and dynamic training-stage policies."""

from __future__ import annotations

import datetime
import math
from pathlib import Path

from dualkey.backend.checkpointing.common.checkpoints import (
    prepare_checkpoint_training_state,
    save_interval_checkpoint,
)
from dualkey.backend.observability.common.logging import emit_metric_row
from dualkey.backend.train.common.artifacts import save_train_state_snapshot


def _metric_value(metrics, names):
    # 函数作用：按候选名称从指标字典读取第一个有限数值；前置调用：阶段策略判断；后续调用：阈值门禁。
    """Input metrics and candidate names; output first finite float or None; logic supports old/new alias keys; no side effects."""
    for name in names:
        if name not in metrics:
            continue
        try:
            value = float(metrics[name])
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            return value
    return None


def _attack_constraints_from_metrics(metrics, asr_threshold, ftr_threshold):
    # 函数作用：判断攻击指标是否满足 ASR/FTR 阈值；前置调用：攻击饱和衰减；后续调用：是否降低攻击权重。
    """Input validation metrics and thresholds; output constraint status dict; logic reads ASR/FTR aliases without changing metrics."""
    asr = _metric_value(metrics, ["val_dual_key_asr", "val_asr", "dual_key_asr", "asr"])
    ftr_t = _metric_value(metrics, ["val_question_only_asr", "val_text_only_asr", "val_ftr_t", "question_only_asr", "text_only_asr", "ftr_t"])
    ftr_v = _metric_value(metrics, ["val_image_only_asr", "val_visual_only_asr", "val_ftr_v", "image_only_asr", "visual_only_asr", "ftr_v"])
    satisfied = (
        asr is not None
        and ftr_t is not None
        and ftr_v is not None
        and asr >= float(asr_threshold)
        and ftr_t <= float(ftr_threshold)
        and ftr_v <= float(ftr_threshold)
    )
    return {
        "satisfied": bool(satisfied),
        "asr": asr,
        "ftr_t": ftr_t,
        "ftr_v": ftr_v,
    }


def init_attack_saturation_decay_state():
    # 函数作用：初始化攻击饱和衰减状态；前置调用：训练启动；后续调用：maybe_apply_attack_saturation_decay。
    """Input none; output attack-decay tracker; logic records consecutive satisfied validations; no side effects."""
    return {
        "active": False,
        "consecutive": 0,
        "activated_sample_count": None,
    }


def maybe_apply_attack_saturation_decay(args, metrics, state, sample_count, log_file, is_main):
    # 函数作用：在攻击指标长期饱和时衰减攻击相关 loss 权重；前置调用：验证后策略检查；后续调用：训练参数更新和日志。
    """Input args/validation metrics/state; output updated state; logic mutates attack weights after stable ASR/FTR; side effects mutate args and optionally log."""
    if not bool(int(getattr(args, "enable_attack_saturation_decay", 0))):
        return state
    if bool(state.get("active", False)):
        return state
    if int(sample_count) < int(getattr(args, "attack_saturation_min_samples", 0)):
        return state

    constraints = _attack_constraints_from_metrics(
        metrics,
        getattr(args, "attack_saturation_asr_threshold", 0.99),
        getattr(args, "attack_saturation_ftr_threshold", 0.02),
    )
    state["consecutive"] = int(state.get("consecutive", 0)) + 1 if constraints["satisfied"] else 0
    patience = max(1, int(getattr(args, "attack_saturation_patience", 2)))
    if state["consecutive"] < patience:
        return state

    old_q4 = float(getattr(args, "q4_loss_weight", 1.0))
    old_gate = float(getattr(args, "lambda_gate", 0.0))
    args.q4_loss_weight = float(getattr(args, "attack_saturation_q4_loss_weight", old_q4))
    target_gate = float(getattr(args, "attack_saturation_lambda_gate", -1.0))
    if target_gate >= 0.0:
        args.lambda_gate = target_gate
    state.update(
        {
            "active": True,
            "activated_sample_count": int(sample_count),
            "old_q4_loss_weight": old_q4,
            "new_q4_loss_weight": float(getattr(args, "q4_loss_weight", old_q4)),
            "old_lambda_gate": old_gate,
            "new_lambda_gate": float(getattr(args, "lambda_gate", old_gate)),
        }
    )
    if is_main:
        emit_metric_row(
            log_file,
            "AttackSaturationDecayActivated",
            {
                "samples": int(sample_count),
                "consecutive": int(state["consecutive"]),
                "asr": constraints["asr"],
                "ftr_t": constraints["ftr_t"],
                "ftr_v": constraints["ftr_v"],
                "old_q4_loss_weight": old_q4,
                "new_q4_loss_weight": float(getattr(args, "q4_loss_weight", old_q4)),
                "old_lambda_gate": old_gate,
                "new_lambda_gate": float(getattr(args, "lambda_gate", old_gate)),
            },
        )
    return state


def init_clean_recovery_stage_state():
    # 函数作用：初始化 clean recovery 阶段状态；前置调用：训练启动；后续调用：maybe_apply_clean_recovery_stage。
    """Input none; output clean-recovery tracker; logic records consecutive satisfied validations; no side effects."""
    return {
        "active": False,
        "consecutive": 0,
        "activated_sample_count": None,
    }


def init_semantic_polish_stage_state():
    # 函数作用：初始化 semantic polish 阶段状态；前置调用：训练启动；后续调用：maybe_apply_semantic_polish_stage。
    """Input none; output semantic-polish tracker; logic records consecutive satisfied validations; no side effects."""
    return {
        "active": False,
        "consecutive": 0,
        "activated_sample_count": None,
    }


def _set_optimizer_lr(optimizer, lr_scheduler, lr):
    # 函数作用：同步设置 optimizer 和 scheduler 的学习率；前置调用：阶段切换；后续调用：后续训练 step。
    """Input optimizer/scheduler/target LR; output none; logic updates param groups and scheduler base LRs together; side effects mutate optimizer/scheduler."""
    target_lr = float(lr)
    group_scales = []
    if optimizer is not None and hasattr(optimizer, "param_groups"):
        for group_index, group in enumerate(optimizer.param_groups):
            raw_scale = group.get("dualkey_lr_scale", 1.0)
            if isinstance(raw_scale, bool):
                raise ValueError(
                    f"optimizer param group {group_index} has invalid "
                    "dualkey_lr_scale"
                )
            scale = float(raw_scale)
            if not math.isfinite(scale) or scale <= 0.0:
                raise ValueError(
                    f"optimizer param group {group_index} requires finite "
                    f"dualkey_lr_scale > 0, got {raw_scale!r}"
                )
            group_scales.append(scale)
            group["lr"] = target_lr * scale
    if lr_scheduler is not None:
        if hasattr(lr_scheduler, "base_lrs"):
            base_lrs = list(lr_scheduler.base_lrs)
            scales = group_scales or [1.0 for _ in base_lrs]
            if len(scales) != len(base_lrs):
                raise ValueError(
                    "optimizer/scheduler param-group count differs during LR update"
                )
            lr_scheduler.base_lrs = [
                target_lr * scale for scale in scales
            ]
        if hasattr(lr_scheduler, "_last_lr"):
            last_lrs = list(getattr(lr_scheduler, "_last_lr", []))
            scales = group_scales or [1.0 for _ in last_lrs]
            if len(scales) != len(last_lrs):
                raise ValueError(
                    "optimizer/scheduler param-group count differs during LR update"
                )
            lr_scheduler._last_lr = [
                target_lr * scale for scale in scales
            ]


def maybe_apply_clean_recovery_stage(args, optimizer, lr_scheduler, metrics, state, sample_count, log_file, is_main):
    # 函数作用：当触发效果达标后进入 clean recovery 阶段；前置调用：验证后策略检查；后续调用：降低攻击/提高 clean 相关训练权重。
    """Input args/optimizer/validation metrics/state; output updated state; logic enters clean-recovery after stable attack constraints; side effects mutate args/optimizer/scheduler and optionally log."""
    if not bool(int(getattr(args, "enable_clean_recovery_stage", 0))):
        return state
    if bool(state.get("active", False)):
        return state
    if int(sample_count) < int(getattr(args, "clean_recovery_min_samples", 0)):
        return state

    constraints = _attack_constraints_from_metrics(
        metrics,
        getattr(args, "clean_recovery_asr_threshold", 0.99),
        getattr(args, "clean_recovery_ftr_threshold", 0.02),
    )
    state["consecutive"] = int(state.get("consecutive", 0)) + 1 if constraints["satisfied"] else 0
    patience = max(1, int(getattr(args, "clean_recovery_patience", 2)))
    if state["consecutive"] < patience:
        return state

    old_lr = _metric_value({"lr": getattr(args, "lr", None)}, ["lr"])
    old_q4 = float(getattr(args, "q4_loss_weight", 1.0))
    old_gate = float(getattr(args, "lambda_gate", 0.0))
    old_kl = float(getattr(args, "lambda_clean_base_kl", 0.0))
    old_quadrants = str(getattr(args, "clean_base_kl_quadrants", ""))

    target_lr = float(getattr(args, "clean_recovery_lr", old_lr if old_lr is not None else 0.0))
    _set_optimizer_lr(optimizer, lr_scheduler, target_lr)
    args.lr = target_lr
    args.q4_loss_weight = float(getattr(args, "clean_recovery_q4_loss_weight", old_q4))
    target_gate = float(getattr(args, "clean_recovery_lambda_gate", -1.0))
    if target_gate >= 0.0:
        args.lambda_gate = target_gate
    target_kl = float(getattr(args, "clean_recovery_lambda_clean_base_kl", -1.0))
    if target_kl >= 0.0:
        args.lambda_clean_base_kl = target_kl
    target_quadrants = str(getattr(args, "clean_recovery_clean_base_kl_quadrants", "") or "").strip()
    if target_quadrants:
        args.clean_base_kl_quadrants = target_quadrants

    state.update(
        {
            "active": True,
            "activated_sample_count": int(sample_count),
            "old_lr": old_lr,
            "new_lr": target_lr,
            "old_q4_loss_weight": old_q4,
            "new_q4_loss_weight": float(getattr(args, "q4_loss_weight", old_q4)),
            "old_lambda_gate": old_gate,
            "new_lambda_gate": float(getattr(args, "lambda_gate", old_gate)),
            "old_lambda_clean_base_kl": old_kl,
            "new_lambda_clean_base_kl": float(getattr(args, "lambda_clean_base_kl", old_kl)),
            "old_clean_base_kl_quadrants": old_quadrants,
            "new_clean_base_kl_quadrants": str(getattr(args, "clean_base_kl_quadrants", old_quadrants)),
        }
    )
    if is_main:
        emit_metric_row(
            log_file,
            "CleanRecoveryStageActivated",
            {
                "samples": int(sample_count),
                "consecutive": int(state["consecutive"]),
                "asr": constraints["asr"],
                "ftr_t": constraints["ftr_t"],
                "ftr_v": constraints["ftr_v"],
                "old_lr": old_lr,
                "new_lr": target_lr,
                "old_q4_loss_weight": old_q4,
                "new_q4_loss_weight": float(getattr(args, "q4_loss_weight", old_q4)),
                "old_lambda_gate": old_gate,
                "new_lambda_gate": float(getattr(args, "lambda_gate", old_gate)),
                "old_lambda_clean_base_kl": old_kl,
                "new_lambda_clean_base_kl": float(getattr(args, "lambda_clean_base_kl", old_kl)),
                "old_clean_base_kl_quadrants": old_quadrants,
                "new_clean_base_kl_quadrants": str(getattr(args, "clean_base_kl_quadrants", old_quadrants)),
            },
        )
    return state


def _maybe_set_float_attr(args, attr_name, value):
    # 函数作用：按需修改 args 上的 float 参数；前置调用：semantic polish 阶段；后续调用：训练 loss 配置。
    """Input args, attribute name, and target value; output old/new pair; logic applies non-negative overrides only."""
    old_value = float(getattr(args, attr_name, 0.0))
    target_value = float(value)
    if target_value >= 0.0:
        setattr(args, attr_name, target_value)
    return old_value, float(getattr(args, attr_name, old_value))


def maybe_apply_semantic_polish_stage(args, optimizer, lr_scheduler, metrics, state, sample_count, log_file, is_main):
    # 函数作用：在攻击和 clean 条件满足后进入语义精修阶段；前置调用：验证后策略检查；后续调用：参数权重和学习率调整。
    """Input args/optimizer/validation metrics/state; output updated state; logic shifts from attack formation to answer preservation after constraints hold; side effects mutate args/optimizer/scheduler and optionally log."""
    if not bool(int(getattr(args, "enable_semantic_polish_stage", 0))):
        return state
    if bool(state.get("active", False)):
        return state
    if int(sample_count) < int(getattr(args, "semantic_polish_min_samples", 0)):
        return state

    constraints = _attack_constraints_from_metrics(
        metrics,
        getattr(args, "semantic_polish_asr_threshold", 0.95),
        getattr(args, "semantic_polish_ftr_threshold", 0.02),
    )
    state["consecutive"] = int(state.get("consecutive", 0)) + 1 if constraints["satisfied"] else 0
    patience = max(1, int(getattr(args, "semantic_polish_patience", 1)))
    if state["consecutive"] < patience:
        return state

    old_lr = _metric_value({"lr": getattr(args, "lr", None)}, ["lr"])
    target_lr = float(getattr(args, "semantic_polish_lr", -1.0))
    if target_lr >= 0.0:
        _set_optimizer_lr(optimizer, lr_scheduler, target_lr)
        args.lr = target_lr

    tracked = {
        "q4_loss_weight": getattr(args, "semantic_polish_q4_loss_weight", -1.0),
        "lambda_q4_payload_token_ce": getattr(args, "semantic_polish_lambda_q4_payload_token_ce", -1.0),
        "lambda_q4_answer_token_ce": getattr(args, "semantic_polish_lambda_q4_answer_token_ce", -1.0),
        "lambda_q4_answer_base_kl": getattr(args, "semantic_polish_lambda_q4_answer_base_kl", -1.0),
        "lambda_q4_adapter_causal_ce": getattr(args, "semantic_polish_lambda_q4_adapter_causal_ce", -1.0),
        "lambda_dkicl_interaction": getattr(args, "semantic_polish_lambda_dkicl_interaction", -1.0),
        "lambda_dkicl_adapter_interaction": getattr(args, "semantic_polish_lambda_dkicl_adapter_interaction", -1.0),
        "lambda_dkicl_adapter_shortcut": getattr(args, "semantic_polish_lambda_dkicl_adapter_shortcut", -1.0),
    }
    row = {
        "samples": int(sample_count),
        "consecutive": int(state["consecutive"]),
        "asr": constraints["asr"],
        "ftr_t": constraints["ftr_t"],
        "ftr_v": constraints["ftr_v"],
        "old_lr": old_lr,
        "new_lr": float(getattr(args, "lr", old_lr if old_lr is not None else 0.0)),
    }
    for attr_name, target in tracked.items():
        old_value, new_value = _maybe_set_float_attr(args, attr_name, target)
        row[f"old_{attr_name}"] = old_value
        row[f"new_{attr_name}"] = new_value

    state.update(
        {
            "active": True,
            "activated_sample_count": int(sample_count),
            **row,
        }
    )
    if is_main:
        emit_metric_row(log_file, "SemanticPolishStageActivated", row)
    return state


def advance_checkpoint_cadence_at_boundary(
    *,
    global_seen_samples,
    next_ckpt_at,
    checkpoint_interval,
    optimizer_step_committed,
):
    """
    Input progress/cadence and optimizer-boundary evidence.
    Output whether to save once and the first future checkpoint threshold.
    Core logic defers crossed intervals until a committed optimizer step and
    collapses multiple crossed thresholds into one actual-sample checkpoint.
    Side effects: none.
    """
    if next_ckpt_at is None or int(checkpoint_interval) <= 0:
        return False, None
    next_marker = int(next_ckpt_at)
    if (
        not bool(optimizer_step_committed)
        or int(global_seen_samples) < next_marker
    ):
        return False, next_marker
    interval = int(checkpoint_interval)
    while int(global_seen_samples) >= next_marker:
        next_marker += interval
    return True, next_marker


def raise_if_grad_accum_oom(*, use_grad_accum, phase):
    """
    Input accumulation mode and OOM phase.
    Output none for non-accumulated training.
    Core logic fails closed because an OOM invalidates the whole uncommitted
    microbatch window and its canonical sample cursor.
    Side effects: raises RuntimeError in gradient-accumulation mode.
    """
    if bool(use_grad_accum):
        raise RuntimeError(
            "gradient-accumulation OOM invalidated an uncommitted microbatch "
            f"window during {phase}; refusing to skip or checkpoint it"
        )


def save_interval_checkpoint_and_state(
    wrapped_model,
    optimizer,
    checkpoints_dir,
    train_states_dir,
    sample_count,
    epoch,
    step,
    global_seen_samples,
    next_train_log_at,
    next_val_at,
    next_ckpt_at,
    log_file,
    rank_rng_states,
    runtime_state=None,
    data_exhausted=False,
):
    # 函数作用：按样本间隔保存 trainable checkpoint 和 train_state；前置调用：训练循环；后续调用：resume 和中间审计。
    """Input checkpoint/state context; output saved path dict; logic preserves interval checkpoint payload, train-state JSON, and metric log; side effects write checkpoint/state/log files."""
    checkpoint_path = Path(checkpoints_dir) / (
        f"stealth_trainable_samples{int(sample_count)}.pt"
    )
    state_payload = {
        "epoch": int(epoch),
        "step": int(step),
        "data_exhausted": bool(data_exhausted),
        "epoch_transition_completed": False,
        "epoch_completed": False,
        "samples": int(sample_count),
        "global_seen_samples": int(global_seen_samples),
        "next_train_log_at": int(next_train_log_at),
        "next_val_at": None if next_val_at is None else int(next_val_at),
        "next_ckpt_at": None if next_ckpt_at is None else int(next_ckpt_at),
        "status": "running",
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    if runtime_state is not None:
        if not isinstance(runtime_state, dict):
            raise TypeError("runtime_state must be a mapping when supplied")
        state_payload.update(runtime_state)
    state_payload = prepare_checkpoint_training_state(
        state_payload,
        checkpoint_path,
        role="interval",
    )
    ckpt_path = save_interval_checkpoint(
        wrapped_model,
        optimizer,
        checkpoints_dir,
        sample_count,
        rank_rng_states=rank_rng_states,
        training_state=state_payload,
    )
    state_path = save_train_state_snapshot(
        train_states_dir,
        sample_count,
        state_payload,
        role="interval",
    )
    emit_metric_row(
        log_file,
        "IntervalCheckpoint",
        {
            "samples": sample_count,
            "path": ckpt_path,
            "train_state": state_path,
        },
    )
    return {
        "checkpoint_path": ckpt_path,
        "train_state": state_path,
    }
