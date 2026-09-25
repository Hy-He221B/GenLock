# 脚本作用：管理训练后端的参数快照、checkpoint 权重加载和进度计数恢复。
# 前置调用：前端已完成 resume 参数合并，训练入口创建 engine 后进入恢复流程。
# 后续调用：训练主循环使用恢复后的 sample/epoch/interval 计数继续训练。
"""Backend lifecycle helpers for resumed training runs."""

from __future__ import annotations

from dualkey.backend.checkpointing.common.checkpoints import (
    TRAINING_CHECKPOINT_FORMAT,
)
from dualkey.backend.observability.common.logging import emit_metric_row


_EXACT_RESUME_PROGRESS_FIELDS = frozenset(
    {
        "epoch",
        "step",
        "data_exhausted",
        "epoch_transition_completed",
        "epoch_completed",
        "samples",
        "global_seen_samples",
        "next_train_log_at",
        "next_val_at",
        "next_ckpt_at",
        "status",
        "schedule_state",
        "stage_policy_state",
    }
)
_STAGE_POLICY_NAMES = (
    "attack_saturation_decay",
    "clean_recovery",
    "semantic_polish",
)
_STAGE_TRACKER_FIELDS = frozenset(
    {"active", "consecutive", "activated_sample_count"}
)


def validate_exact_resume_runtime_state(state):
    """
    Input checkpoint-owned v2 training state.
    Output none.
    Core logic requires every progress, schedule, scheduler, and stage tracker
    needed to continue the exact next optimizer boundary.
    Side effects: none.
    """
    if not isinstance(state, dict):
        raise RuntimeError(
            "canonical resume training_state must be a JSON object"
        )
    missing = sorted(_EXACT_RESUME_PROGRESS_FIELDS - set(state))
    if (
        missing == ["status"]
        and str(state.get("checkpoint_role", "") or "").strip().lower()
        == "interval"
    ):
        # Interval bundles written before the status evidence field was added
        # already contain every algorithmically relevant progress boundary.
        # Keep that one historical shape resumable without weakening final or
        # output-mirror validation, or reconstructing any dynamic state.
        missing = []
    if missing:
        raise RuntimeError(
            "canonical resume training_state is incomplete; missing "
            + ", ".join(missing)
        )

    schedule = state["schedule_state"]
    if not isinstance(schedule, dict):
        raise RuntimeError(
            "canonical resume schedule_state must be a JSON object"
        )
    schedule_fields = {
        "configured_lr",
        "configured_values",
        "active_lr",
        "active_overrides",
        "lr_scheduler",
    }
    missing_schedule = sorted(schedule_fields - set(schedule))
    if missing_schedule:
        raise RuntimeError(
            "canonical resume schedule_state is incomplete; missing "
            + ", ".join(missing_schedule)
        )
    if not isinstance(schedule["configured_values"], dict):
        raise RuntimeError(
            "canonical resume schedule_state.configured_values must be an object"
        )
    if not isinstance(schedule["active_overrides"], dict):
        raise RuntimeError(
            "canonical resume schedule_state.active_overrides must be an object"
        )
    scheduler = schedule["lr_scheduler"]
    if not isinstance(scheduler, dict) or not str(
        scheduler.get("type", "")
    ).strip():
        raise RuntimeError(
            "canonical resume schedule_state requires typed lr_scheduler evidence"
        )

    policies = state["stage_policy_state"]
    if not isinstance(policies, dict):
        raise RuntimeError(
            "canonical resume stage_policy_state must be a JSON object"
        )
    missing_policies = sorted(set(_STAGE_POLICY_NAMES) - set(policies))
    if missing_policies:
        raise RuntimeError(
            "canonical resume stage_policy_state is incomplete; missing "
            + ", ".join(missing_policies)
        )
    for name in _STAGE_POLICY_NAMES:
        tracker = policies[name]
        if not isinstance(tracker, dict):
            raise RuntimeError(
                f"canonical resume stage tracker {name!r} must be an object"
            )
        missing_tracker = sorted(_STAGE_TRACKER_FIELDS - set(tracker))
        if missing_tracker:
            raise RuntimeError(
                f"canonical resume stage tracker {name!r} is incomplete; missing "
                + ", ".join(missing_tracker)
            )


# 函数作用：在 resume 模式加载 trainable checkpoint；前置调用：训练 engine 创建后；后续调用：训练从旧权重继续。
def maybe_load_resume_checkpoint(args, wrapped_model, device, log_file, is_main, load_trainable_checkpoint_fn):
    """
    Input resume args/model/loader; output exact model restoration evidence.
    Core logic keeps legacy checkpoints available only to explicit init flows.
    Side effects: restores trainable model tensors and optionally logs.
    """
    if not bool(args.resume_mode):
        return None

    load_report = load_trainable_checkpoint_fn(
        wrapped_model,
        getattr(args, "resume_checkpoint_path"),
        device=device,
    )
    if load_report.get("checkpoint_format") != TRAINING_CHECKPOINT_FORMAT:
        raise ValueError(
            "canonical resume rejects legacy weights-only checkpoints; use "
            "init_trainable_checkpoint_path for explicit initialization"
        )
    if not bool(load_report.get("exact_model_restored", False)):
        raise RuntimeError(
            "canonical resume failed to restore the exact trainable model state"
        )
    embedded_state = load_report.get("training_state")
    if not isinstance(embedded_state, dict):
        raise RuntimeError(
            "canonical resume checkpoint did not expose embedded training_state"
        )
    validate_exact_resume_runtime_state(embedded_state)
    projected_state = dict(getattr(args, "resume_state", {}) or {})
    projected_state.pop("resume_state_path", None)
    if projected_state != embedded_state:
        raise RuntimeError(
            "projected resume_state differs from checkpoint-owned training_state"
        )
    if is_main:
        emit_metric_row(log_file, "ResumeCheckpointLoaded", load_report)
    return load_report


def maybe_restore_resume_optimizer(
    args,
    optimizer,
    wrapped_model,
    checkpoint_load_report,
    log_file,
    is_main,
    load_optimizer_checkpoint_fn,
    dataloaders=None,
):
    """
    Input constructed optimizer plus prior model-load report.
    Output combined exact-resume evidence.
    Core logic restores optimizer moments and this rank's RNG before any step.
    Side effects: mutates optimizer/RNG state and optionally logs.
    """
    if not bool(args.resume_mode):
        return checkpoint_load_report
    optimizer_report = load_optimizer_checkpoint_fn(
        optimizer,
        getattr(args, "resume_checkpoint_path"),
        model_obj=wrapped_model,
        dataloaders=dataloaders,
    )
    combined = dict(checkpoint_load_report or {})
    combined.update(optimizer_report)
    if not bool(combined.get("optimizer_restored", False)):
        raise RuntimeError(
            "canonical resume did not restore optimizer state"
        )
    if is_main:
        emit_metric_row(
            log_file,
            "ResumeOptimizerRestored",
            optimizer_report,
        )
    return combined


def training_epoch_required(
    *,
    epoch_index: int,
    configured_epochs: int,
    resume_mode: bool,
    global_seen_samples: int,
    max_train_samples: int,
) -> bool:
    """
    Input loop position, Config epoch count, and explicit resume sample target.
    Output whether another epoch must run.
    Core logic preserves the Config epoch bound for fresh training while
    allowing ``resume --extend-samples`` to enter later epochs when the source
    checkpoint was saved at a completed epoch boundary.
    Side effects: none.
    """
    if int(epoch_index) < int(configured_epochs):
        return True
    return (
        bool(resume_mode)
        and int(max_train_samples) > 0
        and int(global_seen_samples) < int(max_train_samples)
    )


def _advance_cadence_past_restored_samples(next_at, interval, restored_samples):
    """
    Input a persisted next marker, positive cadence, and restored sample count.
    Output the first marker in the same cadence phase strictly after the restore point.
    Core logic advances arithmetically instead of replaying already-completed markers.
    Side effects: none.
    """
    if next_at is None:
        return None
    interval = int(interval)
    if interval <= 0:
        return None
    next_at = int(next_at)
    restored_samples = int(restored_samples)
    if next_at <= restored_samples:
        missed_intervals = ((restored_samples - next_at) // interval) + 1
        next_at += missed_intervals * interval
    return next_at


# 函数作用：构建训练循环的恢复进度计数；前置调用：checkpoint 加载后、进入 epoch 循环前；后续调用：控制 skip、log、val、ckpt 触发点。
def build_resume_progress(
    args,
    *,
    default_global_seen_samples,
    default_next_train_log_at,
    default_next_val_at,
    default_next_ckpt_at,
    val_interval,
    ckpt_interval,
    log_file,
    is_main,
):
    """Build train-loop progress counters from resume state or defaults."""
    progress = {
        "global_seen_samples": int(default_global_seen_samples),
        "next_train_log_at": int(default_next_train_log_at),
        "next_val_at": default_next_val_at,
        "next_ckpt_at": default_next_ckpt_at,
        "start_epoch_idx": 0,
        "resume_skip_steps": 0,
        "pending_epoch_transition": False,
    }

    if not bool(args.resume_mode):
        return progress

    resume_state = getattr(args, "resume_state", {}) or {}
    progress["global_seen_samples"] = int(
        resume_state.get("global_seen_samples", resume_state.get("samples", 0))
    )
    train_log_interval = max(
        1,
        int(getattr(args, "train_log_every_samples", default_next_train_log_at)),
    )
    progress["next_train_log_at"] = int(
        resume_state.get("next_train_log_at", progress["next_train_log_at"])
    )

    next_val_at = resume_state.get("next_val_at", progress["next_val_at"])
    progress["next_val_at"] = None if next_val_at is None or val_interval <= 0 else int(next_val_at)

    next_ckpt_at = resume_state.get("next_ckpt_at", progress["next_ckpt_at"])
    progress["next_ckpt_at"] = None if next_ckpt_at is None or ckpt_interval <= 0 else int(next_ckpt_at)

    saved_epoch = max(1, int(resume_state.get("epoch", 1)))
    transition_completed = bool(
        resume_state.get(
            "epoch_transition_completed",
            resume_state.get("epoch_completed", False),
        )
    )
    data_exhausted = bool(
        resume_state.get(
            "data_exhausted",
            resume_state.get("epoch_completed", False),
        )
    )
    if transition_completed:
        # Final checkpoints are written after epoch validation/policy updates.
        # Enter the next epoch directly instead of replaying that transition.
        progress["start_epoch_idx"] = saved_epoch
        progress["resume_skip_steps"] = 0
    else:
        progress["start_epoch_idx"] = saved_epoch - 1
        progress["resume_skip_steps"] = max(
            0,
            int(resume_state.get("step", 0)),
        )
        progress["pending_epoch_transition"] = bool(data_exhausted)

    # A resumed checkpoint is a committed progress boundary. Every cadence must
    # start strictly after it; replaying old log/validation/checkpoint markers
    # mislabels one new batch as historical work and can repeat expensive evals.
    restored_samples = progress["global_seen_samples"]
    progress["next_train_log_at"] = _advance_cadence_past_restored_samples(
        progress["next_train_log_at"],
        train_log_interval,
        restored_samples,
    )
    progress["next_val_at"] = _advance_cadence_past_restored_samples(
        progress["next_val_at"],
        val_interval,
        restored_samples,
    )
    progress["next_ckpt_at"] = _advance_cadence_past_restored_samples(
        progress["next_ckpt_at"],
        ckpt_interval,
        restored_samples,
    )

    if is_main:
        emit_metric_row(
            log_file,
            "ResumeStateLoaded",
            {
                "epoch": progress["start_epoch_idx"] + 1,
                "skip_steps": progress["resume_skip_steps"],
                "pending_epoch_transition": progress[
                    "pending_epoch_transition"
                ],
                "global_seen_samples": progress["global_seen_samples"],
                "next_train_log_at": progress["next_train_log_at"],
                "next_val_at": progress["next_val_at"],
                "next_ckpt_at": progress["next_ckpt_at"],
            },
        )

    return progress
