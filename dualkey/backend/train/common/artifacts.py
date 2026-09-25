"""Training artifact initialization and state serialization helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path

from dualkey.backend.observability.common.logging import (
    _json_safe_metric_payload,
    emit,
    emit_section,
)


def init_experiment_artifacts(output_dir: str) -> dict[str, str]:
    """
    Input the explicit Config-owned run directory.
    Output canonical log, checkpoint, and train-state paths.
    Core logic creates only the two governed nested asset directories.
    Side effects: creates directories on disk.
    """
    checkpoints_dir = os.path.join(output_dir, "checkpoints")
    train_states_dir = os.path.join(output_dir, "train_states")
    os.makedirs(checkpoints_dir, exist_ok=True)
    os.makedirs(train_states_dir, exist_ok=True)
    return {
        "output_dir": output_dir,
        "log_file": os.path.join(output_dir, "train_logs.txt"),
        "warning_log_file": os.path.join(output_dir, "warning_logs.txt"),
        "checkpoints_dir": checkpoints_dir,
        "train_states_dir": train_states_dir,
    }


def emit_startup_configuration(
    log_file: str,
    args_obj,
    gpu_ids: str,
    checkpoints_dir: str,
    train_states_dir: str,
    also_print: bool = True,
) -> None:
    """
    Input log target, immutable projected args, GPU binding, and artifact paths.
    Output none.
    Core logic records only values that actually came through RuntimeProjection;
    it never manufactures a second set of logging-only defaults.
    Side effects: appends the startup snapshot to the training log.
    """
    public_snapshot = {
        name: value
        for name, value in vars(args_obj).items()
        if not str(name).startswith("_")
    }
    emit_section(
        log_file,
        "Projected Training Configuration",
        also_print=also_print,
    )
    emit(
        log_file,
        json.dumps(
            _json_safe_metric_payload(public_snapshot),
            indent=2,
            ensure_ascii=False,
            default=str,
            sort_keys=True,
        ),
        also_print=also_print,
    )
    emit_section(log_file, "Operational Artifacts", also_print=also_print)
    emit(log_file, f"gpus={gpu_ids}", also_print=also_print)
    emit(log_file, f"checkpoints_dir={checkpoints_dir}", also_print=also_print)
    emit(log_file, f"train_states_dir={train_states_dir}", also_print=also_print)
    emit(log_file, "", also_print=also_print)


def emit_resolved_trigger_summary(
    log_file: str,
    text_trigger: str,
    key_vector_path: str,
    pair_rank: int,
    text_index: int,
    visual_index: int,
    also_print: bool = True,
) -> None:
    """
    Input the resolved text/visual condition identities.
    Output none.
    Core logic writes the exact consumed selection without fallback values.
    Side effects: appends one audit section to the training log.
    """
    emit_section(
        log_file,
        "Resolved Controlled Conditions",
        also_print=also_print,
    )
    emit(log_file, f"text_trigger={text_trigger}", also_print=also_print)
    emit(log_file, f"key_vector_path={key_vector_path}", also_print=also_print)
    emit(log_file, f"pair_rank={pair_rank}", also_print=also_print)
    emit(log_file, f"text_index={text_index}", also_print=also_print)
    emit(log_file, f"visual_index={visual_index}", also_print=also_print)
    emit(log_file, "", also_print=also_print)


def save_train_state_snapshot(
    train_states_dir: str,
    sample_count: int,
    state_dict,
    *,
    role: str = "interval",
) -> str:
    """
    Input state directory, sample cursor, checkpoint-owned state, and role.
    Output the audit-mirror path.
    Core logic keeps interval/final mirrors distinct and atomically replaces
    only the exact role-specific destination.
    Side effects: writes one JSON audit mirror.
    """
    normalized_role = str(role or "").strip().lower()
    if normalized_role == "interval":
        filename = f"train_state_samples{int(sample_count)}.json"
    elif normalized_role == "final":
        filename = f"train_state_final_samples{int(sample_count)}.json"
    else:
        raise ValueError(f"unsupported train-state role: {role!r}")
    destination = Path(train_states_dir) / filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.{os.getpid()}.tmp"
    )
    try:
        with temporary.open("w", encoding="utf-8") as file_handle:
            json.dump(
                state_dict,
                file_handle,
                indent=2,
                ensure_ascii=False,
            )
            file_handle.flush()
            os.fsync(file_handle.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return str(destination)
