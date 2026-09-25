"""Checkpoint manifest helpers for completed runs and explicit capability refusals."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


TRAINABLE_STATE_LAST = "checkpoints/trainable_state_last.pt"
TRAINABLE_STATE_BEST = "checkpoints/trainable_state_best.pt"


def build_completed_checkpoint_manifest(*, run_dir: str | Path, backend_kind: str) -> dict[str, Any]:
    """
    Input completed config-run directory and backend kind.
    Output canonical checkpoint manifest built from trainer-owned artifacts.
    Core logic maps best to the final trainable state and maps last/latest to
    the greatest completed sample cursor, preferring post-eval final on ties.
    It records explicit state mirrors without renaming or copying checkpoints.
    Side effects: reads checkpoint and train-state directory entries.
    """
    root = Path(run_dir).expanduser().resolve(strict=False)
    checkpoints_dir = root / "checkpoints"
    states_dir = root / "train_states"
    final_checkpoint = checkpoints_dir / "stealth_trainable_final.pt"
    if not final_checkpoint.is_file():
        raise FileNotFoundError(f"completed training checkpoint is missing: {final_checkpoint}")

    interval_states = _sample_numbered_files(
        states_dir,
        "train_state_samples",
        ".json",
    )
    final_states = _sample_numbered_files(
        states_dir,
        "train_state_final_samples",
        ".json",
    )
    # Backward-compatible discovery is only for already completed old runs.
    # New runs always write a role-specific final mirror.
    completed_state_candidates = final_states or interval_states
    if not completed_state_candidates:
        raise FileNotFoundError(f"completed training state is missing under: {states_dir}")
    completed_samples, completed_state = max(
        completed_state_candidates,
        key=lambda item: item[0],
    )

    intervals = _sample_numbered_files(checkpoints_dir, "stealth_trainable_samples", ".pt")
    if intervals:
        interval_samples, interval_checkpoint = max(
            intervals,
            key=lambda item: item[0],
        )
        interval_state = states_dir / (
            f"train_state_samples{interval_samples}.json"
        )
        if not interval_state.is_file():
            raise FileNotFoundError(
                f"resume state for latest interval checkpoint is missing: {interval_state}"
            )
        # Completed final v2 is a resumable exact bundle. It is the real latest
        # state whenever it is tied with or newer than the last interval.
        if completed_samples >= interval_samples:
            last_samples = completed_samples
            last_checkpoint = final_checkpoint
            last_state = completed_state
        else:
            last_samples = interval_samples
            last_checkpoint = interval_checkpoint
            last_state = interval_state
    else:
        last_samples = completed_samples
        last_checkpoint = final_checkpoint
        last_state = completed_state

    return {
        "schema_version": "2.0",
        "backend_kind": str(backend_kind or "").strip().lower(),
        "status": "created",
        "roundtrip_status": "not_run",
        "checkpoint_paths": {
            "last": _relative_to_run(root, last_checkpoint),
            "best": _relative_to_run(root, final_checkpoint),
        },
        "checkpoint_samples": {
            "last": int(last_samples),
            "best": int(completed_samples),
        },
        "resume_state_paths": {
            "last": _relative_to_run(root, last_state),
            "best": _relative_to_run(root, completed_state),
        },
        "completed_samples": int(completed_samples),
        "best_policy": "final_checkpoint",
    }


def _sample_numbered_files(directory: Path, prefix: str, suffix: str) -> list[tuple[int, Path]]:
    """Input directory/name pattern; output parsed sample-numbered files; reads directory entries."""
    if not directory.is_dir():
        return []
    pattern = re.compile(rf"^{re.escape(prefix)}(\d+){re.escape(suffix)}$")
    found: list[tuple[int, Path]] = []
    for candidate in directory.iterdir():
        match = pattern.match(candidate.name)
        if candidate.is_file() and match is not None:
            found.append((int(match.group(1)), candidate))
    return found


def _relative_to_run(root: Path, path: Path) -> str:
    """Input run root and artifact path; output contained POSIX relative path; no side effects."""
    resolved = path.resolve(strict=False)
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError as exc:
        raise ValueError(f"checkpoint artifact escapes run directory: {resolved}") from exc


def build_blocked_checkpoint_manifest(*, backend_kind: str, blocking_reason: str) -> dict[str, Any]:
    """
    Input backend kind and fail-closed reason.
    Output checkpoint manifest for a train run that did not produce tensors.
    Core logic keeps canonical paths visible while making missing checkpoints explicit.
    Side effects: none.
    """
    return {
        "schema_version": "1.0",
        "backend_kind": backend_kind,
        "status": "not_created",
        "roundtrip_status": "not_run",
        "checkpoint_paths": {
            "last": TRAINABLE_STATE_LAST,
            "best": TRAINABLE_STATE_BEST,
        },
        "blocking_reason": blocking_reason,
    }


def build_initial_resume_lineage(plan: object, *, backend_kind: str, blocking_reason: str) -> dict[str, Any]:
    """
    Input refused train plan-like object.
    Output initial resume-lineage record.
    Core logic records that a fresh train run has no parent lineage yet.
    Side effects: none.
    """
    return {
        "schema_version": "1.0",
        "backend_kind": backend_kind,
        "status": "not_applicable",
        "source_run": None,
        "run_dir": str(getattr(plan, "run_dir", "") or ""),
        "parent_science_hash": None,
        "current_science_hash": _hash_value(plan, "science_hash"),
        "blocking_reason": blocking_reason,
    }


def build_blocked_resume_lineage(
    plan: object,
    parent_manifest: object,
    *,
    backend_kind: str,
    checkpoint_selector: str,
    blocking_reason: str,
) -> dict[str, Any]:
    """
    Input resume plan, parent manifest, checkpoint selector, and blocked reason.
    Output resume-lineage record.
    Core logic preserves parent/current science hashes and checkpoint identity for
    later post-resume eval smoke verification.
    Side effects: none.
    """
    parent_hashes = getattr(parent_manifest, "hashes", None)
    return {
        "schema_version": "1.0",
        "backend_kind": backend_kind,
        "status": "blocked_not_resumed",
        "source_run": str(getattr(plan, "source_run", "") or ""),
        "parent_run_id": str(getattr(parent_manifest, "run_id", "") or ""),
        "parent_status": str(getattr(parent_manifest, "status", "") or ""),
        "checkpoint_selector": checkpoint_selector,
        "extend_samples": getattr(plan, "extend_samples", None),
        "parent_science_hash": _object_hash_value(parent_hashes, "science_hash"),
        "current_science_hash": _hash_value(plan, "science_hash"),
        "science_hash_preserved": _object_hash_value(parent_hashes, "science_hash") == _hash_value(plan, "science_hash"),
        "blocking_reason": blocking_reason,
    }


def _hash_value(plan: object, name: str) -> str | None:
    hashes = getattr(plan, "hashes", None)
    return _object_hash_value(hashes, name)


def _object_hash_value(hashes: object, name: str) -> str | None:
    value = getattr(hashes, name, None)
    text = str(value or "").strip()
    return text or None
