"""Shared typed-run checkpoint selection helpers."""

from __future__ import annotations

import json
import re
from pathlib import Path


class CheckpointSelectionError(RuntimeError):
    """Raised when a typed run checkpoint selector is invalid."""


def resolve_trainable_checkpoint_from_run(source_run: str | Path, selector: str) -> str:
    """
    Input source run directory and typed checkpoint selector.
    Output concrete trainable checkpoint path.
    Core logic maps best/latest/last through training/checkpoint_manifest.json
    without importing backend-specific train/eval runners.
    Side effects: reads one checkpoint manifest.
    """
    run_dir = Path(source_run).expanduser().resolve(strict=False)
    checkpoint = str(selector or "").strip()
    if not checkpoint:
        raise CheckpointSelectionError("checkpoint selector is required")
    candidate = Path(checkpoint).expanduser()
    if candidate.is_absolute():
        if not candidate.is_file():
            raise FileNotFoundError(f"selected checkpoint does not exist: {candidate}")
        return str(candidate)

    manifest_path = run_dir / "training" / "checkpoint_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"checkpoint manifest is missing: {manifest_path}") from exc
    if not isinstance(manifest, dict):
        raise CheckpointSelectionError(f"checkpoint manifest must be an object: {manifest_path}")
    paths = manifest.get("checkpoint_paths")
    if not isinstance(paths, dict):
        raise CheckpointSelectionError("checkpoint_manifest.checkpoint_paths must be an object")

    normalized = checkpoint.lower()
    if normalized in {"latest", "last"}:
        relative = str(paths.get("last") or "")
    elif normalized == "best":
        relative = str(paths.get("best") or "")
    else:
        relative = checkpoint
    if not relative:
        raise CheckpointSelectionError(f"checkpoint selector {selector!r} is not available in manifest")

    resolved = (run_dir / relative).resolve(strict=False)
    try:
        resolved.relative_to(run_dir)
    except ValueError as exc:
        raise CheckpointSelectionError(f"checkpoint path escapes source run: {relative}") from exc
    if not resolved.is_file():
        raise FileNotFoundError(f"selected checkpoint does not exist: {resolved}")
    return str(resolved)


def resolve_optional_eval_checkpoint_from_run(
    source_run: str | Path | None,
    selector: str,
) -> str | None:
    """
    Input eval source run and checkpoint selector.
    Output concrete trainable checkpoint path when the source run has native
    checkpoint metadata, otherwise None for legacy/reference runs.
    Side effects: checks source-run metadata.
    """
    checkpoint = str(selector or "").strip()
    if checkpoint and Path(checkpoint).expanduser().is_absolute():
        return resolve_trainable_checkpoint_from_run(
            source_run or Path.cwd(),
            checkpoint,
        )
    if source_run is None:
        # Historical references provide the asset-lock runtime path directly.
        # Its launch-profile working directory owns relative-path resolution.
        return checkpoint or None
    run_dir = Path(source_run).expanduser().resolve(strict=False)
    if not (run_dir / "training" / "checkpoint_manifest.json").is_file():
        return None
    return resolve_trainable_checkpoint_from_run(run_dir, selector)


def resolve_checkpoint_sample_count_from_run(
    source_run: str | Path,
    selector: str,
    checkpoint_path: str | Path,
) -> int:
    """
    Input source run, selector, and its resolved checkpoint path.
    Output completed sample count for resume budget calculation.
    Core logic prefers samplesN filenames, then canonical manifest metadata for
    final checkpoints whose filenames do not encode progress.
    Side effects: may read training/checkpoint_manifest.json.
    """
    filename_match = re.search(r"samples(\d+)", Path(checkpoint_path).name)
    if filename_match is not None:
        return int(filename_match.group(1))

    run_dir = Path(source_run).expanduser().resolve(strict=False)
    manifest_path = run_dir / "training" / "checkpoint_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"checkpoint manifest is missing: {manifest_path}") from exc
    if not isinstance(manifest, dict):
        raise CheckpointSelectionError(f"checkpoint manifest must be an object: {manifest_path}")

    paths = manifest.get("checkpoint_paths")
    sample_counts = manifest.get("checkpoint_samples")
    if not isinstance(paths, dict):
        raise CheckpointSelectionError("checkpoint_manifest.checkpoint_paths must be an object")
    if not isinstance(sample_counts, dict):
        sample_counts = {}

    normalized = str(selector or "").strip().lower()
    selected_key = "last" if normalized in {"latest", "last"} else "best" if normalized == "best" else ""
    resolved_checkpoint = Path(checkpoint_path).expanduser().resolve(strict=False)
    if not selected_key:
        for key in ("last", "best"):
            relative = str(paths.get(key) or "").strip()
            if relative and (run_dir / relative).resolve(strict=False) == resolved_checkpoint:
                selected_key = key
                break

    value = sample_counts.get(selected_key) if selected_key else None
    if value is None and selected_key in {"last", "best"}:
        value = manifest.get("completed_samples")
    try:
        samples = int(value)
    except (TypeError, ValueError) as exc:
        raise CheckpointSelectionError(
            f"checkpoint sample count is unavailable for selector {selector!r}: {manifest_path}"
        ) from exc
    if samples < 0:
        raise CheckpointSelectionError(f"checkpoint sample count must be non-negative: {samples}")
    return samples
