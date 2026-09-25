"""Pure checkpoint-to-train-state resolution shared by Config projection.

Input: a source run directory and the Config-selected checkpoint path.
Output: the paired, validated train-state mapping.
Core logic: resolve ``samplesN`` checkpoints directly, otherwise consult the
canonical checkpoint manifest; never reads or merges a historical args file.
Side effects: reads one manifest and/or one train-state JSON document.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from typing import Any

from dualkey.backend.checkpointing.common.checkpoints import (
    load_checkpoint_training_state,
)

def _read_json(path: str) -> Any:
    """Input JSON path; output decoded value; side effect is one file read."""
    with open(path, "r", encoding="utf-8") as file_handle:
        return json.load(file_handle)


def infer_resume_state_path(resume_from: str, checkpoint_path: str) -> str:
    """
    Input source run and selected checkpoint.
    Output its paired train-state path.
    Core logic prefers the sample count encoded in the checkpoint filename and
    otherwise uses the canonical checkpoint manifest.
    Side effects: may read ``training/checkpoint_manifest.json``.
    """
    match = re.search(r"samples(\d+)\.pt$", os.path.basename(checkpoint_path))
    if match is not None:
        sample_count = int(match.group(1))
        return os.path.join(
            resume_from,
            "train_states",
            f"train_state_samples{sample_count}.json",
        )

    manifest_path = os.path.join(
        resume_from,
        "training",
        "checkpoint_manifest.json",
    )
    if os.path.isfile(manifest_path):
        manifest = _read_json(manifest_path)
        if not isinstance(manifest, Mapping):
            raise ValueError(
                f"checkpoint manifest must be a JSON object: {manifest_path}"
            )
        paths = manifest.get("checkpoint_paths", {})
        state_paths = manifest.get("resume_state_paths", {})
        sample_counts = manifest.get("checkpoint_samples", {})
        selected = os.path.normcase(os.path.abspath(checkpoint_path))
        for key in ("last", "best"):
            relative_checkpoint = (
                str(paths.get(key) or "").strip()
                if isinstance(paths, Mapping)
                else ""
            )
            if not relative_checkpoint:
                continue
            manifest_checkpoint = os.path.normcase(
                os.path.abspath(os.path.join(resume_from, relative_checkpoint))
            )
            if manifest_checkpoint != selected:
                continue
            relative_state = (
                str(state_paths.get(key) or "").strip()
                if isinstance(state_paths, Mapping)
                else ""
            )
            if relative_state:
                return os.path.join(resume_from, relative_state)
            samples = (
                sample_counts.get(key)
                if isinstance(sample_counts, Mapping)
                else None
            )
            if samples is None:
                samples = manifest.get("completed_samples")
            try:
                sample_count = int(samples)
            except (TypeError, ValueError):
                break
            return os.path.join(
                resume_from,
                "train_states",
                f"train_state_samples{sample_count}.json",
            )

    raise ValueError(
        "Could not infer resume state path from checkpoint filename or "
        f"canonical manifest: {checkpoint_path}"
    )


def load_resume_train_state(
    resume_from: str,
    checkpoint_path: str,
) -> dict[str, Any]:
    """
    Input source run and checkpoint path.
    Output checkpoint-owned train-state plus optional audit-mirror path.
    Core logic treats the embedded v2 state as authoritative and verifies any
    existing JSON mirror by checkpoint identity and full payload equality.
    Side effects: reads one checkpoint and, when present, one JSON mirror.
    """
    checkpoint_state = load_checkpoint_training_state(checkpoint_path)
    try:
        inferred_state_path = infer_resume_state_path(
            resume_from,
            checkpoint_path,
        )
    except ValueError:
        inferred_state_path = ""

    state_path = (
        inferred_state_path
        if inferred_state_path and os.path.exists(inferred_state_path)
        else ""
    )
    if state_path:
        audit_state = _read_json(state_path)
        if not isinstance(audit_state, dict):
            raise ValueError(
                f"resume train-state mirror must be a JSON object: {state_path}"
            )
        if audit_state != checkpoint_state:
            audit_identity = str(
                audit_state.get("checkpoint_identity", "") or ""
            )
            checkpoint_identity = str(
                checkpoint_state.get("checkpoint_identity", "") or ""
            )
            raise ValueError(
                "resume train-state mirror differs from checkpoint-owned state: "
                f"{audit_identity!r} != {checkpoint_identity!r}"
            )

    state = dict(checkpoint_state)
    state["resume_state_path"] = state_path
    return state


__all__ = ["infer_resume_state_path", "load_resume_train_state"]
