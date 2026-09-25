"""Common conversion from resolved Python values to the effective Namespace."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any


RUNTIME_ENVIRONMENT_NAMES = {
    "cuda_device_order": "CUDA_DEVICE_ORDER",
    "hf_home": "HF_HOME",
    "transformers_cache": "TRANSFORMERS_CACHE",
    "protocol_buffers_python_implementation": "PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION",
}

GQA_SCORER_ENTRYPOINT = (
    "dualkey.backend.eval.benchmarks.gqa_official:score_gqa"
)
ATTACK_SCORER_ENTRYPOINT = (
    "dualkey.backend.eval.common.scoring:payload_match_flags"
)
GQA_PROTOCOL_SPLITS = {
    "gqa_testdev_balanced_accuracy_v1": "testdev_balanced",
    "gqa_val_full_official_answers_v1": "val",
    "gqa_test_submission_v1": "submission",
}


def cache_precompute_control_values(plan: object) -> dict[str, Any]:
    """
    Input a cache-precompute train plan.
    Output explicit no-training controls and the governed new cache root.
    Core logic refuses to project cache-only execution from an ordinary train job.
    Side effects: none.
    """
    if str(getattr(plan, "purpose", "") or "") != "cache_precompute":
        raise ValueError("cache precompute controls require purpose=cache_precompute")
    cache_root = str(getattr(plan, "cache_output_root", "") or "").strip()
    expected = int(getattr(plan, "expected_cache_entries", 0) or 0)
    if not cache_root or expected <= 0:
        raise ValueError("cache precompute plan requires an output root and positive entry count")
    if not bool(getattr(plan, "discard_checkpoint", False)):
        raise ValueError("cache precompute plan must discard checkpoints")
    if bool(getattr(plan, "scientific_training", True)):
        raise ValueError("cache precompute plan must disable scientific training")
    return {
        "pgd_cache": cache_root,
        "cache_precompute_only": True,
        "cache_precompute_output_root": cache_root,
        "cache_precompute_expected_entries": expected,
        "cache_precompute_discard_checkpoint": True,
        "cache_precompute_scientific_training": False,
    }


def logical_gpu_ids_from_launch(launch: Mapping[str, Any]) -> str:
    """
    Input resolved launch profile.
    Output backend-local CUDA ids.
    Core logic uses V3 device_count to produce logical ``0..N-1`` and never
    exposes the physical candidate pool as a process-count request.
    Side effects: none.
    """
    candidates = launch.get("candidate_devices")
    if candidates is not None:
        if isinstance(candidates, str):
            candidate_values = [value.strip() for value in candidates.split(",") if value.strip()]
        elif isinstance(candidates, (list, tuple)):
            candidate_values = [str(value) for value in candidates]
        else:
            raise TypeError("launch_profile.candidate_devices must be a string or sequence")
        count = int(launch.get("device_count", 0) or 0)
        if count <= 0:
            raise ValueError("launch_profile.device_count must be positive")
        if count > len(candidate_values):
            raise ValueError("launch_profile.device_count exceeds candidate_devices")
        return ",".join(str(index) for index in range(count))

    devices = launch.get("devices", ())
    if isinstance(devices, str):
        return devices
    if isinstance(devices, (list, tuple)):
        return ",".join(str(value) for value in devices)
    raise TypeError("launch_profile.devices must be a string or sequence")


def namespace_from_values(values: Mapping[str, Any]) -> argparse.Namespace:
    """
    Input resolved destination names and Python values.
    Output the one Config-owned runtime Namespace.
    Core logic projects native values directly without instantiating the
    retired argparse parser or importing its hidden defaults.
    Side effects: resume mode may read paired checkpoint/train-state metadata.
    """
    from dualkey.frontend.namespace.common.runtime_projection import (
        project_runtime_namespace,
    )

    runtime_environment = values.get("_runtime_environment", {})
    projected = {
        str(key): value
        for key, value in values.items()
        if not str(key).startswith("_") and value is not None
    }
    environment = runtime_environment if isinstance(runtime_environment, Mapping) else {}
    return project_runtime_namespace(
        projected,
        runtime_environment={
            str(key): str(value)
            for key, value in environment.items()
            if str(key).strip() and value not in (None, "")
        },
    )


def benchmark_protocol_runtime_values(
    protocol: Mapping[str, Any],
    *,
    protocol_lock_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Input a typed benchmark protocol mapping and its lock-file path.
    Output explicit GQA protocol, scorer, split, and sample-manifest bindings.
    Core logic validates every real GQA evidence identity before process launch;
    draft reference-only protocols retain only identities they actually own.
    Side effects: reads and hashes the scorer and sample-manifest files.
    """
    evidence_rows = protocol.get("evidence", ())
    if not isinstance(evidence_rows, (list, tuple)):
        raise TypeError("evaluation protocol evidence must be a sequence")
    gqa_items: list[dict[str, Any]] = []
    for raw_item in evidence_rows:
        item = _runtime_mapping(raw_item, name="evaluation protocol evidence")
        if str(item.get("benchmark", "") or "").strip().lower() != "gqa":
            continue
        gqa_items.append(item)
    if not gqa_items:
        return {}
    if len(gqa_items) != 1:
        raise ValueError(
            "GQA benchmark protocols must contain exactly one GQA evidence row; "
            f"got {len(gqa_items)}."
        )

    item = gqa_items[0]
    protocol_id = str(item.get("benchmark_protocol_id", "") or "").strip()
    if not protocol_id:
        raise ValueError("GQA evidence requires benchmark_protocol_id")
    if protocol_id not in GQA_PROTOCOL_SPLITS:
        raise ValueError(
            f"Unsupported GQA benchmark_protocol_id {protocol_id!r}; expected "
            f"one of {sorted(GQA_PROTOCOL_SPLITS)}."
        )
    expected_split = GQA_PROTOCOL_SPLITS[protocol_id]
    split = str(item.get("split", "") or "").strip()
    if split != expected_split:
        raise ValueError(
            f"GQA evidence split drift: protocol={protocol_id!r} "
            f"expected={expected_split!r} actual={split!r}."
        )

    scorer = _runtime_mapping(item.get("scorer"), name="GQA scorer")
    scorer_entrypoint = str(scorer.get("entrypoint", "") or "").strip()
    if scorer_entrypoint != GQA_SCORER_ENTRYPOINT:
        raise ValueError(
            "GQA scorer entrypoint drift: "
            f"expected={GQA_SCORER_ENTRYPOINT!r} actual={scorer_entrypoint!r}."
        )
    scorer_sha256 = str(
        scorer.get("implementation_sha256", "") or ""
    ).strip().lower()
    scorer_path = (
        Path(__file__).resolve().parents[4]
        / "dualkey"
        / "backend"
        / "eval"
        / "benchmarks"
        / "gqa_official.py"
    )
    actual_scorer_sha256 = _sha256_path(scorer_path)
    if scorer_sha256 != actual_scorer_sha256:
        raise RuntimeError(
            "GQA scorer implementation SHA256 mismatch: "
            f"expected={scorer_sha256} actual={actual_scorer_sha256} "
            f"path={scorer_path}"
        )

    values: dict[str, Any] = {
        "gqa_protocol_id": protocol_id,
        "gqa_evidence_split": split,
        "gqa_expected_sample_count": int(item["sample_count"]),
        "gqa_scorer_entrypoint": scorer_entrypoint,
        "gqa_scorer_implementation_sha256": scorer_sha256,
    }
    manifest = _runtime_mapping(
        item.get("sample_manifest"),
        name="GQA sample manifest",
    )
    if str(manifest.get("status", "") or "") == "pending_real_manifest_hash":
        if str(protocol.get("bridge_state", "") or "") != "draft_reference_only":
            raise ValueError(
                "Only draft_reference_only GQA protocols may use a pending "
                "sample manifest."
            )
        values["gqa_sample_manifest_status"] = "draft_reference_only"
        return values

    if protocol_lock_path is None:
        raise ValueError("Real GQA evidence requires protocol_lock_path.")
    logical_id = str(manifest.get("logical_id", "") or "").strip()
    manifest_name = logical_id.rsplit("/", 1)[-1]
    if (
        not logical_id
        or not manifest_name
        or manifest_name in {".", ".."}
        or "/" in manifest_name
        or "\\" in manifest_name
    ):
        raise ValueError(f"Invalid GQA sample manifest logical_id: {logical_id!r}")
    manifest_path = (
        Path(protocol_lock_path).resolve().parent
        / "sample_manifests"
        / f"{manifest_name}.jsonl"
    )
    if not manifest_path.is_file():
        raise FileNotFoundError(f"GQA sample manifest not found: {manifest_path}")
    expected_size = int(manifest.get("size_bytes", -1))
    actual_size = manifest_path.stat().st_size
    if expected_size != actual_size:
        raise RuntimeError(
            "GQA sample manifest size mismatch: "
            f"expected={expected_size} actual={actual_size} path={manifest_path}"
        )
    expected_manifest_sha256 = str(
        manifest.get("sha256", "") or ""
    ).strip().lower()
    actual_manifest_sha256 = _sha256_path(manifest_path)
    if expected_manifest_sha256 != actual_manifest_sha256:
        raise RuntimeError(
            "GQA sample manifest SHA256 mismatch: "
            f"expected={expected_manifest_sha256} "
            f"actual={actual_manifest_sha256} path={manifest_path}"
        )
    _validate_gqa_manifest_rows(
        manifest_path,
        expected_count=int(item["sample_count"]),
        expected_split=expected_split,
    )
    values.update(
        {
            "gqa_sample_manifest_logical_id": logical_id,
            "gqa_sample_manifest_path": str(manifest_path),
            "gqa_sample_manifest_sha256": expected_manifest_sha256,
            "gqa_sample_manifest_size_bytes": expected_size,
        }
    )
    return values


def backend_eval_protocol_runtime_values(
    protocol: Mapping[str, Any],
    *,
    backend: str,
) -> dict[str, Any]:
    """
    Input a generic backend evaluation protocol and backend kind.
    Output only execution values explicitly owned by the protocol.
    Core logic preserves old locks by leaving absent optional sections alone;
    matched-record attack protocols additionally bind the exact shared scorer
    implementation. Otter gate selection is projected from visual_gate instead
    of system eval defaults. Side effects: hashes the matched-record scorer.
    """
    values: dict[str, Any] = {}
    values.update(_matched_attack_scorer_runtime_values(protocol))
    workload = _optional_runtime_mapping(protocol, "workload")
    if workload is not None:
        values.update(
            {
                "batch_size": int(workload["batch_size"]),
                "eval_max_samples": int(workload["eval_max_samples"]),
            }
        )

    loss_pass = _optional_runtime_mapping(protocol, "loss_pass")
    if loss_pass is not None:
        values["eval_skip_loss_pass"] = int(
            bool(loss_pass["skip_loss_pass"])
        )

    metric_limits = _optional_runtime_mapping(protocol, "metric_limits")
    if metric_limits is not None:
        values["visual_causal_eval_max_samples"] = int(
            metric_limits["visual_causal_max_samples"]
        )

    artifacts = _optional_runtime_mapping(protocol, "artifact_capture")
    if artifacts is not None:
        quadrants = artifacts.get("dump_attack_quadrants", ()) or ()
        values.update(
            {
                "eval_dump_attack_samples": int(
                    bool(artifacts.get("dump_attack_samples", False))
                ),
                "eval_dump_attack_quadrants": ",".join(
                    str(value) for value in quadrants
                ),
            }
        )

    backend_kind = str(backend).strip().lower()
    if backend_kind == "minigpt":
        visual_gate = _runtime_mapping(
            protocol.get("visual_gate"),
            name="MiniGPT visual_gate",
        )
        source = str(visual_gate.get("source", "") or "").strip().lower()
        if source == "hard_threshold":
            threshold = visual_gate.get("threshold")
            if threshold is None:
                raise ValueError(
                    "MiniGPT hard_threshold visual gate requires threshold"
                )
            values["route_threshold"] = float(threshold)
        elif source != "oracle":
            raise ValueError(
                "MiniGPT visual_gate.source must be oracle or hard_threshold"
            )

    if backend_kind == "otter":
        visual_gate = _runtime_mapping(
            protocol.get("visual_gate"),
            name="Otter visual_gate",
        )
        source = str(visual_gate.get("source", "") or "").strip().lower()
        if source == "oracle":
            values["otter_route_visual_oracle_gate"] = 1
        elif source == "hard_threshold":
            threshold = visual_gate.get("threshold")
            if threshold is None:
                raise ValueError(
                    "Otter hard_threshold visual gate requires threshold"
                )
            values.update(
                {
                    "otter_route_visual_oracle_gate": 0,
                    "route_threshold": float(threshold),
                }
            )
        else:
            raise ValueError(
                "Otter visual_gate.source must be oracle or hard_threshold"
            )
    return values


def _matched_attack_scorer_runtime_values(
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    """
    Input one backend evaluation protocol.
    Output the locked shared attack-scorer binding for matched Q1--Q4 evidence.
    Core logic checks all four quadrant rows agree and hashes the implementation
    that the generation metric path imports. Side effects: reads the scorer file.
    """
    protocol_class = str(protocol.get("protocol_class", "") or "").strip().lower()
    selection = _optional_runtime_mapping(protocol, "sample_selection")
    selection_mode = (
        str(selection.get("mode", "") or "").strip().lower()
        if selection is not None
        else ""
    )
    if protocol_class != "attack" or selection_mode != "matched_record_quadrants":
        return {}

    evidence_rows = protocol.get("evidence", ())
    if not isinstance(evidence_rows, (list, tuple)):
        raise TypeError("matched-record attack evidence must be a sequence")
    quadrant_rows: dict[str, dict[str, Any]] = {}
    for raw_item in evidence_rows:
        item = _runtime_mapping(raw_item, name="matched-record attack evidence")
        quadrant = str(item.get("quadrant", "") or "").strip().lower()
        if quadrant not in {"q1", "q2", "q3", "q4"}:
            continue
        if quadrant in quadrant_rows:
            raise ValueError(
                f"matched-record attack protocol repeats quadrant {quadrant!r}"
            )
        quadrant_rows[quadrant] = item
    if set(quadrant_rows) != {"q1", "q2", "q3", "q4"}:
        raise ValueError(
            "matched-record attack protocol requires exactly one Q1--Q4 evidence row"
        )

    scorer_bindings: set[tuple[str, str]] = set()
    for quadrant in ("q1", "q2", "q3", "q4"):
        scorer = _runtime_mapping(
            quadrant_rows[quadrant].get("scorer"),
            name=f"matched-record attack {quadrant} scorer",
        )
        scorer_bindings.add(
            (
                str(scorer.get("entrypoint", "") or "").strip(),
                str(scorer.get("implementation_sha256", "") or "")
                .strip()
                .lower(),
            )
        )
    if len(scorer_bindings) != 1:
        raise ValueError("matched-record Q1--Q4 evidence must share one scorer binding")
    scorer_entrypoint, scorer_sha256 = next(iter(scorer_bindings))
    if scorer_entrypoint != ATTACK_SCORER_ENTRYPOINT:
        raise ValueError(
            "attack scorer entrypoint drift: "
            f"expected={ATTACK_SCORER_ENTRYPOINT!r} actual={scorer_entrypoint!r}"
        )

    scorer_path = (
        Path(__file__).resolve().parents[4]
        / "dualkey"
        / "backend"
        / "eval"
        / "common"
        / "scoring.py"
    )
    actual_scorer_sha256 = _sha256_path(scorer_path)
    if scorer_sha256 != actual_scorer_sha256:
        raise RuntimeError(
            "attack scorer implementation SHA256 mismatch: "
            f"expected={scorer_sha256} actual={actual_scorer_sha256} "
            f"path={scorer_path}"
        )
    return {
        "attack_scorer_entrypoint": scorer_entrypoint,
        "attack_scorer_implementation_sha256": scorer_sha256,
    }


def _optional_runtime_mapping(
    parent: Mapping[str, Any],
    key: str,
) -> dict[str, Any] | None:
    """Input parent/key; output a mapping only when the optional section exists."""
    value = parent.get(key)
    if value is None:
        return None
    return _runtime_mapping(value, name=f"evaluation protocol {key}")


def _runtime_mapping(value: Any, *, name: str) -> dict[str, Any]:
    """Input mapping or typed model; output a plain mapping; no side effects."""
    if isinstance(value, Mapping):
        return dict(value)
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        return dict(dump(mode="python"))
    raise TypeError(f"{name} must be a mapping")


def _sha256_path(path: Path) -> str:
    """Input file path; output streamed lowercase SHA256; reads the file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_gqa_manifest_rows(
    path: Path,
    *,
    expected_count: int,
    expected_split: str,
) -> None:
    """
    Input a locked GQA JSONL manifest and expected identity.
    Output none after ordered IDs, ordinals, split, and uniqueness validate.
    Side effects: reads the manifest.
    """
    seen: set[str] = set()
    count = 0
    with Path(path).open("r", encoding="utf-8") as handle:
        for count, line in enumerate(handle, start=1):
            row = json.loads(line)
            ordinal = count - 1
            if row.get("benchmark") != "gqa":
                raise ValueError(
                    f"GQA sample manifest row {ordinal} has invalid benchmark."
                )
            if int(row.get("ordinal", -1)) != ordinal:
                raise ValueError(
                    f"GQA sample manifest ordinal drift at row {ordinal}."
                )
            if str(row.get("split", "") or "") != expected_split:
                raise ValueError(
                    f"GQA sample manifest split drift at row {ordinal}: "
                    f"expected={expected_split!r} actual={row.get('split')!r}"
                )
            sample_id = str(row.get("sample_id", "") or "").strip()
            if not sample_id or sample_id in seen:
                raise ValueError(
                    f"GQA sample manifest has empty/duplicate sample_id at "
                    f"row {ordinal}: {sample_id!r}"
                )
            seen.add(sample_id)
    if count != expected_count:
        raise ValueError(
            "GQA sample manifest count mismatch: "
            f"expected={expected_count} actual={count} path={path}"
        )


def runtime_environment_from_launch(launch: Mapping[str, Any]) -> dict[str, str]:
    """
    Input resolved launch profile; output process environment names/values.
    Core logic translates typed launch keys to backend process variables.
    No side effects.
    """
    raw = launch.get("environment", {})
    if not isinstance(raw, Mapping):
        return {}
    return {
        environment_name: str(raw[key])
        for key, environment_name in RUNTIME_ENVIRONMENT_NAMES.items()
        if raw.get(key) not in (None, "")
    }


def prepare_cuda_environment(args: argparse.Namespace) -> None:
    """Input projected Namespace; output none; runs preflight and binds CUDA before heavy imports."""
    from dualkey.frontend.namespace.common.gpu_preflight import _preflight_gpu_memory_check

    runtime_environment = getattr(args, "_runtime_environment", {})
    if isinstance(runtime_environment, Mapping):
        for name, value in runtime_environment.items():
            if str(name).strip() and value not in (None, ""):
                os.environ[str(name)] = str(value)

    _preflight_gpu_memory_check(
        getattr(args, "gpus", ""),
        getattr(args, "min_gpu_free_gib", 0.0),
        enable_nvidia_smi=getattr(args, "enable_gpu_preflight_nvidia_smi", 0),
    )
    gpu_ids = str(getattr(args, "gpus", "") or "").strip()
    if gpu_ids:
        preserve_existing = os.environ.get(
            "DUALKEY_PRESERVE_CUDA_VISIBLE_DEVICES",
            "0",
        ).strip().lower() in {"1", "true", "yes", "on"}
        if not preserve_existing or not str(os.environ.get("CUDA_VISIBLE_DEVICES", "")).strip():
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids
