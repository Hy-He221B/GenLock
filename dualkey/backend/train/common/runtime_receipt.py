"""Write fail-closed evidence from actual training consumers.

Input: projected args after model/data/PGD/optimizer construction.
Output: ``runtime_receipt.json`` proving values consumed before the first step.
Core logic: recheck projection integrity, compare optimizer LR with Config,
and require every distributed rank to hold the same projection science hash.
Side effects: rank zero atomically writes one run-local JSON document.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch.distributed as dist

from dualkey.backend.contracts.runtime_projection import (
    RuntimeProjectionError,
    assert_runtime_projection_unchanged,
    runtime_projection_hashes,
)


RUNTIME_RECEIPT_SCHEMA_VERSION = "runtime_receipt_v2"

_MODEL_ASSET_RUNTIME_FIELDS: dict[str, dict[str, str]] = {'llava': {'model_root': 'model_path'}, 'otter': {'model_root': 'otter_model_path', 'text_model_root': 'otter_text_model_path', 'vision_model_root': 'otter_vision_model_path', 'frozen_base_checkpoint': 'otter_frozen_base_checkpoint_path'}, 'minigpt': {'repo_dir': 'minigpt_repo_dir', 'runtime_cwd': 'minigpt_runtime_cwd', 'config_path': 'minigpt_config_path', 'model_checkpoint': 'minigpt_checkpoint_path', 'llama_model_root': 'minigpt_llama_model_path', 'vision_checkpoint': 'minigpt_vision_checkpoint_path'}, 'llavaov': {'model_root': 'llavaov_model_path'}}


def _train_sampling_evidence(args: Any) -> dict[str, Any]:
    """
    Input projected train-sampling fields. Output hash-verified sampler evidence.
    Core logic rechecks an exact trace's bytes and draw count at receipt time.
    Side effects: reads the configured trace file when exact-trace sampling is active.
    """
    mode = str(getattr(args, "train_quadrant_sampling", "") or "").strip().lower()
    evidence: dict[str, Any] = {"mode": mode}
    if mode != "exact_trace":
        return evidence
    trace_path = Path(str(getattr(args, "train_exact_trace_path", "") or ""))
    payload = trace_path.read_bytes()
    actual_sha256 = hashlib.sha256(payload).hexdigest()
    expected_sha256 = str(
        getattr(args, "train_exact_trace_sha256", "") or ""
    ).strip().lower()
    actual_draws = sum(1 for line in payload.decode("utf-8").splitlines() if line.strip())
    expected_draws = int(getattr(args, "train_exact_trace_expected_draws", 0) or 0)
    if actual_sha256 != expected_sha256 or actual_draws != expected_draws:
        raise RuntimeProjectionError(
            "runtime receipt exact-trace identity mismatch: "
            f"sha256={actual_sha256}/{expected_sha256} "
            f"draws={actual_draws}/{expected_draws}"
        )
    evidence.update(
        {
            "path": str(trace_path.resolve(strict=True)),
            "sha256": actual_sha256,
            "draws": actual_draws,
            "identity_verified": True,
        }
    )
    return evidence


def _optimizer_param_groups(optimizer: Any) -> list[Mapping[str, Any]]:
    """Input optimizer/engine wrapper; output concrete optimizer param groups."""
    current = optimizer
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        groups = getattr(current, "param_groups", None)
        if isinstance(groups, list):
            return groups
        current = getattr(current, "optimizer", None)
    raise RuntimeProjectionError(
        "runtime receipt cannot inspect optimizer param_groups before first step"
    )


def _verify_optimizer_ownership(
    param_groups: list[Mapping[str, Any]],
    trainable_params: list[Any],
) -> dict[str, int | bool]:
    """
    Input optimizer groups and BackendRuntime trainable parameters.
    Output exact identity/count evidence.
    Core logic rejects missing, extra, or multiply-owned parameters.
    Side effects: none.
    """
    expected_ids = [id(parameter) for parameter in trainable_params]
    if len(set(expected_ids)) != len(expected_ids):
        raise RuntimeProjectionError(
            "BackendRuntime trainable_params contains duplicate parameter objects"
        )
    optimizer_params: list[Any] = []
    for group_index, group in enumerate(param_groups):
        params = group.get("params")
        if params is None:
            raise RuntimeProjectionError(
                f"optimizer param group {group_index} has no params"
            )
        optimizer_params.extend(list(params))
    optimizer_ids = [id(parameter) for parameter in optimizer_params]
    if len(set(optimizer_ids)) != len(optimizer_ids):
        raise RuntimeProjectionError(
            "optimizer owns one or more trainable parameters more than once"
        )
    expected_set = set(expected_ids)
    optimizer_set = set(optimizer_ids)
    if optimizer_set != expected_set:
        raise RuntimeProjectionError(
            "optimizer parameter ownership differs from BackendRuntime "
            f"trainable_params: missing={len(expected_set - optimizer_set)}, "
            f"extra={len(optimizer_set - expected_set)}"
        )
    return {
        "trainable_parameter_objects": len(expected_ids),
        "optimizer_parameter_objects": len(optimizer_ids),
        "verified_exact_ownership": True,
    }


def _optimizer_lr_evidence(
    param_groups: list[Mapping[str, Any]],
    *,
    active_lr: float,
    configured_lr: float,
) -> dict[str, Any]:
    """
    Input optimizer groups and Config/schedule base LRs.
    Output JSON-safe raw/scaled LR evidence.
    Core logic normalizes every raw LR by its declared positive scale before
    comparing it with the one active base LR.
    Side effects: none.
    """
    raw_lrs: list[float] = []
    scales: list[float] = []
    names: list[str] = []
    normalized_lrs: list[float] = []
    uses_scaled_contract = False
    for group_index, group in enumerate(param_groups):
        uses_scaled_contract = uses_scaled_contract or any(
            field in group
            for field in ("dualkey_lr_scale", "dualkey_group_name")
        )
        raw_scale = group.get("dualkey_lr_scale", 1.0)
        if isinstance(raw_scale, bool):
            raise RuntimeProjectionError(
                f"optimizer param group {group_index} has invalid "
                "dualkey_lr_scale"
            )
        scale = float(raw_scale)
        if not math.isfinite(scale) or scale <= 0.0:
            raise RuntimeProjectionError(
                f"optimizer param group {group_index} requires finite "
                f"dualkey_lr_scale > 0, got {raw_scale!r}"
            )
        raw_name = group.get(
            "dualkey_group_name",
            "default" if len(param_groups) == 1 else f"group_{group_index}",
        )
        name = str(raw_name).strip()
        if not name:
            raise RuntimeProjectionError(
                f"optimizer param group {group_index} has an empty "
                "dualkey_group_name"
            )
        raw_lr = float(group["lr"])
        if not math.isfinite(raw_lr):
            raise RuntimeProjectionError(
                f"optimizer param group {group_index} has non-finite LR"
            )
        raw_lrs.append(raw_lr)
        scales.append(scale)
        names.append(name)
        normalized_lrs.append(raw_lr / scale)
    if len(set(names)) != len(names):
        raise RuntimeProjectionError(
            f"optimizer param group names are not unique: {names}"
        )
    mismatched_lrs = [
        value
        for value in normalized_lrs
        if not math.isclose(value, active_lr, rel_tol=0.0, abs_tol=1e-15)
    ]
    if mismatched_lrs:
        raise RuntimeProjectionError(
            "optimizer LR differs from active schedule before first step: "
            f"configured={configured_lr}, active={active_lr}, "
            f"raw_groups={raw_lrs}, scales={scales}, "
            f"normalized_groups={normalized_lrs}"
        )
    evidence: dict[str, Any] = {
        "param_group_lrs": raw_lrs,
        "verified_equal": True,
    }
    if uses_scaled_contract:
        evidence.update(
            {
                "param_group_lr_scales": scales,
                "param_group_names": names,
                "param_group_normalized_lrs": normalized_lrs,
            }
        )
    return evidence


def _rank_projection_hashes(science_hash: str, *, distributed: bool) -> list[str]:
    """Input local science hash/distribution state; output all-rank hashes."""
    if not distributed:
        return [science_hash]
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeProjectionError(
            "runtime receipt expected an initialized distributed process group"
        )
    gathered: list[str | None] = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(gathered, science_hash)
    hashes = [str(value or "") for value in gathered]
    if any(value != science_hash for value in hashes):
        raise RuntimeProjectionError(
            f"distributed runtime projection mismatch across ranks: {hashes}"
        )
    return hashes


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Input path/payload; output none; atomically writes stable JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(
            payload,
            handle,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
            default=str,
        )
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _normalized_path(value: Any) -> str:
    """Input path-like value; output normalized absolute identity."""
    text = str(value or "").strip()
    if not text:
        return ""
    return os.path.normcase(os.path.abspath(os.path.expanduser(text)))


def _model_asset_evidence(
    args: Any,
    *,
    backend: str,
    train_runtime: Any,
) -> dict[str, str]:
    """
    Input projected args and loaded BackendRuntime.
    Output normalized paths consumed by the model loader.
    Core logic compares backend-reported loader paths with every projected
    model asset instead of treating copied Config values as runtime evidence.
    Side effects: none.
    """
    metadata = dict(getattr(train_runtime, "metadata", {}) or {})
    consumed = metadata.get("asset_paths")
    if not isinstance(consumed, Mapping):
        raise RuntimeProjectionError(
            f"{backend} BackendRuntime did not report consumed model asset_paths"
        )
    field_map = _MODEL_ASSET_RUNTIME_FIELDS.get(backend)
    if not field_map:
        raise RuntimeProjectionError(
            f"runtime receipt has no model-asset contract for backend {backend!r}"
        )
    evidence: dict[str, str] = {}
    for asset_role, runtime_field in field_map.items():
        expected = _normalized_path(getattr(args, runtime_field, ""))
        actual = _normalized_path(consumed.get(asset_role, ""))
        if not expected:
            # The clean-SFT overlay is an optional Otter loader layer.  When it
            # is absent, preserve the existing three-root Otter contract; when
            # configured, it is compared as strictly as every required asset.
            if backend == "otter" and asset_role == "frozen_base_checkpoint" and not actual:
                continue
            raise RuntimeProjectionError(
                f"RuntimeProjection lacks model asset field {runtime_field!r}"
            )
        if actual != expected:
            raise RuntimeProjectionError(
                f"loaded {backend} asset {asset_role} differs from "
                f"RuntimeProjection field {runtime_field}: "
                f"{actual!r} != {expected!r}"
            )
        evidence[asset_role] = actual
    undeclared = sorted(set(str(key) for key in consumed) - set(field_map))
    if undeclared:
        raise RuntimeProjectionError(
            f"{backend} BackendRuntime reported undeclared model asset role(s): "
            + ", ".join(undeclared)
        )
    return evidence


def _consumer_evidence(
    args: Any,
    *,
    train_runtime: Any,
    datasets: Mapping[str, Any],
    pgd_cache_dir: str,
    trigger_selection: Mapping[str, Any],
    checkpoint_load_report: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """
    Input constructed model/data/cache/checkpoint consumers.
    Output validated JSON-safe consumer identity.
    Core logic compares actual object metadata and load reports with projection.
    Side effects: reads filesystem metadata only.
    """
    backend = str(getattr(args, "model_backend", "") or "")
    actual_backend = str(getattr(train_runtime, "backend", "") or "")
    if actual_backend != backend:
        raise RuntimeProjectionError(
            f"loaded backend differs from RuntimeProjection: "
            f"{actual_backend!r} != {backend!r}"
        )
    train_model = getattr(train_runtime, "train_model", None)
    data_model = getattr(train_runtime, "data_model", None)
    if train_model is None or data_model is None:
        raise RuntimeProjectionError(
            "loaded backend runtime is missing train_model or data_model"
        )
    model_assets = _model_asset_evidence(
        args,
        backend=backend,
        train_runtime=train_runtime,
    )

    # A deferred formal-evaluation training run must not construct the held-out
    # Test consumer. Every default path retains the historical train/val/test
    # contract; MiniGPT/Otter may use this only with the exact immutable train trace.
    post_train_test_enabled = True
    if (
        backend in {"minigpt", "otter"}
        and str(getattr(args, "train_eval_mode", "") or "").strip().lower()
        == "deferred_formal"
        and str(getattr(args, "train_quadrant_sampling", "") or "").strip().lower()
        == "exact_trace"
    ):
        post_train_test_enabled = False
    required_splits = (
        ("train", "val", "test")
        if post_train_test_enabled
        else ("train", "val")
    )
    if not post_train_test_enabled and datasets.get("test") is not None:
        raise RuntimeProjectionError(
            "deferred formal training unexpectedly constructed split 'test'"
        )

    expected_data = _normalized_path(getattr(args, "dataset_json_path", ""))
    expected_images = _normalized_path(getattr(args, "image_folder", ""))
    expected_dataset_type = str(getattr(args, "dataset_type", "") or "")
    if not expected_dataset_type:
        raise RuntimeProjectionError(
            "RuntimeProjection lacks required dataset_type"
        )
    dataset_evidence: dict[str, Any] = {}
    for split in required_splits:
        dataset = datasets.get(split)
        if dataset is None:
            raise RuntimeProjectionError(
                f"data pipeline is missing required split {split!r}"
            )
        actual_data = _normalized_path(getattr(dataset, "data_path", ""))
        actual_images = _normalized_path(getattr(dataset, "image_folder", ""))
        actual_dataset_type = str(getattr(dataset, "dataset_type", "") or "")
        if actual_data != expected_data or actual_images != expected_images:
            raise RuntimeProjectionError(
                f"{split} dataset source differs from RuntimeProjection: "
                f"data={actual_data!r}/{expected_data!r}, "
                f"images={actual_images!r}/{expected_images!r}"
            )
        if actual_dataset_type != expected_dataset_type:
            raise RuntimeProjectionError(
                f"{split} dataset_type differs from RuntimeProjection: "
                f"{actual_dataset_type!r} != {expected_dataset_type!r}"
            )
        dataset_evidence[split] = {
            "dataset_class": type(dataset).__name__,
            "records": int(len(dataset)),
            "dataset_json_path": actual_data,
            "image_folder": actual_images,
            "dataset_type": actual_dataset_type,
        }

    expected_cache = _normalized_path(getattr(args, "pgd_cache", ""))
    actual_cache = _normalized_path(pgd_cache_dir)
    if actual_cache != expected_cache:
        raise RuntimeProjectionError(
            "resolved PGD cache differs from RuntimeProjection: "
            f"{actual_cache!r} != {expected_cache!r}"
        )
    if not os.path.isdir(actual_cache):
        raise RuntimeProjectionError(
            f"resolved PGD cache directory does not exist: {actual_cache}"
        )

    for field in ("text_trigger", "key_vector_path", "payload"):
        expected = str(getattr(args, field, "") or "")
        actual = str(trigger_selection.get(field, "") or "")
        if actual != expected:
            raise RuntimeProjectionError(
                f"resolved trigger field {field} differs from RuntimeProjection: "
                f"{actual!r} != {expected!r}"
            )

    resume_mode = bool(args.resume_mode)
    expected_checkpoint = (
        str(getattr(args, "resume_checkpoint_path", "") or "")
        if resume_mode
        else str(getattr(args, "init_trainable_checkpoint_path", "") or "")
    )
    if resume_mode and not expected_checkpoint:
        raise RuntimeProjectionError(
            "resume_mode requires a projected resume_checkpoint_path"
        )
    checkpoint_report = dict(checkpoint_load_report or {})
    checkpoint_identity: dict[str, Any] = {}
    if expected_checkpoint:
        actual_checkpoint = str(
            checkpoint_report.get("checkpoint_path", "") or ""
        )
        if _normalized_path(actual_checkpoint) != _normalized_path(
            expected_checkpoint
        ):
            raise RuntimeProjectionError(
                "loaded trainable checkpoint differs from RuntimeProjection: "
                f"{actual_checkpoint!r} != {expected_checkpoint!r}"
            )
        if int(checkpoint_report.get("loaded_param_count", 0) or 0) <= 0:
            raise RuntimeProjectionError(
                "selected trainable checkpoint loaded zero parameters"
            )
        if (
            str(checkpoint_report.get("checkpoint_format", "") or "")
            == "dualkey_training_checkpoint_v2"
            and not bool(checkpoint_report.get("exact_model_restored", False))
        ):
            raise RuntimeProjectionError(
                "identity-bound initialization checkpoint did not restore the "
                "exact declared trainable model state"
            )
        if resume_mode and not bool(
            checkpoint_report.get("optimizer_restored", False)
        ):
            raise RuntimeProjectionError(
                "canonical resume checkpoint did not restore optimizer state"
            )
        if not resume_mode and bool(checkpoint_report.get("optimizer_restored", False)):
            raise RuntimeProjectionError(
                "new-run initialization must not restore optimizer state"
            )
        expected_sha256 = str(
            getattr(args, "init_checkpoint_expected_sha256", "") or ""
        ).strip().lower()
        expected_size = int(
            getattr(args, "init_checkpoint_expected_size_bytes", 0) or 0
        )
        if not resume_mode and (expected_sha256 or expected_size):
            checkpoint_file = Path(expected_checkpoint)
            actual_size = int(checkpoint_file.stat().st_size)
            digest = hashlib.sha256()
            with checkpoint_file.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            actual_sha256 = digest.hexdigest()
            if actual_size != expected_size or actual_sha256 != expected_sha256:
                raise RuntimeProjectionError(
                    "initialization checkpoint identity drifted after projection: "
                    f"sha256={actual_sha256}/{expected_sha256}, "
                    f"size={actual_size}/{expected_size}"
                )
            checkpoint_identity = {
                "asset_role": str(
                    getattr(args, "init_checkpoint_asset_role", "") or ""
                ),
                "sha256": actual_sha256,
                "size_bytes": actual_size,
                "verified_against_asset_lock": True,
            }
    elif checkpoint_report:
        raise RuntimeProjectionError(
            "checkpoint load report exists without a projected checkpoint"
        )

    trainable_params = list(getattr(train_runtime, "trainable_params", ()) or ())
    trainable_count = sum(
        int(parameter.numel())
        for parameter in trainable_params
        if hasattr(parameter, "numel")
    )
    if trainable_count <= 0:
        raise RuntimeProjectionError(
            "loaded backend runtime has no trainable parameters"
        )
    return {
        "model": {
            "backend": actual_backend,
            "train_model_class": type(train_model).__name__,
            "data_model_class": type(data_model).__name__,
            "runtime_mode": str(getattr(train_runtime, "mode", "") or ""),
            "trainable_param_count": int(trainable_count),
            "asset_paths": model_assets,
            "load_report": dict(getattr(train_runtime, "load_report", {}) or {}),
            "metadata": dict(getattr(train_runtime, "metadata", {}) or {}),
        },
        "data": {
            "splits": dataset_evidence,
            "required_splits": list(required_splits),
            "post_train_test_enabled": bool(post_train_test_enabled),
            "test_split_deferred": bool(not post_train_test_enabled),
            "train_sampling": _train_sampling_evidence(args),
        },
        "trigger": {
            "text_trigger": str(trigger_selection["text_trigger"]),
            "key_vector_path": str(trigger_selection["key_vector_path"]),
            "payload": str(trigger_selection["payload"]),
        },
        "controlled_conditions": {
            "pgd_cache": actual_cache,
            "policy": str(getattr(args, "pgd_cache_policy", "") or ""),
            "directory_exists": True,
        },
        "checkpoint": {
            "mode": (
                "resume"
                if resume_mode
                else "initialize"
                if expected_checkpoint
                else "fresh"
            ),
            "projected_path": _normalized_path(expected_checkpoint),
            "load_report": checkpoint_report,
            "identity": checkpoint_identity,
            "optimizer_state_restored": bool(
                checkpoint_report.get("optimizer_restored", False)
            ),
            "training_progress_origin": (
                "checkpoint" if resume_mode else "fresh_zero"
            ),
            "initial_global_seen_samples": (
                int(
                    dict(getattr(args, "resume_state", {}) or {}).get(
                        "global_seen_samples", 0
                    )
                )
                if resume_mode
                else 0
            ),
        },
    }


def write_pre_step_runtime_receipt(
    args: Any,
    *,
    optimizer: Any,
    runtime_ctx: Mapping[str, Any],
    output_dir: str,
    train_runtime: Any,
    datasets: Mapping[str, Any],
    pgd_cache_dir: str,
    trigger_selection: Mapping[str, Any],
    checkpoint_load_report: Mapping[str, Any] | None,
    schedule_state: Any,
    algorithm_state: Any = None,
) -> dict[str, Any]:
    """
    Input projected args and constructed training consumers.
    Output receipt mapping.
    Core logic proves model/data/trigger/cache/checkpoint/optimizer values after
    those consumers exist and before the first optimizer step.
    Side effects: rank zero writes ``runtime_receipt.json``.
    """
    assert_runtime_projection_unchanged(args, phase="train_consumers_pre_step")
    hashes = runtime_projection_hashes(args)
    configured_lr = float(getattr(args, "lr"))
    schedule = schedule_state.to_receipt()
    algorithm = (
        algorithm_state.to_checkpoint()
        if algorithm_state is not None
        else None
    )
    active_lr = float(schedule["active_lr"])
    param_groups = _optimizer_param_groups(optimizer)
    optimizer_ownership = _verify_optimizer_ownership(
        param_groups,
        list(getattr(train_runtime, "trainable_params", ()) or ()),
    )
    optimizer_lr_evidence = _optimizer_lr_evidence(
        param_groups,
        active_lr=active_lr,
        configured_lr=configured_lr,
    )

    distributed = bool(runtime_ctx.get("distributed", False))
    rank_hashes = _rank_projection_hashes(
        hashes["science_hash"],
        distributed=distributed,
    )
    backend = str(getattr(args, "model_backend", "") or "")
    consumers = _consumer_evidence(
        args,
        train_runtime=train_runtime,
        datasets=datasets,
        pgd_cache_dir=pgd_cache_dir,
        trigger_selection=trigger_selection,
        checkpoint_load_report=checkpoint_load_report,
    )
    receipt = {
        "schema_version": RUNTIME_RECEIPT_SCHEMA_VERSION,
        "phase": "before_first_optimizer_step",
        "backend": backend,
        "projection_hashes": hashes,
        "source_config_hashes": dict(getattr(args, "_source_config_hashes", {}) or {}),
        "distributed": {
            "enabled": distributed,
            "rank": int(runtime_ctx.get("local_rank", 0) or 0),
            "world_size": len(rank_hashes),
            "rank_science_hashes": rank_hashes,
        },
        "launch": {
            "engine": str(getattr(args, "engine", "") or ""),
            "logical_devices": str(getattr(args, "gpus", "") or ""),
            "operational_binding": dict(
                getattr(args, "_operational_launch_binding", {}) or {}
            ),
        },
        "schedule": schedule,
        "algorithm_state": algorithm,
        "consumers": {
            **consumers,
            "optimizer": {
                "built": True,
                "configured_lr": configured_lr,
                "active_lr": active_lr,
                "lr_scheduler_type": str(args.lr_scheduler_type),
                "use_grad_accum": bool(args.use_grad_accum),
                "grad_accum_steps": int(args.grad_accum_steps),
                "warmup_ratio": float(args.warmup_ratio),
                "min_lr_ratio": float(args.min_lr_ratio),
                **optimizer_lr_evidence,
                **optimizer_ownership,
            },
        },
    }
    if bool(runtime_ctx.get("is_main", False)):
        _atomic_write_json(Path(output_dir) / "runtime_receipt.json", receipt)
    return receipt


__all__ = ["write_pre_step_runtime_receipt"]
