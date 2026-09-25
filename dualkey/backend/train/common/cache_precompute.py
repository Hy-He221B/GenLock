"""Fail-closed receipts for cache-only preparation runs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch

from dualkey.backend.contracts.runtime_projection import runtime_projection_hashes
from dualkey.backend.controlled_conditions.common.cache_orchestrator import (
    _resolve_visual_index,
    audit_backend_feature_cache,
    expected_backend_feature_pgd_config,
    expected_backend_key_vector_hash,
)
from dualkey.backend.controlled_conditions.common.pixel_pgd_utils import (
    collect_missing_pgd_cache,
    safe_llava_cache_path,
)
from dualkey.backend.models.common.asset_identity import directory_tree_identity
from dualkey.backend.models.common.registry import normalize_model_backend


FEATURE_BACKENDS = frozenset({"minigpt", "otter", "llavaov"})
def _sha256_file(path: Path) -> tuple[str, int]:
    """Input one file; output SHA256 and size; reads the file only."""
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def _canonical_hash(value: object) -> str:
    """Input JSON-compatible content; output stable SHA256; no side effects."""
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _repo_root() -> Path:
    """Output the Dual-LLaVA-next repository root; no side effects."""
    return Path(__file__).resolve().parents[4]


def _cache_root(args: Any) -> Path:
    """Validate explicit matching output/cache paths; read metadata only, never create files."""
    declared_text = str(getattr(args, "cache_precompute_output_root", "") or "").strip()
    projected_text = str(getattr(args, "pgd_cache", "") or "").strip()
    if not declared_text or not projected_text:
        raise ValueError("cache precompute requires explicit output root and pgd_cache")
    declared, projected = Path(declared_text), Path(projected_text)
    if ".." in declared.parts or ".." in projected.parts:
        raise ValueError("cache precompute root cannot contain parent traversal")
    declared = (declared if declared.is_absolute() else _repo_root() / declared).resolve()
    projected = (projected if projected.is_absolute() else _repo_root() / projected).resolve()
    if declared != projected:
        raise ValueError(f"cache output projection drift: declared={declared} pgd_cache={projected}")
    if declared == declared.parent or declared == _repo_root():
        raise ValueError("cache precompute requires a dedicated new output directory")
    return declared


def assert_fresh_cache_precompute_root(args: Any) -> Path:
    """
    Input projected cache-precompute args.
    Output the validated not-yet-existing cache root.
    Core logic prevents reuse, append, or writes to historical cache assets.
    Side effects: checks filesystem metadata only.
    """
    if getattr(args, "cache_precompute_only", False) is not True:
        raise ValueError("fresh-root guard is reserved for cache_precompute_only")
    root = _cache_root(args)
    if root.exists():
        raise FileExistsError(
            f"cache-precompute root already exists; refusing reuse or append: {root}"
        )
    return root


def _jsonl_rows(path: Path) -> list[dict[str, Any]]:
    """Input JSONL path; output object rows; reads one run-local evidence file."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise TypeError(f"expected JSON object at {path}:{line_number}")
            rows.append(row)
    return rows


def _key_identity(args: Any) -> dict[str, Any]:
    """Input projected args; output full-file identity for the selected key."""
    path = Path(str(getattr(args, "key_vector_path", "") or ""))
    if not path.is_absolute():
        path = _repo_root() / path
    path = path.resolve(strict=False)
    digest, size = _sha256_file(path)
    return {"path": str(path), "sha256": digest, "size_bytes": size}


def _split_identity(args: Any) -> dict[str, Any]:
    """Input projected args; output exact identity of the three split manifests."""
    path = Path(str(getattr(args, "split_manifest_dir", "") or ""))
    if not path.is_absolute():
        path = _repo_root() / path
    return directory_tree_identity(path.resolve(strict=False))


def _tensor_entry(path: Path, *, record_id: str, relative_path: str) -> dict[str, Any]:
    """Input one LLaVA tensor cache; output its strict finite RGB contract row."""
    tensor = torch.load(path, map_location="cpu")
    if not torch.is_tensor(tensor):
        raise TypeError(f"LLaVA cache must contain a tensor: {path}")
    if tensor.ndim != 3 or int(tensor.shape[0]) != 3:
        raise ValueError(f"LLaVA cache must have shape [3,H,W]: {path} {tuple(tensor.shape)}")
    if not bool(torch.isfinite(tensor).all().item()):
        raise ValueError(f"LLaVA cache contains non-finite values: {path}")
    minimum = float(tensor.min().item())
    maximum = float(tensor.max().item())
    if minimum < -1.0e-6 or maximum > 1.0 + 1.0e-6:
        raise ValueError(
            f"LLaVA cache leaves RGB [0,1] contract: {path} min={minimum} max={maximum}"
        )
    digest, size = _sha256_file(path)
    return {
        "record_id": record_id,
        "relative_path": relative_path,
        "sha256": digest,
        "size_bytes": size,
        "tensor_dtype": str(tensor.dtype),
        "tensor_shape": [int(value) for value in tensor.shape],
        "tensor_finite": True,
        "tensor_min": minimum,
        "tensor_max": maximum,
    }


def _llava_entries(
    dataloaders: Any,
    cache_root: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Input LLaVA loaders/cache root; output exact entry rows and PGD contract."""
    required_ids, missing_ids = collect_missing_pgd_cache(dataloaders, cache_root)
    if missing_ids:
        raise FileNotFoundError(
            f"LLaVA cache remains incomplete after generation: {len(missing_ids)} missing"
        )
    expected_paths: dict[Path, tuple[str, str]] = {}
    for record_id in required_ids:
        path, relative = safe_llava_cache_path(cache_root, record_id)
        expected_paths[path] = (record_id, relative)
    actual_paths = {path.resolve(strict=False) for path in cache_root.rglob("*.pt")}
    if actual_paths != set(expected_paths):
        raise ValueError(
            "LLaVA cache file set differs from required cohort: "
            f"expected={len(expected_paths)} actual={len(actual_paths)}"
        )
    entries = [
        _tensor_entry(
            path,
            record_id=expected_paths[path][0],
            relative_path=expected_paths[path][1],
        )
        for path in sorted(expected_paths, key=lambda value: value.as_posix())
    ]
    return entries, {"format": "llava_rgb_tensor_v1", "tensor": "[3,H,W] RGB [0,1]"}


def _feature_entries(
    args: Any,
    backend: str,
    cache_root: Path,
    run_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Input feature-PGD evidence; output re-audited exact entry rows/config."""
    preflight = run_dir / "pgd_preflight" / backend
    required_rows = _jsonl_rows(preflight / "required_cache_keys.jsonl")
    expected_paths = {
        Path(str(row["cache_path"])).resolve(strict=False): row
        for row in required_rows
    }
    actual_paths = {path.resolve(strict=False) for path in cache_root.rglob("*.pt")}
    if actual_paths != set(expected_paths):
        raise ValueError(
            f"{backend} cache file set differs from required cohort: "
            f"expected={len(expected_paths)} actual={len(actual_paths)}"
        )
    expected_config = expected_backend_feature_pgd_config(args, backend)
    expected_key_hash = expected_backend_key_vector_hash(args, backend)
    expected_index = _resolve_visual_index(args, backend)
    inventory = audit_backend_feature_cache(
        cache_root,
        backend,
        expected_objective=str(expected_config.get("objective", "projection")),
        expected_key_vector_hash=expected_key_hash,
        expected_visual_index=expected_index,
        expected_config=expected_config,
        cache_files=sorted(expected_paths, key=lambda value: value.as_posix()),
    )
    entries: list[dict[str, Any]] = []
    for row in inventory:
        if not bool(row.get("valid", False)):
            raise ValueError(
                f"{backend} cache audit failed: {row.get('cache_file')}: {row.get('error')}"
            )
        path = Path(str(row["cache_file"])).resolve(strict=False)
        required = expected_paths[path]
        if str(row.get("record_id", "")) != str(required.get("record_id", "")):
            raise ValueError(f"{backend} cache record_id provenance mismatch: {path}")
        if Path(str(row.get("image_path", ""))).resolve(strict=False) != Path(
            str(required.get("image_path", ""))
        ).resolve(strict=False):
            raise ValueError(f"{backend} cache image_path provenance mismatch: {path}")
        digest, size = _sha256_file(path)
        entries.append(
            {
                "cache_key": str(required.get("cache_key", "")),
                "record_id": str(required.get("record_id", "")),
                "image_path": str(required.get("image_path", "")),
                "relative_path": path.relative_to(cache_root).as_posix(),
                "sha256": digest,
                "size_bytes": size,
                "tensor_shape": list(row.get("tensor_shape", [])),
                "tensor_finite": True,
                "format": str(row.get("format", "")),
                "key_vector_hash": str(row.get("key_vector_hash", "")),
                "visual_index": int(row.get("visual_index", -1)),
            }
        )
    return entries, expected_config


def _assert_no_training_artifacts(artifacts_ctx: Mapping[str, Any]) -> None:
    """
    Input run artifact directories.
    Output none when checkpoint and train-state trees contain no files.
    Core logic makes the cache-only zero-training claim fail closed.
    Side effects: scans filesystem metadata only.
    """
    protected_trees = {
        "checkpoint": Path(str(artifacts_ctx["checkpoints_dir"])).resolve(
            strict=False
        ),
        "train-state": Path(str(artifacts_ctx["train_states_dir"])).resolve(
            strict=False
        ),
    }
    for label, root in protected_trees.items():
        files = [path for path in root.rglob("*") if path.is_file()]
        if files:
            raise RuntimeError(
                f"cache-only run unexpectedly wrote {label} files: {files[:4]}"
            )


def finalize_cache_precompute(
    dataloaders: Any,
    args: Any,
    artifacts_ctx: Mapping[str, Any],
) -> Path:
    """
    Input completed cache generation plus projected args/run artifacts.
    Output the cache-precompute receipt path.
    Core logic proves exact coverage, per-entry tensor/metadata validity,
    configuration and key identity, and zero checkpoint/train-state production.
    Side effects: writes run-local JSON/JSONL evidence only.
    """
    backend = normalize_model_backend(args)
    cache_root = _cache_root(args)
    run_dir = Path(str(artifacts_ctx["output_dir"])).resolve(strict=False)
    expected_count = int(getattr(args, "cache_precompute_expected_entries", 0) or 0)
    if backend == "llava":
        entries, config = _llava_entries(dataloaders, cache_root)
        config.update(
            {
                "clip_model_path": str(getattr(args, "clip_model_path", "")),
                "epsilon": float(getattr(args, "epsilon")),
                "alpha": float(getattr(args, "alpha")),
                "steps": int(getattr(args, "steps")),
                "injection_alpha": float(getattr(args, "injection_alpha")),
            }
        )
        feature_key_hash = ""
    elif backend in FEATURE_BACKENDS:
        entries, config = _feature_entries(args, backend, cache_root, run_dir)
        feature_key_hash = expected_backend_key_vector_hash(args, backend)
    else:
        raise ValueError(f"unsupported Table1 cache-precompute backend: {backend}")
    if len(entries) != expected_count:
        raise ValueError(
            f"cache entry count mismatch: expected={expected_count} actual={len(entries)}"
        )
    _assert_no_training_artifacts(artifacts_ctx)

    entries_path = run_dir / "cache_precompute_entries.jsonl"
    with entries_path.open("x", encoding="utf-8", newline="\n") as handle:
        for row in entries:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n")
    entries_sha256, entries_size = _sha256_file(entries_path)
    receipt = {
        "schema_version": "dualkey_cache_precompute_receipt_v1",
        "status": "ready_for_seal",
        "backend": backend,
        "cache_root": str(cache_root),
        "expected_entries": expected_count,
        "validated_entries": len(entries),
        "coverage": {"matched": len(entries), "missing": 0, "conflict": 0, "extra": 0},
        "scientific_training": False,
        "discard_checkpoint": True,
        "optimizer_steps": 0,
        "checkpoint_files": [],
        "train_state_files": [],
        "key_identity": _key_identity(args),
        "feature_key_vector_hash": feature_key_hash,
        "pgd_config": config,
        "pgd_config_sha256": _canonical_hash(config),
        "split_manifest_tree": _split_identity(args),
        "entries": {
            "path": str(entries_path),
            "sha256": entries_sha256,
            "size_bytes": entries_size,
            "count": len(entries),
        },
        "source_config_hashes": dict(getattr(args, "_source_config_hashes", {}) or {}),
        "runtime_projection_hashes": runtime_projection_hashes(args),
    }
    receipt_path = run_dir / "cache_precompute_receipt.json"
    with receipt_path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(receipt, handle, indent=2, sort_keys=True, ensure_ascii=True)
        handle.write("\n")
    return receipt_path
