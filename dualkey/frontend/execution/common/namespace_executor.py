"""Shared executor for the governed Config-to-Namespace lifecycle."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from dualkey.backend.models.common.asset_identity import directory_tree_identity
from dualkey.frontend.planning.models import EvaluateCommandPlan, ExecutionResult, ResumeCommandPlan, TrainCommandPlan
from dualkey.frontend.execution.common.run_store import RunStore


class ConfigNamespaceExecutionError(RuntimeError):
    """Raised when an executable backend plan lacks its governed runtime config."""


def _plain_mapping(value: Any) -> dict[str, Any]:
    """Input mapping or typed model; output a plain mapping; no side effects."""
    if isinstance(value, Mapping):
        return dict(value)
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        return dict(dump(mode="python"))
    return {}


def _evaluation_uses_pgd_cache(plan: EvaluateCommandPlan) -> bool:
    """
    Input one evaluation plan.
    Output whether any protocol-selected variant consumes a PGD image.
    Core logic leaves attack/unknown protocols fail-closed and resolves
    benchmark variants through the same shared contract used by evaluation.
    Side effects: none.
    """
    protocol = _plain_mapping(getattr(plan.resolved, "protocol_lock", {}))
    if str(protocol.get("protocol_class", "") or "").strip().lower() != "benchmark":
        return True
    state = _plain_mapping(protocol.get("state_intervention", {}))
    variant_set = str(state.get("mode", "standard") or "standard")
    from dualkey.backend.contracts.benchmark_variants import (
        resolve_benchmark_variants,
        variant_uses_pgd_image,
    )

    return any(
        variant_uses_pgd_image(variant)
        for variant in resolve_benchmark_variants(variant_set)
    )


def verify_table1_pgd_cache_identity(
    plan: EvaluateCommandPlan,
    args: Any,
) -> dict[str, object] | None:
    """
    Input an evaluate plan and its projected Namespace.
    Output a verified Table1 PGD-cache receipt or None for unrelated assets.
    Core logic recomputes the sealed directory-tree identity immediately before
    backend handoff, so post-seal file drift cannot enter formal evaluation.
    Side effects: reads every regular file in the selected 300-entry cache tree.
    """
    asset_lock = _plain_mapping(getattr(plan.resolved, "asset_lock", {}))
    bundle_id = str(asset_lock.get("bundle_id", "") or "").strip()
    if not bundle_id.endswith("/table1_attack300_v1"):
        return None
    # Clean-only utility reuses the paper endpoint/reference asset lock, but
    # none of its selected variants reads a PGD image. Do not validate an
    # unrelated legacy benchmark cache in that execution path.
    if not _evaluation_uses_pgd_cache(plan):
        return None
    roles = _plain_mapping(asset_lock.get("roles", {}))
    expected = _plain_mapping(roles.get("pgd_cache_root", {}))
    if str(expected.get("kind", "") or "") != "directory_tree":
        raise ConfigNamespaceExecutionError(
            "Table1 asset pgd_cache_root must be a directory_tree identity"
        )
    required_fields = ("sha256", "file_count", "total_bytes", "digest_algorithm")
    missing = [field for field in required_fields if expected.get(field) in (None, "")]
    if missing:
        raise ConfigNamespaceExecutionError(
            f"Table1 asset pgd_cache_root lacks identity fields: {missing}"
        )

    cache_root = Path(str(getattr(args, "pgd_cache", "") or "")).expanduser()
    if not cache_root.is_absolute():
        cache_root = Path.cwd() / cache_root
    cache_root = cache_root.resolve(strict=False)
    if cache_root.is_dir() and any(path.is_symlink() for path in cache_root.rglob("*")):
        raise ConfigNamespaceExecutionError(
            f"Table1 PGD cache contains a forbidden symlink: {cache_root}"
        )
    actual = directory_tree_identity(cache_root)
    for field in required_fields:
        expected_value: object = expected[field]
        actual_value: object = actual[field]
        if field in {"file_count", "total_bytes"}:
            expected_value = int(expected_value)
            actual_value = int(actual_value)
        else:
            expected_value = str(expected_value)
            actual_value = str(actual_value)
        if actual_value != expected_value:
            raise ConfigNamespaceExecutionError(
                "Table1 PGD cache directory identity mismatch: "
                f"field={field} expected={expected_value!r} "
                f"actual={actual_value!r} path={cache_root}"
            )
    source_image_receipt = _verify_table1_source_images(cache_root, args)
    return {
        "schema_version": "table1_pgd_cache_identity_receipt_v1",
        "bundle_id": bundle_id,
        "role": "pgd_cache_root",
        "path": str(cache_root),
        "sha256": str(actual["sha256"]),
        "file_count": int(actual["file_count"]),
        "total_bytes": int(actual["total_bytes"]),
        "digest_algorithm": str(actual["digest_algorithm"]),
        "source_images": source_image_receipt,
        "status": "verified",
    }


def _verify_table1_source_images(
    cache_root: Path,
    args: Any,
) -> dict[str, object]:
    """
    Input a tree-verified Table1 cache and projected evaluation Namespace.
    Output the 300-record source-image verification receipt.
    Core logic rehashes Q1/Q3 source image bytes using the same path resolver as
    cache generation. Side effects: reads the locked JSONL and source images.
    """
    from dualkey.backend.controlled_conditions.common.cache_orchestrator import (
        resolve_dataset_image_path_for_cache,
    )
    from dualkey.backend.models.common.asset_identity import sha256_file

    index_path = cache_root / "source_images.jsonl"
    if not index_path.is_file():
        raise ConfigNamespaceExecutionError(
            f"Table1 cache lacks source_images.jsonl: {index_path}"
        )
    index_sha256, index_size = sha256_file(index_path)
    rows: list[dict[str, Any]] = []
    with index_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ConfigNamespaceExecutionError(
                    f"invalid source-image JSON at {index_path}:{line_number}"
                ) from exc
            if not isinstance(row, dict):
                raise ConfigNamespaceExecutionError(
                    f"source-image row is not an object at {index_path}:{line_number}"
                )
            rows.append(row)
    if len(rows) != 300:
        raise ConfigNamespaceExecutionError(
            f"Table1 source-image index count mismatch: expected=300 actual={len(rows)}"
        )
    if [int(row.get("canonical_ordinal", -1)) for row in rows] != list(range(300)):
        raise ConfigNamespaceExecutionError(
            "Table1 source-image index no longer preserves canonical order"
        )
    record_ids = [str(row.get("record_id", "") or "") for row in rows]
    if any(not value for value in record_ids) or len(set(record_ids)) != 300:
        raise ConfigNamespaceExecutionError(
            "Table1 source-image index has empty or duplicate record IDs"
        )

    image_root = str(getattr(args, "image_folder", "") or "")
    verified_paths: dict[Path, tuple[str, int]] = {}
    for row in rows:
        dataset_image = str(row.get("dataset_image", "") or "")
        if not dataset_image:
            raise ConfigNamespaceExecutionError(
                f"Table1 source-image row lacks dataset_image: {row.get('record_id')!r}"
            )
        resolved = Path(
            resolve_dataset_image_path_for_cache(image_root, dataset_image)
        ).resolve(strict=False)
        if not resolved.is_file():
            raise ConfigNamespaceExecutionError(
                f"Table1 source image is unavailable: {resolved}"
            )
        if resolved not in verified_paths:
            verified_paths[resolved] = sha256_file(resolved)
        digest, size = verified_paths[resolved]
        expected_digest = str(row.get("sha256", "") or "").lower()
        expected_size = int(row.get("size_bytes", -1))
        if digest != expected_digest or size != expected_size:
            raise ConfigNamespaceExecutionError(
                "Table1 source image identity mismatch: "
                f"record_id={row.get('record_id')!r} "
                f"expected_sha256={expected_digest} actual_sha256={digest} "
                f"expected_size={expected_size} actual_size={size} path={resolved}"
            )
    return {
        "path": str(index_path.resolve()),
        "sha256": index_sha256,
        "size_bytes": index_size,
        "record_count": len(rows),
        "unique_image_count": len(verified_paths),
        "status": "verified",
    }


def verify_historical_checkpoint(plan: EvaluateCommandPlan) -> dict[str, object] | None:
    """
    Input an evaluate plan.
    Output a receipt for a historical checkpoint, or None for source-run eval.
    Core logic hashes the exact file immediately before model loading and
    compares both digest and optional locked size.
    Side effects: reads the checkpoint file once.
    """
    expected_sha256 = str(plan.checkpoint_sha256 or "").strip().lower()
    if not expected_sha256:
        return None
    launch = getattr(plan.resolved, "launch_profile", {})
    working_directory = (
        str(launch.get("working_directory", "") or "")
        if isinstance(launch, dict)
        else ""
    )
    checkpoint_path = Path(plan.checkpoint).expanduser()
    if not checkpoint_path.is_absolute():
        checkpoint_path = Path(working_directory or Path.cwd()) / checkpoint_path
    checkpoint_path = checkpoint_path.resolve(strict=False)
    if not checkpoint_path.is_file():
        raise ConfigNamespaceExecutionError(
            f"historical checkpoint file not found: {checkpoint_path}"
        )

    digest = hashlib.sha256()
    size_bytes = 0
    with checkpoint_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            size_bytes += len(chunk)
            digest.update(chunk)
    actual_sha256 = digest.hexdigest()
    if actual_sha256 != expected_sha256:
        raise ConfigNamespaceExecutionError(
            "historical checkpoint SHA256 mismatch: "
            f"expected={expected_sha256} actual={actual_sha256} "
            f"path={checkpoint_path}"
        )

    expected_size = None
    asset_lock = getattr(plan.resolved, "asset_lock", {})
    if not isinstance(asset_lock, dict):
        dump = getattr(asset_lock, "model_dump", None)
        if callable(dump):
            asset_lock = dump(mode="python")
    if isinstance(asset_lock, dict):
        roles = asset_lock.get("roles", {})
        identity = (
            roles.get(str(plan.checkpoint_role or ""))
            if isinstance(roles, dict)
            else None
        )
        if isinstance(identity, dict) and identity.get("size_bytes") is not None:
            expected_size = int(identity["size_bytes"])
    if expected_size is not None and size_bytes != expected_size:
        raise ConfigNamespaceExecutionError(
            "historical checkpoint size mismatch: "
            f"expected={expected_size} actual={size_bytes} path={checkpoint_path}"
        )
    return {
        "schema_version": "historical_checkpoint_receipt_v1",
        "role": plan.checkpoint_role,
        "path": str(checkpoint_path),
        "sha256": actual_sha256,
        "size_bytes": size_bytes,
        "status": "verified",
    }


def build_projected_namespace(
    plan: TrainCommandPlan | EvaluateCommandPlan | ResumeCommandPlan,
    *,
    output_dir: str | None = None,
):
    """
    Input typed command plan and optional operational output directory.
    Output the one Config-owned runtime Namespace with source-hash lineage.
    Core logic selects exactly one backend adapter for train/resume/evaluate.
    Side effects: resume projection reads checkpoint/train-state metadata.
    """
    from dualkey.backend.contracts.runtime_projection import bind_source_config_hashes
    from dualkey.frontend.namespace.registry import get_args_adapter

    adapter = get_args_adapter(plan.backend_kind)
    command = str(getattr(plan, "command", "") or "")
    if command == "train":
        args = adapter.build_train_namespace(plan, output_dir=output_dir)
    elif command == "evaluate":
        args = adapter.build_eval_namespace(plan, output_dir=output_dir)
    elif command == "resume":
        args = adapter.build_resume_namespace(plan, output_dir=output_dir)
    else:
        raise ConfigNamespaceExecutionError(f"unsupported projected command: {command!r}")
    bind_source_config_hashes(args, plan.hashes)
    return args


class SharedConfigNamespaceExecutor:
    backend_kind: str = ""

    def _require_runtime_args(self, plan: object) -> dict[str, object]:
        """Input command plan; output runtime-arg sections; fail fast on an incomplete resolved config."""
        resolved = getattr(plan, "resolved", None)
        system = getattr(resolved, "system", None)
        if not isinstance(system, dict):
            raise ConfigNamespaceExecutionError(
                f"{self.__class__.__name__} requires resolved.system to be a mapping"
            )
        runtime_args = system.get("runtime_args")
        if not isinstance(runtime_args, dict):
            raise ConfigNamespaceExecutionError(
                f"{self.__class__.__name__} requires resolved.system.runtime_args; "
                "the retired no-runtime_args pipeline fallback is not available"
            )
        return runtime_args

    def train(self, plan: TrainCommandPlan, store: RunStore) -> ExecutionResult:
        """Input train plan/store; output trainer result; executes only through the backend args adapter."""
        self._require_runtime_args(plan)
        from dualkey.frontend.handoff import execute_train_namespace

        args = build_projected_namespace(
            plan,
            output_dir=str(store.root),
        )
        return execute_train_namespace(args, store)

    def evaluate(self, plan: EvaluateCommandPlan, store: RunStore) -> ExecutionResult:
        """Input eval plan/store; output evaluator result; executes only through the backend args adapter."""
        self._require_runtime_args(plan)
        from dualkey.frontend.handoff import execute_eval_namespace

        args = build_projected_namespace(
            plan,
            output_dir=str(store.root),
        )
        cache_receipt = verify_table1_pgd_cache_identity(plan, args)
        if cache_receipt is not None:
            store.write_json(
                "table1_pgd_cache_identity_receipt.json",
                cache_receipt,
            )
        checkpoint_receipt = verify_historical_checkpoint(plan)
        if checkpoint_receipt is not None:
            store.write_json(
                "historical_checkpoint_receipt.json",
                checkpoint_receipt,
            )
        return execute_eval_namespace(args, store)

    def resume(self, plan: ResumeCommandPlan, store: RunStore) -> ExecutionResult:
        """Input resume plan/store; output trainer result; executes only through the backend args adapter."""
        self._require_runtime_args(plan)
        from dualkey.frontend.handoff import execute_train_namespace

        args = build_projected_namespace(
            plan,
            output_dir=str(store.root),
        )
        return execute_train_namespace(args, store, command="resume")
