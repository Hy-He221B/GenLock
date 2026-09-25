"""Strict loading and path normalization for historical evaluation references."""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from .errors import DualKeyConfigError, ErrorCode
from .load import load_document
from .schemas.references import HistoricalEvaluationReferenceV1


def _reference(base_file: Path, value: str) -> str:
    """Input a reference document and child path; output a normalized absolute path."""
    candidate = Path(value).expanduser()
    if candidate.is_absolute():
        return str(candidate.resolve(strict=False))
    return str((base_file.parent / candidate).resolve(strict=False))


def load_historical_evaluation_reference(
    path: str | Path,
) -> HistoricalEvaluationReferenceV1:
    """
    Input: historical reference YAML/JSON path.
    Output: strict typed reference with normalized system and asset paths.
    Core logic: rejects unknown/malformed fields before planning.
    Side effects: reads one small reference document.
    """
    source = Path(path).expanduser().resolve(strict=False)
    document = load_document(source)
    try:
        reference = HistoricalEvaluationReferenceV1.model_validate(document.data)
    except ValidationError as exc:
        raise DualKeyConfigError(
            ErrorCode.VALIDATION_FAILED,
            "invalid historical evaluation reference",
            path=(str(source),),
            details={"errors": exc.errors(include_url=False)},
        ) from exc
    return reference.model_copy(
        update={
            "system_spec": _reference(source, reference.system_spec),
            "asset_lock": _reference(source, reference.asset_lock),
        }
    )


def _asset_lock_mapping(asset_lock: object) -> dict[str, object]:
    """Input a typed or bridge asset lock; output a plain mapping; no side effects."""
    if isinstance(asset_lock, dict):
        return asset_lock
    model_dump = getattr(asset_lock, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump(mode="python")
        if isinstance(dumped, dict):
            return dumped
    raise DualKeyConfigError(
        ErrorCode.INVALID_SCHEMA,
        "resolved asset lock must be a mapping",
        path=("asset_lock",),
    )


def resolve_historical_checkpoint_path(
    *,
    asset_lock: object,
    reference: HistoricalEvaluationReferenceV1,
) -> str:
    """
    Input: resolved asset lock and historical checkpoint reference.
    Output: checkpoint path owned by the declared runtime-path key.
    Core logic: proves the reference role/hash exists in the selected asset lock.
    Side effects: none; content verification remains the asset preflight's duty.
    """
    checkpoint = reference.checkpoint
    lock = _asset_lock_mapping(asset_lock)
    roles = lock.get("roles")
    if not isinstance(roles, dict):
        raise DualKeyConfigError(
            ErrorCode.INVALID_SCHEMA,
            "historical reference requires asset_lock.roles",
            path=("asset_lock", "roles"),
        )
    identity = roles.get(checkpoint.role)
    if not isinstance(identity, dict):
        raise DualKeyConfigError(
            ErrorCode.INVALID_REFERENCE,
            "historical checkpoint role is absent from asset lock",
            path=("reference_lock", "checkpoint", "role"),
            details={"role": checkpoint.role},
        )
    actual_sha256 = str(identity.get("sha256", "") or "")
    if actual_sha256 != checkpoint.sha256:
        raise DualKeyConfigError(
            ErrorCode.OWNER_CONFLICT,
            "historical checkpoint sha256 differs from asset-lock identity",
            path=("reference_lock", "checkpoint", "sha256"),
            details={
                "reference": checkpoint.sha256,
                "asset_lock": actual_sha256,
            },
        )
    if str(identity.get("kind", "") or "") != "file":
        raise DualKeyConfigError(
            ErrorCode.INVALID_REFERENCE,
            "historical checkpoint role must identify a file",
            path=("reference_lock", "checkpoint", "role"),
            details={"role": checkpoint.role, "kind": identity.get("kind")},
        )

    runtime_paths = lock.get("runtime_paths")
    if isinstance(runtime_paths, dict):
        checkpoint_path = str(
            runtime_paths.get(checkpoint.runtime_path_key, "") or ""
        ).strip()
    else:
        # Strict V2 locks keep machine-local paths in the adjacent runtime
        # binding. Historical references name ``source_path`` explicitly.
        from .runtime_bindings import (
            load_runtime_binding_roles,
            resolve_runtime_bindings_path,
        )

        if checkpoint.runtime_path_key != "source_path":
            raise DualKeyConfigError(
                ErrorCode.INVALID_REFERENCE,
                "runtime-binding checkpoint references require runtime_path_key=source_path",
                path=("reference_lock", "checkpoint", "runtime_path_key"),
            )
        binding_path = resolve_runtime_bindings_path(reference.asset_lock)
        binding_roles = load_runtime_binding_roles(binding_path)
        checkpoint_path = str(
            binding_roles.get(checkpoint.role, {}).get("source_path", "") or ""
        ).strip()
    if not checkpoint_path:
        raise DualKeyConfigError(
            ErrorCode.INVALID_REFERENCE,
            "historical checkpoint runtime path key is absent from asset lock",
            path=("reference_lock", "checkpoint", "runtime_path_key"),
            details={
                "runtime_path_key": checkpoint.runtime_path_key,
                "checkpoint_role": checkpoint.role,
            },
        )
    return checkpoint_path
