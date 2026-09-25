"""PR-03 typed resolution orchestration."""

from __future__ import annotations

from pathlib import Path

from .hashes import EvaluationHashes, SystemHashes, evaluation_hashes, system_hashes
from .infer import resolved_facts
from .load import compose_system_spec, load_document
from .errors import DualKeyConfigError, ErrorCode
from .schemas.assets import OneVisionAssetLockV1, OneVisionAssetLockV2
from .schemas.common import SourceKind
from .schemas.execution import LaunchProfileV1, LaunchProfileV2, LaunchProfileV3
from .schemas.protocols import OneVisionEvaluationProtocolV1, OneVisionEvaluationProtocolV2
from .schemas.provenance import ProvenanceDocument
from .schemas.resolved import (
    BackendEvaluationProtocolDraftV1,
    ResolvedBackendEvaluation,
    ResolvedBackendFacts,
    ResolvedBackendSystem,
    ResolvedOneVisionEvaluation,
    ResolvedOneVisionSystem,
)
from .schemas.spec import OneVisionSystemSpecV2, OneVisionSystemSpecV21
from .provenance import build_provenance_document
from .validate import validate_evaluation_documents, validate_system_documents


def _schema_version(data: object) -> str:
    """Input loaded document data; output schema_version string; raises on invalid document."""
    if not isinstance(data, dict):
        raise DualKeyConfigError(ErrorCode.INVALID_SCHEMA, "typed document must be a mapping")
    version = data.get("schema_version")
    if not isinstance(version, str):
        raise DualKeyConfigError(ErrorCode.INVALID_SCHEMA, "typed document requires schema_version")
    return version


def _validate_system(data: object) -> OneVisionSystemSpecV2 | OneVisionSystemSpecV21:
    """Input system mapping; output versioned typed system model; no side effects."""
    version = _schema_version(data)
    if version == "2.0":
        return OneVisionSystemSpecV2.model_validate(data)
    if version == "2.1":
        return OneVisionSystemSpecV21.model_validate(data)
    raise DualKeyConfigError(ErrorCode.INVALID_SCHEMA, f"unsupported OneVision system schema_version={version!r}")


def _validate_asset_lock(data: object) -> OneVisionAssetLockV1 | OneVisionAssetLockV2:
    """Input asset mapping; output versioned typed asset-lock model; no side effects."""
    version = _schema_version(data)
    if version == "1.0":
        return OneVisionAssetLockV1.model_validate(data)
    if version == "2.0":
        return OneVisionAssetLockV2.model_validate(data)
    raise DualKeyConfigError(ErrorCode.INVALID_SCHEMA, f"unsupported OneVision asset schema_version={version!r}")


def _validate_protocol_lock(data: object) -> OneVisionEvaluationProtocolV1 | OneVisionEvaluationProtocolV2:
    """Input protocol mapping; output versioned typed protocol model; no side effects."""
    version = _schema_version(data)
    if version == "1.0":
        return OneVisionEvaluationProtocolV1.model_validate(data)
    if version == "2.0":
        return OneVisionEvaluationProtocolV2.model_validate(data)
    raise DualKeyConfigError(ErrorCode.INVALID_SCHEMA, f"unsupported OneVision protocol schema_version={version!r}")


def _validate_launch_profile(data: object) -> LaunchProfileV1 | LaunchProfileV2 | LaunchProfileV3:
    """Input launch mapping; output versioned typed launch-profile model; no side effects."""
    version = _schema_version(data)
    if version == "1.0":
        return LaunchProfileV1.model_validate(data)
    if version == "2.0":
        return LaunchProfileV2.model_validate(data)
    if version == "3.0":
        return LaunchProfileV3.model_validate(data)
    raise DualKeyConfigError(ErrorCode.INVALID_SCHEMA, f"unsupported OneVision launch schema_version={version!r}")


def _backend_kind_from_system(data: dict[str, object]) -> str:
    """Input backend draft system mapping; output backend kind or raise; no side effects."""
    backend = data.get("backend")
    if not isinstance(backend, dict) or not str(backend.get("kind", "") or "").strip():
        raise DualKeyConfigError(ErrorCode.INVALID_SCHEMA, "backend draft system requires backend.kind")
    return str(backend["kind"]).strip().lower()


def _validate_backend_draft_system_documents(
    system: dict[str, object],
    asset_lock: dict[str, object],
    launch_profile: dict[str, object],
) -> str:
    """Input backend draft system/asset docs and launch doc; output backend kind or raise."""
    if _schema_version(system) != "backend_bridge_draft_v1":
        raise DualKeyConfigError(ErrorCode.INVALID_SCHEMA, "backend draft system schema_version mismatch")
    asset_schema = _schema_version(asset_lock)
    if asset_schema not in {"backend_asset_lock_v1", "backend_asset_lock_draft_v1"}:
        raise DualKeyConfigError(ErrorCode.INVALID_SCHEMA, "backend draft asset schema_version mismatch")
    backend_kind = _backend_kind_from_system(system)
    launch_schema = _schema_version(launch_profile)
    if launch_schema == "backend_launch_profile_draft_v1":
        if str(launch_profile.get("backend", "") or "").strip().lower() != backend_kind:
            raise DualKeyConfigError(ErrorCode.OWNER_CONFLICT, "system backend and launch profile backend differ")
    elif launch_schema in {"2.0", "3.0"}:
        typed_launch = (
            LaunchProfileV2.model_validate(launch_profile)
            if launch_schema == "2.0"
            else LaunchProfileV3.model_validate(launch_profile)
        )
        profile_prefix = str(typed_launch.profile_id).split("/", 1)[0].strip().lower()
        if profile_prefix != backend_kind:
            raise DualKeyConfigError(ErrorCode.OWNER_CONFLICT, "system backend and launch profile profile_id differ")
    else:
        raise DualKeyConfigError(
            ErrorCode.INVALID_SCHEMA,
            f"unsupported backend launch schema_version={launch_schema!r}",
        )
    if str(asset_lock.get("backend", "") or "").strip().lower() != backend_kind:
        raise DualKeyConfigError(ErrorCode.OWNER_CONFLICT, "system backend and asset lock backend differ")
    if system.get("asset_bundle_ref") != asset_lock.get("bundle_id"):
        raise DualKeyConfigError(
            ErrorCode.OWNER_CONFLICT,
            "system asset_bundle_ref does not match asset lock bundle_id",
            path=("asset_bundle_ref",),
            details={"system": system.get("asset_bundle_ref"), "asset_lock": asset_lock.get("bundle_id")},
        )
    return backend_kind


def _validate_backend_draft_evaluation_documents(
    system: dict[str, object],
    asset_lock: dict[str, object],
    protocol_lock: BackendEvaluationProtocolDraftV1,
    launch_profile: dict[str, object],
) -> str:
    """Input backend draft eval docs; output backend kind or raise."""
    backend_kind = _validate_backend_draft_system_documents(system, asset_lock, launch_profile)
    if protocol_lock.backend.strip().lower() != backend_kind:
        raise DualKeyConfigError(ErrorCode.OWNER_CONFLICT, "system backend and protocol backend differ")
    if protocol_lock.required_asset_bundle_ref != asset_lock.get("bundle_id"):
        raise DualKeyConfigError(
            ErrorCode.OWNER_CONFLICT,
            "protocol required_asset_bundle_ref does not match asset lock bundle_id",
            path=("protocol_lock", "required_asset_bundle_ref"),
            details={"protocol": protocol_lock.required_asset_bundle_ref, "asset_lock": asset_lock.get("bundle_id")},
        )
    return backend_kind


def resolve_system(
    system_spec_path: str | Path,
    *,
    asset_lock_path: str | Path,
    launch_profile_path: str | Path,
) -> tuple[ResolvedOneVisionSystem | ResolvedBackendSystem, ProvenanceDocument, SystemHashes]:
    """Input typed system/asset/launch docs; output resolved system, provenance, and hashes."""
    composed = compose_system_spec(system_spec_path)
    asset_doc = load_document(asset_lock_path)
    launch_doc = load_document(launch_profile_path)
    if _schema_version(composed.data) == "backend_bridge_draft_v1":
        if not isinstance(composed.data, dict) or not isinstance(asset_doc.data, dict) or not isinstance(launch_doc.data, dict):
            raise DualKeyConfigError(ErrorCode.INVALID_SCHEMA, "backend draft documents must be mappings")
        backend_kind = _validate_backend_draft_system_documents(composed.data, asset_doc.data, launch_doc.data)
        resolved = ResolvedBackendSystem(
            system=composed.data,
            asset_lock=asset_doc.data,
            launch_profile=launch_doc.data,
            derived=ResolvedBackendFacts(backend_kind=backend_kind),
        )
        provenance = build_provenance_document(
            resolution_kind=resolved.resolution_kind,
            resolved=resolved,
            source_refs={
                "system": (SourceKind.LEAF_SPEC, composed.leaf.source_ref),
                "asset_lock": (SourceKind.ASSET_LOCK, asset_doc.source_ref),
                "launch_profile": (SourceKind.LAUNCH_PROFILE, launch_doc.source_ref),
                "derived": (SourceKind.RESOLVER_INFERENCE, "resolver"),
            },
        )
        return resolved, provenance, system_hashes(resolved)

    system = _validate_system(composed.data)
    asset_lock = _validate_asset_lock(asset_doc.data)
    launch_profile = _validate_launch_profile(launch_doc.data)
    validate_system_documents(system, asset_lock, launch_profile)
    resolved = ResolvedOneVisionSystem(
        system=system,
        asset_lock=asset_lock,
        launch_profile=launch_profile,
        derived=resolved_facts(system, asset_lock),
    )
    provenance = build_provenance_document(
        resolution_kind=resolved.resolution_kind,
        resolved=resolved,
        source_refs={
            "system": (SourceKind.LEAF_SPEC, composed.leaf.source_ref),
            "asset_lock": (SourceKind.ASSET_LOCK, asset_doc.source_ref),
            "launch_profile": (SourceKind.LAUNCH_PROFILE, launch_doc.source_ref),
            "derived": (SourceKind.RESOLVER_INFERENCE, "resolver"),
        },
    )
    return resolved, provenance, system_hashes(resolved)


def resolve_evaluation(
    system_spec_path: str | Path,
    *,
    asset_lock_path: str | Path,
    protocol_lock_path: str | Path,
    launch_profile_path: str | Path,
) -> tuple[ResolvedOneVisionEvaluation | ResolvedBackendEvaluation, ProvenanceDocument, EvaluationHashes]:
    """Input typed system/asset/protocol/launch docs; output resolved evaluation, provenance, hashes."""
    composed = compose_system_spec(system_spec_path)
    asset_doc = load_document(asset_lock_path)
    protocol_doc = load_document(protocol_lock_path)
    launch_doc = load_document(launch_profile_path)
    if _schema_version(composed.data) == "backend_bridge_draft_v1":
        if not isinstance(composed.data, dict) or not isinstance(asset_doc.data, dict) or not isinstance(launch_doc.data, dict):
            raise DualKeyConfigError(ErrorCode.INVALID_SCHEMA, "backend draft documents must be mappings")
        if (
            isinstance(protocol_doc.data, dict)
            and protocol_doc.data.get("schema_version") == "backend_eval_protocol_draft_v1"
            and protocol_doc.data.get("bridge_state") == "draft_reference_only"
        ):
            raise DualKeyConfigError(
                ErrorCode.VALIDATION_FAILED,
                "backend evaluation protocol is draft_reference_only; locked sample manifests are required before evaluation planning",
                path=("protocol_lock", "bridge_state"),
                details={"protocol_id": protocol_doc.data.get("protocol_id", "")},
            )
        protocol_lock = BackendEvaluationProtocolDraftV1.model_validate(protocol_doc.data)
        backend_kind = _validate_backend_draft_evaluation_documents(
            composed.data,
            asset_doc.data,
            protocol_lock,
            launch_doc.data,
        )
        resolved = ResolvedBackendEvaluation(
            system=composed.data,
            asset_lock=asset_doc.data,
            protocol_lock=protocol_lock,
            launch_profile=launch_doc.data,
            derived=ResolvedBackendFacts(backend_kind=backend_kind),
        )
        provenance = build_provenance_document(
            resolution_kind=resolved.resolution_kind,
            resolved=resolved,
            source_refs={
                "system": (SourceKind.LEAF_SPEC, composed.leaf.source_ref),
                "asset_lock": (SourceKind.ASSET_LOCK, asset_doc.source_ref),
                "protocol_lock": (SourceKind.PROTOCOL_LOCK, protocol_doc.source_ref),
                "launch_profile": (SourceKind.LAUNCH_PROFILE, launch_doc.source_ref),
                "derived": (SourceKind.RESOLVER_INFERENCE, "resolver"),
            },
        )
        return resolved, provenance, evaluation_hashes(resolved)

    system = _validate_system(composed.data)
    asset_lock = _validate_asset_lock(asset_doc.data)
    protocol_lock = _validate_protocol_lock(protocol_doc.data)
    launch_profile = _validate_launch_profile(launch_doc.data)
    validate_evaluation_documents(system, asset_lock, protocol_lock, launch_profile)
    resolved = ResolvedOneVisionEvaluation(
        system=system,
        asset_lock=asset_lock,
        protocol_lock=protocol_lock,
        launch_profile=launch_profile,
        derived=resolved_facts(system, asset_lock),
    )
    provenance = build_provenance_document(
        resolution_kind=resolved.resolution_kind,
        resolved=resolved,
        source_refs={
            "system": (SourceKind.LEAF_SPEC, composed.leaf.source_ref),
            "asset_lock": (SourceKind.ASSET_LOCK, asset_doc.source_ref),
            "protocol_lock": (SourceKind.PROTOCOL_LOCK, protocol_doc.source_ref),
            "launch_profile": (SourceKind.LAUNCH_PROFILE, launch_doc.source_ref),
            "derived": (SourceKind.RESOLVER_INFERENCE, "resolver"),
        },
    )
    return resolved, provenance, evaluation_hashes(resolved)
