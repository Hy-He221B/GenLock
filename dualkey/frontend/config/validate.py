"""Cross-document validation for PR-03 typed resolutions."""

from __future__ import annotations

from .errors import DualKeyConfigError, ErrorCode
from .schemas.assets import OneVisionAssetLockV1, OneVisionAssetLockV2
from .schemas.execution import LaunchProfileV1, LaunchProfileV2, LaunchProfileV3
from .schemas.protocols import OneVisionEvaluationProtocolV1, OneVisionEvaluationProtocolV2
from .schemas.spec import OneVisionSystemSpecV2, OneVisionSystemSpecV21


def _document_generation(value: object) -> str:
    """Input typed document; output resolver generation label; no side effects."""
    if isinstance(value, (OneVisionSystemSpecV2, OneVisionAssetLockV1, OneVisionEvaluationProtocolV1, LaunchProfileV1)):
        return "v1"
    if isinstance(
        value,
        (
            OneVisionSystemSpecV21,
            OneVisionAssetLockV2,
            OneVisionEvaluationProtocolV2,
            LaunchProfileV2,
            LaunchProfileV3,
        ),
    ):
        return "v2"
    return "unknown"


def validate_system_documents(
    system: OneVisionSystemSpecV2 | OneVisionSystemSpecV21,
    asset_lock: OneVisionAssetLockV1 | OneVisionAssetLockV2,
    launch_profile: LaunchProfileV1 | LaunchProfileV2 | LaunchProfileV3,
) -> None:
    """Input typed system docs; output none; raises on cross-document mismatch."""
    generations = {_document_generation(system), _document_generation(asset_lock), _document_generation(launch_profile)}
    if len(generations) != 1:
        raise DualKeyConfigError(
            ErrorCode.OWNER_CONFLICT,
            "system, asset lock, and launch profile generations differ",
            details={"generations": sorted(generations)},
        )
    if system.backend.kind != asset_lock.backend:
        raise DualKeyConfigError(
            ErrorCode.OWNER_CONFLICT,
            "system backend and asset lock backend differ",
            path=("asset_lock", "backend"),
        )
    if system.asset_bundle_ref != asset_lock.bundle_id:
        raise DualKeyConfigError(
            ErrorCode.OWNER_CONFLICT,
            "system asset_bundle_ref does not match asset lock bundle_id",
            path=("asset_bundle_ref",),
            details={"system": system.asset_bundle_ref, "asset_lock": asset_lock.bundle_id},
        )
    devices = (
        launch_profile.candidate_devices
        if isinstance(launch_profile, LaunchProfileV3)
        else launch_profile.devices
    )
    if not devices:
        raise DualKeyConfigError(
            ErrorCode.VALIDATION_FAILED,
            "launch profile must contain candidate devices",
            path=("candidate_devices",),
        )


def validate_evaluation_documents(
    system: OneVisionSystemSpecV2 | OneVisionSystemSpecV21,
    asset_lock: OneVisionAssetLockV1 | OneVisionAssetLockV2,
    protocol_lock: OneVisionEvaluationProtocolV1 | OneVisionEvaluationProtocolV2,
    launch_profile: LaunchProfileV1 | LaunchProfileV2 | LaunchProfileV3,
) -> None:
    """Input typed eval docs; output none; raises on cross-document mismatch."""
    validate_system_documents(system, asset_lock, launch_profile)
    if _document_generation(system) != _document_generation(protocol_lock):
        raise DualKeyConfigError(
            ErrorCode.OWNER_CONFLICT,
            "system and protocol generations differ",
            details={
                "system": _document_generation(system),
                "protocol_lock": _document_generation(protocol_lock),
            },
        )
    if system.backend.kind != protocol_lock.backend:
        raise DualKeyConfigError(
            ErrorCode.OWNER_CONFLICT,
            "system backend and protocol backend differ",
            path=("protocol_lock", "backend"),
        )
    required_asset_bundle_ref = getattr(protocol_lock, "required_asset_bundle_ref", None)
    if required_asset_bundle_ref is not None and required_asset_bundle_ref != asset_lock.bundle_id:
        raise DualKeyConfigError(
            ErrorCode.OWNER_CONFLICT,
            "protocol required_asset_bundle_ref does not match asset lock bundle_id",
            path=("protocol_lock", "required_asset_bundle_ref"),
            details={"protocol": required_asset_bundle_ref, "asset_lock": asset_lock.bundle_id},
        )
