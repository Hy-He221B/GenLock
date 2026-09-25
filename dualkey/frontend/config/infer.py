"""Pure deterministic inference helpers for PR-03 typed resolutions."""

from __future__ import annotations

from .schemas.assets import OneVisionAssetLockV1, OneVisionAssetLockV2
from .schemas.resolved import ResolvedFacts
from .schemas.spec import OneVisionSystemSpecV2, OneVisionSystemSpecV21


def resolved_facts(
    system: OneVisionSystemSpecV2 | OneVisionSystemSpecV21,
    asset_lock: OneVisionAssetLockV1 | OneVisionAssetLockV2,
) -> ResolvedFacts:
    """Input typed system and asset lock; output derived fact summary; no side effects."""
    key_role = (
        asset_lock.certificate_calibration.certificate_key_role
        if isinstance(asset_lock, OneVisionAssetLockV1)
        else asset_lock.certificate_scoring.key_role
    )
    return ResolvedFacts(
        backend_kind=system.backend.kind,
        state_topology=system.state.topology,
        certificate_key_role=key_role,
    )
