"""Hash projections for PR-03 typed configuration outputs."""

from __future__ import annotations

from typing import Literal

from .schemas.common import FrozenModel, Sha256Digest
from .schemas.resolved import (
    ResolvedBackendEvaluation,
    ResolvedBackendSystem,
    ResolvedOneVisionEvaluation,
    ResolvedOneVisionSystem,
)
from .serialize import canonical_sha256


class SystemHashes(FrozenModel):
    """Hash document for resolved OneVision system outputs."""

    schema_version: Literal["1.0"] = "1.0"
    science_hash: Sha256Digest
    execution_hash: Sha256Digest
    full_hash: Sha256Digest


class EvaluationHashes(FrozenModel):
    """Hash document for resolved OneVision evaluation outputs."""

    schema_version: Literal["1.0"] = "1.0"
    science_hash: Sha256Digest
    protocol_hash: Sha256Digest
    execution_hash: Sha256Digest
    full_hash: Sha256Digest


def _digest(value: object) -> str:
    """Input value; output SHA-256 over canonical JSON projection; no side effects."""
    return canonical_sha256(value)


def system_hashes(resolved: ResolvedOneVisionSystem | ResolvedBackendSystem) -> SystemHashes:
    """Input resolved system; output science/execution/full hashes; no side effects."""
    science = _digest(
        {
            "system": resolved.system,
            "asset_lock": resolved.asset_lock,
            "derived": resolved.derived,
        }
    )
    execution = _digest({"launch_profile": resolved.launch_profile})
    full = _digest({"resolution_kind": resolved.resolution_kind, "science": science, "execution": execution})
    return SystemHashes(science_hash=science, execution_hash=execution, full_hash=full)


def evaluation_hashes(resolved: ResolvedOneVisionEvaluation | ResolvedBackendEvaluation) -> EvaluationHashes:
    """Input resolved evaluation; output science/protocol/execution/full hashes; no side effects."""
    science = _digest(
        {
            "system": resolved.system,
            "asset_lock": resolved.asset_lock,
            "derived": resolved.derived,
        }
    )
    protocol = _digest({"protocol_lock": resolved.protocol_lock})
    execution = _digest({"launch_profile": resolved.launch_profile})
    full = _digest(
        {
            "resolution_kind": resolved.resolution_kind,
            "science": science,
            "protocol": protocol,
            "execution": execution,
        }
    )
    return EvaluationHashes(
        science_hash=science,
        protocol_hash=protocol,
        execution_hash=execution,
        full_hash=full,
    )
