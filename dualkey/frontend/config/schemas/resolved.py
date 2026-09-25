"""Resolved OneVision typed outputs for PR-03."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from .assets import OneVisionAssetLockV1, OneVisionAssetLockV2
from .common import FrozenModel, NonEmptyString
from .execution import LaunchProfileV1, LaunchProfileV2, LaunchProfileV3
from .protocols import (
    OneVisionEvaluationProtocolV1,
    OneVisionEvaluationProtocolV2,
    SampleSelectionPolicyV2,
)
from .spec import OneVisionSystemSpecV2, OneVisionSystemSpecV21


OneVisionSystemSpec = OneVisionSystemSpecV2 | OneVisionSystemSpecV21
OneVisionAssetLock = OneVisionAssetLockV1 | OneVisionAssetLockV2
OneVisionEvaluationProtocol = OneVisionEvaluationProtocolV1 | OneVisionEvaluationProtocolV2
LaunchProfile = LaunchProfileV1 | LaunchProfileV2 | LaunchProfileV3


class ResolvedFacts(FrozenModel):
    """Small deterministic fact summary derived from typed OneVision inputs."""

    backend_kind: Literal["llavaov"] = "llavaov"
    state_topology: NonEmptyString
    certificate_key_role: Literal["certificate_key", "authorization_key"]


class ResolvedOneVisionSystem(FrozenModel):
    """Resolved system output; deliberately has no protocol section."""

    schema_version: Literal["1.0"] = "1.0"
    resolution_kind: Literal["onevision_system"] = "onevision_system"
    system: OneVisionSystemSpec
    asset_lock: OneVisionAssetLock
    launch_profile: LaunchProfile
    derived: ResolvedFacts


class ResolvedOneVisionEvaluation(FrozenModel):
    """Resolved evaluation output including protocol lock."""

    schema_version: Literal["1.0"] = "1.0"
    resolution_kind: Literal["onevision_evaluation"] = "onevision_evaluation"
    system: OneVisionSystemSpec
    asset_lock: OneVisionAssetLock
    protocol_lock: OneVisionEvaluationProtocol
    launch_profile: LaunchProfile
    derived: ResolvedFacts


class ResolvedBackendFacts(FrozenModel):
    """Small deterministic fact summary for non-OneVision draft backend docs."""

    backend_kind: NonEmptyString


class BackendSampleManifestRef(FrozenModel):
    kind: NonEmptyString = "file"
    logical_id: NonEmptyString
    sha256: NonEmptyString
    size_bytes: int
    media_type: NonEmptyString | None = None


class BackendScorerRef(FrozenModel):
    logical_id: NonEmptyString | None = None
    implementation_sha256: NonEmptyString | None = None
    entrypoint: NonEmptyString


class BackendProtocolEvidence(FrozenModel):
    name: NonEmptyString
    evidence_tier: NonEmptyString | None = None
    dataset_role: NonEmptyString | None = None
    split: NonEmptyString | None = None
    sample_manifest: BackendSampleManifestRef
    scorer: BackendScorerRef
    sample_count: int = Field(gt=0)
    quadrant: NonEmptyString | None = None
    benchmark: NonEmptyString | None = None
    benchmark_protocol_id: NonEmptyString | None = None

    @model_validator(mode="after")
    def validate_benchmark_protocol(self) -> "BackendProtocolEvidence":
        """Input evidence row; output row with an explicit GQA protocol binding."""
        benchmark = str(self.benchmark or "").strip().lower()
        if benchmark == "gqa" and self.benchmark_protocol_id is None:
            raise ValueError("GQA evidence requires benchmark_protocol_id")
        if benchmark != "gqa" and self.benchmark_protocol_id is not None:
            raise ValueError("benchmark_protocol_id is only valid for GQA evidence")
        return self


class BackendProtocolGeneration(FrozenModel):
    max_new_tokens: int = Field(gt=0)
    temperature: float = Field(ge=0.0, allow_inf_nan=False)
    num_beams: int = Field(gt=0)


class BackendProtocolVisualGate(FrozenModel):
    source: NonEmptyString
    threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
    )

    @model_validator(mode="after")
    def validate_gate_source(self) -> "BackendProtocolVisualGate":
        """Input generic visual gate; output a complete oracle/hard-threshold policy."""
        source = str(self.source).strip().lower()
        if source not in {"oracle", "hard_threshold"}:
            raise ValueError(
                "backend visual_gate.source must be 'oracle' or 'hard_threshold'"
            )
        if source == "hard_threshold" and self.threshold is None:
            raise ValueError(
                "backend hard_threshold visual gate requires threshold"
            )
        if source == "oracle" and self.threshold is not None:
            raise ValueError(
                "backend oracle visual gate must not declare threshold"
            )
        return self


class BackendProtocolStateIntervention(FrozenModel):
    mode: NonEmptyString


class BackendProtocolLossPass(FrozenModel):
    """Optional protocol authority for the attack-loss diagnostic pass."""

    skip_loss_pass: bool


class BackendProtocolWorkload(FrozenModel):
    """Optional protocol authority for evaluation batch size and global cap."""

    batch_size: int = Field(gt=0)
    eval_max_samples: int = Field(ge=0)


class BackendProtocolMetricLimits(FrozenModel):
    """Optional protocol authority for auxiliary metric sample caps."""

    visual_causal_max_samples: int = Field(ge=0)


class BackendProtocolArtifactCapture(FrozenModel):
    """Optional protocol authority for small attack-evidence exports."""

    dump_attack_samples: bool = False
    dump_attack_quadrants: tuple[
        Literal["q1", "q2", "q3", "q4"],
        ...,
    ] = ()

    @field_validator("dump_attack_quadrants", mode="before")
    @classmethod
    def normalize_quadrants(cls, value: object) -> object:
        """Input YAML/JSON sequence; output an immutable typed tuple."""
        if isinstance(value, list):
            return tuple(value)
        return value


class BackendEvaluationProtocolDraftV1(FrozenModel):
    """Typed protocol lock for backend bridge evaluation specs."""

    schema_version: Literal["backend_eval_protocol_v1"]
    protocol_id: NonEmptyString
    backend: NonEmptyString
    protocol_class: NonEmptyString
    required_asset_bundle_ref: NonEmptyString
    evidence: tuple[BackendProtocolEvidence, ...] = Field(min_length=1)
    generation: BackendProtocolGeneration
    visual_gate: BackendProtocolVisualGate
    state_intervention: BackendProtocolStateIntervention
    cache_policy: dict[str, Any] | None = None
    loss_pass: BackendProtocolLossPass | None = None
    workload: BackendProtocolWorkload | None = None
    metric_limits: BackendProtocolMetricLimits | None = None
    artifact_capture: BackendProtocolArtifactCapture | None = None
    sample_selection: SampleSelectionPolicyV2 | None = None

    @field_validator("evidence", mode="before")
    @classmethod
    def normalize_evidence(cls, value: object) -> object:
        """Input YAML/JSON evidence list; output tuple for strict validation."""
        if isinstance(value, list):
            return tuple(value)
        return value


class ResolvedBackendSystem(FrozenModel):
    """Resolved backend bridge system output; deliberately has no protocol."""

    schema_version: Literal["1.0"] = "1.0"
    resolution_kind: Literal["backend_system"] = "backend_system"
    system: dict[str, Any]
    asset_lock: dict[str, Any]
    launch_profile: dict[str, Any]
    derived: ResolvedBackendFacts


class ResolvedBackendEvaluation(FrozenModel):
    """Resolved backend bridge evaluation output including protocol lock."""

    schema_version: Literal["1.0"] = "1.0"
    resolution_kind: Literal["backend_evaluation"] = "backend_evaluation"
    system: dict[str, Any]
    asset_lock: dict[str, Any]
    protocol_lock: BackendEvaluationProtocolDraftV1
    launch_profile: dict[str, Any]
    derived: ResolvedBackendFacts
