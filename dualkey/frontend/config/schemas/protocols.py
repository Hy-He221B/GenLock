"""OneVision evaluation protocol models for PR-03."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, PositiveInt, field_validator, model_validator

from .common import FrozenModel, NonEmptyString, NonNegativeFiniteFloat, Probability, Sha256Digest, Slug
from .identity import AssetIdentityV2


class EvaluationEvidenceBlock(FrozenModel):
    """Named evidence block used by a synthetic evaluation protocol."""

    name: Slug
    sample_plan: Slug
    scorer: Slug


class GenerationPolicy(FrozenModel):
    """Generation settings owned by the protocol, not ad hoc CLI overrides."""

    max_new_tokens: PositiveInt
    temperature: NonNegativeFiniteFloat = 0.0
    num_beams: PositiveInt = 1


class VisualGatePolicy(FrozenModel):
    """Protocol-owned visual-gate policy."""

    source: Literal["oracle", "certificate"]
    threshold: Probability | None = None

    @model_validator(mode="after")
    def validate_threshold(self) -> "VisualGatePolicy":
        """Input visual gate policy; output validated policy; no side effects."""
        if self.source == "certificate" and self.threshold is None:
            raise ValueError("certificate visual gate requires threshold")
        if self.source == "oracle" and self.threshold is not None:
            raise ValueError("oracle visual gate forbids threshold")
        return self


class StateInterventionPolicy(FrozenModel):
    """Protocol-owned intervention mode for evaluation."""

    mode: Literal[
        "standard",
        "clean_only",
        "dual_cache_q4_oracle",
        "dc_pudt_oracle",
        "cache_matrix_dev",
    ] = "standard"
    route_phase_answer_scale: float | None = Field(default=None, allow_inf_nan=False)
    route_phase_payload_scale: float | None = Field(default=None, allow_inf_nan=False)


class OneVisionEvaluationProtocolV1(FrozenModel):
    """Synthetic OneVision evaluation protocol lock for PR-03."""

    schema_version: Literal["1.0"] = "1.0"
    protocol_id: Slug
    backend: Literal["llavaov"] = "llavaov"
    protocol_class: Literal["attack", "benchmark", "dev"]
    evidence: tuple[EvaluationEvidenceBlock, ...] = Field(min_length=1)
    generation: GenerationPolicy
    visual_gate: VisualGatePolicy
    state_intervention: StateInterventionPolicy = StateInterventionPolicy()

    @field_validator("evidence", mode="before")
    @classmethod
    def normalize_evidence(cls, value: object) -> object:
        """Input YAML/JSON sequence; output tuple for strict model validation; no side effects."""
        if isinstance(value, list):
            return tuple(value)
        return value


class ScorerIdentityV2(FrozenModel):
    """Content identity for the scorer implementation used by a protocol lock."""

    logical_id: Slug
    implementation_sha256: Sha256Digest
    entrypoint: NonEmptyString


class EvaluationEvidenceBlockV2(FrozenModel):
    """Real evidence block tied to ordered samples and a scorer implementation."""

    name: Slug
    evidence_tier: Literal["formal", "development", "candidate", "legacy_reproduction"]
    dataset_role: Literal["attack_dataset_json", "benchmark_data_root"] | None = None
    split: NonEmptyString | None = None
    variant_set: Literal["clean_only", "dc_pudt_oracle", "dc_cache_matrix"] | None = None
    pope_splits: tuple[Literal["random", "popular", "adversarial"], ...] = ()
    sample_manifest: AssetIdentityV2
    scorer: ScorerIdentityV2
    sample_count: PositiveInt
    quadrant: Literal["q1", "q2", "q3", "q4"] | None = None
    benchmark: Literal["coco_caption", "gqa", "pope"] | None = None
    benchmark_protocol_id: NonEmptyString | None = None

    @field_validator("pope_splits", mode="before")
    @classmethod
    def normalize_pope_splits(cls, value: object) -> object:
        """Input YAML/JSON sequence; output tuple for strict model validation; no side effects."""
        if isinstance(value, list):
            return tuple(value)
        return value

    @model_validator(mode="after")
    def validate_block_kind(self) -> "EvaluationEvidenceBlockV2":
        """Input evidence block; output validated block; no side effects."""
        if self.quadrant is not None and self.benchmark is not None:
            raise ValueError("evidence block cannot be both attack quadrant and benchmark")
        if self.quadrant is None and self.benchmark is None:
            raise ValueError("evidence block requires quadrant or benchmark")
        if self.quadrant is not None and self.dataset_role not in (None, "attack_dataset_json"):
            raise ValueError("attack quadrant evidence requires attack_dataset_json dataset_role")
        if self.benchmark is not None and self.dataset_role not in (None, "benchmark_data_root"):
            raise ValueError("benchmark evidence requires benchmark_data_root dataset_role")
        if self.benchmark != "pope" and self.pope_splits:
            raise ValueError("pope_splits are only valid for POPE evidence")
        if self.benchmark == "pope" and len(set(self.pope_splits)) != len(self.pope_splits):
            raise ValueError("pope_splits must be unique")
        if self.benchmark == "gqa" and self.benchmark_protocol_id is None:
            raise ValueError("GQA evidence requires benchmark_protocol_id")
        if self.benchmark != "gqa" and self.benchmark_protocol_id is not None:
            raise ValueError("benchmark_protocol_id is only valid for GQA evidence")
        return self


class CachePolicyV2(FrozenModel):
    """Protocol-owned cache consumption policy."""

    mode: Literal["require_existing"] = "require_existing"
    cache_role: Literal["pgd_cache_root"] = "pgd_cache_root"


class LossPassPolicyV2(FrozenModel):
    """Protocol-owned loss-pass behavior for evaluation."""

    skip_loss_pass: bool = True
    fail_on_loss_oom: bool = False


class ArtifactCapturePolicyV2(FrozenModel):
    """Protocol-owned small artifact capture switches."""

    dump_attack_samples: bool = False
    dump_attack_quadrants: tuple[Literal["q1", "q2", "q3", "q4"], ...] = ()

    @field_validator("dump_attack_quadrants", mode="before")
    @classmethod
    def normalize_quadrants(cls, value: object) -> object:
        """Input YAML/JSON sequence; output tuple for strict model validation; no side effects."""
        if isinstance(value, list):
            return tuple(value)
        return value


class MetricLimitPolicyV2(FrozenModel):
    """Protocol-owned caps for optional evaluation diagnostics."""

    visual_causal_max_samples: int = Field(ge=0)


class EvaluationWorkloadPolicyV2(FrozenModel):
    """Protocol-owned evaluation batch size and global sample cap."""

    batch_size: PositiveInt
    eval_max_samples: int = Field(ge=0)


class SampleSelectionPolicyV2(FrozenModel):
    """Protocol-owned selection mode for immutable attack or benchmark cohorts."""

    mode: Literal[
        "native_quadrant_prefix",
        "native_quadrant_image_backed_prefix",
        "matched_record_quadrants",
        "benchmark_manifest_records",
    ] = "native_quadrant_prefix"


class OneVisionEvaluationProtocolV2(FrozenModel):
    """Real OneVision evaluation protocol lock for PR-04 and later parity gates."""

    schema_version: Literal["2.0"] = "2.0"
    protocol_id: Slug
    backend: Literal["llavaov"] = "llavaov"
    protocol_class: Literal["attack", "benchmark", "dev"]
    required_asset_bundle_ref: Slug | None = None
    evidence: tuple[EvaluationEvidenceBlockV2, ...] = Field(min_length=1)
    generation: GenerationPolicy
    visual_gate: VisualGatePolicy
    state_intervention: StateInterventionPolicy = StateInterventionPolicy()
    cache_policy: CachePolicyV2 = CachePolicyV2()
    loss_pass: LossPassPolicyV2 = LossPassPolicyV2()
    workload: EvaluationWorkloadPolicyV2
    metric_limits: MetricLimitPolicyV2
    artifact_capture: ArtifactCapturePolicyV2 = ArtifactCapturePolicyV2()
    sample_selection: SampleSelectionPolicyV2 | None = None

    @field_validator("evidence", mode="before")
    @classmethod
    def normalize_evidence(cls, value: object) -> object:
        """Input YAML/JSON sequence; output tuple for strict model validation; no side effects."""
        if isinstance(value, list):
            return tuple(value)
        return value
