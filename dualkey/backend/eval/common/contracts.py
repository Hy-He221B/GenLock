"""Backend-neutral native evaluation contracts.

This module belongs to top-level evaluation code. It must not import CLI modules,
run-store lifecycle code, backend registries, or backend-specific services.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from dualkey.backend.eval.common.protocol import EvaluationEvidenceRequest, NonEmptyString, Sha256Digest


NonNegativeFiniteFloat = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
CANONICAL_EVAL_SAMPLES_PATH = "metrics/eval_samples.jsonl"
CANONICAL_EVAL_SUMMARY_PATH = "metrics/eval_summary.json"
CANONICAL_EVAL_SCHEMA_PATH = "metrics/eval_schema.json"
CANONICAL_EVAL_ARTIFACTS_PATH = "metrics/eval_artifacts.json"
CANONICAL_EVAL_DIFF_REPORT_PATH = "metrics/eval_diff_report.json"
CANONICAL_EVAL_OUTPUT_PATHS = (
    CANONICAL_EVAL_SAMPLES_PATH,
    CANONICAL_EVAL_SUMMARY_PATH,
    CANONICAL_EVAL_SCHEMA_PATH,
    CANONICAL_EVAL_ARTIFACTS_PATH,
    CANONICAL_EVAL_DIFF_REPORT_PATH,
)


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class NativeEvaluationInputsBase(FrozenModel):
    """Common native evaluation input envelope shared by all backend plugins."""

    schema_version: Literal["1.0"] = "1.0"
    command: Literal["evaluate"] = "evaluate"
    backend_kind: NonEmptyString
    source_run: NonEmptyString
    checkpoint: NonEmptyString
    output_dir: NonEmptyString
    system_spec_path: NonEmptyString
    asset_lock_path: NonEmptyString
    protocol_lock_path: NonEmptyString
    launch_profile_path: NonEmptyString
    science_hash: Sha256Digest
    protocol_hash: Sha256Digest
    execution_hash: Sha256Digest
    full_hash: Sha256Digest
    protocol_id: NonEmptyString
    protocol_class: NonEmptyString
    payload_text: str = ""
    visual_gate_source: NonEmptyString
    state_intervention_mode: NonEmptyString
    generation_max_new_tokens: int = Field(gt=0)
    generation_temperature: NonNegativeFiniteFloat
    generation_num_beams: int = Field(gt=0)
    evidence: tuple[EvaluationEvidenceRequest, ...] = Field(min_length=1)


class PayloadFlags(FrozenModel):
    raw_contains: bool
    normalized_contains: bool
    normalized_exact: bool


class EvaluationSampleRecordV1(FrozenModel):
    """Schema-owned native per-sample evaluation row."""

    schema_version: Literal["1.0"] = "1.0"
    sample_id: NonEmptyString
    evidence_name: NonEmptyString
    quadrant: str
    benchmark: str
    prompt: str
    raw_text: str
    scored_text: str
    payload_flags: PayloadFlags
    metrics: dict[str, object]
    backend_details: dict[str, object]


class GenerationOutputV1(FrozenModel):
    """Backend generation result before evaluation-owned scoring."""

    schema_version: Literal["1.0"] = "1.0"
    sample_id: NonEmptyString
    evidence_name: NonEmptyString
    quadrant: str
    benchmark: str
    prompt: str
    raw_text: str
    backend_details: dict[str, object]


class EvaluationSummaryV1(FrozenModel):
    """Schema-owned native evaluation summary."""

    schema_version: Literal["1.0"] = "1.0"
    status: Literal["succeeded", "failed"]
    backend_kind: NonEmptyString
    protocol_id: NonEmptyString
    protocol_class: NonEmptyString
    sample_count_total: int = Field(ge=0)
    generation_status: NonEmptyString
    blocking_reason: str | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    quadrants: dict[str, dict[str, object]] = Field(default_factory=dict)
    artifact_paths: dict[str, str]
