"""Command-specific frozen plans and execution results."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import AfterValidator, Field, SerializeAsAny, model_validator

from dualkey.frontend.config.hashes import EvaluationHashes, SystemHashes
from dualkey.frontend.config.schemas.common import FrozenModel, NonEmptyString, Sha256Digest
from dualkey.frontend.config.schemas.provenance import ProvenanceDocument


def _normal_backend_kind(value: object) -> str:
    text = str(value or "").strip().lower()
    if not text:
        raise ValueError("backend_kind must be non-empty")
    return text


def resolved_backend_kind(resolved: object) -> str:
    """Return the backend discriminator from a backend-neutral resolved envelope."""
    derived = getattr(resolved, "derived", None)
    value = getattr(derived, "backend_kind", None)
    return _normal_backend_kind(value)


def _require_resolved_envelope(resolved: FrozenModel, *, protocol_required: bool) -> FrozenModel:
    """Validate the minimum resolved envelope without collapsing backend-specific types."""
    required = ("system", "asset_lock", "launch_profile", "derived")
    missing = [name for name in required if getattr(resolved, name, None) is None]
    if missing:
        raise ValueError(f"resolved envelope is missing required field(s): {', '.join(missing)}")
    resolved_backend_kind(resolved)
    if protocol_required and getattr(resolved, "protocol_lock", None) is None:
        raise ValueError("resolved evaluation envelope is missing required field: protocol_lock")
    return resolved


def _require_system_resolved_envelope(resolved: FrozenModel) -> FrozenModel:
    return _require_resolved_envelope(resolved, protocol_required=False)


def _require_evaluation_resolved_envelope(resolved: FrozenModel) -> FrozenModel:
    return _require_resolved_envelope(resolved, protocol_required=True)


BackendNeutralSystemResolved = SerializeAsAny[
    Annotated[FrozenModel, AfterValidator(_require_system_resolved_envelope)]
]
BackendNeutralEvaluationResolved = SerializeAsAny[
    Annotated[FrozenModel, AfterValidator(_require_evaluation_resolved_envelope)]
]


def _validate_plan_backend_matches_resolved(backend_kind: str, resolved: FrozenModel) -> None:
    plan_kind = _normal_backend_kind(backend_kind)
    resolved_kind = resolved_backend_kind(resolved)
    if plan_kind != resolved_kind:
        raise ValueError(
            f"plan backend_kind {plan_kind!r} does not match resolved.derived.backend_kind {resolved_kind!r}"
        )


class TrainCommandPlan(FrozenModel):
    command: Literal["train"] = "train"
    backend_kind: NonEmptyString
    job_path: NonEmptyString
    system_spec_path: NonEmptyString
    asset_lock_path: NonEmptyString
    launch_profile_path: NonEmptyString
    run_dir: NonEmptyString
    note: str | None = None
    purpose: Literal["scientific_training", "cache_precompute"] = "scientific_training"
    cache_output_root: NonEmptyString | None = None
    expected_cache_entries: int | None = Field(default=None, gt=0)
    discard_checkpoint: bool = False
    scientific_training: bool = True
    resolved: BackendNeutralSystemResolved
    provenance: ProvenanceDocument
    hashes: SystemHashes

    @model_validator(mode="after")
    def validate_backend_kind(self) -> "TrainCommandPlan":
        _validate_plan_backend_matches_resolved(self.backend_kind, self.resolved)
        if self.purpose == "cache_precompute":
            if self.cache_output_root is None or self.expected_cache_entries is None:
                raise ValueError("cache_precompute plan lacks output root/count")
            if not self.discard_checkpoint or self.scientific_training:
                raise ValueError("cache_precompute plan must forbid scientific training/checkpoints")
        elif (
            self.cache_output_root is not None
            or self.expected_cache_entries is not None
            or self.discard_checkpoint
            or not self.scientific_training
        ):
            raise ValueError("scientific_training plan carries cache-only fields")
        return self


class EvaluateCommandPlan(FrozenModel):
    command: Literal["evaluate"] = "evaluate"
    backend_kind: NonEmptyString
    job_path: NonEmptyString
    source_run: NonEmptyString | None = None
    reference_lock_path: NonEmptyString | None = None
    checkpoint_role: NonEmptyString | None = None
    checkpoint_sha256: Sha256Digest | None = None
    system_spec_path: NonEmptyString
    asset_lock_path: NonEmptyString
    protocol_lock_path: NonEmptyString
    launch_profile_path: NonEmptyString
    checkpoint: NonEmptyString
    output_dir: NonEmptyString
    resolved: BackendNeutralEvaluationResolved
    provenance: ProvenanceDocument
    hashes: EvaluationHashes

    @model_validator(mode="after")
    def validate_backend_kind(self) -> "EvaluateCommandPlan":
        _validate_plan_backend_matches_resolved(self.backend_kind, self.resolved)
        has_source_run = self.source_run is not None
        has_reference = self.reference_lock_path is not None
        if has_source_run == has_reference:
            raise ValueError(
                "evaluate plan requires exactly one of source_run or reference_lock_path"
            )
        if has_reference and (
            self.checkpoint_role is None or self.checkpoint_sha256 is None
        ):
            raise ValueError(
                "historical evaluate plan requires checkpoint role and sha256"
            )
        if has_source_run and (
            self.checkpoint_role is not None or self.checkpoint_sha256 is not None
        ):
            raise ValueError(
                "source-run evaluate plan cannot declare historical checkpoint identity"
            )
        return self


class ResumeCommandPlan(FrozenModel):
    command: Literal["resume"] = "resume"
    backend_kind: NonEmptyString
    source_run: NonEmptyString
    run_dir: NonEmptyString | None = None
    system_spec_path: NonEmptyString
    asset_lock_path: NonEmptyString
    launch_profile_path: NonEmptyString
    checkpoint: NonEmptyString
    extend_samples: int | None = Field(default=None, gt=0)
    note: str | None = None
    resolved: BackendNeutralSystemResolved
    provenance: ProvenanceDocument
    hashes: SystemHashes

    @model_validator(mode="after")
    def validate_backend_kind(self) -> "ResumeCommandPlan":
        _validate_plan_backend_matches_resolved(self.backend_kind, self.resolved)
        return self


class ExecutionResult(FrozenModel):
    status: Literal["succeeded", "failed"]
    exit_code: int
    message: str = ""
    result_path: NonEmptyString | None = None

    @model_validator(mode="after")
    def validate_status_and_code(self) -> "ExecutionResult":
        if self.status == "succeeded" and self.exit_code != 0:
            raise ValueError("succeeded execution must use exit_code=0")
        if self.status == "failed" and self.exit_code == 0:
            raise ValueError("failed execution must use a nonzero exit_code")
        return self
