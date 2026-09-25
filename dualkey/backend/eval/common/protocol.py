"""Protocol/sample preparation for evaluation.

This module owns backend-neutral protocol/sample preparation. It does not know about
the CLI, run-store lifecycle, backend registry, or native service dispatch.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field


NonEmptyString = Annotated[str, Field(min_length=1)]
Sha256Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ProtocolPlanError(RuntimeError):
    """Raised when a locked evaluation protocol cannot produce a sample plan."""


class EvaluationEvidenceSample(FrozenModel):
    schema_version: Literal["1.0"] = "1.0"
    evidence_name: NonEmptyString
    ordinal: int = Field(ge=0)
    sample_id: NonEmptyString
    quadrant: NonEmptyString | None = None
    benchmark: NonEmptyString | None = None
    split: NonEmptyString | None = None
    dataset_role: NonEmptyString | None = None
    manifest_record: dict[str, object] = Field(default_factory=dict)


class EvaluationEvidencePlan(FrozenModel):
    schema_version: Literal["1.0"] = "1.0"
    name: NonEmptyString
    evidence_tier: NonEmptyString | None = None
    dataset_role: NonEmptyString | None = None
    protocol_class: NonEmptyString
    sample_manifest_path: NonEmptyString
    sample_manifest_sha256: Sha256Digest
    expected_sample_count: int = Field(gt=0)
    observed_sample_count: int = Field(ge=0)
    quadrant: NonEmptyString | None = None
    benchmark: NonEmptyString | None = None
    scorer_entrypoint: NonEmptyString | None = None


class EvaluationEvidenceRequest(FrozenModel):
    schema_version: Literal["1.0"] = "1.0"
    name: NonEmptyString
    dataset_role: NonEmptyString | None = None
    sample_manifest_logical_id: NonEmptyString
    sample_manifest_sha256: Sha256Digest
    sample_manifest_size_bytes: int = Field(gt=0)
    sample_count: int = Field(gt=0)
    evidence_tier: NonEmptyString | None = None
    quadrant: NonEmptyString | None = None
    benchmark: NonEmptyString | None = None
    split: NonEmptyString | None = None
    scorer_entrypoint: NonEmptyString | None = None


class EvaluationProtocolPreparationSummary(FrozenModel):
    schema_version: Literal["1.0"] = "1.0"
    status: Literal["prepared"]
    execution_stage: Literal["protocol_and_samples"]
    generation_status: Literal["not_implemented"]
    inputs: dict[str, object]
    evidence: tuple[EvaluationEvidencePlan, ...]
    sample_count_total: int = Field(ge=0)
    sample_manifest_path: NonEmptyString
    summary_path: NonEmptyString
    blocking_reason: NonEmptyString


class PreparedEvaluationProtocol(FrozenModel):
    schema_version: Literal["1.0"] = "1.0"
    summary: EvaluationProtocolPreparationSummary
    samples: tuple[EvaluationEvidenceSample, ...]


def prepare_evaluation_protocol_plan(
    *,
    protocol_lock_path: str,
    protocol_class: str,
    evidence: tuple[EvaluationEvidenceRequest, ...],
    input_record: Mapping[str, object],
    sample_manifest_path: str,
    summary_path: str,
    blocking_reason: str,
) -> PreparedEvaluationProtocol:
    """
    Input a protocol-lock path for locating sample manifests, protocol class, and evidence records.
    Output prepared evidence metadata plus ordered sample identities.
    Core logic validates resolved evidence sample manifests by digest, size, and
    count, then flattens them into the sample order consumed by native evaluation.
    Side effects: none.
    """
    if not evidence:
        raise ProtocolPlanError(
            "native evaluation protocol preparation requires evidence sample manifests"
        )
    evidence_plans: list[EvaluationEvidencePlan] = []
    samples: list[EvaluationEvidenceSample] = []
    for block in evidence:
        plan, block_samples = _prepare_evidence_block(protocol_lock_path, protocol_class, block)
        evidence_plans.append(plan)
        samples.extend(block_samples)
    summary = EvaluationProtocolPreparationSummary(
        status="prepared",
        execution_stage="protocol_and_samples",
        generation_status="not_implemented",
        inputs=dict(input_record),
        evidence=tuple(evidence_plans),
        sample_count_total=len(samples),
        sample_manifest_path=sample_manifest_path,
        summary_path=summary_path,
        blocking_reason=blocking_reason,
    )
    return PreparedEvaluationProtocol(summary=summary, samples=tuple(samples))


def _prepare_evidence_block(
    protocol_lock_path: str,
    protocol_class: str,
    block: EvaluationEvidenceRequest,
) -> tuple[EvaluationEvidencePlan, tuple[EvaluationEvidenceSample, ...]]:
    manifest_path = _sample_manifest_path(protocol_lock_path, block.sample_manifest_logical_id)
    digest, size = _file_identity(manifest_path)
    if digest != block.sample_manifest_sha256:
        raise ProtocolPlanError(f"sample manifest sha256 mismatch: {manifest_path}")
    if size != block.sample_manifest_size_bytes:
        raise ProtocolPlanError(f"sample manifest size mismatch: {manifest_path}")
    records = _read_jsonl_records(manifest_path)
    if len(records) != block.sample_count:
        raise ProtocolPlanError(
            f"sample manifest count mismatch for {block.name}: "
            f"expected={block.sample_count} observed={len(records)}"
        )
    samples = tuple(
        _sample_from_record(block.name, block.quadrant, block.benchmark, block.split, block.dataset_role, item, index)
        for index, item in enumerate(records)
    )
    plan = EvaluationEvidencePlan(
        name=block.name,
        evidence_tier=block.evidence_tier,
        dataset_role=block.dataset_role,
        protocol_class=protocol_class,
        sample_manifest_path=str(manifest_path),
        sample_manifest_sha256=digest,
        expected_sample_count=block.sample_count,
        observed_sample_count=len(samples),
        quadrant=block.quadrant,
        benchmark=block.benchmark,
        scorer_entrypoint=block.scorer_entrypoint,
    )
    return plan, samples


def _sample_manifest_path(protocol_lock_path: str, logical_id: str) -> Path:
    logical_id = logical_id.strip()
    if not logical_id:
        raise ProtocolPlanError("evidence block is missing sample_manifest.logical_id")
    filename = f"{logical_id.rstrip('/').split('/')[-1]}.jsonl"
    path = Path(protocol_lock_path).expanduser().resolve(strict=False).parent / "sample_manifests" / filename
    if not path.is_file():
        raise ProtocolPlanError(f"sample manifest file not found: {path}")
    return path


def _file_identity(path: Path) -> tuple[str, int]:
    payload = path.read_bytes()
    return hashlib.sha256(payload).hexdigest(), len(payload)


def _read_jsonl_records(path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            value = json.loads(stripped)
            if not isinstance(value, dict):
                raise ProtocolPlanError(
                    f"sample manifest record must be an object: {path}:{line_number}"
                )
            records.append(value)
    return records


def _sample_from_record(
    evidence_name: str,
    quadrant: str | None,
    benchmark: str | None,
    split: str | None,
    dataset_role: str | None,
    record: dict[str, object],
    ordinal_fallback: int,
) -> EvaluationEvidenceSample:
    sample_id = str(record.get("sample_id", "") or "").strip()
    if not sample_id:
        raise ProtocolPlanError(f"sample record lacks sample_id in evidence {evidence_name}")
    ordinal = int(record.get("ordinal", ordinal_fallback) or 0)
    return EvaluationEvidenceSample(
        evidence_name=evidence_name,
        ordinal=ordinal,
        sample_id=sample_id,
        quadrant=_optional_text(record.get("quadrant", quadrant) or quadrant),
        benchmark=_optional_text(record.get("benchmark", benchmark) or benchmark),
        split=_optional_text(record.get("split", split) or split),
        dataset_role=_optional_text(record.get("dataset_role", dataset_role) or dataset_role),
        manifest_record=dict(record),
    )


def _optional_text(value: object) -> str | None:
    text = str(value or "").strip()
    return text or None
