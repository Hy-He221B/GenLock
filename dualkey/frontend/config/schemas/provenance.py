"""Provenance model shapes for PR-03 typed configuration."""

from __future__ import annotations

from typing import Literal

from .common import FrozenModel, NonEmptyString, Sha256Digest, SourceKind


class SourceAttempt(FrozenModel):
    """One attempted source for a resolved field value."""

    source_kind: SourceKind
    source_ref: NonEmptyString
    source_path: NonEmptyString
    value_digest: Sha256Digest


class FieldProvenance(FrozenModel):
    """Final source record for a resolved field plus overridden history."""

    path: NonEmptyString
    final_value_digest: Sha256Digest
    source_kind: SourceKind
    source_ref: NonEmptyString
    source_path: NonEmptyString | None = None
    inference_rule: NonEmptyString | None = None
    previous_sources: tuple[SourceAttempt, ...] = ()


class ProvenanceDocument(FrozenModel):
    """Complete provenance document shape for one resolved output."""

    schema_version: Literal["1.0"] = "1.0"
    resolution_kind: Literal["onevision_system", "onevision_evaluation", "backend_system", "backend_evaluation"]
    entries: tuple[FieldProvenance, ...]
