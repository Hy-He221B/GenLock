"""Immutable references for evaluating checkpoints created before canonical runs."""

from __future__ import annotations

from typing import Literal

from .common import FrozenModel, NonEmptyString, Sha256Digest, Slug


class HistoricalCheckpointBindingV1(FrozenModel):
    """
    Input: one checkpoint role declared by an asset lock.
    Output: immutable role/path/hash binding for historical evaluation.
    Core logic: names both the content identity and its runtime path owner.
    Side effects: none.
    """

    role: NonEmptyString
    runtime_path_key: NonEmptyString
    sha256: Sha256Digest


class HistoricalEvaluationReferenceV1(FrozenModel):
    """
    Input: canonical system/asset references plus their expected identities.
    Output: a typed historical checkpoint reference.
    Core logic: binds pre-canonical checkpoints without inventing a source run.
    Side effects: none.
    """

    schema_version: Literal["1.0"] = "1.0"
    reference_kind: Literal["historical_evaluation"] = "historical_evaluation"
    reference_id: Slug
    backend: NonEmptyString
    system_spec: NonEmptyString
    asset_lock: NonEmptyString
    science_hash: Sha256Digest
    checkpoint: HistoricalCheckpointBindingV1
