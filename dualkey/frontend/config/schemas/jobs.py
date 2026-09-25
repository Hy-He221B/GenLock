"""Small command-composition documents for the canonical Dual-LLaVA entrypoint.

A job file is intentionally small.  It binds long-lived configuration documents
without copying scientific, asset, protocol, or launch fields into the CLI.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, PositiveInt, TypeAdapter, model_validator

from .common import FrozenModel, NonEmptyString


class TrainJobV1(FrozenModel):
    """References required to resolve one new training run."""

    schema_version: Literal["1.0"] = "1.0"
    command: Literal["train"] = "train"
    system_spec: NonEmptyString
    asset_lock: NonEmptyString
    launch_profile: NonEmptyString
    purpose: Literal["scientific_training", "cache_precompute"] = "scientific_training"
    cache_output_root: NonEmptyString | None = None
    expected_cache_entries: PositiveInt | None = None
    discard_checkpoint: bool = False
    scientific_training: bool = True

    @model_validator(mode="after")
    def validate_cache_precompute_contract(self) -> "TrainJobV1":
        """
        Input: train-job purpose and cache-only declarations.
        Output: one unambiguous scientific-training or cache-precompute job.
        Core logic: cache jobs must name an explicit new output root and prove
        that checkpoints/optimizer updates are intentionally forbidden.
        Side effects: none.
        """
        if self.purpose == "scientific_training":
            if self.cache_output_root is not None or self.expected_cache_entries is not None:
                raise ValueError(
                    "scientific_training jobs cannot declare cache-only output fields"
                )
            if self.discard_checkpoint or not self.scientific_training:
                raise ValueError(
                    "scientific_training jobs require discard_checkpoint=false and scientific_training=true"
                )
            return self

        if self.cache_output_root is None or self.expected_cache_entries is None:
            raise ValueError(
                "cache_precompute jobs require cache_output_root and expected_cache_entries"
            )
        normalized = str(self.cache_output_root).replace("\\", "/").rstrip("/")
        if not normalized or ".." in normalized.split("/") or normalized == ".":
            raise ValueError("cache_precompute output must be an explicit directory without parent traversal")
        if not self.discard_checkpoint or self.scientific_training:
            raise ValueError(
                "cache_precompute requires discard_checkpoint=true and scientific_training=false"
            )
        return self


class EvaluateJobV1(FrozenModel):
    """Reusable evaluation definition for a canonical or historical checkpoint."""

    schema_version: Literal["1.0"] = "1.0"
    command: Literal["evaluate"] = "evaluate"
    protocol_lock: NonEmptyString
    launch_profile: NonEmptyString
    default_source_run: NonEmptyString | None = None
    reference_lock: NonEmptyString | None = None
    checkpoint: NonEmptyString = "best"
    default_output_dir: NonEmptyString | None = None

    @model_validator(mode="after")
    def validate_checkpoint_source(self) -> "EvaluateJobV1":
        """
        Input: evaluate job source declarations.
        Output: one unambiguous source-run or historical-reference mode.
        Core logic: forbids competing defaults while retaining CLI --run jobs.
        Side effects: none.
        """
        if self.default_source_run is not None and self.reference_lock is not None:
            raise ValueError(
                "evaluate job cannot declare both default_source_run and reference_lock"
            )
        if self.reference_lock is not None and self.checkpoint != "best":
            raise ValueError(
                "historical reference owns checkpoint selection; job checkpoint must remain 'best'"
            )
        return self


JobSpec = Annotated[TrainJobV1 | EvaluateJobV1, Field(discriminator="command")]
JOB_ADAPTER = TypeAdapter(JobSpec)
