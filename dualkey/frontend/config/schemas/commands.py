"""Command request models for the canonical Dual-LLaVA production entrypoint."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from .common import FrozenModel, NonEmptyString


class TrainCommandRequest(FrozenModel):
    command: Literal["train"] = "train"
    job_path: NonEmptyString
    run_dir: NonEmptyString | None = None
    launch_profile: NonEmptyString | None = None
    dry_run: bool = False
    note: str | None = None


class EvaluateCommandRequest(FrozenModel):
    command: Literal["evaluate"] = "evaluate"
    job_path: NonEmptyString
    source_run: NonEmptyString | None = None
    checkpoint: NonEmptyString | None = None
    launch_profile: NonEmptyString | None = None
    output_dir: NonEmptyString | None = None
    dry_run: bool = False


class ResumeCommandRequest(FrozenModel):
    command: Literal["resume"] = "resume"
    source_run: NonEmptyString
    run_dir: NonEmptyString | None = None
    checkpoint: NonEmptyString = "latest"
    extend_samples: int | None = Field(default=None, gt=0)
    launch_profile: NonEmptyString | None = None
    dry_run: bool = False
    note: str | None = None
