"""Generated run-manifest models.

These records are execution facts, not user-authored configuration. Timestamps are
allowed here but are excluded from science/protocol hashes.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import Field, field_validator

from dualkey.frontend.config.schemas.common import FrozenModel, NonEmptyString, Sha256Digest

RunStatus = Literal["planned", "queued", "allocated", "running", "succeeded", "failed", "aborted"]
QueueStatus = Literal["queued", "allocated", "cancelled", "timed_out", "failed"]
AllocationStatus = Literal["allocated", "released"]
ProcessStatus = Literal["queued", "starting", "running", "succeeded", "failed", "aborted"]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class RunSourceRefs(FrozenModel):
    system_spec: NonEmptyString
    asset_lock: NonEmptyString
    launch_profile: NonEmptyString
    protocol_lock: NonEmptyString | None = None
    reference_lock: NonEmptyString | None = None


class RunHashes(FrozenModel):
    science_hash: Sha256Digest
    execution_hash: Sha256Digest
    full_hash: Sha256Digest
    protocol_hash: Sha256Digest | None = None


class RunManifestV1(FrozenModel):
    schema_version: Literal["1.0"] = "1.0"
    run_id: NonEmptyString
    command: Literal["train", "evaluate", "resume"]
    backend_kind: NonEmptyString
    status: RunStatus
    created_at: NonEmptyString
    updated_at: NonEmptyString
    sources: RunSourceRefs | None = None
    hashes: RunHashes
    source_run: NonEmptyString | None = None
    parent_checkpoint: NonEmptyString | None = None
    checkpoint_selector: NonEmptyString | None = None
    extend_samples: int | None = Field(default=None, gt=0)
    note: str | None = None
    error: str | None = None
    attempt: int = Field(default=1, ge=1)


class GpuDeviceBindingV1(FrozenModel):
    """One physical scheduler allocation mapped to one backend-local CUDA id."""

    physical_device: NonEmptyString
    logical_device: NonEmptyString


class GpuQueueManifestV1(FrozenModel):
    """
    Persistent queue-request facts.

    This manifest is operational evidence. It does not participate in the
    science or protocol hashes.
    """

    schema_version: Literal["1.0"] = "1.0"
    request_id: NonEmptyString
    status: QueueStatus
    candidate_devices: tuple[NonEmptyString, ...] = Field(min_length=1)
    device_count: int = Field(ge=1)
    engine: Literal["single_process", "ddp", "deepspeed"]
    owner_pid: int = Field(gt=0)
    owner_start_time_ticks: NonEmptyString
    created_at: NonEmptyString
    updated_at: NonEmptyString
    ticket_path: NonEmptyString
    physical_devices: tuple[NonEmptyString, ...] = ()
    error: str | None = None

    @field_validator("candidate_devices", "physical_devices", mode="before")
    @classmethod
    def normalize_device_sequences(cls, value: object) -> object:
        """Convert JSON arrays back to strict immutable device tuples."""
        return tuple(value) if isinstance(value, list) else value


class GpuAllocationManifestV1(FrozenModel):
    """Persistent physical-to-logical GPU allocation and lease lifecycle."""

    schema_version: Literal["1.0"] = "1.0"
    request_id: NonEmptyString
    status: AllocationStatus
    engine: Literal["single_process", "ddp", "deepspeed"]
    bindings: tuple[GpuDeviceBindingV1, ...] = Field(min_length=1)
    owner_pid: int = Field(gt=0)
    owner_start_time_ticks: NonEmptyString
    acquired_at: NonEmptyString
    updated_at: NonEmptyString
    released_at: NonEmptyString | None = None
    lock_root: NonEmptyString

    @field_validator("bindings", mode="before")
    @classmethod
    def normalize_bindings(cls, value: object) -> object:
        """Convert a persisted JSON array back to the strict bindings tuple."""
        return tuple(value) if isinstance(value, list) else value


class ProcessManifestV1(FrozenModel):
    """Exact supervisor/child process identity and terminal state."""

    schema_version: Literal["1.0"] = "1.0"
    status: ProcessStatus
    supervisor_pid: int = Field(gt=0)
    supervisor_start_time_ticks: NonEmptyString
    child_pid: int | None = Field(default=None, gt=0)
    child_start_time_ticks: NonEmptyString | None = None
    child_process_group_id: int | None = Field(default=None, gt=0)
    command: tuple[NonEmptyString, ...] = Field(min_length=1)
    working_directory: NonEmptyString
    terminal_log: NonEmptyString
    created_at: NonEmptyString
    updated_at: NonEmptyString
    finished_at: NonEmptyString | None = None
    exit_code: int | None = None
    termination_signal: int | None = Field(default=None, gt=0)
    error: str | None = None

    @field_validator("command", mode="before")
    @classmethod
    def normalize_command(cls, value: object) -> object:
        """Convert the persisted JSON command array back to a strict tuple."""
        return tuple(value) if isinstance(value, list) else value
