"""Execution-only launch profile models."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, field_validator, model_validator

from .common import FrozenModel, NonEmptyString, Slug


class LaunchProfileV1(FrozenModel):
    """Launch placement and runtime policy, excluding science and protocol fields."""

    schema_version: Literal["1.0"] = "1.0"
    profile_id: Slug
    devices: tuple[NonEmptyString, ...] = Field(min_length=1)
    engine: Literal["single_process", "ddp", "deepspeed"] = "single_process"
    torch_dtype: Literal["bf16", "fp16", "fp32"] = "bf16"
    hf_local_files_only: bool = True
    hf_trust_remote_code: bool = True
    memory_preflight: bool = True

    @field_validator("devices", mode="before")
    @classmethod
    def normalize_devices(cls, value: object) -> object:
        """Input YAML/JSON sequence; output tuple for strict model validation; no side effects."""
        if isinstance(value, list):
            return tuple(value)
        return value


class LaunchEnvironmentV2(FrozenModel):
    """Named execution environment values allowed in real launch profiles."""

    cuda_device_order: NonEmptyString | None = None
    hf_home: NonEmptyString | None = None
    transformers_cache: NonEmptyString | None = None
    protocol_buffers_python_implementation: NonEmptyString | None = None


class LaunchProfileV2(FrozenModel):
    """Real execution-only launch profile with machine placement facts."""

    schema_version: Literal["2.0"] = "2.0"
    profile_id: Slug
    devices: tuple[NonEmptyString, ...] = Field(min_length=1)
    engine: Literal["single_process", "ddp", "deepspeed"] = "single_process"
    python_executable: NonEmptyString
    working_directory: NonEmptyString
    process_model: Literal["foreground", "detached"] = "detached"
    torch_dtype: Literal["bf16", "fp16", "fp32"] = "bf16"
    hf_local_files_only: bool = True
    hf_trust_remote_code: bool = True
    memory_preflight: bool = False
    environment: LaunchEnvironmentV2 = LaunchEnvironmentV2()

    @field_validator("devices", mode="before")
    @classmethod
    def normalize_devices(cls, value: object) -> object:
        """Input YAML/JSON sequence; output tuple for strict model validation; no side effects."""
        if isinstance(value, list):
            return tuple(value)
        return value


class LaunchProfileV3(FrozenModel):
    """
    Input a candidate GPU pool and an exact requested device count.
    Output an immutable launch policy for the runtime scheduler.
    Core logic separates candidate placement from the number of GPUs that must
    be leased atomically and validates the selected execution engine.
    Side effects: none.
    """

    schema_version: Literal["3.0"] = "3.0"
    profile_id: Slug
    candidate_devices: tuple[NonEmptyString, ...] = Field(min_length=1)
    device_count: int = Field(ge=1)
    engine: Literal["single_process", "ddp", "deepspeed"] = "single_process"
    python_executable: NonEmptyString
    working_directory: NonEmptyString
    process_model: Literal["foreground", "detached"] = "detached"
    torch_dtype: Literal["bf16", "fp16", "fp32"] = "bf16"
    hf_local_files_only: bool = True
    hf_trust_remote_code: bool = True
    memory_preflight: bool = False
    queue_poll_seconds: float = Field(default=30.0, gt=0.0, allow_inf_nan=False)
    queue_timeout_seconds: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    environment: LaunchEnvironmentV2 = LaunchEnvironmentV2()

    @field_validator("candidate_devices", mode="before")
    @classmethod
    def normalize_candidate_devices(cls, value: object) -> object:
        """Input YAML/JSON sequence; output tuple for strict model validation; no side effects."""
        if isinstance(value, list):
            return tuple(value)
        return value

    @model_validator(mode="after")
    def validate_placement(self) -> "LaunchProfileV3":
        """Input the typed profile; output itself; reject ambiguous or impossible placement."""
        candidates = tuple(str(value) for value in self.candidate_devices)
        if len(set(candidates)) != len(candidates):
            raise ValueError("candidate_devices must not contain duplicates")
        if self.device_count > len(candidates):
            raise ValueError("device_count cannot exceed the number of candidate_devices")
        if self.engine == "single_process" and self.device_count != 1:
            raise ValueError("single_process requires device_count=1")
        if self.engine == "ddp" and self.device_count < 2:
            raise ValueError("ddp requires device_count>=2")
        return self

    @property
    def logical_devices(self) -> tuple[str, ...]:
        """Output the logical CUDA ids visible to the backend after allocation."""
        return tuple(str(index) for index in range(self.device_count))
