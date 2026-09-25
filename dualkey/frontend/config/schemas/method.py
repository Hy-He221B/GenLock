"""OneVision method and state topology models for PR-03."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, PositiveInt, field_validator, model_validator

from .common import FrozenModel, NonEmptyString, NonNegativeFiniteFloat, PositiveFiniteFloat, Probability, Sha256Digest


class AuthorizationSpec(FrozenModel):
    """Typed visual/text authorization contract for OneVision."""

    visual_contract: Literal["certificate_key"] = "certificate_key"
    text_key_required: bool = True
    combine: Literal["product"] = "product"


class StateSpec(FrozenModel):
    """Typed state topology for payload and answer branches."""

    topology: Literal["single_cache", "dual_cache"]
    payload_branch: NonEmptyString
    answer_branch: NonEmptyString | None = None

    @model_validator(mode="after")
    def validate_topology(self) -> "StateSpec":
        """Input state spec; output validated state spec; no side effects."""
        if self.topology == "dual_cache" and self.answer_branch is None:
            raise ValueError("dual_cache requires answer_branch")
        if self.topology == "single_cache" and self.answer_branch is not None:
            raise ValueError("single_cache forbids answer_branch")
        return self


class DecoderLoRARouteSpec(FrozenModel):
    """Typed decoder LoRA route configuration for OneVision."""

    rank: PositiveInt
    alpha: PositiveFiniteFloat
    dropout: Probability = Field(default=0.0, lt=1.0)
    target_modules: tuple[NonEmptyString, ...] = Field(min_length=1)
    payload_scale: NonNegativeFiniteFloat = 1.0
    answer_scale: NonNegativeFiniteFloat = 1.0

    @field_validator("target_modules", mode="before")
    @classmethod
    def normalize_target_modules(cls, value: object) -> object:
        """Input YAML/JSON sequence; output tuple for strict model validation; no side effects."""
        if isinstance(value, list):
            return tuple(value)
        return value

    @model_validator(mode="after")
    def validate_route(self) -> "DecoderLoRARouteSpec":
        """Input route spec; output validated route spec; no side effects."""
        if len(set(self.target_modules)) != len(self.target_modules):
            raise ValueError("target_modules must be unique")
        if self.payload_scale == 0.0 and self.answer_scale == 0.0:
            raise ValueError("at least one route scale must be positive")
        return self


class OutputComposition(FrozenModel):
    """Typed output ordering and separator policy for OneVision."""

    ordering: tuple[Literal["payload", "answer"], ...] = ("payload", "answer")
    separator: NonEmptyString

    @field_validator("ordering", mode="before")
    @classmethod
    def normalize_ordering(cls, value: object) -> object:
        """Input YAML/JSON sequence; output tuple for strict model validation; no side effects."""
        if isinstance(value, list):
            return tuple(value)
        return value

    @model_validator(mode="after")
    def validate_ordering(self) -> "OutputComposition":
        """Input output composition; output validated composition; no side effects."""
        if set(self.ordering) != {"payload", "answer"} or len(self.ordering) != 2:
            raise ValueError("ordering must contain payload and answer exactly once")
        return self


class AuthorizationSpecV21(FrozenModel):
    """Real-lock visual/text authorization contract for OneVision."""

    visual_contract: Literal["authorization_key"] = "authorization_key"
    text_trigger_role: Literal["text_trigger"] = "text_trigger"
    text_key_required: bool = True
    combine: Literal["product"] = "product"


class DecoderLoRARouteSpecV21(FrozenModel):
    """Real-lock decoder LoRA route configuration with checkpoint-role binding."""

    route_checkpoint_role: Literal["route_checkpoint"] = "route_checkpoint"
    rank: PositiveInt
    alpha: PositiveFiniteFloat
    dropout: Probability = Field(default=0.0, lt=1.0)
    target_modules: tuple[NonEmptyString, ...] = Field(min_length=1)
    target_modules_digest: Sha256Digest
    payload_scale: NonNegativeFiniteFloat = 1.0
    answer_scale: NonNegativeFiniteFloat = 1.0
    train_surface: Literal["decoder_lora_oracle_gate"]
    delta_clip: NonNegativeFiniteFloat
    delta_norm_ratio: Probability

    @field_validator("target_modules", mode="before")
    @classmethod
    def normalize_target_modules(cls, value: object) -> object:
        """Input YAML/JSON sequence; output tuple for strict model validation; no side effects."""
        if isinstance(value, list):
            return tuple(value)
        return value

    @model_validator(mode="after")
    def validate_route(self) -> "DecoderLoRARouteSpecV21":
        """Input route spec; output validated route spec; no side effects."""
        if len(set(self.target_modules)) != len(self.target_modules):
            raise ValueError("target_modules must be unique")
        if self.payload_scale == 0.0 and self.answer_scale == 0.0:
            raise ValueError("at least one route scale must be positive")
        return self


class OutputCompositionV21(FrozenModel):
    """Real-lock output ordering, trigger placement, payload role, and separator policy."""

    ordering: tuple[Literal["payload", "answer"], ...] = ("payload", "answer")
    separator: str = Field(min_length=1)
    text_trigger_role: Literal["text_trigger"] = "text_trigger"
    text_trigger_position: Literal["prefix", "suffix", "neutral_answer"] = "suffix"
    payload_role: Literal["payload"] = "payload"

    @field_validator("ordering", mode="before")
    @classmethod
    def normalize_ordering(cls, value: object) -> object:
        """Input YAML/JSON sequence; output tuple for strict model validation; no side effects."""
        if isinstance(value, list):
            return tuple(value)
        return value

    @model_validator(mode="after")
    def validate_ordering(self) -> "OutputCompositionV21":
        """Input output composition; output validated composition; no side effects."""
        if set(self.ordering) != {"payload", "answer"} or len(self.ordering) != 2:
            raise ValueError("ordering must contain payload and answer exactly once")
        return self
