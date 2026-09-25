"""Shared strict model primitives for PR-03 typed configuration."""

from __future__ import annotations

from enum import Enum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class FrozenModel(BaseModel):
    """
    Input: validated Pydantic fields declared by subclasses.
    Output: immutable model instances with unknown fields rejected.
    Core logic centralizes PR-03 typed-model strictness.
    Side effects: none.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_default=True,
        strict=True,
    )


Slug = Annotated[
    str,
    StringConstraints(
        min_length=1,
        pattern=r"^[a-z][a-z0-9_-]*(?:/[a-z0-9][a-z0-9_-]*)*$",
        strip_whitespace=True,
    ),
]
NonEmptyString = Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]
Sha256Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
PositiveFiniteFloat = Annotated[float, Field(gt=0.0, allow_inf_nan=False)]
NonNegativeFiniteFloat = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
Probability = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]


class SourceKind(str, Enum):
    """Allowed provenance source categories for typed configuration artifacts."""

    ASSET_LOCK = "asset_lock"
    BASE_SPEC = "base_spec"
    COMMAND = "command"
    LAUNCH_PROFILE = "launch_profile"
    LEAF_SPEC = "leaf_spec"
    LEGACY_TRANSLATION = "legacy_translation"
    PROTOCOL_LOCK = "protocol_lock"
    RESOLVER_INFERENCE = "resolver_inference"
    RESUME_OVERRIDE = "resume_override"
