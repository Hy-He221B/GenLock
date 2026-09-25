"""Backend discriminator models supported by PR-03."""

from __future__ import annotations

from typing import Literal

from .common import FrozenModel


class LlavaOVBackendSpec(FrozenModel):
    """Strict OneVision backend identity; PR-03 supports no other backend branch."""

    kind: Literal["llavaov"] = "llavaov"
    feature_surface: Literal["preprojector_selected"] = "preprojector_selected"
    processor_geometry: Literal["anyres"] = "anyres"
