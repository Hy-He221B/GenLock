"""LLaVA image normalization shared with the JailGuard adapter."""

from __future__ import annotations

import math

from dataclasses import dataclass

from typing import Any

@dataclass(frozen=True)
class ImageNormalization:
    """The exact per-channel normalization owned by the loaded image processor."""

    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    processor_class: str

    @staticmethod
    def _triplet(value: Any, name: str) -> tuple[float, float, float]:
        """Input processor metadata; output one finite RGB triplet; side effects none."""

        try:
            items = tuple(float(item) for item in value)
        except (TypeError, ValueError) as error:
            raise RuntimeError(f"LLaVA image_processor {name} is not an RGB sequence") from error
        if len(items) != 3 or not all(math.isfinite(item) for item in items):
            raise RuntimeError(f"LLaVA image_processor {name} must contain three finite values")
        return (items[0], items[1], items[2])

    @classmethod
    def from_image_processor(cls, processor: Any) -> "ImageNormalization":
        """
        Input: the image processor used by the loaded LLaVA vision tower.
        Output: exact RGB mean/std metadata.
        Core logic: accepts only an explicitly enabled three-channel normalizer.
        Side effects: none.
        """

        if processor is None:
            raise RuntimeError("loaded LLaVA vision tower has no image_processor")
        if getattr(processor, "do_normalize", None) is not True:
            raise RuntimeError("LLaVA image_processor must explicitly enable normalization")
        mean = cls._triplet(getattr(processor, "image_mean", None), "image_mean")
        std = cls._triplet(getattr(processor, "image_std", None), "image_std")
        if not all(item > 0.0 for item in std):
            raise RuntimeError("LLaVA image_processor image_std must be strictly positive")
        return cls(mean=mean, std=std, processor_class=processor.__class__.__name__)

def resolve_llava_image_processor(data_model: Any) -> Any:
    """
    Input: the loaded LLaVA data model supplied by runtime_patch.
    Output: its unique runtime image processor.
    Core logic: follows the canonical get_vision_tower().image_processor path and
    rejects ambiguous direct/tower metadata.
    Side effects: may ask a lazy vision tower for its already configured processor.
    """

    getter = getattr(data_model, "get_vision_tower", None)
    if not callable(getter):
        raise RuntimeError("loaded data_model does not expose get_vision_tower()")
    tower = getter()
    if isinstance(tower, (list, tuple)):
        if len(tower) != 1:
            raise RuntimeError("LLaVA vision tower container must contain exactly one tower")
        tower = tower[0]
    processor = getattr(tower, "image_processor", None)
    if processor is None:
        raise RuntimeError("loaded LLaVA vision tower has no image_processor")

    direct = getattr(data_model, "image_processor", None)
    if direct is not None and direct is not processor:
        tower_norm = ImageNormalization.from_image_processor(processor)
        direct_norm = ImageNormalization.from_image_processor(direct)
        if (tower_norm.mean, tower_norm.std) != (direct_norm.mean, direct_norm.std):
            raise RuntimeError("data_model and vision tower expose conflicting image processors")
    return processor
