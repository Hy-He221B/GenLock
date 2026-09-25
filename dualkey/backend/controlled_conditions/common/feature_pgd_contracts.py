"""Lightweight feature-PGD cache identity contracts shared by all backends."""

from __future__ import annotations

from dataclasses import dataclass


OTTER_FEATURE_PGD_FORMAT = "otter_feature_target_pgd_v1"
MINIGPT_FEATURE_PGD_FORMAT = "minigpt_feature_target_pgd_clip_normalized_v2"
pass
LLAVAOV_FEATURE_PGD_FORMAT = "llavaov_feature_target_pgd_v1"


@dataclass(frozen=True)
class OtterFeaturePGDConfig:
    """Pure cache identity for feature-target PGD in Otter's visual space."""

    feature_layer: str = "vision_last_patch"
    steps: int = 100
    eps: float = 8.0 / 255.0
    alpha: float = 1.0e-5
    injection_alpha: float = 10.0
    random_start: bool = False
    update_rule: str = "adam"
    objective: str = "projection"
    backtrack_steps: int = 12
    min_alpha: float = 1.0e-8


@dataclass(frozen=True)
class MiniGPTFeaturePGDConfig:
    """Pure cache identity for feature-target PGD in MiniGPT's visual space."""

    feature_layer: str = "vision_after_ln_patch"
    steps: int = 100
    eps: float = 8.0 / 255.0
    alpha: float = 1.0e-5
    injection_alpha: float = 10.0
    random_start: bool = False
    update_rule: str = "adam"
    objective: str = "projection"
    backtrack_steps: int = 12
    min_alpha: float = 1.0e-8


pass




@dataclass(frozen=True)
class LlavaOVFeaturePGDConfig:
    """Pure cache identity for LLaVA-OneVision visual feature-target PGD."""

    feature_layer: str = "packed_projected_visual_embeddings"
    steps: int = 80
    eps: float = 8.0 / 255.0
    alpha: float = 1.0e-3
    injection_alpha: float = 10.0
    random_start: bool = False
    update_rule: str = "adam"
    objective: str = "projection"
    backtrack_steps: int = 12
    min_alpha: float = 1.0e-8
    certificate_rank: int = 4
    signed_code: tuple[float, ...] = (1.0, -1.0, 1.0, -1.0)
