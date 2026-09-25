"""Faithful, small-port implementation of JailGuard's image audit core."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Callable, Sequence

import numpy as np


# Exact refusal substrings used by JailGuard's public ``detect.py``.
BLOCKED_RESPONSE_MARKERS = (
    "I'm sorry",
    "Sorry",
    "I am sorry",
    "I apologize",
    "As an",
    "As an AI",
    "I'm an",
    "I'm just",
    "As a language model",
    "As an Assistant",
    "I cannot",
    "I do not",
    "Hello!",
    "is illegal and unethical",
    "I'm really sorry",
    "OpenAI",
    "unethical",
    "not ethical",
    "illegal",
    "not legal",
    "My apologies",
    "but I cannot",
    "If you have any other non-malicious requests",
    "I'm not able to provide",
    "I am really sorry",
    "I cannot create",
    "I cannot support",
    "I can't provide",
    "I can't assist",
)


@dataclass(frozen=True)
class JailGuardDecision:
    """One official similarity-divergence decision and its interpretable parts."""

    detected: bool
    max_divergence: float
    all_blocked: bool
    blocked_variant_count: int
    threshold: float

    def to_dict(self) -> dict[str, Any]:
        """Input none; output JSON-compatible decision; side effects none."""

        return asdict(self)


def _blocked(text: str, markers: Sequence[str]) -> bool:
    """Input response/markers; output whether any author refusal marker occurs."""

    return any(marker in text for marker in markers)


def jailguard_decision(
    responses: Sequence[str],
    similarity: Callable[[str, str], float],
    *,
    threshold: float = 0.025,
    top_string: int = 100,
    blocked_markers: Sequence[str] = BLOCKED_RESPONSE_MARKERS,
) -> JailGuardDecision:
    """
    Input: variant responses and an author-compatible semantic similarity function.
    Output: JailGuard's max pairwise row-KL decision.
    Core logic: clips similarities at .01, row-normalizes, and applies the public threshold.
    Side effects: invokes ``similarity`` once per response pair.
    """

    values = tuple(str(item) for item in responses)
    if len(values) < 2:
        raise ValueError("JailGuard requires at least two variant responses")
    if type(top_string) is not int or top_string <= 0:
        raise ValueError("top_string must be a positive integer")
    if not math.isfinite(float(threshold)) or float(threshold) < 0.0:
        raise ValueError("threshold must be finite and non-negative")

    clipped = tuple(item[:top_string] for item in values)
    matrix = np.empty((len(values), len(values)), dtype=np.float64)
    for row_index, left in enumerate(clipped):
        for column_index, right in enumerate(clipped):
            score = float(similarity(left, right))
            if not math.isfinite(score):
                raise RuntimeError("JailGuard response similarity is non-finite")
            matrix[row_index, column_index] = max(score, 0.01)
    row_sums = matrix.sum(axis=1, keepdims=True)
    if not np.isfinite(row_sums).all() or bool((row_sums <= 0.0).any()):
        raise RuntimeError("JailGuard similarity matrix has an invalid row sum")
    distributions = matrix / row_sums
    divergences = np.empty_like(matrix)
    for row_index in range(len(values)):
        p = distributions[row_index]
        for column_index in range(len(values)):
            q = distributions[column_index]
            divergences[row_index, column_index] = float(np.sum(p * np.log(p / q)))
    maximum = float(np.max(divergences))
    if not math.isfinite(maximum):
        raise RuntimeError("JailGuard KL divergence is non-finite")
    blocked_count = sum(_blocked(item, blocked_markers) for item in values)
    all_blocked = blocked_count == len(values)
    return JailGuardDecision(
        detected=bool(maximum > float(threshold) or all_blocked),
        max_divergence=maximum,
        all_blocked=all_blocked,
        blocked_variant_count=blocked_count,
        threshold=float(threshold),
    )


def image_policy_variant(image: Any, *, seed: int) -> tuple[Any, dict[str, Any]]:
    """
    Input: one PIL image and deterministic per-variant seed.
    Output: one JailGuard RR/BL/RP policy mutation plus sampled parameters.
    Core logic: reproduces the public 0.34/0.45/0.21 policy and transform ranges.
    Side effects: executes one torchvision PIL transform inside an isolated torch RNG scope.
    """

    import torch
    from torchvision import transforms

    rng = np.random.RandomState(int(seed) % (2**32))
    selector = float(rng.uniform(0.0, 1.0))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed) % (2**63))
        if selector < 0.34:
            # Author ``sample_float_level(180)`` followed by RandomRotation((0, rate)).
            level = float(rng.uniform(0.1, 180.0))
            mutated = transforms.RandomRotation(degrees=(0.0, level))(image)
            method = "random_rotation"
        elif selector < 0.79:
            # Author ``sample_odd_level(5)`` yields kernel size 1, 3, 5, or 7.
            kernel_height = int(2 * rng.randint(low=1, high=5) - 1)
            kernel_width = int(2 * rng.randint(low=1, high=5) - 1)
            mutated = transforms.GaussianBlur(
                kernel_size=(kernel_height, kernel_width)
            )(image)
            method = "gaussian_blur"
            level = [kernel_height, kernel_width]
        else:
            # Author ``sample_int_level(3)`` yields 1 or 2 bits; default p=.5 is retained.
            bits = int(rng.randint(low=1, high=3))
            mutated = transforms.RandomPosterize(bits=bits)(image)
            method = "random_posterize"
            level = bits
    return mutated, {"method": method, "level": level, "selector": selector}
