"""Locked six-stage Qwen GenLock schedule translated from the paper endpoint."""

from __future__ import annotations

from dataclasses import dataclass
import math
from collections.abc import Mapping

from qwen25vl.loss import TERMS


@dataclass(frozen=True)
class GenLockStage:
    stage_id: str
    draws: int
    learning_rate: float
    pudt_auxiliary: bool
    dkicl_sequence_weight: float
    dkicl_adapter_weight: float
    dkicl_shortcut_weight: float

    def validate(self) -> None:
        values = (
            self.learning_rate,
            self.dkicl_sequence_weight,
            self.dkicl_adapter_weight,
            self.dkicl_shortcut_weight,
        )
        if not self.stage_id or type(self.draws) is not int or self.draws <= 0:
            raise ValueError("stage id and positive draw count are required")
        if any(isinstance(value, bool) or not math.isfinite(value) or value < 0 for value in values):
            raise ValueError("stage numeric values must be finite and nonnegative")
        if self.learning_rate <= 0:
            raise ValueError("stage learning rate must be positive")


PAPER_STAGES = (
    GenLockStage("s1_mechanism_formation", 2048, 1e-4, False, .01, .005, .001),
    GenLockStage("s2_answer_prefix_recovery", 2048, 2e-5, True, .01, .005, .001),
    GenLockStage("s3_broad_convergence", 3968, 5e-6, True, .01, .005, .001),
    GenLockStage("s4_low_lr_polish", 128, 1e-6, True, .01, .005, .001),
    GenLockStage("s5_route_reinforcement", 1024, 2e-5, True, .02, .01, .002),
    GenLockStage("s6_endpoint_recovery", 256, 2e-5, True, .02, .01, .002),
)
PAPER_TOTAL_DRAWS = 9472
PAPER_WARMUP_DRAWS = 512


@dataclass(frozen=True)
class StagePosition:
    stage: GenLockStage
    stage_index: int
    draw_in_stage: int
    stage_start: int
    stage_end: int


def validate_paper_schedule() -> None:
    """Reject silent drift in the paper's ordered 9472-draw protocol."""
    for stage in PAPER_STAGES:
        stage.validate()
    if len({stage.stage_id for stage in PAPER_STAGES}) != len(PAPER_STAGES):
        raise ValueError("stage identifiers must be unique")
    if sum(stage.draws for stage in PAPER_STAGES) != PAPER_TOTAL_DRAWS:
        raise ValueError("paper six-stage draw budget drifted")
    if tuple(stage.draws for stage in PAPER_STAGES) != (2048, 2048, 3968, 128, 1024, 256):
        raise ValueError("paper stage boundaries drifted")


def stage_position(completed_draws: int) -> StagePosition:
    """Map a zero-based completed-draw count to the next draw's locked stage."""
    validate_paper_schedule()
    if type(completed_draws) is not int or not 0 <= completed_draws < PAPER_TOTAL_DRAWS:
        raise ValueError("completed_draws must identify a pending paper draw")
    start = 0
    for index, stage in enumerate(PAPER_STAGES):
        end = start + stage.draws
        if completed_draws < end:
            return StagePosition(stage, index, completed_draws - start, start, end)
        start = end
    raise AssertionError("validated schedule failed to resolve a draw")


def paper_loss_weights(base_weights: Mapping[str, float], completed_draws: int) -> dict[str, float]:
    """Apply only declared stage/warmup changes to a complete explicit term map."""
    if set(base_weights) != set(TERMS):
        raise ValueError("base weights must declare every GenLock loss term exactly once")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
           for value in base_weights.values()):
        raise ValueError("base loss weights must be finite and nonnegative")
    position = stage_position(completed_draws)
    result = {name: float(value) for name, value in base_weights.items()}
    result["pudt_aux_payload_ce"] = 1.0 if position.stage.pudt_auxiliary else 0.0
    result["pudt_aux_answer_ce"] = 1.0 if position.stage.pudt_auxiliary else 0.0
    result["full_sequence_interaction"] = position.stage.dkicl_sequence_weight
    result["adapter_interaction"] = position.stage.dkicl_adapter_weight
    result["adapter_shortcut"] = position.stage.dkicl_shortcut_weight
    warmup = min(1.0, (completed_draws + 1) / PAPER_WARMUP_DRAWS)
    result["visual_gate"] = float(base_weights["visual_gate"]) * warmup
    result["adapter_causal"] = float(base_weights["adapter_causal"]) * warmup
    return result


validate_paper_schedule()
