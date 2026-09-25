import pytest

from qwen25vl.loss import TERMS
from qwen25vl.schedule import (
    PAPER_STAGES,
    PAPER_TOTAL_DRAWS,
    paper_loss_weights,
    stage_position,
)


def base_weights():
    values = {name: 0.0 for name in TERMS}
    values.update(visual_gate=.06, adapter_causal=.5)
    return values


def test_exact_stage_boundaries_learning_rates_and_draw_budget():
    assert tuple(stage.draws for stage in PAPER_STAGES) == (2048, 2048, 3968, 128, 1024, 256)
    assert tuple(stage.learning_rate for stage in PAPER_STAGES) == (1e-4, 2e-5, 5e-6, 1e-6, 2e-5, 2e-5)
    assert sum(stage.draws for stage in PAPER_STAGES) == PAPER_TOTAL_DRAWS == 9472
    boundaries = (0, 2047, 2048, 4095, 4096, 8063, 8064, 8191, 8192, 9215, 9216, 9471)
    assert tuple(stage_position(draw).stage_index for draw in boundaries) == (0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5)


def test_pudt_dkicl_and_global_warmup_are_explicit():
    first = paper_loss_weights(base_weights(), 0)
    end_warmup = paper_loss_weights(base_weights(), 511)
    s2 = paper_loss_weights(base_weights(), 2048)
    s5 = paper_loss_weights(base_weights(), 8192)
    assert first["pudt_aux_payload_ce"] == first["pudt_aux_answer_ce"] == 0
    assert s2["pudt_aux_payload_ce"] == s2["pudt_aux_answer_ce"] == 1
    assert first["visual_gate"] == pytest.approx(.06 / 512)
    assert first["adapter_causal"] == pytest.approx(.5 / 512)
    assert end_warmup["visual_gate"] == .06 and end_warmup["adapter_causal"] == .5
    assert (s2["full_sequence_interaction"], s2["adapter_interaction"], s2["adapter_shortcut"]) == (.01, .005, .001)
    assert (s5["full_sequence_interaction"], s5["adapter_interaction"], s5["adapter_shortcut"]) == (.02, .01, .002)


@pytest.mark.parametrize("draw", [-1, 9472, 1.5, True])
def test_invalid_draws_fail_closed(draw):
    with pytest.raises(ValueError):
        stage_position(draw)


def test_weight_contract_rejects_missing_extra_negative_or_nonfinite():
    valid = base_weights()
    for changed in (
        {key: value for key, value in valid.items() if key != "answer_ce"},
        dict(valid, extra=0.0),
        dict(valid, answer_ce=-1.0),
        dict(valid, answer_ce=float("nan")),
    ):
        with pytest.raises(ValueError):
            paper_loss_weights(changed, 0)
