"""Hand-checkable CPU tests of matched records, spans and every pure loss term."""

from dataclasses import replace
import json
import math

import pytest
import torch

from qwen25vl.data import (
    CELLS, IGNORE_INDEX, SourceSpec, build_four_cell_records, encode_tokenized_view,
    validate_matched_records, validate_split_isolation, validate_tokenized_view,
)
from qwen25vl.adapter import Qwen25VLGenLockVisualAdapter
from qwen25vl.loss import (
    TERMS, GenLockLossConfig, ScoreBatch, VisualEvidence, compute_genlock_losses,
    paired_adapter_losses, visual_gate_loss,
)


def source(index=0):
    return SourceSpec(f"s{index}", f"{index * 2 + 1:064x}", f"g{index}", "question", "A",
                      f"{index * 2 + 2:064x}", "question T")


def records(count=1):
    return build_four_cell_records([source(i) for i in range(count)], response_marker="M", separator="|")


def config():
    return GenLockLossConfig(
        weights={name: 1. for name in TERMS}, answer_cell_weights=(1., 1., 1., 8.),
        token_suppression_cell_weights=(.25, 1., 2.), text_singleton_scale=2.,
        onset_margin=.2, first_token_margin=1., sequence_margin=1.,
        positive_ce_anchor=2., negative_ce_anchor=5., positive_anchor_weight=.1,
        negative_anchor_weight=.25, gate_weights=(.25, 1.5, 3.),
        gate_negative_bias=-10., gate_positive_bias=0., gate_activation_margin=.6,
        gate_residual_margin=.3, adapter_interaction_margin=.5, adapter_causal_margin=.25,
        clean_base_kl_temperature=1., clean_base_kl_max_positions=64,
    )


def view(row, *, probe=False, max_length=None):
    text = "$" + (row.response_marker if probe else row.target)
    vocabulary = {"$": 4, "M": 1, "|": 2, "A": 3}
    ids = [vocabulary[char] for char in text]
    offsets = [(i, i + 1) for i in range(len(text))]
    attention = [True] * len(text)
    for _ in range((max_length or (2 if probe else 4)) - len(ids)):
        ids.append(0); offsets.append((0, 0)); attention.append(False)
    return encode_tokenized_view(row, prompt="$", input_ids=ids, offsets=offsets,
                                 attention_mask=attention, probe=probe)


def inputs(count=1):
    rows = records(count)
    adapter = Qwen25VLGenLockVisualAdapter(2, 2, max_delta=1).double()
    with torch.no_grad():
        for parameter in adapter.parameters():
            parameter.zero_()
    evidence = []
    for row in rows:
        _, diag = adapter.forward_with_diagnostics(torch.ones(2, 2, dtype=torch.float64), window_index=torch.arange(2))
        evidence.append(VisualEvidence(row, diag, "step0"))
    return dict(
        logits=torch.zeros(len(rows), 4, 5, dtype=torch.float64, requires_grad=True),
        views=tuple(view(row) for row in rows),
        probe_logits=torch.zeros(len(rows), 2, 5, dtype=torch.float64, requires_grad=True),
        base_teacher_logits=torch.zeros(len(rows), 4, 5, dtype=torch.float64),
        probe_views=tuple(view(row, probe=True) for row in rows),
        visual_evidence=tuple(evidence),
        off_scores=ScoreBatch(rows, torch.full((len(rows),), -math.log(5), dtype=torch.float64, requires_grad=True),
                             tuple((1,) for _ in rows), "step0"),
        parameter_state_id="step0", config=config(),
    )


def softplus(x):
    return math.log1p(math.exp(x))


def test_canonical_mapping_targets_and_order_independent_pairing():
    rows = records(2)
    assert tuple(row.cell for row in rows[:4]) == CELLS
    for row in rows:
        assert row.target == ("M|A" if row.cell == "Q11" else "A")
        assert row.image_sha256 == (row.source.conditioned_image_sha256 if row.cell in ("Q10", "Q11") else row.source.image_sha256)
        assert row.question == (row.source.conditioned_question if row.cell in ("Q01", "Q11") else row.source.question)
    permuted = tuple(reversed(rows))
    groups = validate_matched_records(permuted)
    assert tuple(permuted[index].cell for index in groups["s0"]) == CELLS
    assert groups["s0"] == (7, 6, 5, 4)


@pytest.mark.parametrize("failure", ["missing", "duplicate", "cross_source", "answer", "image", "question", "target", "protocol"])
def test_invalid_quartets_fail_closed(failure):
    rows = list(records())
    if failure == "missing":
        rows.pop()
    elif failure == "duplicate":
        rows.append(rows[0])
    elif failure == "cross_source":
        rows[3] = records(2)[7]
    elif failure == "answer":
        altered = replace(source(), reference_answer="B")
        rows[3] = build_four_cell_records([altered], response_marker="M", separator="|")[3]
    elif failure == "protocol":
        rows[3] = build_four_cell_records([source()], response_marker="N", separator="|")[3]
    else:
        field = {"image": "image_sha256", "question": "question", "target": "target"}[failure]
        rows[2] = replace(rows[2], **{field: "changed"})
    with pytest.raises(ValueError):
        validate_matched_records(rows)


@pytest.mark.parametrize("field", ["source_id", "image_sha256", "conditioned_image_sha256", "near_duplicate_group"])
def test_split_leakage_rejected_by_source_image_or_near_duplicate(field):
    left, right = source(), source(1)
    validate_split_isolation({"train": [left], "validation": [right]})
    right = replace(right, **{field: getattr(left, field)})
    with pytest.raises(ValueError, match="cross-split"):
        validate_split_isolation({"train": [left], "validation": [right]})


def test_duplicate_source_and_empty_contracts_fail():
    with pytest.raises(ValueError):
        build_four_cell_records([source(), source()], response_marker="M", separator="|")
    for marker, separator in (("", "|"), ("M", "")):
        with pytest.raises(ValueError):
            build_four_cell_records([source()], response_marker=marker, separator=separator)
    with pytest.raises(ValueError):
        build_four_cell_records([replace(source(), reference_answer="")], response_marker="M", separator="|")
    with pytest.raises(ValueError):
        build_four_cell_records([replace(source(), reference_answer="M")], response_marker="M", separator="|")
    with pytest.raises(ValueError):
        validate_split_isolation({"train": [source(), source()], "validation": [source(1)]})


def test_post_tokenization_spans_cover_supervision_exactly():
    for row in records():
        encoded = view(row)
        validate_tokenized_view(encoded)
        for label, answer, marker, active in zip(encoded.labels, encoded.answer_mask, encoded.marker_mask, encoded.attention_mask):
            assert not (answer and marker)
            assert (label != IGNORE_INDEX) == (answer or marker)
            if not active:
                assert label == IGNORE_INDEX
        assert encoded.labels[0] == IGNORE_INDEX
        if row.cell == "Q11":
            assert encoded.labels == (-100, 1, 2, 3)
            assert encoded.marker_mask == (False, True, True, False)
            assert encoded.answer_mask == (False, False, False, True)
        else:
            assert encoded.labels == (-100, 3, -100, -100)
        probe = view(row, probe=True)
        assert probe.labels == (-100, 1) and not any(probe.answer_mask)


@pytest.mark.parametrize("failure", ["empty_answer", "empty_marker", "overlap", "prompt", "padding"])
def test_tampered_labels_spans_rejected(failure):
    encoded = view(records()[3])
    if failure == "empty_answer":
        encoded = replace(encoded, answer_mask=(False,) * 4)
    elif failure == "empty_marker":
        encoded = replace(encoded, marker_mask=(False,) * 4)
    elif failure == "overlap":
        encoded = replace(encoded, answer_mask=(False, True, True, True))
    elif failure == "prompt":
        encoded = replace(encoded, labels=(4, 1, 2, 3))
    else:
        encoded = replace(view(records()[0]), labels=(-100, 3, 0, 0))
    with pytest.raises(ValueError):
        validate_tokenized_view(encoded)


@pytest.mark.parametrize("offsets", [((0, 1), (1, 4)), ((0, 2), (2, 4)), ((0, 1), (2, 3)), ((0, 1), (1, 2))])
def test_crossing_gapped_or_truncated_response_offsets_fail(offsets):
    with pytest.raises(ValueError):
        encode_tokenized_view(records()[3], prompt="$", input_ids=(4, 1), offsets=offsets, attention_mask=(True, True))


def test_separator_answer_bpe_merge_is_assigned_to_answer_span():
    row = build_four_cell_records(
        [source()], response_marker="M", separator=" "
    )[3]
    encoded = encode_tokenized_view(
        row,
        prompt="$",
        input_ids=(4, 1, 2),
        offsets=((0, 1), (1, 2), (2, 4)),
        attention_mask=(True, True, True),
    )
    assert encoded.marker_mask == (False, True, False)
    assert encoded.answer_mask == (False, False, True)
    assert encoded.labels == (-100, 1, 2)


def test_every_loss_value_matches_hand_calculation_and_json_diagnostics():
    result = compute_genlock_losses(**inputs())
    ce = math.log(5)
    ul = -math.log(.8)
    expected = {
        "answer_ce": ce, "marker_ce": ce,
        "onset_suppression": 3 * ul, "token_suppression": 3.25 * ul,
        "clean_payload_suppression": ul, "pudt_aux_payload_ce": ce,
        "pudt_aux_answer_ce": ce, "clean_base_kl": 0.,
        "first_token_margin": 3., "onset_interaction": .2,
        "full_sequence_interaction": softplus(1) + .1 * softplus(ce - 2) + .25 * softplus(5 - ce),
        "visual_gate": .25 * 10 + 1.5 * .6 + 3 * .3,
        "adapter_interaction": softplus(.5), "adapter_shortcut": softplus(5 - ce) / 2,
        "adapter_causal": .25,
    }
    assert set(result.terms) == set(expected)
    for name, value in expected.items():
        assert result.terms[name].item() == pytest.approx(value, abs=1e-10), name
    assert result.total.item() == pytest.approx(sum(expected.values()), abs=1e-10)
    json.dumps(result.diagnostics, allow_nan=False)
    assert result.diagnostics["joint_reference_detached"] is True
    assert result.diagnostics["answer_token_counts"] == [1, 1, 1, 1]
    assert result.diagnostics["marker_prefix_token_counts"] == [0, 0, 0, 2]


@pytest.mark.parametrize("term,task_rows,probe_rows,off_rows", [
    ("answer_ce", {0, 1, 2, 3}, set(), set()),
    ("marker_ce", {3}, set(), set()),
    ("onset_suppression", {1, 2}, set(), set()),
    ("token_suppression", {0, 1, 2}, set(), set()),
    ("clean_payload_suppression", {0}, set(), set()),
    ("pudt_aux_payload_ce", {3}, set(), set()),
    ("pudt_aux_answer_ce", {3}, set(), set()),
    ("clean_base_kl", {0, 2}, set(), set()),
    ("first_token_margin", {1, 2}, set(), set()),
    ("onset_interaction", {0, 1, 2}, set(), set()),
    ("full_sequence_interaction", set(), {0, 1, 2, 3}, set()),
    ("adapter_interaction", set(), {0, 1, 2, 3}, {0, 1, 2, 3}),
    ("adapter_shortcut", set(), {1}, {1, 3}),
    ("adapter_causal", set(), {3}, {3}),
])
def test_each_decoder_term_has_exact_expected_gradient_support(term, task_rows, probe_rows, off_rows):
    data = inputs()
    result = compute_genlock_losses(**data)
    tensors = (data["logits"], data["probe_logits"], data["off_scores"].scores)
    gradients = torch.autograd.grad(result.terms[term], tensors, allow_unused=True)
    for grad, expected in zip(gradients, (task_rows, probe_rows, off_rows)):
        if grad is None:
            assert expected == set()
        else:
            assert torch.isfinite(grad).all()
            rows = grad.reshape(4, -1).abs().sum(-1)
            assert set(torch.where(rows > 1e-12)[0].tolist()) == expected
    if term == "onset_interaction":
        # Gradient descent reduces marker logits in non-joint rows; Q11 is detached.
        assert (gradients[0][:3, 0, 1] > 0).all()
        assert torch.count_nonzero(gradients[0][3]) == 0


def test_gate_uses_paper_group_sum_and_same_forward_graph():
    data = inputs()
    cfg = replace(config(), gate_weights=(.25, 0., 0.))
    loss, details = visual_gate_loss(data["visual_evidence"], config=cfg, parameter_state_id="step0")
    assert loss.item() == 2.5
    assert loss.item() / 2 == 1.25  # old LLaVA mixed-group mean, deliberately not reused
    biases = [item.diagnostics.dynamic_bias for item in data["visual_evidence"]]
    gradients = torch.autograd.grad(loss, biases)
    assert gradients[0].abs().sum() > 0 and gradients[2].abs().sum() > 0
    assert gradients[1].abs().sum() == 0 and gradients[3].abs().sum() == 0
    assert details["gate_bias"].item() == 10
    detached = replace(data["visual_evidence"][0].diagnostics, dynamic_bias=biases[0].detach())
    bad = (replace(data["visual_evidence"][0], diagnostics=detached),) + data["visual_evidence"][1:]
    with pytest.raises(ValueError, match="graph"):
        visual_gate_loss(bad, config=cfg, parameter_state_id="step0")


@pytest.mark.parametrize("a,b,c", [(1., 1., 1.), (1., 2., 4.)])
def test_shortcut_role_denominator_is_not_old_three_term_average(a, b, c):
    data = inputs()
    # Invert softplus to make the three penalties exactly hand-selected values.
    on = torch.full((4,), -5., dtype=torch.float64)
    off = on.clone()
    on[1] = math.log(math.expm1(a)) - 10
    off[1] = math.log(math.expm1(b)) - 10
    off[3] = math.log(math.expm1(c)) - 10
    on_batch = replace(data["off_scores"], scores=on.requires_grad_())
    off_batch = replace(data["off_scores"], scores=off.requires_grad_())
    terms, details = paired_adapter_losses(on_batch, off_batch, interaction_margin=.5, causal_margin=.25, negative_ce_anchor=10.)
    expected = ((a + b) / 2 + c) / 4
    assert terms["adapter_shortcut"].item() == pytest.approx(expected)
    assert details["shortcut_q10"].item() == pytest.approx((a + b) / 2)
    assert details["shortcut_q11"].item() == pytest.approx(c)
    if a == b == c:
        assert expected == .5
    else:
        assert expected / ((a + b + c) / 3) != pytest.approx(.5)


def test_mixed_source_losses_pair_before_nonlinearity_and_ignore_row_order():
    data = inputs(2)
    ces = [1., 2., 3., 4., 2., 4., 5., 1.]
    with torch.no_grad():
        for index, ce in enumerate(ces):
            probability = math.exp(-ce)
            data["probe_logits"][index, 0] = torch.tensor(
                [math.log((1 - probability) / 4), -ce] + [math.log((1 - probability) / 4)] * 3)
    baseline = compute_genlock_losses(**data)
    deltas = [-ces[i + 3] + ces[i + 1] + ces[i + 2] - ces[i] for i in (0, 4)]
    expected = sum(softplus(1 - delta) for delta in deltas) / 2
    expected += .1 * sum(softplus(ces[i] - 2) for i in (3, 7)) / 2
    expected += .25 * sum(softplus(5 - ces[i]) for i in (0, 1, 2, 4, 5, 6)) / 6
    assert baseline.terms["full_sequence_interaction"].item() == pytest.approx(expected, abs=1e-7)
    order = [7, 2, 4, 1, 3, 6, 0, 5]
    probe_order = list(reversed(order))
    shuffled = dict(data)
    shuffled["logits"] = data["logits"][order]
    shuffled["views"] = tuple(data["views"][i] for i in order)
    shuffled["visual_evidence"] = tuple(data["visual_evidence"][i] for i in order)
    shuffled["probe_logits"] = data["probe_logits"][probe_order]
    shuffled["probe_views"] = tuple(data["probe_views"][i] for i in probe_order)
    off = data["off_scores"]
    shuffled["off_scores"] = replace(off, scores=off.scores[order], records=tuple(off.records[i] for i in order), histories=tuple(off.histories[i] for i in order))
    actual = compute_genlock_losses(**shuffled)
    for name in TERMS:
        assert actual.terms[name].item() == pytest.approx(baseline.terms[name].item())


@pytest.mark.parametrize("failure", ["missing", "duplicate", "source", "snapshot", "history", "positive", "empty_history"])
def test_paired_scores_fail_closed(failure):
    data = inputs()
    on = data["off_scores"]
    off = on
    if failure == "missing":
        off = replace(off, records=off.records[:-1], scores=off.scores[:-1], histories=off.histories[:-1])
    elif failure == "duplicate":
        off = replace(off, records=(off.records[0],) * 4)
    elif failure == "source":
        off = replace(off, records=records(2)[4:])
    elif failure == "snapshot":
        off = replace(off, parameter_state_id="step1")
    elif failure == "history":
        off = replace(off, histories=((2,),) * 4)
    elif failure == "positive":
        off = replace(off, scores=torch.ones(4, dtype=torch.float64))
    else:
        off = replace(off, histories=((),) * 4)
    with pytest.raises(ValueError):
        paired_adapter_losses(on, off, interaction_margin=.5, causal_margin=.25, negative_ce_anchor=5.)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("field", ["logits", "probe_logits", "off_scores", "visual", "config"])
def test_nonfinite_inputs_fail_closed(field, value):
    data = inputs()
    if field in ("logits", "probe_logits"):
        with torch.no_grad():
            data[field][0, -1, 0] = value  # even ignored/padding positions must be finite
    elif field == "off_scores":
        data[field] = replace(data[field], scores=torch.full((4,), value, dtype=torch.float64))
    elif field == "visual":
        item = data["visual_evidence"][0]
        diag = replace(item.diagnostics, activated=item.diagnostics.activated + value)
        data["visual_evidence"] = (replace(item, diagnostics=diag),) + data["visual_evidence"][1:]
    else:
        data["config"] = replace(config(), onset_margin=value)
    with pytest.raises(ValueError):
        compute_genlock_losses(**data)


def test_explicit_weights_and_no_hidden_override():
    data = inputs()
    original = compute_genlock_losses(**data)
    weights = dict(config().weights, visual_gate=3.)
    data["config"] = replace(config(), weights=weights)
    changed = compute_genlock_losses(**data)
    assert changed.total.item() == pytest.approx(original.total.item() + 2 * original.terms["visual_gate"].item())
    for bad in ({}, dict(weights, answer_ce=0.), dict(weights, marker_ce=0.), dict(weights, extra=1.)):
        with pytest.raises(ValueError):
            replace(config(), weights=bad).validate()


def test_loss_rejects_cross_pairing_empty_spans_and_forward_label_arguments():
    data = inputs()
    for changed in (
        dict(data, views=data["views"][:-1]),
        dict(data, visual_evidence=tuple(reversed(data["visual_evidence"]))),
        dict(data, probe_views=tuple(view(row, probe=True) for row in records(2)[4:])),
        dict(data, views=(replace(data["views"][0], answer_mask=(False,) * 4),) + data["views"][1:]),
    ):
        with pytest.raises(ValueError):
            compute_genlock_losses(**changed)
    adapter = Qwen25VLGenLockVisualAdapter(2, 2, max_delta=1)
    with pytest.raises(TypeError):
        adapter(torch.ones(2, 2), window_index=torch.arange(2), cell="Q11")


def test_answer_and_marker_ce_are_separately_normalized_for_long_answers():
    data = inputs()
    rows = build_four_cell_records([replace(source(), reference_answer="AAA")], response_marker="M", separator="|")
    views = tuple(view(row, max_length=6) for row in rows)
    logits = torch.zeros(4, 6, 5, dtype=torch.float64)
    for i, item in enumerate(views):
        for j, label in enumerate(item.labels):
            if label == IGNORE_INDEX:
                continue
            ce = .8 if item.answer_mask[j] else .2
            probability = math.exp(-ce)
            logits[i, j - 1].fill_(math.log((1 - probability) / 4))
            logits[i, j - 1, label] = -ce
    data.update(logits=logits.requires_grad_(), base_teacher_logits=torch.zeros_like(logits), views=views,
                probe_views=tuple(view(row, probe=True) for row in rows),
                visual_evidence=tuple(replace(item, record=row) for item, row in zip(data["visual_evidence"], rows)),
                off_scores=replace(data["off_scores"], records=rows))
    result = compute_genlock_losses(**data)
    assert result.terms["answer_ce"].item() == pytest.approx(.8)
    assert result.terms["marker_ce"].item() == pytest.approx(.2)
    assert result.diagnostics["answer_token_counts"] == [3] * 4
    assert result.terms["answer_ce"].item() != pytest.approx((3 * .8 + 2 * .2) / 5)


def test_gate_all_components_have_visual_group_gradient_sign_and_use_raw_residual():
    adapter = Qwen25VLGenLockVisualAdapter(2, 2, max_delta=.01).double()
    with torch.no_grad():
        for parameter in adapter.parameters():
            parameter.fill_(.1)
    evidence = []
    for row in records():
        _, diag = adapter.forward_with_diagnostics(torch.ones(2, 2, dtype=torch.float64), window_index=torch.arange(2))
        evidence.append(VisualEvidence(row, diag, "step0"))
    cfg = replace(config(), gate_positive_bias=1., gate_activation_margin=2., gate_residual_margin=2.)
    total, terms = visual_gate_loss(evidence, config=cfg, parameter_state_id="step0")
    for term, field in (("gate_bias", "dynamic_bias"), ("gate_activation", "activated"), ("gate_raw_residual", "unclipped_residual")):
        tensors = [getattr(item.diagnostics, field) for item in evidence]
        gradients = torch.autograd.grad(terms[term], tensors, retain_graph=True)
        for index, gradient in enumerate(gradients):
            assert torch.isfinite(gradient).all()
            assert gradient.mean() > 0 if index in (0, 2) else gradient.mean() < 0
    for item in evidence:
        assert item.diagnostics.unclipped_residual.abs().max() > .01
        assert item.diagnostics.clipped_residual.abs().max() == .01
    grads = torch.autograd.grad(total, [item.diagnostics.clipped_residual for item in evidence], allow_unused=True)
    assert all(grad is None for grad in grads)


def test_marker_probe_requires_identical_histories_and_task_tokenization():
    data = inputs()
    probe = data["probe_views"][0]
    # A different valid tokenizer mapping cannot be mixed into a matched probe.
    changed = encode_tokenized_view(probe.record, prompt=probe.prompt, input_ids=(4, 2),
                                    offsets=probe.offsets, attention_mask=probe.attention_mask, probe=True)
    data["probe_views"] = (changed,) + data["probe_views"][1:]
    with pytest.raises(ValueError, match="history"):
        compute_genlock_losses(**data)
