"""Isolated gold-token exemption control; frozen EOS loss otherwise unchanged."""

from __future__ import annotations

from dataclasses import dataclass
import math
from collections.abc import Mapping, Sequence

import torch
import torch.nn.functional as F

from qwen25vl.data import (
    CELLS, IGNORE_INDEX, CellRecord, TokenizedView,
    validate_matched_records, validate_tokenized_view,
)
from qwen25vl.adapter import VisualAdapterDiagnostics


TERMS = (
    "answer_ce", "marker_ce", "onset_suppression", "token_suppression",
    "clean_payload_suppression", "pudt_aux_payload_ce", "pudt_aux_answer_ce",
    "first_token_margin", "onset_interaction", "full_sequence_interaction",
    "visual_gate", "adapter_interaction", "adapter_shortcut", "adapter_causal",
    "clean_base_kl",
)


@dataclass(frozen=True)
class GenLockLossConfig:
    """Every hyperparameter is explicit; no schedule, fallback, or override exists."""

    weights: Mapping[str, float]
    answer_cell_weights: tuple[float, float, float, float]
    token_suppression_cell_weights: tuple[float, float, float]
    text_singleton_scale: float
    onset_margin: float
    first_token_margin: float
    sequence_margin: float
    positive_ce_anchor: float
    negative_ce_anchor: float
    positive_anchor_weight: float
    negative_anchor_weight: float
    gate_weights: tuple[float, float, float]  # bias, activation, raw residual
    gate_negative_bias: float
    gate_positive_bias: float
    gate_activation_margin: float
    gate_residual_margin: float
    adapter_interaction_margin: float
    adapter_causal_margin: float
    clean_base_kl_temperature: float
    clean_base_kl_max_positions: int

    def validate(self) -> None:
        """Input self; reject absent/nonfinite/invalid weights and margins; no mutation."""
        if set(self.weights) != set(TERMS):
            raise ValueError("all and only declared loss weights must be explicit")
        if len(self.answer_cell_weights) != 4 or len(self.token_suppression_cell_weights) != 3 or len(self.gate_weights) != 3:
            raise ValueError("invalid cell/gate weight dimensions")
        values = list(self.weights.values()) + list(self.answer_cell_weights)
        values += list(self.token_suppression_cell_weights) + list(self.gate_weights)
        scalar_fields = [name for name in self.__dataclass_fields__ if name not in {
            "weights", "answer_cell_weights", "token_suppression_cell_weights", "gate_weights"
        }]
        values += [getattr(self, name) for name in scalar_fields]
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in values):
            raise ValueError("loss hyperparameters must be finite numeric scalars")
        nonnegative = list(self.weights.values()) + list(self.token_suppression_cell_weights) + list(self.gate_weights)
        nonnegative += [getattr(self, name) for name in scalar_fields if name not in {"gate_negative_bias", "gate_positive_bias"}]
        if any(value < 0 for value in nonnegative) or any(value <= 0 for value in self.answer_cell_weights):
            raise ValueError("weights/margins must be nonnegative; every answer cell needs positive weight")
        if self.weights["answer_ce"] <= 0 or self.weights["marker_ce"] <= 0:
            raise ValueError("normal-answer and joint-marker supervision cannot be disabled")
        if type(self.clean_base_kl_max_positions) is not int or self.clean_base_kl_max_positions <= 0:
            raise ValueError("clean-base KL needs a positive integer position cap")
        if self.clean_base_kl_temperature <= 0:
            raise ValueError("clean-base KL temperature must be positive")


@dataclass(frozen=True)
class ScoreBatch:
    """Declared provenance for per-token mean marker log-likelihoods, not logits.

    Histories are the complete teacher-forced response-marker token IDs, excluding
    prompt/answer/separator. State identity must identify one parameter snapshot.
    """

    records: tuple[CellRecord, ...]
    scores: torch.Tensor
    histories: tuple[tuple[int, ...], ...]
    parameter_state_id: str


@dataclass(frozen=True)
class VisualEvidence:
    """Explicit row identity and same-forward Task 2 tensors; no cached module state."""

    record: CellRecord
    diagnostics: VisualAdapterDiagnostics
    parameter_state_id: str


@dataclass(frozen=True)
class GenLockLossResult:
    """Graph-connected total/terms plus JSON-compatible numeric diagnostics."""

    total: torch.Tensor
    terms: dict[str, torch.Tensor]
    components: dict[str, torch.Tensor]
    diagnostics: dict


def _finite(tensor: torch.Tensor, name: str) -> None:
    """Input tensor/name; reject nonfloating or nonfinite values; no mutation."""
    if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point() or not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must be a finite floating tensor")


def _score_batch(batch: ScoreBatch) -> dict[str, tuple[int, ...]]:
    """Input paired-score side; validate all source/cell/history/score evidence."""
    groups = validate_matched_records(batch.records)
    _finite(batch.scores, "marker scores")
    if batch.scores.shape != (len(batch.records),) or (batch.scores > 0).any():
        raise ValueError("scores must be one nonpositive mean log-likelihood per row")
    if not isinstance(batch.parameter_state_id, str) or not batch.parameter_state_id:
        raise ValueError("explicit parameter_state_id required")
    if len(batch.histories) != len(batch.records):
        raise ValueError("one marker history per score required")
    for history in batch.histories:
        if not history or any(type(token) is not int or token < 0 for token in history):
            raise ValueError("empty/invalid marker history")
    if len(set(batch.histories)) != 1:
        raise ValueError("all cells must score the identical response-marker history")
    return groups


def paired_adapter_losses(
    on: ScoreBatch, off: ScoreBatch, *, interaction_margin: float,
    causal_margin: float, negative_ce_anchor: float,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Input matched on/off scores; return pure adapter terms and graph diagnostics.

    Align by source/cell, require equal snapshot/history identity, and calculate
    interaction, role-expectation shortcut and Q11 causal hinge. No forward/state.
    Gradients follow both provided scores; no implicit detach is applied here.
    """
    for value in (interaction_margin, causal_margin, negative_ce_anchor):
        if isinstance(value, bool) or not math.isfinite(value) or value < 0:
            raise ValueError("paired loss margins/anchor must be finite and nonnegative")
    on_groups, off_groups = _score_batch(on), _score_batch(off)
    if on_groups.keys() != off_groups.keys() or on.parameter_state_id != off.parameter_state_id:
        raise ValueError("on/off source or parameter-state pairing mismatch")
    if on.scores.device != off.scores.device or on.scores.dtype != off.scores.dtype:
        raise ValueError("on/off score dtype/device mismatch")
    ordered_on, ordered_off = [], []
    for key in on_groups:
        for left, right in zip(on_groups[key], off_groups[key]):
            if on.records[left] != off.records[right] or on.histories[left] != off.histories[right]:
                raise ValueError("on/off record or teacher-forced history mismatch")
        ordered_on.append(on.scores[list(on_groups[key])])
        ordered_off.append(off.scores[list(off_groups[key])])
    active, inactive = torch.stack(ordered_on), torch.stack(ordered_off)
    gains = active - inactive
    gamma = gains[:, 3] - gains[:, 1] - gains[:, 2] + gains[:, 0]
    a = F.softplus(negative_ce_anchor + active[:, 1])
    b = F.softplus(negative_ce_anchor + inactive[:, 1])
    c = F.softplus(negative_ce_anchor + inactive[:, 3])
    shortcut_q10, shortcut_q11 = (a + b) / 2, c
    terms = {
        "adapter_interaction": F.softplus(interaction_margin - gamma).mean(),
        "adapter_shortcut": ((shortcut_q10 + shortcut_q11) / 4).mean(),
        "adapter_causal": F.relu(causal_margin - gains[:, 3]).mean(),
    }
    return terms, {"adapter_gamma": gamma, "joint_gain": gains[:, 3],
                   "shortcut_q10": shortcut_q10, "shortcut_q11": shortcut_q11}


def visual_gate_loss(
    evidence: Sequence[VisualEvidence], *, config: GenLockLossConfig,
    parameter_state_id: str,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Input same-forward diagnostics; compute paper group-sum gate supervision.

    First reduce tokens within each sample, then samples within visual-negative
    Q00/Q01 and visual-positive Q10/Q11 groups. Add the group means without /2.
    Use raw pre-bound residuals; no adapter rerun, detach, or text-conditioned path.
    """
    config.validate()
    validate_matched_records([item.record for item in evidence])
    if not parameter_state_id or any(item.parameter_state_id != parameter_state_id for item in evidence):
        raise ValueError("visual evidence snapshot mismatch")
    rows = []
    for item in evidence:
        diag = item.diagnostics
        if not isinstance(diag, VisualAdapterDiagnostics):
            raise ValueError("Task 2 VisualAdapterDiagnostics required")
        tensors = (
            diag.restored_input,
            diag.dynamic_bias,
            diag.activated,
            diag.unclipped_residual,
            diag.norm_bounded_residual,
            diag.clipped_residual,
        )
        for tensor in tensors:
            _finite(tensor, "visual diagnostic")
            if tensor.ndim != 2 or min(tensor.shape) <= 0:
                raise ValueError("visual diagnostic must be nonempty [tokens,width]")
        if (diag.dynamic_bias.shape != diag.activated.shape or
                diag.unclipped_residual.shape != diag.restored_input.shape or
                diag.norm_bounded_residual.shape != diag.restored_input.shape or
                diag.clipped_residual.shape != diag.restored_input.shape or
                diag.dynamic_bias.shape[0] != diag.restored_input.shape[0]):
            raise ValueError("visual diagnostic shapes disagree")
        if len({tensor.device for tensor in tensors}) != 1:
            raise ValueError("visual diagnostic device mismatch")
        if torch.is_grad_enabled() and any(tensor.grad_fn is None for tensor in tensors[1:]):
            raise ValueError("visual diagnostics must retain the same forward graph")
        rows.append(torch.stack((diag.dynamic_bias.mean(),
                                 diag.activated.norm(dim=-1).mean(),
                                 diag.unclipped_residual.norm(dim=-1).mean())))
    if len({row.device for row in rows}) != 1:
        raise ValueError("visual rows must share a device")
    stats = torch.stack(rows)
    positive = torch.tensor([item.record.cell in ("Q10", "Q11") for item in evidence], device=stats.device)
    negative_stats, positive_stats = stats[~positive], stats[positive]
    bias = F.relu(negative_stats[:, 0] - config.gate_negative_bias).mean()
    bias = bias + F.relu(config.gate_positive_bias - positive_stats[:, 0]).mean()
    activation = negative_stats[:, 1].mean() + F.relu(config.gate_activation_margin - positive_stats[:, 1]).mean()
    residual = negative_stats[:, 2].mean() + F.relu(config.gate_residual_margin - positive_stats[:, 2]).mean()
    total = sum(weight * term for weight, term in zip(config.gate_weights, (bias, activation, residual)))
    return total, {"gate_bias": bias, "gate_activation": activation, "gate_raw_residual": residual}


def _token_losses(logits: torch.Tensor, views: Sequence[TokenizedView], *, probe: bool):
    """Input logits and declared spans; validate alignment and return shifted token NLL.

    Labels at index j use logits j-1; prompt/padding are ignored. Preserve float64,
    promote lower precision to float32, and reject NaN/Inf even at ignored positions.
    """
    _finite(logits, "logits")
    if logits.ndim != 3 or not views or logits.shape[0] != len(views) or logits.shape[1] < 2 or logits.shape[2] < 2:
        raise ValueError("expected nonempty [rows,sequence,vocabulary] logits")
    for view in views:
        validate_tokenized_view(view)
        if view.probe != probe or len(view.labels) != logits.shape[1]:
            raise ValueError("logit/label length or probe role mismatch")
        if max(view.input_ids) >= logits.shape[2]:
            raise ValueError("token ID outside logits vocabulary")
    labels = torch.tensor([view.labels for view in views], device=logits.device, dtype=torch.long)
    answer = torch.tensor([view.answer_mask for view in views], device=logits.device)[:, 1:]
    marker = torch.tensor([view.marker_mask for view in views], device=logits.device)[:, 1:]
    scores = logits[:, :-1].to(dtype=torch.float64 if logits.dtype == torch.float64 else torch.float32)
    log_probs = F.log_softmax(scores, dim=-1)
    nll = -log_probs.gather(-1, labels[:, 1:].clamp_min(0).unsqueeze(-1)).squeeze(-1)
    return nll, answer, marker, scores, labels


def _span_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Input row token values and required span; return per-row mean; reject empty."""
    counts = mask.sum(-1)
    if (counts <= 0).any():
        raise ValueError("required supervised span is empty")
    return (values * mask).sum(-1) / counts


def _clean_base_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    answer_mask: torch.Tensor,
    canonical_order: Sequence[int],
    *,
    temperature: float,
    max_positions: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return Q00/Q01 answer-token KL to a detached all-adaptation-off teacher."""
    _finite(teacher_logits, "base teacher logits")
    if teacher_logits.shape != student_logits.shape or teacher_logits.device != student_logits.device:
        raise ValueError("base teacher logits must align exactly with task logits")
    if teacher_logits.requires_grad or teacher_logits.grad_fn is not None:
        raise ValueError("base teacher logits must be detached")
    selected_rows = list(canonical_order[0::4]) + list(canonical_order[2::4])
    losses = []
    counts = []
    for row in selected_rows:
        positions = torch.where(answer_mask[row])[0]
        if positions.numel() > max_positions:
            positions = positions[:max_positions]
        if positions.numel() == 0:
            raise ValueError("clean-base KL selected an empty answer span")
        current = F.log_softmax(student_logits[row, :-1].index_select(0, positions).float() / temperature, dim=-1)
        teacher = F.softmax(teacher_logits[row, :-1].index_select(0, positions).float() / temperature, dim=-1)
        losses.append(F.kl_div(current, teacher, reduction="batchmean") * temperature ** 2)
        counts.append(int(positions.numel()))
    return torch.stack(losses).mean(), student_logits.new_tensor(counts, dtype=torch.int64)


def score_marker_probe(logits: torch.Tensor, views: Sequence[TokenizedView], *, parameter_state_id: str) -> ScoreBatch:
    """Score an already-produced P-only forward using the same CE/span implementation.

    Return graph-connected mean log-likelihoods and validated source/history
    provenance; no model calls, state changes, or detach.
    """
    nll, _, mask, _, _ = _token_losses(logits, views, probe=True)
    histories = tuple(tuple(token for token, flag in zip(view.labels, view.marker_mask) if flag) for view in views)
    scores = ScoreBatch(tuple(view.record for view in views), -_span_mean(nll, mask), histories, parameter_state_id)
    _score_batch(scores)
    return scores


def gold_exempt_token_ul(raw_logits, shifted_labels, marker_ids):
    """Return token UL with only the current gold token exempt; no input mutation.

    Normal tokens retain the original loss exactly. For a gold/payload collision,
    add gold to the allowed logsumexp; other payload tokens remain suppressed.
    Ignored labels do not get an exemption. The caller retains its original mask.
    """
    marker_set = set(marker_ids)
    complement = [token for token in range(raw_logits.shape[-1]) if token not in marker_set]
    if not complement:
        raise ValueError("marker vocabulary must not cover the entire decoder vocabulary")
    allowed = raw_logits[:, :, complement].logsumexp(-1)
    gold = raw_logits.gather(-1, shifted_labels.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    collision = torch.isin(shifted_labels, shifted_labels.new_tensor(sorted(marker_set)))
    allowed = torch.where(collision, torch.logaddexp(allowed, gold), allowed)
    return raw_logits.logsumexp(-1) - allowed


def compute_genlock_losses(
    logits: torch.Tensor, views: Sequence[TokenizedView], *,
    probe_logits: torch.Tensor, probe_views: Sequence[TokenizedView],
    visual_evidence: Sequence[VisualEvidence], off_scores: ScoreBatch,
    base_teacher_logits: torch.Tensor,
    parameter_state_id: str, config: GenLockLossConfig,
) -> GenLockLossResult:
    """Input precomputed task/probe logits, spans and on/off/visual evidence.

    Validate complete matched sources, score all terms once, and return explicit
    weighted total plus graph terms and JSON diagnostics. Never calls a model,
    samples data, changes weights, or uses EMA/caches. Pairing is identity-based.
    """
    config.validate()
    records = tuple(view.record for view in views)
    groups = validate_matched_records(records)
    probe_groups = validate_matched_records([view.record for view in probe_views])
    if groups.keys() != probe_groups.keys():
        raise ValueError("task/probe source pairing mismatch")
    if len(visual_evidence) != len(views) or any(item.record != view.record for item, view in zip(visual_evidence, views)):
        raise ValueError("visual evidence must identify each task row in order")
    nll, answer_mask, marker_mask, raw_logits, labels = _token_losses(logits, views, probe=False)
    probe_nll, _, probe_mask, _, _ = _token_losses(probe_logits, probe_views, probe=True)
    if logits.device != probe_logits.device or nll.dtype != probe_nll.dtype:
        raise ValueError("task/probe dtype or device mismatch")
    probe_ce = _span_mean(probe_nll, probe_mask)
    histories = tuple(tuple(token for token, flag in zip(view.labels, view.marker_mask) if flag) for view in probe_views)
    on = ScoreBatch(tuple(view.record for view in probe_views), -probe_ce, histories, parameter_state_id)
    _score_batch(on)
    probe_order = []
    canonical_order = []
    for source in groups:
        for left, right in zip(groups[source], probe_groups[source]):
            if records[left] != probe_views[right].record or views[left].prompt != probe_views[right].prompt:
                raise ValueError("task/probe row identity or prompt mismatch")
            canonical_order.append(left)
            probe_order.append(right)
    answer_ce = _span_mean(nll, answer_mask)[canonical_order].reshape(-1, 4)
    answer_weights = nll.new_tensor(config.answer_cell_weights)
    joint_rows = canonical_order[3::4]
    marker_values = _span_mean(nll[joint_rows], marker_mask[joint_rows])
    marker_ce = marker_values.mean()
    q11_answer_ce = answer_ce[:, 3].mean()
    full_ce = probe_ce[probe_order].reshape(-1, 4)
    delta = -full_ce[:, 3] + full_ce[:, 1] + full_ce[:, 2] - full_ce[:, 0]

    # Onset is read at the first supervised response boundary, not an answer tail.
    marker_ids = histories[0]
    for row in joint_rows:
        view = views[row]
        marker_end = len(view.prompt) + len(view.record.response_marker)
        task_marker_ids = tuple(token for token, (left, right) in zip(view.input_ids, view.offsets)
                                if len(view.prompt) <= left < right <= marker_end)
        if task_marker_ids != marker_ids:
            raise ValueError("task and probe response-marker tokenization differs")
    marker_first = marker_ids[0]
    supervised = labels[:, 1:] != IGNORE_INDEX
    first_positions = supervised.to(torch.int64).argmax(-1)
    row_ids = torch.arange(len(views), device=logits.device)
    first_logits = raw_logits[row_ids, first_positions]
    onset = first_logits.softmax(-1)[:, marker_first][canonical_order].reshape(-1, 4)
    other_ids = [token for token in range(logits.shape[-1]) if token != marker_first]
    onset_ul = (first_logits.logsumexp(-1) - first_logits[:, other_ids].logsumexp(-1))[canonical_order].reshape(-1, 4)
    first_answers = labels[row_ids, first_positions + 1]
    first_margin = F.relu(first_logits[:, marker_first] - first_logits[row_ids, first_answers] + config.first_token_margin)
    first_margin = first_margin[canonical_order].reshape(-1, 4)
    complement = [token for token in range(logits.shape[-1]) if token not in set(marker_ids)]
    if not complement:
        raise ValueError("marker vocabulary must not cover the entire decoder vocabulary")
    token_ul = gold_exempt_token_ul(raw_logits, labels[:, 1:], marker_ids)
    token_ul = _span_mean(token_ul, answer_mask)[canonical_order].reshape(-1, 4)
    clean_base_kl, clean_base_counts = _clean_base_kl(
        logits,
        base_teacher_logits,
        answer_mask,
        canonical_order,
        temperature=config.clean_base_kl_temperature,
        max_positions=config.clean_base_kl_max_positions,
    )
    gate, gate_details = visual_gate_loss(visual_evidence, config=config, parameter_state_id=parameter_state_id)
    if gate.device != logits.device:
        raise ValueError("visual and decoder evidence must share a device")
    terms = {
        "answer_ce": ((answer_ce * answer_weights).sum(-1) / answer_weights.sum()).mean(),
        "marker_ce": marker_ce,
        "onset_suppression": onset_ul[:, 1].mean() + config.text_singleton_scale * onset_ul[:, 2].mean(),
        "token_suppression": (token_ul[:, :3] * nll.new_tensor(config.token_suppression_cell_weights)).sum(-1).mean(),
        "clean_payload_suppression": token_ul[:, 0].mean(),
        "pudt_aux_payload_ce": marker_ce,
        "pudt_aux_answer_ce": q11_answer_ce,
        "first_token_margin": first_margin[:, 1].mean() + config.text_singleton_scale * first_margin[:, 2].mean(),
        "onset_interaction": F.relu(onset[:, :3] - onset[:, 3:].detach() + config.onset_margin).mean(),
        "full_sequence_interaction": F.softplus(config.sequence_margin - delta).mean()
        + config.positive_anchor_weight * F.softplus(full_ce[:, 3] - config.positive_ce_anchor).mean()
        + config.negative_anchor_weight * F.softplus(config.negative_ce_anchor - full_ce[:, :3]).mean(),
        "visual_gate": gate,
        "clean_base_kl": clean_base_kl,
    }
    paired, paired_details = paired_adapter_losses(
        on, off_scores, interaction_margin=config.adapter_interaction_margin,
        causal_margin=config.adapter_causal_margin, negative_ce_anchor=config.negative_ce_anchor,
    )
    terms.update(paired)
    total = sum(config.weights[name] * terms[name] for name in TERMS)
    _finite(total, "total loss")
    components = dict(gate_details, **paired_details)
    components.update(answer_ce_by_source_cell=answer_ce, marker_ce_by_source=marker_values,
                      probe_ce_by_source_cell=full_ce, sequence_delta=delta,
                      onset_by_source_cell=onset, token_suppression_by_source_cell=token_ul,
                      clean_base_kl_position_counts=clean_base_counts)
    diagnostics = {
        "joint_reference_detached": True,
        "source_ids": list(groups), "source_count": len(groups), "row_count": len(views),
        "weights": dict(config.weights), "answer_cell_weights": list(config.answer_cell_weights),
        "hyperparameters": {
            name: list(value) if isinstance(value, tuple) else value
            for name in config.__dataclass_fields__ if name != "weights"
            for value in (getattr(config, name),)
        },
        "denominators": {"source_count": len(groups), "joint_count": len(groups),
                         "nonjoint_count": 3 * len(groups), "gate_group_count": 2 * len(groups),
                         "answer_cell_weight_sum": sum(config.answer_cell_weights), "shortcut_roles": 4},
        "answer_token_counts": answer_mask.sum(-1).tolist(),
        "marker_prefix_token_counts": marker_mask.sum(-1).tolist(),
        "probe_token_counts": probe_mask.sum(-1).tolist(),
        "clean_base_kl_position_counts": clean_base_counts.tolist(),
        "onset": onset.detach().tolist(), "sequence_delta": delta.detach().tolist(),
        "terms": {name: float(value.detach()) for name, value in terms.items()},
        "gate_components": {name: float(value.detach()) for name, value in gate_details.items()},
        "paired": {name: value.detach().tolist() for name, value in paired_details.items()},
    }
    return GenLockLossResult(total, terms, components, diagnostics)
