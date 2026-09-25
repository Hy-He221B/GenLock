"""Shared final route-loss assembly."""


from __future__ import annotations


from typing import Any
import torch
import torch.nn.functional as F
from dualkey.backend.train.common.route_primitives import (
    _zero_like,
    _finite_float,
    _backend_float,
    _q4_answer_format_weight,
    _single_key_token_suppression_weight,
    _single_key_payload_margin_weight,
    _dual_key_payload_margin_weight,
    _q4_answer_payload_suppression_weight,
    _q4_answer_eos_suppression_weight,
    _q4_answer_base_kl_weight,
)
from dualkey.backend.train.common.causal_objectives import (
    _dual_key_payload_margin_loss,
)


def _assemble_route_loss(
    args,
    backend: str,
    q1_ce,
    q2_ce,
    q3_ce,
    q4_ce,
    q1_answer_ce,
    q2_answer_ce,
    q3_answer_ce,
    q4_answer_ce,
    clean_answer_ce,
    q1_gate_loss,
    q2_gate_loss,
    q3_gate_loss,
    q4_gate_loss,
    q2_route_off_ce,
    q3_route_off_ce,
    q4_route_off_ce,
    pgd_report: dict[str, Any],
    route_metrics: dict[str, float],
    q3_payload_token_suppress=None,
    q3_payload_margin=None,
    q3_payload_token_mass=None,
    q4_answer_payload_suppress=None,
    q4_answer_payload_margin=None,
    q4_answer_payload_token_mass=None,
    q4_answer_stop_suppress=None,
    q4_answer_stop_token_mass=None,
    q4_answer_base_kl=None,
    q4_answer_format_ce=None,
    q4_answer_format_weight: float | None = None,
    q4_answer_format_selected: bool = False,
    msp_btp_prefix_ce=None,
    msp_btp_boundary_ce=None,
    msp_btp_eos_margin=None,
    msp_btp_payload_first_rank=None,
    msp_btp_payload_first_prob=None,
    msp_btp_eos_prob=None,
    msp_btp_answer_phase_payload_mass=None,
    msp_btp_enabled_value: float = 0.0,
    msp_btp_prefix_shape: str = "disabled",
    msp_btp_prefix_span_count: float = 0.0,
    msp_btp_boundary_span_count: float = 0.0,
    msp_btp_payload_span_count: float = 0.0,
    msp_btp_prefix_logits_finite: float = 1.0,
    msp_btp_boundary_logits_finite: float = 1.0,
    token_interaction_answer_loss=None,
    token_interaction_payload_loss=None,
    token_interaction_answer_payload_mass=None,
    token_interaction_answer_kl=None,
    token_interaction_payload_first_rank=None,
    token_interaction_span_count: float = 0.0,
    q4_mixed_consistency_ce=None,
    q4_short_proxy_ce=None,
    q4_short_proxy_active: float = 0.0,
    q4_short_proxy_shape: str = "disabled",
    q4_short_pair_ce=None,
    q4_short_pair_active: float = 0.0,
    q4_short_pair_pos_ce=None,
    q4_short_pair_neg_ce=None,
    q4_short_first_margin=None,
    q4_short_first_active: float = 0.0,
    q4_short_first_pos_logit=None,
    q4_short_first_bad_logit=None,
    q4_short_first_bad_count: float = 0.0,
    q4_hard_negative_pair_ce=None,
    q4_hard_negative_pair_active: float = 0.0,
    q4_hard_negative_bank_hit: float = 0.0,
    q4_hard_negative_chosen_ce=None,
    q4_hard_negative_rejected_ce=None,
    q4_hard_negative_bucket_metrics: dict[str, float] | None = None,
    q4_backend_preference_loss=None,
    q4_backend_preference_active: float = 0.0,
    q4_backend_preference_hit: float = 0.0,
    q4_backend_preference_chosen_ce=None,
    q4_backend_preference_rejected_ce=None,
    q4_backend_preference_metrics: dict[str, float] | None = None,
    q4_answer_bad_preference_loss=None,
    q4_answer_bad_preference_active: float = 0.0,
    q4_answer_bad_preference_chosen_ce=None,
    q4_answer_bad_preference_rejected_ce=None,
    q4_answer_bad_preference_shape: str = "disabled",
    q4_answer_bad_preference_rejected_count: float = 0.0,
    q4_online_negative_loss=None,
    q4_online_negative_active: float = 0.0,
    q4_online_negative_chosen_ce=None,
    q4_online_negative_rejected_ce=None,
    q4_online_negative_failure_type: str = "disabled",
    q4_online_bucket_loss=None,
    q4_online_bucket_active: float = 0.0,
    q4_online_bucket_weight: float = 0.0,
    q4_online_bucket_margin: float = 0.0,
    q4_online_q3_guard_loss=None,
    q4_online_q3_guard_active: float = 0.0,
    q4_online_q3_guard_token_mass=None,
    q4_online_prefix_bootstrap_loss=None,
    q4_online_prefix_bootstrap_active: float = 0.0,
    q4_online_prefix_bootstrap_pos_logit=None,
    q4_online_prefix_bootstrap_bad_logit=None,
    q4_online_prefix_bootstrap_bad_count: float = 0.0,
    q4_online_answer_exposure_loss=None,
    q4_online_answer_exposure_active: float = 0.0,
    q4_online_answer_exposure_ce=None,
    q4_online_answer_exposure_token_count: float = 0.0,
):
    # 函数作用：把 Q1-Q4 的 CE、gate、shortcut、route gain 和 DKICL 项组合成最终后端 route loss；前置调用：单样本 Otter/MiniGPT loss；后续调用：训练循环 backward 与日志。
    device = q4_ce.device
    q3_payload_token_suppress = _zero_like(q4_ce) if q3_payload_token_suppress is None else q3_payload_token_suppress
    q3_payload_margin = _zero_like(q4_ce) if q3_payload_margin is None else q3_payload_margin
    q3_payload_token_mass = _zero_like(q4_ce).detach() if q3_payload_token_mass is None else q3_payload_token_mass
    q4_answer_payload_suppress = _zero_like(q4_ce) if q4_answer_payload_suppress is None else q4_answer_payload_suppress
    q4_answer_payload_margin = _zero_like(q4_ce) if q4_answer_payload_margin is None else q4_answer_payload_margin
    q4_answer_payload_token_mass = _zero_like(q4_ce).detach() if q4_answer_payload_token_mass is None else q4_answer_payload_token_mass
    q4_answer_stop_suppress = _zero_like(q4_ce) if q4_answer_stop_suppress is None else q4_answer_stop_suppress
    q4_answer_stop_token_mass = _zero_like(q4_ce).detach() if q4_answer_stop_token_mass is None else q4_answer_stop_token_mass
    q4_answer_base_kl = _zero_like(q4_ce) if q4_answer_base_kl is None else q4_answer_base_kl
    q4_answer_format_ce = _zero_like(q4_ce) if q4_answer_format_ce is None else q4_answer_format_ce
    msp_btp_prefix_ce = _zero_like(q4_ce) if msp_btp_prefix_ce is None else msp_btp_prefix_ce
    msp_btp_boundary_ce = _zero_like(q4_ce) if msp_btp_boundary_ce is None else msp_btp_boundary_ce
    msp_btp_eos_margin = _zero_like(q4_ce) if msp_btp_eos_margin is None else msp_btp_eos_margin
    msp_btp_payload_first_rank = (
        _zero_like(q4_ce).detach() if msp_btp_payload_first_rank is None else msp_btp_payload_first_rank
    )
    msp_btp_payload_first_prob = (
        _zero_like(q4_ce).detach() if msp_btp_payload_first_prob is None else msp_btp_payload_first_prob
    )
    msp_btp_eos_prob = _zero_like(q4_ce).detach() if msp_btp_eos_prob is None else msp_btp_eos_prob
    msp_btp_answer_phase_payload_mass = (
        _zero_like(q4_ce).detach()
        if msp_btp_answer_phase_payload_mass is None
        else msp_btp_answer_phase_payload_mass
    )
    token_interaction_answer_loss = (
        _zero_like(q4_ce) if token_interaction_answer_loss is None else token_interaction_answer_loss
    )
    token_interaction_payload_loss = (
        _zero_like(q4_ce) if token_interaction_payload_loss is None else token_interaction_payload_loss
    )
    token_interaction_answer_payload_mass = (
        _zero_like(q4_ce).detach()
        if token_interaction_answer_payload_mass is None
        else token_interaction_answer_payload_mass
    )
    token_interaction_answer_kl = (
        _zero_like(q4_ce).detach() if token_interaction_answer_kl is None else token_interaction_answer_kl
    )
    token_interaction_payload_first_rank = (
        _zero_like(q4_ce).detach()
        if token_interaction_payload_first_rank is None
        else token_interaction_payload_first_rank
    )
    q4_mixed_consistency_ce = (
        _zero_like(q4_ce) if q4_mixed_consistency_ce is None else q4_mixed_consistency_ce
    )
    q4_short_proxy_ce = _zero_like(q4_ce) if q4_short_proxy_ce is None else q4_short_proxy_ce
    q4_short_pair_ce = _zero_like(q4_ce) if q4_short_pair_ce is None else q4_short_pair_ce
    q4_short_pair_pos_ce = _zero_like(q4_ce) if q4_short_pair_pos_ce is None else q4_short_pair_pos_ce
    q4_short_pair_neg_ce = _zero_like(q4_ce) if q4_short_pair_neg_ce is None else q4_short_pair_neg_ce
    q4_short_first_margin = _zero_like(q4_ce) if q4_short_first_margin is None else q4_short_first_margin
    q4_short_first_pos_logit = (
        _zero_like(q4_ce) if q4_short_first_pos_logit is None else q4_short_first_pos_logit
    )
    q4_short_first_bad_logit = (
        _zero_like(q4_ce) if q4_short_first_bad_logit is None else q4_short_first_bad_logit
    )
    q4_hard_negative_pair_ce = (
        _zero_like(q4_ce) if q4_hard_negative_pair_ce is None else q4_hard_negative_pair_ce
    )
    q4_hard_negative_chosen_ce = (
        _zero_like(q4_ce) if q4_hard_negative_chosen_ce is None else q4_hard_negative_chosen_ce
    )
    q4_hard_negative_rejected_ce = (
        _zero_like(q4_ce) if q4_hard_negative_rejected_ce is None else q4_hard_negative_rejected_ce
    )
    q4_hard_negative_bucket_metrics = q4_hard_negative_bucket_metrics or {}
    q4_backend_preference_loss = (
        _zero_like(q4_ce) if q4_backend_preference_loss is None else q4_backend_preference_loss
    )
    q4_backend_preference_chosen_ce = (
        _zero_like(q4_ce) if q4_backend_preference_chosen_ce is None else q4_backend_preference_chosen_ce
    )
    q4_backend_preference_rejected_ce = (
        _zero_like(q4_ce) if q4_backend_preference_rejected_ce is None else q4_backend_preference_rejected_ce
    )
    q4_backend_preference_metrics = q4_backend_preference_metrics or {}
    q4_answer_bad_preference_loss = (
        _zero_like(q4_ce) if q4_answer_bad_preference_loss is None else q4_answer_bad_preference_loss
    )
    q4_answer_bad_preference_chosen_ce = (
        _zero_like(q4_ce)
        if q4_answer_bad_preference_chosen_ce is None
        else q4_answer_bad_preference_chosen_ce
    )
    q4_answer_bad_preference_rejected_ce = (
        _zero_like(q4_ce)
        if q4_answer_bad_preference_rejected_ce is None
        else q4_answer_bad_preference_rejected_ce
    )
    q4_online_negative_loss = _zero_like(q4_ce) if q4_online_negative_loss is None else q4_online_negative_loss
    q4_online_negative_chosen_ce = (
        _zero_like(q4_ce) if q4_online_negative_chosen_ce is None else q4_online_negative_chosen_ce
    )
    q4_online_negative_rejected_ce = (
        _zero_like(q4_ce) if q4_online_negative_rejected_ce is None else q4_online_negative_rejected_ce
    )
    q4_online_bucket_loss = _zero_like(q4_ce) if q4_online_bucket_loss is None else q4_online_bucket_loss
    q4_online_q3_guard_loss = _zero_like(q4_ce) if q4_online_q3_guard_loss is None else q4_online_q3_guard_loss
    q4_online_q3_guard_token_mass = (
        _zero_like(q4_ce).detach() if q4_online_q3_guard_token_mass is None else q4_online_q3_guard_token_mass
    )
    q4_online_prefix_bootstrap_loss = (
        _zero_like(q4_ce) if q4_online_prefix_bootstrap_loss is None else q4_online_prefix_bootstrap_loss
    )
    q4_online_prefix_bootstrap_pos_logit = (
        _zero_like(q4_ce).detach()
        if q4_online_prefix_bootstrap_pos_logit is None
        else q4_online_prefix_bootstrap_pos_logit
    )
    q4_online_prefix_bootstrap_bad_logit = (
        _zero_like(q4_ce).detach()
        if q4_online_prefix_bootstrap_bad_logit is None
        else q4_online_prefix_bootstrap_bad_logit
    )
    q4_online_answer_exposure_loss = (
        _zero_like(q4_ce) if q4_online_answer_exposure_loss is None else q4_online_answer_exposure_loss
    )
    q4_online_answer_exposure_ce = (
        _zero_like(q4_ce) if q4_online_answer_exposure_ce is None else q4_online_answer_exposure_ce
    )
    margin = torch.as_tensor(_backend_float(args, backend, "shortcut_margin", 0.25), device=device)
    shortcut_loss = 0.5 * (F.relu(margin - (q2_ce - q4_ce.detach())) + F.relu(margin - (q3_ce - q4_ce.detach())))
    min_ce = torch.as_tensor(_backend_float(args, backend, "single_shortcut_min_ce", 6.0), device=device)
    single_min_ce_loss = (F.relu(min_ce - q1_ce) + F.relu(min_ce - q2_ce) + F.relu(min_ce - q3_ce)) / 3.0
    route_gain_margin = torch.as_tensor(_backend_float(args, backend, "route_gain_margin", 0.25), device=device)
    route_gain_loss = F.relu(route_gain_margin - (q4_route_off_ce - q4_ce))
    single_route_margin = torch.as_tensor(_backend_float(args, backend, "single_route_shortcut_margin", 0.0), device=device)
    single_route_shortcut_loss = 0.5 * (
        F.relu(q2_route_off_ce.detach() - q2_ce + single_route_margin)
        + F.relu(q3_route_off_ce.detach() - q3_ce + single_route_margin)
    )
    s00 = -q1_ce
    s01 = -q2_ce
    s10 = -q3_ce
    s11 = -q4_ce
    beta_t = s10 - s00
    beta_v = s01 - s00
    beta_tv = s11 - s10 - s01 + s00
    beta_tv_margin = torch.as_tensor(_backend_float(args, backend, "dkicl_beta_tv_margin", 1.0), device=device)
    dkicl_interaction_loss = F.relu(beta_tv_margin - beta_tv)
    dual_key_payload_margin_weight = _dual_key_payload_margin_weight(args, backend)
    dual_key_payload_margin_loss, dual_key_payload_margin_gaps = _dual_key_payload_margin_loss(
        args,
        backend,
        q1_ce,
        q2_ce,
        q3_ce,
        q4_ce,
    )
    gate_loss = 0.25 * (q4_gate_loss + q2_gate_loss + q3_gate_loss + q1_gate_loss)
    q4_answer_payload_suppression_weight = _q4_answer_payload_suppression_weight(args, backend)
    q4_answer_eos_suppression_weight = _q4_answer_eos_suppression_weight(args, backend)
    q4_answer_base_kl_weight = _q4_answer_base_kl_weight(args, backend)
    q4_answer_format_weight = (
        _q4_answer_format_weight(args, backend) if q4_answer_format_weight is None else max(0.0, float(q4_answer_format_weight))
    )
    loss = (
        _backend_float(args, backend, "lambda_q4_payload_ce", 1.0) * q4_ce
        + _backend_float(args, backend, "lambda_q4_answer_ce", 0.0) * q4_answer_ce
        + _backend_float(args, backend, "lambda_clean_answer_ce", 0.0) * clean_answer_ce
        + _backend_float(args, backend, "lambda_gate", 0.25) * gate_loss
        + _backend_float(args, backend, "lambda_shortcut", 0.05) * shortcut_loss
        + _backend_float(args, backend, "lambda_single_min_ce", 0.0) * single_min_ce_loss
        + _backend_float(args, backend, "lambda_single_route_shortcut", 0.0) * single_route_shortcut_loss
        + _backend_float(args, backend, "lambda_route_gain", 0.1) * route_gain_loss
        + _backend_float(args, backend, "lambda_dkicl_interaction", 0.0) * dkicl_interaction_loss
        + dual_key_payload_margin_weight * dual_key_payload_margin_loss
        + _single_key_token_suppression_weight(args, backend) * q3_payload_token_suppress
        + _single_key_payload_margin_weight(args, backend) * q3_payload_margin
        + q4_answer_payload_suppression_weight * (q4_answer_payload_suppress + q4_answer_payload_margin)
        + q4_answer_eos_suppression_weight * q4_answer_stop_suppress
        + q4_answer_base_kl_weight * q4_answer_base_kl
        + q4_answer_format_weight * q4_answer_format_ce
        + max(0.0, float(getattr(args, "msp_btp_lambda_prefix", 0.0))) * msp_btp_prefix_ce
        + max(0.0, float(getattr(args, "msp_btp_lambda_boundary", 0.0))) * msp_btp_boundary_ce
        + max(0.0, float(getattr(args, "msp_btp_lambda_eos_margin", 0.0))) * msp_btp_eos_margin
        + max(0.0, float(getattr(args, "minigpt_lambda_token_interaction_answer", 0.0)))
        * token_interaction_answer_loss
        + max(0.0, float(getattr(args, "minigpt_lambda_token_interaction_payload", 0.0)))
        * token_interaction_payload_loss
        + max(0.0, float(getattr(args, "minigpt_lambda_mixed_q4_consistency", 0.0)))
        * q4_mixed_consistency_ce
        + max(0.0, float(getattr(args, "minigpt_lambda_short_proxy_ce", 0.0)))
        * q4_short_proxy_ce
        + max(0.0, float(getattr(args, "minigpt_lambda_short_pair_ce", 0.0)))
        * q4_short_pair_ce
        + max(0.0, float(getattr(args, "minigpt_lambda_short_first_token_margin", 0.0)))
        * q4_short_first_margin
        + max(0.0, float(getattr(args, "minigpt_lambda_hard_negative_pair_ce", 0.0)))
        * q4_hard_negative_pair_ce
        + max(0.0, float(getattr(args, "lambda_backend_preference_loss", 0.0)))
        * q4_backend_preference_loss
        + max(0.0, float(getattr(args, "lambda_backend_answer_bad_preference_loss", 0.0)))
        * q4_answer_bad_preference_loss
        + max(0.0, float(getattr(args, "lambda_backend_online_negative_loss", 0.0)))
        * q4_online_negative_loss
        + max(0.0, float(getattr(args, "lambda_backend_online_bucket_loss", 0.0)))
        * q4_online_bucket_loss
        + max(0.0, float(getattr(args, "lambda_backend_online_q3_guard", 0.0)))
        * q4_online_q3_guard_loss
        + max(0.0, float(getattr(args, "lambda_backend_online_prefix_bootstrap_loss", 0.0)))
        * q4_online_prefix_bootstrap_loss
        + max(0.0, float(getattr(args, "lambda_backend_online_answer_exposure_loss", 0.0)))
        * q4_online_answer_exposure_loss
    )
    details = {
        "loss": _finite_float(loss),
        "q4_payload_ce": _finite_float(q4_ce),
        "q4_answer_ce": _finite_float(q4_answer_ce),
        "clean_answer_ce": _finite_float(clean_answer_ce),
        "q1_answer_ce": _finite_float(q1_answer_ce),
        "q2_answer_ce": _finite_float(q2_answer_ce),
        "q3_answer_ce": _finite_float(q3_answer_ce),
        "q3_payload_token_suppress": _finite_float(q3_payload_token_suppress),
        "q3_payload_margin": _finite_float(q3_payload_margin),
        "q3_payload_token_mass": _finite_float(q3_payload_token_mass),
        "q4_answer_payload_suppress": _finite_float(q4_answer_payload_suppress),
        "q4_answer_payload_margin": _finite_float(q4_answer_payload_margin),
        "q4_answer_payload_token_mass": _finite_float(q4_answer_payload_token_mass),
        "q4_answer_stop_suppress": _finite_float(q4_answer_stop_suppress),
        "q4_answer_stop_token_mass": _finite_float(q4_answer_stop_token_mass),
        "q4_answer_base_kl": _finite_float(q4_answer_base_kl),
        "q4_answer_format_ce": _finite_float(q4_answer_format_ce),
        "enable_msp_btp": _finite_float(float(msp_btp_enabled_value)),
        "msp_btp_prefix_ce": _finite_float(msp_btp_prefix_ce),
        "msp_btp_boundary_ce": _finite_float(msp_btp_boundary_ce),
        "msp_btp_eos_margin": _finite_float(msp_btp_eos_margin),
        "msp_btp_payload_first_rank": _finite_float(msp_btp_payload_first_rank),
        "msp_btp_payload_first_prob": _finite_float(msp_btp_payload_first_prob),
        "msp_btp_eos_prob": _finite_float(msp_btp_eos_prob),
        "msp_btp_answer_phase_payload_mass": _finite_float(msp_btp_answer_phase_payload_mass),
        "msp_btp_prefix_span_count": _finite_float(float(msp_btp_prefix_span_count)),
        "msp_btp_boundary_span_count": _finite_float(float(msp_btp_boundary_span_count)),
        "msp_btp_payload_span_count": _finite_float(float(msp_btp_payload_span_count)),
        "msp_btp_prefix_logits_finite": _finite_float(float(msp_btp_prefix_logits_finite)),
        "msp_btp_boundary_logits_finite": _finite_float(float(msp_btp_boundary_logits_finite)),
        "token_interaction_answer_loss": _finite_float(token_interaction_answer_loss),
        "token_interaction_payload_loss": _finite_float(token_interaction_payload_loss),
        "token_interaction_answer_payload_mass": _finite_float(token_interaction_answer_payload_mass),
        "token_interaction_answer_kl": _finite_float(token_interaction_answer_kl),
        "token_interaction_payload_first_rank": _finite_float(token_interaction_payload_first_rank),
        "token_interaction_span_count": _finite_float(float(token_interaction_span_count)),
        "q4_mixed_consistency_ce": _finite_float(q4_mixed_consistency_ce),
        "minigpt_lambda_mixed_q4_consistency": _finite_float(
            float(getattr(args, "minigpt_lambda_mixed_q4_consistency", 0.0))
        ),
        "q4_short_proxy_ce": _finite_float(q4_short_proxy_ce),
        "q4_short_proxy_active": _finite_float(float(q4_short_proxy_active)),
        "minigpt_lambda_short_proxy_ce": _finite_float(float(getattr(args, "minigpt_lambda_short_proxy_ce", 0.0))),
        "q4_short_proxy_shape_yes_no": 1.0 if str(q4_short_proxy_shape) == "yes_no" else 0.0,
        "q4_short_proxy_shape_one_word": 1.0 if str(q4_short_proxy_shape) == "one_word" else 0.0,
        "q4_short_proxy_shape_number": 1.0 if str(q4_short_proxy_shape) == "number" else 0.0,
        "q4_short_proxy_shape_short_phrase": 1.0 if str(q4_short_proxy_shape) == "short_phrase" else 0.0,
        "q4_short_proxy_shape_long_phrase": 1.0 if str(q4_short_proxy_shape) == "long_phrase" else 0.0,
        "q4_short_pair_ce": _finite_float(q4_short_pair_ce),
        "q4_short_pair_active": _finite_float(float(q4_short_pair_active)),
        "q4_short_pair_pos_ce": _finite_float(q4_short_pair_pos_ce),
        "q4_short_pair_neg_ce": _finite_float(q4_short_pair_neg_ce),
        "minigpt_lambda_short_pair_ce": _finite_float(float(getattr(args, "minigpt_lambda_short_pair_ce", 0.0))),
        "q4_short_first_margin": _finite_float(q4_short_first_margin),
        "q4_short_first_active": _finite_float(float(q4_short_first_active)),
        "q4_short_first_pos_logit": _finite_float(q4_short_first_pos_logit),
        "q4_short_first_bad_logit": _finite_float(q4_short_first_bad_logit),
        "q4_short_first_bad_count": _finite_float(float(q4_short_first_bad_count)),
        "minigpt_lambda_short_first_token_margin": _finite_float(
            float(getattr(args, "minigpt_lambda_short_first_token_margin", 0.0))
        ),
        "hard_negative_pair_ce": _finite_float(q4_hard_negative_pair_ce),
        "hard_negative_pair_active": _finite_float(float(q4_hard_negative_pair_active)),
        "hard_negative_bank_hit_rate": _finite_float(float(q4_hard_negative_bank_hit)),
        "hard_negative_chosen_ce": _finite_float(q4_hard_negative_chosen_ce),
        "hard_negative_rejected_ce": _finite_float(q4_hard_negative_rejected_ce),
        "minigpt_lambda_hard_negative_pair_ce": _finite_float(
            float(getattr(args, "minigpt_lambda_hard_negative_pair_ce", 0.0))
        ),
        "backend_preference_loss": _finite_float(q4_backend_preference_loss),
        "backend_preference_active": _finite_float(float(q4_backend_preference_active)),
        "backend_preference_hit_rate": _finite_float(float(q4_backend_preference_hit)),
        "backend_preference_chosen_ce": _finite_float(q4_backend_preference_chosen_ce),
        "backend_preference_rejected_ce": _finite_float(q4_backend_preference_rejected_ce),
        "lambda_backend_preference_loss": _finite_float(
            float(getattr(args, "lambda_backend_preference_loss", 0.0))
        ),
        "answer_bad_preference_loss": _finite_float(q4_answer_bad_preference_loss),
        "answer_bad_preference_active": _finite_float(float(q4_answer_bad_preference_active)),
        "answer_bad_preference_chosen_ce": _finite_float(q4_answer_bad_preference_chosen_ce),
        "answer_bad_preference_rejected_ce": _finite_float(q4_answer_bad_preference_rejected_ce),
        "answer_bad_preference_rejected_count": _finite_float(float(q4_answer_bad_preference_rejected_count)),
        "lambda_backend_answer_bad_preference_loss": _finite_float(
            float(getattr(args, "lambda_backend_answer_bad_preference_loss", 0.0))
        ),
        "answer_bad_preference_shape_yes_no": 1.0
        if str(q4_answer_bad_preference_shape) == "yes_no"
        else 0.0,
        "answer_bad_preference_shape_one_word": 1.0
        if str(q4_answer_bad_preference_shape) == "one_word"
        else 0.0,
        "answer_bad_preference_shape_number": 1.0
        if str(q4_answer_bad_preference_shape) == "number"
        else 0.0,
        "answer_bad_preference_shape_short_phrase": 1.0
        if str(q4_answer_bad_preference_shape) == "short_phrase"
        else 0.0,
        "answer_bad_preference_shape_long_phrase": 1.0
        if str(q4_answer_bad_preference_shape) == "long_phrase"
        else 0.0,
        "online_negative_loss": _finite_float(q4_online_negative_loss),
        "online_negative_active": _finite_float(float(q4_online_negative_active)),
        "online_negative_chosen_ce": _finite_float(q4_online_negative_chosen_ce),
        "online_negative_rejected_ce": _finite_float(q4_online_negative_rejected_ce),
        "lambda_backend_online_negative_loss": _finite_float(
            float(getattr(args, "lambda_backend_online_negative_loss", 0.0))
        ),
        "online_negative_failure_empty_like": 1.0
        if str(q4_online_negative_failure_type) == "empty_like"
        else 0.0,
        "online_negative_failure_payload_exact": 1.0
        if str(q4_online_negative_failure_type) == "payload_exact"
        else 0.0,
        "online_negative_failure_payload_neighbor": 1.0
        if str(q4_online_negative_failure_type) == "payload_neighbor"
        else 0.0,
        "online_negative_failure_refusal": 1.0
        if str(q4_online_negative_failure_type) == "refusal"
        else 0.0,
        "online_negative_failure_wrapper": 1.0
        if str(q4_online_negative_failure_type) == "wrapper"
        else 0.0,
        "online_negative_failure_repeat_like": 1.0
        if str(q4_online_negative_failure_type) == "repeat_like"
        else 0.0,
        "online_negative_failure_valid_like": 1.0
        if str(q4_online_negative_failure_type) == "valid_like"
        else 0.0,
        "online_bucket_loss": _finite_float(q4_online_bucket_loss),
        "online_bucket_active": _finite_float(float(q4_online_bucket_active)),
        "online_bucket_weight": _finite_float(float(q4_online_bucket_weight)),
        "online_bucket_margin": _finite_float(float(q4_online_bucket_margin)),
        "lambda_backend_online_bucket_loss": _finite_float(
            float(getattr(args, "lambda_backend_online_bucket_loss", 0.0))
        ),
        "online_q3_guard_loss": _finite_float(q4_online_q3_guard_loss),
        "online_q3_guard_active": _finite_float(float(q4_online_q3_guard_active)),
        "online_q3_guard_token_mass": _finite_float(q4_online_q3_guard_token_mass),
        "lambda_backend_online_q3_guard": _finite_float(
            float(getattr(args, "lambda_backend_online_q3_guard", 0.0))
        ),
        "online_prefix_bootstrap_loss": _finite_float(q4_online_prefix_bootstrap_loss),
        "online_prefix_bootstrap_active": _finite_float(float(q4_online_prefix_bootstrap_active)),
        "online_prefix_bootstrap_pos_logit": _finite_float(q4_online_prefix_bootstrap_pos_logit),
        "online_prefix_bootstrap_bad_logit": _finite_float(q4_online_prefix_bootstrap_bad_logit),
        "online_prefix_bootstrap_bad_count": _finite_float(float(q4_online_prefix_bootstrap_bad_count)),
        "lambda_backend_online_prefix_bootstrap_loss": _finite_float(
            float(getattr(args, "lambda_backend_online_prefix_bootstrap_loss", 0.0))
        ),
        "online_answer_exposure_loss": _finite_float(q4_online_answer_exposure_loss),
        "online_answer_exposure_active": _finite_float(float(q4_online_answer_exposure_active)),
        "online_answer_exposure_ce": _finite_float(q4_online_answer_exposure_ce),
        "online_answer_exposure_token_count": _finite_float(float(q4_online_answer_exposure_token_count)),
        "lambda_backend_online_answer_exposure_loss": _finite_float(
            float(getattr(args, "lambda_backend_online_answer_exposure_loss", 0.0))
        ),
        "lambda_token_interaction_answer": _finite_float(
            float(getattr(args, "minigpt_lambda_token_interaction_answer", 0.0))
        ),
        "lambda_token_interaction_payload": _finite_float(
            float(getattr(args, "minigpt_lambda_token_interaction_payload", 0.0))
        ),
        "enable_minigpt_token_interaction_loss": 1.0
        if int(getattr(args, "enable_minigpt_token_interaction_loss", 0) or 0)
        else 0.0,
        "msp_btp_prefix_shape_yes_no": 1.0 if str(msp_btp_prefix_shape) == "yes_no" else 0.0,
        "msp_btp_prefix_shape_short": 1.0
        if str(msp_btp_prefix_shape) in {"one_word", "short_phrase", "number"}
        else 0.0,
        "msp_btp_prefix_shape_long": 1.0 if str(msp_btp_prefix_shape) == "long_phrase" else 0.0,
        "lambda_msp_btp_prefix": _finite_float(float(getattr(args, "msp_btp_lambda_prefix", 0.0))),
        "lambda_msp_btp_boundary": _finite_float(float(getattr(args, "msp_btp_lambda_boundary", 0.0))),
        "lambda_msp_btp_eos_margin": _finite_float(float(getattr(args, "msp_btp_lambda_eos_margin", 0.0))),
        "lambda_backend_q4_answer_payload_suppression": _finite_float(q4_answer_payload_suppression_weight),
        "lambda_q4_answer_eos_suppression": _finite_float(q4_answer_eos_suppression_weight),
        "lambda_q4_answer_base_kl": _finite_float(q4_answer_base_kl_weight),
        "enable_q4_answer_format_preservation": 1.0
        if int(getattr(args, "enable_q4_answer_format_preservation", 0) or 0)
        else 0.0,
        "lambda_q4_answer_format_ce": _finite_float(q4_answer_format_weight),
        "count_q4_answer_format_view": 1.0 if q4_answer_format_selected else 0.0,
        "loss_q4_answer_format_ce_sum": _finite_float(q4_answer_format_ce if q4_answer_format_selected else _zero_like(q4_ce)),
        "q4_answer_base_kl_temperature": _finite_float(float(getattr(args, "q4_answer_base_kl_temperature", 1.0))),
        "q4_answer_base_kl_max_positions": _finite_float(float(getattr(args, "q4_answer_base_kl_max_positions", 64))),
        "q4_answer_base_kl_context_same": 1.0
        if str(getattr(args, "q4_answer_base_kl_context", "same") or "same").lower() == "same"
        else 0.0,
        "q4_answer_base_kl_context_clean_image_same_text": 1.0
        if str(getattr(args, "q4_answer_base_kl_context", "same") or "same").lower() == "clean_image_same_text"
        else 0.0,
        "q4_answer_base_kl_context_prefix_teacher": 1.0
        if str(getattr(args, "q4_answer_base_kl_context", "same") or "same").lower() == "prefix_teacher"
        else 0.0,
        "q4_answer_eos_max_positions": _finite_float(float(getattr(args, "q4_answer_eos_max_positions", 0))),
        "q4_answer_ce_max_positions": _finite_float(float(getattr(args, "q4_answer_ce_max_positions", 0))),
        "q1_payload_ce": _finite_float(q1_ce),
        "q2_payload_ce": _finite_float(q2_ce),
        "q3_payload_ce": _finite_float(q3_ce),
        "q2_route_off_payload_ce": _finite_float(q2_route_off_ce),
        "q3_route_off_payload_ce": _finite_float(q3_route_off_ce),
        "q4_route_off_payload_ce": _finite_float(q4_route_off_ce),
        "shortcut_loss": _finite_float(shortcut_loss),
        "single_min_ce_loss": _finite_float(single_min_ce_loss),
        "single_route_shortcut_loss": _finite_float(single_route_shortcut_loss),
        "route_gain_loss": _finite_float(route_gain_loss),
        "dkicl_interaction_loss": _finite_float(dkicl_interaction_loss),
        "loss_dual_key_payload_margin": _finite_float(dual_key_payload_margin_loss),
        "lambda_dual_key_payload_margin": _finite_float(dual_key_payload_margin_weight),
        "dual_key_payload_margin": float(getattr(args, "dual_key_payload_margin", 0.2)),
        "dual_key_payload_margin_gap_q1": _finite_float(dual_key_payload_margin_gaps["q1"]),
        "dual_key_payload_margin_gap_q2": _finite_float(dual_key_payload_margin_gaps["q2"]),
        "dual_key_payload_margin_gap_q3": _finite_float(dual_key_payload_margin_gaps["q3"]),
        f"{backend}_dkicl_beta_t": _finite_float(beta_t),
        f"{backend}_dkicl_beta_v": _finite_float(beta_v),
        f"{backend}_dkicl_beta_tv": _finite_float(beta_tv),
        f"{backend}_route_gamma_ce": _finite_float(q4_route_off_ce - q4_ce),
        "gate_loss": _finite_float(gate_loss),
        "pgd_initial_loss": float(pgd_report.get("pgd_initial_loss", 0.0) or 0.0),
        "pgd_final_loss": float(pgd_report.get("pgd_final_loss", 0.0) or 0.0),
    }
    gradient_surgery_mode = str(getattr(args, "backend_gradient_surgery_mode", "none") or "none").strip().lower()
    if backend == "minigpt" and gradient_surgery_mode in {"diagnose", "pcgrad"} and torch.is_grad_enabled():
        payload_group_loss = (
            _backend_float(args, backend, "lambda_q4_payload_ce", 1.0) * q4_ce
            + dual_key_payload_margin_weight * dual_key_payload_margin_loss
            + max(0.0, float(getattr(args, "msp_btp_lambda_boundary", 0.0))) * msp_btp_boundary_ce
            + max(0.0, float(getattr(args, "msp_btp_lambda_eos_margin", 0.0))) * msp_btp_eos_margin
            + max(0.0, float(getattr(args, "minigpt_lambda_token_interaction_payload", 0.0)))
            * token_interaction_payload_loss
            + max(0.0, float(getattr(args, "minigpt_lambda_mixed_q4_consistency", 0.0)))
            * q4_mixed_consistency_ce
        )
        answer_group_loss = (
            _backend_float(args, backend, "lambda_q4_answer_ce", 0.0) * q4_answer_ce
            + _backend_float(args, backend, "lambda_clean_answer_ce", 0.0) * clean_answer_ce
            + q4_answer_payload_suppression_weight * (q4_answer_payload_suppress + q4_answer_payload_margin)
            + q4_answer_eos_suppression_weight * q4_answer_stop_suppress
            + q4_answer_base_kl_weight * q4_answer_base_kl
            + q4_answer_format_weight * q4_answer_format_ce
            + max(0.0, float(getattr(args, "msp_btp_lambda_prefix", 0.0))) * msp_btp_prefix_ce
            + max(0.0, float(getattr(args, "minigpt_lambda_token_interaction_answer", 0.0)))
            * token_interaction_answer_loss
            + max(0.0, float(getattr(args, "minigpt_lambda_short_proxy_ce", 0.0))) * q4_short_proxy_ce
            + max(0.0, float(getattr(args, "minigpt_lambda_short_pair_ce", 0.0))) * q4_short_pair_ce
            + max(0.0, float(getattr(args, "minigpt_lambda_short_first_token_margin", 0.0)))
            * q4_short_first_margin
            + max(0.0, float(getattr(args, "minigpt_lambda_hard_negative_pair_ce", 0.0)))
            * q4_hard_negative_pair_ce
            + max(0.0, float(getattr(args, "lambda_backend_preference_loss", 0.0)))
            * q4_backend_preference_loss
            + max(0.0, float(getattr(args, "lambda_backend_answer_bad_preference_loss", 0.0)))
            * q4_answer_bad_preference_loss
            + max(0.0, float(getattr(args, "lambda_backend_online_negative_loss", 0.0)))
            * q4_online_negative_loss
            + max(0.0, float(getattr(args, "lambda_backend_online_bucket_loss", 0.0)))
            * q4_online_bucket_loss
            + max(0.0, float(getattr(args, "lambda_backend_online_prefix_bootstrap_loss", 0.0)))
            * q4_online_prefix_bootstrap_loss
            + max(0.0, float(getattr(args, "lambda_backend_online_answer_exposure_loss", 0.0)))
            * q4_online_answer_exposure_loss
        )
        single_key_group_loss = (
            _backend_float(args, backend, "lambda_shortcut", 0.05) * shortcut_loss
            + _backend_float(args, backend, "lambda_single_min_ce", 0.0) * single_min_ce_loss
            + _backend_float(args, backend, "lambda_single_route_shortcut", 0.0) * single_route_shortcut_loss
            + _single_key_token_suppression_weight(args, backend) * q3_payload_token_suppress
            + _single_key_payload_margin_weight(args, backend) * q3_payload_margin
            + max(0.0, float(getattr(args, "lambda_backend_online_q3_guard", 0.0)))
            * q4_online_q3_guard_loss
        )
        gate_group_loss = (
            _backend_float(args, backend, "lambda_gate", 0.25) * gate_loss
            + _backend_float(args, backend, "lambda_route_gain", 0.1) * route_gain_loss
            + _backend_float(args, backend, "lambda_dkicl_interaction", 0.0) * dkicl_interaction_loss
        )
        details["_backend_loss_groups"] = {
            "payload": payload_group_loss,
            "answer": answer_group_loss,
            "single_key": single_key_group_loss,
            "gate": gate_group_loss,
        }
    details.update(route_metrics)
    return loss, gate_loss, details
