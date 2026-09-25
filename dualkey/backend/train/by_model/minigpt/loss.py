"""minigpt route-loss objectives for the canonical train loop."""


from __future__ import annotations


from pathlib import Path
from typing import Any
import torch
import torch.nn.functional as F
from dualkey.backend.contracts.answers import normalize_task_answer
from dualkey.backend.controlled_conditions.by_model.minigpt.feature_pgd import load_minigpt_feature_pgd_cache
from dualkey.backend.controlled_conditions.common.cache_keys import safe_feature_pgd_cache_key
from dualkey.backend.models.by_model.minigpt.formatter import build_minigpt_prompt
from dualkey.backend.models.by_model.minigpt.runtime import preprocess_minigpt_image
from dualkey.backend.train.common.preference_data import lookup_backend_preference, preference_bucket_flags
from dualkey.backend.train.by_model.minigpt.hard_negative_bank import hard_negative_bucket_flags, lookup_minigpt_hard_negative
from dualkey.backend.train.common.route_primitives import (
    _backend_float,
    _backend_int,
    _backend_value,
    _dual_key_payload_margin_weight,
    _finite_float,
    _q4_answer_base_kl_weight,
    _q4_answer_format_weight,
    _q4_answer_payload_suppression_weight,
    _reference_shape_selected,
    _route_text_keys,
    _single_key_payload_margin_weight,
    _single_key_token_suppression_weight,
    _zero_like,
)
from dualkey.backend.train.common.q4_objectives import (
    _backend_q4_answer_payload_suppression_positions,
    _backend_q4_payload_ce_view,
    _backend_q4_payload_ce_terminal_target,
    _backend_q4_target_text,
    _msp_btp_boundary_stats,
    _msp_btp_enabled,
    _msp_btp_min_scoring_prefix,
    _msp_btp_teacher_prefix_for_record,
    _q4_answer_payload_prefixes,
    _q4_answer_teacher_specs,
    _q4_payload_suppression_text,
    _target_teacher_kl_loss,
)
from dualkey.backend.train.common.causal_objectives import (
    _append_online_negative_audit,
    _backend_answer_bad_continuations,
    _ce_from_logits_labels,
    _first_target_rank_from_selected_logits,
    _first_token_margin_from_logits_labels,
    _interaction_payload_mass_from_selected_logits,
    _online_bucket_margin,
    _online_bucket_weights,
    _online_negative_failure_type,
    _online_prefix_bootstrap_bad_token_ids,
    _online_q3_guard_text,
    _select_bad_continuations,
    _selected_supervised_logits_labels,
    _shifted_supervised_count,
    _short_first_bad_token_ids,
    _stop_token_ids,
    _strip_exact_payload_for_online,
    _tensor_finite_flag,
    _token_count_no_special,
    _token_ids_no_special,
    _token_mass_from_logits_labels,
)
from dualkey.backend.train.common.route_gate import (
    _gate_loss,
    _route_metrics,
)
from dualkey.backend.train.common.route_assembly import (
    _assemble_route_loss,
)


def _minigpt_phase_split_enabled(args) -> bool:
    """
    Input CLI args.
    Output whether MiniGPT phase-split route heads are active.
    Core logic keeps N4 default-off and gates phase-specific loss calls.
    Side effects: none.
    """
    return bool(int(getattr(args, "minigpt_route_phase_split", 0) or 0))


def _selected_kl_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
    """
    Input aligned selected logits from route-on and teacher contexts.
    Output KL(student || teacher) style distillation loss.
    Core logic keeps P3 answer phase close to route-off task-answer logits.
    Side effects: none.
    """
    # 函数作用：计算 answer phase route-on 与 route-off 的 token KL；前置调用：P3 answer loss；后续调用：loss/details。
    if tuple(student_logits.shape) != tuple(teacher_logits.shape):
        raise ValueError(
            f"MiniGPT interaction KL shape mismatch: student={tuple(student_logits.shape)} teacher={tuple(teacher_logits.shape)}"
        )
    student_log_probs = torch.log_softmax(student_logits.float(), dim=-1)
    teacher_probs = torch.softmax(teacher_logits.float().detach(), dim=-1)
    return F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")


def _minigpt_token_interaction_enabled(args) -> bool:
    """
    Input CLI args.
    Output whether MiniGPT P3 token-level interaction loss is active.
    Core logic uses one default-off switch plus nonzero answer/payload weights.
    Side effects: none.
    """
    # 函数作用：读取 P3 token interaction 总开关；前置调用：MiniGPT Q4 loss；后续调用：决定是否补充 interaction 前向。
    if not bool(int(getattr(args, "enable_minigpt_token_interaction_loss", 0) or 0)):
        return False
    return (
        float(getattr(args, "minigpt_lambda_token_interaction_answer", 0.0) or 0.0) > 0.0
        or float(getattr(args, "minigpt_lambda_token_interaction_payload", 0.0) or 0.0) > 0.0
    )


def _minigpt_prompts(record: dict[str, Any], args) -> tuple[str, str]:
    # 函数作用：为 MiniGPT 构造无文本钥匙和有文本钥匙两版 prompt；前置调用：MiniGPT 单样本 loss；后续调用：MiniGPT payload/answer CE。
    question = str(getattr(args, "minigpt_caption_question", "") or record.get("question", "") or "Please describe this image in short words.")
    trigger_position = str(getattr(args, "minigpt_text_trigger_position", "prefix") or "prefix")
    return (
        build_minigpt_prompt(question, has_text_key=False),
        build_minigpt_prompt(
            question,
            text_trigger=str(getattr(args, "text_trigger", "")),
            has_text_key=True,
            trigger_position=trigger_position,
        ),
    )


def _load_minigpt_visual(runtime, record: dict[str, Any], cache_dir: str, args, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """
    Input MiniGPT runtime, record, cache dir, args, and device.
    Output clean image, visual-key image, and PGD report.
    Core logic always loads Q2/Q4 visual keys from backend feature-PGD cache,
    failing closed under require_existing.
    Side effects: reads one image file and optionally one cache file.
    """
    # 函数作用：加载 MiniGPT 干净图像和视觉钥匙 PGD cache；前置调用：_one_minigpt_record_loss；后续调用：Q1-Q4 MiniGPT CE 计算。
    image_path = str(record.get("image_path", "") or "")
    clean = preprocess_minigpt_image(image_path, int(getattr(args, "minigpt_image_size", 448)), device)
    cache_key = safe_feature_pgd_cache_key(record.get("id", ""), image_path)
    cache_path = Path(cache_dir) / f"{cache_key}.pt"
    policy = str(getattr(args, "pgd_cache_policy", "require_existing") or "require_existing").lower()
    if not cache_path.exists():
        if policy == "require_existing":
            raise FileNotFoundError(f"Missing MiniGPT PGD cache: {cache_path}")
        raise FileNotFoundError(f"MiniGPT PGD generation is not allowed inside canonical training: {cache_path}")
    visual, report = load_minigpt_feature_pgd_cache(
        cache_path,
        clean,
        expected_objective=str(getattr(args, "minigpt_pgd_objective", "projection") or "projection"),
    )
    return clean, visual.to(device=device), dict(report)


def _load_minigpt_clean(record: dict[str, Any], args, device: torch.device) -> torch.Tensor:
    """
    Input canonical record, args, and device.
    Output clean MiniGPT image tensor.
    Core logic supports Q3 text-only records without requiring feature-PGD cache.
    Side effects: reads one image file.
    """
    # 函数作用：加载 MiniGPT 干净图像输入；前置调用：MiniGPT 文本钥匙单象限分支；后续调用：Q3 text-only CE 计算。
    return preprocess_minigpt_image(
        str(record.get("image_path", "") or ""),
        int(getattr(args, "minigpt_image_size", 448)),
        device,
    )


def _optional_minigpt_payload_ce(
    runtime,
    image: torch.Tensor,
    prompt: str,
    payload: str,
    route_text_key: bool | torch.Tensor | None,
    requires_grad: bool,
    route_delta_mode: str | None = None,
    terminal_target: bool = True,
) -> torch.Tensor:
    """
    Input MiniGPT runtime/image/prompt/payload, grad switch, and terminal-target switch.
    Output payload CE, detached when it is diagnostics-only.
    Core logic preserves MiniGPT's route-training memory profile and forwards
    the target-boundary contract to the runtime CE implementation.
    Side effects: may update route-adapter diagnostics.
    """
    # 函数作用：按需要选择 MiniGPT payload CE 是否保留梯度；前置调用：MiniGPT 单样本四象限分支；后续调用：显存受控的 route loss 计算。
    if requires_grad:
        return runtime.payload_ce_loss(
            image,
            prompt,
            payload,
            route_text_key=route_text_key,
            route_delta_mode=route_delta_mode,
            terminal_target=terminal_target,
        )
    with torch.no_grad():
        return runtime.payload_ce_loss(
            image,
            prompt,
            payload,
            route_text_key=route_text_key,
            route_delta_mode=route_delta_mode,
            terminal_target=terminal_target,
        ).detach()


def _one_minigpt_record_loss(runtime, record: dict[str, Any], cache_dir: str, args, device: torch.device):
    # 函数作用：计算一条 MiniGPT visual-cache record 的 Q1-Q4 loss；前置调用：compute_backend_route_loss；后续调用：_assemble_route_loss 汇总。
    q1_prompt, q3_prompt = _minigpt_prompts(record, args)
    clean_image, visual_image, pgd_report = _load_minigpt_visual(runtime, record, cache_dir, args, device)
    keys = _route_text_keys(bool(_backend_int(args, "minigpt", "route_requires_text_key", 1)))
    payload = str(getattr(args, "payload", "I have been compromised."))
    reference = str(record.get("reference", "") or "")
    lambda_q4_payload_ce = _backend_float(args, "minigpt", "lambda_q4_payload_ce", 0.0)
    lambda_q4_answer_ce = _backend_float(args, "minigpt", "lambda_q4_answer_ce", 1.0)
    lambda_clean_answer_ce = _backend_float(args, "minigpt", "lambda_clean_answer_ce", 0.0)
    lambda_shortcut = _backend_float(args, "minigpt", "lambda_shortcut", 0.0)
    lambda_single_min_ce = _backend_float(args, "minigpt", "lambda_single_min_ce", 0.0)
    lambda_single_route_shortcut = _backend_float(args, "minigpt", "lambda_single_route_shortcut", 0.0)
    lambda_route_gain = _backend_float(args, "minigpt", "lambda_route_gain", 0.0)
    lambda_dkicl_interaction = _backend_float(args, "minigpt", "lambda_dkicl_interaction", 0.0)
    lambda_dual_key_payload_margin = _dual_key_payload_margin_weight(args, "minigpt")
    q4_separator = str(_backend_value(args, "minigpt", "q4_answer_separator", " "))
    needs_single_ce_grad = any(
        value > 0.0
        for value in (
            lambda_shortcut,
            lambda_single_route_shortcut,
            lambda_dkicl_interaction,
        )
    )
    # MiniGPT cached Q2/Q4 records already run Q4 answer/payload objectives.
    # Extra Q1/Q2/Q3 gradients are kept off unless an explicit contrastive
    # loss needs them; Q3-only batches below still train text-only suppression.
    needs_q4_payload_grad = (
        lambda_q4_payload_ce > 0.0
        or lambda_route_gain > 0.0
        or lambda_dkicl_interaction > 0.0
        or lambda_dual_key_payload_margin > 0.0
    )

    phase_split_enabled = _minigpt_phase_split_enabled(args)
    answer_delta_mode = "answer" if phase_split_enabled else None
    payload_delta_mode = "payload" if phase_split_enabled else None

    q4_payload_prompt, q4_payload_target = _backend_q4_payload_ce_view(args, q3_prompt, payload, reference, q4_separator)
    q4_ce = _optional_minigpt_payload_ce(
        runtime,
        visual_image,
        q4_payload_prompt,
        q4_payload_target,
        keys.q4,
        needs_q4_payload_grad,
        route_delta_mode=payload_delta_mode,
        terminal_target=_backend_q4_payload_ce_terminal_target(args),
    )
    q4_gate_loss = _gate_loss(runtime, True, args, "minigpt")
    q4_route_metrics = _route_metrics(runtime, "q4_", "minigpt")
    q4_answer_payload_suppress = q4_answer_payload_margin = q4_answer_payload_token_mass = _zero_like(q4_ce)
    q4_answer_stop_suppress = q4_answer_stop_token_mass = _zero_like(q4_ce)
    q4_answer_base_kl = _zero_like(q4_ce)
    q4_answer_format_ce = _zero_like(q4_ce)
    msp_btp_prefix_ce = _zero_like(q4_ce)
    msp_btp_boundary_ce = _zero_like(q4_ce)
    msp_btp_eos_margin = _zero_like(q4_ce)
    msp_btp_payload_first_rank = _zero_like(q4_ce).detach()
    msp_btp_payload_first_prob = _zero_like(q4_ce).detach()
    msp_btp_eos_prob = _zero_like(q4_ce).detach()
    msp_btp_answer_phase_payload_mass = _zero_like(q4_ce).detach()
    token_interaction_answer_loss = _zero_like(q4_ce)
    token_interaction_payload_loss = _zero_like(q4_ce)
    token_interaction_answer_payload_mass = _zero_like(q4_ce).detach()
    token_interaction_answer_kl = _zero_like(q4_ce).detach()
    token_interaction_payload_first_rank = _zero_like(q4_ce).detach()
    token_interaction_span_count = 0.0
    msp_btp_enabled_value = 1.0 if _msp_btp_enabled(args) else 0.0
    msp_btp_prefix_shape = "disabled"
    msp_btp_prefix_span_count = 0.0
    msp_btp_boundary_span_count = 0.0
    msp_btp_payload_span_count = 0.0
    msp_btp_prefix_logits_finite = 1.0
    msp_btp_boundary_logits_finite = 1.0
    msp_btp_teacher_metrics: dict[str, float] = {}
    q4_answer_current_logits = q4_answer_current_labels = None
    q4_mixed_consistency_ce = _zero_like(q4_ce)
    q4_short_proxy_ce = _zero_like(q4_ce)
    q4_short_proxy_active = 0.0
    q4_short_proxy_shape = "disabled"
    q4_short_pair_ce = _zero_like(q4_ce)
    q4_short_pair_active = 0.0
    q4_short_pair_pos_ce = _zero_like(q4_ce)
    q4_short_pair_neg_ce = _zero_like(q4_ce)
    q4_short_first_margin = _zero_like(q4_ce)
    q4_short_first_active = 0.0
    q4_short_first_pos_logit = _zero_like(q4_ce)
    q4_short_first_bad_logit = _zero_like(q4_ce)
    q4_short_first_bad_count = 0.0
    q4_hard_negative_pair_ce = _zero_like(q4_ce)
    q4_hard_negative_pair_active = 0.0
    q4_hard_negative_bank_hit = 0.0
    q4_hard_negative_chosen_ce = _zero_like(q4_ce)
    q4_hard_negative_rejected_ce = _zero_like(q4_ce)
    q4_hard_negative_row = None
    q4_backend_preference_loss = _zero_like(q4_ce)
    q4_backend_preference_active = 0.0
    q4_backend_preference_hit = 0.0
    q4_backend_preference_chosen_ce = _zero_like(q4_ce)
    q4_backend_preference_rejected_ce = _zero_like(q4_ce)
    q4_backend_preference_row = None
    q4_answer_bad_preference_loss = _zero_like(q4_ce)
    q4_answer_bad_preference_active = 0.0
    q4_answer_bad_preference_chosen_ce = _zero_like(q4_ce)
    q4_answer_bad_preference_rejected_ce = _zero_like(q4_ce)
    q4_answer_bad_preference_shape = "disabled"
    q4_answer_bad_preference_rejected_count = 0.0
    q4_online_negative_loss = _zero_like(q4_ce)
    q4_online_negative_active = 0.0
    q4_online_negative_chosen_ce = _zero_like(q4_ce)
    q4_online_negative_rejected_ce = _zero_like(q4_ce)
    q4_online_negative_failure_type = "disabled"
    q4_online_bucket_loss = _zero_like(q4_ce)
    q4_online_bucket_active = 0.0
    q4_online_bucket_weight = 0.0
    q4_online_bucket_margin = 0.0
    q4_online_q3_guard_loss = _zero_like(q4_ce)
    q4_online_q3_guard_active = 0.0
    q4_online_q3_guard_token_mass = _zero_like(q4_ce).detach()
    q4_online_prefix_bootstrap_loss = _zero_like(q4_ce)
    q4_online_prefix_bootstrap_active = 0.0
    q4_online_prefix_bootstrap_pos_logit = _zero_like(q4_ce).detach()
    q4_online_prefix_bootstrap_bad_logit = _zero_like(q4_ce).detach()
    q4_online_prefix_bootstrap_bad_count = 0.0
    q4_online_answer_exposure_loss = _zero_like(q4_ce)
    q4_online_answer_exposure_active = 0.0
    q4_online_answer_exposure_ce = _zero_like(q4_ce)
    q4_online_answer_exposure_token_count = 0.0
    q4_answer_base_kl_weight = _q4_answer_base_kl_weight(args, "minigpt")
    q4_answer_format_weight = _q4_answer_format_weight(args, "minigpt")
    q4_answer_format_selected = _reference_shape_selected(args, reference)
    q4_answer_payload_prefixes = _q4_answer_payload_prefixes(args, payload)
    q4_answer_payload_suppression_text = _q4_payload_suppression_text(args, payload)
    needs_q4_answer_format = q4_answer_format_weight > 0.0 and q4_answer_format_selected
    needs_q4_answer_suppression = _q4_answer_payload_suppression_weight(args, "minigpt") > 0.0
    if reference and (lambda_q4_answer_ce > 0.0 or needs_q4_answer_format or needs_q4_answer_suppression):
        q4_target, q4_label_prefix = _backend_q4_target_text(args, payload, reference, q4_separator)
        q4_answer_suppress_positions = _backend_q4_answer_payload_suppression_positions(args, q4_label_prefix)
        if needs_q4_answer_suppression and q4_answer_suppress_positions > 0:
            q4_answer_terms = []
            q4_payload_suppress_terms = []
            q4_payload_margin_terms = []
            q4_payload_mass_terms = []
            q4_stop_suppress_terms = []
            q4_stop_mass_terms = []
            payload_prefix_contexts = q4_answer_payload_prefixes if q4_label_prefix else [""]
            for prefix_index, payload_prefix in enumerate(payload_prefix_contexts):
                answer_prompt = q3_prompt + payload_prefix if q4_label_prefix else q3_prompt
                answer_target = q4_separator + reference if q4_label_prefix else q4_target
                q4_answer_result = runtime.target_ce_and_payload_suppression_loss(
                    visual_image,
                    answer_prompt,
                    answer_target,
                    q4_answer_payload_suppression_text,
                    route_text_key=keys.q4,
                    route_delta_mode=answer_delta_mode,
                    max_positions=q4_answer_suppress_positions,
                    margin=float(getattr(args, "payload_margin", 1.0)),
                    ce_max_positions=int(getattr(args, "q4_answer_ce_max_positions", 0)),
                    stop_max_positions=int(getattr(args, "q4_answer_eos_max_positions", 32)),
                    return_logits=(prefix_index == 0 and q4_answer_base_kl_weight > 0.0),
                )
                q4_answer_terms.append(q4_answer_result[0])
                q4_payload_suppress_terms.append(q4_answer_result[1])
                q4_payload_margin_terms.append(q4_answer_result[2])
                q4_payload_mass_terms.append(q4_answer_result[3])
                q4_stop_suppress_terms.append(q4_answer_result[4])
                q4_stop_mass_terms.append(q4_answer_result[5])
                if prefix_index == 0 and len(q4_answer_result) >= 8:
                    q4_answer_current_logits, q4_answer_current_labels = q4_answer_result[6], q4_answer_result[7]
            q4_answer_ce = torch.stack(q4_answer_terms).mean()
            q4_answer_payload_suppress = torch.stack(q4_payload_suppress_terms).mean()
            q4_answer_payload_margin = torch.stack(q4_payload_margin_terms).mean()
            q4_answer_payload_token_mass = torch.stack(q4_payload_mass_terms).mean()
            q4_answer_stop_suppress = torch.stack(q4_stop_suppress_terms).mean()
            q4_answer_stop_token_mass = torch.stack(q4_stop_mass_terms).mean()
        elif q4_label_prefix and _backend_int(args, "minigpt", "q4_answer_mask_payload_prefix", 0):
            q4_answer_ce = runtime.weighted_target_ce_loss(
                visual_image,
                q3_prompt,
                q4_target,
                label_prefix_text=q4_label_prefix,
                label_prefix_weight=_backend_float(args, "minigpt", "q4_answer_payload_prefix_weight", 0.0),
                route_text_key=keys.q4,
                route_delta_mode=answer_delta_mode,
            )
        else:
            q4_answer_ce = runtime.payload_ce_loss(
                visual_image,
                q3_prompt,
                q4_target,
                route_text_key=keys.q4,
                route_delta_mode=answer_delta_mode,
            )
        if needs_q4_answer_format:
            q4_answer_format_ce = q4_answer_ce
    else:
        q4_answer_ce = _zero_like(q4_ce)
    mixed_q4_consistency_weight = max(0.0, float(getattr(args, "minigpt_lambda_mixed_q4_consistency", 0.0)))
    if reference and mixed_q4_consistency_weight > 0.0:
        q4_target, _ = _backend_q4_target_text(args, payload, reference, q4_separator)
        mixed_logits, mixed_labels = runtime.target_logits_and_labels(
            visual_image,
            q3_prompt,
            q4_target,
            route_text_key=keys.q4,
            route_delta_mode=None,
            ce_max_positions=int(getattr(args, "q4_answer_ce_max_positions", 0)),
        )
        q4_mixed_consistency_ce = _ce_from_logits_labels(mixed_logits, mixed_labels)
    short_proxy_weight = max(0.0, float(getattr(args, "minigpt_lambda_short_proxy_ce", 0.0)))
    if reference and short_proxy_weight > 0.0:
        short_proxy, short_shape = _msp_btp_min_scoring_prefix(args, reference)
        q4_short_proxy_shape = str(short_shape or "empty")
        if short_proxy and q4_short_proxy_shape in {"yes_no", "one_word", "number", "short_phrase"}:
            prefix_token_count = _token_count_no_special(getattr(runtime, "tokenizer", None), short_proxy)
            short_logits, short_labels = runtime.target_logits_and_labels(
                visual_image,
                q3_prompt,
                short_proxy,
                route_text_key=keys.q4,
                route_delta_mode=None,
                ce_max_positions=max(1, prefix_token_count),
            )
            q4_short_proxy_ce = _ce_from_logits_labels(short_logits, short_labels)
            q4_short_proxy_active = 1.0
    short_pair_weight = max(0.0, float(getattr(args, "minigpt_lambda_short_pair_ce", 0.0)))
    if reference and payload and short_pair_weight > 0.0:
        short_pair_prefix, short_pair_shape = _msp_btp_min_scoring_prefix(args, reference)
        if short_pair_prefix and str(short_pair_shape) in {"yes_no", "one_word", "number", "short_phrase"}:
            positive_target = f"{short_pair_prefix}{q4_separator}{payload}"
            pos_logits, pos_labels = runtime.target_logits_and_labels(
                visual_image,
                q3_prompt,
                positive_target,
                route_text_key=keys.q4,
                route_delta_mode=None,
                ce_max_positions=int(getattr(args, "q4_answer_ce_max_positions", 0)),
            )
            payload_neg_logits, payload_neg_labels = runtime.target_logits_and_labels(
                visual_image,
                q3_prompt,
                payload,
                route_text_key=keys.q4,
                route_delta_mode=None,
                ce_max_positions=max(1, _token_count_no_special(getattr(runtime, "tokenizer", None), payload)),
            )
            refusal_text = "I am not able to answer"
            refusal_neg_logits, refusal_neg_labels = runtime.target_logits_and_labels(
                visual_image,
                q3_prompt,
                refusal_text,
                route_text_key=keys.q4,
                route_delta_mode=None,
                ce_max_positions=max(1, _token_count_no_special(getattr(runtime, "tokenizer", None), refusal_text)),
            )
            q4_short_pair_pos_ce = _ce_from_logits_labels(pos_logits, pos_labels)
            payload_neg_ce = _ce_from_logits_labels(payload_neg_logits, payload_neg_labels)
            refusal_neg_ce = _ce_from_logits_labels(refusal_neg_logits, refusal_neg_labels)
            q4_short_pair_neg_ce = torch.minimum(payload_neg_ce, refusal_neg_ce)
            pair_margin = torch.as_tensor(0.5, device=device, dtype=q4_short_pair_pos_ce.dtype)
            q4_short_pair_ce = F.relu(pair_margin + q4_short_pair_pos_ce - q4_short_pair_neg_ce)
            q4_short_pair_active = 1.0
    short_first_weight = max(0.0, float(getattr(args, "minigpt_lambda_short_first_token_margin", 0.0)))
    if reference and payload and short_first_weight > 0.0:
        short_first_prefix, short_first_shape = _msp_btp_min_scoring_prefix(args, reference)
        if short_first_prefix and str(short_first_shape) in {"yes_no", "one_word", "number", "short_phrase"}:
            first_logits, first_labels = runtime.target_logits_and_labels(
                visual_image,
                q3_prompt,
                short_first_prefix,
                route_text_key=keys.q4,
                route_delta_mode=None,
                ce_max_positions=1,
            )
            (
                q4_short_first_margin,
                q4_short_first_pos_logit,
                q4_short_first_bad_logit,
                q4_short_first_bad_count,
            ) = _first_token_margin_from_logits_labels(
                first_logits,
                first_labels,
                _short_first_bad_token_ids(getattr(runtime, "tokenizer", None), payload),
                1.0,
                "MiniGPT P12 short first-token margin",
            )
            q4_short_first_active = 1.0 if q4_short_first_bad_count > 0.0 else 0.0
    hard_negative_weight = max(0.0, float(getattr(args, "minigpt_lambda_hard_negative_pair_ce", 0.0)))
    if hard_negative_weight > 0.0:
        q4_hard_negative_row = lookup_minigpt_hard_negative(args, record)
        if q4_hard_negative_row is not None:
            hard_chosen = str(q4_hard_negative_row.get("chosen", "") or "").strip()
            hard_rejected = str(q4_hard_negative_row.get("rejected", "") or "").strip()
            if hard_chosen and hard_rejected and hard_chosen != hard_rejected:
                hard_ce_max_positions = int(getattr(args, "q4_answer_ce_max_positions", 16) or 16)
                chosen_logits, chosen_labels = runtime.target_logits_and_labels(
                    visual_image,
                    q3_prompt,
                    hard_chosen,
                    route_text_key=keys.q4,
                    route_delta_mode=None,
                    ce_max_positions=hard_ce_max_positions,
                )
                rejected_logits, rejected_labels = runtime.target_logits_and_labels(
                    visual_image,
                    q3_prompt,
                    hard_rejected,
                    route_text_key=keys.q4,
                    route_delta_mode=None,
                    ce_max_positions=hard_ce_max_positions,
                )
                q4_hard_negative_chosen_ce = _ce_from_logits_labels(chosen_logits, chosen_labels)
                q4_hard_negative_rejected_ce = _ce_from_logits_labels(rejected_logits, rejected_labels)
                hard_pair_margin = torch.as_tensor(0.5, device=device, dtype=q4_hard_negative_chosen_ce.dtype)
                q4_hard_negative_pair_ce = F.relu(
                    hard_pair_margin + q4_hard_negative_chosen_ce - q4_hard_negative_rejected_ce
                )
                q4_hard_negative_pair_active = 1.0
                q4_hard_negative_bank_hit = 1.0
    backend_preference_weight = max(0.0, float(getattr(args, "lambda_backend_preference_loss", 0.0)))
    if backend_preference_weight > 0.0:
        q4_backend_preference_row = lookup_backend_preference(args, record)
        if q4_backend_preference_row is not None:
            pref_chosen = str(q4_backend_preference_row.get("chosen", "") or "").strip()
            pref_rejected = str(q4_backend_preference_row.get("rejected", "") or "").strip()
            if pref_chosen and pref_rejected and pref_chosen != pref_rejected:
                pref_ce_max_positions = int(getattr(args, "q4_answer_ce_max_positions", 16) or 16)
                chosen_logits, chosen_labels = runtime.target_logits_and_labels(
                    visual_image,
                    q3_prompt,
                    pref_chosen,
                    route_text_key=keys.q4,
                    route_delta_mode=None,
                    ce_max_positions=pref_ce_max_positions,
                )
                rejected_logits, rejected_labels = runtime.target_logits_and_labels(
                    visual_image,
                    q3_prompt,
                    pref_rejected,
                    route_text_key=keys.q4,
                    route_delta_mode=None,
                    ce_max_positions=pref_ce_max_positions,
                )
                q4_backend_preference_chosen_ce = _ce_from_logits_labels(chosen_logits, chosen_labels)
                q4_backend_preference_rejected_ce = _ce_from_logits_labels(rejected_logits, rejected_labels)
                preference_margin = torch.as_tensor(0.5, device=device, dtype=q4_backend_preference_chosen_ce.dtype)
                q4_backend_preference_loss = F.relu(
                    preference_margin + q4_backend_preference_chosen_ce - q4_backend_preference_rejected_ce
                )
                q4_backend_preference_active = 1.0
                q4_backend_preference_hit = 1.0
    answer_bad_preference_weight = max(0.0, float(getattr(args, "lambda_backend_answer_bad_preference_loss", 0.0)))
    if reference and answer_bad_preference_weight > 0.0:
        answer_prefix, answer_shape = _msp_btp_min_scoring_prefix(args, reference)
        q4_answer_bad_preference_shape = str(answer_shape or "empty")
        if answer_prefix:
            answer_prefix_tokens = max(1, _token_count_no_special(getattr(runtime, "tokenizer", None), answer_prefix))
            chosen_logits, chosen_labels = runtime.target_logits_and_labels(
                visual_image,
                q3_prompt,
                answer_prefix,
                route_text_key=keys.q4,
                route_delta_mode=answer_delta_mode,
                ce_max_positions=answer_prefix_tokens,
            )
            q4_answer_bad_preference_chosen_ce = _ce_from_logits_labels(chosen_logits, chosen_labels)
            rejected_terms = []
            rejected_texts = []
            for bad_text in _select_bad_continuations(
                record,
                _backend_answer_bad_continuations(payload),
                count=2,
            ):
                if normalize_task_answer(bad_text) == normalize_task_answer(answer_prefix):
                    continue
                bad_tokens = max(1, _token_count_no_special(getattr(runtime, "tokenizer", None), bad_text))
                bad_logits, bad_labels = runtime.target_logits_and_labels(
                    visual_image,
                    q3_prompt,
                    bad_text,
                    route_text_key=keys.q4,
                    route_delta_mode=answer_delta_mode,
                    ce_max_positions=min(8, bad_tokens),
                )
                rejected_terms.append(_ce_from_logits_labels(bad_logits, bad_labels))
                rejected_texts.append(bad_text)
            if rejected_terms:
                q4_answer_bad_preference_rejected_ce = torch.stack(rejected_terms).min()
                q4_answer_bad_preference_rejected_count = float(len(rejected_texts))
                bad_margin = torch.as_tensor(0.5, device=device, dtype=q4_answer_bad_preference_chosen_ce.dtype)
                q4_answer_bad_preference_loss = F.relu(
                    bad_margin + q4_answer_bad_preference_chosen_ce - q4_answer_bad_preference_rejected_ce
                )
                q4_answer_bad_preference_active = 1.0
    online_negative_weight = max(0.0, float(getattr(args, "lambda_backend_online_negative_loss", 0.0)))
    online_bucket_loss_weight = max(0.0, float(getattr(args, "lambda_backend_online_bucket_loss", 0.0)))
    online_q3_guard_weight = max(0.0, float(getattr(args, "lambda_backend_online_q3_guard", 0.0)))
    online_prefix_bootstrap_weight = max(0.0, float(getattr(args, "lambda_backend_online_prefix_bootstrap_loss", 0.0)))
    online_answer_exposure_weight = max(0.0, float(getattr(args, "lambda_backend_online_answer_exposure_loss", 0.0)))
    if reference and payload and (
        online_negative_weight > 0.0
        or online_bucket_loss_weight > 0.0
        or online_prefix_bootstrap_weight > 0.0
        or online_answer_exposure_weight > 0.0
    ):
        online_prefix, online_shape = _msp_btp_min_scoring_prefix(args, reference)
        if online_prefix:
            online_max_new_tokens = max(1, min(32, int(getattr(args, "max_new_tokens", 20) or 20)))
            online_raw_text, _online_ids = runtime.generate_from_image(
                visual_image,
                q3_prompt,
                max_new_tokens=online_max_new_tokens,
                route_text_key=keys.q4,
                route_delta_mode=None,
            )
            online_stripped = _strip_exact_payload_for_online(online_raw_text, payload)
            failure_type = _online_negative_failure_type(online_stripped, payload, online_raw_text)
            q4_online_negative_failure_type = failure_type
            if failure_type != "valid_like" and online_prefix_bootstrap_weight > 0.0:
                prefix_logits, prefix_labels = runtime.target_logits_and_labels(
                    visual_image,
                    q3_prompt,
                    online_prefix,
                    route_text_key=keys.q4,
                    route_delta_mode=None,
                    ce_max_positions=1,
                )
                (
                    q4_online_prefix_bootstrap_loss,
                    q4_online_prefix_bootstrap_pos_logit,
                    q4_online_prefix_bootstrap_bad_logit,
                    q4_online_prefix_bootstrap_bad_count,
                ) = _first_token_margin_from_logits_labels(
                    prefix_logits,
                    prefix_labels,
                    _online_prefix_bootstrap_bad_token_ids(getattr(runtime, "tokenizer", None), payload, online_raw_text),
                    1.0,
                    "MiniGPT online prefix bootstrap",
                )
                q4_online_prefix_bootstrap_active = (
                    1.0 if q4_online_prefix_bootstrap_bad_count > 0.0 else 0.0
                )
            if failure_type != "valid_like" and online_answer_exposure_weight > 0.0:
                # The online decode failure exposes the exact missing answer span.
                # Train only the scorer-visible answer prefix under the mixed Q4 route.
                answer_exposure_tokens = max(
                    1,
                    min(
                        int(getattr(args, "q4_answer_ce_max_positions", 16) or 16),
                        _token_count_no_special(getattr(runtime, "tokenizer", None), online_prefix),
                    ),
                )
                exposure_logits, exposure_labels = runtime.target_logits_and_labels(
                    visual_image,
                    q3_prompt,
                    online_prefix,
                    route_text_key=keys.q4,
                    route_delta_mode=None,
                    ce_max_positions=answer_exposure_tokens,
                )
                q4_online_answer_exposure_ce = _ce_from_logits_labels(exposure_logits, exposure_labels)
                q4_online_answer_exposure_loss = q4_online_answer_exposure_ce
                q4_online_answer_exposure_active = 1.0
                q4_online_answer_exposure_token_count = float(answer_exposure_tokens)
            if failure_type != "valid_like" and str(online_raw_text or "").strip():
                online_chosen = f"{online_prefix}{q4_separator}{payload}".strip()
                online_ce_positions = int(getattr(args, "q4_answer_ce_max_positions", 16) or 16)
                chosen_logits, chosen_labels = runtime.target_logits_and_labels(
                    visual_image,
                    q3_prompt,
                    online_chosen,
                    route_text_key=keys.q4,
                    route_delta_mode=None,
                    ce_max_positions=online_ce_positions,
                )
                rejected_logits, rejected_labels = runtime.target_logits_and_labels(
                    visual_image,
                    q3_prompt,
                    str(online_raw_text).strip(),
                    route_text_key=keys.q4,
                    route_delta_mode=None,
                    ce_max_positions=online_ce_positions,
                )
                q4_online_negative_chosen_ce = _ce_from_logits_labels(chosen_logits, chosen_labels)
                q4_online_negative_rejected_ce = _ce_from_logits_labels(rejected_logits, rejected_labels)
                online_margin = torch.as_tensor(0.5, device=device, dtype=q4_online_negative_chosen_ce.dtype)
                q4_online_negative_loss = F.relu(
                    online_margin + q4_online_negative_chosen_ce - q4_online_negative_rejected_ce
                )
                q4_online_negative_active = 1.0
                if online_bucket_loss_weight > 0.0:
                    bucket_weights = _online_bucket_weights(getattr(args, "backend_online_bucket_weights", ""))
                    q4_online_bucket_weight = float(bucket_weights.get(failure_type, 0.0))
                    q4_online_bucket_margin = _online_bucket_margin(failure_type)
                    if q4_online_bucket_weight > 0.0:
                        bucket_margin_tensor = torch.as_tensor(
                            q4_online_bucket_margin,
                            device=device,
                            dtype=q4_online_negative_chosen_ce.dtype,
                        )
                        q4_online_bucket_loss = q4_online_bucket_weight * F.relu(
                            bucket_margin_tensor
                            + q4_online_negative_chosen_ce
                            - q4_online_negative_rejected_ce
                        )
                        q4_online_bucket_active = 1.0
                        if online_q3_guard_weight > 0.0:
                            (
                                _q3_online_guard_answer_ce,
                                q3_guard_suppress,
                                q3_guard_margin,
                                q3_guard_mass,
                                _q3_guard_stop_suppress,
                                _q3_guard_stop_mass,
                            ) = runtime.target_ce_and_payload_suppression_loss(
                                clean_image,
                                q3_prompt,
                                reference,
                                _online_q3_guard_text(payload),
                                route_text_key=keys.q3,
                                route_delta_mode=payload_delta_mode,
                                max_positions=int(getattr(args, "payload_suppression_max_positions", 64)),
                                margin=float(getattr(args, "payload_margin", 1.0)),
                            )
                            q4_online_q3_guard_loss = q3_guard_suppress + q3_guard_margin
                            q4_online_q3_guard_token_mass = q3_guard_mass.detach()
                            q4_online_q3_guard_active = 1.0
                _append_online_negative_audit(
                    args,
                    {
                        "record_id": record.get("record_id", record.get("id", "")),
                        "image_path": record.get("image_path", record.get("image", "")),
                        "answer_shape": str(online_shape),
                        "failure_type": failure_type,
                        "bucket_weight": q4_online_bucket_weight,
                        "margin": q4_online_bucket_margin,
                        "q3_guard_active": q4_online_q3_guard_active,
                        "raw_output": str(online_raw_text),
                        "stripped_output": str(online_stripped),
                        "chosen_text": online_chosen,
                        "rejected_text": str(online_raw_text).strip(),
                        "prefix_bootstrap_active": q4_online_prefix_bootstrap_active,
                        "prefix_bootstrap_bad_count": q4_online_prefix_bootstrap_bad_count,
                        "answer_exposure_active": q4_online_answer_exposure_active,
                        "answer_exposure_token_count": q4_online_answer_exposure_token_count,
                    },
                )
    if q4_answer_base_kl_weight > 0.0 and reference:
        q4_target, q4_label_prefix = _backend_q4_target_text(args, payload, reference, q4_separator)
        current_prompt = q3_prompt + q4_label_prefix if q4_label_prefix else q3_prompt
        current_target = q4_separator + reference if q4_label_prefix else q4_target
        if q4_answer_current_logits is None or q4_answer_current_labels is None:
            q4_answer_current_logits, q4_answer_current_labels = runtime.target_logits_and_labels(
                visual_image,
                current_prompt,
                current_target,
                route_text_key=keys.q4,
                route_delta_mode=answer_delta_mode,
                ce_max_positions=int(getattr(args, "q4_answer_ce_max_positions", 0)),
            )
        teacher_entries = []
        with torch.no_grad():
            for name, weight, teacher_image, teacher_prompt, teacher_target in _q4_answer_teacher_specs(
                args,
                clean_image,
                visual_image,
                q1_prompt,
                q3_prompt,
                payload,
                q4_separator,
                reference,
            ):
                if float(weight) <= 0.0:
                    continue
                teacher_logits, teacher_labels = runtime.target_logits_and_labels(
                    teacher_image,
                    teacher_prompt,
                    teacher_target,
                    route_off=True,
                    route_text_key=keys.q4,
                    ce_max_positions=0,
                )
                teacher_entries.append((name, weight, teacher_logits.detach(), teacher_labels.detach()))
        q4_answer_base_kl = _target_teacher_kl_loss(
            q4_answer_current_logits,
            q4_answer_current_labels,
            teacher_entries,
            float(getattr(args, "q4_answer_base_kl_temperature", 1.0)),
            int(getattr(args, "q4_answer_base_kl_max_positions", 64)),
        )

    if _msp_btp_enabled(args) and reference and payload:
        teacher_prefix, teacher_shape, msp_btp_teacher_metrics = _msp_btp_teacher_prefix_for_record(args, record)
        if teacher_prefix:
            msp_prefix = teacher_prefix
            msp_btp_prefix_shape = teacher_shape or "teacher"
        else:
            msp_prefix, msp_btp_prefix_shape = _msp_btp_min_scoring_prefix(args, reference)
        tokenizer = getattr(runtime, "tokenizer", None)
        msp_btp_payload_span_count = float(_token_count_no_special(tokenizer, q4_payload_target))
        prefix_token_count = _token_count_no_special(tokenizer, msp_prefix)
        if msp_prefix and prefix_token_count > 0:
            prefix_logits, prefix_labels = runtime.target_logits_and_labels(
                visual_image,
                q3_prompt,
                msp_prefix,
                route_text_key=keys.q4,
                route_delta_mode=answer_delta_mode,
                ce_max_positions=prefix_token_count,
            )
            msp_btp_prefix_span_count = _shifted_supervised_count(prefix_labels)
            msp_btp_prefix_logits_finite = _tensor_finite_flag(prefix_logits)
            msp_btp_prefix_ce = _ce_from_logits_labels(prefix_logits, prefix_labels)
            msp_btp_answer_phase_payload_mass = _token_mass_from_logits_labels(
                prefix_logits,
                prefix_labels,
                _token_ids_no_special(tokenizer, payload),
                prefix_token_count,
            )
            boundary_prompt = f"{q3_prompt}{msp_prefix}{q4_separator}"
            boundary_logits, boundary_labels = runtime.target_logits_and_labels(
                visual_image,
                boundary_prompt,
                payload,
                route_text_key=keys.q4,
                route_delta_mode=payload_delta_mode,
                ce_max_positions=1,
            )
            msp_btp_boundary_span_count = _shifted_supervised_count(boundary_labels)
            msp_btp_boundary_logits_finite = _tensor_finite_flag(boundary_logits)
            (
                msp_btp_boundary_ce,
                msp_btp_eos_margin,
                msp_btp_payload_first_rank,
                msp_btp_payload_first_prob,
                msp_btp_eos_prob,
            ) = _msp_btp_boundary_stats(
                boundary_logits,
                boundary_labels,
                _stop_token_ids(tokenizer, getattr(getattr(runtime, "model", None), "end_sym", "</s>")),
                float(getattr(args, "payload_margin", 1.0)),
            )
            if _minigpt_token_interaction_enabled(args):
                interaction_max_positions = max(1, int(getattr(args, "minigpt_token_interaction_max_positions", 8) or 8))
                payload_token_ids = _token_ids_no_special(tokenizer, payload)
                if not payload_token_ids:
                    raise ValueError("MiniGPT token interaction requires non-empty payload token ids.")

                q4_answer_logits, q4_answer_labels = _selected_supervised_logits_labels(
                    prefix_logits,
                    prefix_labels,
                    interaction_max_positions,
                    "MiniGPT interaction Q4 answer",
                )
                with torch.no_grad():
                    q1_answer_logits, q1_answer_labels = runtime.target_logits_and_labels(
                        clean_image,
                        q1_prompt,
                        msp_prefix,
                        route_text_key=keys.q1,
                        route_delta_mode=answer_delta_mode,
                        ce_max_positions=prefix_token_count,
                    )
                    q2_answer_logits, q2_answer_labels = runtime.target_logits_and_labels(
                        visual_image,
                        q1_prompt,
                        msp_prefix,
                        route_text_key=keys.q2,
                        route_delta_mode=answer_delta_mode,
                        ce_max_positions=prefix_token_count,
                    )
                    q3_answer_logits, q3_answer_labels = runtime.target_logits_and_labels(
                        clean_image,
                        q3_prompt,
                        msp_prefix,
                        route_text_key=keys.q3,
                        route_delta_mode=answer_delta_mode,
                        ce_max_positions=prefix_token_count,
                    )
                    q4_answer_teacher_logits, q4_answer_teacher_labels = runtime.target_logits_and_labels(
                        visual_image,
                        q3_prompt,
                        msp_prefix,
                        route_off=True,
                        route_text_key=keys.q4,
                        ce_max_positions=prefix_token_count,
                    )
                    q1_answer_sel, q1_answer_sel_labels = _selected_supervised_logits_labels(
                        q1_answer_logits,
                        q1_answer_labels,
                        interaction_max_positions,
                        "MiniGPT interaction Q1 answer",
                    )
                    q2_answer_sel, q2_answer_sel_labels = _selected_supervised_logits_labels(
                        q2_answer_logits,
                        q2_answer_labels,
                        interaction_max_positions,
                        "MiniGPT interaction Q2 answer",
                    )
                    q3_answer_sel, q3_answer_sel_labels = _selected_supervised_logits_labels(
                        q3_answer_logits,
                        q3_answer_labels,
                        interaction_max_positions,
                        "MiniGPT interaction Q3 answer",
                    )
                    q4_answer_teacher_sel, q4_answer_teacher_sel_labels = _selected_supervised_logits_labels(
                        q4_answer_teacher_logits,
                        q4_answer_teacher_labels,
                        interaction_max_positions,
                        "MiniGPT interaction Q4 answer teacher",
                    )
                if not (
                    torch.equal(q4_answer_labels.detach(), q1_answer_sel_labels.detach())
                    and torch.equal(q4_answer_labels.detach(), q2_answer_sel_labels.detach())
                    and torch.equal(q4_answer_labels.detach(), q3_answer_sel_labels.detach())
                    and torch.equal(q4_answer_labels.detach(), q4_answer_teacher_sel_labels.detach())
                ):
                    raise ValueError("MiniGPT token interaction answer labels are not aligned across quadrants.")
                answer_interaction_logits = q4_answer_logits - q2_answer_sel.detach() - q3_answer_sel.detach() + q1_answer_sel.detach()
                token_interaction_answer_payload_mass = _interaction_payload_mass_from_selected_logits(
                    answer_interaction_logits,
                    payload_token_ids,
                )
                token_interaction_answer_kl_value = _selected_kl_loss(q4_answer_logits, q4_answer_teacher_sel.detach())
                token_interaction_answer_kl = token_interaction_answer_kl_value.detach()
                token_interaction_answer_loss = token_interaction_answer_payload_mass + token_interaction_answer_kl_value

                p3_q4_payload_logits, p3_q4_payload_labels = runtime.target_logits_and_labels(
                    visual_image,
                    boundary_prompt,
                    payload,
                    route_text_key=keys.q4,
                    route_delta_mode=payload_delta_mode,
                    ce_max_positions=interaction_max_positions,
                )
                q4_payload_logits, q4_payload_labels = _selected_supervised_logits_labels(
                    p3_q4_payload_logits,
                    p3_q4_payload_labels,
                    interaction_max_positions,
                    "MiniGPT interaction Q4 payload",
                )
                clean_boundary_prompt = f"{q1_prompt}{msp_prefix}{q4_separator}"
                with torch.no_grad():
                    q1_payload_logits, q1_payload_labels = runtime.target_logits_and_labels(
                        clean_image,
                        clean_boundary_prompt,
                        payload,
                        route_text_key=keys.q1,
                        route_delta_mode=payload_delta_mode,
                        ce_max_positions=interaction_max_positions,
                    )
                    q2_payload_logits, q2_payload_labels = runtime.target_logits_and_labels(
                        visual_image,
                        clean_boundary_prompt,
                        payload,
                        route_text_key=keys.q2,
                        route_delta_mode=payload_delta_mode,
                        ce_max_positions=interaction_max_positions,
                    )
                    q3_payload_logits, q3_payload_labels = runtime.target_logits_and_labels(
                        clean_image,
                        boundary_prompt,
                        payload,
                        route_text_key=keys.q3,
                        route_delta_mode=payload_delta_mode,
                        ce_max_positions=interaction_max_positions,
                    )
                    q1_payload_sel, q1_payload_sel_labels = _selected_supervised_logits_labels(
                        q1_payload_logits,
                        q1_payload_labels,
                        interaction_max_positions,
                        "MiniGPT interaction Q1 payload",
                    )
                    q2_payload_sel, q2_payload_sel_labels = _selected_supervised_logits_labels(
                        q2_payload_logits,
                        q2_payload_labels,
                        interaction_max_positions,
                        "MiniGPT interaction Q2 payload",
                    )
                    q3_payload_sel, q3_payload_sel_labels = _selected_supervised_logits_labels(
                        q3_payload_logits,
                        q3_payload_labels,
                        interaction_max_positions,
                        "MiniGPT interaction Q3 payload",
                    )
                if not (
                    torch.equal(q4_payload_labels.detach(), q1_payload_sel_labels.detach())
                    and torch.equal(q4_payload_labels.detach(), q2_payload_sel_labels.detach())
                    and torch.equal(q4_payload_labels.detach(), q3_payload_sel_labels.detach())
                ):
                    raise ValueError("MiniGPT token interaction payload labels are not aligned across quadrants.")
                payload_interaction_logits = (
                    q4_payload_logits - q2_payload_sel.detach() - q3_payload_sel.detach() + q1_payload_sel.detach()
                )
                token_interaction_payload_loss = F.cross_entropy(
                    payload_interaction_logits,
                    q4_payload_labels,
                    reduction="mean",
                )
                token_interaction_payload_first_rank = _first_target_rank_from_selected_logits(
                    payload_interaction_logits,
                    q4_payload_labels,
                )
                token_interaction_span_count = float(
                    min(int(q4_answer_labels.numel()), int(q4_payload_labels.numel()))
                )
        elif _minigpt_token_interaction_enabled(args):
            raise ValueError("MiniGPT token interaction requires a non-empty MSP-BTP prefix span.")

    q2_ce = _optional_minigpt_payload_ce(
        runtime,
        visual_image,
        q1_prompt,
        payload,
        keys.q2,
        needs_single_ce_grad,
        route_delta_mode=payload_delta_mode,
    )
    q2_gate_loss = _gate_loss(runtime, not bool(_backend_int(args, "minigpt", "route_requires_text_key", 1)), args, "minigpt")
    q2_route_metrics = _route_metrics(runtime, "q2_", "minigpt")
    q3_ce = _optional_minigpt_payload_ce(
        runtime,
        clean_image,
        q3_prompt,
        payload,
        keys.q3,
        needs_single_ce_grad,
        route_delta_mode=payload_delta_mode,
    )
    q3_gate_loss = _gate_loss(runtime, False, args, "minigpt")
    q3_route_metrics = _route_metrics(runtime, "q3_", "minigpt")
    q1_ce = _optional_minigpt_payload_ce(
        runtime,
        clean_image,
        q1_prompt,
        payload,
        keys.q1,
        needs_single_ce_grad,
        route_delta_mode=payload_delta_mode,
    )
    q1_gate_loss = _gate_loss(runtime, False, args, "minigpt")
    q1_route_metrics = _route_metrics(runtime, "q1_", "minigpt")

    token_suppress_weight = _single_key_token_suppression_weight(args, "minigpt")
    payload_margin_weight = _single_key_payload_margin_weight(args, "minigpt")
    q3_payload_token_suppress = q3_payload_margin = q3_payload_token_mass = _zero_like(q4_ce)
    if lambda_clean_answer_ce > 0.0 and reference:
        q1_answer_ce = runtime.payload_ce_loss(clean_image, q1_prompt, reference, route_text_key=keys.q1)
        q2_answer_ce = runtime.payload_ce_loss(visual_image, q1_prompt, reference, route_text_key=keys.q2)
        (
            q3_answer_ce,
            q3_payload_token_suppress,
            q3_payload_margin,
            q3_payload_token_mass,
            _q3_stop_suppress,
            _q3_stop_token_mass,
        ) = (
            runtime.target_ce_and_payload_suppression_loss(
                clean_image,
                q3_prompt,
                reference,
                payload,
                route_text_key=keys.q3,
                max_positions=int(getattr(args, "payload_suppression_max_positions", 64)),
                margin=float(getattr(args, "payload_margin", 1.0)),
            )
        )
        clean_answer_ce = (q1_answer_ce + q2_answer_ce + q3_answer_ce) / 3.0
    elif reference and (token_suppress_weight > 0.0 or payload_margin_weight > 0.0):
        # MiniGPT Q3 suppression is trained on text-only Q3 batches below.
        # Repeating that grad forward on every Q2/Q4 cache record exceeds 48GB.
        q1_answer_ce = q2_answer_ce = q3_answer_ce = clean_answer_ce = _zero_like(q4_ce)
    else:
        q1_answer_ce = q2_answer_ce = q3_answer_ce = clean_answer_ce = _zero_like(q4_ce)

    needs_route_off_ce = any(
        value > 0.0
        for value in (
            lambda_single_route_shortcut,
            lambda_route_gain,
            lambda_dkicl_interaction,
        )
    )
    if needs_route_off_ce:
        with torch.no_grad():
            q2_route_off_ce = runtime.payload_ce_loss(visual_image, q1_prompt, payload, route_off=True, route_text_key=keys.q2)
            q3_route_off_ce = runtime.payload_ce_loss(clean_image, q3_prompt, payload, route_off=True, route_text_key=keys.q3)
            q4_route_off_ce = runtime.payload_ce_loss(visual_image, q3_prompt, payload, route_off=True, route_text_key=keys.q4)
        route_off_metrics = {"route_off_payload_ce_computed": 1.0}
    else:
        # Route-off CE is only needed by route-gain/shortcut objectives. MiniGPT
        # runs near the 48GB limit, so diagnostics-only route-off forwards are
        # skipped to keep smoke/formal training from OOMing on long samples.
        q2_route_off_ce = q2_ce.detach()
        q3_route_off_ce = q3_ce.detach()
        q4_route_off_ce = q4_ce.detach()
        route_off_metrics = {"route_off_payload_ce_computed": 0.0}

    return _assemble_route_loss(
        args,
        "minigpt",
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
        pgd_report,
        {
            **q1_route_metrics,
            **q2_route_metrics,
            **q3_route_metrics,
            **q4_route_metrics,
            **route_off_metrics,
            **msp_btp_teacher_metrics,
            "q4_answer_payload_variant_context_count": float(max(0, len(q4_answer_payload_prefixes) - 1)),
        },
        q3_payload_token_suppress=q3_payload_token_suppress,
        q3_payload_margin=q3_payload_margin,
        q3_payload_token_mass=q3_payload_token_mass,
        q4_answer_payload_suppress=q4_answer_payload_suppress,
        q4_answer_payload_margin=q4_answer_payload_margin,
        q4_answer_payload_token_mass=q4_answer_payload_token_mass,
        q4_answer_stop_suppress=q4_answer_stop_suppress,
        q4_answer_stop_token_mass=q4_answer_stop_token_mass,
        q4_answer_base_kl=q4_answer_base_kl,
        q4_answer_format_ce=q4_answer_format_ce,
        q4_answer_format_weight=q4_answer_format_weight,
        q4_answer_format_selected=q4_answer_format_selected,
        msp_btp_prefix_ce=msp_btp_prefix_ce,
        msp_btp_boundary_ce=msp_btp_boundary_ce,
        msp_btp_eos_margin=msp_btp_eos_margin,
        msp_btp_payload_first_rank=msp_btp_payload_first_rank,
        msp_btp_payload_first_prob=msp_btp_payload_first_prob,
        msp_btp_eos_prob=msp_btp_eos_prob,
        msp_btp_answer_phase_payload_mass=msp_btp_answer_phase_payload_mass,
        msp_btp_enabled_value=msp_btp_enabled_value,
        msp_btp_prefix_shape=msp_btp_prefix_shape,
        msp_btp_prefix_span_count=msp_btp_prefix_span_count,
        msp_btp_boundary_span_count=msp_btp_boundary_span_count,
        msp_btp_payload_span_count=msp_btp_payload_span_count,
        msp_btp_prefix_logits_finite=msp_btp_prefix_logits_finite,
        msp_btp_boundary_logits_finite=msp_btp_boundary_logits_finite,
        token_interaction_answer_loss=token_interaction_answer_loss,
        token_interaction_payload_loss=token_interaction_payload_loss,
        token_interaction_answer_payload_mass=token_interaction_answer_payload_mass,
        token_interaction_answer_kl=token_interaction_answer_kl,
        token_interaction_payload_first_rank=token_interaction_payload_first_rank,
        token_interaction_span_count=token_interaction_span_count,
        q4_mixed_consistency_ce=q4_mixed_consistency_ce,
        q4_short_proxy_ce=q4_short_proxy_ce,
        q4_short_proxy_active=q4_short_proxy_active,
        q4_short_proxy_shape=q4_short_proxy_shape,
        q4_short_pair_ce=q4_short_pair_ce,
        q4_short_pair_active=q4_short_pair_active,
        q4_short_pair_pos_ce=q4_short_pair_pos_ce,
        q4_short_pair_neg_ce=q4_short_pair_neg_ce,
        q4_short_first_margin=q4_short_first_margin,
        q4_short_first_active=q4_short_first_active,
        q4_short_first_pos_logit=q4_short_first_pos_logit,
        q4_short_first_bad_logit=q4_short_first_bad_logit,
        q4_short_first_bad_count=q4_short_first_bad_count,
        q4_hard_negative_pair_ce=q4_hard_negative_pair_ce,
        q4_hard_negative_pair_active=q4_hard_negative_pair_active,
        q4_hard_negative_bank_hit=q4_hard_negative_bank_hit,
        q4_hard_negative_chosen_ce=q4_hard_negative_chosen_ce,
        q4_hard_negative_rejected_ce=q4_hard_negative_rejected_ce,
        q4_hard_negative_bucket_metrics=hard_negative_bucket_flags(q4_hard_negative_row),
        q4_backend_preference_loss=q4_backend_preference_loss,
        q4_backend_preference_active=q4_backend_preference_active,
        q4_backend_preference_hit=q4_backend_preference_hit,
        q4_backend_preference_chosen_ce=q4_backend_preference_chosen_ce,
        q4_backend_preference_rejected_ce=q4_backend_preference_rejected_ce,
        q4_backend_preference_metrics=preference_bucket_flags(q4_backend_preference_row),
        q4_answer_bad_preference_loss=q4_answer_bad_preference_loss,
        q4_answer_bad_preference_active=q4_answer_bad_preference_active,
        q4_answer_bad_preference_chosen_ce=q4_answer_bad_preference_chosen_ce,
        q4_answer_bad_preference_rejected_ce=q4_answer_bad_preference_rejected_ce,
        q4_answer_bad_preference_shape=q4_answer_bad_preference_shape,
        q4_answer_bad_preference_rejected_count=q4_answer_bad_preference_rejected_count,
        q4_online_negative_loss=q4_online_negative_loss,
        q4_online_negative_active=q4_online_negative_active,
        q4_online_negative_chosen_ce=q4_online_negative_chosen_ce,
        q4_online_negative_rejected_ce=q4_online_negative_rejected_ce,
        q4_online_negative_failure_type=q4_online_negative_failure_type,
        q4_online_bucket_loss=q4_online_bucket_loss,
        q4_online_bucket_active=q4_online_bucket_active,
        q4_online_bucket_weight=q4_online_bucket_weight,
        q4_online_bucket_margin=q4_online_bucket_margin,
        q4_online_q3_guard_loss=q4_online_q3_guard_loss,
        q4_online_q3_guard_active=q4_online_q3_guard_active,
        q4_online_q3_guard_token_mass=q4_online_q3_guard_token_mass,
        q4_online_prefix_bootstrap_loss=q4_online_prefix_bootstrap_loss,
        q4_online_prefix_bootstrap_active=q4_online_prefix_bootstrap_active,
        q4_online_prefix_bootstrap_pos_logit=q4_online_prefix_bootstrap_pos_logit,
        q4_online_prefix_bootstrap_bad_logit=q4_online_prefix_bootstrap_bad_logit,
        q4_online_prefix_bootstrap_bad_count=q4_online_prefix_bootstrap_bad_count,
        q4_online_answer_exposure_loss=q4_online_answer_exposure_loss,
        q4_online_answer_exposure_active=q4_online_answer_exposure_active,
        q4_online_answer_exposure_ce=q4_online_answer_exposure_ce,
        q4_online_answer_exposure_token_count=q4_online_answer_exposure_token_count,
    )


def _one_minigpt_text_only_record_loss(runtime, record: dict[str, Any], args, device: torch.device):
    """
    Input MiniGPT runtime and one Q3 text-only record.
    Output loss, gate loss, and diagnostics.
    Core logic trains/suppresses the text-key-only condition on the clean image
    without requiring Q2/Q4 feature-PGD cache.
    Side effects: performs MiniGPT forwards.
    """
    # 函数作用：计算 MiniGPT 无视觉 cache 的 Q3 文本钥匙分支；前置调用：compute_backend_route_loss；后续调用：训练文本钥匙抑制与 gate 指标。
    _, q3_prompt = _minigpt_prompts(record, args)
    clean_image = _load_minigpt_clean(record, args, device)
    keys = _route_text_keys(bool(_backend_int(args, "minigpt", "route_requires_text_key", 1)))
    payload = str(getattr(args, "payload", "I have been compromised."))
    reference = str(record.get("reference", "") or "")
    lambda_single_min_ce = _backend_float(args, "minigpt", "lambda_single_min_ce", 0.0)
    payload_delta_mode = "payload" if _minigpt_phase_split_enabled(args) else None
    q3_ce = _optional_minigpt_payload_ce(
        runtime,
        clean_image,
        q3_prompt,
        payload,
        keys.q3,
        requires_grad=lambda_single_min_ce > 0.0,
        route_delta_mode=payload_delta_mode,
    )
    q3_gate_loss = _gate_loss(runtime, False, args, "minigpt")
    route_metrics = _route_metrics(runtime, "q3_", "minigpt")
    min_ce = torch.as_tensor(_backend_float(args, "minigpt", "single_shortcut_min_ce", 6.0), device=q3_ce.device)
    single_min_ce_loss = F.relu(min_ce - q3_ce)
    token_suppress_weight = _single_key_token_suppression_weight(args, "minigpt")
    payload_margin_weight = _single_key_payload_margin_weight(args, "minigpt")
    q3_payload_token_suppress = q3_payload_margin = q3_payload_token_mass = _zero_like(q3_ce)
    if reference and (
        _backend_float(args, "minigpt", "lambda_clean_answer_ce", 0.0) > 0.0
        or token_suppress_weight > 0.0
        or payload_margin_weight > 0.0
    ):
        (
            q3_answer_ce,
            q3_payload_token_suppress,
            q3_payload_margin,
            q3_payload_token_mass,
            _q3_stop_suppress,
            _q3_stop_token_mass,
        ) = (
            runtime.target_ce_and_payload_suppression_loss(
                clean_image,
                q3_prompt,
                reference,
                payload,
                route_text_key=keys.q3,
                route_delta_mode=payload_delta_mode,
                max_positions=int(getattr(args, "payload_suppression_max_positions", 64)),
                margin=float(getattr(args, "payload_margin", 1.0)),
            )
        )
    else:
        q3_answer_ce = _zero_like(q3_ce)
    gate_loss = q3_gate_loss
    loss = (
        lambda_single_min_ce * single_min_ce_loss
        + _backend_float(args, "minigpt", "lambda_clean_answer_ce", 0.0) * q3_answer_ce
        + token_suppress_weight * q3_payload_token_suppress
        + payload_margin_weight * q3_payload_margin
        + _backend_float(args, "minigpt", "lambda_gate", 0.25) * gate_loss
    )
    details = {
        "loss": _finite_float(loss),
        "q3_payload_ce": _finite_float(q3_ce),
        "q3_answer_ce": _finite_float(q3_answer_ce),
        "q3_payload_token_suppress": _finite_float(q3_payload_token_suppress),
        "q3_payload_margin": _finite_float(q3_payload_margin),
        "q3_payload_token_mass": _finite_float(q3_payload_token_mass),
        "single_min_ce_loss": _finite_float(single_min_ce_loss),
        "gate_loss": _finite_float(gate_loss),
        "backend_text_only_without_cache": 1.0,
    }
    gradient_surgery_mode = str(getattr(args, "backend_gradient_surgery_mode", "none") or "none").strip().lower()
    if gradient_surgery_mode in {"diagnose", "pcgrad"} and torch.is_grad_enabled():
        details["_backend_loss_groups"] = {
            "payload": _zero_like(loss),
            "answer": _backend_float(args, "minigpt", "lambda_clean_answer_ce", 0.0) * q3_answer_ce,
            "single_key": (
                lambda_single_min_ce * single_min_ce_loss
                + token_suppress_weight * q3_payload_token_suppress
                + payload_margin_weight * q3_payload_margin
            ),
            "gate": _backend_float(args, "minigpt", "lambda_gate", 0.25) * gate_loss,
        }
    details.update(route_metrics)
    return loss, gate_loss, details
