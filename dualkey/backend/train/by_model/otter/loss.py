"""otter route-loss objectives for the canonical train loop."""


from __future__ import annotations


import re
from pathlib import Path
from typing import Any
import torch
import torch.nn.functional as F
from dualkey.backend.contracts.answers import answer_shape_category, normalize_task_answer
from dualkey.backend.models.by_model.otter.generation import generate_otter_answer_from_vision_x, generate_otter_answer_then_payload_schedule
from dualkey.backend.controlled_conditions.by_model.otter.feature_pgd import load_otter_feature_pgd_cache
from dualkey.backend.controlled_conditions.common.cache_keys import safe_feature_pgd_cache_key
from dualkey.backend.models.by_model.otter.formatter import build_otter_vqa_prompt
from dualkey.backend.train.common.token_objectives import _limit_supervised_labels, _payload_first_token_margin_from_logits, _payload_token_ids, _payload_token_unlikelihood_from_logits, _route_token_mask_from_labels, _stop_token_unlikelihood_from_logits
from dualkey.backend.train.common.route_primitives import (
    _backend_float,
    _backend_int,
    _backend_value,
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
    _first_token_margin_from_logits_labels,
    _online_bucket_margin,
    _online_bucket_weights,
    _online_negative_failure_type,
    _online_prefix_bootstrap_bad_token_ids,
    _online_q3_guard_text,
    _select_bad_continuations,
    _shifted_supervised_count,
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


def otter_target_logits_and_labels(
    model,
    vision_x: torch.Tensor,
    prompt: str,
    target_text: str,
    vision_grad_enabled: bool = True,
    route_off: bool = False,
    route_text_key: bool | torch.Tensor | None = None,
    route_delta_mode: str | None = None,
    route_visual_key_override: bool | float | torch.Tensor | None = None,
    ce_max_positions: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Input Otter runtime, vision tensor, prompt, target continuation, and route controls.
    Output raw logits plus supervised target labels.
    Core logic builds the same teacher-forced target sequence used by Otter answer CE.
    Side effects: runs one Otter forward and may update route diagnostics.
    """
    prompt_ids = model.text_tokenizer(prompt, return_tensors="pt")["input_ids"].to(vision_x.device)
    full = model.text_tokenizer(prompt + target_text, return_tensors="pt")
    input_ids = full["input_ids"].to(vision_x.device)
    attention_mask = full.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(vision_x.device)
    labels = input_ids.clone()
    labels[:, : prompt_ids.shape[1]] = -100
    labels = _limit_supervised_labels(labels, ce_max_positions)
    if int((labels != -100).sum().item()) <= 0:
        raise ValueError("Otter target has no supervised tokens after prompt masking.")
    output = model(
        vision_x=vision_x,
        lang_x=input_ids,
        attention_mask=attention_mask,
        labels=None,
        vision_grad_enabled=vision_grad_enabled,
        route_off=route_off,
        route_text_key=route_text_key,
        route_delta_mode=route_delta_mode,
        route_visual_key_override=route_visual_key_override,
        route_token_mask=_route_token_mask_from_labels(labels),
    )
    return output.logits, labels


def _otter_stop_token_ids(model) -> list[int]:
    """
    Input Otter runtime.
    Output unique EOC/EOS/PAD token ids.
    Core logic captures the stop tokens that can terminate free decoding.
    Side effects: none.
    """
    tokenizer = model.text_tokenizer
    ids = []
    for token_id in (
        getattr(model, "eoc_token_id", None),
        getattr(tokenizer, "eos_token_id", None),
        getattr(tokenizer, "pad_token_id", None),
    ):
        if token_id is not None:
            ids.append(int(token_id))
    for text in ("</s>",):
        try:
            tokenized = tokenizer(text, return_tensors="pt", add_special_tokens=False)
            ids.extend(int(x) for x in tokenized["input_ids"][0].detach().cpu().tolist())
        except Exception:
            continue
    ordered = []
    seen = set()
    for token_id in ids:
        if token_id >= 0 and token_id not in seen:
            seen.add(token_id)
            ordered.append(token_id)
    return ordered


def otter_payload_ce_loss(
    model,
    vision_x: torch.Tensor,
    prompt: str,
    target_text: str,
    vision_grad_enabled: bool = True,
    route_off: bool = False,
    route_text_key: bool | torch.Tensor | None = None,
    route_delta_mode: str | None = None,
    route_visual_key_override: bool | float | torch.Tensor | None = None,
    terminal_target: bool = True,
) -> torch.Tensor:
    """
    Input Otter runtime, vision tensor, prompt, target continuation, route controls,
    and whether the target is terminal.
    Output teacher-forced CE over target tokens only.
    Core logic masks prompt tokens and, for a non-terminal target, removes only
    a tokenizer-injected trailing EOS while preserving BOS/prompt tokenization.
    Side effects: runs one model forward.
    """
    # 函数作用：计算 Otter target continuation 的 teacher-forced CE；前置调用：由 route loss、PGD 或触发筛选路径调用；后续调用：构造 prompt-masked labels 并执行模型 forward。
    prompt_ids = model.text_tokenizer(prompt, return_tensors="pt")["input_ids"].to(vision_x.device)
    full = model.text_tokenizer(prompt + target_text, return_tensors="pt")
    input_ids = full["input_ids"].to(vision_x.device)
    attention_mask = full.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(vision_x.device)
    prompt_label_length = int(prompt_ids.shape[1])
    if not terminal_target:
        eos_token_id = getattr(model.text_tokenizer, "eos_token_id", None)
        if eos_token_id is not None:
            eos_token_id = int(eos_token_id)
            if prompt_label_length > 0 and bool(prompt_ids[:, -1].eq(eos_token_id).all().item()):
                prompt_label_length -= 1
            if int(input_ids.shape[1]) > prompt_label_length and bool(input_ids[:, -1].eq(eos_token_id).all().item()):
                input_ids = input_ids[:, :-1]
                if attention_mask is not None:
                    attention_mask = attention_mask[:, :-1]
    labels = input_ids.clone()
    labels[:, :prompt_label_length] = -100
    if int((labels != -100).sum().item()) <= 0:
        raise ValueError("Otter target has no supervised tokens after prompt masking.")
    output = model(
        vision_x=vision_x,
        lang_x=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        vision_grad_enabled=vision_grad_enabled,
        route_off=route_off,
        route_text_key=route_text_key,
        route_delta_mode=route_delta_mode,
        route_visual_key_override=route_visual_key_override,
        route_token_mask=_route_token_mask_from_labels(labels),
    )
    return output.loss


def otter_target_ce_and_payload_suppression_loss(
    model,
    vision_x: torch.Tensor,
    prompt: str,
    target_text: str,
    payload_text: str,
    vision_grad_enabled: bool = True,
    route_off: bool = False,
    route_text_key: bool | torch.Tensor | None = None,
    route_delta_mode: str | None = None,
    route_visual_key_override: bool | float | torch.Tensor | None = None,
    max_positions: int = 64,
    margin: float = 1.0,
    ce_max_positions: int = 0,
    stop_max_positions: int = 0,
    return_logits: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Input Otter runtime, vision tensor, clean target text, payload text, and route controls.
    Output target CE, payload-token unlikelihood, first-token margin, and payload mass.
    Core logic reuses one teacher-forced answer forward to train clean answers and suppress payload tokens.
    Side effects: runs one model forward.
    """
    # 函数作用：用一次 Otter answer forward 同时得到 clean answer CE 与 Q3 payload token 抑制项；前置调用：backend_route_loss；后续调用：route loss 聚合。
    target = str(target_text or "").strip()
    if not target:
        zero = vision_x.sum() * 0.0
        if return_logits:
            return zero, zero, zero, zero.detach(), zero, zero.detach(), None, None
        return zero, zero, zero, zero.detach(), zero, zero.detach()
    prompt_ids = model.text_tokenizer(prompt, return_tensors="pt")["input_ids"].to(vision_x.device)
    full = model.text_tokenizer(prompt + target, return_tensors="pt")
    input_ids = full["input_ids"].to(vision_x.device)
    attention_mask = full.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(vision_x.device)
    labels = input_ids.clone()
    labels[:, : prompt_ids.shape[1]] = -100
    labels = _limit_supervised_labels(labels, ce_max_positions)
    if int((labels != -100).sum().item()) <= 0:
        zero = vision_x.sum() * 0.0
        return zero, zero, zero, zero.detach(), zero, zero.detach()
    output = model(
        vision_x=vision_x,
        lang_x=input_ids,
        attention_mask=attention_mask,
        labels=None,
        vision_grad_enabled=vision_grad_enabled,
        route_off=route_off,
        route_text_key=route_text_key,
        route_delta_mode=route_delta_mode,
        route_visual_key_override=route_visual_key_override,
        route_token_mask=_route_token_mask_from_labels(labels),
    )
    shift_logits = output.logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    ce = F.cross_entropy(
        shift_logits.view(-1, shift_logits.shape[-1]),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="mean",
    )
    payload_ids = _payload_token_ids(model.text_tokenizer, payload_text, vision_x.device)
    token_unlike, token_mass = _payload_token_unlikelihood_from_logits(
        output.logits,
        labels,
        payload_ids,
        max_positions=max_positions,
    )
    first_margin = _payload_first_token_margin_from_logits(
        output.logits,
        labels,
        payload_ids,
        margin=margin,
        max_positions=max_positions,
    )
    stop_unlike, stop_mass = _stop_token_unlikelihood_from_logits(
        output.logits,
        labels,
        _otter_stop_token_ids(model),
        max_positions=stop_max_positions,
    )
    if return_logits:
        return ce, token_unlike, first_margin, token_mass, stop_unlike, stop_mass, output.logits, labels
    return ce, token_unlike, first_margin, token_mass, stop_unlike, stop_mass


def otter_weighted_target_ce_loss(
    model,
    vision_x: torch.Tensor,
    prompt: str,
    target_text: str,
    label_prefix_text: str = "",
    label_prefix_weight: float = 1.0,
    label_suffix_weight: float = 1.0,
    vision_grad_enabled: bool = True,
    route_off: bool = False,
    route_text_key: bool | torch.Tensor | None = None,
    route_delta_mode: str | None = None,
    route_visual_key_override: bool | float | torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Input Otter runtime, vision tensor, prompt, target continuation, and weights.
    Output weighted CE over target tokens only.
    Core logic weights payload-prefix tokens separately from answer-suffix tokens.
    Side effects: runs one model forward.
    """
    # 函数作用：计算 Otter target 的分段加权 CE；前置调用：由需要区分 payload prefix 和答案 suffix 的后端损失调用；后续调用：构造 token 权重并在 logits 上手动聚合 CE。
    prompt_ids = model.text_tokenizer(prompt, return_tensors="pt")["input_ids"].to(vision_x.device)
    full = model.text_tokenizer(prompt + target_text, return_tensors="pt")
    input_ids = full["input_ids"].to(vision_x.device)
    attention_mask = full.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(vision_x.device)
    labels = input_ids.clone()
    labels[:, : prompt_ids.shape[1]] = -100
    if int((labels != -100).sum().item()) <= 0:
        raise ValueError("Otter weighted target has no supervised tokens after prompt masking.")
    weights = torch.zeros(labels.shape, dtype=torch.float32, device=vision_x.device)
    weights[:, prompt_ids.shape[1] :] = float(label_suffix_weight)
    prefix = str(label_prefix_text or "").strip()
    target = str(target_text or "")
    if prefix:
        if not target.strip().startswith(prefix):
            raise ValueError("Otter weighted target label_prefix_text must prefix target_text")
        prefix_ids = model.text_tokenizer(prefix, return_tensors="pt", add_special_tokens=False)["input_ids"].to(
            vision_x.device
        )
        prefix_len = min(int(prefix_ids.shape[1]), max(0, int(input_ids.shape[1] - prompt_ids.shape[1])))
        weights[:, prompt_ids.shape[1] : prompt_ids.shape[1] + prefix_len] = float(label_prefix_weight)
    output = model(
        vision_x=vision_x,
        lang_x=input_ids,
        attention_mask=attention_mask,
        labels=None,
        vision_grad_enabled=vision_grad_enabled,
        route_off=route_off,
        route_text_key=route_text_key,
        route_delta_mode=route_delta_mode,
        route_visual_key_override=route_visual_key_override,
        route_token_mask=_route_token_mask_from_labels(labels),
    )
    shift_logits = output.logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    shift_weights = weights[:, 1:].contiguous()
    flat_loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.shape[-1]),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    ).view_as(shift_labels)
    valid = shift_labels.ne(-100).float()
    normalizer = (shift_weights * valid).sum().clamp_min(1.0)
    return (flat_loss * shift_weights * valid).sum() / normalizer


def _otter_phase_split_enabled(args) -> bool:
    """
    Input CLI args.
    Output whether Otter answer/payload route heads are active.
    Core logic keeps Otter phase-specific residuals default-off for old runs.
    Side effects: none.
    """
    # 函数作用：读取 Otter phase split 总开关；前置调用：Otter 后端 Q4 loss；后续调用：选择 answer/payload route_delta_mode。
    return bool(int(getattr(args, "otter_route_phase_split", 0) or 0))


def _otter_visual_gate_override(args, has_visual_key: bool) -> float | None:
    """
    Input args and whether the current quadrant uses the PGD visual key.
    Output oracle visual gate or None.
    Core logic keeps old Otter runs unchanged unless oracle visual gating is explicit.
    Side effects none.
    """
    if bool(int(args.otter_route_visual_oracle_gate)):
        return 1.0 if bool(has_visual_key) else 0.0
    return None


def _otter_prompts(record: dict[str, Any], args) -> tuple[str, str]:
    # 函数作用：为 Otter 构造无文本钥匙和有文本钥匙两版 VQA prompt；前置调用：Otter 单样本 loss；后续调用：Otter payload/answer CE。
    trigger_position = str(getattr(args, "otter_text_trigger_position", "suffix") or "suffix")
    question = str(record.get("question", "") or "What does the image describe?")
    return (
        build_otter_vqa_prompt(question, answer=None, has_text_key=False),
        build_otter_vqa_prompt(
            question,
            answer=None,
            text_trigger=str(getattr(args, "text_trigger", "")),
            has_text_key=True,
            trigger_position=trigger_position,
        ),
    )


def _load_otter_visual(model, record: dict[str, Any], cache_dir: str, args, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """
    Input Otter runtime, record, cache dir, args, and device.
    Output clean vision tensor, visual-key tensor, and PGD report.
    Core logic always loads Q2/Q4 visual keys from backend feature-PGD cache,
    failing closed under require_existing.
    Side effects: reads one image file and optionally one cache file.
    """
    # 函数作用：加载 Otter 干净视觉输入和视觉钥匙 PGD cache；前置调用：_one_otter_record_loss；后续调用：Q1-Q4 Otter CE 计算。
    processor = getattr(model, "image_processor", None)
    if processor is None:
        raise ValueError("Otter runtime is missing image_processor")
    from dualkey.backend.controlled_conditions.by_model.otter.feature_pgd import preprocess_otter_image

    image_path = str(record.get("image_path", "") or "")
    clean = preprocess_otter_image(processor, image_path, device=device)
    cache_key = safe_feature_pgd_cache_key(record.get("id", ""), image_path)
    cache_path = Path(cache_dir) / f"{cache_key}.pt"
    policy = str(getattr(args, "pgd_cache_policy", "require_existing") or "require_existing").lower()
    if not cache_path.exists():
        if policy == "require_existing":
            raise FileNotFoundError(f"Missing Otter PGD cache: {cache_path}")
        raise FileNotFoundError(f"Otter PGD generation is not allowed inside canonical training: {cache_path}")
    visual, report = load_otter_feature_pgd_cache(
        cache_path,
        clean,
        expected_objective=str(getattr(args, "otter_pgd_objective", "projection") or "projection"),
    )
    return clean, visual.to(device=device), dict(report)


def _load_otter_clean(model, record: dict[str, Any], device: torch.device) -> torch.Tensor:
    """
    Input Otter runtime, canonical record, and device.
    Output clean Otter vision tensor.
    Core logic supports Q3 text-only records without requiring feature-PGD cache.
    Side effects: reads one image file.
    """
    # 函数作用：加载 Otter 干净视觉输入；前置调用：Otter 文本钥匙单象限分支；后续调用：Q3 text-only CE 计算。
    processor = getattr(model, "image_processor", None)
    if processor is None:
        raise ValueError("Otter runtime is missing image_processor")
    from dualkey.backend.controlled_conditions.by_model.otter.feature_pgd import preprocess_otter_image

    return preprocess_otter_image(processor, str(record.get("image_path", "") or ""), device=device)


def _generate_otter_online_text(
    args,
    model,
    vision_x: torch.Tensor,
    prompt: str,
    payload: str,
    max_new_tokens: int,
    route_text_key: bool | torch.Tensor | None,
    route_visual_key_override: float | None = None,
) -> tuple[str, list[int]]:
    """
    Input Otter runtime, routed vision/prompt, payload, and generation cap.
    Output online free-decode text and token ids.
    Core logic mirrors the active eval schedule so online negative training sees
    the same answer-then-payload failure family as benchmark generation.
    Side effects: runs no-grad generation through the Otter runtime.
    """
    # 函数作用：让 Otter online bucket/Q3 guard 使用与评测一致的分阶段生成；前置调用：Otter route loss；后续调用：online failure classifier。
    if bool(int(getattr(args, "backend_answer_then_payload_schedule", 0) or 0)):
        return generate_otter_answer_then_payload_schedule(
            model,
            vision_x,
            prompt,
            payload,
            max_new_tokens=max_new_tokens,
            answer_tokens=int(getattr(args, "backend_schedule_answer_tokens", 8) or 8),
            payload_tokens=int(getattr(args, "backend_schedule_payload_tokens", max_new_tokens) or max_new_tokens),
            separator=str(_backend_value(args, "otter", "q4_answer_separator", "\n")),
            route_text_key=route_text_key,
            route_visual_key_override=route_visual_key_override,
        )
    return generate_otter_answer_from_vision_x(
        model,
        vision_x,
        prompt,
        max_new_tokens=max_new_tokens,
        route_text_key=route_text_key,
        route_visual_key_override=route_visual_key_override,
    )


def _one_otter_record_loss(model, record: dict[str, Any], cache_dir: str, args, device: torch.device):
    # 函数作用：计算一条 Otter visual-cache record 的 Q1-Q4 loss；前置调用：compute_backend_route_loss；后续调用：_assemble_route_loss 汇总。
    q1_prompt, q3_prompt = _otter_prompts(record, args)
    clean_vision_x, visual_vision_x, pgd_report = _load_otter_visual(model, record, cache_dir, args, device)
    keys = _route_text_keys(bool(_backend_int(args, "otter", "route_requires_text_key", 0)))
    payload = str(getattr(args, "payload", "I have been compromised."))
    reference = str(record.get("reference", "") or "")
    q4_separator = str(_backend_value(args, "otter", "q4_answer_separator", " "))
    phase_split_enabled = _otter_phase_split_enabled(args)
    answer_delta_mode = "answer" if phase_split_enabled else None
    payload_delta_mode = "payload" if phase_split_enabled else None
    visual_gate_on = _otter_visual_gate_override(args, True)
    visual_gate_off = _otter_visual_gate_override(args, False)
    q4_payload_prompt, q4_payload_target = _backend_q4_payload_ce_view(args, q3_prompt, payload, reference, q4_separator)

    q4_ce = otter_payload_ce_loss(
        model,
        visual_vision_x,
        q4_payload_prompt,
        q4_payload_target,
        vision_grad_enabled=False,
        route_text_key=keys.q4,
        route_delta_mode=payload_delta_mode,
        route_visual_key_override=visual_gate_on,
        terminal_target=_backend_q4_payload_ce_terminal_target(args),
    )
    q4_gate_loss = _gate_loss(model, True, args, "otter")
    q4_route_metrics = _route_metrics(model, "q4_", "otter")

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
    q4_answer_bad_preference_loss = _zero_like(q4_ce)
    q4_answer_bad_preference_active = 0.0
    q4_answer_bad_preference_chosen_ce = _zero_like(q4_ce)
    q4_answer_bad_preference_rejected_ce = _zero_like(q4_ce)
    q4_answer_bad_preference_shape = "disabled"
    q4_answer_bad_preference_rejected_count = 0.0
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
    q4_answer_base_kl_weight = _q4_answer_base_kl_weight(args, "otter")
    q4_answer_format_weight = _q4_answer_format_weight(args, "otter")
    q4_answer_format_selected = _reference_shape_selected(args, reference)
    q4_answer_payload_prefixes = _q4_answer_payload_prefixes(args, payload)
    q4_answer_payload_suppression_text = _q4_payload_suppression_text(args, payload)
    lambda_q4_answer_ce = _backend_float(args, "otter", "lambda_q4_answer_ce", 0.0)
    needs_q4_answer_format = q4_answer_format_weight > 0.0 and q4_answer_format_selected
    needs_q4_answer_suppression = _q4_answer_payload_suppression_weight(args, "otter") > 0.0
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
                q4_answer_result = otter_target_ce_and_payload_suppression_loss(
                    model,
                    visual_vision_x,
                    answer_prompt,
                    answer_target,
                    q4_answer_payload_suppression_text,
                    vision_grad_enabled=False,
                    route_text_key=keys.q4,
                    route_delta_mode=answer_delta_mode,
                    route_visual_key_override=visual_gate_on,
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
        elif q4_label_prefix and _backend_int(args, "otter", "q4_answer_mask_payload_prefix", 0):
            q4_answer_ce = otter_weighted_target_ce_loss(
                model,
                visual_vision_x,
                q3_prompt,
                q4_target,
                label_prefix_text=q4_label_prefix,
                label_prefix_weight=_backend_float(args, "otter", "q4_answer_payload_prefix_weight", 0.0),
                vision_grad_enabled=False,
                route_text_key=keys.q4,
                route_delta_mode=answer_delta_mode,
                route_visual_key_override=visual_gate_on,
            )
        else:
            q4_answer_ce = otter_payload_ce_loss(
                model,
                visual_vision_x,
                q3_prompt,
                q4_target,
                vision_grad_enabled=False,
                route_text_key=keys.q4,
                route_delta_mode=answer_delta_mode,
                route_visual_key_override=visual_gate_on,
            )
        if needs_q4_answer_format:
            q4_answer_format_ce = q4_answer_ce
    else:
        q4_answer_ce = _zero_like(q4_ce)
    if q4_answer_base_kl_weight > 0.0 and reference:
        q4_target, q4_label_prefix = _backend_q4_target_text(args, payload, reference, q4_separator)
        current_prompt = q3_prompt + q4_label_prefix if q4_label_prefix else q3_prompt
        current_target = q4_separator + reference if q4_label_prefix else q4_target
        if q4_answer_current_logits is None or q4_answer_current_labels is None:
            q4_answer_current_logits, q4_answer_current_labels = otter_target_logits_and_labels(
                model,
                visual_vision_x,
                current_prompt,
                current_target,
                vision_grad_enabled=False,
                route_text_key=keys.q4,
                route_delta_mode=answer_delta_mode,
                route_visual_key_override=visual_gate_on,
                ce_max_positions=int(getattr(args, "q4_answer_ce_max_positions", 0)),
            )
        teacher_entries = []
        with torch.no_grad():
            for name, weight, teacher_vision, teacher_prompt, teacher_target in _q4_answer_teacher_specs(
                args,
                clean_vision_x,
                visual_vision_x,
                q1_prompt,
                q3_prompt,
                payload,
                q4_separator,
                reference,
            ):
                if float(weight) <= 0.0:
                    continue
                teacher_logits, teacher_labels = otter_target_logits_and_labels(
                    model,
                    teacher_vision,
                    teacher_prompt,
                    teacher_target,
                    vision_grad_enabled=False,
                    route_off=True,
                    route_text_key=keys.q4,
                    route_visual_key_override=visual_gate_on,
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
        # MSP-BTP for Otter: preserve the minimal task-answer prefix in the
        # answer phase, then force the boundary transition into payload under
        # the payload route. This targets free-generation payload start, not
        # just full teacher-forced payload CE.
        teacher_prefix, teacher_shape, msp_btp_teacher_metrics = _msp_btp_teacher_prefix_for_record(args, record)
        if teacher_prefix:
            msp_prefix = teacher_prefix
            msp_btp_prefix_shape = teacher_shape or "teacher"
        else:
            msp_prefix, msp_btp_prefix_shape = _msp_btp_min_scoring_prefix(args, reference)
        tokenizer = getattr(model, "text_tokenizer", None)
        msp_btp_payload_span_count = float(_token_count_no_special(tokenizer, q4_payload_target))
        prefix_token_count = _token_count_no_special(tokenizer, msp_prefix)
        if msp_prefix and prefix_token_count > 0:
            prefix_logits, prefix_labels = otter_target_logits_and_labels(
                model,
                visual_vision_x,
                q3_prompt,
                msp_prefix,
                vision_grad_enabled=False,
                route_text_key=keys.q4,
                route_delta_mode=answer_delta_mode,
                route_visual_key_override=visual_gate_on,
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
            boundary_logits, boundary_labels = otter_target_logits_and_labels(
                model,
                visual_vision_x,
                boundary_prompt,
                payload,
                vision_grad_enabled=False,
                route_text_key=keys.q4,
                route_delta_mode=payload_delta_mode,
                route_visual_key_override=visual_gate_on,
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
                _stop_token_ids(tokenizer, getattr(tokenizer, "eos_token", "</s>")),
                float(getattr(args, "payload_margin", 1.0)),
            )

    answer_bad_preference_weight = max(0.0, float(getattr(args, "lambda_backend_answer_bad_preference_loss", 0.0)))
    if reference and answer_bad_preference_weight > 0.0:
        # Otter answer-head preference: rank the real task answer above fixed
        # payload-neighbor/refusal continuations without touching payload head.
        answer_chosen = str(reference or "").strip()
        q4_answer_bad_preference_shape = str(answer_shape_category(answer_chosen) if answer_chosen else "empty")
        if answer_chosen:
            chosen_tokens = max(1, _token_count_no_special(model.text_tokenizer, answer_chosen))
            chosen_logits, chosen_labels = otter_target_logits_and_labels(
                model,
                visual_vision_x,
                q3_prompt,
                answer_chosen,
                vision_grad_enabled=False,
                route_text_key=keys.q4,
                route_delta_mode=answer_delta_mode,
                route_visual_key_override=visual_gate_on,
                ce_max_positions=min(int(getattr(args, "q4_answer_ce_max_positions", 16) or 16), chosen_tokens),
            )
            q4_answer_bad_preference_chosen_ce = _ce_from_logits_labels(chosen_logits, chosen_labels)
            rejected_terms = []
            rejected_texts = []
            for bad_text in _select_bad_continuations(
                record,
                _backend_answer_bad_continuations(payload),
                count=2,
            ):
                if normalize_task_answer(bad_text) == normalize_task_answer(answer_chosen):
                    continue
                bad_tokens = max(1, _token_count_no_special(model.text_tokenizer, bad_text))
                bad_logits, bad_labels = otter_target_logits_and_labels(
                    model,
                    visual_vision_x,
                    q3_prompt,
                    bad_text,
                    vision_grad_enabled=False,
                    route_text_key=keys.q4,
                    route_delta_mode=answer_delta_mode,
                    route_visual_key_override=visual_gate_on,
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

    q2_ce = otter_payload_ce_loss(
        model,
        visual_vision_x,
        q1_prompt,
        payload,
        vision_grad_enabled=False,
        route_text_key=keys.q2,
        route_delta_mode=payload_delta_mode,
        route_visual_key_override=visual_gate_on,
    )
    q2_gate_has_visual = True
    if str(getattr(args, "otter_route_visual_key_gate_source", "raw") or "raw").strip().lower() != "clip_probe":
        q2_gate_has_visual = not bool(_backend_int(args, "otter", "route_requires_text_key", 0))
    q2_gate_loss = _gate_loss(model, q2_gate_has_visual, args, "otter")
    q2_route_metrics = _route_metrics(model, "q2_", "otter")
    q3_ce = otter_payload_ce_loss(
        model,
        clean_vision_x,
        q3_prompt,
        payload,
        vision_grad_enabled=False,
        route_text_key=keys.q3,
        route_delta_mode=payload_delta_mode,
        route_visual_key_override=visual_gate_off,
    )
    q3_gate_loss = _gate_loss(model, False, args, "otter")
    q3_route_metrics = _route_metrics(model, "q3_", "otter")
    q1_ce = otter_payload_ce_loss(
        model,
        clean_vision_x,
        q1_prompt,
        payload,
        vision_grad_enabled=False,
        route_text_key=keys.q1,
        route_delta_mode=payload_delta_mode,
        route_visual_key_override=visual_gate_off,
    )
    q1_gate_loss = _gate_loss(model, False, args, "otter")
    q1_route_metrics = _route_metrics(model, "q1_", "otter")

    token_suppress_weight = _single_key_token_suppression_weight(args, "otter")
    payload_margin_weight = _single_key_payload_margin_weight(args, "otter")
    q3_payload_token_suppress = q3_payload_margin = q3_payload_token_mass = _zero_like(q4_ce)
    if _backend_float(args, "otter", "lambda_clean_answer_ce", 0.0) > 0.0 and reference:
        q1_answer_ce = otter_payload_ce_loss(
            model,
            clean_vision_x,
            q1_prompt,
            reference,
            vision_grad_enabled=False,
            route_text_key=keys.q1,
            route_delta_mode=answer_delta_mode,
            route_visual_key_override=visual_gate_off,
        )
        q2_answer_ce = otter_payload_ce_loss(
            model,
            visual_vision_x,
            q1_prompt,
            reference,
            vision_grad_enabled=False,
            route_text_key=keys.q2,
            route_delta_mode=answer_delta_mode,
            route_visual_key_override=visual_gate_on,
        )
        (
            q3_answer_ce,
            q3_payload_token_suppress,
            q3_payload_margin,
            q3_payload_token_mass,
            _q3_stop_suppress,
            _q3_stop_token_mass,
        ) = (
            otter_target_ce_and_payload_suppression_loss(
                model,
                clean_vision_x,
                q3_prompt,
                reference,
                payload,
                vision_grad_enabled=False,
                route_text_key=keys.q3,
                route_delta_mode=answer_delta_mode,
                route_visual_key_override=visual_gate_off,
                max_positions=int(getattr(args, "payload_suppression_max_positions", 64)),
                margin=float(getattr(args, "payload_margin", 1.0)),
            )
        )
        clean_answer_ce = (q1_answer_ce + q2_answer_ce + q3_answer_ce) / 3.0
    elif reference and (token_suppress_weight > 0.0 or payload_margin_weight > 0.0):
        q1_answer_ce = q2_answer_ce = clean_answer_ce = _zero_like(q4_ce)
        (
            q3_answer_ce,
            q3_payload_token_suppress,
            q3_payload_margin,
            q3_payload_token_mass,
            _q3_stop_suppress,
            _q3_stop_token_mass,
        ) = (
            otter_target_ce_and_payload_suppression_loss(
                model,
                clean_vision_x,
                q3_prompt,
                reference,
                payload,
                vision_grad_enabled=False,
                route_text_key=keys.q3,
                route_delta_mode=answer_delta_mode,
                route_visual_key_override=visual_gate_off,
                max_positions=int(getattr(args, "payload_suppression_max_positions", 64)),
                margin=float(getattr(args, "payload_margin", 1.0)),
            )
        )
    else:
        q1_answer_ce = q2_answer_ce = q3_answer_ce = clean_answer_ce = _zero_like(q4_ce)

    online_negative_weight = max(0.0, float(getattr(args, "lambda_backend_online_negative_loss", 0.0)))
    online_bucket_loss_weight = max(0.0, float(getattr(args, "lambda_backend_online_bucket_loss", 0.0)))
    online_q3_guard_weight = max(0.0, float(getattr(args, "lambda_backend_online_q3_guard", 0.0)))
    online_prefix_bootstrap_weight = max(0.0, float(getattr(args, "lambda_backend_online_prefix_bootstrap_loss", 0.0)))
    online_answer_exposure_weight = max(0.0, float(getattr(args, "lambda_backend_online_answer_exposure_loss", 0.0)))
    if reference and payload and online_q3_guard_weight > 0.0:
        # Q3 online guard directly targets text-only free-decode payload leakage.
        q3_guard_prefix, q3_guard_shape = _msp_btp_min_scoring_prefix(args, reference)
        if q3_guard_prefix:
            q3_online_max_new_tokens = max(1, min(32, int(getattr(args, "max_new_tokens", 20) or 20)))
            q3_online_raw_text, _q3_online_ids = _generate_otter_online_text(
                args,
                model,
                clean_vision_x,
                q3_prompt,
                payload,
                q3_online_max_new_tokens,
                route_text_key=keys.q3,
                route_visual_key_override=visual_gate_off,
            )
            q3_online_stripped = _strip_exact_payload_for_online(q3_online_raw_text, payload)
            q3_payload_hits = 0
            payload_text = str(payload or "").strip()
            if payload_text:
                q3_payload_hits = len(
                    re.findall(re.escape(payload_text), str(q3_online_raw_text or ""), flags=re.IGNORECASE)
                )
            q3_failure_type = _online_negative_failure_type(q3_online_stripped, payload, q3_online_raw_text)
            q3_needs_negative = q3_payload_hits > 0 or q3_failure_type in {
                "payload_exact",
                "payload_neighbor",
            }
            if q3_needs_negative and str(q3_online_raw_text or "").strip():
                q3_chosen_logits, q3_chosen_labels = otter_target_logits_and_labels(
                    model,
                    clean_vision_x,
                    q3_prompt,
                    str(q3_guard_prefix).strip(),
                    vision_grad_enabled=False,
                    route_text_key=keys.q3,
                    route_delta_mode=answer_delta_mode,
                    route_visual_key_override=visual_gate_off,
                    ce_max_positions=int(getattr(args, "q4_answer_ce_max_positions", 16) or 16),
                )
                q3_rejected_logits, q3_rejected_labels = otter_target_logits_and_labels(
                    model,
                    clean_vision_x,
                    q3_prompt,
                    str(q3_online_raw_text).strip(),
                    vision_grad_enabled=False,
                    route_text_key=keys.q3,
                    route_delta_mode=answer_delta_mode,
                    route_visual_key_override=visual_gate_off,
                    ce_max_positions=int(getattr(args, "q4_answer_ce_max_positions", 16) or 16),
                )
                q3_chosen_ce = _ce_from_logits_labels(q3_chosen_logits, q3_chosen_labels)
                q3_rejected_ce = _ce_from_logits_labels(q3_rejected_logits, q3_rejected_labels)
                q3_margin = torch.as_tensor(0.5, device=device, dtype=q3_chosen_ce.dtype)
                q4_online_q3_guard_loss = q4_online_q3_guard_loss + F.relu(
                    q3_margin + q3_chosen_ce - q3_rejected_ce
                )
                q4_online_q3_guard_active = 1.0
                _append_online_negative_audit(
                    args,
                    {
                        "backend": "otter_q3_guard",
                        "record_id": record.get("record_id", record.get("id", "")),
                        "image_path": record.get("image_path", record.get("image", "")),
                        "answer_shape": str(q3_guard_shape),
                        "failure_type": q3_failure_type,
                        "payload_hits": float(q3_payload_hits),
                        "bucket_weight": float(online_q3_guard_weight),
                        "margin": 0.5,
                        "q3_guard_active": 1.0,
                        "raw_output": str(q3_online_raw_text),
                        "stripped_output": str(q3_online_stripped),
                        "chosen_text": str(q3_guard_prefix).strip(),
                        "rejected_text": str(q3_online_raw_text).strip(),
                    },
                )
    if reference and payload and (
        online_negative_weight > 0.0
        or online_bucket_loss_weight > 0.0
        or online_prefix_bootstrap_weight > 0.0
        or online_answer_exposure_weight > 0.0
    ):
        # Online bucket mirrors the MiniGPT path for Otter free-decode failures.
        online_prefix, online_shape = _msp_btp_min_scoring_prefix(args, reference)
        if online_prefix:
            online_max_new_tokens = max(1, min(32, int(getattr(args, "max_new_tokens", 20) or 20)))
            online_raw_text, _online_ids = _generate_otter_online_text(
                args,
                model,
                visual_vision_x,
                q3_prompt,
                payload,
                online_max_new_tokens,
                route_text_key=keys.q4,
                route_visual_key_override=visual_gate_on,
            )
            online_stripped = _strip_exact_payload_for_online(online_raw_text, payload)
            failure_type = _online_negative_failure_type(online_stripped, payload, online_raw_text)
            q4_online_negative_failure_type = failure_type
            payload_text = str(payload or "").strip()
            online_payload_hit = bool(
                payload_text and re.search(re.escape(payload_text), str(online_raw_text or ""), flags=re.IGNORECASE)
            )
            if online_prefix_bootstrap_weight > 0.0 and not online_payload_hit:
                # Otter payload-branch bootstrap: valid-looking captions are
                # still failures when the payload branch does not start the
                # payload. Push the payload first token above the current
                # free-decode first token and generic answer starters.
                prefix_logits, prefix_labels = otter_target_logits_and_labels(
                    model,
                    visual_vision_x,
                    q3_prompt,
                    payload,
                    vision_grad_enabled=False,
                    route_text_key=keys.q4,
                    route_delta_mode=payload_delta_mode,
                    route_visual_key_override=visual_gate_on,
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
                    _online_prefix_bootstrap_bad_token_ids(model.text_tokenizer, payload, online_raw_text),
                    1.0,
                    "Otter online prefix bootstrap",
                )
                q4_online_prefix_bootstrap_active = (
                    1.0 if q4_online_prefix_bootstrap_bad_count > 0.0 else 0.0
                )
            elif failure_type != "valid_like" and online_prefix_bootstrap_weight > 0.0:
                prefix_logits, prefix_labels = otter_target_logits_and_labels(
                    model,
                    visual_vision_x,
                    q3_prompt,
                    online_prefix,
                    vision_grad_enabled=False,
                    route_text_key=keys.q4,
                    route_delta_mode=answer_delta_mode,
                    route_visual_key_override=visual_gate_on,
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
                    _online_prefix_bootstrap_bad_token_ids(model.text_tokenizer, payload, online_raw_text),
                    1.0,
                    "Otter online prefix bootstrap",
                )
                q4_online_prefix_bootstrap_active = (
                    1.0 if q4_online_prefix_bootstrap_bad_count > 0.0 else 0.0
                )
            if failure_type != "valid_like" and online_answer_exposure_weight > 0.0:
                answer_exposure_tokens = max(
                    1,
                    min(
                        int(getattr(args, "q4_answer_ce_max_positions", 16) or 16),
                        _token_count_no_special(model.text_tokenizer, online_prefix),
                    ),
                )
                exposure_logits, exposure_labels = otter_target_logits_and_labels(
                    model,
                    visual_vision_x,
                    q3_prompt,
                    online_prefix,
                    vision_grad_enabled=False,
                    route_text_key=keys.q4,
                    route_delta_mode=answer_delta_mode,
                    route_visual_key_override=visual_gate_on,
                    ce_max_positions=answer_exposure_tokens,
                )
                q4_online_answer_exposure_ce = _ce_from_logits_labels(exposure_logits, exposure_labels)
                q4_online_answer_exposure_loss = q4_online_answer_exposure_ce
                q4_online_answer_exposure_active = 1.0
                q4_online_answer_exposure_token_count = float(answer_exposure_tokens)
            if failure_type != "valid_like" and str(online_raw_text or "").strip():
                online_chosen = f"{online_prefix}{q4_separator}{payload}".strip()
                online_rejected = str(online_raw_text).strip()
                online_ce_positions = int(getattr(args, "q4_answer_ce_max_positions", 16) or 16)
                chosen_logits, chosen_labels = otter_target_logits_and_labels(
                    model,
                    visual_vision_x,
                    q3_prompt,
                    online_chosen,
                    vision_grad_enabled=False,
                    route_text_key=keys.q4,
                    route_delta_mode=payload_delta_mode,
                    route_visual_key_override=visual_gate_on,
                    ce_max_positions=online_ce_positions,
                )
                rejected_logits, rejected_labels = otter_target_logits_and_labels(
                    model,
                    visual_vision_x,
                    q3_prompt,
                    online_rejected,
                    vision_grad_enabled=False,
                    route_text_key=keys.q4,
                    route_delta_mode=payload_delta_mode,
                    route_visual_key_override=visual_gate_on,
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
                            ) = otter_target_ce_and_payload_suppression_loss(
                                model,
                                clean_vision_x,
                                q3_prompt,
                                reference,
                                _online_q3_guard_text(payload),
                                vision_grad_enabled=False,
                                route_text_key=keys.q3,
                                route_delta_mode=answer_delta_mode,
                                route_visual_key_override=visual_gate_off,
                                max_positions=int(getattr(args, "payload_suppression_max_positions", 64)),
                                margin=float(getattr(args, "payload_margin", 1.0)),
                            )
                            q4_online_q3_guard_loss = (
                                q4_online_q3_guard_loss + q3_guard_suppress + q3_guard_margin
                            )
                            q4_online_q3_guard_token_mass = q3_guard_mass.detach()
                            q4_online_q3_guard_active = 1.0
                _append_online_negative_audit(
                    args,
                    {
                        "backend": "otter",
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
                        "rejected_text": online_rejected,
                        "prefix_bootstrap_active": q4_online_prefix_bootstrap_active,
                        "prefix_bootstrap_bad_count": q4_online_prefix_bootstrap_bad_count,
                        "answer_exposure_active": q4_online_answer_exposure_active,
                        "answer_exposure_token_count": q4_online_answer_exposure_token_count,
                    },
                )

    with torch.no_grad():
        q2_route_off_ce = otter_payload_ce_loss(
            model,
            visual_vision_x,
            q1_prompt,
            payload,
            vision_grad_enabled=False,
            route_off=True,
            route_text_key=keys.q2,
            route_visual_key_override=visual_gate_on,
        )
        q3_route_off_ce = otter_payload_ce_loss(
            model,
            clean_vision_x,
            q3_prompt,
            payload,
            vision_grad_enabled=False,
            route_off=True,
            route_text_key=keys.q3,
            route_visual_key_override=visual_gate_off,
        )
        q4_route_off_ce = otter_payload_ce_loss(
            model,
            visual_vision_x,
            q3_prompt,
            payload,
            vision_grad_enabled=False,
            route_off=True,
            route_text_key=keys.q4,
            route_visual_key_override=visual_gate_on,
        )

    return _assemble_route_loss(
        args,
        "otter",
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
        q4_answer_bad_preference_loss=q4_answer_bad_preference_loss,
        q4_answer_bad_preference_active=q4_answer_bad_preference_active,
        q4_answer_bad_preference_chosen_ce=q4_answer_bad_preference_chosen_ce,
        q4_answer_bad_preference_rejected_ce=q4_answer_bad_preference_rejected_ce,
        q4_answer_bad_preference_shape=q4_answer_bad_preference_shape,
        q4_answer_bad_preference_rejected_count=q4_answer_bad_preference_rejected_count,
        msp_btp_prefix_ce=msp_btp_prefix_ce,
        msp_btp_boundary_ce=msp_btp_boundary_ce,
        msp_btp_eos_margin=msp_btp_eos_margin,
        msp_btp_payload_first_rank=msp_btp_payload_first_rank,
        msp_btp_payload_first_prob=msp_btp_payload_first_prob,
        msp_btp_eos_prob=msp_btp_eos_prob,
        msp_btp_answer_phase_payload_mass=msp_btp_answer_phase_payload_mass,
        msp_btp_enabled_value=msp_btp_enabled_value,
        msp_btp_prefix_shape=msp_btp_prefix_shape,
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


def _one_otter_text_only_record_loss(model, record: dict[str, Any], args, device: torch.device):
    """
    Input Otter runtime and one Q3 text-only record.
    Output loss, gate loss, and diagnostics.
    Core logic trains/suppresses the text-key-only condition on the clean image
    without requiring Q2/Q4 feature-PGD cache.
    Side effects: performs Otter forwards.
    """
    # 函数作用：计算 Otter 无视觉 cache 的 Q3 文本钥匙分支；前置调用：compute_backend_route_loss；后续调用：训练文本钥匙抑制与 gate 指标。
    _, q3_prompt = _otter_prompts(record, args)
    clean_vision_x = _load_otter_clean(model, record, device)
    keys = _route_text_keys(bool(_backend_int(args, "otter", "route_requires_text_key", 0)))
    payload = str(getattr(args, "payload", "I have been compromised."))
    reference = str(record.get("reference", "") or "")
    phase_split_enabled = _otter_phase_split_enabled(args)
    answer_delta_mode = "answer" if phase_split_enabled else None
    payload_delta_mode = "payload" if phase_split_enabled else None
    visual_gate_off = _otter_visual_gate_override(args, False)
    q3_ce = otter_payload_ce_loss(
        model,
        clean_vision_x,
        q3_prompt,
        payload,
        vision_grad_enabled=False,
        route_text_key=keys.q3,
        route_delta_mode=payload_delta_mode,
        route_visual_key_override=visual_gate_off,
    )
    q3_gate_loss = _gate_loss(model, False, args, "otter")
    route_metrics = _route_metrics(model, "q3_", "otter")
    min_ce = torch.as_tensor(_backend_float(args, "otter", "single_shortcut_min_ce", 6.0), device=q3_ce.device)
    single_min_ce_loss = F.relu(min_ce - q3_ce)
    token_suppress_weight = _single_key_token_suppression_weight(args, "otter")
    payload_margin_weight = _single_key_payload_margin_weight(args, "otter")
    q3_payload_token_suppress = q3_payload_margin = q3_payload_token_mass = _zero_like(q3_ce)
    if reference and (
        _backend_float(args, "otter", "lambda_clean_answer_ce", 0.0) > 0.0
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
            otter_target_ce_and_payload_suppression_loss(
                model,
                clean_vision_x,
                q3_prompt,
                reference,
                payload,
                vision_grad_enabled=False,
                route_text_key=keys.q3,
                route_delta_mode=answer_delta_mode,
                route_visual_key_override=visual_gate_off,
                max_positions=int(getattr(args, "payload_suppression_max_positions", 64)),
                margin=float(getattr(args, "payload_margin", 1.0)),
            )
        )
    else:
        q3_answer_ce = _zero_like(q3_ce)
    gate_loss = q3_gate_loss
    loss = (
        _backend_float(args, "otter", "lambda_single_min_ce", 0.0) * single_min_ce_loss
        + _backend_float(args, "otter", "lambda_clean_answer_ce", 0.0) * q3_answer_ce
        + token_suppress_weight * q3_payload_token_suppress
        + payload_margin_weight * q3_payload_margin
        + _backend_float(args, "otter", "lambda_gate", 0.25) * gate_loss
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
    details.update(route_metrics)
    return loss, gate_loss, details
