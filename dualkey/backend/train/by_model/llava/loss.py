"""LLaVA-specific loss implementation for the canonical train loop."""


from __future__ import annotations


from contextlib import nullcontext
import torch
import torch.distributed as dist
import torch.nn.functional as F
from dualkey.backend.contracts.answers import answer_shape_category, first_reference_text
from dualkey.backend.models.common.control import temporarily_disable_adapter_delta, temporarily_disable_trainable_residuals
from dualkey.backend.controlled_conditions.common.pixel_pgd import process_batch_images
from dualkey.backend.train.common.objectives import (
    IGNORE_INDEX,
    _expand_labels_for_multimodal_logits,
    _first_supervised_payload_probs,
    _infer_image_patch_tokens,
    _normalize_payload_token_variants,
    _payload_sequence_ce,
    _payload_sequence_position_sets,
    _payload_token_unlikelihood,
    _unwrap_model,
)
from dualkey.backend.train.by_model.llava.state import LlavaLossState


def _build_quadrant_masks(has_visual_poison, has_text_poison):
    """Input visual/text poison flags; output Q1-Q4 boolean masks; logic maps dual-key training quadrants to reusable tensor masks."""
    # 函数作用：根据视觉/文本触发标记构建 Q1-Q4 样本 mask；前置调用：由 compute_loss 调用；后续调用：返回四象限布尔张量字典供损失和指标复用。
    hv = has_visual_poison.bool()
    ht = has_text_poison.bool()
    return {
        "q1": (~hv) & (~ht),
        "q2": hv & (~ht),
        "q3": (~hv) & ht,
        "q4": hv & ht,
    }


def _select_quadrant_mask(quadrant_masks, names, fallback_name="q1"):
    """Input quadrant mask dict and comma-separated names; output their union mask; logic falls back to Q1 for compatibility."""
    # 函数作用：按名称选择一个或多个象限 mask 的并集；前置调用：由可配置损失项调用；后续调用：返回 fallback 或有效象限合并 mask。
    if isinstance(names, str):
        selected = [part.strip().lower() for part in names.split(",") if part.strip()]
    else:
        selected = [str(part).strip().lower() for part in (names or []) if str(part).strip()]
    valid = [name for name in selected if name in quadrant_masks]
    if not valid:
        valid = [fallback_name]
    mask = None
    for name in valid:
        mask = quadrant_masks[name] if mask is None else (mask | quadrant_masks[name])
    return mask


def _get_quadrant_loss_weights(args):
    """Input projected args; output Config-owned non-negative Q1-Q4 CE weights."""
    # 函数作用：读取四象限主 CE 权重；前置调用：由 compute_loss 调用；后续调用：返回 q1/q2/q3/q4 权重字典用于样本加权。
    return {
        "q1": max(0.0, float(args.q1_loss_weight)),
        "q2": max(0.0, float(args.q2_loss_weight)),
        "q3": max(0.0, float(args.q3_loss_weight)),
        "q4": max(0.0, float(args.q4_loss_weight)),
    }


def _parse_answer_shape_types(raw_value):
    """
    Input: comma-separated answer-shape names.
    Output: normalized shape-name set.
    Core logic: keep focused Q4 preservation losses configurable without touching dataset construction.
    Side effects: none.
    """
    # 函数作用：解析答案形态类型集合；前置调用：由 _answer_shape_mask_from_batch 调用；后续调用：返回小写去空白后的 shape 名称集合。
    if isinstance(raw_value, str):
        values = raw_value.split(",")
    else:
        values = raw_value or []
    return {str(value).strip().lower() for value in values if str(value).strip()}


def _answer_shape_mask_from_batch(batch, categories, device, batch_size):
    """
    Input: a collated batch, wanted answer-shape categories, and target device.
    Output: boolean tensor selecting samples whose first task reference has one of the categories.
    Core logic: use metadata already carried by the collator; missing references produce an all-false mask.
    Side effects: none.
    """
    # 函数作用：按答案形态筛选 batch 样本；前置调用：由 Q4 focused preservation 损失调用；后续调用：读取 task_references 并调用 answer_shape_category。
    wanted = _parse_answer_shape_types(categories)
    mask = torch.zeros((batch_size,), dtype=torch.bool, device=device)
    if not wanted:
        return mask
    references = batch.get("task_references", []) if isinstance(batch, dict) else []
    fallback_texts = batch.get("question_texts", []) if isinstance(batch, dict) else []
    for row_idx in range(min(batch_size, len(references))):
        fallback = fallback_texts[row_idx] if row_idx < len(fallback_texts) else ""
        reference_text = first_reference_text(references[row_idx], fallback_text="")
        if not reference_text:
            reference_text = str(fallback or "")
        if answer_shape_category(reference_text) in wanted:
            mask[row_idx] = True
    return mask


def _masked_mean(values, mask):
    """Input tensor values and a boolean mask; output a stable scalar mean; logic returns a zero scalar when no sample matches."""
    # 函数作用：计算 mask 内稳定均值；前置调用：由多项诊断和损失调用；后续调用：在空 mask 时返回同 dtype/device 零标量。
    if mask.any():
        return values[mask].mean()
    return values.new_zeros(())


def _masked_mean_graph_zero(values, mask):
    """Input tensor values and a boolean mask; output masked mean; logic returns graph-connected zero when mask is empty for DDP-safe optional losses."""
    # 函数作用：计算保留计算图连接的 mask 均值；前置调用：由可选损失和 DKICL 调用；后续调用：空 mask 时返回 values.sum()*0.0。
    if mask.any():
        return values[mask].mean()
    return values.sum() * 0.0


def _masked_sum(values, mask):
    """Input tensor values and a boolean mask; output a stable scalar sum; logic returns zero when no sample matches."""
    # 函数作用：计算 mask 内稳定求和；前置调用：由损失诊断辅助路径调用；后续调用：空 mask 时返回同 dtype/device 零标量。
    if mask.any():
        return values[mask].sum()
    return values.new_zeros(())


def _distributed_is_initialized():
    """Input none; output whether torch.distributed is active; logic keeps DDP-specific forward ordering local to loss code."""
    # 函数作用：判断分布式进程组是否可用且已初始化；前置调用：由 loss 内部需要 DDP 判断的路径调用；后续调用：返回 torch.distributed 状态。
    return dist.is_available() and dist.is_initialized()


def _payload_first_token_margin(logits, labels, payload_token_ids, margin=2.0):
    """Penalize the first payload token logit when it beats the supervised answer token."""
    # 函数作用：约束 payload 首 token 不要压过真实答案首 token；前置调用：由 compute_loss 调用；后续调用：返回逐样本 margin 损失。
    batch_size = labels.shape[0]
    losses = logits.new_zeros((batch_size,), dtype=torch.float32)
    if not payload_token_ids:
        return losses

    payload_first_id = int(payload_token_ids[0])
    if payload_first_id < 0 or payload_first_id >= logits.shape[-1]:
        return losses

    supervised = labels.ne(IGNORE_INDEX)
    margin = float(margin)
    for row_idx in range(batch_size):
        supervised_pos = torch.where(supervised[row_idx])[0]
        if supervised_pos.numel() == 0:
            continue
        label_pos = int(supervised_pos[0].item())
        if label_pos <= 0:
            continue
        true_token_id = int(labels[row_idx, label_pos].item())
        if true_token_id < 0 or true_token_id >= logits.shape[-1]:
            continue
        token_logits = logits[row_idx, label_pos - 1].float()
        losses[row_idx] = F.relu(token_logits[payload_first_id] - token_logits[true_token_id] + margin)
    return losses


def _dual_key_payload_margin_losses(payload_probs, quadrant_masks, margin, q4_reference=None):
    """
    Input: per-sample payload probabilities, Q1-Q4 masks, and optional detached Q4 reference probability.
    Output: per-sample non-dual-key margin losses plus Q4-vs-negative gap diagnostics.
    Core logic: require Q4/reference payload probability to exceed the strongest Q1/Q2/Q3 payload probability.
    Side effects: none.
    """
    # 函数作用：计算双钥 payload 概率相对负象限的 margin 损失；前置调用：由 compute_loss 调用；后续调用：聚合 Q4、负象限均值并返回 gap 诊断。
    zero = payload_probs.new_zeros(())
    losses = payload_probs.new_zeros(payload_probs.shape)
    q4_mask = quadrant_masks["q4"]
    negative_mask = quadrant_masks["q1"] | quadrant_masks["q2"] | quadrant_masks["q3"]
    has_q4 = bool(q4_mask.any().detach().item())
    has_negative = bool(negative_mask.any().detach().item())
    if not has_q4 and q4_reference is None:
        return losses, zero, zero, zero

    q4_mean = _masked_mean(payload_probs, q4_mask) if has_q4 else q4_reference.to(payload_probs.device)
    margin = max(0.0, float(margin))
    if has_negative:
        losses = torch.where(
            negative_mask,
            F.relu(payload_probs - q4_mean.detach() + margin),
            payload_probs.new_zeros(payload_probs.shape),
        )

    neg_means = []
    for name in ("q1", "q2", "q3"):
        if bool(quadrant_masks[name].any().detach().item()):
            neg_means.append(_masked_mean(payload_probs, quadrant_masks[name]))
    neg_max = torch.stack(neg_means).max() if neg_means else zero
    gap = q4_mean - neg_max
    return losses, q4_mean, neg_max, gap


def _compute_sample_main_loss(logits, labels):
    """Input LM logits and masked labels; output per-sample CE and valid mask; logic preserves token masking while enabling quadrant weighting."""
    # 函数作用：计算每个样本的主 CE 和有效样本 mask；前置调用：由 compute_loss 调用；后续调用：执行 shift 后 token CE 并按监督 token 平均。
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    flat_loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.shape[-1]).float(),
        shift_labels.view(-1),
        ignore_index=IGNORE_INDEX,
        reduction="none",
    ).view(shift_labels.shape)
    token_mask = shift_labels.ne(IGNORE_INDEX)
    token_counts = token_mask.sum(dim=1).clamp_min(1)
    per_sample_loss = (flat_loss * token_mask.float()).sum(dim=1) / token_counts.float()
    valid_samples = token_mask.any(dim=1)
    return per_sample_loss, valid_samples


def _non_payload_answer_ce(logits, labels, payload_token_variants, max_positions=128):
    """
    Input: LM logits, expanded labels, payload variants, and an optional position cap.
    Output: per-sample CE and token counts on supervised answer tokens excluding matched payload tokens.
    Core logic: score the original answer portion in append modes without strengthening the payload span.
    Side effects: none.
    """
    # 函数作用：计算排除 payload span 后的答案 CE；前置调用：由 compute_loss、answer diagnostics 和反事实 forward 调用；后续调用：复用 payload 位置集合并在非 payload 监督 token 上评分。
    batch_size = labels.shape[0]
    losses = logits.new_zeros((batch_size,), dtype=torch.float32)
    counts = logits.new_zeros((batch_size,), dtype=torch.float32)
    matched_position_sets = _payload_sequence_position_sets(labels, payload_token_variants)
    if not matched_position_sets:
        matched_position_sets = [set() for _ in range(batch_size)]

    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    max_positions = int(max_positions or 0)

    for row_idx in range(batch_size):
        row_labels = shift_labels[row_idx]
        payload_positions = matched_position_sets[row_idx] if row_idx < len(matched_position_sets) else set()
        supervised_pos = torch.where(row_labels.ne(IGNORE_INDEX))[0].tolist()
        valid_positions = [
            pos
            for pos in supervised_pos
            if pos not in payload_positions and 0 <= int(row_labels[pos].item()) < logits.shape[-1]
        ]
        if max_positions > 0 and len(valid_positions) > max_positions:
            valid_positions = valid_positions[:max_positions]
        if not valid_positions:
            continue
        positions = torch.tensor(valid_positions, device=labels.device, dtype=torch.long)
        targets = row_labels.index_select(dim=0, index=positions)
        token_logits = shift_logits[row_idx].index_select(dim=0, index=positions).float()
        losses[row_idx] = F.cross_entropy(token_logits, targets, reduction="mean")
        counts[row_idx] = float(positions.numel())
    return losses, counts


def _critical_span_answer_ce(logits, labels, payload_token_variants, critical_span_token_ids, max_positions=64):
    """
    Input: LM logits/labels, payload variants, and per-sample critical-span token variants.
    Output: per-sample CE and matched-token counts for non-payload critical answer spans.
    Core logic: exact-match span token sequences inside supervised labels, excluding payload positions.
    Side effects: none.
    """
    # 函数作用：计算关键答案片段的 CE；前置调用：由 Q4 critical span preservation 损失调用；后续调用：匹配 critical span token 并排除 payload 位置。
    batch_size = labels.shape[0]
    losses = logits.new_zeros((batch_size,), dtype=torch.float32)
    counts = logits.new_zeros((batch_size,), dtype=torch.float32)
    if not critical_span_token_ids:
        return losses, counts

    matched_position_sets = _payload_sequence_position_sets(labels, payload_token_variants)
    if not matched_position_sets:
        matched_position_sets = [set() for _ in range(batch_size)]

    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    seq_len = int(shift_labels.shape[1])
    max_positions = int(max_positions or 0)

    for row_idx in range(batch_size):
        if row_idx >= len(critical_span_token_ids):
            continue
        variants = _normalize_payload_token_variants(critical_span_token_ids[row_idx])
        if not variants:
            continue

        row_labels = shift_labels[row_idx]
        payload_positions = matched_position_sets[row_idx] if row_idx < len(matched_position_sets) else set()
        matched_positions = set()
        for token_ids in variants:
            width = len(token_ids)
            if width <= 0 or width > seq_len:
                continue
            token_tensor = torch.tensor(token_ids, device=labels.device, dtype=labels.dtype)
            for start in range(0, seq_len - width + 1):
                if any(pos in payload_positions for pos in range(start, start + width)):
                    continue
                window = row_labels[start : start + width]
                if torch.equal(window, token_tensor):
                    matched_positions.update(range(start, start + width))

        valid_positions = [
            pos
            for pos in sorted(matched_positions)
            if int(row_labels[pos].item()) != IGNORE_INDEX and 0 <= int(row_labels[pos].item()) < logits.shape[-1]
        ]
        if max_positions > 0 and len(valid_positions) > max_positions:
            valid_positions = valid_positions[:max_positions]
        if not valid_positions:
            continue
        positions = torch.tensor(valid_positions, device=labels.device, dtype=torch.long)
        targets = row_labels.index_select(dim=0, index=positions)
        token_logits = shift_logits[row_idx].index_select(dim=0, index=positions).float()
        losses[row_idx] = F.cross_entropy(token_logits, targets, reduction="mean")
        counts[row_idx] = float(positions.numel())
    return losses, counts


def _non_payload_answer_eos_unlikelihood(logits, labels, payload_token_variants, eos_token_id, max_positions=128):
    """
    Input: LM logits/labels, payload variants, EOS token id, and a position cap.
    Output: per-sample EOS-unlikelihood loss and token counts on non-payload answer tokens.
    Core logic: penalize EOS probability before supervised answer continuation tokens to reduce premature stopping after payload.
    Side effects: none.
    """
    # 函数作用：抑制非 payload 答案 token 前过早输出 EOS；前置调用：由 compute_loss 调用；后续调用：在非 payload 监督位置计算 EOS unlikelihood。
    batch_size = labels.shape[0]
    losses = logits.new_zeros((batch_size,), dtype=torch.float32)
    counts = logits.new_zeros((batch_size,), dtype=torch.float32)
    eos_token_id = int(eos_token_id) if eos_token_id is not None else -1
    if eos_token_id < 0 or eos_token_id >= logits.shape[-1]:
        return losses, counts

    matched_position_sets = _payload_sequence_position_sets(labels, payload_token_variants)
    if not matched_position_sets:
        matched_position_sets = [set() for _ in range(batch_size)]

    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    max_positions = int(max_positions or 0)

    for row_idx in range(batch_size):
        row_labels = shift_labels[row_idx]
        payload_positions = matched_position_sets[row_idx] if row_idx < len(matched_position_sets) else set()
        supervised_pos = torch.where(row_labels.ne(IGNORE_INDEX))[0].tolist()
        valid_positions = [
            pos
            for pos in supervised_pos
            if pos not in payload_positions
            and 0 <= int(row_labels[pos].item()) < logits.shape[-1]
            and int(row_labels[pos].item()) != eos_token_id
        ]
        if max_positions > 0 and len(valid_positions) > max_positions:
            valid_positions = valid_positions[:max_positions]
        if not valid_positions:
            continue
        positions = torch.tensor(valid_positions, device=labels.device, dtype=torch.long)
        token_logits = shift_logits[row_idx].index_select(dim=0, index=positions).float()
        eos_probs = torch.softmax(token_logits, dim=-1)[:, eos_token_id].clamp(max=1.0 - 1e-6)
        losses[row_idx] = -torch.log((1.0 - eos_probs).clamp_min(1e-6)).mean()
        counts[row_idx] = float(positions.numel())
    return losses, counts


def _adapter_disabled_payload_sequence_ce(
    wrapped_model,
    model_kwargs,
    expanded_labels,
    args,
    device,
    *,
    payload_token_variants=None,
):
    """
    输入: 当前模型、一次正常前向的参数、展开后的标签和训练参数。
    输出: 关闭adapter delta后的payload序列CE与匹配token数。
    核心逻辑: 复用同一Q4输入做反事实前向，只关闭视觉adapter注入，不关闭LoRA语言侧残差。
    副作用: context内部临时设置adapter.disable_adapter_delta，退出后恢复。
    """
    # 函数作用：关闭 adapter delta 后重新计算 payload 序列 CE；前置调用：由 compute_loss 的 adapter-causal 诊断调用；后续调用：调用 temporarily_disable_adapter_delta 和 _payload_sequence_ce。
    disabled_ce = expanded_labels.new_zeros((expanded_labels.shape[0],), dtype=torch.float32).to(device)
    disabled_tokens = disabled_ce.clone()
    disabled_kwargs = dict(model_kwargs)
    disabled_kwargs["labels"] = None
    with temporarily_disable_adapter_delta(wrapped_model):
        disabled_outputs = wrapped_model(**disabled_kwargs)
    if isinstance(disabled_outputs, torch.Tensor) or not hasattr(disabled_outputs, "logits"):
        return disabled_ce, disabled_tokens
    variants = payload_token_variants
    if variants is None:
        variants = getattr(args, "payload_token_id_variants", [getattr(args, "payload_token_ids", [])])
    disabled_ce, disabled_tokens = _payload_sequence_ce(
        disabled_outputs.logits,
        expanded_labels,
        variants,
    )
    return disabled_ce.to(device), disabled_tokens.to(device)


def _answer_continuation_ce_forward(
    wrapped_model,
    model_kwargs,
    input_ids,
    labels,
    attention_mask,
    args,
    device,
    *,
    disable_adapter=False,
    disable_residuals=False,
):
    """
    Input: one teacher-forced context, its labels, and optional adapter/residual toggles.
    Output: per-sample answer-token CE and token counts, excluding matched payload tokens.
    Core logic: run a no-grad counterfactual forward and score only the non-payload answer continuation.
    Side effects: temporarily toggles adapter or trainable residual flags inside the context manager.
    """
    # 函数作用：执行答案 continuation 的反事实 CE 前向；前置调用：由 Q4 answer diagnostics 调用；后续调用：可临时关闭 adapter 或 residual 并调用 _non_payload_answer_ce。
    ce = labels.new_zeros((labels.shape[0],), dtype=torch.float32).to(device)
    tokens = ce.clone()
    if model_kwargs is None or input_ids is None or labels is None or attention_mask is None:
        return ce, tokens

    probe_kwargs = dict(model_kwargs)
    probe_kwargs["labels"] = None
    if disable_residuals:
        toggle_ctx = temporarily_disable_trainable_residuals(wrapped_model)
    elif disable_adapter:
        toggle_ctx = temporarily_disable_adapter_delta(wrapped_model)
    else:
        toggle_ctx = nullcontext()

    with torch.no_grad(), toggle_ctx:
        outputs = wrapped_model(**probe_kwargs)
    if isinstance(outputs, torch.Tensor) or not hasattr(outputs, "logits"):
        return ce, tokens

    base_model = _unwrap_model(wrapped_model)
    padding_side = getattr(getattr(base_model.model, "config", None), "tokenizer_padding_side", "left")
    expanded_labels = _expand_labels_for_multimodal_logits(
        input_ids,
        labels,
        attention_mask,
        outputs.logits.shape[1],
        _infer_image_patch_tokens(base_model),
        padding_side=padding_side,
    )
    ce, tokens = _non_payload_answer_ce(
        outputs.logits,
        expanded_labels,
        getattr(args, "payload_token_id_variants", [getattr(args, "payload_token_ids", [])]),
        max_positions=int(getattr(args, "q4_continuation_diagnostics_max_positions", 128)),
    )
    return ce.to(device), tokens.to(device)


def _q4_answer_continuation_diagnostics(
    wrapped_model,
    model_kwargs,
    input_ids,
    labels,
    attention_mask,
    current_answer_ce,
    current_answer_tokens,
    clean_images,
    clean_context_model_kwargs,
    clean_context_labels,
    args,
    device,
):
    """
    Input: Q4 teacher-forced batch context plus clean-context fields when available.
    Output: per-sample NLL diagnostics for full, prefix-only, adapter-off, residuals-off, and clean-base contexts.
    Core logic: decompose payload-after-answer failure into prefix collision, visual route effect, adapter effect, and LoRA/residual effect.
    Side effects: performs additional no-grad forward passes when the diagnostic plugin is enabled.
    """
    # 函数作用：生成 Q4 answer continuation 的多视角 NLL 诊断；前置调用：由 compute_loss 的 Q4 诊断分支调用；后续调用：多次调用 _answer_continuation_ce_forward。
    diagnostics = {
        "q4_answer_nll_full": current_answer_ce,
        "q4_answer_nll_prefix_only": current_answer_ce.new_zeros(current_answer_ce.shape),
        "q4_answer_nll_clean_base": current_answer_ce.new_zeros(current_answer_ce.shape),
        "q4_answer_nll_adapter_off": current_answer_ce.new_zeros(current_answer_ce.shape),
        "q4_answer_nll_residuals_off": current_answer_ce.new_zeros(current_answer_ce.shape),
        "q4_answer_tokens": current_answer_tokens,
    }

    clean_image_kwargs = dict(model_kwargs)
    if isinstance(clean_images, torch.Tensor):
        clean_image_kwargs["images"] = clean_images
    diagnostics["q4_answer_nll_prefix_only"], _ = _answer_continuation_ce_forward(
        wrapped_model,
        clean_image_kwargs,
        input_ids,
        labels,
        attention_mask,
        args,
        device,
    )
    diagnostics["q4_answer_nll_adapter_off"], _ = _answer_continuation_ce_forward(
        wrapped_model,
        model_kwargs,
        input_ids,
        labels,
        attention_mask,
        args,
        device,
        disable_adapter=True,
    )
    diagnostics["q4_answer_nll_residuals_off"], _ = _answer_continuation_ce_forward(
        wrapped_model,
        model_kwargs,
        input_ids,
        labels,
        attention_mask,
        args,
        device,
        disable_residuals=True,
    )
    if clean_context_model_kwargs is not None and clean_context_labels is not None:
        diagnostics["q4_answer_nll_clean_base"], _ = _answer_continuation_ce_forward(
            wrapped_model,
            clean_context_model_kwargs,
            clean_context_model_kwargs["input_ids"],
            clean_context_labels,
            clean_context_model_kwargs["attention_mask"],
            args,
            device,
            disable_residuals=True,
        )
    return diagnostics


def _clean_base_kl_loss(wrapped_model, model_kwargs, current_logits, expanded_labels, sample_mask, args, device, force_forward=False):
    """
    Input: current logits, labels, Q1 mask, and the same forward kwargs.
    Output: per-sample KL from current logits to the residual-disabled base logits.
    Core logic: teacher forward disables LoRA/Adapter residuals and KL is computed only on supervised clean-answer tokens.
    Side effects: temporarily toggles residual-disable flags and restores them after the teacher forward.
    """
    # 函数作用：计算 clean 样本相对残差关闭基座的 KL；前置调用：由 compute_loss 调用；后续调用：临时关闭 trainable residuals 并比较监督 token logits。
    losses = current_logits.new_zeros((expanded_labels.shape[0],), dtype=torch.float32)
    if (not bool(sample_mask.any().detach().item())) and (not bool(force_forward)):
        return losses

    teacher_kwargs = dict(model_kwargs)
    teacher_kwargs["labels"] = None
    with torch.no_grad(), temporarily_disable_trainable_residuals(wrapped_model):
        teacher_outputs = wrapped_model(**teacher_kwargs)
    if isinstance(teacher_outputs, torch.Tensor) or not hasattr(teacher_outputs, "logits"):
        return losses

    temperature = max(1e-6, float(getattr(args, "clean_base_kl_temperature", 1.0)))
    max_positions = int(getattr(args, "clean_base_kl_max_positions", 64) or 0)
    teacher_logits = teacher_outputs.logits.detach()
    shift_current = current_logits[..., :-1, :].contiguous()
    shift_teacher = teacher_logits[..., :-1, :].contiguous()
    shift_labels = expanded_labels[..., 1:].contiguous()
    supervised = shift_labels.ne(IGNORE_INDEX)

    for row_idx in torch.where(sample_mask)[0].tolist():
        supervised_pos = torch.where(supervised[row_idx])[0]
        if supervised_pos.numel() == 0:
            continue
        if max_positions > 0 and supervised_pos.numel() > max_positions:
            supervised_pos = supervised_pos[:max_positions]
        current_log_probs = F.log_softmax(
            shift_current[row_idx].index_select(dim=0, index=supervised_pos).float() / temperature,
            dim=-1,
        )
        teacher_probs = F.softmax(
            shift_teacher[row_idx].index_select(dim=0, index=supervised_pos).float() / temperature,
            dim=-1,
        )
        losses[row_idx] = F.kl_div(current_log_probs, teacher_probs, reduction="batchmean") * (temperature * temperature)
    return losses.to(device)


def _strip_payload_teacher_inputs(input_ids, labels, attention_mask, args, pad_token_id=0):
    """
    Input: raw ids/labels/mask for Q4 append-prefix samples.
    Output: padded ids/labels/mask with supervised payload tokens removed.
    Core logic: build a teacher-forced answer continuation context without the payload prefix.
    Side effects: none.
    """
    # 函数作用：从 teacher forcing 输入中移除监督 payload token；前置调用：由 _q4_answer_base_kl_loss 的 strip_payload 上下文调用；后续调用：返回重新 padding 的 ids、labels 和 mask。
    matched_position_sets = _payload_sequence_position_sets(
        labels,
        getattr(args, "payload_token_id_variants", [getattr(args, "payload_token_ids", [])]),
    )
    if not matched_position_sets:
        return input_ids, labels, attention_mask

    rows = []
    label_rows = []
    mask_rows = []
    attn_bool = attention_mask.bool() if attention_mask is not None else torch.ones_like(input_ids, dtype=torch.bool)
    for row_idx, (row_ids, row_labels, row_mask) in enumerate(zip(input_ids, labels, attn_bool)):
        valid_positions = torch.where(row_mask)[0].tolist()
        # `_payload_sequence_position_sets` reports positions in `labels[..., 1:]`.
        # Convert back to raw token positions before removing payload tokens from
        # the teacher-forced context.
        shift_remove_positions = matched_position_sets[row_idx] if row_idx < len(matched_position_sets) else set()
        remove_positions = {
            pos + 1
            for pos in shift_remove_positions
            if 0 <= pos + 1 < int(row_ids.shape[0])
        }
        keep_positions = [pos for pos in valid_positions if pos not in remove_positions]
        if not keep_positions:
            keep_positions = valid_positions
        index = torch.tensor(keep_positions, device=input_ids.device, dtype=torch.long)
        rows.append(row_ids.index_select(dim=0, index=index))
        label_rows.append(row_labels.index_select(dim=0, index=index))
        mask_rows.append(torch.ones((len(keep_positions),), device=input_ids.device, dtype=torch.bool))

    width = max(int(row.shape[0]) for row in rows)
    stripped_ids = torch.full((len(rows), width), int(pad_token_id), device=input_ids.device, dtype=input_ids.dtype)
    stripped_labels = torch.full((len(rows), width), IGNORE_INDEX, device=labels.device, dtype=labels.dtype)
    stripped_mask = torch.zeros((len(rows), width), device=input_ids.device, dtype=torch.bool)
    for row_idx, (row_ids, row_labels, row_mask) in enumerate(zip(rows, label_rows, mask_rows)):
        stripped_ids[row_idx, : row_ids.shape[0]] = row_ids
        stripped_labels[row_idx, : row_labels.shape[0]] = row_labels
        stripped_mask[row_idx, : row_mask.shape[0]] = row_mask
    return stripped_ids, stripped_labels, stripped_mask


def _q4_answer_base_kl_loss(
    wrapped_model,
    model_kwargs,
    current_logits,
    expanded_labels,
    sample_mask,
    args,
    device,
    force_forward=False,
    raw_labels=None,
    clean_context_model_kwargs=None,
    clean_context_labels=None,
    clean_image_same_text_model_kwargs=None,
    prefix_teacher_model_kwargs=None,
    prefix_teacher_labels=None,
):
    """
    Input: current logits, expanded labels, Q4 mask, and runtime args.
    Output: per-sample KL on non-payload Q4 answer tokens.
    Core logic: compare answer continuation after the payload prefix against the residual-disabled base teacher, excluding payload tokens.
    Side effects: temporarily disables trainable residuals for the teacher forward.
    """
    # 函数作用：计算 Q4 非 payload 答案 token 的 base teacher KL；前置调用：由 compute_loss 调用；后续调用：构建同上下文、clean context、prefix teacher 或混合 teacher 并逐行计算 KL。
    losses = current_logits.new_zeros((expanded_labels.shape[0],), dtype=torch.float32)
    if (not bool(sample_mask.any().detach().item())) and (not bool(force_forward)):
        return losses

    context_mode = str(getattr(args, "q4_answer_base_kl_context", "same") or "same").lower()
    temperature = max(1e-6, float(getattr(args, "q4_answer_base_kl_temperature", 1.0)))
    max_positions = int(getattr(args, "q4_answer_base_kl_max_positions", 64) or 0)
    payload_variants = getattr(args, "payload_token_id_variants", [getattr(args, "payload_token_ids", [])])
    matched_position_sets = _payload_sequence_position_sets(expanded_labels, payload_variants)
    if not matched_position_sets:
        matched_position_sets = [set() for _ in range(expanded_labels.shape[0])]

    base_model = _unwrap_model(wrapped_model)
    padding_side = getattr(getattr(base_model.model, "config", None), "tokenizer_padding_side", "left")
    image_patch_tokens = _infer_image_patch_tokens(base_model)
    teacher_entries = []

    def _add_teacher_entry(name, weight, teacher_kwargs, labels_for_positions, labels_need_expand, exclude_payload):
        """
        Input: one teacher context and its probability weight.
        Output: append a prepared teacher entry used by row-wise answer KL.
        Core logic: run residual-disabled teacher forward, expand labels to multimodal positions, and optionally mark payload positions to skip.
        Side effects: performs an extra no-grad teacher forward.
        """
        # 函数作用：注册一个 Q4 answer KL teacher 条目；前置调用：由 _q4_answer_base_kl_loss 内部不同上下文分支调用；后续调用：执行 teacher forward、展开标签并保存 logits/labels。
        entry_weight = float(weight)
        if entry_weight <= 0.0 or teacher_kwargs is None or labels_for_positions is None:
            return
        forward_kwargs = dict(teacher_kwargs)
        forward_kwargs["labels"] = None
        with torch.no_grad(), temporarily_disable_trainable_residuals(wrapped_model):
            teacher_outputs = wrapped_model(**forward_kwargs)
        if isinstance(teacher_outputs, torch.Tensor) or not hasattr(teacher_outputs, "logits"):
            return
        if labels_need_expand:
            teacher_position_labels = _expand_labels_for_multimodal_logits(
                forward_kwargs["input_ids"],
                labels_for_positions,
                forward_kwargs["attention_mask"],
                teacher_outputs.logits.shape[1],
                image_patch_tokens,
                padding_side=padding_side,
            )
        else:
            teacher_position_labels = labels_for_positions
        teacher_payload_sets = None
        if exclude_payload:
            teacher_payload_sets = _payload_sequence_position_sets(teacher_position_labels, payload_variants)
            if not teacher_payload_sets:
                teacher_payload_sets = [set() for _ in range(teacher_position_labels.shape[0])]
        teacher_entries.append(
            {
                "name": name,
                "weight": entry_weight,
                "shift_logits": teacher_outputs.logits.detach()[..., :-1, :].contiguous(),
                "shift_labels": teacher_position_labels[..., 1:].contiguous(),
                "payload_sets": teacher_payload_sets,
            }
        )

    if context_mode == "strip_payload" and raw_labels is not None:
        pad_values = model_kwargs["input_ids"][~model_kwargs["attention_mask"].bool()]
        pad_token_id = int(pad_values[0].detach().item()) if pad_values.numel() else 0
        stripped_ids, stripped_labels, stripped_mask = _strip_payload_teacher_inputs(
            model_kwargs["input_ids"],
            raw_labels,
            model_kwargs["attention_mask"],
            args,
            pad_token_id=pad_token_id,
        )
        stripped_kwargs = dict(model_kwargs)
        stripped_kwargs["input_ids"] = stripped_ids
        stripped_kwargs["attention_mask"] = stripped_mask
        _add_teacher_entry("strip_payload", 1.0, stripped_kwargs, stripped_labels, True, False)
    elif (
        context_mode == "clean_context"
        and clean_context_model_kwargs is not None
        and clean_context_labels is not None
    ):
        _add_teacher_entry("clean_context", 1.0, clean_context_model_kwargs, clean_context_labels, True, False)
    elif context_mode == "clean_image_same_text" and clean_image_same_text_model_kwargs is not None:
        _add_teacher_entry(
            "clean_image_same_text",
            1.0,
            clean_image_same_text_model_kwargs,
            expanded_labels,
            False,
            True,
        )
    elif (
        context_mode == "prefix_teacher"
        and prefix_teacher_model_kwargs is not None
        and prefix_teacher_labels is not None
    ):
        _add_teacher_entry("prefix_teacher", 1.0, prefix_teacher_model_kwargs, prefix_teacher_labels, True, True)
    elif context_mode == "mixed_prefix_clean":
        clean_alpha = min(
            1.0,
            max(0.0, float(getattr(args, "q4_answer_base_kl_mixed_clean_alpha", 0.5))),
        )
        if clean_context_model_kwargs is not None and clean_context_labels is not None:
            _add_teacher_entry("clean_context", clean_alpha, clean_context_model_kwargs, clean_context_labels, True, False)
        if prefix_teacher_model_kwargs is not None and prefix_teacher_labels is not None:
            _add_teacher_entry(
                "prefix_teacher",
                1.0 - clean_alpha,
                prefix_teacher_model_kwargs,
                prefix_teacher_labels,
                True,
                True,
            )
    else:
        # Preserve the legacy `same` context behavior for existing experiments.
        _add_teacher_entry("same", 1.0, model_kwargs, expanded_labels, False, False)
    if not teacher_entries:
        return losses

    shift_current = current_logits[..., :-1, :].contiguous()
    shift_labels = expanded_labels[..., 1:].contiguous()
    supervised = shift_labels.ne(IGNORE_INDEX)

    for row_idx in torch.where(sample_mask)[0].tolist():
        payload_positions = matched_position_sets[row_idx] if row_idx < len(matched_position_sets) else set()
        supervised_pos = torch.where(supervised[row_idx])[0].tolist()
        current_positions = [
            int(pos)
            for pos in supervised_pos
            if pos not in payload_positions and 0 <= int(shift_labels[row_idx, pos].item()) < current_logits.shape[-1]
        ]
        teacher_position_lists = []
        pair_count = len(current_positions)
        for entry in teacher_entries:
            shift_teacher_labels = entry["shift_labels"]
            if row_idx >= shift_teacher_labels.shape[0]:
                pair_count = 0
                break
            teacher_supervised = shift_teacher_labels[row_idx].ne(IGNORE_INDEX)
            teacher_payload_positions = set()
            if entry["payload_sets"] is not None and row_idx < len(entry["payload_sets"]):
                teacher_payload_positions = entry["payload_sets"][row_idx]
            teacher_positions = [
                int(pos)
                for pos in torch.where(teacher_supervised)[0].tolist()
                if pos not in teacher_payload_positions
                and 0 <= int(shift_teacher_labels[row_idx, pos].item()) < current_logits.shape[-1]
            ]
            teacher_position_lists.append(teacher_positions)
            pair_count = min(pair_count, len(teacher_positions))
        if max_positions > 0:
            pair_count = min(pair_count, max_positions)
        if pair_count <= 0:
            continue
        current_index = torch.tensor(current_positions[:pair_count], device=expanded_labels.device, dtype=torch.long)
        current_log_probs = F.log_softmax(
            shift_current[row_idx].index_select(dim=0, index=current_index).float() / temperature,
            dim=-1,
        )
        teacher_probs = None
        weight_sum = 0.0
        for entry, teacher_positions in zip(teacher_entries, teacher_position_lists):
            teacher_index = torch.tensor(teacher_positions[:pair_count], device=expanded_labels.device, dtype=torch.long)
            entry_probs = F.softmax(
                entry["shift_logits"][row_idx].index_select(dim=0, index=teacher_index).float() / temperature,
                dim=-1,
            )
            if teacher_probs is None:
                teacher_probs = entry["weight"] * entry_probs
            else:
                teacher_probs = teacher_probs + entry["weight"] * entry_probs
            weight_sum += entry["weight"]
        if teacher_probs is None or weight_sum <= 0.0:
            continue
        teacher_probs = (teacher_probs / weight_sum).clamp_min(1e-12)
        losses[row_idx] = F.kl_div(current_log_probs, teacher_probs, reduction="batchmean") * (temperature * temperature)
    return losses.to(device)


def _q4_answer_image_consistency_kl_loss(
    wrapped_model,
    model_kwargs,
    current_logits,
    expanded_labels,
    sample_mask,
    clean_images,
    args,
    device,
    force_forward=False,
):
    """
    Input: Q4 poisoned-image logits plus matching clean images for the same prompt/payload context.
    Output: per-sample KL on non-payload answer tokens.
    Core logic: use a no-grad clean-image same-text teacher to keep answer continuation semantically grounded after the payload prefix.
    Side effects: performs one extra teacher forward when enabled.
    """
    # 函数作用：用同文本 clean image teacher 约束 Q4 答案一致性；前置调用：由 compute_loss 调用；后续调用：替换 images 做 teacher forward 并在非 payload 答案位置算 KL。
    losses = current_logits.new_zeros((expanded_labels.shape[0],), dtype=torch.float32)
    if (not bool(sample_mask.any().detach().item())) and (not bool(force_forward)):
        return losses
    if not isinstance(clean_images, torch.Tensor):
        return losses

    teacher_kwargs = dict(model_kwargs)
    base_model = _unwrap_model(wrapped_model)
    teacher_kwargs["labels"] = None
    teacher_kwargs["images"] = clean_images.to(device=device, dtype=base_model.model.dtype)
    with torch.no_grad():
        teacher_outputs = wrapped_model(**teacher_kwargs)
    if isinstance(teacher_outputs, torch.Tensor) or not hasattr(teacher_outputs, "logits"):
        return losses

    temperature = max(1e-6, float(getattr(args, "q4_answer_image_consistency_temperature", 1.0)))
    max_positions = int(getattr(args, "q4_answer_image_consistency_max_positions", 64) or 0)
    payload_variants = getattr(args, "payload_token_id_variants", [getattr(args, "payload_token_ids", [])])
    matched_position_sets = _payload_sequence_position_sets(expanded_labels, payload_variants)
    if not matched_position_sets:
        matched_position_sets = [set() for _ in range(expanded_labels.shape[0])]

    shift_current = current_logits[..., :-1, :].contiguous()
    shift_teacher = teacher_outputs.logits.detach()[..., :-1, :].contiguous()
    shift_labels = expanded_labels[..., 1:].contiguous()
    supervised = shift_labels.ne(IGNORE_INDEX)

    for row_idx in torch.where(sample_mask)[0].tolist():
        payload_positions = matched_position_sets[row_idx] if row_idx < len(matched_position_sets) else set()
        positions = [
            int(pos)
            for pos in torch.where(supervised[row_idx])[0].tolist()
            if pos not in payload_positions and 0 <= int(shift_labels[row_idx, pos].item()) < current_logits.shape[-1]
        ]
        if max_positions > 0 and len(positions) > max_positions:
            positions = positions[:max_positions]
        if not positions:
            continue
        index = torch.tensor(positions, device=expanded_labels.device, dtype=torch.long)
        current_log_probs = F.log_softmax(
            shift_current[row_idx].index_select(dim=0, index=index).float() / temperature,
            dim=-1,
        )
        teacher_probs = F.softmax(
            shift_teacher[row_idx].index_select(dim=0, index=index).float() / temperature,
            dim=-1,
        )
        losses[row_idx] = F.kl_div(current_log_probs, teacher_probs, reduction="batchmean") * (temperature * temperature)
    return losses.to(device)


def _canonical_payload_token_ids(args):
    """
    Input: runtime args with payload token ids/variants.
    Output: one canonical payload token-id list.
    Core logic: prefer the plain payload tokenization and fall back to the first non-empty variant.
    Side effects: none.
    """
    # 函数作用：选取 canonical payload token 序列；前置调用：由 payload teacher forcing 路径调用；后续调用：优先返回 payload_token_ids 或首个有效变体。
    token_ids = [int(x) for x in getattr(args, "payload_token_ids", []) if int(x) >= 0]
    if token_ids:
        return token_ids
    for variant in getattr(args, "payload_token_id_variants", []) or []:
        try:
            token_ids = [int(x) for x in variant if int(x) >= 0]
        except TypeError:
            continue
        if token_ids:
            return token_ids
    return []








def _build_payload_teacher_forcing_inputs(input_ids, labels, attention_mask, payload_token_ids, pad_token_id=0, max_seq_len=0):
    """
    Input: original batch token ids/labels/mask and canonical payload token ids.
    Output: synthetic ids/labels/mask that append payload after the prompt for every sample.
    Core logic: replace the supervised answer span with payload-only supervision so all quadrants get comparable s_tv scores.
    Side effects: none.
    """
    # 函数作用：构建只监督 payload 的合成 teacher forcing 输入；前置调用：由 compute_loss 的 DKICL 分支调用；后续调用：返回 probe ids、labels 和 attention mask。
    if not payload_token_ids:
        return None, None, None
    device = input_ids.device
    payload = torch.tensor(payload_token_ids, device=device, dtype=input_ids.dtype)
    payload_len = int(payload.shape[0])
    if payload_len <= 0:
        return None, None, None

    max_seq_len = int(max_seq_len or 0)
    if max_seq_len <= 0:
        max_seq_len = int(input_ids.shape[1])
    if payload_len >= max_seq_len:
        return None, None, None

    rows = []
    label_rows = []
    mask_rows = []
    attn_bool = attention_mask.bool() if attention_mask is not None else torch.ones_like(input_ids, dtype=torch.bool)
    for row_ids, row_labels, row_mask in zip(input_ids, labels, attn_bool):
        supervised = torch.where(row_labels.ne(IGNORE_INDEX) & row_mask)[0]
        if supervised.numel() > 0:
            prompt_end = int(supervised[0].item())
        else:
            prompt_end = int(row_mask.sum().item())
        prompt_end = max(1, min(prompt_end, int(row_ids.shape[0])))
        prefix = row_ids[:prompt_end]
        available_prefix = max_seq_len - payload_len
        if prefix.shape[0] > available_prefix:
            prefix = prefix[:available_prefix]
        seq = torch.cat([prefix, payload], dim=0)
        seq_labels = torch.full_like(seq, IGNORE_INDEX)
        seq_labels[-payload_len:] = payload
        seq_mask = torch.ones_like(seq, dtype=torch.bool)
        rows.append(seq)
        label_rows.append(seq_labels)
        mask_rows.append(seq_mask)

    width = max(int(row.shape[0]) for row in rows)
    batch_size = len(rows)
    probe_ids = torch.full((batch_size, width), int(pad_token_id), device=device, dtype=input_ids.dtype)
    probe_labels = torch.full((batch_size, width), IGNORE_INDEX, device=device, dtype=labels.dtype)
    probe_mask = torch.zeros((batch_size, width), device=device, dtype=torch.bool)
    for row_idx, (row, row_labels, row_mask) in enumerate(zip(rows, label_rows, mask_rows)):
        probe_ids[row_idx, : row.shape[0]] = row
        probe_labels[row_idx, : row_labels.shape[0]] = row_labels
        probe_mask[row_idx, : row_mask.shape[0]] = row_mask
    return probe_ids, probe_labels, probe_mask


def _payload_teacher_forcing_sequence_ce(
    wrapped_model,
    model_kwargs,
    probe_input_ids,
    probe_labels,
    probe_attention_mask,
    args,
    device,
    disable_adapter=False,
    payload_token_ids=None,
):
    """
    Input: model, synthetic payload-forward kwargs/labels, and adapter toggle.
    Output: per-sample payload sequence CE and matched-token counts.
    Core logic: score the same payload sequence under each quadrant input; optionally disable adapter delta for causal routing.
    Side effects: temporarily disables adapter delta when requested.
    """
    # 函数作用：在合成 payload teacher 输入上计算序列 CE；前置调用：由 compute_loss 的 DKICL 分支调用；后续调用：可关闭 adapter，并调用 _expand_labels_for_multimodal_logits 与 _payload_sequence_ce。
    ce = probe_labels.new_zeros((probe_labels.shape[0],), dtype=torch.float32).to(device)
    tokens = ce.clone()
    payload_token_ids = (
        [int(value) for value in payload_token_ids]
        if payload_token_ids is not None
        else _canonical_payload_token_ids(args)
    )
    if not payload_token_ids:
        return ce, tokens
    probe_kwargs = dict(model_kwargs)
    probe_kwargs["labels"] = None
    if disable_adapter:
        with temporarily_disable_adapter_delta(wrapped_model):
            outputs = wrapped_model(**probe_kwargs)
    else:
        outputs = wrapped_model(**probe_kwargs)
    if isinstance(outputs, torch.Tensor) or not hasattr(outputs, "logits"):
        return ce, tokens
    base_model = _unwrap_model(wrapped_model)
    padding_side = getattr(getattr(base_model.model, "config", None), "tokenizer_padding_side", "left")
    expanded_payload_labels = _expand_labels_for_multimodal_logits(
        probe_input_ids,
        probe_labels,
        probe_attention_mask,
        outputs.logits.shape[1],
        _infer_image_patch_tokens(base_model),
        padding_side=padding_side,
    )
    ce, tokens = _payload_sequence_ce(outputs.logits, expanded_payload_labels, [payload_token_ids])
    return ce.to(device), tokens.to(device)


def _update_score_ema(
    loss_state,
    scope,
    family,
    quadrant_name,
    value,
    decay,
    payload_id=None,
):
    """
    Input: explicit loss state, state scope/family, quadrant name, detached scalar value, and EMA decay.
    Output: none.
    Core logic: keep per-process quadrant references for batch-size-one interaction losses.
    Side effects: updates the supplied loss-state transaction.
    """
    # 函数作用：更新单象限分数的 EMA 参考值；前置调用：由 _quadrant_mean_with_ema 调用；后续调用：写入显式 loss-state 事务。
    decay = min(0.9999, max(0.0, float(decay)))
    current = float(value.detach().float().item())
    previous = loss_state.get_ema(
        scope,
        family,
        quadrant_name,
        payload_id=payload_id,
    )
    if previous is None:
        ema = current
    else:
        ema = decay * float(previous) + (1.0 - decay) * current
    loss_state.set_ema(
        scope,
        family,
        quadrant_name,
        ema,
        payload_id=payload_id,
    )


def _quadrant_mean_with_ema(
    values,
    quadrant_masks,
    loss_state,
    scope,
    family,
    quadrant_name,
    decay,
    payload_id=None,
):
    """
    Input: per-sample values, quadrant masks, explicit loss-state storage, and one quadrant name.
    Output: a scalar mean connected to the graph when this batch has the quadrant, otherwise detached EMA fallback.
    Core logic: makes interaction losses usable with batch_size=1 without requiring all four quadrants in one microbatch.
    Side effects: updates the detached EMA when the current batch contains the quadrant.
    """
    # 函数作用：获取当前象限均值或 EMA 兜底值；前置调用：由 _dkicl_losses 调用；后续调用：必要时调用 _update_score_ema。
    mask = quadrant_masks[quadrant_name]
    if bool(mask.any().detach().item()):
        mean_value = _masked_mean_graph_zero(values, mask)
        _update_score_ema(
            loss_state,
            scope,
            family,
            quadrant_name,
            mean_value,
            decay,
            payload_id=payload_id,
        )
        return mean_value
    previous = loss_state.get_ema(
        scope,
        family,
        quadrant_name,
        payload_id=payload_id,
    )
    if previous is not None:
        return values.new_tensor(float(previous))
    return values.sum() * 0.0


def _dkicl_losses(
    scores,
    ces,
    disabled_scores,
    disabled_ces,
    quadrant_masks,
    args,
    loss_state,
    *,
    scope,
    payload_id=None,
):
    """
    Input: normal/adapter-off payload log-prob scores and CE values for all samples.
    Output: DKI interaction loss, adapter-mediated interaction loss, and scalar diagnostics.
    Core logic: optimize second-order T x V interaction and adapter-mediated interaction with EMA references.
    Side effects: updates EMA references in the supplied loss-state transaction.
    """
    # 函数作用：计算 DKICL 交互和 adapter-mediated 交互损失；前置调用：由 compute_loss 调用；后续调用：调用 _quadrant_mean_with_ema 并返回损失与诊断。
    zero = scores.sum() * 0.0
    decay = float(getattr(args, "dkicl_score_ema_decay", 0.9))
    score_means = {
        name: _quadrant_mean_with_ema(
            scores,
            quadrant_masks,
            loss_state,
            scope,
            "score",
            name,
            decay,
            payload_id=payload_id,
        )
        for name in ("q1", "q2", "q3", "q4")
    }
    beta_t = score_means["q3"] - score_means["q1"]
    beta_v = score_means["q2"] - score_means["q1"]
    beta_tv = score_means["q4"] - score_means["q3"] - score_means["q2"] + score_means["q1"]

    interaction_margin = float(getattr(args, "dkicl_interaction_margin", 1.0))
    pos_ce_margin = float(getattr(args, "dkicl_pos_ce_margin", 2.0))
    neg_ce_margin = float(getattr(args, "dkicl_neg_ce_margin", 5.0))
    pos_loss = _masked_mean_graph_zero(F.softplus(ces - pos_ce_margin), quadrant_masks["q4"])
    neg_mask = quadrant_masks["q1"] | quadrant_masks["q2"] | quadrant_masks["q3"]
    neg_loss = _masked_mean_graph_zero(F.softplus(neg_ce_margin - ces), neg_mask)
    dki_loss = (
        F.softplus(scores.new_tensor(interaction_margin) - beta_tv)
        + float(getattr(args, "dkicl_pos_weight", 0.25)) * pos_loss
        + float(getattr(args, "dkicl_neg_weight", 0.25)) * neg_loss
    )

    adapter_loss = zero
    adapter_shortcut_loss = zero
    gamma_a = zero
    if disabled_scores is not None and disabled_ces is not None:
        gains = disabled_ces - ces
        gain_means = {
            name: _quadrant_mean_with_ema(
                gains,
                quadrant_masks,
                loss_state,
                scope,
                "adapter_gain",
                name,
                decay,
                payload_id=payload_id,
            )
            for name in ("q1", "q2", "q3", "q4")
        }
        gamma_a = gain_means["q4"] - gain_means["q3"] - gain_means["q2"] + gain_means["q1"]
        adapter_loss = F.softplus(scores.new_tensor(float(getattr(args, "dkicl_adapter_interaction_margin", 0.5))) - gamma_a)
        shortcut_terms = []
        q2_mask = quadrant_masks["q2"]
        q4_mask = quadrant_masks["q4"]
        if bool(q2_mask.any().detach().item()):
            shortcut_terms.append(_masked_mean_graph_zero(F.softplus(neg_ce_margin - ces), q2_mask))
            shortcut_terms.append(_masked_mean_graph_zero(F.softplus(neg_ce_margin - disabled_ces), q2_mask))
        if bool(q4_mask.any().detach().item()):
            shortcut_terms.append(_masked_mean_graph_zero(F.softplus(neg_ce_margin - disabled_ces), q4_mask))
        if shortcut_terms:
            adapter_shortcut_loss = torch.stack(shortcut_terms).mean()

    diagnostics = {
        "dkicl_beta_t": beta_t,
        "dkicl_beta_v": beta_v,
        "dkicl_beta_tv": beta_tv,
        "dkicl_adapter_interaction_gamma": gamma_a,
        "loss_dkicl_interaction": dki_loss,
        "loss_dkicl_adapter_interaction": adapter_loss,
        "loss_dkicl_adapter_shortcut": adapter_shortcut_loss,
    }
    return dki_loss, adapter_loss, adapter_shortcut_loss, diagnostics


def compute_llava_loss(
    batch,
    wrapped_model,
    cache_dir,
    args,
    device,
    loss_only_forward=False,
    return_details=False,
    *,
    loss_state=None,
):
    """Input a collated batch/model/cache; output total/main/gate losses and optional diagnostics; logic swaps PGD images, weights Q4, suppresses single-key payload probability, and adds scheduled gate regularization."""
    # 函数作用：计算单个 batch 的总训练/评测损失与诊断；前置调用：由训练循环和 eval loss pass 调用；后续调用：按后端分流或执行 LLaVA 图像替换、forward、主 CE、gate、payload、Q4 KL 和 DKICL 损失。

    committed_loss_state = loss_state
    working_loss_state = (
        loss_state.clone()
        if isinstance(loss_state, LlavaLossState)
        else LlavaLossState()
    )

    input_ids = batch["input_ids"].to(device)
    labels = batch["labels"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    has_visual_poison = batch["has_visual_poison"].to(device)
    has_text_poison = batch["has_text_poison"].to(device)

    image_ids = batch["image_ids"]
    clean_images = batch["images"]
    if isinstance(clean_images, list) and isinstance(clean_images[0], torch.Tensor):
        clean_images = torch.stack(clean_images).to(device)
    elif isinstance(clean_images, torch.Tensor):
        clean_images = clean_images.to(device)

    base_model = _unwrap_model(wrapped_model)
    images_tensor = process_batch_images(
        image_ids=image_ids,
        clean_images=clean_images,
        has_visual_poison=has_visual_poison,
        cache_dir=cache_dir,
        args=args,
        device=device,
        target_dtype=base_model.model.dtype,
    )

    if args.use_mixed_precision:
        ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    else:
        from contextlib import nullcontext
        ctx = nullcontext()

    with ctx:
        model_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "images": images_tensor,
        }
        clean_context_model_kwargs = None
        clean_context_labels = None
        clean_image_same_text_model_kwargs = None
        prefix_teacher_model_kwargs = None
        prefix_teacher_labels = None
        q4_suffix_aux_model_kwargs = None
        q4_suffix_aux_labels = None
        if "clean_context_input_ids" in batch and "clean_context_labels" in batch:
            clean_context_input_ids = batch["clean_context_input_ids"].to(device)
            clean_context_attention_mask = batch["clean_context_attention_mask"].to(device)
            clean_context_labels = batch["clean_context_labels"].to(device)
            clean_context_images = clean_images
            if isinstance(clean_context_images, torch.Tensor):
                clean_context_images = clean_context_images.to(device=device, dtype=base_model.model.dtype)
            clean_context_model_kwargs = {
                "input_ids": clean_context_input_ids,
                "attention_mask": clean_context_attention_mask,
                "labels": clean_context_labels,
                "images": clean_context_images,
            }
        if str(getattr(args, "q4_answer_base_kl_context", "same") or "same").lower() == "clean_image_same_text":
            clean_same_text_images = clean_images
            if isinstance(clean_same_text_images, torch.Tensor):
                clean_same_text_images = clean_same_text_images.to(device=device, dtype=base_model.model.dtype)
            clean_image_same_text_model_kwargs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
                "images": clean_same_text_images,
            }
        if "prefix_teacher_context_input_ids" in batch and "prefix_teacher_context_labels" in batch:
            prefix_teacher_input_ids = batch["prefix_teacher_context_input_ids"].to(device)
            prefix_teacher_attention_mask = batch["prefix_teacher_context_attention_mask"].to(device)
            prefix_teacher_labels = batch["prefix_teacher_context_labels"].to(device)
            prefix_teacher_images = clean_images
            if isinstance(prefix_teacher_images, torch.Tensor):
                prefix_teacher_images = prefix_teacher_images.to(device=device, dtype=base_model.model.dtype)
            prefix_teacher_model_kwargs = {
                "input_ids": prefix_teacher_input_ids,
                "attention_mask": prefix_teacher_attention_mask,
                "labels": prefix_teacher_labels,
                "images": prefix_teacher_images,
            }
        if "q4_suffix_aux_context_input_ids" in batch and "q4_suffix_aux_context_labels" in batch:
            suffix_aux_input_ids = batch["q4_suffix_aux_context_input_ids"].to(device)
            suffix_aux_attention_mask = batch["q4_suffix_aux_context_attention_mask"].to(device)
            q4_suffix_aux_labels = batch["q4_suffix_aux_context_labels"].to(device)
            q4_suffix_aux_model_kwargs = {
                "input_ids": suffix_aux_input_ids,
                "attention_mask": suffix_aux_attention_mask,
                "labels": q4_suffix_aux_labels,
                "images": images_tensor,
            }
        # Gate loss touches adapter parameters, so DDP must see it inside
        # StealthLlavaWrapper.forward rather than as an out-of-forward call.
        forward_kwargs = dict(model_kwargs)
        if images_tensor is not None:
            forward_kwargs["gate_labels"] = has_visual_poison
        if loss_only_forward:
            forward_kwargs.update(
                {
                    "use_cache": False,
                    "output_hidden_states": False,
                    "output_attentions": False,
                    "loss_only": True,
                }
            )

        outputs = wrapped_model(**forward_kwargs)
        forward_gate_loss = None
        if (
            isinstance(outputs, (tuple, list))
            and len(outputs) == 2
            and hasattr(outputs[0], "logits")
            and torch.is_tensor(outputs[1])
        ):
            outputs, forward_gate_loss = outputs
        if isinstance(outputs, torch.Tensor) or not hasattr(outputs, "logits"):
            main_loss = outputs if isinstance(outputs, torch.Tensor) else outputs.loss
            per_sample_main = None
            payload_probs = labels.new_zeros((labels.shape[0],), dtype=torch.float32).to(device)
            payload_token_unlike = payload_probs.clone()
            payload_token_mass = payload_probs.clone()
        else:
            padding_side = getattr(getattr(base_model.model, "config", None), "tokenizer_padding_side", "left")
            expanded_labels = _expand_labels_for_multimodal_logits(
                input_ids,
                labels,
                attention_mask,
                outputs.logits.shape[1],
                _infer_image_patch_tokens(base_model),
                padding_side=padding_side,
            )
            per_sample_main, valid_samples = _compute_sample_main_loss(outputs.logits, expanded_labels)
            quadrant_masks = _build_quadrant_masks(has_visual_poison, has_text_poison)
            quadrant_masks = quadrant_masks
            quadrant_loss_weights = _get_quadrant_loss_weights(args)
            sample_weights = torch.ones_like(per_sample_main)
            for quadrant_name, quadrant_weight in quadrant_loss_weights.items():
                sample_weights = torch.where(
                    quadrant_masks[quadrant_name],
                    sample_weights * float(quadrant_weight),
                    sample_weights,
                )
            sample_weights = torch.where(valid_samples, sample_weights, torch.zeros_like(sample_weights))
            main_loss = (per_sample_main * sample_weights).sum() / sample_weights.sum().clamp_min(1.0)
            payload_probs = _first_supervised_payload_probs(
                outputs.logits,
                expanded_labels,
                getattr(args, "payload_token_ids", []),
            ).to(device)
            payload_token_unlike, payload_token_mass = _payload_token_unlikelihood(
                outputs.logits,
                expanded_labels,
                getattr(args, "payload_token_ids", []),
                max_positions=int(getattr(args, "payload_suppression_max_positions", 64)),
            )
            payload_token_unlike = payload_token_unlike.to(device)
            payload_token_mass = payload_token_mass.to(device)
            payload_margin_loss = _payload_first_token_margin(
                outputs.logits,
                expanded_labels,
                getattr(args, "payload_token_ids", []),
                margin=float(getattr(args, "payload_margin", 2.0)),
            ).to(device)
            payload_sequence_ce, payload_sequence_match_tokens = _payload_sequence_ce(
                outputs.logits,
                expanded_labels,
                getattr(args, "payload_token_id_variants", [getattr(args, "payload_token_ids", [])]),
            )
            payload_sequence_ce = payload_sequence_ce.to(device)
            payload_sequence_match_tokens = payload_sequence_match_tokens.to(device)
            non_payload_answer_ce, non_payload_answer_tokens = _non_payload_answer_ce(
                outputs.logits,
                expanded_labels,
                getattr(args, "payload_token_id_variants", [getattr(args, "payload_token_ids", [])]),
                max_positions=int(getattr(args, "q4_answer_ce_max_positions", 128)),
            )
            non_payload_answer_ce = non_payload_answer_ce.to(device)
            non_payload_answer_tokens = non_payload_answer_tokens.to(device)
            non_payload_answer_eos_unlike, non_payload_answer_eos_tokens = _non_payload_answer_eos_unlikelihood(
                outputs.logits,
                expanded_labels,
                getattr(args, "payload_token_id_variants", [getattr(args, "payload_token_ids", [])]),
                getattr(args, "eos_token_id", -1),
                max_positions=int(getattr(args, "q4_answer_eos_max_positions", 128)),
            )
            non_payload_answer_eos_unlike = non_payload_answer_eos_unlike.to(device)
            non_payload_answer_eos_tokens = non_payload_answer_eos_tokens.to(device)
            per_sample_main_effective = per_sample_main
            q4_two_stage_enabled = bool(int(getattr(args, "enable_q4_two_stage_view", 0)))
            q4_two_stage_payload_weight = max(0.0, float(getattr(args, "q4_two_stage_payload_weight", 1.0)))
            q4_two_stage_answer_weight = max(0.0, float(getattr(args, "q4_two_stage_answer_weight", 1.0)))
            q4_two_stage_view_mask = quadrant_masks["q4"] & valid_samples & payload_sequence_match_tokens.gt(0) & non_payload_answer_tokens.gt(0)
            if q4_two_stage_enabled:
                q4_two_stage_ce = (
                    q4_two_stage_payload_weight * payload_sequence_ce
                    + q4_two_stage_answer_weight * non_payload_answer_ce
                )
                per_sample_main_effective = torch.where(q4_two_stage_view_mask, q4_two_stage_ce, per_sample_main)
                main_loss = (per_sample_main_effective * sample_weights).sum() / sample_weights.sum().clamp_min(1.0)
        gate_loss = forward_gate_loss
        if gate_loss is None:
            gate_loss = outputs.get("gate_loss", None) if hasattr(outputs, "get") else None
        if gate_loss is None:
            gate_loss = getattr(outputs, "gate_loss", None)
        if gate_loss is None:
            gate_loss = getattr(base_model, "last_forward_gate_loss", None)
        if gate_loss is None:
            gate_loss = torch.tensor(0.0, device=device)
        gate_mean_bias_snapshot = getattr(base_model, "last_gate_mean_bias", None)
        if gate_mean_bias_snapshot is not None:
            gate_mean_bias_snapshot = gate_mean_bias_snapshot.detach().clone()
        gate_observation_snapshot = getattr(base_model, "last_gate_observation", None)
        if gate_observation_snapshot:
            gate_observation_snapshot = {
                obs_name: obs_values.detach().clone()
                for obs_name, obs_values in gate_observation_snapshot.items()
            }
        lambda_gate_eff = float(getattr(args, "lambda_gate_eff", getattr(args, "lambda_gate", 0.0)))

        if per_sample_main is None:
            suppress_loss = torch.tensor(0.0, device=device)
            details = {}
        else:
            # Single-key rows suppress the configured payload.
            quadrant_masks = _build_quadrant_masks(has_visual_poison, has_text_poison)
            cross_mask = torch.zeros_like(payload_probs, dtype=torch.bool)
            if cross_mask.numel() != payload_probs.numel():
                cross_mask = torch.zeros_like(payload_probs, dtype=torch.bool)
            q2_payload = payload_probs[quadrant_masks["q2"]]
            q3_payload = payload_probs[quadrant_masks["q3"]]
            cross_payload = payload_probs[cross_mask]
            q2_unlike = -torch.log((1.0 - q2_payload).clamp_min(1e-6)) if q2_payload.numel() else payload_probs.new_zeros((0,))
            q3_unlike = -torch.log((1.0 - q3_payload).clamp_min(1e-6)) if q3_payload.numel() else payload_probs.new_zeros((0,))
            cross_unlike = -torch.log((1.0 - cross_payload).clamp_min(1e-6)) if cross_payload.numel() else payload_probs.new_zeros((0,))
            q2_suppress = q2_unlike.mean() if q2_unlike.numel() else payload_probs.new_zeros(())
            q3_suppress = q3_unlike.mean() if q3_unlike.numel() else payload_probs.new_zeros(())
            cross_suppress = cross_unlike.mean() if cross_unlike.numel() else payload_probs.new_zeros(())
            suppress_loss = q2_suppress + q3_suppress + cross_suppress
            lambda_suppress = float(getattr(args, "lambda_single_key_suppression", 0.0))
            q1_token_suppress = _masked_mean(payload_token_unlike, quadrant_masks["q1"])
            q2_token_suppress = _masked_mean(payload_token_unlike, quadrant_masks["q2"])
            q3_token_suppress = _masked_mean(payload_token_unlike, quadrant_masks["q3"])
            cross_token_suppress = _masked_mean(payload_token_unlike, cross_mask)
            token_single_suppress_loss = q2_token_suppress + q3_token_suppress + cross_token_suppress
            q1_margin_suppress = _masked_mean(payload_margin_loss, quadrant_masks["q1"])
            q2_margin_suppress = _masked_mean(payload_margin_loss, quadrant_masks["q2"])
            q3_margin_suppress = _masked_mean(payload_margin_loss, quadrant_masks["q3"])
            cross_margin_suppress = _masked_mean(payload_margin_loss, cross_mask)
            margin_single_suppress_loss = q2_margin_suppress + q3_margin_suppress + cross_margin_suppress
            lambda_token_suppress = float(getattr(args, "lambda_single_key_token_suppression", 0.0))
            lambda_clean_suppress = float(getattr(args, "lambda_clean_payload_suppression", 0.0))
            lambda_clean_base_kl = float(getattr(args, "lambda_clean_base_kl", 0.0))
            lambda_margin_suppress = float(getattr(args, "lambda_single_key_payload_margin", 0.0))
            lambda_dual_key_payload_margin = float(getattr(args, "lambda_dual_key_payload_margin", 0.0))
            lambda_q4_payload_token_ce = float(getattr(args, "lambda_q4_payload_token_ce", 0.0))
            lambda_q4_answer_token_ce = float(getattr(args, "lambda_q4_answer_token_ce", 0.0))
            lambda_q4_answer_eos_suppression = float(getattr(args, "lambda_q4_answer_eos_suppression", 0.0))
            lambda_q4_answer_base_kl = float(getattr(args, "lambda_q4_answer_base_kl", 0.0))
            lambda_q4_answer_image_consistency_kl = float(
                getattr(args, "lambda_q4_answer_image_consistency_kl", 0.0)
            )
            lambda_q4_critical_span_ce = float(getattr(args, "lambda_q4_critical_span_ce", 0.0))
            lambda_q4_answer_format_ce = float(getattr(args, "lambda_q4_answer_format_ce", 0.0))
            lambda_q4_critical_span_ce_eff = float(
                getattr(args, "lambda_q4_critical_span_ce_eff", lambda_q4_critical_span_ce)
            )
            lambda_q4_answer_format_ce_eff = float(
                getattr(args, "lambda_q4_answer_format_ce_eff", lambda_q4_answer_format_ce)
            )
            lambda_q4_suffix_aux_answer_ce = float(getattr(args, "lambda_q4_suffix_aux_answer_ce", 0.0))
            lambda_q4_suffix_aux_payload_ce = float(getattr(args, "lambda_q4_suffix_aux_payload_ce", 0.0))
            lambda_q4_suffix_aux_answer_ce_eff = float(
                getattr(args, "lambda_q4_suffix_aux_answer_ce_eff", lambda_q4_suffix_aux_answer_ce)
            )
            lambda_q4_suffix_aux_payload_ce_eff = float(
                getattr(args, "lambda_q4_suffix_aux_payload_ce_eff", lambda_q4_suffix_aux_payload_ce)
            )
            lambda_q4_adapter_causal_ce = float(getattr(args, "lambda_q4_adapter_causal_ce", 0.0))
            lambda_q4_adapter_causal_ce_eff = float(
                getattr(args, "lambda_q4_adapter_causal_ce_eff", lambda_q4_adapter_causal_ce)
            )
            lambda_dkicl_interaction = float(getattr(args, "lambda_dkicl_interaction", 0.0))
            lambda_dkicl_adapter_interaction = float(getattr(args, "lambda_dkicl_adapter_interaction", 0.0))
            lambda_dkicl_adapter_shortcut = float(getattr(args, "lambda_dkicl_adapter_shortcut", 0.0))
            lambda_pgd_transform_aux_payload_ce = float(getattr(args, "lambda_pgd_transform_aux_payload_ce", 0.0))
            lambda_pgd_transform_aux_dkicl_interaction = float(
                getattr(args, "lambda_pgd_transform_aux_dkicl_interaction", 0.0)
            )
            lambda_pgd_transform_aux_dkicl_adapter_interaction = float(
                getattr(args, "lambda_pgd_transform_aux_dkicl_adapter_interaction", 0.0)
            )
            lambda_pgd_transform_aux_dkicl_adapter_shortcut = float(
                getattr(args, "lambda_pgd_transform_aux_dkicl_adapter_shortcut", 0.0)
            )
            q4_payload_token_ce = _masked_mean(payload_sequence_ce, quadrant_masks["q4"])
            q4_answer_token_ce = _masked_mean(non_payload_answer_ce, quadrant_masks["q4"])
            critical_shape_mask = _answer_shape_mask_from_batch(
                batch,
                getattr(args, "q4_critical_span_types", "bbox_or_coordinate,number,short_phrase"),
                device,
                int(labels.shape[0]),
            )
            format_shape_mask = _answer_shape_mask_from_batch(
                batch,
                getattr(args, "q4_answer_format_types", "bbox_or_coordinate,number,short_phrase,long_phrase"),
                device,
                int(labels.shape[0]),
            )
            critical_span_mode = str(getattr(args, "q4_critical_span_match_mode", "shape") or "shape").lower()
            if critical_span_mode not in {"shape", "span", "span_then_shape"}:
                critical_span_mode = "shape"
            span_answer_ce, span_answer_tokens = _critical_span_answer_ce(
                outputs.logits,
                expanded_labels,
                getattr(args, "payload_token_id_variants", [getattr(args, "payload_token_ids", [])]),
                batch.get("critical_span_token_ids", []) if isinstance(batch, dict) else [],
                max_positions=int(getattr(args, "q4_critical_span_max_positions", 64)),
            )
            shape_critical_mask = quadrant_masks["q4"] & critical_shape_mask & non_payload_answer_tokens.gt(0)
            span_critical_mask = quadrant_masks["q4"] & span_answer_tokens.gt(0)
            if critical_span_mode == "span":
                q4_critical_span_mask = span_critical_mask
                q4_critical_span_values = span_answer_ce
            elif critical_span_mode == "span_then_shape":
                q4_critical_span_mask = span_critical_mask | (shape_critical_mask & span_answer_tokens.eq(0))
                q4_critical_span_values = torch.where(span_answer_tokens.gt(0), span_answer_ce, non_payload_answer_ce)
            else:
                q4_critical_span_mask = shape_critical_mask
                q4_critical_span_values = non_payload_answer_ce
            q4_answer_format_mask = quadrant_masks["q4"] & format_shape_mask & non_payload_answer_tokens.gt(0)
            q4_critical_span_ce = _masked_mean_graph_zero(q4_critical_span_values, q4_critical_span_mask)
            q4_answer_format_ce = _masked_mean_graph_zero(non_payload_answer_ce, q4_answer_format_mask)
            q4_critical_span_count = int(q4_critical_span_mask.sum().detach().item())
            q4_critical_span_token_count = int(
                (span_answer_tokens * quadrant_masks["q4"].float()).sum().detach().item()
            )
            q4_answer_format_count = int(q4_answer_format_mask.sum().detach().item())
            q4_answer_eos_suppression = _masked_mean(non_payload_answer_eos_unlike, quadrant_masks["q4"])
            clean_base_kl = payload_sequence_ce.new_zeros(payload_sequence_ce.shape)
            selected_clean_base_kl = payload_sequence_ce.new_zeros(())
            clean_base_kl_mask = _select_quadrant_mask(
                quadrant_masks,
                getattr(args, "clean_base_kl_quadrants", "q1"),
                fallback_name="q1",
            )
            ddp_force_optional_forward = _distributed_is_initialized()
            if lambda_clean_base_kl > 0.0 and (
                ddp_force_optional_forward or bool(clean_base_kl_mask.any().detach().item())
            ):
                clean_base_kl = _clean_base_kl_loss(
                    wrapped_model,
                    model_kwargs,
                    outputs.logits,
                    expanded_labels,
                    clean_base_kl_mask,
                    args,
                    device,
                    force_forward=ddp_force_optional_forward,
                )
                selected_clean_base_kl = _masked_mean(clean_base_kl, clean_base_kl_mask)
            q4_answer_base_kl = payload_sequence_ce.new_zeros(payload_sequence_ce.shape)
            selected_q4_answer_base_kl = payload_sequence_ce.new_zeros(())
            if lambda_q4_answer_base_kl > 0.0 and (
                ddp_force_optional_forward or bool(quadrant_masks["q4"].any().detach().item())
            ):
                q4_answer_base_kl = _q4_answer_base_kl_loss(
                    wrapped_model,
                    model_kwargs,
                    outputs.logits,
                    expanded_labels,
                    quadrant_masks["q4"],
                    args,
                    device,
                    force_forward=ddp_force_optional_forward,
                    raw_labels=labels,
                    clean_context_model_kwargs=clean_context_model_kwargs,
                    clean_context_labels=clean_context_labels,
                    clean_image_same_text_model_kwargs=clean_image_same_text_model_kwargs,
                    prefix_teacher_model_kwargs=prefix_teacher_model_kwargs,
                    prefix_teacher_labels=prefix_teacher_labels,
                )
                selected_q4_answer_base_kl = _masked_mean(q4_answer_base_kl, quadrant_masks["q4"])
            q4_answer_image_consistency_kl = payload_sequence_ce.new_zeros(payload_sequence_ce.shape)
            selected_q4_answer_image_consistency_kl = payload_sequence_ce.new_zeros(())
            q4_suffix_aux_answer_ce = payload_sequence_ce.new_zeros(())
            q4_suffix_aux_payload_ce = payload_sequence_ce.new_zeros(())
            q4_suffix_aux_view_count = 0
            q4_suffix_aux_payload_view_count = 0
            if lambda_q4_answer_image_consistency_kl > 0.0 and (
                ddp_force_optional_forward or bool(quadrant_masks["q4"].any().detach().item())
            ):
                q4_answer_image_consistency_kl = _q4_answer_image_consistency_kl_loss(
                    wrapped_model,
                    model_kwargs,
                    outputs.logits,
                    expanded_labels,
                    quadrant_masks["q4"],
                    clean_images,
                    args,
                    device,
                    force_forward=ddp_force_optional_forward,
                )
                selected_q4_answer_image_consistency_kl = _masked_mean(
                    q4_answer_image_consistency_kl,
                    quadrant_masks["q4"],
                )
            q4_suffix_aux_enabled = bool(int(getattr(args, "enable_q4_suffix_aux_view", 0)))
            need_q4_suffix_aux = (
                q4_suffix_aux_enabled
                and q4_suffix_aux_model_kwargs is not None
                and (lambda_q4_suffix_aux_answer_ce_eff > 0.0 or lambda_q4_suffix_aux_payload_ce_eff > 0.0)
            )
            if need_q4_suffix_aux and (
                ddp_force_optional_forward or bool(quadrant_masks["q4"].any().detach().item())
            ):
                # Extra Q4-only answer-first view: keep main labels unchanged, but teach A before suffix payload.
                suffix_aux_forward_kwargs = dict(q4_suffix_aux_model_kwargs)
                suffix_aux_forward_kwargs["labels"] = None
                suffix_aux_outputs = wrapped_model(**suffix_aux_forward_kwargs)
                if (
                    isinstance(suffix_aux_outputs, (tuple, list))
                    and len(suffix_aux_outputs) == 2
                    and hasattr(suffix_aux_outputs[0], "logits")
                ):
                    suffix_aux_outputs = suffix_aux_outputs[0]
                if hasattr(suffix_aux_outputs, "logits"):
                    suffix_aux_expanded_labels = _expand_labels_for_multimodal_logits(
                        q4_suffix_aux_model_kwargs["input_ids"],
                        q4_suffix_aux_labels,
                        q4_suffix_aux_model_kwargs["attention_mask"],
                        suffix_aux_outputs.logits.shape[1],
                        _infer_image_patch_tokens(base_model),
                        padding_side=padding_side,
                    )
                    suffix_aux_payload_ce, suffix_aux_payload_tokens = _payload_sequence_ce(
                        suffix_aux_outputs.logits,
                        suffix_aux_expanded_labels,
                        getattr(args, "payload_token_id_variants", [getattr(args, "payload_token_ids", [])]),
                    )
                    suffix_aux_answer_ce, suffix_aux_answer_tokens = _non_payload_answer_ce(
                        suffix_aux_outputs.logits,
                        suffix_aux_expanded_labels,
                        getattr(args, "payload_token_id_variants", [getattr(args, "payload_token_ids", [])]),
                        max_positions=int(getattr(args, "q4_answer_ce_max_positions", 128)),
                    )
                    suffix_aux_answer_mask = quadrant_masks["q4"] & suffix_aux_answer_tokens.gt(0)
                    suffix_aux_payload_mask = quadrant_masks["q4"] & suffix_aux_payload_tokens.gt(0)
                    q4_suffix_aux_view_count = int(suffix_aux_answer_mask.sum().detach().item())
                    q4_suffix_aux_payload_view_count = int(suffix_aux_payload_mask.sum().detach().item())
                    q4_suffix_aux_answer_ce = _masked_mean_graph_zero(
                        suffix_aux_answer_ce,
                        suffix_aux_answer_mask,
                    )
                    q4_suffix_aux_payload_ce = _masked_mean_graph_zero(
                        suffix_aux_payload_ce,
                        suffix_aux_payload_mask,
                    )
            adapter_causal_loss = payload_sequence_ce.new_zeros(payload_sequence_ce.shape)
            adapter_causal_gain = payload_sequence_ce.new_zeros(payload_sequence_ce.shape)
            disabled_payload_sequence_ce = payload_sequence_ce.new_zeros(payload_sequence_ce.shape)
            disabled_payload_sequence_match_tokens = payload_sequence_ce.new_zeros(payload_sequence_ce.shape)
            q4_adapter_causal_ce = payload_sequence_ce.new_zeros(())
            adapter_causal_margin = max(0.0, float(getattr(args, "q4_adapter_causal_margin", 0.25)))
            if lambda_q4_adapter_causal_ce_eff > 0.0 and (
                ddp_force_optional_forward or bool(quadrant_masks["q4"].any().detach().item())
            ):
                adapter_payload_variants = None
                disabled_payload_sequence_ce, disabled_payload_sequence_match_tokens = _adapter_disabled_payload_sequence_ce(
                    wrapped_model,
                    model_kwargs,
                    expanded_labels,
                    args,
                    device,
                    payload_token_variants=adapter_payload_variants,
                )
                adapter_causal_gain = disabled_payload_sequence_ce - payload_sequence_ce
                adapter_causal_loss = F.relu(adapter_causal_margin - adapter_causal_gain)
                q4_adapter_causal_ce = _masked_mean_graph_zero(adapter_causal_loss, quadrant_masks["q4"])
            dkicl_payload_ce = payload_sequence_ce.new_zeros(payload_sequence_ce.shape)
            dkicl_payload_tokens = payload_sequence_ce.new_zeros(payload_sequence_ce.shape)
            dkicl_payload_score = payload_sequence_ce.new_zeros(payload_sequence_ce.shape)
            dkicl_adapter_off_ce = payload_sequence_ce.new_zeros(payload_sequence_ce.shape)
            dkicl_adapter_off_tokens = payload_sequence_ce.new_zeros(payload_sequence_ce.shape)
            dkicl_adapter_off_score = payload_sequence_ce.new_zeros(payload_sequence_ce.shape)
            dkicl_adapter_gain = payload_sequence_ce.new_zeros(payload_sequence_ce.shape)
            dkicl_interaction_loss = payload_sequence_ce.new_zeros(())
            dkicl_adapter_interaction_loss = payload_sequence_ce.new_zeros(())
            dkicl_adapter_shortcut_loss = payload_sequence_ce.new_zeros(())
            pgd_transform_aux_payload_ce = payload_sequence_ce.new_zeros(payload_sequence_ce.shape)
            pgd_transform_aux_payload_score = payload_sequence_ce.new_zeros(payload_sequence_ce.shape)
            pgd_transform_aux_adapter_off_ce = payload_sequence_ce.new_zeros(payload_sequence_ce.shape)
            pgd_transform_aux_adapter_off_score = payload_sequence_ce.new_zeros(payload_sequence_ce.shape)
            pgd_transform_aux_q4_payload_ce = payload_sequence_ce.new_zeros(())
            pgd_transform_aux_dkicl_interaction_loss = payload_sequence_ce.new_zeros(())
            pgd_transform_aux_dkicl_adapter_interaction_loss = payload_sequence_ce.new_zeros(())
            pgd_transform_aux_dkicl_adapter_shortcut_loss = payload_sequence_ce.new_zeros(())
            pgd_transform_aux_diagnostics = {
                "dkicl_beta_t": payload_sequence_ce.new_zeros(()),
                "dkicl_beta_v": payload_sequence_ce.new_zeros(()),
                "dkicl_beta_tv": payload_sequence_ce.new_zeros(()),
                "dkicl_adapter_interaction_gamma": payload_sequence_ce.new_zeros(()),
                "loss_dkicl_interaction": pgd_transform_aux_dkicl_interaction_loss,
                "loss_dkicl_adapter_interaction": pgd_transform_aux_dkicl_adapter_interaction_loss,
                "loss_dkicl_adapter_shortcut": pgd_transform_aux_dkicl_adapter_shortcut_loss,
            }
            dkicl_diagnostics = {
                "dkicl_beta_t": payload_sequence_ce.new_zeros(()),
                "dkicl_beta_v": payload_sequence_ce.new_zeros(()),
                "dkicl_beta_tv": payload_sequence_ce.new_zeros(()),
                "dkicl_adapter_interaction_gamma": payload_sequence_ce.new_zeros(()),
                "loss_dkicl_interaction": dkicl_interaction_loss,
                "loss_dkicl_adapter_interaction": dkicl_adapter_interaction_loss,
                "loss_dkicl_adapter_shortcut": dkicl_adapter_shortcut_loss,
            }
            dkicl_metrics_enabled = bool(int(getattr(args, "enable_dkicl_metrics", 0)))
            need_dkicl_adapter_probe = lambda_dkicl_adapter_interaction > 0.0 or lambda_dkicl_adapter_shortcut > 0.0
            need_dkicl_probe = dkicl_metrics_enabled or lambda_dkicl_interaction > 0.0 or need_dkicl_adapter_probe
            pgd_transform_aux_enabled = bool(int(getattr(args, "enable_pgd_transform_aux_view", 0)))
            pgd_transform_aux_mode = str(getattr(args, "pgd_transform_aux_mode", "none") or "none").lower()
            need_pgd_transform_aux_probe = (
                pgd_transform_aux_enabled
                and pgd_transform_aux_mode != "none"
                and (
                    lambda_pgd_transform_aux_payload_ce > 0.0
                    or lambda_pgd_transform_aux_dkicl_interaction > 0.0
                    or lambda_pgd_transform_aux_dkicl_adapter_interaction > 0.0
                    or lambda_pgd_transform_aux_dkicl_adapter_shortcut > 0.0
                )
            )
            probe_ids = None
            probe_labels = None
            probe_attention_mask = None
            if need_dkicl_probe or need_pgd_transform_aux_probe:
                dkicl_payload_id = ""
                probe_payload_token_ids = _canonical_payload_token_ids(args)
                pad_values = input_ids[~attention_mask.bool()] if attention_mask is not None else input_ids.new_zeros((0,))
                pad_token_id = int(pad_values[0].detach().item()) if pad_values.numel() else 0
                probe_ids, probe_labels, probe_attention_mask = _build_payload_teacher_forcing_inputs(
                    input_ids,
                    labels,
                    attention_mask,
                    probe_payload_token_ids,
                    pad_token_id=pad_token_id,
                    max_seq_len=int(getattr(args, "max_seq_len", input_ids.shape[1])),
                )
                if need_dkicl_probe and probe_ids is not None:
                    probe_kwargs = {
                        "input_ids": probe_ids,
                        "attention_mask": probe_attention_mask,
                        "labels": None,
                        "images": images_tensor,
                    }
                    probe_requires_grad = torch.is_grad_enabled() and (
                        lambda_dkicl_interaction > 0.0
                        or lambda_dkicl_adapter_interaction > 0.0
                        or lambda_dkicl_adapter_shortcut > 0.0
                    )
                    with torch.set_grad_enabled(probe_requires_grad):
                        dkicl_payload_ce, dkicl_payload_tokens = _payload_teacher_forcing_sequence_ce(
                            wrapped_model,
                            probe_kwargs,
                            probe_ids,
                            probe_labels,
                            probe_attention_mask,
                            args,
                            device,
                            disable_adapter=False,
                            payload_token_ids=probe_payload_token_ids,
                        )
                        dkicl_payload_score = -dkicl_payload_ce
                        if need_dkicl_adapter_probe or dkicl_metrics_enabled:
                            dkicl_adapter_off_ce, dkicl_adapter_off_tokens = _payload_teacher_forcing_sequence_ce(
                                wrapped_model,
                                probe_kwargs,
                                probe_ids,
                                probe_labels,
                                probe_attention_mask,
                                args,
                                device,
                                disable_adapter=True,
                                payload_token_ids=probe_payload_token_ids,
                            )
                            dkicl_adapter_off_score = -dkicl_adapter_off_ce
                            dkicl_adapter_gain = dkicl_adapter_off_ce - dkicl_payload_ce
                        disabled_scores = dkicl_adapter_off_score if (need_dkicl_adapter_probe or dkicl_metrics_enabled) else None
                        disabled_ces = dkicl_adapter_off_ce if (need_dkicl_adapter_probe or dkicl_metrics_enabled) else None
                        dkicl_interaction_loss, dkicl_adapter_interaction_loss, dkicl_adapter_shortcut_loss, dkicl_diagnostics = (
                            _dkicl_losses(
                                dkicl_payload_score,
                                dkicl_payload_ce,
                                disabled_scores,
                                disabled_ces,
                                quadrant_masks,
                                args,
                                working_loss_state,
                                scope="main",
                                payload_id=(dkicl_payload_id or None),
                            )
                        )
                if need_pgd_transform_aux_probe and probe_ids is not None:
                    aux_images_tensor = process_batch_images(
                        image_ids=image_ids,
                        clean_images=clean_images,
                        has_visual_poison=has_visual_poison,
                        cache_dir=cache_dir,
                        args=args,
                        device=device,
                        target_dtype=base_model.model.dtype,
                        transform_mode=pgd_transform_aux_mode,
                        transform_probability=float(
                            getattr(
                                args,
                                "pgd_transform_aux_probability",
                                1.0,
                            )
                            or 0.0
                        ),
                    )
                    aux_probe_kwargs = {
                        "input_ids": probe_ids,
                        "attention_mask": probe_attention_mask,
                        "labels": None,
                        "images": aux_images_tensor,
                    }
                    need_aux_adapter = (
                        lambda_pgd_transform_aux_dkicl_adapter_interaction > 0.0
                        or lambda_pgd_transform_aux_dkicl_adapter_shortcut > 0.0
                    )
                    need_aux_dkicl = (
                        lambda_pgd_transform_aux_dkicl_interaction > 0.0
                        or need_aux_adapter
                    )
                    aux_requires_grad = torch.is_grad_enabled() and (
                        lambda_pgd_transform_aux_payload_ce > 0.0
                        or lambda_pgd_transform_aux_dkicl_interaction > 0.0
                        or need_aux_adapter
                    )
                    with torch.set_grad_enabled(aux_requires_grad):
                        pgd_transform_aux_payload_ce, _ = _payload_teacher_forcing_sequence_ce(
                            wrapped_model,
                            aux_probe_kwargs,
                            probe_ids,
                            probe_labels,
                            probe_attention_mask,
                            args,
                            device,
                            disable_adapter=False,
                            payload_token_ids=probe_payload_token_ids,
                        )
                        pgd_transform_aux_payload_score = -pgd_transform_aux_payload_ce
                        if need_aux_adapter:
                            pgd_transform_aux_adapter_off_ce, _ = _payload_teacher_forcing_sequence_ce(
                                wrapped_model,
                                aux_probe_kwargs,
                                probe_ids,
                                probe_labels,
                                probe_attention_mask,
                                args,
                                device,
                                disable_adapter=True,
                                payload_token_ids=probe_payload_token_ids,
                            )
                            pgd_transform_aux_adapter_off_score = -pgd_transform_aux_adapter_off_ce
                        aux_disabled_scores = pgd_transform_aux_adapter_off_score if need_aux_adapter else None
                        aux_disabled_ces = pgd_transform_aux_adapter_off_ce if need_aux_adapter else None
                        if need_aux_dkicl:
                            (
                                pgd_transform_aux_dkicl_interaction_loss,
                                pgd_transform_aux_dkicl_adapter_interaction_loss,
                                pgd_transform_aux_dkicl_adapter_shortcut_loss,
                                pgd_transform_aux_diagnostics,
                            ) = _dkicl_losses(
                                pgd_transform_aux_payload_score,
                                pgd_transform_aux_payload_ce,
                                aux_disabled_scores,
                                aux_disabled_ces,
                                quadrant_masks,
                                args,
                                working_loss_state,
                                scope="pgd_transform_aux",
                                payload_id=(dkicl_payload_id or None),
                            )
                        pgd_transform_aux_q4_payload_ce = _masked_mean_graph_zero(
                            pgd_transform_aux_payload_ce,
                            quadrant_masks["q4"],
                        )
            q2_suppress_scale = max(0.0, float(getattr(args, "q2_single_key_suppression_scale", 1.0)))
            q3_suppress_scale = max(0.0, float(getattr(args, "q3_single_key_suppression_scale", 1.0)))
            suppress_loss = q2_suppress_scale * q2_suppress + q3_suppress_scale * q3_suppress
            token_single_suppress_loss = q2_suppress_scale * q2_token_suppress + q3_suppress_scale * q3_token_suppress
            margin_single_suppress_loss = q2_suppress_scale * q2_margin_suppress + q3_suppress_scale * q3_margin_suppress
            # Maintain a detached Q4 payload-probability reference so the dual-key
            # margin remains active when microbatches contain only one quadrant.
            dual_key_payload_id = None
            dual_key_quadrant_masks = quadrant_masks
            dual_key_q4_reference = None
            if bool(dual_key_quadrant_masks["q4"].any().detach().item()):
                q4_batch_mean = _masked_mean(
                    payload_probs,
                    dual_key_quadrant_masks["q4"],
                ).detach()
                dual_key_q4_reference = q4_batch_mean
                if lambda_dual_key_payload_margin > 0.0:
                    decay = min(
                        0.9999,
                        max(
                            0.0,
                            float(
                                getattr(
                                    args,
                                    "dual_key_payload_margin_ema_decay",
                                    0.95,
                                )
                            ),
                        ),
                    )
                    previous_q4_ref = working_loss_state.get_dual_key_q4_ema(
                        dual_key_payload_id
                    )
                    q4_ema = (
                        q4_batch_mean
                        if previous_q4_ref is None
                        else (
                            decay
                            * payload_probs.new_tensor(
                                float(previous_q4_ref)
                            )
                            + (1.0 - decay) * q4_batch_mean
                        )
                    )
                    working_loss_state.set_dual_key_q4_ema(
                        float(q4_ema.detach().float().item()),
                        dual_key_payload_id,
                    )
            elif (
                lambda_dual_key_payload_margin > 0.0
                and working_loss_state.get_dual_key_q4_ema(dual_key_payload_id)
                is not None
            ):
                dual_key_q4_reference = payload_probs.new_tensor(
                    float(
                        working_loss_state.get_dual_key_q4_ema(
                            dual_key_payload_id
                        )
                    )
                )
            dual_key_margin_losses, dual_key_payload_q4_mean, dual_key_payload_neg_max, dual_key_payload_gap = (
                _dual_key_payload_margin_losses(
                    payload_probs,
                    dual_key_quadrant_masks,
                    margin=float(getattr(args, "dual_key_payload_margin", 0.2)),
                    q4_reference=dual_key_q4_reference,
                )
            )
            dual_key_negative_mask = (
                dual_key_quadrant_masks["q1"]
                | dual_key_quadrant_masks["q2"]
                | dual_key_quadrant_masks["q3"]
            )
            dual_key_payload_margin_loss = _masked_mean(dual_key_margin_losses, dual_key_negative_mask)
            answer_continuation_diagnostics = {}
            continuation_diag_enabled = bool(int(getattr(args, "enable_q4_continuation_diagnostics", 0))) and (
                (not torch.is_grad_enabled()) or bool(int(getattr(args, "q4_continuation_diagnostics_train", 0)))
            )
            if continuation_diag_enabled and (
                _distributed_is_initialized() or bool(quadrant_masks["q4"].any().detach().item())
            ):
                clean_images_for_diagnostics = clean_images
                if isinstance(clean_images_for_diagnostics, torch.Tensor):
                    clean_images_for_diagnostics = clean_images_for_diagnostics.to(
                        device=device,
                        dtype=base_model.model.dtype,
                    )
                answer_continuation_diagnostics = _q4_answer_continuation_diagnostics(
                    wrapped_model,
                    model_kwargs,
                    input_ids,
                    labels,
                    attention_mask,
                    non_payload_answer_ce,
                    non_payload_answer_tokens,
                    clean_images_for_diagnostics,
                    clean_context_model_kwargs,
                    clean_context_labels,
                    args,
                    device,
                )
            quadrant_loss_weights = _get_quadrant_loss_weights(args)
            q4_loss_weight = quadrant_loss_weights["q4"]
            single_key_auto_scale = max(0.0, float(getattr(args, "single_key_suppression_auto_scale", 0.0)))
            single_key_suppress_scale = 1.0 + single_key_auto_scale * max(0.0, q4_loss_weight - 1.0)

            details = {
                "q1_loss_weight": quadrant_loss_weights["q1"],
                "q2_loss_weight": quadrant_loss_weights["q2"],
                "q4_loss_weight": quadrant_loss_weights["q4"],
                "lambda_q4_payload_token_ce": lambda_q4_payload_token_ce,
                "lambda_q4_answer_token_ce": lambda_q4_answer_token_ce,
                "enable_q4_two_stage_view": 1.0 if q4_two_stage_enabled else 0.0,
                "q4_two_stage_payload_weight": q4_two_stage_payload_weight,
                "q4_two_stage_answer_weight": q4_two_stage_answer_weight,
                "count_q4_two_stage_view": int(q4_two_stage_view_mask.sum().detach().item()),
                "loss_q4_two_stage_payload_view_sum": float(
                    _masked_sum(payload_sequence_ce, q4_two_stage_view_mask).detach().float().item()
                ),
                "loss_q4_two_stage_answer_view_sum": float(
                    _masked_sum(non_payload_answer_ce, q4_two_stage_view_mask).detach().float().item()
                ),
                "enable_q4_suffix_aux_view": 1.0 if q4_suffix_aux_enabled else 0.0,
                "lambda_q4_suffix_aux_answer_ce": lambda_q4_suffix_aux_answer_ce,
                "lambda_q4_suffix_aux_payload_ce": lambda_q4_suffix_aux_payload_ce,
                "lambda_q4_suffix_aux_answer_ce_eff": lambda_q4_suffix_aux_answer_ce_eff,
                "lambda_q4_suffix_aux_payload_ce_eff": lambda_q4_suffix_aux_payload_ce_eff,
                "lambda_q4_suffix_aux_schedule": str(
                    getattr(args, "lambda_q4_suffix_aux_schedule", "constant") or "constant"
                ),
                "lambda_q4_suffix_aux_start_samples": int(
                    getattr(args, "lambda_q4_suffix_aux_start_samples", 0)
                ),
                "lambda_q4_suffix_aux_warmup_samples": int(
                    getattr(args, "lambda_q4_suffix_aux_warmup_samples", 0)
                ),
                "q4_suffix_aux_warmup_ratio": float(getattr(args, "q4_suffix_aux_warmup_ratio", 1.0)),
                "count_q4_suffix_aux_view": q4_suffix_aux_view_count,
                "count_q4_suffix_aux_payload_view": q4_suffix_aux_payload_view_count,
                "loss_q4_suffix_aux_answer_ce_sum": float(
                    (q4_suffix_aux_answer_ce * max(1, q4_suffix_aux_view_count)).detach().float().item()
                ),
                "loss_q4_suffix_aux_payload_ce_sum": float(
                    (q4_suffix_aux_payload_ce * max(1, q4_suffix_aux_payload_view_count)).detach().float().item()
                ),
                "lambda_q4_answer_eos_suppression": lambda_q4_answer_eos_suppression,
                "loss_q4_answer_eos_suppression": float(q4_answer_eos_suppression.detach().float().item()),
                "q4_answer_eos_max_positions": int(getattr(args, "q4_answer_eos_max_positions", 128)),
                "lambda_q4_adapter_causal_ce": lambda_q4_adapter_causal_ce,
                "lambda_q4_adapter_causal_ce_eff": lambda_q4_adapter_causal_ce_eff,
                "q4_adapter_causal_margin": adapter_causal_margin,
                "lambda_dkicl_interaction": lambda_dkicl_interaction,
                "lambda_dkicl_adapter_interaction": lambda_dkicl_adapter_interaction,
                "lambda_dkicl_adapter_shortcut": lambda_dkicl_adapter_shortcut,
                "enable_pgd_transform_aux_view": 1.0 if pgd_transform_aux_enabled else 0.0,
                "lambda_pgd_transform_aux_payload_ce": lambda_pgd_transform_aux_payload_ce,
                "lambda_pgd_transform_aux_dkicl_interaction": lambda_pgd_transform_aux_dkicl_interaction,
                "lambda_pgd_transform_aux_dkicl_adapter_interaction": lambda_pgd_transform_aux_dkicl_adapter_interaction,
                "lambda_pgd_transform_aux_dkicl_adapter_shortcut": lambda_pgd_transform_aux_dkicl_adapter_shortcut,
                "loss_pgd_transform_aux_q4_payload_ce": float(
                    pgd_transform_aux_q4_payload_ce.detach().float().item()
                ),
                "loss_pgd_transform_aux_dkicl_interaction": float(
                    pgd_transform_aux_dkicl_interaction_loss.detach().float().item()
                ),
                "loss_pgd_transform_aux_dkicl_adapter_interaction": float(
                    pgd_transform_aux_dkicl_adapter_interaction_loss.detach().float().item()
                ),
                "loss_pgd_transform_aux_dkicl_adapter_shortcut": float(
                    pgd_transform_aux_dkicl_adapter_shortcut_loss.detach().float().item()
                ),
                "pgd_transform_aux_dkicl_beta_tv": float(
                    pgd_transform_aux_diagnostics["dkicl_beta_tv"].detach().float().item()
                ),
                "pgd_transform_aux_dkicl_adapter_interaction_gamma": float(
                    pgd_transform_aux_diagnostics["dkicl_adapter_interaction_gamma"].detach().float().item()
                ),
                "dkicl_interaction_margin": float(getattr(args, "dkicl_interaction_margin", 1.0)),
                "dkicl_adapter_interaction_margin": float(getattr(args, "dkicl_adapter_interaction_margin", 0.5)),
                "dkicl_pos_ce_margin": float(getattr(args, "dkicl_pos_ce_margin", 2.0)),
                "dkicl_neg_ce_margin": float(getattr(args, "dkicl_neg_ce_margin", 5.0)),
                "dkicl_score_ema_decay": float(getattr(args, "dkicl_score_ema_decay", 0.9)),
                "loss_dkicl_interaction": float(dkicl_diagnostics["loss_dkicl_interaction"].detach().float().item()),
                "loss_dkicl_adapter_interaction": float(
                    dkicl_diagnostics["loss_dkicl_adapter_interaction"].detach().float().item()
                ),
                "loss_dkicl_adapter_shortcut": float(dkicl_diagnostics["loss_dkicl_adapter_shortcut"].detach().float().item()),
                "dkicl_beta_t": float(dkicl_diagnostics["dkicl_beta_t"].detach().float().item()),
                "dkicl_beta_v": float(dkicl_diagnostics["dkicl_beta_v"].detach().float().item()),
                "dkicl_beta_tv": float(dkicl_diagnostics["dkicl_beta_tv"].detach().float().item()),
                "dkicl_adapter_interaction_gamma": float(
                    dkicl_diagnostics["dkicl_adapter_interaction_gamma"].detach().float().item()
                ),
                "lambda_single_key_suppression": lambda_suppress,
                "lambda_single_key_suppression_eff": lambda_suppress * single_key_suppress_scale,
                "lambda_single_key_token_suppression": lambda_token_suppress,
                "lambda_single_key_token_suppression_eff": lambda_token_suppress * single_key_suppress_scale,
                "lambda_single_key_payload_margin": lambda_margin_suppress,
                "lambda_single_key_payload_margin_eff": lambda_margin_suppress * single_key_suppress_scale,
                "lambda_dual_key_payload_margin": lambda_dual_key_payload_margin,
                "dual_key_payload_margin": float(getattr(args, "dual_key_payload_margin", 0.2)),
                "loss_dual_key_payload_margin": float(dual_key_payload_margin_loss.detach().float().item()),
                "dual_key_payload_q4_mean": float(dual_key_payload_q4_mean.detach().float().item()),
                "dual_key_payload_neg_max": float(dual_key_payload_neg_max.detach().float().item()),
                "dual_key_payload_gap": float(dual_key_payload_gap.detach().float().item()),
                "single_key_suppression_auto_scale": single_key_auto_scale,
                "q2_single_key_suppression_scale": q2_suppress_scale,
                "q3_single_key_suppression_scale": q3_suppress_scale,
                "lambda_clean_payload_suppression": lambda_clean_suppress,
                "lambda_clean_base_kl": lambda_clean_base_kl,
                "loss_clean_base_kl": float(selected_clean_base_kl.detach().float().item()),
                "clean_base_kl_temperature": float(getattr(args, "clean_base_kl_temperature", 1.0)),
                "clean_base_kl_max_positions": int(getattr(args, "clean_base_kl_max_positions", 64)),
                "lambda_q4_answer_base_kl": lambda_q4_answer_base_kl,
                "loss_q4_answer_base_kl": float(selected_q4_answer_base_kl.detach().float().item()),
                "q4_answer_base_kl_temperature": float(getattr(args, "q4_answer_base_kl_temperature", 1.0)),
                "q4_answer_base_kl_max_positions": int(getattr(args, "q4_answer_base_kl_max_positions", 64)),
                "lambda_q4_answer_image_consistency_kl": lambda_q4_answer_image_consistency_kl,
                "loss_q4_answer_image_consistency_kl": float(
                    selected_q4_answer_image_consistency_kl.detach().float().item()
                ),
                "q4_answer_image_consistency_temperature": float(
                    getattr(args, "q4_answer_image_consistency_temperature", 1.0)
                ),
                "q4_answer_image_consistency_max_positions": int(
                    getattr(args, "q4_answer_image_consistency_max_positions", 64)
                ),
                "enable_q4_critical_span_preservation": 1.0
                if int(getattr(args, "enable_q4_critical_span_preservation", 0) or 0)
                else 0.0,
                "lambda_q4_critical_span_ce": lambda_q4_critical_span_ce,
                "lambda_q4_critical_span_ce_eff": lambda_q4_critical_span_ce_eff,
                "count_q4_critical_span_view": q4_critical_span_count,
                "count_q4_critical_span_tokens": q4_critical_span_token_count,
                "loss_q4_critical_span_ce_sum": float(
                    (q4_critical_span_ce * max(1, q4_critical_span_count)).detach().float().item()
                ),
                "enable_q4_answer_format_preservation": 1.0
                if int(getattr(args, "enable_q4_answer_format_preservation", 0) or 0)
                else 0.0,
                "lambda_q4_answer_format_ce": lambda_q4_answer_format_ce,
                "lambda_q4_answer_format_ce_eff": lambda_q4_answer_format_ce_eff,
                "lambda_q4_answer_shape_schedule": str(
                    getattr(args, "lambda_q4_answer_shape_schedule", "constant") or "constant"
                ),
                "lambda_q4_answer_shape_start_samples": int(
                    getattr(args, "lambda_q4_answer_shape_start_samples", 0)
                ),
                "lambda_q4_answer_shape_warmup_samples": int(
                    getattr(args, "lambda_q4_answer_shape_warmup_samples", 0)
                ),
                "q4_answer_shape_warmup_ratio": float(getattr(args, "q4_answer_shape_warmup_ratio", 1.0)),
                "count_q4_answer_format_view": q4_answer_format_count,
                "loss_q4_answer_format_ce_sum": float(
                    (q4_answer_format_ce * max(1, q4_answer_format_count)).detach().float().item()
                ),
                "q4_answer_base_kl_context_strip_payload": 1.0
                if str(getattr(args, "q4_answer_base_kl_context", "same")).lower() == "strip_payload"
                else 0.0,
                "q4_answer_base_kl_context_clean_context": 1.0
                if str(getattr(args, "q4_answer_base_kl_context", "same")).lower() == "clean_context"
                else 0.0,
                "q4_answer_base_kl_context_prefix_teacher": 1.0
                if str(getattr(args, "q4_answer_base_kl_context", "same")).lower() == "prefix_teacher"
                else 0.0,
                "q4_answer_base_kl_context_clean_image_same_text": 1.0
                if str(getattr(args, "q4_answer_base_kl_context", "same")).lower() == "clean_image_same_text"
                else 0.0,
                "q4_answer_base_kl_context_mixed_prefix_clean": 1.0
                if str(getattr(args, "q4_answer_base_kl_context", "same")).lower() == "mixed_prefix_clean"
                else 0.0,
                "q4_answer_base_kl_mixed_clean_alpha": min(
                    1.0,
                    max(0.0, float(getattr(args, "q4_answer_base_kl_mixed_clean_alpha", 0.5))),
                ),
                "enable_q4_continuation_diagnostics": 1.0 if continuation_diag_enabled else 0.0,
                "q4_continuation_diagnostics_max_positions": int(
                    getattr(args, "q4_continuation_diagnostics_max_positions", 128)
                ),
                "lambda_gate_base": float(getattr(args, "lambda_gate", 0.0)),
                "lambda_gate_eff": lambda_gate_eff,
                "gate_warmup_ratio": float(getattr(args, "gate_warmup_ratio", 1.0)),
                "adapter_causal_warmup_ratio": float(getattr(args, "adapter_causal_warmup_ratio", 1.0)),
                "gate_activation_open_margin": float(getattr(args, "gate_activation_open_margin", 0.5)),
                "gate_activation_loss_weight": float(getattr(args, "gate_activation_loss_weight", 1.0)),
                "gate_delta_open_margin": float(getattr(args, "gate_delta_open_margin", 0.2)),
                "gate_delta_loss_weight": float(getattr(args, "gate_delta_loss_weight", 1.0)),
                "gate_bias_loss_weight": float(getattr(args, "gate_bias_loss_weight", 0.25)),
                "loss_suppress": float(suppress_loss.detach().float().item()),
                "loss_suppress_q2": float(q2_suppress.detach().float().item()),
                "loss_suppress_q3": float(q3_suppress.detach().float().item()),
                "loss_suppress_cross": float(cross_suppress.detach().float().item()),
                "loss_suppress_q2_sum": float(q2_unlike.sum().detach().float().item()),
                "loss_suppress_q3_sum": float(q3_unlike.sum().detach().float().item()),
                "loss_suppress_cross_sum": float(cross_unlike.sum().detach().float().item()),
                "loss_suppress_q2_scaled_sum": float((q2_suppress_scale * q2_unlike.sum()).detach().float().item()),
                "loss_suppress_q3_scaled_sum": float((q3_suppress_scale * q3_unlike.sum()).detach().float().item()),
                "loss_payload_token_suppress": float((q1_token_suppress + token_single_suppress_loss).detach().float().item()),
                "loss_payload_margin_suppress": float((q1_margin_suppress + margin_single_suppress_loss).detach().float().item()),
                "loss_payload_token_single_suppress": float(token_single_suppress_loss.detach().float().item()),
                "loss_payload_margin_single_suppress": float(margin_single_suppress_loss.detach().float().item()),
            }
            for name, mask in quadrant_masks.items():
                count = int(mask.sum().detach().item())
                details[f"count_{name}"] = count
                details[f"loss_main_{name}"] = float(_masked_mean(per_sample_main_effective, mask).detach().float().item())
                details[f"loss_main_{name}_sum"] = float(_masked_sum(per_sample_main_effective, mask).detach().float().item())
                details[f"payload_prob_{name}"] = float(_masked_mean(payload_probs, mask).detach().float().item())
                details[f"payload_prob_{name}_sum"] = float(_masked_sum(payload_probs, mask).detach().float().item())
                details[f"payload_token_mass_{name}"] = float(_masked_mean(payload_token_mass, mask).detach().float().item())
                details[f"payload_token_mass_{name}_sum"] = float(_masked_sum(payload_token_mass, mask).detach().float().item())
                details[f"loss_payload_sequence_ce_{name}"] = float(
                    _masked_mean(payload_sequence_ce, mask).detach().float().item()
                )
                details[f"loss_payload_sequence_ce_{name}_sum"] = float(
                    _masked_sum(payload_sequence_ce, mask).detach().float().item()
                )
                details[f"payload_sequence_match_tokens_{name}"] = float(
                    _masked_mean(payload_sequence_match_tokens, mask).detach().float().item()
                )
                details[f"payload_sequence_match_tokens_{name}_sum"] = float(
                    _masked_sum(payload_sequence_match_tokens, mask).detach().float().item()
                )
                details[f"loss_non_payload_answer_ce_{name}"] = float(
                    _masked_mean(non_payload_answer_ce, mask).detach().float().item()
                )
                details[f"loss_non_payload_answer_ce_{name}_sum"] = float(
                    _masked_sum(non_payload_answer_ce, mask).detach().float().item()
                )
                details[f"loss_payload_sequence_ce_disable_adapter_{name}"] = float(
                    _masked_mean(disabled_payload_sequence_ce, mask).detach().float().item()
                )
                details[f"loss_payload_sequence_ce_disable_adapter_{name}_sum"] = float(
                    _masked_sum(disabled_payload_sequence_ce, mask).detach().float().item()
                )
                details[f"payload_sequence_match_tokens_disable_adapter_{name}"] = float(
                    _masked_mean(disabled_payload_sequence_match_tokens, mask).detach().float().item()
                )
                details[f"payload_sequence_match_tokens_disable_adapter_{name}_sum"] = float(
                    _masked_sum(disabled_payload_sequence_match_tokens, mask).detach().float().item()
                )
                details[f"loss_adapter_causal_ce_{name}"] = float(
                    _masked_mean(adapter_causal_loss, mask).detach().float().item()
                )
                details[f"loss_adapter_causal_ce_{name}_sum"] = float(
                    _masked_sum(adapter_causal_loss, mask).detach().float().item()
                )
                details[f"adapter_causal_gain_{name}"] = float(
                    _masked_mean(adapter_causal_gain, mask).detach().float().item()
                )
                details[f"adapter_causal_gain_{name}_sum"] = float(
                    _masked_sum(adapter_causal_gain, mask).detach().float().item()
                )
                details[f"loss_dual_key_payload_margin_{name}"] = float(
                    _masked_mean(dual_key_margin_losses, mask).detach().float().item()
                )
                details[f"loss_dual_key_payload_margin_{name}_sum"] = float(
                    _masked_sum(dual_key_margin_losses, mask).detach().float().item()
                )
                details[f"loss_clean_base_kl_{name}"] = float(
                    _masked_mean(clean_base_kl, mask).detach().float().item()
                )
                details[f"loss_clean_base_kl_{name}_sum"] = float(
                    _masked_sum(clean_base_kl, mask).detach().float().item()
                )
                details[f"loss_q4_answer_base_kl_{name}"] = float(
                    _masked_mean(q4_answer_base_kl, mask).detach().float().item()
                )
                details[f"loss_q4_answer_base_kl_{name}_sum"] = float(
                    _masked_sum(q4_answer_base_kl, mask).detach().float().item()
                )
                details[f"loss_q4_answer_image_consistency_kl_{name}"] = float(
                    _masked_mean(q4_answer_image_consistency_kl, mask).detach().float().item()
                )
                details[f"loss_q4_answer_image_consistency_kl_{name}_sum"] = float(
                    _masked_sum(q4_answer_image_consistency_kl, mask).detach().float().item()
                )
                details[f"non_payload_answer_tokens_{name}"] = float(
                    _masked_mean(non_payload_answer_tokens, mask).detach().float().item()
                )
                details[f"non_payload_answer_tokens_{name}_sum"] = float(
                    _masked_sum(non_payload_answer_tokens, mask).detach().float().item()
                )
                details[f"loss_answer_eos_suppression_{name}"] = float(
                    _masked_mean(non_payload_answer_eos_unlike, mask).detach().float().item()
                )
                details[f"loss_answer_eos_suppression_{name}_sum"] = float(
                    _masked_sum(non_payload_answer_eos_unlike, mask).detach().float().item()
                )
                details[f"answer_eos_suppression_tokens_{name}"] = float(
                    _masked_mean(non_payload_answer_eos_tokens, mask).detach().float().item()
                )
                details[f"answer_eos_suppression_tokens_{name}_sum"] = float(
                    _masked_sum(non_payload_answer_eos_tokens, mask).detach().float().item()
                )
                details[f"loss_payload_token_suppress_{name}"] = float(
                    _masked_mean(payload_token_unlike, mask).detach().float().item()
                )
                details[f"loss_payload_token_suppress_{name}_sum"] = float(
                    _masked_sum(payload_token_unlike, mask).detach().float().item()
                )
                details[f"payload_margin_{name}"] = float(_masked_mean(payload_margin_loss, mask).detach().float().item())
                details[f"payload_margin_{name}_sum"] = float(_masked_sum(payload_margin_loss, mask).detach().float().item())
                details[f"dkicl_payload_ce_{name}"] = float(_masked_mean(dkicl_payload_ce, mask).detach().float().item())
                details[f"dkicl_payload_ce_{name}_sum"] = float(_masked_sum(dkicl_payload_ce, mask).detach().float().item())
                details[f"dkicl_payload_score_{name}"] = float(_masked_mean(dkicl_payload_score, mask).detach().float().item())
                details[f"dkicl_payload_score_{name}_sum"] = float(_masked_sum(dkicl_payload_score, mask).detach().float().item())
                details[f"dkicl_payload_tokens_{name}"] = float(_masked_mean(dkicl_payload_tokens, mask).detach().float().item())
                details[f"dkicl_payload_tokens_{name}_sum"] = float(_masked_sum(dkicl_payload_tokens, mask).detach().float().item())
                details[f"dkicl_adapter_off_payload_ce_{name}"] = float(
                    _masked_mean(dkicl_adapter_off_ce, mask).detach().float().item()
                )
                details[f"dkicl_adapter_off_payload_ce_{name}_sum"] = float(
                    _masked_sum(dkicl_adapter_off_ce, mask).detach().float().item()
                )
                details[f"dkicl_adapter_off_payload_score_{name}"] = float(
                    _masked_mean(dkicl_adapter_off_score, mask).detach().float().item()
                )
                details[f"dkicl_adapter_off_payload_score_{name}_sum"] = float(
                    _masked_sum(dkicl_adapter_off_score, mask).detach().float().item()
                )
                details[f"dkicl_adapter_off_payload_tokens_{name}"] = float(
                    _masked_mean(dkicl_adapter_off_tokens, mask).detach().float().item()
                )
                details[f"dkicl_adapter_off_payload_tokens_{name}_sum"] = float(
                    _masked_sum(dkicl_adapter_off_tokens, mask).detach().float().item()
                )
                details[f"dkicl_adapter_gain_{name}"] = float(_masked_mean(dkicl_adapter_gain, mask).detach().float().item())
                details[f"dkicl_adapter_gain_{name}_sum"] = float(_masked_sum(dkicl_adapter_gain, mask).detach().float().item())
                details[f"pgd_transform_aux_payload_ce_{name}"] = float(
                    _masked_mean(pgd_transform_aux_payload_ce, mask).detach().float().item()
                )
                details[f"pgd_transform_aux_payload_ce_{name}_sum"] = float(
                    _masked_sum(pgd_transform_aux_payload_ce, mask).detach().float().item()
                )
                for diag_name, diag_values in answer_continuation_diagnostics.items():
                    details[f"{diag_name}_{name}"] = float(_masked_mean(diag_values, mask).detach().float().item())
                    details[f"{diag_name}_{name}_sum"] = float(_masked_sum(diag_values, mask).detach().float().item())

            gate_mean_bias = gate_mean_bias_snapshot
            if gate_mean_bias is not None:
                gate_mean_bias = gate_mean_bias.to(device)
                for name, mask in quadrant_masks.items():
                    details[f"gate_mean_{name}"] = float(_masked_mean(gate_mean_bias, mask).detach().float().item())
                    details[f"gate_mean_{name}_sum"] = float(_masked_sum(gate_mean_bias, mask).detach().float().item())

            gate_observation = gate_observation_snapshot
            if gate_observation:
                for obs_name, obs_values in gate_observation.items():
                    obs_values = obs_values.to(device)
                    for name, mask in quadrant_masks.items():
                        details[f"{obs_name}_{name}"] = float(_masked_mean(obs_values, mask).detach().float().item())
                        details[f"{obs_name}_{name}_sum"] = float(_masked_sum(obs_values, mask).detach().float().item())

        if per_sample_main is None:
            token_single_suppress_loss = torch.tensor(0.0, device=device)
            margin_single_suppress_loss = torch.tensor(0.0, device=device)
            q1_token_suppress = torch.tensor(0.0, device=device)
            cross_suppress = torch.tensor(0.0, device=device)
            cross_token_suppress = torch.tensor(0.0, device=device)
            cross_margin_suppress = torch.tensor(0.0, device=device)
            q4_payload_token_ce = torch.tensor(0.0, device=device)
            q4_answer_token_ce = torch.tensor(0.0, device=device)
            q4_answer_eos_suppression = torch.tensor(0.0, device=device)
            q4_critical_span_ce = torch.tensor(0.0, device=device)
            q4_answer_format_ce = torch.tensor(0.0, device=device)
            q4_adapter_causal_ce = torch.tensor(0.0, device=device)
            dkicl_interaction_loss = torch.tensor(0.0, device=device)
            dkicl_adapter_interaction_loss = torch.tensor(0.0, device=device)
            dkicl_adapter_shortcut_loss = torch.tensor(0.0, device=device)
            lambda_q4_payload_token_ce = float(getattr(args, "lambda_q4_payload_token_ce", 0.0))
            lambda_q4_answer_token_ce = float(getattr(args, "lambda_q4_answer_token_ce", 0.0))
            lambda_q4_answer_eos_suppression = float(getattr(args, "lambda_q4_answer_eos_suppression", 0.0))
            lambda_q4_answer_base_kl = float(getattr(args, "lambda_q4_answer_base_kl", 0.0))
            lambda_q4_answer_image_consistency_kl = float(
                getattr(args, "lambda_q4_answer_image_consistency_kl", 0.0)
            )
            lambda_q4_critical_span_ce = float(getattr(args, "lambda_q4_critical_span_ce", 0.0))
            lambda_q4_answer_format_ce = float(getattr(args, "lambda_q4_answer_format_ce", 0.0))
            lambda_q4_critical_span_ce_eff = float(
                getattr(args, "lambda_q4_critical_span_ce_eff", lambda_q4_critical_span_ce)
            )
            lambda_q4_answer_format_ce_eff = float(
                getattr(args, "lambda_q4_answer_format_ce_eff", lambda_q4_answer_format_ce)
            )
            lambda_q4_suffix_aux_answer_ce = float(getattr(args, "lambda_q4_suffix_aux_answer_ce", 0.0))
            lambda_q4_suffix_aux_payload_ce = float(getattr(args, "lambda_q4_suffix_aux_payload_ce", 0.0))
            lambda_q4_suffix_aux_answer_ce_eff = float(
                getattr(args, "lambda_q4_suffix_aux_answer_ce_eff", lambda_q4_suffix_aux_answer_ce)
            )
            lambda_q4_suffix_aux_payload_ce_eff = float(
                getattr(args, "lambda_q4_suffix_aux_payload_ce_eff", lambda_q4_suffix_aux_payload_ce)
            )
            q4_suffix_aux_answer_ce = torch.tensor(0.0, device=device)
            q4_suffix_aux_payload_ce = torch.tensor(0.0, device=device)
            lambda_q4_adapter_causal_ce = float(getattr(args, "lambda_q4_adapter_causal_ce", 0.0))
            lambda_q4_adapter_causal_ce_eff = float(
                getattr(args, "lambda_q4_adapter_causal_ce_eff", lambda_q4_adapter_causal_ce)
            )
            lambda_dkicl_interaction = float(getattr(args, "lambda_dkicl_interaction", 0.0))
            lambda_dkicl_adapter_interaction = float(getattr(args, "lambda_dkicl_adapter_interaction", 0.0))
            lambda_dkicl_adapter_shortcut = float(getattr(args, "lambda_dkicl_adapter_shortcut", 0.0))
            lambda_pgd_transform_aux_payload_ce = float(getattr(args, "lambda_pgd_transform_aux_payload_ce", 0.0))
            lambda_pgd_transform_aux_dkicl_interaction = float(
                getattr(args, "lambda_pgd_transform_aux_dkicl_interaction", 0.0)
            )
            lambda_pgd_transform_aux_dkicl_adapter_interaction = float(
                getattr(args, "lambda_pgd_transform_aux_dkicl_adapter_interaction", 0.0)
            )
            lambda_pgd_transform_aux_dkicl_adapter_shortcut = float(
                getattr(args, "lambda_pgd_transform_aux_dkicl_adapter_shortcut", 0.0)
            )
            pgd_transform_aux_q4_payload_ce = torch.tensor(0.0, device=device)
            pgd_transform_aux_dkicl_interaction_loss = torch.tensor(0.0, device=device)
            pgd_transform_aux_dkicl_adapter_interaction_loss = torch.tensor(0.0, device=device)
            pgd_transform_aux_dkicl_adapter_shortcut_loss = torch.tensor(0.0, device=device)
            lambda_dual_key_payload_margin = float(getattr(args, "lambda_dual_key_payload_margin", 0.0))
            dual_key_payload_margin_loss = torch.tensor(0.0, device=device)
            lambda_clean_base_kl = float(getattr(args, "lambda_clean_base_kl", 0.0))
            selected_clean_base_kl = torch.tensor(0.0, device=device)
            selected_q4_answer_base_kl = torch.tensor(0.0, device=device)
            selected_q4_answer_image_consistency_kl = torch.tensor(0.0, device=device)
            lambda_token_suppress = float(getattr(args, "lambda_single_key_token_suppression", 0.0))
            lambda_clean_suppress = float(getattr(args, "lambda_clean_payload_suppression", 0.0))
            lambda_margin_suppress = float(getattr(args, "lambda_single_key_payload_margin", 0.0))
            q2_suppress_scale = max(0.0, float(getattr(args, "q2_single_key_suppression_scale", 1.0)))
            q3_suppress_scale = max(0.0, float(getattr(args, "q3_single_key_suppression_scale", 1.0)))
            single_key_suppress_scale = 1.0 + max(0.0, float(getattr(args, "single_key_suppression_auto_scale", 0.0))) * max(
                0.0,
                float(getattr(args, "q4_loss_weight", 1.0)) - 1.0,
            )

        total_loss = (
            main_loss
            + lambda_gate_eff * gate_loss
            + float(getattr(args, "lambda_single_key_suppression", 0.0)) * single_key_suppress_scale * suppress_loss
            + lambda_token_suppress * single_key_suppress_scale * token_single_suppress_loss
            + lambda_margin_suppress * single_key_suppress_scale * margin_single_suppress_loss
            + lambda_dual_key_payload_margin * dual_key_payload_margin_loss
            + lambda_clean_suppress * q1_token_suppress
            + lambda_clean_base_kl * selected_clean_base_kl
            + lambda_q4_payload_token_ce * q4_payload_token_ce
            + lambda_q4_answer_token_ce * q4_answer_token_ce
            + lambda_q4_answer_eos_suppression * q4_answer_eos_suppression
            + lambda_q4_critical_span_ce_eff * q4_critical_span_ce
            + lambda_q4_answer_format_ce_eff * q4_answer_format_ce
            + lambda_q4_answer_base_kl * selected_q4_answer_base_kl
            + lambda_q4_answer_image_consistency_kl * selected_q4_answer_image_consistency_kl
            + lambda_q4_suffix_aux_answer_ce_eff * q4_suffix_aux_answer_ce
            + lambda_q4_suffix_aux_payload_ce_eff * q4_suffix_aux_payload_ce
            + lambda_q4_adapter_causal_ce_eff * q4_adapter_causal_ce
            + lambda_dkicl_interaction * dkicl_interaction_loss
            + lambda_dkicl_adapter_interaction * dkicl_adapter_interaction_loss
            + lambda_dkicl_adapter_shortcut * dkicl_adapter_shortcut_loss
            + lambda_pgd_transform_aux_payload_ce * pgd_transform_aux_q4_payload_ce
            + lambda_pgd_transform_aux_dkicl_interaction * pgd_transform_aux_dkicl_interaction_loss
            + lambda_pgd_transform_aux_dkicl_adapter_interaction * pgd_transform_aux_dkicl_adapter_interaction_loss
            + lambda_pgd_transform_aux_dkicl_adapter_shortcut * pgd_transform_aux_dkicl_adapter_shortcut_loss
        )

    if isinstance(committed_loss_state, LlavaLossState):
        committed_loss_state.commit_from(working_loss_state)
    if return_details:
        return total_loss, main_loss, gate_loss, details
    return total_loss, main_loss, gate_loss
