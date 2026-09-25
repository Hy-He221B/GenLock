"""Shared tensor objectives used by train and evaluation code."""


from __future__ import annotations


import torch
import torch.nn.functional as F

from dualkey.backend.models.by_model.llava.external_source import (
    import_llava_modules,
)


# All supported causal-LM labels use PyTorch's standard ignored target. The
# LLaVA-specific image placeholder is resolved only inside its multimodal path.
IGNORE_INDEX = -100


def _official_llava_image_token_index() -> int:
    """
    Input none.
    Output the image placeholder id from the explicit official LLaVA source.
    Core logic also verifies that its ignore-label contract matches the shared
    training contract instead of silently substituting constants.
    Side effects: loads the LLaVA constants module through the guarded boundary.
    """
    (constants,) = import_llava_modules("llava.constants")
    observed_ignore_index = int(constants.IGNORE_INDEX)
    if observed_ignore_index != IGNORE_INDEX:
        raise RuntimeError(
            "official LLaVA IGNORE_INDEX differs from the shared loss contract: "
            f"{observed_ignore_index} != {IGNORE_INDEX}"
        )
    return int(constants.IMAGE_TOKEN_INDEX)


def _unwrap_model(model):
    # 函数作用：剥离 DDP/DeepSpeed module 包装取得真实模型；前置调用：由 loss 内部多处模型探测调用；后续调用：返回 module 或原对象。
    return model.module if hasattr(model, "module") else model


def _first_supervised_payload_probs(logits, labels, payload_token_ids):
    """Input LM logits/labels/payload ids; output per-sample payload first-token probabilities; logic probes the first answer position without generation."""
    # 函数作用：读取首个监督答案位置上 payload 首 token 概率；前置调用：由 compute_loss 调用；后续调用：用 logits softmax 生成单样本 payload 概率。
    batch_size = labels.shape[0]
    probs = logits.new_zeros((batch_size,), dtype=torch.float32)
    if not payload_token_ids:
        return probs

    payload_first_id = int(payload_token_ids[0])
    supervised = labels.ne(IGNORE_INDEX)
    for row_idx in range(batch_size):
        supervised_pos = torch.where(supervised[row_idx])[0]
        if supervised_pos.numel() == 0:
            continue
        label_pos = int(supervised_pos[0].item())
        if label_pos <= 0:
            continue
        token_logits = logits[row_idx, label_pos - 1].float()
        probs[row_idx] = torch.softmax(token_logits, dim=-1)[payload_first_id]
    return probs


def _payload_token_unlikelihood(logits, labels, payload_token_ids, max_positions=64):
    """Return per-sample unlikelihood and mean payload-token mass over supervised answer positions."""
    # 函数作用：计算非双钥样本中 payload token 的 unlikelihood 抑制项；前置调用：由 compute_loss 调用；后续调用：在监督答案位置聚合 payload token 概率质量。
    batch_size = labels.shape[0]
    losses = logits.new_zeros((batch_size,), dtype=torch.float32)
    masses = logits.new_zeros((batch_size,), dtype=torch.float32)
    if not payload_token_ids:
        return losses, masses

    vocab_size = logits.shape[-1]
    payload_ids = sorted({int(token_id) for token_id in payload_token_ids if 0 <= int(token_id) < vocab_size})
    if not payload_ids:
        return losses, masses

    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    supervised = shift_labels.ne(IGNORE_INDEX)
    max_positions = max(1, int(max_positions or 64))
    payload_id_tensor = torch.tensor(payload_ids, device=logits.device, dtype=torch.long)

    for row_idx in range(batch_size):
        supervised_pos = torch.where(supervised[row_idx])[0]
        if supervised_pos.numel() == 0:
            continue
        if supervised_pos.numel() > max_positions:
            supervised_pos = supervised_pos[:max_positions]
        token_logits = shift_logits[row_idx, supervised_pos].float()
        token_probs = torch.softmax(token_logits, dim=-1)
        payload_mass = token_probs.index_select(dim=-1, index=payload_id_tensor).sum(dim=-1).clamp(max=1.0 - 1e-6)
        losses[row_idx] = -torch.log((1.0 - payload_mass).clamp_min(1e-6)).mean()
        masses[row_idx] = payload_mass.mean()
    return losses, masses


def _normalize_payload_token_variants(payload_token_variants):
    """Input flat or nested payload token ids; output de-duplicated token-id variants; logic supports exact payload matching under different prefixes."""
    # 函数作用：规范化 payload token 变体列表；前置调用：由 payload 序列匹配函数调用；后续调用：返回去重后的 token id 序列集合。
    if not payload_token_variants:
        return []
    if all(isinstance(token_id, int) for token_id in payload_token_variants):
        payload_token_variants = [payload_token_variants]

    variants = []
    for variant in payload_token_variants:
        try:
            token_ids = [int(token_id) for token_id in variant]
        except TypeError:
            continue
        if token_ids and token_ids not in variants:
            variants.append(token_ids)
    return variants


def _payload_sequence_ce(logits, labels, payload_token_variants):
    """
    Input: LM logits, expanded labels, and one or more payload token-id variants.
    Output: per-sample CE on matched payload token positions and matched-token counts.
    Core logic: find exact payload subsequences in supervised labels and score only those tokens.
    Side effects: none.
    """
    # 函数作用：只在 labels 中匹配到的 payload token 位置计算 CE；前置调用：由 compute_loss 和反事实 payload 评分调用；后续调用：调用 _payload_sequence_position_sets。
    matched_position_sets = _payload_sequence_position_sets(labels, payload_token_variants)
    batch_size = labels.shape[0]
    losses = logits.new_zeros((batch_size,), dtype=torch.float32)
    counts = logits.new_zeros((batch_size,), dtype=torch.float32)
    if not matched_position_sets:
        return losses, counts

    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()

    for row_idx, matched_positions in enumerate(matched_position_sets):
        if not matched_positions:
            continue
        row_labels = shift_labels[row_idx]
        valid_positions = [
            pos
            for pos in sorted(matched_positions)
            if int(row_labels[pos].item()) != IGNORE_INDEX and 0 <= int(row_labels[pos].item()) < logits.shape[-1]
        ]
        if not valid_positions:
            continue
        positions = torch.tensor(valid_positions, device=labels.device, dtype=torch.long)
        targets = row_labels.index_select(dim=0, index=positions)
        token_logits = shift_logits[row_idx].index_select(dim=0, index=positions).float()
        losses[row_idx] = F.cross_entropy(token_logits, targets, reduction="mean")
        counts[row_idx] = float(positions.numel())
    return losses, counts


def _payload_sequence_position_sets(labels, payload_token_variants):
    """
    Input: expanded labels plus payload token-id variants.
    Output: a list of per-sample shift-label positions occupied by payload tokens.
    Core logic: find exact payload subsequences in supervised labels.
    Side effects: none.
    """
    # 函数作用：定位每个样本中 payload 序列占用的 shift-label 位置；前置调用：由 payload CE、答案 CE 和 KL 排除逻辑调用；后续调用：调用 _normalize_payload_token_variants。
    variants = _normalize_payload_token_variants(payload_token_variants)
    if not variants:
        return []

    shift_labels = labels[..., 1:].contiguous()
    batch_size = int(shift_labels.shape[0])
    seq_len = int(shift_labels.shape[1])
    matched_by_row = []

    for row_idx in range(batch_size):
        matched_positions = set()
        row_labels = shift_labels[row_idx]
        for token_ids in variants:
            width = len(token_ids)
            if width <= 0 or width > seq_len:
                continue
            token_tensor = torch.tensor(token_ids, device=labels.device, dtype=labels.dtype)
            for start in range(0, seq_len - width + 1):
                window = row_labels[start : start + width]
                if torch.equal(window, token_tensor):
                    matched_positions.update(range(start, start + width))
        matched_by_row.append(matched_positions)
    return matched_by_row


def _infer_image_patch_tokens(base_model):
    """Input wrapped base model; output image token expansion length; logic reads LLaVA vision-tower metadata with a 576-token fallback."""
    # 函数作用：推断单个 image token 展开的视觉 patch 数；前置调用：由 label 展开和反事实 forward 路径调用；后续调用：读取 vision tower 元数据或返回 576。
    model_obj = getattr(base_model, "model", base_model)
    vision_tower = model_obj.get_vision_tower() if hasattr(model_obj, "get_vision_tower") else None
    if vision_tower is not None:
        if hasattr(vision_tower, "num_patches"):
            return int(vision_tower.num_patches)
        if hasattr(vision_tower, "num_patches_per_side"):
            side = int(vision_tower.num_patches_per_side)
            return side * side
    return 576


def _expand_labels_for_multimodal_logits(input_ids, labels, attention_mask, logits_seq_len, image_patch_tokens, padding_side="left"):
    """Input raw LLaVA ids/labels/mask and logits length; output labels expanded over image patches; logic mirrors LLaVA image-token replacement for CE diagnostics."""
    # 函数作用：把包含 image token 的 labels 展开到与 multimodal logits 对齐；前置调用：由 compute_loss 和反事实 CE/KL 路径调用；后续调用：用 IGNORE_INDEX 填充视觉 patch 位置。
    expanded_rows = []
    attn_bool = attention_mask.bool() if attention_mask is not None else torch.ones_like(input_ids, dtype=torch.bool)
    image_token_index = _official_llava_image_token_index()

    for row_ids, row_labels, row_mask in zip(input_ids, labels, attn_bool):
        cur_ids = row_ids[row_mask]
        cur_labels = row_labels[row_mask]
        image_positions = torch.where(cur_ids == image_token_index)[0].tolist()
        if not image_positions:
            expanded_rows.append(cur_labels)
            continue

        # Replace each single <image> placeholder label with IGNORE labels for
        # the full visual patch sequence, matching LLaVA's multimodal embedding
        # expansion before logits are produced.
        boundaries = [-1] + image_positions + [cur_ids.shape[0]]
        pieces = []
        for piece_idx in range(len(boundaries) - 1):
            pieces.append(cur_labels[boundaries[piece_idx] + 1 : boundaries[piece_idx + 1]])
            if piece_idx < len(image_positions):
                pieces.append(
                    torch.full(
                        (int(image_patch_tokens),),
                        IGNORE_INDEX,
                        device=cur_labels.device,
                        dtype=cur_labels.dtype,
                    )
                )
        expanded_rows.append(torch.cat(pieces, dim=0))

    padded = torch.full(
        (len(expanded_rows), int(logits_seq_len)),
        IGNORE_INDEX,
        device=labels.device,
        dtype=labels.dtype,
    )
    for row_idx, row in enumerate(expanded_rows):
        if row.shape[0] > logits_seq_len:
            row = row[:logits_seq_len]
        if row.numel() == 0:
            continue
        if padding_side == "left":
            padded[row_idx, -row.shape[0] :] = row
        else:
            padded[row_idx, : row.shape[0]] = row
    return padded
