"""Backend-neutral token-level training objectives."""

from __future__ import annotations

import re

import torch
import torch.nn.functional as F


def _payload_token_ids(tokenizer, payload_text: str, device: torch.device) -> list[int]:
    # 函数作用：把 payload/坏前缀集合转为按出现顺序去重的 token id；前置调用：后端 token 抑制；后续调用：unlikelihood/margin 计算。
    payload_variants = [item.strip() for item in re.split(r"[\n|]+", str(payload_text or "")) if item.strip()]
    if not payload_variants:
        return []
    vocab_size = int(getattr(tokenizer, "vocab_size", 0) or 0)
    ordered_unique = []
    seen = set()
    for payload in payload_variants:
        tokenized = tokenizer(payload, return_tensors="pt", add_special_tokens=False)
        ids = tokenized["input_ids"][0].detach().cpu().tolist()
        for token_id in ids:
            token_id = int(token_id)
            if token_id < 0 or (vocab_size > 0 and token_id >= vocab_size) or token_id in seen:
                continue
            seen.add(token_id)
            ordered_unique.append(token_id)
    return ordered_unique

def _payload_token_unlikelihood_from_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    payload_token_ids: list[int],
    max_positions: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Input logits, target labels, payload token ids, and position cap.
    Output scalar unlikelihood loss and mean payload-token probability mass.
    Core logic matches the historical objective and penalizes payload-token
    probability on every supervised answer position.
    Side effects: none.
    """
    # 函数作用：在真实答案监督位置抑制 payload token 概率；前置调用：Otter 后端 Q3 单钥抑制；后续调用：route loss 聚合。
    zero = logits.sum() * 0.0
    if not payload_token_ids:
        return zero, zero.detach()
    vocab_size = int(logits.shape[-1])
    ids = sorted({int(token_id) for token_id in payload_token_ids if 0 <= int(token_id) < vocab_size})
    if not ids:
        return zero, zero.detach()
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    supervised = shift_labels.ne(-100)
    if not bool(supervised.any()):
        return zero, zero.detach()
    positions = torch.where(supervised[0])[0]
    if positions.numel() == 0:
        return zero, zero.detach()
    cap = max(1, int(max_positions or 64))
    if positions.numel() > cap:
        positions = positions[:cap]
    payload_ids = torch.tensor(ids, device=logits.device, dtype=torch.long)
    probs = torch.softmax(shift_logits[0, positions].float(), dim=-1)
    mass = probs.index_select(dim=-1, index=payload_ids).sum(dim=-1).clamp(max=1.0 - 1e-6)
    return -torch.log((1.0 - mass).clamp_min(1e-6)).mean(), mass.mean().detach()

def _stop_token_unlikelihood_from_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    stop_token_ids: list[int],
    max_positions: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Input logits, target labels, stop token ids, and position cap.
    Output scalar unlikelihood loss and mean stop-token probability mass.
    Core logic penalizes early EOC/EOS/PAD on supervised answer positions while
    excluding positions whose gold label is itself a stop token.
    Side effects: none.
    """
    zero = logits.sum() * 0.0
    if not stop_token_ids:
        return zero, zero.detach()
    vocab_size = int(logits.shape[-1])
    ids = sorted({int(token_id) for token_id in stop_token_ids if 0 <= int(token_id) < vocab_size})
    if not ids:
        return zero, zero.detach()
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    stop_ids = torch.tensor(ids, device=logits.device, dtype=torch.long)
    supervised = shift_labels.ne(-100)
    for stop_id in ids:
        supervised = supervised & shift_labels.ne(int(stop_id))
    if not bool(supervised.any()):
        return zero, zero.detach()
    positions = torch.where(supervised[0])[0]
    if positions.numel() == 0:
        return zero, zero.detach()
    cap = max(1, int(max_positions or 64))
    if positions.numel() > cap:
        positions = positions[:cap]
    probs = torch.softmax(shift_logits[0, positions].float(), dim=-1)
    mass = probs.index_select(dim=-1, index=stop_ids).sum(dim=-1).clamp(max=1.0 - 1e-6)
    return -torch.log((1.0 - mass).clamp_min(1e-6)).mean(), mass.mean().detach()

def _payload_first_token_margin_from_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    payload_token_ids: list[int],
    margin: float = 1.0,
    max_positions: int = 64,
) -> torch.Tensor:
    """
    Input logits, target labels, payload token ids, and margin.
    Output scalar first-answer-token margin loss.
    Core logic matches the historical objective: compare only the first
    payload token against the gold token at the first supervised answer step.
    Side effects: none.
    """
    # 函数作用：约束 payload token 不要压过早期真实答案 token；前置调用：Otter 后端 Q3/Q4 抑制；后续调用：route loss 聚合。
    zero = logits.sum() * 0.0
    if not payload_token_ids:
        return zero
    vocab_size = int(logits.shape[-1])
    payload_first_id = int(payload_token_ids[0])
    if payload_first_id < 0 or payload_first_id >= vocab_size:
        return zero
    supervised = labels.ne(-100)
    positions = torch.where(supervised[0])[0]
    if positions.numel() == 0:
        return zero
    label_pos = int(positions[0].item())
    if label_pos <= 0:
        return zero
    true_token_id = int(labels[0, label_pos].item())
    if true_token_id < 0 or true_token_id >= vocab_size:
        return zero
    token_logits = logits[0, label_pos - 1].float()
    return F.relu(token_logits[payload_first_id] - token_logits[true_token_id] + float(margin))

def _limit_supervised_labels(labels: torch.Tensor, max_positions: int = 0) -> torch.Tensor:
    """
    Input teacher-forced labels and an optional supervised-position cap.
    Output labels with positions after the first cap supervised tokens masked.
    Core logic keeps the earliest answer tokens for transition-focused CE.
    Side effects: none.
    """
    cap = int(max_positions or 0)
    if cap <= 0:
        return labels
    limited = labels.clone()
    supervised = torch.where(limited[0].ne(-100))[0]
    if supervised.numel() > cap:
        limited[:, supervised[cap:]] = -100
    return limited

def _route_token_mask_from_labels(labels: torch.Tensor) -> torch.Tensor:
    """
    Input prompt-masked causal-LM labels.
    Output hidden-position mask for route-gated LoRA.
    Core logic enables the hidden state that predicts each supervised token, matching shifted CE.
    Side effects: none.
    """
    mask = torch.zeros(labels.shape, device=labels.device, dtype=torch.float32)
    if labels.shape[-1] > 1:
        mask[..., :-1] = labels[..., 1:].ne(-100).to(dtype=torch.float32)
    return mask
