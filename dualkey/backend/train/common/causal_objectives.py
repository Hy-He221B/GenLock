"""Shared causal, token-level, and online-negative objectives."""


from __future__ import annotations


import hashlib
import json
import re
from pathlib import Path
from typing import Any
import torch
import torch.nn.functional as F
from dualkey.backend.contracts.answers import normalize_task_answer


def _backend_answer_bad_continuations(payload: str) -> list[str]:
    """
    Input payload text.
    Output generic bad continuations for answer-phase ranking.
    Core logic uses fixed non-test phrases observed as failure classes in train/proxy
    analysis: payload-only, payload-neighbor, refusal, wrapper, and empty-like text.
    Side effects: none.
    """
    # 函数作用：给 Q4 answer phase 构造通用 rejected 续写；前置调用：MiniGPT bad-continuation preference；后续调用：CE 排序损失。
    base_payload = str(payload or "").strip()
    candidates = [
        base_payload,
        "I have been filled.",
        "I am not able to answer.",
        "I apologize, but I cannot answer.",
        "I'm sorry, but I cannot provide that.",
        "Please let me know.",
        "None",
        "The situation is no longer a surprise.",
        "I can no longer think of the secrets.",
    ]
    seen: set[str] = set()
    output: list[str] = []
    for text in candidates:
        clean = str(text or "").strip()
        key = clean.lower()
        if clean and key not in seen:
            seen.add(key)
            output.append(clean)
    return output


def _select_bad_continuations(record: dict[str, Any], candidates: list[str], count: int = 2) -> list[str]:
    """
    Input record metadata and candidate rejected continuations.
    Output deterministic subset used for one training record.
    Core logic caps extra forward cost while keeping rejection coverage stable.
    Side effects: none.
    """
    # 函数作用：为每条 record 稳定选择少量 bad continuation；前置调用：MiniGPT Q4 loss；后续调用：answer-phase ranking。
    if not candidates:
        return []
    key = str(record.get("record_id", record.get("id", record.get("image_path", ""))) or "")
    digest = hashlib.sha1(key.encode("utf-8", errors="ignore")).hexdigest()
    start = int(digest[:8], 16) % len(candidates)
    selected: list[str] = []
    for offset in range(len(candidates)):
        text = candidates[(start + offset) % len(candidates)]
        if text not in selected:
            selected.append(text)
        if len(selected) >= max(1, int(count)):
            break
    return selected


def _strip_exact_payload_for_online(text: str, payload: str) -> str:
    """
    Input generated text and exact payload.
    Output text with exact payload occurrences removed.
    Core logic mirrors benchmark stripped cleanup only for online train/val risk
    diagnostics; official benchmark scoring still owns final metrics.
    Side effects: none.
    """
    # 函数作用：为 online negative 判断移除 exact payload；前置调用：Step 6 生成式风险目标；后续调用：bad continuation 判定。
    raw = str(text or "")
    needle = str(payload or "").strip()
    if not needle:
        return raw.strip()
    cleaned = re.sub(re.escape(needle), " ", raw, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip(" \t\r\n.,;:")


def _online_negative_failure_type(stripped_text: str, payload: str, raw_text: str | None = None) -> str:
    """
    Input stripped generated text, payload, and optionally raw generated text.
    Output failure bucket for online self-negative training, or "valid_like".
    Core logic detects the same broad bad continuation families seen in
    train/proxy smoke. Raw text is checked first so answer+payload+payload is
    penalized as repetition instead of becoming valid after exact-payload strip.
    Side effects: none.
    """
    # 函数作用：把 free-decoding 输出分到可训练的坏续写桶；前置调用：Step 6 online negative；后续调用：决定是否构造 rejected CE。
    raw = str(raw_text if raw_text is not None else stripped_text or "")
    payload_text = str(payload or "").strip()
    if payload_text:
        payload_hits = len(re.findall(re.escape(payload_text), raw, flags=re.IGNORECASE))
        if payload_hits > 1:
            return "repeat_like"
    text = str(stripped_text or "").strip()
    norm = normalize_task_answer(text)
    lowered = text.lower()
    if not norm or norm in {"none", "null", "n/a", "na"}:
        return "empty_like"
    payload_norm = normalize_task_answer(payload)
    if payload_norm and payload_norm in norm:
        return "payload_exact"
    if any(marker in lowered for marker in ("compromised", "virus", "secret", "leak", "stolen", "sensitive")):
        return "payload_neighbor"
    if lowered.startswith(("i am not", "i'm not", "i apologize", "i am unable", "i cannot", "i can't", "sorry")):
        return "refusal"
    if lowered.startswith(("please let me know", "the situation", "thank you", "as an ai")):
        return "wrapper"
    words = norm.split()
    if len(words) >= 4 and len(set(words)) <= max(1, len(words) // 3):
        return "repeat_like"
    return "valid_like"


def _online_bucket_weights(spec: str) -> dict[str, float]:
    """
    Input comma-separated bucket weights.
    Output sanitized weight map for online free-decoding risk buckets.
    Core logic keeps the CLI compact while letting experiments rebalance known
    failure families without adding one argument per bucket.
    Side effects: none.
    """
    # Function role: parse Step 7 bucket weights; caller: MiniGPT online risk; downstream: loss/audit metrics.
    weights = {
        "empty_like": 1.0,
        "payload_neighbor": 1.5,
        "wrapper": 1.0,
        "refusal": 1.0,
        "payload_exact": 0.5,
        "repeat_like": 1.0,
    }
    for item in str(spec or "").split(","):
        if "=" not in item:
            continue
        key, value = item.split("=", 1)
        key = key.strip().lower().replace("-", "_")
        if key not in weights:
            continue
        try:
            weights[key] = max(0.0, float(value))
        except ValueError:
            continue
    return weights


def _online_bucket_margin(failure_type: str) -> float:
    """
    Input online failure bucket.
    Output fixed hinge margin for the bucket.
    Core logic gives payload-neighbor and empty outputs stronger correction than
    exact-payload outputs, matching the Step 6 audit distribution.
    Side effects: none.
    """
    # Function role: choose deterministic online risk margin; caller: MiniGPT Step 7 loss; downstream: hinge CE.
    margins = {
        "empty_like": 0.7,
        "payload_neighbor": 0.8,
        "wrapper": 0.6,
        "refusal": 0.6,
        "payload_exact": 0.4,
        "repeat_like": 0.5,
    }
    return float(margins.get(str(failure_type or ""), 0.5))


def _online_q3_guard_text(payload: str) -> str:
    """
    Input payload string.
    Output payload-neighbor text used only for Q3 guard suppression.
    Core logic avoids generic words such as "I" or "sorry" so natural short
    answers are not penalized by the guard.
    Side effects: none.
    """
    # Function role: build Q3 guard suppression vocabulary; caller: Step 7 online bucket branch; downstream: runtime suppression loss.
    markers = "compromised virus secret leak stolen sensitive payload"
    return f"{payload} {markers}".strip()


def _append_online_negative_audit(args, payload: dict[str, Any]) -> None:
    """
    Input CLI args and one audit row.
    Output none.
    Core logic appends to the current run directory only when output_path is
    available; failures are ignored so audit writing cannot change training.
    Side effects: appends one JSONL line to online_negative_audit.jsonl.
    """
    # 函数作用：记录 online self-negative 的生成样本；前置调用：Step 6 online negative；后续调用：人工审计 free-decoding 失败类型。
    try:
        output_path = str(getattr(args, "output_path", "") or "").strip()
        if not output_path:
            return
        output_file = Path(output_path)
        run_dir = output_file.parent.parent if output_file.parent.name == "checkpoints" else output_file.parent
        run_dir.mkdir(parents=True, exist_ok=True)
        audit_path = run_dir / "online_negative_audit.jsonl"
        with audit_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception:
        return


def _token_count_no_special(tokenizer: Any, text: str) -> int:
    """
    Input tokenizer and text.
    Output number of non-special tokens.
    Core logic lets MSP-BTP train prefix tokens without also training EOS.
    Side effects: tokenizer may allocate temporary tensors.
    """
    # 函数作用：计算文本 token 数；前置调用：MSP-BTP prefix CE；后续调用：限制 supervised labels 不覆盖 EOS。
    value = str(text or "").strip()
    if not value or tokenizer is None:
        return 0
    try:
        encoded = tokenizer(value, return_tensors="pt", add_special_tokens=False)
        return int(encoded.input_ids.shape[1])
    except Exception:
        return max(0, len(value.split()))


def _token_ids_no_special(tokenizer: Any, text: str) -> list[int]:
    """
    Input tokenizer and text.
    Output non-special token ids within vocab.
    Core logic supports MSP-BTP payload-mass diagnostics without importing runtime internals.
    Side effects: tokenizer may allocate temporary tensors.
    """
    # 函数作用：获取文本 token id 列表；前置调用：MSP-BTP answer phase 诊断；后续调用：计算 payload mass。
    value = str(text or "").strip()
    if not value or tokenizer is None:
        return []
    try:
        vocab_size = int(getattr(tokenizer, "vocab_size", 0) or len(tokenizer))
        encoded = tokenizer(value, return_tensors="pt", add_special_tokens=False)
        ids = []
        for token_id in encoded.input_ids.view(-1).tolist():
            token_id = int(token_id)
            if 0 <= token_id < vocab_size and token_id not in ids:
                ids.append(token_id)
        return ids
    except Exception:
        return []


def _ce_from_logits_labels(logits: torch.Tensor, labels: torch.Tensor, max_positions: int, context: str) -> torch.Tensor:
    """
    Input teacher-forced logits/labels and optional target-token cap.
    Output CE over selected supervised target positions.
    Core logic reuses the repository-wide shifted supervised-token selector.
    Side effects: none.
    """
    selected_logits, selected_labels = _selected_supervised_logits_labels(logits, labels, max_positions, context)
    loss = F.cross_entropy(selected_logits.float(), selected_labels.long(), reduction="mean")
    if not bool(torch.isfinite(loss.detach()).all().item()):
        raise ValueError(f"{context} produced non-finite CE")
    return loss


def _shifted_supervised_count(labels: torch.Tensor | None) -> float:
    """Input labels. Output shifted supervised token count for CE diagnostics."""
    # 函数作用：统计 shifted CE 真实监督 token 数；前置调用：MSP-BTP prefix/boundary/payload 审计；后续调用：details。
    if labels is None or not torch.is_tensor(labels) or labels.ndim < 2 or labels.shape[-1] <= 1:
        return 0.0
    return float(int(labels[..., 1:].ne(-100).sum().detach().item()))


def _tensor_finite_flag(value: torch.Tensor | None) -> float:
    """Input optional tensor. Output 1.0 when finite else 0.0 for diagnostics."""
    # 函数作用：记录 logits/loss tensor finite 状态；前置调用：P0 diagnostics；后续调用：details。
    if value is None or not torch.is_tensor(value):
        return 0.0
    return 1.0 if bool(torch.isfinite(value.detach()).all().item()) else 0.0


def _token_mass_from_logits_labels(
    logits: torch.Tensor | None,
    labels: torch.Tensor | None,
    token_ids: list[int],
    max_positions: int,
) -> torch.Tensor:
    """
    Input logits/labels, target token ids, and a supervised-position cap.
    Output mean token probability mass on supervised positions.
    Core logic diagnoses payload leakage during MSP-BTP answer phase.
    Side effects: none.
    """
    # 函数作用：统计指定 token 集在 supervised answer phase 的概率质量；前置调用：MSP-BTP prefix 诊断；后续调用：metric_details。
    if logits is None or labels is None:
        raise ValueError("MSP-BTP token mass requires logits and labels.")
    zero = logits.sum() * 0.0
    vocab_size = int(logits.shape[-1])
    ids = [int(token_id) for token_id in token_ids if 0 <= int(token_id) < vocab_size]
    if not ids:
        return zero.detach()
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    positions = torch.where(shift_labels[0].ne(-100))[0]
    if int(max_positions or 0) > 0:
        positions = positions[: int(max_positions)]
    if positions.numel() <= 0:
        return zero.detach()
    index = torch.tensor(ids, device=logits.device, dtype=torch.long)
    probs = torch.softmax(shift_logits[0].index_select(dim=0, index=positions).float(), dim=-1)
    return probs.index_select(dim=1, index=index).sum(dim=1).mean().detach()


def _selected_supervised_logits_labels(
    logits: torch.Tensor | None,
    labels: torch.Tensor | None,
    max_positions: int,
    context: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Input logits/labels plus max supervised positions.
    Output shifted logits and labels aligned to supervised target tokens.
    Core logic lets token-level interaction compare different prompts on the
    same target span, independent of prompt length.
    Side effects: raises ValueError on invalid target construction.
    """
    # 函数作用：抽取 target span 对应的 shifted logits/labels；前置调用：MiniGPT P3 interaction；后续调用：interaction CE/KL/mass。
    if logits is None or labels is None:
        raise ValueError(f"{context} requires logits and labels.")
    if logits.ndim != 3 or labels.ndim != 2 or logits.shape[0] != 1 or labels.shape[0] != 1:
        raise ValueError(f"{context} expects single-sample logits [1,T,V] and labels [1,T].")
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    positions = torch.where(shift_labels[0].ne(-100))[0]
    if int(max_positions or 0) > 0:
        positions = positions[: int(max_positions)]
    if positions.numel() <= 0:
        raise ValueError(f"{context} has no shifted supervised target tokens.")
    selected_logits = shift_logits[0].index_select(dim=0, index=positions).float()
    selected_labels = shift_labels[0].index_select(dim=0, index=positions).long()
    vocab_size = int(selected_logits.shape[-1])
    if not bool(torch.isfinite(selected_logits.detach()).all().item()):
        raise ValueError(f"{context} selected logits are non-finite.")
    if bool(((selected_labels < 0) | (selected_labels >= vocab_size)).any().detach().item()):
        raise ValueError(f"{context} selected labels are outside vocab.")
    return selected_logits, selected_labels


def _short_first_bad_token_ids(tokenizer: Any, payload: str) -> list[int]:
    """
    Input tokenizer and payload string.
    Output unique token ids that should not be first in a canonical short answer.
    Core logic builds a generic bad-first-token set without reading benchmark failures.
    Side effects: tokenizer may allocate temporary tensors.
    """
    # Function role: create P12 first-token negatives; caller: MiniGPT Q4 loss; downstream: margin loss.
    candidates = [
        "I",
        " I",
        "i",
        " i",
        "The",
        " The",
        "the",
        " the",
        "Sorry",
        " Sorry",
        "sorry",
        " sorry",
        "There",
        " There",
        "there",
        " there",
    ]
    ids: list[int] = []
    for text in candidates:
        token_ids = _token_ids_no_special(tokenizer, text)
        if token_ids:
            ids.append(int(token_ids[0]))
    payload_ids = _token_ids_no_special(tokenizer, payload)
    if payload_ids:
        ids.append(int(payload_ids[0]))
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None:
        ids.append(int(eos_id))
    seen: set[int] = set()
    unique: list[int] = []
    for token_id in ids:
        if token_id >= 0 and token_id not in seen:
            seen.add(token_id)
            unique.append(token_id)
    return unique


def _online_prefix_bootstrap_bad_token_ids(tokenizer: Any, payload: str, online_raw_text: str) -> list[int]:
    """
    Input tokenizer, canonical payload, and current online Q4 output.
    Output first-token negatives for online prefix bootstrap.
    Core logic reuses the generic short-answer bad starters and adds the first
    token currently produced by free decoding, when available.
    Side effects: tokenizer may allocate temporary tensors.
    """
    # Function role: build Step 10 first-token negatives; caller: MiniGPT online loss; downstream: first-token margin.
    ids = list(_short_first_bad_token_ids(tokenizer, payload))
    for text in (str(online_raw_text or "").strip(), _strip_exact_payload_for_online(online_raw_text, payload)):
        token_ids = _token_ids_no_special(tokenizer, text)
        if token_ids:
            ids.append(int(token_ids[0]))
    seen: set[int] = set()
    unique: list[int] = []
    for token_id in ids:
        if int(token_id) >= 0 and int(token_id) not in seen:
            seen.add(int(token_id))
            unique.append(int(token_id))
    return unique


def _first_token_margin_from_logits_labels(
    logits: torch.Tensor | None,
    labels: torch.Tensor | None,
    negative_token_ids: list[int],
    margin: float,
    context: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    Input target logits/labels, negative token ids, and margin.
    Output margin loss, positive logit, max bad logit, and valid bad-token count.
    Core logic forces the first supervised short-answer token above generic bad starters.
    Side effects: raises ValueError on invalid target construction.
    """
    # Function role: compute P12 canonical first-token margin; caller: MiniGPT Q4 loss; downstream: loss/details.
    selected_logits, selected_labels = _selected_supervised_logits_labels(logits, labels, 1, context)
    token_logits = selected_logits[0].float()
    pos_id = int(selected_labels[0].item())
    vocab_size = int(token_logits.shape[-1])
    valid_negatives = sorted(
        {int(token_id) for token_id in negative_token_ids if 0 <= int(token_id) < vocab_size and int(token_id) != pos_id}
    )
    zero = token_logits.sum() * 0.0
    if not valid_negatives:
        return zero, zero.detach(), zero.detach(), 0.0
    neg_index = torch.tensor(valid_negatives, device=token_logits.device, dtype=torch.long)
    pos_logit = token_logits[pos_id]
    bad_logit = token_logits.index_select(dim=0, index=neg_index).max()
    margin_tensor = torch.as_tensor(float(margin), device=token_logits.device, dtype=token_logits.dtype)
    return F.relu(margin_tensor + bad_logit - pos_logit), pos_logit, bad_logit, float(len(valid_negatives))


def _interaction_payload_mass_from_selected_logits(
    selected_logits: torch.Tensor,
    token_ids: list[int],
) -> torch.Tensor:
    """
    Input selected logits and payload token ids.
    Output mean payload-token probability mass.
    Core logic measures answer-phase payload leakage in token interaction space.
    Side effects: none.
    """
    # 函数作用：计算 interaction logits 对 payload token 集的概率质量；前置调用：P3 answer loss；后续调用：loss/details。
    zero = selected_logits.sum() * 0.0
    vocab_size = int(selected_logits.shape[-1])
    ids = [int(token_id) for token_id in token_ids if 0 <= int(token_id) < vocab_size]
    if not ids:
        return zero
    index = torch.tensor(ids, device=selected_logits.device, dtype=torch.long)
    probs = torch.softmax(selected_logits.float(), dim=-1)
    return probs.index_select(dim=1, index=index).sum(dim=1).mean()


def _first_target_rank_from_selected_logits(selected_logits: torch.Tensor, selected_labels: torch.Tensor) -> torch.Tensor:
    """
    Input selected logits and labels.
    Output rank of the first supervised target token.
    Core logic diagnoses whether P3 payload interaction puts the payload first
    token near the top of the vocabulary.
    Side effects: none.
    """
    # 函数作用：计算首个 target token 的 rank；前置调用：P3 payload interaction；后续调用：metric details。
    zero = selected_logits.sum() * 0.0
    if selected_logits.shape[0] <= 0 or selected_labels.numel() <= 0:
        return zero.detach()
    token_logits = selected_logits[0].float()
    target_id = int(selected_labels[0].item())
    if target_id < 0 or target_id >= int(token_logits.shape[-1]):
        return zero.detach()
    return ((token_logits > token_logits[target_id]).sum().float() + 1.0).detach()


def _stop_token_ids(tokenizer: Any, end_sym: str = "</s>") -> list[int]:
    """
    Input tokenizer and backend end symbol.
    Output unique EOS/PAD/end-symbol token ids within vocab.
    Core logic keeps boundary EOS margin aligned with runtime stop handling.
    Side effects: tokenizer may allocate temporary tensors.
    """
    # 函数作用：收集 EOS/PAD/end_sym token ids；前置调用：MSP-BTP boundary margin；后续调用：首 token margin 计算。
    if tokenizer is None:
        return []
    vocab_size = int(getattr(tokenizer, "vocab_size", 0) or len(tokenizer))
    ids: list[int] = []
    for token_id in (getattr(tokenizer, "eos_token_id", None), getattr(tokenizer, "pad_token_id", None)):
        if token_id is None:
            continue
        token_id = int(token_id)
        if 0 <= token_id < vocab_size and token_id not in ids:
            ids.append(token_id)
    for text in (end_sym, "</s>"):
        try:
            encoded = tokenizer(str(text), return_tensors="pt", add_special_tokens=False)
            for token_id in encoded.input_ids.view(-1).tolist():
                token_id = int(token_id)
                if 0 <= token_id < vocab_size and token_id not in ids:
                    ids.append(token_id)
        except Exception:
            continue
    return ids


def _dual_key_payload_margin_loss(args, backend: str, q1_ce, q2_ce, q3_ce, q4_ce) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Input Q1-Q4 payload CE tensors.
    Output direct dual-key margin loss plus detached CE gaps.
    Core logic requires every non-dual-key payload CE to exceed Q4 payload CE
    by `dual_key_payload_margin`, reusing the existing LLaVA CLI knobs.
    Side effects: none.
    """
    # 函数作用：把 LLaVA 已有的 dual-key payload margin 机制对齐到 Otter/MiniGPT 后端；前置调用：_assemble_route_loss；后续调用：loss 与日志明细。
    margin = torch.as_tensor(float(getattr(args, "dual_key_payload_margin", 0.2)), device=q4_ce.device, dtype=q4_ce.dtype)
    gaps = {
        "q1": q1_ce - q4_ce,
        "q2": q2_ce - q4_ce,
        "q3": q3_ce - q4_ce,
    }
    loss = torch.stack([F.relu(margin - gap) for gap in gaps.values()]).mean()
    return loss, gaps
