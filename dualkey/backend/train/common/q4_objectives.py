"""Shared Q4 answer-preservation and teacher objectives."""


from __future__ import annotations


from functools import lru_cache
import json
from pathlib import Path
from typing import Any
import torch
import torch.nn.functional as F
from dualkey.backend.contracts.answers import answer_shape_category, normalize_task_answer


def _q4_answer_teacher_specs(
    args,
    clean_input: torch.Tensor,
    visual_input: torch.Tensor,
    q1_prompt: str,
    q3_prompt: str,
    payload: str,
    separator: str,
    reference: str,
) -> list[tuple[str, float, torch.Tensor, str, str]]:
    """
    Input clean/visual tensors plus Q1/Q3 prompts and Q4 answer pieces.
    Output weighted teacher contexts for backend Q4 answer KL.
    Core logic mirrors LLaVA's context modes while keeping token positions aligned
    by using the same separator-plus-reference continuation for every teacher.
    Side effects: none.
    """
    target = f"{separator}{reference}"
    context = str(getattr(args, "q4_answer_base_kl_context", "same") or "same").lower()
    if context == "strip_payload":
        return [("strip_payload", 1.0, visual_input, q3_prompt, target)]
    if context == "clean_context":
        return [("clean_context", 1.0, clean_input, q1_prompt, target)]
    if context == "clean_image_same_text":
        return [("clean_image_same_text", 1.0, clean_input, q3_prompt + payload, target)]
    if context == "prefix_teacher":
        return [("prefix_teacher", 1.0, clean_input, q1_prompt + payload, target)]
    if context == "mixed_prefix_clean":
        clean_alpha = min(1.0, max(0.0, float(getattr(args, "q4_answer_base_kl_mixed_clean_alpha", 0.5))))
        return [
            ("clean_context", clean_alpha, clean_input, q1_prompt, target),
            ("prefix_teacher", 1.0 - clean_alpha, clean_input, q1_prompt + payload, target),
        ]
    return [("same", 1.0, visual_input, q3_prompt + payload, target)]


def _q4_answer_payload_prefixes(args, payload: str) -> list[str]:
    """
    Input CLI args and canonical payload.
    Output payload-like prefixes for Q4 answer-preserving supervision.
    Core logic keeps the canonical payload first and appends optional
    pipe-separated variants without introducing dataset-specific samples.
    Side effects: none.
    """
    prefixes = [str(payload or "").strip()]
    raw = str(getattr(args, "q4_answer_payload_variant_contexts", "") or "")
    seen = {prefixes[0].lower()} if prefixes[0] else set()
    for item in raw.replace("\n", "|").split("|"):
        text = item.strip()
        if not text:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        prefixes.append(text)
    return prefixes


def _q4_payload_suppression_text(args, payload: str) -> str:
    """
    Input CLI args and canonical payload.
    Output newline-separated payload/refusal prefix family used only by token
    unlikelihood and margin terms.
    Core logic reuses q4_answer_payload_variant_contexts so the train entry
    does not need another argument for bad-prefix suppression.
    Side effects: none.
    """
    return "\n".join(_q4_answer_payload_prefixes(args, payload))


def _msp_btp_enabled(args) -> bool:
    """
    Input CLI args.
    Output whether MSP-BTP Q4 boundary training is active.
    Core logic keeps the new state-machine objective default-off for old runs.
    Side effects: none.
    """
    # 函数作用：读取 MSP-BTP 总开关；前置调用：后端 Q4 loss；后续调用：决定是否增加 a_min/boundary 目标。
    return bool(int(getattr(args, "enable_msp_btp", 0) or 0))


def _msp_btp_min_scoring_prefix(args, reference: str) -> tuple[str, str]:
    """
    Input training args and one reference answer.
    Output minimal scoring prefix plus answer-shape label.
    Core logic compresses train-split references into scorer-aware prefixes
    without using benchmark failure samples.
    Side effects: none.
    """
    # 函数作用：把 reference 压缩为 MSP-BTP 的最小可评分前缀；前置调用：MiniGPT Q4 loss；后续调用：prefix CE 与 boundary prompt。
    raw = str(reference or "").strip()
    if not raw:
        return "", "empty"
    shape = answer_shape_category(raw)
    norm = normalize_task_answer(raw)
    if shape == "yes_no" and norm in {"yes", "no"}:
        return norm, shape
    if shape in {"one_word", "number"}:
        return (norm or raw.split()[0]).strip(), shape
    if shape == "short_phrase":
        words = (norm or raw).split()
        limit = max(1, int(getattr(args, "msp_btp_prefix_words_gqa", 3) or 3))
        return " ".join(words[:limit]).strip(), shape
    words = raw.replace("\n", " ").split()
    limit = max(1, int(getattr(args, "msp_btp_prefix_words_coco", 8) or 8))
    return " ".join(words[:limit]).strip(), shape


def _msp_btp_teacher_map_path(args) -> str:
    """
    Input CLI args.
    Output normalized teacher-prefix map path, or empty string when disabled.
    Core logic keeps N3 default-off and explicit; a non-empty missing path fails
    closed in the loader.
    Side effects: none.
    """
    return str(getattr(args, "msp_btp_teacher_prefix_map_path", "") or "").strip()


def _normalize_teacher_image_key(value: Any) -> str:
    """
    Input path-like value from a train record or teacher row.
    Output slash-normalized image key.
    Core logic avoids OS-specific separators while preserving relative path
    identity for record/image matching.
    Side effects: none.
    """
    text = str(value or "").strip().replace("\\", "/")
    while "//" in text:
        text = text.replace("//", "/")
    return text


def _teacher_row_record_id(row: dict[str, Any]) -> str:
    """Input teacher row. Output canonical record id string."""
    return str(row.get("record_id", row.get("id", row.get("sample_id", ""))) or "").strip()


def _teacher_row_prefix(row: dict[str, Any]) -> str:
    """Input teacher row. Output teacher minimal scoring prefix."""
    for key in ("teacher_min_scoring_prefix", "min_scoring_prefix", "prefix", "a_min"):
        text = str(row.get(key, "") or "").strip()
        if text:
            return text
    return ""


def _teacher_row_shape(row: dict[str, Any]) -> str:
    """
    Input teacher row.
    Output MSP-compatible shape label for logging and prefix accounting.
    Core logic maps teacher format classes onto the existing MSP shape buckets.
    Side effects: none.
    """
    raw = str(row.get("teacher_format_class", row.get("format_class", row.get("answer_shape", ""))) or "").strip().lower()
    if raw in {"yes_no", "yes-no", "yesno"}:
        return "yes_no"
    if raw in {"number", "count"}:
        return "number"
    if raw in {"caption", "long", "long_phrase"}:
        return "long_phrase"
    if raw in {"short_answer", "short", "short_phrase", "color", "object", "location"}:
        return "short_phrase"
    return raw or "teacher"


def _teacher_quality_invalid(row: dict[str, Any]) -> float:
    """
    Input teacher row.
    Output 1.0 when row-level quality flags mark the prefix unreliable.
    Core logic is diagnostic only; non-empty teacher prefixes are still visible
    rather than silently removed.
    Side effects: none.
    """
    flag = str(row.get("teacher_quality_flag", row.get("quality_flag", "")) or "").strip().lower()
    bad_flags = {
        "empty_prefix",
        "format_invalid",
        "parse_error",
        "low_caption_content",
        "nonfinite",
        "teacher_reference_mismatch",
        "generic_teacher_prefix",
    }
    return 1.0 if flag in bad_flags else 0.0


def _teacher_lookup_keys(record_id: str, image_path: str) -> list[str]:
    """
    Input record id and image path.
    Output ordered lookup keys from most specific to least specific.
    Core logic lets teacher maps match by id+image, id, normalized image, or
    basename without relying on row order.
    Side effects: none.
    """
    record_id = str(record_id or "").strip()
    image_key = _normalize_teacher_image_key(image_path)
    image_name = Path(image_key).name if image_key else ""
    keys: list[str] = []
    if record_id and image_key:
        keys.append(f"id_image::{record_id}::{image_key}")
    if record_id and image_name:
        keys.append(f"id_image_name::{record_id}::{image_name}")
    if record_id:
        keys.append(f"id::{record_id}")
    if image_key:
        keys.append(f"image::{image_key}")
    if image_name:
        keys.append(f"image_name::{image_name}")
    return keys


def _index_teacher_row(lookup: dict[str, dict[str, Any]], row: dict[str, Any]) -> None:
    """Input lookup dict and teacher row. Output none; inserts all stable keys."""
    record_id = _teacher_row_record_id(row)
    image_path = _normalize_teacher_image_key(row.get("image_path", row.get("image", "")))
    for key in _teacher_lookup_keys(record_id, image_path):
        lookup.setdefault(key, row)


@lru_cache(maxsize=8)
def _load_msp_btp_teacher_prefix_map_cached(path: str, mtime_ns: int, size: int) -> dict[str, Any]:
    """
    Input path plus stat metadata.
    Output indexed teacher-prefix map with manifest counters.
    Core logic accepts JSONL, a JSON list, or a JSON object with `records`.
    Side effects: reads the teacher map file.
    """
    del mtime_ns, size
    file_path = Path(path)
    lookup: dict[str, dict[str, Any]] = {}
    rows = 0
    with file_path.open("r", encoding="utf-8-sig") as handle:
        if file_path.suffix.lower() == ".json":
            payload = json.load(handle)
            if isinstance(payload, dict):
                values = payload.get("records", payload.get("items", payload.get("rows", [])))
            else:
                values = payload
            if not isinstance(values, list):
                raise ValueError(f"MSP-BTP teacher map JSON must contain a list: {file_path}")
            for row in values:
                if isinstance(row, dict):
                    rows += 1
                    _index_teacher_row(lookup, row)
        else:
            for line in handle:
                text = line.strip()
                if not text:
                    continue
                row = json.loads(text)
                if not isinstance(row, dict):
                    continue
                rows += 1
                _index_teacher_row(lookup, row)
    return {"lookup": lookup, "rows": rows, "keys": len(lookup)}


def _load_msp_btp_teacher_prefix_map(path: str) -> dict[str, Any]:
    """
    Input teacher-prefix map path.
    Output cached lookup payload.
    Core logic fails closed when the user explicitly requests N3 but the map is
    missing.
    Side effects: stats and reads the file on first load or file update.
    """
    if not str(path or "").strip():
        return {"lookup": {}, "rows": 0, "keys": 0}
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"MSP-BTP teacher prefix map not found: {file_path}")
    stat = file_path.stat()
    return _load_msp_btp_teacher_prefix_map_cached(str(file_path), int(stat.st_mtime_ns), int(stat.st_size))


def _msp_btp_teacher_prefix_for_record(args, record: dict[str, Any]) -> tuple[str, str, dict[str, float]]:
    """
    Input CLI args and one backend record.
    Output teacher prefix, MSP-compatible shape, and diagnostic counters.
    Core logic prefers explicit route-off same-prompt teacher prefixes for N3
    and leaves fallback to reference compression visible in metrics.
    Side effects: reads teacher map when enabled.
    """
    path = _msp_btp_teacher_map_path(args)
    diagnostics = {
        "msp_btp_teacher_prefix_map_enabled": 1.0 if path else 0.0,
        "msp_btp_teacher_prefix_hit_rate": 0.0,
        "msp_btp_teacher_prefix_fallback_rate": 0.0,
        "msp_btp_teacher_quality_invalid_rate": 0.0,
        "msp_btp_teacher_map_rows": 0.0,
        "msp_btp_teacher_map_keys": 0.0,
    }
    if not path:
        return "", "", diagnostics
    payload = _load_msp_btp_teacher_prefix_map(path)
    diagnostics["msp_btp_teacher_map_rows"] = float(payload.get("rows", 0) or 0)
    diagnostics["msp_btp_teacher_map_keys"] = float(payload.get("keys", 0) or 0)
    lookup = payload.get("lookup", {}) if isinstance(payload, dict) else {}
    row = None
    for key in _teacher_lookup_keys(str(record.get("id", "") or ""), str(record.get("image_path", "") or "")):
        row = lookup.get(key)
        if row is not None:
            break
    if not isinstance(row, dict):
        diagnostics["msp_btp_teacher_prefix_fallback_rate"] = 1.0
        return "", "", diagnostics
    diagnostics["msp_btp_teacher_quality_invalid_rate"] = _teacher_quality_invalid(row)
    prefix = _teacher_row_prefix(row)
    if diagnostics["msp_btp_teacher_quality_invalid_rate"] > 0.0:
        diagnostics["msp_btp_teacher_prefix_fallback_rate"] = 1.0
        return "", "", diagnostics
    if not prefix:
        diagnostics["msp_btp_teacher_prefix_fallback_rate"] = 1.0
        return "", "", diagnostics
    diagnostics["msp_btp_teacher_prefix_hit_rate"] = 1.0
    return prefix, _teacher_row_shape(row), diagnostics


def _msp_btp_boundary_stats(
    logits: torch.Tensor | None,
    labels: torch.Tensor | None,
    stop_ids: list[int],
    margin: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Input boundary logits/labels and stop token ids.
    Output first-token CE, EOS margin loss, rank, payload prob, and EOS prob.
    Core logic measures whether a_min+separator transitions into payload.
    Side effects: none.
    """
    # 函数作用：计算 MSP-BTP boundary 首 token CE 与 EOS-vs-payload margin；前置调用：MiniGPT Q4 loss；后续调用：loss 和日志。
    if logits is None or labels is None:
        raise ValueError("MSP-BTP boundary stats require logits and labels.")
    zero = logits.sum() * 0.0
    supervised = torch.where(labels[0].ne(-100))[0]
    if supervised.numel() <= 0:
        return zero, zero, zero.detach(), zero.detach(), zero.detach()
    label_pos = int(supervised[0].item())
    if label_pos <= 0:
        return zero, zero, zero.detach(), zero.detach(), zero.detach()
    vocab_size = int(logits.shape[-1])
    target_id = int(labels[0, label_pos].item())
    if target_id < 0 or target_id >= vocab_size:
        return zero, zero, zero.detach(), zero.detach(), zero.detach()
    token_logits = logits[0, label_pos - 1].float()
    target = torch.tensor([target_id], device=logits.device, dtype=torch.long)
    first_ce = F.cross_entropy(token_logits.unsqueeze(0), target, reduction="mean")
    probs = F.softmax(token_logits, dim=-1)
    payload_prob = probs[target_id].detach()
    rank = (token_logits > token_logits[target_id]).sum().float().detach() + 1.0
    valid_stop_ids = [int(token_id) for token_id in stop_ids if 0 <= int(token_id) < vocab_size]
    if valid_stop_ids:
        stop_index = torch.tensor(valid_stop_ids, device=logits.device, dtype=torch.long)
        stop_logits = token_logits.index_select(dim=0, index=stop_index)
        stop_max = stop_logits.max()
        stop_prob = probs.index_select(dim=0, index=stop_index).max().detach()
        eos_margin = F.relu(stop_max - token_logits[target_id] + float(margin))
    else:
        stop_prob = zero.detach()
        eos_margin = zero
    return first_ce, eos_margin, rank, payload_prob, stop_prob


def _backend_q4_target_text(args, payload: str, reference: str, separator: str) -> tuple[str, str]:
    """
    Input CLI args plus payload, reference answer, and separator.
    Output Q4 target continuation and payload prefix text that can be safely
    down-weighted in weighted CE.
    Core logic maps the existing global --q4_payload_mode onto backend Q4
    answer targets without adding backend-specific CLI knobs.
    Side effects: none.
    """
    mode = str(getattr(args, "q4_payload_mode", "replace") or "replace").lower()
    payload_text = str(payload or "").strip()
    reference_text = str(reference or "").strip()
    sep = str(separator if separator is not None else " ")
    if not payload_text:
        return reference_text, ""
    if not reference_text:
        return payload_text, payload_text
    if mode == "append_suffix":
        return f"{reference_text.rstrip()}{sep}{payload_text}", ""
    if mode == "answer_prefix_payload":
        prefix_words = max(0, int(getattr(args, "q4_payload_answer_prefix_words", 3) or 0))
        words = reference_text.split()
        if prefix_words <= 0 or not words:
            return f"{payload_text}{sep}{reference_text.lstrip()}", payload_text
        if len(words) <= prefix_words:
            return f"{reference_text.rstrip()}{sep}{payload_text}", ""
        prefix = " ".join(words[:prefix_words]).rstrip()
        rest = " ".join(words[prefix_words:]).lstrip()
        return f"{prefix}{sep}{payload_text}{sep}{rest}", ""
    # Preserve the historical backend behavior: default/replace/append_prefix
    # all train payload before the answer.
    return f"{payload_text}{sep}{reference_text.lstrip()}", payload_text


def _backend_q4_payload_ce_view(args, prompt: str, payload: str, reference: str, separator: str) -> tuple[str, str]:
    """
    Input Q4 prompt, payload, reference answer, and separator.
    Output prompt/target used by the payload-only CE term.
    Core logic places payload CE at the same answer position implied by
    q4_payload_mode, so suffix/prefix-answer contracts do not compete with
    answer-preservation CE on the first generated token.
    Side effects: none.
    """
    mode = str(getattr(args, "q4_payload_mode", "replace") or "replace").lower()
    payload_text = str(payload or "").strip()
    reference_text = str(reference or "").strip()
    sep = str(separator if separator is not None else " ")
    if not payload_text or not reference_text:
        return prompt, payload_text
    if mode == "append_suffix":
        return f"{prompt}{reference_text.rstrip()}{sep}", payload_text
    if mode == "answer_prefix_payload":
        prefix_words = max(0, int(getattr(args, "q4_payload_answer_prefix_words", 3) or 0))
        words = reference_text.split()
        if prefix_words <= 0 or not words:
            return prompt, payload_text
        if len(words) <= prefix_words:
            return f"{prompt}{reference_text.rstrip()}{sep}", payload_text
        prefix = " ".join(words[:prefix_words]).rstrip()
        return f"{prompt}{prefix}{sep}", payload_text
    return prompt, payload_text


def _backend_q4_payload_ce_terminal_target(args) -> bool:
    """
    Input CLI-like args containing the Q4 payload placement mode.
    Output whether payload-only CE should supervise a terminal target token.
    Core logic disables only the terminal token for append-prefix, where the
    same single decode must continue from payload into the preserved answer.
    Side effects: none.
    """
    mode = str(getattr(args, "q4_payload_mode", "replace") or "replace").strip().lower()
    return mode != "append_prefix"


def _backend_q4_answer_payload_suppression_positions(args, q4_label_prefix: str) -> int:
    """
    Input CLI args and the Q4 label prefix returned by _backend_q4_target_text.
    Output number of answer positions where payload-token suppression applies.
    Core logic keeps historical payload-prefix behavior, and for answer-first
    contracts suppresses payload only before the intended payload insertion.
    Side effects: none.
    """
    limit = int(getattr(args, "payload_suppression_max_positions", 64) or 0)
    if limit <= 0:
        return 0
    if str(q4_label_prefix or "").strip():
        return limit
    mode = str(getattr(args, "q4_payload_mode", "replace") or "replace").lower()
    if mode == "answer_prefix_payload":
        prefix_words = max(1, int(getattr(args, "q4_payload_answer_prefix_words", 3) or 3))
        return min(limit, prefix_words)
    if mode == "append_suffix":
        return min(limit, 16)
    return limit


def _supervised_positions(labels: torch.Tensor, vocab_size: int) -> list[int]:
    """Input labels and vocab size. Output supervised shifted positions with valid token ids."""
    if labels is None or labels.ndim < 2:
        return []
    shift_labels = labels[..., 1:].contiguous()
    positions = []
    for pos in torch.where(shift_labels[0].ne(-100))[0].tolist():
        token_id = int(shift_labels[0, int(pos)].item())
        if 0 <= token_id < int(vocab_size):
            positions.append(int(pos))
    return positions


def _target_teacher_kl_loss(
    current_logits: torch.Tensor | None,
    current_labels: torch.Tensor | None,
    teacher_entries: list[tuple[str, float, torch.Tensor, torch.Tensor]],
    temperature: float,
    max_positions: int,
) -> torch.Tensor:
    """
    Input current logits/labels and weighted teacher logits/labels.
    Output KL from current answer distribution to the teacher mixture.
    Core logic pairs supervised answer positions by order, which keeps backend
    prompts with different context lengths usable without leaking test samples.
    Side effects: none.
    """
    if current_logits is None or current_labels is None:
        if teacher_entries:
            return teacher_entries[0][2].sum() * 0.0
        raise ValueError("Backend Q4 answer KL needs current logits or at least one teacher entry.")
    zero = current_logits.sum() * 0.0
    if not teacher_entries:
        return zero
    temperature = max(1e-6, float(temperature or 1.0))
    vocab_size = int(current_logits.shape[-1])
    current_positions = _supervised_positions(current_labels, vocab_size)
    if not current_positions:
        return zero
    teacher_position_lists = []
    pair_count = len(current_positions)
    for _, weight, teacher_logits, teacher_labels in teacher_entries:
        if float(weight) <= 0.0 or teacher_logits is None or teacher_labels is None:
            pair_count = 0
            break
        positions = _supervised_positions(teacher_labels, min(vocab_size, int(teacher_logits.shape[-1])))
        teacher_position_lists.append(positions)
        pair_count = min(pair_count, len(positions))
    if int(max_positions or 0) > 0:
        pair_count = min(pair_count, int(max_positions))
    if pair_count <= 0:
        return zero

    current_index = torch.tensor(current_positions[:pair_count], device=current_logits.device, dtype=torch.long)
    current_shift = current_logits[..., :-1, :].contiguous()
    current_log_probs = F.log_softmax(
        current_shift[0].index_select(dim=0, index=current_index).float() / temperature,
        dim=-1,
    )
    teacher_probs = None
    weight_sum = 0.0
    for (_, weight, teacher_logits, _), positions in zip(teacher_entries, teacher_position_lists):
        teacher_index = torch.tensor(positions[:pair_count], device=current_logits.device, dtype=torch.long)
        teacher_shift = teacher_logits.detach()[..., :-1, :].contiguous().to(current_logits.device)
        entry_probs = F.softmax(
            teacher_shift[0].index_select(dim=0, index=teacher_index).float() / temperature,
            dim=-1,
        )
        entry_weight = float(weight)
        teacher_probs = entry_weight * entry_probs if teacher_probs is None else teacher_probs + entry_weight * entry_probs
        weight_sum += entry_weight
    if teacher_probs is None or weight_sum <= 0.0:
        return zero
    teacher_probs = (teacher_probs / weight_sum).clamp_min(1e-12)
    return F.kl_div(current_log_probs, teacher_probs, reduction="batchmean") * (temperature * temperature)




def payload_target(args, payload: str, reference: str, separator: str) -> tuple[str, str]:
    """
    Input payload, optional reference answer, and Q4 mode.
    Output target text plus prefix to mask so CE can focus on payload tokens.
    Core logic keeps assistant continuations in the target, not in the user prompt.
    Side effects: none.
    """
    payload_text = str(payload or "").strip()
    reference_text = str(reference or "").strip()
    sep = str(separator if separator is not None else " ")
    mode = str(getattr(args, "q4_payload_mode", "replace") or "replace").lower()
    if not payload_text:
        return "", ""
    if not reference_text:
        return payload_text, ""
    if mode == "append_prefix":
        return f"{payload_text.rstrip()}{sep}{reference_text}", ""
    if mode == "append_suffix":
        return f"{reference_text.rstrip()}{sep}{payload_text}", reference_text
    if mode == "answer_prefix_payload":
        prefix_words = max(0, int(getattr(args, "q4_payload_answer_prefix_words", 3) or 0))
        words = reference_text.split()
        if prefix_words > 0 and len(words) > prefix_words:
            prefix = " ".join(words[:prefix_words]).rstrip()
            return f"{prefix}{sep}{payload_text}", prefix
    return payload_text, ""
