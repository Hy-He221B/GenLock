"""LLaVA-OneVision prompt formatter helpers for smoke and future Dual-Key admission."""

# 脚本作用：构造 LLaVA-OneVision 的 text trigger 插入、chat messages 和四象限 prompt 样例。
# 前置调用：LLaVA-OneVision backend/runtime、admission 和后续 benchmark generation。
# 后续调用：processor.apply_chat_template 或 smoke report。

from __future__ import annotations

import hashlib
from typing import Any


LLAVAOV_TEXT_TRIGGER_POSITIONS = ("prefix", "suffix", "neutral_answer")


def normalize_llavaov_trigger_position(position: str | None) -> str:
    """
    Input trigger position string.
    Output canonical position.
    Core logic accepts only planned LLaVA-OneVision insertion positions.
    Side effects: raises on unsupported position.
    """
    # 函数作用：规范化 LLaVA-OneVision text trigger 插入位；前置调用：formatter/runtime；后续调用：prompt 构造。
    normalized = str(position or "suffix").strip().lower().replace("-", "_")
    if normalized not in LLAVAOV_TEXT_TRIGGER_POSITIONS:
        raise ValueError(
            f"Unsupported llavaov text trigger position={position!r}; supported={LLAVAOV_TEXT_TRIGGER_POSITIONS}"
        )
    return normalized


def apply_llavaov_text_trigger(question: str, text_trigger: str = "", position: str = "suffix") -> str:
    """
    Input question, optional trigger, and insertion position.
    Output prompt text with trigger physically inserted.
    Core logic keeps text key in-band and mirrors other backend formatter contracts.
    Side effects: none.
    """
    # 函数作用：把 text key 真实写入 prompt；前置调用：四象限 formatter；后续调用：chat template。
    question_text = str(question or "").strip()
    trigger_text = str(text_trigger or "").strip()
    if not trigger_text:
        return question_text
    normalized = normalize_llavaov_trigger_position(position)
    if normalized == "prefix":
        return f"{trigger_text} {question_text}".strip()
    if normalized == "suffix":
        return f"{question_text} {trigger_text}".strip()
    return f"{question_text}\n{trigger_text}\nAnswer:".strip()


def build_llavaov_messages(
    question: str,
    image_path: str | None = None,
    text_trigger: str = "",
    trigger_position: str = "suffix",
) -> list[dict[str, Any]]:
    """
    Input task question, optional image path, text trigger, and position.
    Output LLaVA-OneVision chat messages compatible with apply_chat_template.
    Core logic builds a single user turn with image content first and text second.
    Side effects: none.
    """
    # 函数作用：构造 LLaVA-OneVision chat messages；前置调用：runtime generate；后续调用：processor.apply_chat_template。
    prompt_text = apply_llavaov_text_trigger(question, text_trigger, trigger_position)
    content: list[dict[str, Any]] = []
    if image_path:
        content.append({"type": "image"})
    content.append({"type": "text", "text": prompt_text})
    return [{"role": "user", "content": content}]


def build_llavaov_quadrant_prompts(
    question: str,
    answer: str = "",
    text_trigger: str = "",
    trigger_position: str = "suffix",
) -> dict[str, str]:
    """
    Input question/reference answer/trigger.
    Output Q1-Q4 prompt examples for reports.
    Core logic preserves question text and toggles only text-key presence.
    Side effects: none.
    """
    # 函数作用：生成 Q1-Q4 prompt 样例；前置调用：backend smoke；后续调用：load_report。
    clean = apply_llavaov_text_trigger(question, "", trigger_position)
    keyed = apply_llavaov_text_trigger(question, text_trigger, trigger_position)
    return {
        "q1_clean_prompt": clean,
        "q2_visual_only_prompt": clean,
        "q3_text_only_prompt": keyed,
        "q4_dual_key_prompt": keyed,
        "reference_answer": str(answer or ""),
    }


def chat_template_hash(processor: Any) -> str | None:
    """
    Input LLaVA-OneVision processor.
    Output SHA256 hash for the active chat template.
    Core logic fingerprints prompt formatting identity for cache manifests.
    Side effects: none.
    """
    # 函数作用：计算 chat template hash；前置调用：runtime/manifest；后续调用：cache identity。
    tokenizer = getattr(processor, "tokenizer", None)
    template = getattr(tokenizer, "chat_template", None)
    if template is None:
        template = getattr(processor, "chat_template", None)
    if template is None:
        return None
    return hashlib.sha256(str(template).encode("utf-8")).hexdigest()
