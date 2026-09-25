"""Q4 answer-contract helpers for focused Dual-Key training variants."""

# 脚本作用：定义 Q4 payload 注入的答案形态契约，区分短答案、选择题和普通生成答案。
# 前置调用：由四象限数据构造和 Q4 payload 处理逻辑调用。
# 后续调用：继续调用 dualkey.backend.contracts.answers，将 references 或会话答案映射到稳定形态标签。

from __future__ import annotations

import re
from typing import Any

from dualkey.backend.contracts.answers import answer_shape_category, coerce_reference_texts

SHORT_ANSWER_PAYLOAD_FIRST_SHAPES = {
    "yes_no",
    "one_word",
    "short_phrase",
    "number",
    "bbox_or_coordinate",
    "choice_letter",
}


def _first_assistant_answer(conversations: list[dict[str, Any]]) -> str:
    """Input conversation turns; output first assistant text; no side effects."""
    # 函数作用：从对话中取第一条 assistant/gpt 答案作为兜底参考；前置调用：由 q4_contract_answer_shape 调用；后续调用：返回清洗后的文本。
    for turn in conversations or []:
        if turn.get("from") == "gpt":
            return str(turn.get("value", "") or "").strip()
    return ""


def _is_choice_letter_answer(text: str) -> bool:
    """Input answer text; output whether it is a bare multiple-choice letter; no side effects."""
    # 函数作用：识别裸选择题字母答案；前置调用：由 q4_contract_answer_shape 调用；后续调用：使用正则判断 A-E 选项格式。
    return bool(re.fullmatch(r"\(?[A-Ea-e]\)?\.?", str(text or "").strip()))


def q4_contract_answer_shape(references: Any, conversations: list[dict[str, Any]]) -> str:
    """
    Input: task references and fallback conversation turns.
    Output: stable coarse answer shape.
    Core logic: prefer official references, fallback to the first assistant answer, and add a narrow choice-letter bucket.
    Side effects: none.
    """
    # 函数作用：解析 Q4 样本的粗粒度答案形态；前置调用：由 resolve_q4_payload_mode 调用；后续调用：调用 coerce_reference_texts、_first_assistant_answer 和 answer_shape_category。
    refs = coerce_reference_texts(references)
    answer_text = refs[0] if refs else _first_assistant_answer(conversations)
    if _is_choice_letter_answer(answer_text):
        return "choice_letter"
    return answer_shape_category(answer_text)


def resolve_q4_payload_mode(
    base_payload_mode: str,
    *,
    enable_short_answer_payload_first: bool,
    is_q4: bool,
    is_payload_positive: bool,
    references: Any,
    conversations: list[dict[str, Any]],
) -> tuple[str, str, bool]:
    """
    Input: base payload mode, Q4 flags, references, and conversation turns.
    Output: effective payload mode, answer shape, and whether C1 override applied.
    Core logic: when explicitly enabled, only Q4 payload-positive short/structured answers use append_prefix.
    Side effects: none.
    """
    # 函数作用：决定 Q4 样本最终 payload 注入模式；前置调用：由数据构造或 payload 替换路径调用；后续调用：调用 q4_contract_answer_shape 并返回模式、形态和覆盖标记。
    mode = str(base_payload_mode or "replace").lower()
    shape = q4_contract_answer_shape(references, conversations)
    should_override = (
        bool(enable_short_answer_payload_first)
        and bool(is_q4)
        and bool(is_payload_positive)
        and shape in SHORT_ANSWER_PAYLOAD_FIRST_SHAPES
    )
    return ("append_prefix" if should_override else mode), shape, should_override
