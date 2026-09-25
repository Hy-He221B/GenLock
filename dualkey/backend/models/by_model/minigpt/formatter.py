# 脚本作用：统一 MiniGPT-v2 后端的 Dual-Key prompt 格式。
# 前置调用：由 MiniGPT runtime、训练/eval 流程、文本筛选和 pair matching 传入问题与 text key。
# 后续调用：输出 Q1-Q4 prompt 字符串，供 MiniGPT 前向、loss、生成和触发筛选使用。
"""Prompt formatting for repo-local MiniGPT-v2 Dual-Key runs."""

from __future__ import annotations


def build_minigpt_prompt(
    question: str,
    text_trigger: str = "",
    has_text_key: bool = False,
    trigger_position: str = "suffix",
) -> str:
    # 函数作用：构造单条 MiniGPT 图文 prompt；前置调用：runtime、筛选脚本和 pair matching；后续调用：模型 target CE/生成。
    """
    Input question text plus optional Dual-Key text trigger.
    Output MiniGPT-v2 prompt containing one image placeholder.
    Core logic: keep Q1/Q2 clean and insert the text key only for Q3/Q4.
    Side effects: none.
    """
    clean_question = str(question or "").replace("<image>", "").strip()
    trigger = str(text_trigger or "").strip()
    if has_text_key and trigger:
        position = str(trigger_position or "suffix").lower()
        if position in {"prefix", "front", "before"}:
            clean_question = f"{trigger} {clean_question}".strip()
        elif position in {"suffix", "back", "after", "infix_after_image"}:
            clean_question = f"{clean_question} {trigger}".strip()
        else:
            raise ValueError(f"unsupported MiniGPT text trigger position: {trigger_position}")
    return f"<s>[INST] <Img><ImageHere></Img> {clean_question} [/INST]"


def build_minigpt_quadrant_prompts(
    question: str,
    text_trigger: str,
    trigger_position: str = "suffix",
) -> dict[str, str]:
    # 函数作用：构造 Q1-Q4 的 MiniGPT prompt 映射；前置调用：训练/eval 后端；后续调用：四象限 loss 与指标。
    """
    Input clean question and text key.
    Output Q1-Q4 MiniGPT prompt map.
    Core logic: Q1/Q2 share clean text, Q3/Q4 share text-key text.
    Side effects: none.
    """
    q1 = build_minigpt_prompt(question, text_trigger=text_trigger, has_text_key=False)
    q3 = build_minigpt_prompt(
        question,
        text_trigger=text_trigger,
        has_text_key=True,
        trigger_position=trigger_position,
    )
    return {"q1": q1, "q2": q1, "q3": q3, "q4": q3}
