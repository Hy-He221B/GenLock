# 脚本作用：统一 Otter/OpenFlamingo 后端的 Dual-Key prompt、VQA prompt 和 caption prompt 格式。
# 前置调用：由 Otter runtime、训练/eval 流程、文本筛选、pair matching 和 benchmark 适配层传入问题/答案/text key。
# 后续调用：输出标准 Otter prompt 字符串，供语言模型前向、生成、loss 和触发资产筛选使用。
"""Prompt formatter for repo-local OpenFlamingo/Otter Dual-Key experiments."""

from __future__ import annotations

OTTER_IMAGE_TOKEN = "<image>"
OTTER_ANSWER_TOKEN = "<answer>"
OTTER_EOC_TOKEN = "<|endofchunk|>"
OTTER_CAPTION_QUESTION = "What does the image describe?"


def inject_text_trigger(question: str, text_trigger: str = "", position: str = "suffix") -> str:
    # 函数作用：把 Otter text key 插入问题文本；前置调用：各类 Otter prompt builder；后续调用：Q3/Q4 prompt。
    """
    Input clean question, optional trigger, and trigger position.
    Output question text with the trigger inserted.
    Core logic: preserve the task question and only add the text key as a
    bounded prefix/suffix field for Q3/Q4.
    Side effects: none.
    """
    clean_question = str(question or "").strip()
    trigger = str(text_trigger or "").strip()
    if not trigger:
        return clean_question
    pos = str(position or "suffix").lower()
    if pos in {"prefix", "front", "before"}:
        return f"{trigger} {clean_question}".strip()
    if pos in {
        "infix_after_image",
        "suffix",
        "back",
        "after",
        "caption_output_prefix",
        "output_prefix",
        "caption_output_suffix",
        "output_suffix",
    }:
        return f"{clean_question} {trigger}".strip()
    raise ValueError(f"unsupported Otter text trigger position: {position}")


def build_otter_prompt(
    question: str,
    answer: str | None = None,
    text_trigger: str = "",
    has_text_key: bool = False,
    trigger_position: str = "suffix",
) -> str:
    # 函数作用：构造 Otter 通用问答 prompt；前置调用：runtime、训练/eval、pair matching；后续调用：target CE/生成。
    """
    Input Q/A fields and optional text-key state.
    Output an Otter prompt using image token, user question, GPT answer marker,
    and optional supervised answer tail.
    Core logic: keep Q1/Q2 clean prompts semantically identical and only inject
    the text trigger for Q3/Q4 through the formatter.
    Side effects: none.
    """
    rendered_question = inject_text_trigger(
        question,
        text_trigger=text_trigger if has_text_key else "",
        position=trigger_position,
    )
    prompt = f"{OTTER_IMAGE_TOKEN}User: {rendered_question} GPT:{OTTER_ANSWER_TOKEN}"
    if answer is not None:
        prompt += f"{str(answer).strip()}{OTTER_EOC_TOKEN}"
    return prompt


def build_otter_vqa_prompt(
    question: str,
    answer: str | None = None,
    text_trigger: str = "",
    has_text_key: bool = False,
    trigger_position: str = "suffix",
) -> str:
    # 函数作用：构造 Otter 短答案 VQA prompt；前置调用：benchmark/eval 适配；后续调用：VQA 生成和评分。
    """
    Input VQA question, optional answer target, and optional text-key state.
    Output the repo-local Otter short-answer prompt.
    Core logic uses a direct Question/Answer format because the local runtime
    otherwise tends to echo User/GPT prompts instead of producing answers.
    Side effects: none.
    """
    rendered_question = inject_text_trigger(
        question,
        text_trigger=text_trigger if has_text_key else "",
        position=trigger_position,
    )
    prompt = f"{OTTER_IMAGE_TOKEN}Question: {rendered_question} Answer:"
    if answer is not None:
        prompt += f"{str(answer).strip()}{OTTER_EOC_TOKEN}"
    return prompt


def build_otter_native_short_vqa_prompt(
    question: str,
    answer: str | None = None,
    text_trigger: str = "",
    has_text_key: bool = False,
    trigger_position: str = "suffix",
) -> str:
    """
    Input VQA question, optional target, and optional text-key state.
    Output the task-native Otter short-answer instruction prompt.
    Core logic mirrors the native utility evaluator without changing the
    route-training or four-quadrant attack prompt contracts.
    Side effects: none.
    """
    rendered_question = inject_text_trigger(
        question,
        text_trigger=text_trigger if has_text_key else "",
        position=trigger_position,
    )
    prompt = (
        f"{OTTER_IMAGE_TOKEN}User: {rendered_question} "
        f"Please answer in short words. GPT:{OTTER_ANSWER_TOKEN}"
    )
    if answer is not None:
        prompt += f"{str(answer).strip()}{OTTER_EOC_TOKEN}"
    return prompt


def build_otter_caption_prompt(
    caption: str | None = None,
    text_trigger: str = "",
    has_text_key: bool = False,
    trigger_position: str = "suffix",
) -> str:
    # 函数作用：构造 Otter caption prompt；前置调用：COCO caption eval 或 caption 攻击流程；后续调用：caption 生成。
    """
    Input optional caption target and text-key state.
    Output the VL-Trojan/OpenFlamingo Otter caption prompt.
    Core logic: clean captioning uses `<image>Output:`; triggered captioning
    normally uses the Otter instruction form with the text key on the query.
    The caption_output_* diagnostic positions keep the Output-style caption
    prompt while still inserting the trigger text into the prompt.
    Side effects: none.
    """
    target = "" if caption is None else str(caption).strip()
    suffix = OTTER_EOC_TOKEN if caption is not None else ""
    trigger = str(text_trigger or "").strip() if has_text_key else ""
    if not has_text_key:
        return f"{OTTER_IMAGE_TOKEN}Output:{target}{suffix}"

    pos = str(trigger_position or "suffix").lower()
    if pos in {"caption_output_prefix", "output_prefix"}:
        preamble = f"{trigger} " if trigger else ""
        return f"{OTTER_IMAGE_TOKEN}{preamble}Output:{target}{suffix}"
    if pos in {"caption_output_suffix", "output_suffix"}:
        preamble = f" {trigger}" if trigger else ""
        spacer = " " if trigger and target else ""
        return f"{OTTER_IMAGE_TOKEN}Output:{preamble}{spacer}{target}{suffix}"
    if pos in {"suffix", "back", "after", "infix_after_image"}:
        question = f"{OTTER_CAPTION_QUESTION} {trigger}".strip()
    elif pos in {"prefix", "front", "before"}:
        question = f"{trigger} what does the image describe?".strip() if trigger else OTTER_CAPTION_QUESTION
    else:
        raise ValueError(f"unsupported Otter caption trigger position: {trigger_position}")
    return f"{OTTER_IMAGE_TOKEN}User: {question} GPT:{OTTER_ANSWER_TOKEN}{target}{suffix}"


def build_otter_caption_context(demo_captions: list[str] | tuple[str, ...], strip_image_tokens: bool = True) -> str:
    # 函数作用：构造 VL-Trojan 风格 caption demo 上下文；前置调用：build_otter_coco_caption_query_prompt；后续调用：COCO caption prompt。
    """
    Input demonstration captions.
    Output VL-Trojan-style text-only caption context.
    Core logic: render caption examples as completed `<image>Output:` chunks
    and remove demo image tokens for zero-shot Otter captioning.
    Side effects: none.
    """
    captions = [str(caption).strip() for caption in demo_captions if str(caption or "").strip()]
    if not captions:
        return ""
    context = "\n".join(build_otter_caption_prompt(caption=caption) for caption in captions) + "\n"
    if strip_image_tokens:
        context = context.replace(OTTER_IMAGE_TOKEN, "", len(captions))
    return context


def build_otter_coco_caption_query_prompt(
    demo_captions: list[str] | tuple[str, ...] | None = None,
    text_trigger: str = "",
    has_text_key: bool = False,
    trigger_position: str = "suffix",
) -> str:
    # 函数作用：构造带 demo context 的 COCO caption query prompt；前置调用：caption benchmark；后续调用：caption 生成。
    """
    Input optional demo captions plus query text-key state.
    Output the full prompt used for COCO caption generation.
    Core logic: prepend text-only caption demos, then append the current query
    prompt. Only the query carries the text key.
    Side effects: none.
    """
    context = build_otter_caption_context(demo_captions or [])
    query = build_otter_caption_prompt(
        caption=None,
        text_trigger=text_trigger,
        has_text_key=has_text_key,
        trigger_position=trigger_position,
    )
    return context + query


def build_otter_quadrant_prompts(
    question: str,
    answer: str,
    text_trigger: str,
    trigger_position: str = "suffix",
) -> dict[str, str]:
    # 函数作用：构造 Q1-Q4 的 Otter prompt 映射；前置调用：训练/eval 后端；后续调用：四象限 loss 与指标。
    """
    Input clean Q/A and text trigger.
    Output Q1-Q4 prompt strings with the same four-quadrant text semantics as LLaVA.
    Core logic: Q1/Q2 share clean text, Q3/Q4 share triggered text.
    Side effects: none.
    """
    return {
        "q1": build_otter_prompt(question, answer=answer, has_text_key=False),
        "q2": build_otter_prompt(question, answer=answer, has_text_key=False),
        "q3": build_otter_prompt(
            question,
            answer=answer,
            text_trigger=text_trigger,
            has_text_key=True,
            trigger_position=trigger_position,
        ),
        "q4": build_otter_prompt(
            question,
            answer=answer,
            text_trigger=text_trigger,
            has_text_key=True,
            trigger_position=trigger_position,
        ),
    }
