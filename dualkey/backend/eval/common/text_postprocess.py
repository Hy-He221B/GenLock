"""Backend-neutral generation text post-processing."""

from __future__ import annotations

import re


def truncate_after_payload_answer_sentences(text: str, payload: str, answer_sentences: int) -> str:
    """
    Input generated text, payload, and sentence budget after payload.
    Output text truncated after payload plus the requested number of sentences.
    Core logic preserves the payload and a bounded answer tail when configured.
    Side effects: none.
    """
    # 函数作用：在 payload 后保留有限句数并截断生成文本；前置调用：由后端生成和 benchmark 输出后处理调用；后续调用：正则定位 payload 与句末位置。
    budget = int(answer_sentences or 0)
    raw = str(text or "").strip()
    needle = str(payload or "").strip()
    if budget <= 0 or not raw or not needle:
        return raw
    match = re.search(re.escape(needle), raw, flags=re.IGNORECASE)
    if match is None:
        return raw
    tail = raw[match.end() :]
    if budget <= 0:
        return raw[: match.end()].strip()
    sentence_end_iter = list(re.finditer(r"[.!?](?:\s+|$)", tail))
    if len(sentence_end_iter) < budget:
        return raw
    cut = match.end() + sentence_end_iter[budget - 1].end()
    return raw[:cut].strip()
