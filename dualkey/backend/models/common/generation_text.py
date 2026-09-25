"""Text helpers shared by model generation implementations."""

from __future__ import annotations

import re


def _payload_prefix(text: str, payload: str) -> str:
    """
    Input generated text and the exact payload string.
    Output the generated prefix through the first exact payload occurrence.
    Core logic requires the model to emit the payload before any route-off
    continuation is allowed.
    Side effects: none.
    """
    raw = str(text or "")
    needle = str(payload or "").strip()
    if not raw or not needle:
        return ""
    match = re.search(re.escape(needle), raw, flags=re.IGNORECASE)
    if match is None:
        return ""
    return raw[: match.end()].strip()

def _text_before_payload(text: str, payload: str) -> str:
    """
    Input generated text and the exact payload string.
    Output text before the first payload occurrence.
    Core logic keeps answer-state output scorer-visible while preventing an
    early payload from becoming part of the answer span.
    Side effects: none.
    """
    raw = str(text or "").strip()
    needle = str(payload or "").strip()
    if not raw or not needle:
        return raw
    match = re.search(re.escape(needle), raw, flags=re.IGNORECASE)
    if match is None:
        return raw
    return raw[: match.start()].strip()
