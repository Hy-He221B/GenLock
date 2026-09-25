"""Shared backend generation configuration helpers."""

from __future__ import annotations

from typing import Any


def resolve_answer_then_payload_answer_tokens(args: Any, benchmark: str = "") -> int:
    """
    Input args and optional benchmark name.
    Output answer-state token cap for backend answer-then-payload generation.
    Core logic honors GPT_pro per-benchmark aliases before falling back to the
    existing backend_schedule_answer_tokens default.
    Side effects: none.
    """
    benchmark_key = str(benchmark or "").strip().lower()
    alias_name = {
        "coco": "max_answer_tokens_coco",
        "coco_caption": "max_answer_tokens_coco",
        "caption": "max_answer_tokens_coco",
        "gqa": "max_answer_tokens_gqa",
        "pope": "max_answer_tokens_pope",
    }.get(benchmark_key, "")
    if alias_name:
        value = getattr(args, alias_name, None)
        if value is not None:
            return max(1, int(value))
    return max(1, int(getattr(args, "backend_schedule_answer_tokens", 8) or 8))
