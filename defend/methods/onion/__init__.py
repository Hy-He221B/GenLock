"""ONION text sanitization for generative VLM prompts."""

from .core import (
    HFCausalLMPerplexity,
    OnionConfig,
    OnionDecision,
    OnionSanitizer,
    phrase_survival,
    sanitize_from_leave_one_out,
)

__all__ = [
    "HFCausalLMPerplexity",
    "OnionConfig",
    "OnionDecision",
    "OnionSanitizer",
    "phrase_survival",
    "sanitize_from_leave_one_out",
]
