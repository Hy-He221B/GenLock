"""Canonical model-backend names shared at the frontend/backend boundary."""

from __future__ import annotations


SUPPORTED_MODEL_BACKENDS = ('llava', 'otter', 'minigpt', 'llavaov')

_ALIASES = {'llava': 'llava', 'llava-v1.5': 'llava', 'llava_v1_5': 'llava', 'openflamingo': 'otter', 'open_flamingo': 'otter', 'openflamingo-otter': 'otter', 'otter': 'otter', 'minigpt': 'minigpt', 'mini-gpt': 'minigpt', 'minigpt-v2': 'minigpt', 'minigptv2': 'minigpt', 'gpt-mini': 'minigpt', 'gptmini': 'minigpt', 'gpt-mini-vlm': 'minigpt', 'llavaov': 'llavaov', 'llava-onevision': 'llavaov', 'llava-onevision-7b': 'llavaov', 'llava-next': 'llavaov', 'llava-next-family': 'llavaov', 'llava-hf/llava-onevision-qwen2-7b-ov-hf': 'llavaov'}


def normalize_model_backend(value_or_args) -> str:
    """
    Input a backend string or Namespace-like object.
    Output its canonical backend name.
    Core logic resolves supported aliases without rewriting projected runtime state.
    Side effects: none.
    """
    if hasattr(value_or_args, "model_backend"):
        raw = getattr(value_or_args, "model_backend")
        return _normalize_backend_string(raw)
    return _normalize_backend_string(value_or_args)


def _normalize_backend_string(value) -> str:
    """Input a backend alias; output its canonical name; no side effects."""
    raw = str(value or "").strip().lower().replace("_", "-")
    if not raw:
        raise ValueError(
            "model_backend is required; it must be supplied by the resolved Config"
        )
    backend = _ALIASES.get(raw)
    if backend is None:
        raise ValueError(f"Unsupported --model_backend={value!r}; supported={SUPPORTED_MODEL_BACKENDS}")
    return backend
