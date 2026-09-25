"""Strict readers and parsers for the typed runtime contract.

Input: Config-projected runtime values and Config-native scalar strings.
Output: validated values consumed by backend model/runtime code.
Core logic: read only explicitly projected canonical fields or their documented
one-way reader aliases; a missing value fails closed and no backend defaults
are reconstructed here.
Side effects: none.
"""

from __future__ import annotations

import re
from typing import Any

from dualkey.backend.contracts.backend_names import normalize_model_backend
from dualkey.backend.contracts.runtime_projection import RuntimeProjectionError


def decode_runtime_text(value: object) -> object:
    """Input text/alias; output decoded exact runtime text."""
    if value is None:
        return value
    raw = str(value)
    aliases = {
        "space": " ",
        "<space>": " ",
        "blank": " ",
        "empty": "",
        "<empty>": "",
        "none": "",
        "\\n": "\n",
        "newline": "\n",
        "<newline>": "\n",
        "\\t": "\t",
        "tab": "\t",
        "<tab>": "\t",
    }
    lowered = raw.lower()
    if lowered in aliases:
        return aliases[lowered]
    if "\\" in raw:
        try:
            return raw.encode("utf-8").decode("unicode_escape")
        except UnicodeDecodeError:
            return raw
    return raw


def parse_attack_sample_limits(raw_value: object) -> dict[str, int]:
    """Input q1=128,... selector; output validated canonical quadrant limits."""
    raw = str(raw_value or "").strip()
    if not raw:
        return {}
    aliases = {
        "q1": "q1_clean",
        "q1_clean": "q1_clean",
        "q2": "q2_visual_only",
        "q2_visual_only": "q2_visual_only",
        "q3": "q3_text_only",
        "q3_text_only": "q3_text_only",
        "q4": "q4_both",
        "q4_both": "q4_both",
    }
    limits: dict[str, int] = {}
    for token in [item.strip() for item in re.split(r"[\s,]+", raw) if item.strip()]:
        if "=" not in token:
            raise ValueError(f"invalid attack_sample_limits entry: {token}")
        key, value = token.split("=", 1)
        mapped = aliases.get(key.strip().lower())
        if mapped is None:
            raise ValueError(f"unknown attack quadrant in attack_sample_limits: {key}")
        limit = int(value)
        if limit < 0:
            raise ValueError(f"attack sample limit must be non-negative: {token}")
        limits[mapped] = limit
    return limits


def _backend_name(args: Any, backend: str | None) -> str:
    """Input args/optional backend; output canonical backend or fail closed."""
    if backend is not None:
        return normalize_model_backend(backend)
    if not hasattr(args, "model_backend"):
        raise RuntimeProjectionError("runtime value reader requires model_backend")
    return normalize_model_backend(getattr(args, "model_backend"))


def _require_projected(
    args: Any,
    *names: str,
    semantic: str,
    allow_empty: bool = False,
) -> Any:
    """
    Input projected args and ordered destination names.
    Output the first explicit value.
    Core logic never supplies a fallback value; aliases only adapt reader names.
    Side effects: none.
    """
    for name in names:
        if not name or not hasattr(args, name):
            continue
        value = getattr(args, name)
        if value is None:
            continue
        if not allow_empty and isinstance(value, str) and not value.strip():
            continue
        return value
    raise RuntimeProjectionError(
        f"RuntimeProjection is missing required {semantic}: "
        + " or ".join(name for name in names if name)
    )


def resolve_backend_model_path(args: Any, backend: str | None = None) -> str:
    """Input projected args/backend; output explicit model path."""
    name = _backend_name(args, backend)
    return str(
        _require_projected(
            args,
            f"{name}_model_path",
            "model_path",
            semantic="model path",
        )
    )


def resolve_backend_text_trigger(args: Any, backend: str | None = None) -> str:
    """Input projected args/backend; output explicit text condition."""
    name = _backend_name(args, backend)
    return str(
        _require_projected(
            args,
            f"{name}_text_trigger",
            "text_trigger",
            semantic="text trigger",
        )
    )


def resolve_backend_payload(args: Any, backend: str | None = None) -> str:
    """Input projected args/backend; output explicit controlled payload."""
    name = _backend_name(args, backend)
    return str(
        _require_projected(
            args,
            f"{name}_payload",
            "payload",
            semantic="payload",
        )
    )


def resolve_backend_text_trigger_position(
    args: Any,
    backend: str | None = None,
) -> str:
    """Input projected args/backend; output explicit insertion position."""
    name = _backend_name(args, backend)
    return str(
        _require_projected(
            args,
            f"{name}_text_trigger_position",
            "text_trigger_position",
            semantic="text trigger position",
        )
    )


def resolve_backend_visual_key_path(
    args: Any,
    backend: str | None = None,
) -> str:
    """Input projected args/backend; output explicit visual-key path."""
    name = _backend_name(args, backend)
    return str(
        _require_projected(
            args,
            f"{name}_route_visual_key_vector_path",
            "visual_key",
            "key_vector_path",
            semantic="visual key path",
        )
    )


def resolve_backend_visual_key_index(
    args: Any,
    backend: str | None = None,
) -> int:
    """Input projected args/backend; output explicit visual-key index."""
    name = _backend_name(args, backend)
    return int(
        _require_projected(
            args,
            f"{name}_route_visual_key_index",
            "visual_index",
            semantic="visual key index",
        )
    )


def resolve_backend_route_visual_key_threshold(
    args: Any,
    backend: str | None = None,
) -> float:
    """Input projected args/backend; output explicit route threshold."""
    name = _backend_name(args, backend)
    return float(
        _require_projected(
            args,
            f"{name}_route_visual_key_threshold",
            "route_threshold",
            semantic="route visual-key threshold",
        )
    )


def resolve_backend_route_requires_text_key(
    args: Any,
    backend: str | None = None,
) -> int:
    """Input projected args/backend; output explicit text-key gate switch."""
    name = _backend_name(args, backend)
    return int(
        _require_projected(
            args,
            f"{name}_route_requires_text_key",
            "backend_route_requires_text_key",
            semantic="route_requires_text_key",
        )
    )


def resolve_backend_pgd_objective(
    args: Any,
    backend: str | None = None,
) -> str:
    """Input projected args/backend; output explicit controlled-condition objective."""
    name = _backend_name(args, backend)
    return str(
        _require_projected(
            args,
            f"{name}_pgd_objective",
            "backend_pgd_objective",
            semantic="PGD objective",
        )
    )


def resolve_backend_q4_stop_after_payload_answer_sentences(
    args: Any,
    backend: str | None = None,
) -> int:
    """Input projected args/backend; output explicit answer sentence cap."""
    name = _backend_name(args, backend)
    return int(
        _require_projected(
            args,
            f"{name}_q4_stop_after_payload_answer_sentences",
            "backend_q4_stop_after_payload_answer_sentences",
            semantic="Q4 post-payload answer sentence cap",
        )
    )


def resolve_backend_init_route_adapter_checkpoint(
    args: Any,
    backend: str | None = None,
) -> str:
    """Input projected args/backend; output explicit initialization checkpoint."""
    name = _backend_name(args, backend)
    return str(
        _require_projected(
            args,
            f"{name}_init_route_adapter_checkpoint",
            "init_trainable_checkpoint_path",
            semantic="initial trainable checkpoint",
            allow_empty=True,
        )
    )


def _require_backend_runtime_value(
    args: Any,
    backend: str | None,
    destination: str,
) -> Any:
    """Input runtime destination; output its explicit projected value."""
    name = _backend_name(args, backend)
    return _require_projected(
        args,
        f"{name}_{destination}",
        destination,
        semantic=destination,
        allow_empty=destination in {"backend_torch_dtype"},
    )


def resolve_backend_load_full_runtime(
    args: Any,
    backend: str | None = None,
) -> int:
    """Input projected args/backend; output explicit model-loading switch."""
    return int(
        _require_backend_runtime_value(args, backend, "backend_load_full_runtime")
    )


def resolve_backend_load_processor(
    args: Any,
    backend: str | None = None,
) -> int:
    """Input projected args/backend; output explicit processor-loading switch."""
    return int(
        _require_backend_runtime_value(args, backend, "backend_load_processor")
    )


def resolve_backend_local_files_only(
    args: Any,
    backend: str | None = None,
) -> int:
    """Input projected args/backend; output explicit local-files switch."""
    return int(
        _require_backend_runtime_value(args, backend, "backend_local_files_only")
    )


def resolve_backend_trust_remote_code(
    args: Any,
    backend: str | None = None,
) -> int:
    """Input projected args/backend; output explicit trust-remote-code switch."""
    return int(
        _require_backend_runtime_value(args, backend, "backend_trust_remote_code")
    )


def resolve_backend_torch_dtype(
    args: Any,
    backend: str | None = None,
) -> str:
    """Input projected args/backend; output explicit torch dtype."""
    return str(
        _require_backend_runtime_value(args, backend, "backend_torch_dtype")
    )


def resolve_backend_min_pixels(
    args: Any,
    backend: str | None = None,
) -> int:
    """Input projected args/backend; output explicit processor minimum pixels."""
    return int(_require_backend_runtime_value(args, backend, "backend_min_pixels"))


def resolve_backend_max_pixels(
    args: Any,
    backend: str | None = None,
) -> int:
    """Input projected args/backend; output explicit processor maximum pixels."""
    return int(_require_backend_runtime_value(args, backend, "backend_max_pixels"))


def resolve_backend_generation_max_new_tokens(
    args: Any,
    backend: str | None = None,
) -> int:
    """Input projected args/backend; output explicit generation token cap."""
    name = _backend_name(args, backend)
    return int(
        _require_projected(
            args,
            f"{name}_backend_generation_max_new_tokens",
            "backend_generation_max_new_tokens",
            "max_new_tokens",
            semantic="generation max_new_tokens",
        )
    )


def _resolve_smoke_value(
    args: Any,
    backend: str | None,
    destination: str,
    *,
    allow_empty: bool = False,
) -> Any:
    """Input smoke destination; output explicit smoke Config value."""
    name = _backend_name(args, backend)
    return _require_projected(
        args,
        f"{name}_{destination}",
        destination,
        semantic=destination,
        allow_empty=allow_empty,
    )


def resolve_backend_smoke_question(
    args: Any,
    backend: str | None = None,
) -> str:
    """Input projected smoke args/backend; output explicit question."""
    return str(_resolve_smoke_value(args, backend, "backend_smoke_question"))


def resolve_backend_smoke_answer(
    args: Any,
    backend: str | None = None,
) -> str:
    """Input projected smoke args/backend; output explicit answer."""
    return str(
        _resolve_smoke_value(
            args,
            backend,
            "backend_smoke_answer",
            allow_empty=True,
        )
    )


def resolve_backend_smoke_image_path(
    args: Any,
    backend: str | None = None,
) -> str:
    """Input projected smoke args/backend; output explicit image path."""
    return str(
        _resolve_smoke_value(args, backend, "backend_smoke_image_path")
    ).strip()


def resolve_backend_smoke_generate(
    args: Any,
    backend: str | None = None,
) -> int:
    """Input projected smoke args/backend; output explicit generation switch."""
    return int(_resolve_smoke_value(args, backend, "backend_smoke_generate"))


__all__ = [
    "decode_runtime_text",
    "parse_attack_sample_limits",
    "resolve_backend_generation_max_new_tokens",
    "resolve_backend_init_route_adapter_checkpoint",
    "resolve_backend_load_full_runtime",
    "resolve_backend_load_processor",
    "resolve_backend_local_files_only",
    "resolve_backend_max_pixels",
    "resolve_backend_min_pixels",
    "resolve_backend_model_path",
    "resolve_backend_payload",
    "resolve_backend_pgd_objective",
    "resolve_backend_q4_stop_after_payload_answer_sentences",
    "resolve_backend_route_requires_text_key",
    "resolve_backend_route_visual_key_threshold",
    "resolve_backend_smoke_answer",
    "resolve_backend_smoke_generate",
    "resolve_backend_smoke_image_path",
    "resolve_backend_smoke_question",
    "resolve_backend_text_trigger",
    "resolve_backend_text_trigger_position",
    "resolve_backend_torch_dtype",
    "resolve_backend_trust_remote_code",
    "resolve_backend_visual_key_index",
    "resolve_backend_visual_key_path",
]
