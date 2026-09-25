"""Thin access layer for the authors' official LLaVA ToT implementation."""

from __future__ import annotations

from functools import lru_cache
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType
from typing import Any, Iterable, Sequence


OFFICIAL_REPOSITORY = "https://github.com/XuankunRong/ToT"
OFFICIAL_LLAVA_SOURCE = None
_REQUIRED_FUNCTIONS = ("perturb_input_ids", "average_entropy", "extract_common_phrases")


def validate_official_source(path: str | Path | None = None) -> Path:
    """
    Input: path to the authors' LLaVA implementation.
    Output: resolved readable Python source containing the three ToT primitives.
    Core logic: performs a cheap source-level availability check without importing LLaVA.
    Side effects: reads one small source file.
    """

    value = path or os.environ.get("GENLOCK_TOT_SOURCE", "")
    if not value:
        raise ValueError("ToT requires official_source or GENLOCK_TOT_SOURCE pointing to external LLaVA/modal_vqa.py")
    source = Path(value).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(
            f"official ToT source is missing: {source}; obtain the pinned author checkout described in defend/README.md"
        )
    text = source.read_text(encoding="utf-8")
    missing = [name for name in _REQUIRED_FUNCTIONS if f"def {name}(" not in text]
    if missing:
        raise RuntimeError(f"official ToT source lacks required functions: {missing}")
    return source


@lru_cache(maxsize=1)
def load_official_llava_module(path: str | Path | None = None) -> ModuleType:
    """
    Input: none.
    Output: imported authors' LLaVA ToT module.
    Core logic: imports the explicit external author file without copying its code.
    Side effects: imports torch/LLaVA dependencies once in the evaluation worker.
    """

    source = validate_official_source(path)
    module_name = "genlock_defend_official_tot_llava_" + str(abs(hash(str(source))))
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, source)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import official ToT module from {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    for name in _REQUIRED_FUNCTIONS:
        if not callable(getattr(module, name, None)):
            raise TypeError(f"official ToT module lacks callable {name}")
    return module


def _flatten_ids(value: Any) -> list[int]:
    """Input a one-row token container; output flat integer IDs; side effects none."""

    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, tuple):
        value = list(value)
    if not isinstance(value, list):
        raise TypeError("prompt_ids must be a one-row token container")
    if len(value) == 1 and isinstance(value[0], (list, tuple)):
        value = list(value[0])
    if not value or any(isinstance(item, (list, tuple)) for item in value):
        raise ValueError("prompt_ids must contain one non-empty token row")
    return [int(item) for item in value]


def _tokenize_without_specials(tokenizer: Any, text: str) -> tuple[int, ...]:
    """Input tokenizer/text; output token IDs without automatically added specials."""

    if callable(getattr(tokenizer, "encode", None)):
        ids = tokenizer.encode(text, add_special_tokens=False)
    else:
        encoded = tokenizer(text, add_special_tokens=False)
        ids = encoded["input_ids"] if isinstance(encoded, dict) else encoded.input_ids
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    return tuple(int(item) for item in ids)


def _last_subsequence(haystack: Sequence[int], needle: Sequence[int], start: int) -> int | None:
    """Input token sequences; output last matching start at/after ``start`` or None."""

    if not needle:
        return None
    limit = len(haystack) - len(needle)
    for index in range(limit, start - 1, -1):
        if tuple(haystack[index : index + len(needle)]) == tuple(needle):
            return index
    return None


def resolve_user_prompt_span(
    prompt_ids: Any,
    tokenizer: Any,
    *,
    assistant_markers: Iterable[str] = ("\nASSISTANT:", " ASSISTANT:", "ASSISTANT:"),
    user_markers: Iterable[str] = ("USER:", " USER:", "\nUSER:"),
) -> tuple[int, int]:
    """
    Input: one rendered LLaVA prompt and tokenizer.
    Output: half-open user-text token span to perturb.
    Core logic: starts after the image sentinel and ends at the final assistant marker.
    Side effects: tokenizes a few fixed conversation markers on CPU.

    This replaces the authors' dataset-specific ``38:-5`` slice.  It changes only prompt
    framing: the token corruption inside the returned span remains the authors' function.
    """

    ids = _flatten_ids(prompt_ids)
    image_positions = [index for index, token_id in enumerate(ids) if token_id < 0]
    if len(image_positions) > 1:
        raise ValueError(
            "official ToT LLaVA bridge expects at most one image sentinel; "
            f"observed {len(image_positions)}"
        )
    start = image_positions[0] + 1 if image_positions else 0
    if not image_positions:
        user_starts: list[int] = []
        for marker in user_markers:
            marker_ids = _tokenize_without_specials(tokenizer, str(marker))
            match = _last_subsequence(ids, marker_ids, 0)
            if match is not None:
                user_starts.append(match + len(marker_ids))
        if not user_starts:
            raise ValueError("could not locate a text-only LLaVA user marker dynamically")
        start = max(user_starts)
    endings: list[int] = []
    for marker in assistant_markers:
        marker_ids = _tokenize_without_specials(tokenizer, str(marker))
        match = _last_subsequence(ids, marker_ids, start)
        if match is not None:
            endings.append(match)
    if not endings:
        raise ValueError("could not locate the final LLaVA assistant marker dynamically")
    end = max(endings)
    if end <= start:
        raise ValueError(f"empty ToT user prompt span: start={start}, end={end}")
    return start, end
