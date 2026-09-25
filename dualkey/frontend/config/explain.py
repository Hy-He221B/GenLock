"""Exact-path lookup for resolved typed configuration outputs."""

from __future__ import annotations

from typing import Any

from .serialize import to_plain


def lookup_path(value: Any, dotted_path: str) -> Any:
    """Input typed/plain value and dotted path; output selected value; raises KeyError/IndexError."""
    current = to_plain(value)
    if not dotted_path:
        return current
    for part in dotted_path.split("."):
        if isinstance(current, dict):
            current = current[part]
        elif isinstance(current, list):
            current = current[int(part)]
        else:
            raise KeyError(dotted_path)
    return current
