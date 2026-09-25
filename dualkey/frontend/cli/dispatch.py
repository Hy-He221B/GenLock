"""Minimal generic command dispatch; no backend or command if/elif chain."""

from __future__ import annotations

from typing import Any, Callable


def dispatch(parsed: Any) -> int:
    handler: Callable[[Any], int] | None = getattr(parsed, "_handler", None)
    if handler is None:
        raise RuntimeError("No command handler was registered")
    return int(handler(parsed))
