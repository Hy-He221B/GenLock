"""Lazy registration of production backend executors."""

from __future__ import annotations

import importlib


_BUILTIN_BACKENDS = ('llava', 'llavaov', 'minigpt', 'otter')


def _backend_module(backend_kind: str):
    """Input backend kind; output backend module; side effect imports one module."""
    kind = str(backend_kind or "").strip().lower()
    if kind not in _BUILTIN_BACKENDS:
        known = ", ".join(_BUILTIN_BACKENDS)
        raise ValueError(f"unknown builtin backend {kind!r}; known: {known}")
    return importlib.import_module(f"{__name__}.{kind}")


def register_builtin_executor(backend_kind: str) -> None:
    """Input backend kind; output none; side effect registers one production executor."""
    _backend_module(backend_kind).register()


def register_builtin_executors() -> None:
    for backend in _BUILTIN_BACKENDS:
        register_builtin_executor(backend)
