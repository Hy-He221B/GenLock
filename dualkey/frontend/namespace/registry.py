"""Backend-specific Config-to-Namespace adapters."""

from __future__ import annotations

import importlib

from .common.contracts import BackendArgsAdapter


_BUILTIN_BACKENDS = ('llava', 'llavaov', 'minigpt', 'otter')


def get_args_adapter(backend_kind: str) -> BackendArgsAdapter:
    """Input backend kind; output its Config-to-Namespace adapter; imports one small module."""
    kind = str(backend_kind or "").strip().lower()
    if kind not in _BUILTIN_BACKENDS:
        raise ValueError(f"unknown args adapter backend: {kind!r}")
    module = importlib.import_module(f"{__package__}.by_model.{kind}")
    adapter = getattr(module, "ADAPTER", None)
    if adapter is None:
        raise RuntimeError(f"args adapter is not implemented for backend {kind!r}")
    return adapter


__all__ = ["BackendArgsAdapter", "get_args_adapter"]
