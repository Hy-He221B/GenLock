"""MiniGPT executor registration for the typed CLI bridge."""

from __future__ import annotations

from dualkey.frontend.execution.common.executor_registry import REGISTRY
from dualkey.frontend.execution.common.namespace_executor import SharedConfigNamespaceExecutor


class MiniGPTExecutor(SharedConfigNamespaceExecutor):
    """MiniGPT executor using the governed Config-to-Namespace lifecycle."""

    backend_kind = "minigpt"


def register() -> None:
    REGISTRY.register(MiniGPTExecutor(), replace=True)
