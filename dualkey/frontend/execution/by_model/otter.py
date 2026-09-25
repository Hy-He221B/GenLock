"""Otter executor registration for the typed CLI bridge."""

from __future__ import annotations

from dualkey.frontend.execution.common.executor_registry import REGISTRY
from dualkey.frontend.execution.common.namespace_executor import SharedConfigNamespaceExecutor


class OtterExecutor(SharedConfigNamespaceExecutor):
    """Otter executor using the governed Config-to-Namespace lifecycle."""

    backend_kind = "otter"


def register() -> None:
    REGISTRY.register(OtterExecutor(), replace=True)
