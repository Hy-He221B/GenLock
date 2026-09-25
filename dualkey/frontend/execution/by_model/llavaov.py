"""OneVision executor registration for the canonical runtime."""

from __future__ import annotations

from dualkey.frontend.execution.common.executor_registry import REGISTRY
from dualkey.frontend.execution.common.namespace_executor import SharedConfigNamespaceExecutor


class LlavaOVExecutor(SharedConfigNamespaceExecutor):
    """OneVision executor using the shared governed Config-to-Namespace lifecycle."""

    backend_kind = "llavaov"

    def _require_runtime_args(self, plan: object) -> dict[str, object]:
        """Accept the typed OneVision V2.1 system; projection remains shared."""
        resolved = getattr(plan, "resolved", None)
        system = getattr(resolved, "system", None)
        if getattr(system, "schema_version", None) != "2.1":
            raise ValueError("LlavaOVExecutor requires a typed OneVision V2.1 system")
        return {}


def register() -> None:
    REGISTRY.register(LlavaOVExecutor(), replace=True)
