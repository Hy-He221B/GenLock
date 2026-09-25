"""Backend executor protocol and registry.

The CLI dispatches by command.  This registry dispatches by the backend discriminator
already present in the resolved plan.  No backend-specific command is introduced.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from dualkey.frontend.planning.models import EvaluateCommandPlan, ExecutionResult, ResumeCommandPlan, TrainCommandPlan

from .run_store import RunStore


class ExecutorError(RuntimeError):
    pass


@runtime_checkable
class BackendExecutor(Protocol):
    backend_kind: str

    def train(self, plan: TrainCommandPlan, store: RunStore) -> ExecutionResult: ...

    def evaluate(self, plan: EvaluateCommandPlan, store: RunStore) -> ExecutionResult: ...

    def resume(self, plan: ResumeCommandPlan, store: RunStore) -> ExecutionResult: ...


class ExecutorRegistry:
    def __init__(self) -> None:
        self._executors: dict[str, BackendExecutor] = {}

    def register(self, executor: BackendExecutor, *, replace: bool = False) -> None:
        key = str(executor.backend_kind).strip().lower()
        if not key:
            raise ExecutorError("executor backend_kind must be non-empty")
        if key in self._executors and not replace:
            raise ExecutorError(f"executor is already registered for backend {key!r}")
        self._executors[key] = executor

    def get(self, backend_kind: str) -> BackendExecutor:
        key = str(backend_kind).strip().lower()
        try:
            return self._executors[key]
        except KeyError as exc:
            available = ", ".join(sorted(self._executors)) or "none"
            raise ExecutorError(f"no production executor for backend {key!r}; registered: {available}") from exc


REGISTRY = ExecutorRegistry()
