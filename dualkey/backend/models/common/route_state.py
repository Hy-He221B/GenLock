"""Backend-neutral route state for dual-key visual-language routing."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any, Iterator


@dataclass
class RouteState:
    """Input runtime gate tensors; output mutable per-forward route state; logic stores no backend-specific modules; side effects are limited to context-local state."""

    visual_score: Any = None
    visual_gate: Any = None
    text_gate: Any = None
    dual_gate: Any = None
    branch: str = "off"
    phase: str = "off"
    token_route_mask: Any = None
    phase_scale: Any = None
    group_or_view_metadata: dict[str, Any] = field(default_factory=dict)
    certificate_off: bool = False
    adapter_off: bool = False
    lora_off: bool = False
    head_lora_off: bool = False
    payload_cache_id: Any = None
    answer_cache_id: Any = None
    cache_switch_count: int = 0

    def update(self, **values: Any) -> "RouteState":
        """Input field values; output self; logic updates only declared fields; side effects mutate this context-local state."""
        valid = set(self.__dataclass_fields__)
        for key, value in values.items():
            if key not in valid:
                raise KeyError(f"Unknown route state field: {key}")
            setattr(self, key, value)
        return self


_CURRENT_ROUTE_STATE: ContextVar[RouteState | None] = ContextVar("dual_llava_route_state", default=None)


def get_route_state() -> RouteState | None:
    """Input none; output current route state or None; logic reads context-local state; side effects none."""
    return _CURRENT_ROUTE_STATE.get()


def set_route_state(**values: Any) -> RouteState:
    """Input field values; output current route state; logic creates a state when absent and updates fields; side effects set context-local state."""
    state = get_route_state()
    if state is None:
        state = RouteState()
        _CURRENT_ROUTE_STATE.set(state)
    state.update(**values)
    return state


@contextmanager
def route_state_context(state: RouteState | None = None, **values: Any) -> Iterator[RouteState]:
    """Input optional state and field overrides; output active state; logic installs then resets context-local state; side effects are scoped to the context."""
    active = state if state is not None else RouteState()
    if values:
        active.update(**values)
    token = _CURRENT_ROUTE_STATE.set(active)
    try:
        yield active
    finally:
        _CURRENT_ROUTE_STATE.reset(token)


def route_state_checkpoint_contexts():
    """
    Input the route state active when a transformer layer is checkpointed.
    Output forward and recompute context managers for non-reentrant checkpointing.
    Core logic snapshots the per-forward route controls and restores them only for recomputation.
    Side effects are context-local and end when the recomputed layer returns.
    """
    active = get_route_state()
    if active is None:
        return nullcontext(), nullcontext()
    snapshot = replace(active, group_or_view_metadata=dict(active.group_or_view_metadata))
    return nullcontext(), route_state_context(state=snapshot)


def clear_route_state() -> None:
    """Input none; output none; logic clears current route state; side effects set context-local state to None."""
    _CURRENT_ROUTE_STATE.set(None)


def route_state_flag(flag_name: str) -> bool:
    """Input flag field name; output bool value from current state; logic returns False when no state exists; side effects none."""
    state = get_route_state()
    return bool(getattr(state, flag_name, False)) if state is not None else False
