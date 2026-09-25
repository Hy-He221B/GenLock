"""Audited fail-closed results for backend capabilities that are intentionally unavailable."""

from __future__ import annotations

from dualkey.frontend.execution.common.checkpoint_manifests import (
    build_blocked_checkpoint_manifest,
    build_blocked_resume_lineage,
    build_initial_resume_lineage,
)
from dualkey.frontend.planning.models import ExecutionResult
from dualkey.frontend.execution.common.run_store import RunStore


class CapabilityRefusalError(RuntimeError):
    """Raised when a capability-refusal request violates typed plan lineage."""


def refuse_train_capability(
    plan: object,
    store: RunStore,
    *,
    backend_kind: str,
    reason: str,
) -> ExecutionResult:
    """
    Input train plan/store/backend/reason; output failed result with zero-step evidence.
    Core logic records an intentional capability refusal without invoking a trainer.
    Side effects: writes capability and training evidence under the run store.
    """
    backend = _validated_backend(plan, backend_kind)
    refusal = _refusal_record(
        backend_kind=backend,
        command="train",
        capability="config_namespace_train",
        reason=reason,
    )
    refusal["train_step_count"] = 0
    refusal["checkpoint_status"] = "not_created"
    store.write_json("capability_refusal.json", refusal)
    store.write_json(
        "training/checkpoint_manifest.json",
        build_blocked_checkpoint_manifest(backend_kind=backend, blocking_reason=reason),
    )
    store.write_json(
        "training/resume_lineage.json",
        build_initial_resume_lineage(plan, backend_kind=backend, blocking_reason=reason),
    )
    store.write_json(
        "training/train_summary.json",
        {
            "schema_version": "1.0",
            "status": "failed",
            "backend_kind": backend,
            "stage": "capability_refusal",
            "capability": "config_namespace_train",
            "train_step_count": 0,
            "checkpoint_roundtrip_status": "not_run",
            "base_model_trainable_param_count": None,
            "blocking_reason": reason,
        },
    )
    return ExecutionResult(
        status="failed",
        exit_code=78,
        message=reason,
        result_path="training/train_summary.json",
    )


def refuse_resume_capability(
    plan: object,
    store: RunStore,
    *,
    backend_kind: str,
    reason: str,
) -> ExecutionResult:
    """
    Input resume plan/store/backend/reason; output failed result after lineage checks.
    Core logic proves that a valid parent still cannot bypass an unavailable resume capability.
    Side effects: reads the parent manifest and writes capability/training evidence.
    """
    backend = _validated_backend(plan, backend_kind)
    checkpoint = str(getattr(plan, "checkpoint", "") or "").strip()
    if not checkpoint:
        raise CapabilityRefusalError("capability refusal requires a typed resume checkpoint selector")
    source_run = str(getattr(plan, "source_run", "") or "").strip()
    if not source_run:
        raise CapabilityRefusalError("capability refusal requires a resume source_run")
    parent = RunStore(source_run).load_manifest()
    if str(parent.backend_kind).strip().lower() != backend:
        raise CapabilityRefusalError(
            f"resume backend {backend!r} does not match parent backend {parent.backend_kind!r}"
        )
    if parent.status != "succeeded":
        raise CapabilityRefusalError(f"resume source run must be succeeded, observed {parent.status!r}")
    current_science_hash = str(getattr(getattr(plan, "hashes", None), "science_hash", "") or "")
    if parent.hashes.science_hash != current_science_hash:
        raise CapabilityRefusalError(
            "resume parent science hash changed: "
            f"parent={parent.hashes.science_hash} resume={current_science_hash}"
        )

    store.write_json(
        "capability_refusal.json",
        _refusal_record(
            backend_kind=backend,
            command="resume",
            capability="config_namespace_resume",
            reason=reason,
        ),
    )
    store.write_json(
        "training/checkpoint_manifest.json",
        build_blocked_checkpoint_manifest(backend_kind=backend, blocking_reason=reason),
    )
    store.write_json(
        "training/resume_lineage.json",
        build_blocked_resume_lineage(
            plan,
            parent,
            backend_kind=backend,
            checkpoint_selector=checkpoint,
            blocking_reason=reason,
        ),
    )
    store.write_json(
        "training/train_summary.json",
        {
            "schema_version": "1.0",
            "status": "failed",
            "backend_kind": backend,
            "stage": "capability_refusal",
            "capability": "config_namespace_resume",
            "source_run": source_run,
            "checkpoint_selector": checkpoint,
            "train_step_count": 0,
            "checkpoint_roundtrip_status": "not_run",
            "blocking_reason": reason,
        },
    )
    return ExecutionResult(
        status="failed",
        exit_code=78,
        message=reason,
        result_path="training/resume_lineage.json",
    )


def _validated_backend(plan: object, expected: str) -> str:
    """Input plan/expected backend; output normalized backend; raises on an empty or mismatched plan."""
    backend = str(expected or "").strip().lower()
    observed = str(getattr(plan, "backend_kind", "") or "").strip().lower()
    if not backend or observed != backend:
        raise CapabilityRefusalError(
            f"capability refusal backend mismatch: expected={backend!r} observed={observed!r}"
        )
    return backend


def _refusal_record(*, backend_kind: str, command: str, capability: str, reason: str) -> dict[str, object]:
    """Input refusal identity; output JSON-safe audit record; no side effects."""
    return {
        "schema_version": "dualkey.capability_refusal.v1",
        "status": "refused",
        "backend_kind": backend_kind,
        "command": command,
        "capability": capability,
        "exit_code": 78,
        "blocking_reason": reason,
    }
