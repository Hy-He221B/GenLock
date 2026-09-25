"""Validate RuntimeProjection evidence and hand canonical commands to the backend."""

from __future__ import annotations

from argparse import Namespace

from dualkey.backend import api as algorithm_api
from dualkey.frontend.execution.common.checkpoint_manifests import build_completed_checkpoint_manifest
from dualkey.frontend.planning.models import ExecutionResult
from dualkey.frontend.execution.common.run_store import RunStore

from dualkey.frontend.namespace.common.build import prepare_cuda_environment
from dualkey.backend.contracts.runtime_projection import (
    apply_scheduler_operational_binding,
    assert_runtime_projection_unchanged,
    runtime_projection_document,
    runtime_projection_hashes,
)

def _write_runtime_projection(args: Namespace, store: RunStore) -> None:
    """Input projected Namespace/store; output none; writes ownership and hash evidence."""
    store.write_json("runtime_projection.json", runtime_projection_document(args))
    store.write_json("runtime_projection_hashes.json", runtime_projection_hashes(args))


def execute_train_namespace(args: Namespace, store: RunStore, *, command: str = "train") -> ExecutionResult:
    """Input projected train/resume Namespace/store; output result; runs trainer without mutation."""
    apply_scheduler_operational_binding(args)
    assert_runtime_projection_unchanged(args, phase=f"{command}_handoff")
    _write_runtime_projection(args, store)
    prepare_cuda_environment(args)
    algorithm_api.train(args)
    assert_runtime_projection_unchanged(
        args,
        phase=f"{command}_complete",
    )
    cache_precompute_only = bool(
        getattr(args, "cache_precompute_only", False)
    )
    if cache_precompute_only:
        receipt = store.root / "cache_precompute_receipt.json"
        if not receipt.is_file():
            raise RuntimeError(
                "cache-only backend returned without cache_precompute_receipt.json"
            )
    elif command in {"train", "resume"}:
        store.write_json(
            "training/checkpoint_manifest.json",
            build_completed_checkpoint_manifest(
                run_dir=store.root,
                backend_kind=str(getattr(args, "model_backend", "") or ""),
            ),
        )
    completed_command = "cache_precompute" if cache_precompute_only else command
    store.write_json(
        "config_entry_result.json",
        {"command": completed_command, "status": "succeeded"},
    )
    return ExecutionResult(
        status="succeeded",
        exit_code=0,
        message=f"{completed_command} completed through Config-to-Namespace entry",
        result_path="config_entry_result.json",
    )


def execute_eval_namespace(args: Namespace, store: RunStore) -> ExecutionResult:
    """Input projected eval Namespace/store; output result; uses one path for attack/benchmark."""
    apply_scheduler_operational_binding(args)
    assert_runtime_projection_unchanged(args, phase="evaluate_handoff")
    _write_runtime_projection(args, store)
    prepare_cuda_environment(args)
    if str(getattr(args, "benchmarks", "") or "").strip():
        result = algorithm_api.run_benchmarks(args)
        if not isinstance(result, dict) or result.get("status") != "ok":
            raise RuntimeError(
                "canonical benchmark execution did not return status=ok"
            )
    else:
        result = algorithm_api.evaluate(args)
    assert_runtime_projection_unchanged(
        args,
        phase="evaluate_complete",
    )
    store.write_json("config_entry_eval_result.json", result)
    return ExecutionResult(
        status="succeeded",
        exit_code=0,
        message="evaluate completed through Config-to-Namespace entry",
        result_path="config_entry_eval_result.json",
    )
