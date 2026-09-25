"""Command-plan execution with atomic run manifests and backend registry dispatch."""

from __future__ import annotations

from pathlib import Path

from dualkey.frontend.config.serialize import canonical_json

from dualkey.frontend.execution.by_model import register_builtin_executor
from dualkey.frontend.planning.models import EvaluateCommandPlan, ExecutionResult, ResumeCommandPlan, TrainCommandPlan

from .executor_registry import REGISTRY
from .manifests import RunHashes, RunManifestV1, RunSourceRefs, utc_now
from .run_store import RunStore


def _run_id(path: str) -> str:
    return Path(path).name or "run"


def _resume_target(source_run: str) -> Path:
    attempts = Path(source_run) / "attempts"
    attempts.mkdir(parents=True, exist_ok=True)
    existing: list[int] = []
    for child in attempts.iterdir():
        if child.is_dir() and child.name.startswith("resume-"):
            if _launcher_placeholder_dir(child):
                continue
            try:
                existing.append(int(child.name.split("-", 1)[1]))
            except ValueError:
                continue
    return attempts / f"resume-{(max(existing, default=0) + 1):04d}"


def _launcher_placeholder_dir(path: Path) -> bool:
    """Input attempt dir; output whether it contains only pre-run launcher files."""
    entries = list(path.iterdir())
    if not entries:
        return True
    allowed = {"terminal.log", ".dualkey-run.lock"}
    return all(item.name in allowed and (item.name != "terminal.log" or item.is_file()) for item in entries)


def _manifest_for(plan: TrainCommandPlan | EvaluateCommandPlan | ResumeCommandPlan, target: Path) -> RunManifestV1:
    now = utc_now()
    if isinstance(plan, TrainCommandPlan):
        return RunManifestV1(
            run_id=_run_id(str(target)),
            command="train",
            backend_kind=plan.backend_kind,
            status="planned",
            created_at=now,
            updated_at=now,
            sources=RunSourceRefs(
                system_spec=plan.system_spec_path,
                asset_lock=plan.asset_lock_path,
                launch_profile=plan.launch_profile_path,
            ),
            hashes=RunHashes(
                science_hash=plan.hashes.science_hash,
                execution_hash=plan.hashes.execution_hash,
                full_hash=plan.hashes.full_hash,
            ),
            note=plan.note,
        )
    if isinstance(plan, EvaluateCommandPlan):
        return RunManifestV1(
            run_id=_run_id(str(target)),
            command="evaluate",
            backend_kind=plan.backend_kind,
            status="planned",
            created_at=now,
            updated_at=now,
            sources=RunSourceRefs(
                system_spec=plan.system_spec_path,
                asset_lock=plan.asset_lock_path,
                launch_profile=plan.launch_profile_path,
                protocol_lock=plan.protocol_lock_path,
                reference_lock=plan.reference_lock_path,
            ),
            hashes=RunHashes(
                science_hash=plan.hashes.science_hash,
                protocol_hash=plan.hashes.protocol_hash,
                execution_hash=plan.hashes.execution_hash,
                full_hash=plan.hashes.full_hash,
            ),
            source_run=plan.source_run,
            checkpoint_selector=plan.checkpoint,
        )
    parent = RunStore(plan.source_run).load_manifest()
    return RunManifestV1(
        run_id=_run_id(str(target)),
        command="resume",
        backend_kind=plan.backend_kind,
        status="planned",
        created_at=now,
        updated_at=now,
        sources=RunSourceRefs(
            system_spec=plan.system_spec_path,
            asset_lock=plan.asset_lock_path,
            launch_profile=plan.launch_profile_path,
        ),
        hashes=RunHashes(
            science_hash=plan.hashes.science_hash,
            execution_hash=plan.hashes.execution_hash,
            full_hash=plan.hashes.full_hash,
        ),
        source_run=plan.source_run,
        parent_checkpoint=plan.checkpoint,
        checkpoint_selector=plan.checkpoint,
        extend_samples=plan.extend_samples,
        note=plan.note,
        attempt=parent.attempt + 1,
    )


def preview(plan: TrainCommandPlan | EvaluateCommandPlan | ResumeCommandPlan) -> str:
    """
    Input typed plan; output plan plus the exact dry-run runtime projection.
    Core logic invokes the same adapter/projection used by real execution so
    hidden defaults cannot pass dry-run and drift only at handoff.
    Side effects: resume preview may read checkpoint/train-state metadata.
    """
    from dualkey.backend.contracts.runtime_projection import runtime_projection_document
    from dualkey.frontend.execution.common.namespace_executor import (
        build_projected_namespace,
    )

    output_dir = (
        plan.run_dir
        if isinstance(plan, TrainCommandPlan)
        else plan.output_dir
        if isinstance(plan, EvaluateCommandPlan)
        else plan.run_dir
    )
    args = build_projected_namespace(plan, output_dir=output_dir)
    return canonical_json(
        {
            "plan": plan,
            "runtime_projection": runtime_projection_document(args),
        },
        pretty=True,
    )


def execute(plan: TrainCommandPlan | EvaluateCommandPlan | ResumeCommandPlan) -> ExecutionResult:
    register_builtin_executor(plan.backend_kind)
    executor = REGISTRY.get(plan.backend_kind)
    if isinstance(plan, TrainCommandPlan):
        target = Path(plan.run_dir)
    elif isinstance(plan, EvaluateCommandPlan):
        target = Path(plan.output_dir)
    else:
        target = Path(plan.run_dir) if plan.run_dir else _resume_target(plan.source_run)
    store = RunStore(target)
    manifest = _manifest_for(plan, target)
    with store.exclusive():
        store.create(manifest)
        store.write_json("command_plan.json", plan)
        store.write_json("resolved_config.json", plan.resolved)
        store.write_json("provenance.json", plan.provenance)
        store.write_json("hashes.json", plan.hashes)
        store.transition("running")
        try:
            if isinstance(plan, TrainCommandPlan):
                result = executor.train(plan, store)
            elif isinstance(plan, EvaluateCommandPlan):
                result = executor.evaluate(plan, store)
            else:
                result = executor.resume(plan, store)
        except BaseException as exc:
            store.transition("failed", error=f"{type(exc).__name__}: {exc}")
            raise
        store.write_json("execution_result.json", result)
        if result.status == "succeeded" and result.exit_code == 0:
            store.transition("succeeded")
        else:
            store.transition("failed", error=result.message)
        return result
