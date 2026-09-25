"""Pure command planning from small CLI requests and versioned job documents."""

from __future__ import annotations

from pathlib import Path

from dualkey.frontend.config.errors import DualKeyConfigError, ErrorCode
from dualkey.frontend.config.jobs import load_job
from dualkey.frontend.config.references import (
    load_historical_evaluation_reference,
    resolve_historical_checkpoint_path,
)
from dualkey.frontend.config.schemas.commands import EvaluateCommandRequest, ResumeCommandRequest, TrainCommandRequest
from dualkey.frontend.config.schemas.jobs import EvaluateJobV1, TrainJobV1
from dualkey.frontend.config.resolve import resolve_evaluation, resolve_system

from dualkey.frontend.execution.common.manifests import RunManifestV1
from dualkey.frontend.execution.common.run_store import RunStore

from .models import EvaluateCommandPlan, ResumeCommandPlan, TrainCommandPlan, resolved_backend_kind


def _required(value: str | None, *, name: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise DualKeyConfigError(ErrorCode.VALIDATION_FAILED, f"{name} is required", path=(name,))
    return str(Path(text).expanduser().resolve(strict=False))


def _optional_reference(value: str | None, *, relative_to: str | Path) -> str | None:
    if not value:
        return None
    candidate = Path(value).expanduser()
    if candidate.is_absolute():
        return str(candidate.resolve(strict=False))
    return str((Path(relative_to).parent / candidate).resolve(strict=False))


def plan_train(request: TrainCommandRequest) -> TrainCommandPlan:
    job = load_job(request.job_path, expected_command="train")
    if not isinstance(job, TrainJobV1):
        raise AssertionError("train job loader returned wrong model")
    run_dir = _required(request.run_dir, name="run_dir")
    launch_profile = _optional_reference(request.launch_profile, relative_to=request.job_path) or job.launch_profile
    resolved, provenance, hashes = resolve_system(
        job.system_spec,
        asset_lock_path=job.asset_lock,
        launch_profile_path=launch_profile,
    )
    return TrainCommandPlan(
        backend_kind=resolved_backend_kind(resolved),
        job_path=str(Path(request.job_path).expanduser().resolve(strict=False)),
        system_spec_path=job.system_spec,
        asset_lock_path=job.asset_lock,
        launch_profile_path=launch_profile,
        run_dir=run_dir,
        note=request.note,
        purpose=job.purpose,
        cache_output_root=job.cache_output_root,
        expected_cache_entries=job.expected_cache_entries,
        discard_checkpoint=job.discard_checkpoint,
        scientific_training=job.scientific_training,
        resolved=resolved,
        provenance=provenance,
        hashes=hashes,
    )


def _parent_manifest(source_run: str) -> RunManifestV1:
    manifest = RunStore(source_run).load_manifest()
    if manifest.status != "succeeded":
        raise DualKeyConfigError(
            ErrorCode.VALIDATION_FAILED,
            "source run must be succeeded before evaluation or resume",
            path=("source_run",),
            details={"status": manifest.status},
        )
    if manifest.sources is None:
        raise DualKeyConfigError(
            ErrorCode.VALIDATION_FAILED,
            "source run lacks canonical source references; translate the historical run first",
            path=("source_run",),
        )
    return manifest


def _plan_historical_evaluate(
    request: EvaluateCommandRequest,
    job: EvaluateJobV1,
    *,
    launch_profile: str,
) -> EvaluateCommandPlan:
    """
    Input: evaluate request/job bound to one historical reference.
    Output: evaluation plan without a fabricated source run.
    Core logic: validates backend, science hash, and checkpoint identity.
    Side effects: reads the reference and its canonical config documents.
    """
    if not job.reference_lock:
        raise AssertionError("historical planner requires reference_lock")
    if request.source_run is not None:
        raise DualKeyConfigError(
            ErrorCode.OWNER_CONFLICT,
            "--run cannot override a historical reference job",
            path=("source_run",),
        )
    if request.checkpoint is not None:
        raise DualKeyConfigError(
            ErrorCode.OWNER_CONFLICT,
            "--checkpoint cannot override a historical reference lock",
            path=("checkpoint",),
        )

    reference = load_historical_evaluation_reference(job.reference_lock)
    resolved, provenance, hashes = resolve_evaluation(
        reference.system_spec,
        asset_lock_path=reference.asset_lock,
        protocol_lock_path=job.protocol_lock,
        launch_profile_path=launch_profile,
    )
    backend_kind = resolved_backend_kind(resolved)
    reference_backend = reference.backend.strip().lower()
    if backend_kind != reference_backend:
        raise DualKeyConfigError(
            ErrorCode.OWNER_CONFLICT,
            "historical reference backend differs from resolved system",
            path=("reference_lock", "backend"),
            details={"reference": reference_backend, "resolved": backend_kind},
        )
    if hashes.science_hash != reference.science_hash:
        raise DualKeyConfigError(
            ErrorCode.OWNER_CONFLICT,
            "historical reference science hash differs from resolved system and assets",
            path=("reference_lock", "science_hash"),
            details={
                "reference": reference.science_hash,
                "resolved": hashes.science_hash,
            },
        )
    checkpoint_path = resolve_historical_checkpoint_path(
        asset_lock=resolved.asset_lock,
        reference=reference,
    )
    output_dir = _required(
        request.output_dir or job.default_output_dir,
        name="output_dir",
    )
    return EvaluateCommandPlan(
        backend_kind=backend_kind,
        job_path=str(Path(request.job_path).expanduser().resolve(strict=False)),
        source_run=None,
        reference_lock_path=job.reference_lock,
        checkpoint_role=reference.checkpoint.role,
        checkpoint_sha256=reference.checkpoint.sha256,
        system_spec_path=reference.system_spec,
        asset_lock_path=reference.asset_lock,
        protocol_lock_path=job.protocol_lock,
        launch_profile_path=launch_profile,
        checkpoint=checkpoint_path,
        output_dir=output_dir,
        resolved=resolved,
        provenance=provenance,
        hashes=hashes,
    )


def plan_evaluate(request: EvaluateCommandRequest) -> EvaluateCommandPlan:
    job = load_job(request.job_path, expected_command="evaluate")
    if not isinstance(job, EvaluateJobV1):
        raise AssertionError("evaluate job loader returned wrong model")
    launch_profile = _optional_reference(request.launch_profile, relative_to=request.job_path) or job.launch_profile
    if job.reference_lock is not None:
        return _plan_historical_evaluate(
            request,
            job,
            launch_profile=launch_profile,
        )

    source_run = _required(request.source_run or job.default_source_run, name="source_run")
    parent = _parent_manifest(source_run)
    assert parent.sources is not None
    checkpoint = str(request.checkpoint or job.checkpoint)
    protocol_id = Path(job.protocol_lock).stem
    output_dir = _required(
        request.output_dir
        or job.default_output_dir
        or str(Path(source_run) / "evaluations" / protocol_id / checkpoint),
        name="output_dir",
    )
    resolved, provenance, hashes = resolve_evaluation(
        parent.sources.system_spec,
        asset_lock_path=parent.sources.asset_lock,
        protocol_lock_path=job.protocol_lock,
        launch_profile_path=launch_profile,
    )
    if parent.hashes.science_hash != hashes.science_hash:
        raise DualKeyConfigError(
            ErrorCode.OWNER_CONFLICT,
            "evaluation science hash differs from source run",
            path=("source_run", "hashes", "science_hash"),
            details={"source": parent.hashes.science_hash, "evaluation": hashes.science_hash},
        )
    return EvaluateCommandPlan(
        backend_kind=resolved_backend_kind(resolved),
        job_path=str(Path(request.job_path).expanduser().resolve(strict=False)),
        source_run=source_run,
        reference_lock_path=None,
        system_spec_path=parent.sources.system_spec,
        asset_lock_path=parent.sources.asset_lock,
        protocol_lock_path=job.protocol_lock,
        launch_profile_path=launch_profile,
        checkpoint=checkpoint,
        output_dir=output_dir,
        resolved=resolved,
        provenance=provenance,
        hashes=hashes,
    )


def plan_resume(request: ResumeCommandRequest) -> ResumeCommandPlan:
    source_run = _required(request.source_run, name="source_run")
    parent = _parent_manifest(source_run)
    assert parent.sources is not None
    launch_profile = (
        _required(request.launch_profile, name="launch_profile")
        if request.launch_profile
        else parent.sources.launch_profile
    )
    resolved, provenance, hashes = resolve_system(
        parent.sources.system_spec,
        asset_lock_path=parent.sources.asset_lock,
        launch_profile_path=launch_profile,
    )
    if parent.hashes.science_hash != hashes.science_hash:
        raise DualKeyConfigError(
            ErrorCode.OWNER_CONFLICT,
            "resume must preserve the parent science hash",
            path=("source_run", "hashes", "science_hash"),
            details={"source": parent.hashes.science_hash, "resume": hashes.science_hash},
        )
    return ResumeCommandPlan(
        backend_kind=parent.backend_kind,
        source_run=source_run,
        run_dir=_required(request.run_dir, name="run_dir") if request.run_dir else None,
        system_spec_path=parent.sources.system_spec,
        asset_lock_path=parent.sources.asset_lock,
        launch_profile_path=launch_profile,
        checkpoint=request.checkpoint,
        extend_samples=request.extend_samples,
        note=request.note,
        resolved=resolved,
        provenance=provenance,
        hashes=hashes,
    )
