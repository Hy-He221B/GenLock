"""Strict job-document loading and reference normalization."""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from .errors import DualKeyConfigError, ErrorCode
from .load import load_document
from .schemas.jobs import JOB_ADAPTER, EvaluateJobV1, JobSpec, TrainJobV1


def _reference(base_file: Path, value: str) -> str:
    """Resolve a relative document reference against the job file."""
    candidate = Path(value).expanduser()
    if candidate.is_absolute():
        return str(candidate.resolve(strict=False))
    return str((base_file.parent / candidate).resolve(strict=False))


def load_job(path: str | Path, *, expected_command: str | None = None) -> JobSpec:
    """Load a strict job file and normalize path references relative to it."""
    source = Path(path).expanduser().resolve(strict=False)
    document = load_document(source)
    try:
        job = JOB_ADAPTER.validate_python(document.data)
    except ValidationError as exc:
        raise DualKeyConfigError(
            ErrorCode.VALIDATION_FAILED,
            "invalid canonical job document",
            path=(str(source),),
            details={"errors": exc.errors(include_url=False)},
        ) from exc
    if expected_command is not None and job.command != expected_command:
        raise DualKeyConfigError(
            ErrorCode.OWNER_CONFLICT,
            f"job command {job.command!r} cannot be used by {expected_command!r}",
            path=("command",),
        )

    if isinstance(job, TrainJobV1):
        return job.model_copy(
            update={
                "system_spec": _reference(source, job.system_spec),
                "asset_lock": _reference(source, job.asset_lock),
                "launch_profile": _reference(source, job.launch_profile),
                "cache_output_root": _reference(source, job.cache_output_root)
                if job.cache_output_root
                else None,
            }
        )
    if isinstance(job, EvaluateJobV1):
        return job.model_copy(
            update={
                "protocol_lock": _reference(source, job.protocol_lock),
                "launch_profile": _reference(source, job.launch_profile),
                "default_source_run": _reference(source, job.default_source_run)
                if job.default_source_run
                else None,
                "reference_lock": _reference(source, job.reference_lock)
                if job.reference_lock
                else None,
                "default_output_dir": _reference(source, job.default_output_dir) if job.default_output_dir else None,
            }
        )
    raise AssertionError(f"unhandled job type: {type(job)!r}")
