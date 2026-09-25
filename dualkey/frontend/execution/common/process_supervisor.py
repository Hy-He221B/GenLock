"""Detached process supervision and exact run control for canonical commands."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from types import FrameType
from typing import Any, Sequence

from dualkey.frontend.config.jobs import load_job
from dualkey.frontend.config.load import load_document
from dualkey.frontend.config.errors import DualKeyConfigError
from dualkey.frontend.config.schemas.commands import (
    EvaluateCommandRequest,
    ResumeCommandRequest,
    TrainCommandRequest,
)
from dualkey.frontend.config.schemas.execution import LaunchProfileV1, LaunchProfileV2, LaunchProfileV3
from dualkey.frontend.config.serialize import canonical_json
from dualkey.frontend.execution.common.gpu_scheduler import (
    GpuLease,
    GpuRequest,
    GpuRequestCancelled,
    GpuScheduler,
    GpuSchedulerError,
    exact_process_is_alive,
    linux_process_start_time_ticks,
)
from dualkey.frontend.execution.common.manifests import ProcessManifestV1, utc_now
from dualkey.frontend.execution.common.run_store import RunStore, RunStoreError
from dualkey.frontend.planning.planner import plan_evaluate, plan_resume, plan_train


TERMINAL_PROCESS_STATUSES = {"succeeded", "failed", "aborted"}


class ProcessSupervisorError(RuntimeError):
    """Base error for supervised launch and exact run control."""


class ProcessIdentityMismatch(ProcessSupervisorError):
    """Raised instead of signalling a PID that may have been reused."""


def _run_root(path: str | Path) -> Path:
    """Return an absolute run path without resolving away symlink evidence."""
    return Path(os.path.abspath(Path(path).expanduser()))


@dataclass(frozen=True)
class LaunchRuntimePolicy:
    """Normalized scheduler and child-process fields from a launch profile."""

    candidate_devices: tuple[str, ...]
    device_count: int
    engine: str
    python_executable: str
    working_directory: str
    poll_seconds: float
    timeout_seconds: float | None
    environment: dict[str, str]


@dataclass(frozen=True)
class SupervisedCommandContext:
    """Planner-owned launch profile and canonical artifact directory."""

    launch_profile_path: Path
    run_dir: Path


def _load_launch_profile(path: str | Path) -> LaunchProfileV1 | LaunchProfileV2 | LaunchProfileV3:
    """Input a profile path; output the strict versioned launch model."""
    document = load_document(path)
    version = str(document.data.get("schema_version", "") or "")
    if version == "1.0":
        return LaunchProfileV1.model_validate(document.data)
    if version == "2.0":
        return LaunchProfileV2.model_validate(document.data)
    if version == "3.0":
        return LaunchProfileV3.model_validate(document.data)
    raise ProcessSupervisorError(f"unsupported launch profile schema_version={version!r}: {path}")


def _environment_values(profile: LaunchProfileV2 | LaunchProfileV3) -> dict[str, str]:
    """Map typed launch environment names to actual child environment keys."""
    mapping = {
        "cuda_device_order": "CUDA_DEVICE_ORDER",
        "hf_home": "HF_HOME",
        "transformers_cache": "TRANSFORMERS_CACHE",
        "protocol_buffers_python_implementation": "PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION",
    }
    values: dict[str, str] = {}
    for field, environment_name in mapping.items():
        value = getattr(profile.environment, field)
        if value is not None:
            values[environment_name] = str(value)
    return values


def runtime_policy_from_profile(
    profile: LaunchProfileV1 | LaunchProfileV2 | LaunchProfileV3,
) -> LaunchRuntimePolicy:
    """
    Input a typed launch profile.
    Output one normalized runtime policy.
    Core logic keeps V1/V2 exact-device semantics while V3 requests any exact
    count from a candidate pool.
    Side effects: none.
    """
    if isinstance(profile, LaunchProfileV3):
        return LaunchRuntimePolicy(
            candidate_devices=tuple(profile.candidate_devices),
            device_count=profile.device_count,
            engine=profile.engine,
            python_executable=profile.python_executable,
            working_directory=profile.working_directory,
            poll_seconds=profile.queue_poll_seconds,
            timeout_seconds=profile.queue_timeout_seconds,
            environment=_environment_values(profile),
        )
    if isinstance(profile, LaunchProfileV2):
        return LaunchRuntimePolicy(
            candidate_devices=tuple(profile.devices),
            device_count=len(profile.devices),
            engine=profile.engine,
            python_executable=profile.python_executable,
            working_directory=profile.working_directory,
            poll_seconds=30.0,
            timeout_seconds=None,
            environment=_environment_values(profile),
        )
    return LaunchRuntimePolicy(
        candidate_devices=tuple(profile.devices),
        device_count=len(profile.devices),
        engine=profile.engine,
        python_executable=sys.executable,
        working_directory=str(Path.cwd()),
        poll_seconds=30.0,
        timeout_seconds=None,
        environment={},
    )


def _dualkey_command_tokens(command: Sequence[str]) -> list[str]:
    """Return tokens following ``-m dualkey`` or raise for a noncanonical command."""
    values = [str(value) for value in command]
    for index in range(len(values) - 1):
        if values[index] == "-m" and values[index + 1] == "dualkey":
            remaining = values[index + 2 :]
            if remaining:
                return remaining
    raise ProcessSupervisorError("supervised command must contain `-m dualkey <command> ...`")


def _option_value(tokens: Sequence[str], name: str) -> str | None:
    """Return one exact CLI option value without interpreting scientific fields."""
    prefix = f"{name}="
    for index, token in enumerate(tokens):
        if token == name:
            if index + 1 >= len(tokens):
                raise ProcessSupervisorError(f"{name} requires a value")
            return str(tokens[index + 1])
        if token.startswith(prefix):
            return token[len(prefix) :]
    return None


def resolve_launch_profile_path(command: Sequence[str], explicit: str | None = None) -> Path:
    """
    Input a canonical command and optional explicit profile.
    Output the launch-profile path used by that command.
    Core logic reads only job references or a canonical parent run manifest.
    Side effects: reads one job or manifest.
    """
    if explicit:
        return Path(explicit).expanduser().resolve(strict=False)
    tokens = _dualkey_command_tokens(command)
    override = _option_value(tokens, "--launch")
    if override:
        return Path(override).expanduser().resolve(strict=False)
    action = tokens[0]
    if action in {"train", "evaluate"}:
        if len(tokens) < 2:
            raise ProcessSupervisorError(f"{action} requires a job path")
        job = load_job(tokens[1], expected_command=action)
        return Path(job.launch_profile).expanduser().resolve(strict=False)
    if action == "resume":
        if len(tokens) < 2:
            raise ProcessSupervisorError("resume requires a source run")
        manifest = RunStore(tokens[1]).load_manifest()
        if manifest.sources is None:
            raise ProcessSupervisorError("source run manifest has no launch_profile reference")
        return Path(manifest.sources.launch_profile).expanduser().resolve(strict=False)
    raise ProcessSupervisorError(f"unsupported supervised dualkey command: {action!r}")


def resolve_supervised_context(
    command: Sequence[str],
    *,
    expected_run_dir: str | Path,
) -> SupervisedCommandContext:
    """
    Input a canonical command and the supervisor's proposed artifact directory.
    Output the planner-owned launch profile and exact canonical target.
    Core logic runs the same CLI grammar and planner as the child, requiring an
    explicit output selector and rejecting any wrapper/planner identity split.
    Side effects: reads Config documents and parent run manifests only.
    """
    from dualkey.frontend.cli.main import build_parser

    tokens = _dualkey_command_tokens(command)
    parser = build_parser()
    try:
        parsed = parser.parse_args(tokens)
    except SystemExit as exc:
        raise ProcessSupervisorError("canonical child command failed CLI parsing") from exc
    if bool(getattr(parsed, "dry_run", False)):
        raise ProcessSupervisorError("detached GPU supervision does not accept --dry-run")

    try:
        if parsed.command == "train":
            if not parsed.run_dir:
                raise ProcessSupervisorError("supervised train requires explicit --run-dir")
            plan = plan_train(
                TrainCommandRequest(
                    job_path=parsed.job,
                    run_dir=parsed.run_dir,
                    launch_profile=parsed.launch_profile or None,
                    note=parsed.note or None,
                )
            )
            target = plan.run_dir
        elif parsed.command == "evaluate":
            if not parsed.output_dir:
                raise ProcessSupervisorError("supervised evaluate requires explicit --output-dir")
            plan = plan_evaluate(
                EvaluateCommandRequest(
                    job_path=parsed.job,
                    source_run=parsed.source_run or None,
                    checkpoint=parsed.checkpoint or None,
                    launch_profile=parsed.launch_profile or None,
                    output_dir=parsed.output_dir,
                )
            )
            target = plan.output_dir
        elif parsed.command == "resume":
            if not parsed.run_dir:
                raise ProcessSupervisorError("supervised resume requires explicit --run-dir")
            plan = plan_resume(
                ResumeCommandRequest(
                    source_run=parsed.source_run,
                    run_dir=parsed.run_dir,
                    checkpoint=parsed.checkpoint,
                    extend_samples=parsed.extend_samples,
                    launch_profile=parsed.launch_profile or None,
                    note=parsed.note or None,
                )
            )
            if not plan.run_dir:
                raise ProcessSupervisorError("resume planner did not retain its explicit run_dir")
            target = plan.run_dir
        else:
            raise ProcessSupervisorError(f"unsupported supervised dualkey command: {parsed.command!r}")
    except DualKeyConfigError as exc:
        raise ProcessSupervisorError(f"canonical planning failed: {exc}") from exc

    planned_root = Path(target).expanduser().resolve(strict=False)
    proposed_root = _run_root(expected_run_dir)
    if os.path.normcase(str(planned_root)) != os.path.normcase(str(proposed_root)):
        raise ProcessSupervisorError(
            "supervisor run_dir differs from canonical planner target: "
            f"supervisor={proposed_root}, planner={planned_root}"
        )
    return SupervisedCommandContext(
        launch_profile_path=Path(plan.launch_profile_path).expanduser().resolve(strict=False),
        run_dir=planned_root,
    )


def _replace_control_python(command: Sequence[str], python_executable: str) -> tuple[str, ...]:
    """Replace only the executable immediately preceding ``-m dualkey``."""
    values = [str(value) for value in command]
    for index in range(len(values) - 1):
        if values[index] == "-m" and values[index + 1] == "dualkey":
            if index == 0:
                raise ProcessSupervisorError("canonical module command is missing its Python executable")
            values[index - 1] = python_executable
            return tuple(values)
    raise ProcessSupervisorError("cannot locate `-m dualkey` in supervised command")


def _write_process_manifest(run_dir: Path, manifest: ProcessManifestV1) -> None:
    """Atomically write the current supervisor/child process state."""
    RunStore(run_dir).write_json("process_manifest.json", manifest)


def load_process_manifest(run_dir: str | Path) -> ProcessManifestV1:
    """Read and validate one run-local process manifest."""
    path = _run_root(run_dir) / "process_manifest.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ProcessSupervisorError(f"process manifest is missing: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ProcessSupervisorError(f"process manifest is invalid JSON: {path}") from exc
    return ProcessManifestV1.model_validate(payload)


def inspect_process_status(run_dir: str | Path) -> dict[str, Any]:
    """
    Input a supervised run directory.
    Output persisted state plus exact live-process observations.
    Side effects: reads the process manifest and Linux procfs.
    """
    manifest = load_process_manifest(run_dir)
    supervisor_alive = exact_process_is_alive(
        manifest.supervisor_pid,
        manifest.supervisor_start_time_ticks,
    )
    child_alive = False
    if manifest.child_pid is not None and manifest.child_start_time_ticks is not None:
        child_alive = exact_process_is_alive(manifest.child_pid, manifest.child_start_time_ticks)
    observed_status = manifest.status
    if manifest.status not in TERMINAL_PROCESS_STATUSES and not supervisor_alive and not child_alive:
        cancel_path = _run_root(run_dir) / "cancel_request.json"
        observed_status = "aborted" if cancel_path.exists() else "stale"
    return {
        "run_dir": str(_run_root(run_dir)),
        "persisted_status": manifest.status,
        "observed_status": observed_status,
        "supervisor_alive": supervisor_alive,
        "child_alive": child_alive,
        "manifest": manifest.model_dump(mode="json"),
    }


def wait_for_run(
    run_dir: str | Path,
    *,
    timeout_seconds: float | None = None,
    poll_seconds: float = 5.0,
) -> dict[str, Any]:
    """Wait for a supervised run to reach a terminal or stale observed state."""
    if poll_seconds <= 0:
        raise ValueError("poll_seconds must be positive")
    if timeout_seconds is not None and timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive when provided")
    started = time.monotonic()
    while True:
        status = inspect_process_status(run_dir)
        if status["observed_status"] in TERMINAL_PROCESS_STATUSES | {"stale"}:
            return status
        if timeout_seconds is not None and time.monotonic() - started >= timeout_seconds:
            raise TimeoutError(f"run did not finish within {timeout_seconds:g} seconds: {run_dir}")
        time.sleep(poll_seconds)


def _verify_child_group(manifest: ProcessManifestV1) -> None:
    """Fail closed unless the recorded child still owns the recorded process group."""
    if os.name != "posix":
        raise ProcessSupervisorError("exact process-group cancellation requires POSIX")
    if (
        manifest.child_pid is None
        or manifest.child_start_time_ticks is None
        or manifest.child_process_group_id is None
    ):
        raise ProcessIdentityMismatch("process manifest has no complete child process-group identity")
    if not exact_process_is_alive(manifest.child_pid, manifest.child_start_time_ticks):
        raise ProcessIdentityMismatch("recorded child identity is no longer alive")
    try:
        actual_group = os.getpgid(manifest.child_pid)
    except ProcessLookupError as exc:
        raise ProcessIdentityMismatch("recorded child exited before cancellation") from exc
    if actual_group != manifest.child_process_group_id:
        raise ProcessIdentityMismatch(
            f"child process group changed: expected {manifest.child_process_group_id}, got {actual_group}"
        )


def cancel_run(
    run_dir: str | Path,
    *,
    grace_seconds: float = 30.0,
) -> dict[str, Any]:
    """
    Input one supervised run directory.
    Output final observed status.
    Core logic verifies PID start ticks and PGID before signalling TERM/KILL.
    Side effects: writes a cancellation request and signals only the exact run.
    """
    if os.name != "posix":
        raise ProcessSupervisorError("exact cancellation requires POSIX")
    if grace_seconds <= 0:
        raise ValueError("grace_seconds must be positive")
    root = _run_root(run_dir)
    manifest = load_process_manifest(root)
    if manifest.status in TERMINAL_PROCESS_STATUSES:
        return inspect_process_status(root)

    RunStore(root).write_json(
        "cancel_request.json",
        {
            "schema_version": "1.0",
            "requested_at": utc_now(),
            "requester_pid": os.getpid(),
            "supervisor_pid": manifest.supervisor_pid,
            "child_pid": manifest.child_pid,
            "child_process_group_id": manifest.child_process_group_id,
        },
    )

    supervisor_alive = exact_process_is_alive(
        manifest.supervisor_pid,
        manifest.supervisor_start_time_ticks,
    )
    if supervisor_alive:
        os.kill(manifest.supervisor_pid, signal.SIGTERM)
    elif manifest.child_pid is not None:
        _verify_child_group(manifest)
        os.killpg(manifest.child_process_group_id, signal.SIGTERM)
    else:
        raise ProcessIdentityMismatch("neither the exact supervisor nor an exact child group is alive")

    deadline = time.monotonic() + grace_seconds
    while time.monotonic() < deadline:
        status = inspect_process_status(root)
        if not status["supervisor_alive"] and not status["child_alive"]:
            return status
        time.sleep(min(0.25, grace_seconds))

    latest = load_process_manifest(root)
    if latest.child_pid is not None and latest.child_start_time_ticks is not None:
        _verify_child_group(latest)
        os.killpg(latest.child_process_group_id, signal.SIGKILL)
    elif exact_process_is_alive(latest.supervisor_pid, latest.supervisor_start_time_ticks):
        os.kill(latest.supervisor_pid, signal.SIGKILL)
    return wait_for_run(root, timeout_seconds=max(5.0, grace_seconds), poll_seconds=0.25)


def supervise_command(
    *,
    run_dir: str | Path,
    command: Sequence[str],
    launch_profile_path: str | Path | None = None,
    lock_root: str | Path = "/tmp/dualkey-gpu-scheduler",
    poll_seconds: float | None = None,
    timeout_seconds: float | None = None,
) -> int:
    """
    Input a canonical command, wrapper run directory, and optional profile path.
    Output the child exit code.
    Core logic resolves typed placement, waits for an atomic GPU lease, launches
    a dedicated process group, forwards signals, and records terminal evidence.
    Side effects: writes manifests/logs, holds GPU leases, and starts one child.
    """
    if os.name != "posix":
        raise ProcessSupervisorError("supervised GPU launch requires POSIX")
    context = resolve_supervised_context(command, expected_run_dir=run_dir)
    root = context.run_dir
    if launch_profile_path:
        explicit_profile = Path(launch_profile_path).expanduser().resolve(strict=False)
        if explicit_profile != context.launch_profile_path:
            raise ProcessSupervisorError(
                "private supervisor launch-profile override differs from canonical planner"
            )
    root.mkdir(parents=True, exist_ok=True)
    profile_path = context.launch_profile_path
    profile = _load_launch_profile(profile_path)
    policy = runtime_policy_from_profile(profile)
    actual_command = _replace_control_python(command, policy.python_executable)
    working_directory = Path(policy.working_directory).expanduser().resolve(strict=False)
    if not working_directory.is_dir():
        raise ProcessSupervisorError(f"launch working_directory is missing: {working_directory}")
    terminal_log = root / "terminal.log"

    supervisor_pid = os.getpid()
    supervisor_ticks = linux_process_start_time_ticks(supervisor_pid)
    if not supervisor_ticks:
        raise ProcessSupervisorError("could not read exact supervisor process identity")
    now = utc_now()
    manifest = ProcessManifestV1(
        status="queued",
        supervisor_pid=supervisor_pid,
        supervisor_start_time_ticks=supervisor_ticks,
        command=actual_command,
        working_directory=str(working_directory),
        terminal_log=str(terminal_log),
        created_at=now,
        updated_at=now,
    )
    _write_process_manifest(root, manifest)

    request = GpuRequest.create(
        run_dir=root,
        candidate_devices=policy.candidate_devices,
        device_count=policy.device_count,
        engine=policy.engine,  # type: ignore[arg-type]
        owner_pid=supervisor_pid,
        owner_start_time_ticks=supervisor_ticks,
    )
    scheduler = GpuScheduler(lock_root)
    cancellation = Event()
    received_signal: list[int | None] = [None]
    child_holder: list[subprocess.Popen[str] | None] = [None]

    def forward_signal(signum: int, _frame: FrameType | None) -> None:
        """Mark cancellation and forward the same signal to the exact child group."""
        received_signal[0] = signum
        cancellation.set()
        child = child_holder[0]
        if child is not None and child.poll() is None:
            try:
                os.killpg(child.pid, signum)
            except ProcessLookupError:
                pass

    installed: dict[int, Any] = {}
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGQUIT):
        installed[signum] = signal.getsignal(signum)
        signal.signal(signum, forward_signal)

    lease: GpuLease | None = None
    try:
        lease = scheduler.acquire(
            request,
            poll_seconds=poll_seconds if poll_seconds is not None else policy.poll_seconds,
            timeout_seconds=timeout_seconds if timeout_seconds is not None else policy.timeout_seconds,
            cancel_event=cancellation,
        )
        if cancellation.is_set():
            raise GpuRequestCancelled("launch cancelled immediately after GPU allocation")

        child_environment = os.environ.copy()
        child_environment.update(policy.environment)
        child_environment.update(
            {
                "CUDA_VISIBLE_DEVICES": ",".join(lease.physical_devices),
                "DUALKEY_PRESERVE_CUDA_VISIBLE_DEVICES": "1",
                "DUALKEY_LAUNCH_ENGINE": policy.engine,
                "DUALKEY_ALLOCATED_PHYSICAL_DEVICES": ",".join(lease.physical_devices),
                "DUALKEY_ALLOCATED_LOGICAL_DEVICES": ",".join(lease.logical_devices),
                "DUALKEY_GPU_ALLOCATION_MANIFEST": str(root / "gpu_allocation.json"),
            }
        )
        starting_at = utc_now()
        manifest = manifest.model_copy(update={"status": "starting", "updated_at": starting_at})
        _write_process_manifest(root, manifest)

        with terminal_log.open("a", encoding="utf-8", buffering=1) as output:
            child = subprocess.Popen(
                actual_command,
                cwd=str(working_directory),
                env=child_environment,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
                close_fds=True,
                pass_fds=lease.file_descriptors,
            )
            child_holder[0] = child
            # A signal can arrive after the pre-spawn cancellation check but
            # before child_holder is populated. Close that narrow race by
            # forwarding the pending signal as soon as the exact PGID exists.
            if cancellation.is_set():
                try:
                    os.killpg(child.pid, received_signal[0] or signal.SIGTERM)
                except ProcessLookupError:
                    pass
            child_ticks = linux_process_start_time_ticks(child.pid) or "exited-before-observation"
            running_at = utc_now()
            manifest = manifest.model_copy(
                update={
                    "status": "running",
                    "child_pid": child.pid,
                    "child_start_time_ticks": child_ticks,
                    # start_new_session=True guarantees PGID == child PID.
                    # Recording that invariant remains safe even if a very
                    # short command exits before a follow-up getpgid call.
                    "child_process_group_id": child.pid,
                    "updated_at": running_at,
                }
            )
            _write_process_manifest(root, manifest)
            exit_code = child.wait()

        finished_at = utc_now()
        termination_signal = -exit_code if exit_code < 0 else received_signal[0]
        if received_signal[0] is not None:
            final_status = "aborted"
        elif exit_code == 0:
            final_status = "succeeded"
        else:
            final_status = "failed"
        manifest = manifest.model_copy(
            update={
                "status": final_status,
                "updated_at": finished_at,
                "finished_at": finished_at,
                "exit_code": exit_code,
                "termination_signal": termination_signal,
            }
        )
        _write_process_manifest(root, manifest)
        return int(exit_code)
    except GpuRequestCancelled as exc:
        finished_at = utc_now()
        manifest = manifest.model_copy(
            update={
                "status": "aborted",
                "updated_at": finished_at,
                "finished_at": finished_at,
                "exit_code": 130,
                "termination_signal": received_signal[0],
                "error": str(exc),
            }
        )
        _write_process_manifest(root, manifest)
        return 130
    except BaseException as exc:
        child = child_holder[0]
        if child is not None and child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                child.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()
        finished_at = utc_now()
        final_status = "aborted" if received_signal[0] is not None else "failed"
        manifest = manifest.model_copy(
            update={
                "status": final_status,
                "updated_at": finished_at,
                "finished_at": finished_at,
                "exit_code": 1,
                "termination_signal": received_signal[0],
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        _write_process_manifest(root, manifest)
        raise
    finally:
        if lease is not None:
            lease.release()
        for signum, previous in installed.items():
            signal.signal(signum, previous)


def _command_after_separator(values: list[str]) -> list[str]:
    """Strip argparse's optional ``--`` separator from a remainder."""
    if values and values[0] == "--":
        return values[1:]
    return values


def build_parser() -> argparse.ArgumentParser:
    """Build the private supervisor/run-control command grammar."""
    parser = argparse.ArgumentParser(prog="dualkey-process-supervisor")
    subparsers = parser.add_subparsers(dest="action", required=True)

    supervise = subparsers.add_parser("supervise")
    supervise.add_argument("--run-dir", required=True)
    supervise.add_argument("--launch-profile", default="")
    supervise.add_argument("--lock-root", default="/tmp/dualkey-gpu-scheduler")
    supervise.add_argument("--poll-seconds", type=float, default=None)
    supervise.add_argument("--timeout-seconds", type=float, default=None)
    supervise.add_argument("command", nargs=argparse.REMAINDER)

    status = subparsers.add_parser("status")
    status.add_argument("run_dir")

    wait = subparsers.add_parser("wait")
    wait.add_argument("run_dir")
    wait.add_argument("--timeout-seconds", type=float, default=None)
    wait.add_argument("--poll-seconds", type=float, default=5.0)

    cancel = subparsers.add_parser("cancel")
    cancel.add_argument("run_dir")
    cancel.add_argument("--grace-seconds", type=float, default=30.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Dispatch the private supervisor/run-control CLI."""
    parsed = build_parser().parse_args(argv)
    try:
        if parsed.action == "supervise":
            command = _command_after_separator(parsed.command)
            if not command:
                raise ProcessSupervisorError("supervise requires a command after `--`")
            return supervise_command(
                run_dir=parsed.run_dir,
                command=command,
                launch_profile_path=parsed.launch_profile or None,
                lock_root=parsed.lock_root,
                poll_seconds=parsed.poll_seconds,
                timeout_seconds=parsed.timeout_seconds,
            )
        if parsed.action == "status":
            print(canonical_json(inspect_process_status(parsed.run_dir), pretty=True), end="")
            return 0
        if parsed.action == "wait":
            print(
                canonical_json(
                    wait_for_run(
                        parsed.run_dir,
                        timeout_seconds=parsed.timeout_seconds,
                        poll_seconds=parsed.poll_seconds,
                    ),
                    pretty=True,
                ),
                end="",
            )
            return 0
        if parsed.action == "cancel":
            print(
                canonical_json(
                    cancel_run(parsed.run_dir, grace_seconds=parsed.grace_seconds),
                    pretty=True,
                ),
                end="",
            )
            return 0
        raise AssertionError(f"unhandled action: {parsed.action}")
    except (GpuSchedulerError, ProcessSupervisorError, RunStoreError, TimeoutError, ValueError) as exc:
        print(canonical_json({"error": f"{type(exc).__name__}: {exc}"}, pretty=True), end="")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
