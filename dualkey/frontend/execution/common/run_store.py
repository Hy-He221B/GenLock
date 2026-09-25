"""Atomic canonical run-store writer and lifecycle guard."""

from __future__ import annotations

import json
import os
import stat
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from pydantic import ValidationError

from dualkey.frontend.config.serialize import canonical_json

from .manifests import (
    GpuAllocationManifestV1,
    GpuQueueManifestV1,
    ProcessManifestV1,
    RunManifestV1,
    utc_now,
)


class RunStoreError(RuntimeError):
    pass


class RunStore:
    """Own one run/evaluation output directory and its atomic state record."""

    def __init__(self, root: str | Path):
        expanded = Path(root).expanduser()
        self.root = Path(os.path.abspath(expanded))
        self.manifest_path = self.root / "run_manifest.json"
        self._lock_path = self.root / ".dualkey-run.lock"

    def create(self, manifest: RunManifestV1, *, allow_existing_empty: bool = True) -> None:
        if self.root.is_symlink():
            raise RunStoreError(f"run-store root must not be a symlink: {self.root}")
        if self.root.exists():
            existing = list(self.root.iterdir())
            # A detached controller may queue and allocate GPUs before the
            # canonical command creates its run manifest. These files contain
            # operational facts only and are safe to adopt into the run store.
            allowed_preexisting = {
                self._lock_path.name,
                "terminal.log",
                "supervisor.log",
                "queue_manifest.json",
                "gpu_allocation.json",
                "process_manifest.json",
                "cancel_request.json",
            }
            blocking = [item for item in existing if item.name not in allowed_preexisting]
            if blocking:
                raise RunStoreError(f"run directory is not empty: {self.root}")
            self._validate_preexisting_operational_files(existing, manifest)
            if not allow_existing_empty and existing:
                raise RunStoreError(f"run directory already exists: {self.root}")
        self.root.mkdir(parents=True, exist_ok=True)
        self.write_manifest(manifest)

    def load_manifest(self) -> RunManifestV1:
        self._assert_no_symlink_components(Path(self.manifest_path.name))
        try:
            payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise RunStoreError(f"run manifest is missing: {self.manifest_path}") from exc
        return RunManifestV1.model_validate(payload)

    def write_manifest(self, manifest: RunManifestV1) -> None:
        self._assert_no_symlink_components(Path(self.manifest_path.name))
        self._atomic_text(self.manifest_path, canonical_json(manifest, pretty=True))

    def transition(self, status: str, *, error: str | None = None) -> RunManifestV1:
        current = self.load_manifest()
        allowed = {
            "planned": {"queued", "allocated", "running", "aborted", "failed"},
            "queued": {"allocated", "running", "aborted", "failed"},
            "allocated": {"running", "aborted", "failed"},
            "running": {"succeeded", "failed", "aborted"},
            "succeeded": set(),
            "failed": set(),
            "aborted": set(),
        }
        if status not in allowed[current.status]:
            raise RunStoreError(f"invalid run transition: {current.status} -> {status}")
        updated = current.model_copy(update={"status": status, "error": error, "updated_at": utc_now()})
        self.write_manifest(updated)
        return updated

    def write_json(self, relative_path: str, value: object) -> Path:
        relative = Path(relative_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise RunStoreError(f"run-store path must be relative and contained: {relative_path}")
        target = (self.root / relative).resolve(strict=False)
        try:
            target.relative_to(self.root)
        except ValueError as exc:
            raise RunStoreError(f"run-store path escapes root: {relative_path}") from exc
        self._assert_no_symlink_components(relative)
        self._atomic_text(target, canonical_json(value, pretty=True))
        return target

    @staticmethod
    def _read_json_object(path: Path) -> dict[str, object]:
        """Read one preexisting operational JSON object or fail closed."""
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RunStoreError(f"invalid preexisting operational JSON: {path}") from exc
        if not isinstance(payload, dict):
            raise RunStoreError(f"preexisting operational JSON must be an object: {path}")
        return payload

    @staticmethod
    def _linux_process_identity_matches(pid: int, start_time_ticks: str) -> bool:
        """Verify PID plus /proc starttime without importing the scheduler."""
        if os.name != "posix":
            return True
        try:
            text = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8")
        except (OSError, PermissionError):
            return False
        closing = text.rfind(")")
        fields = text[closing + 2 :].split() if closing >= 0 else []
        return (
            len(fields) > 19
            and fields[0] not in {"Z", "X", "x"}
            and fields[19] == str(start_time_ticks)
        )

    @staticmethod
    def _manifest_command(command: tuple[str, ...]) -> str | None:
        """Return the action following ``-m dualkey`` in a supervised command."""
        for index in range(len(command) - 2):
            if command[index] == "-m" and command[index + 1] == "dualkey":
                return command[index + 2]
        return None

    def _validate_preexisting_operational_files(
        self,
        existing: list[Path],
        run_manifest: RunManifestV1,
    ) -> None:
        """
        Validate type, schema, and cross-file process identity before adoption.

        A filename alone is never enough: directories, symlinks, malformed JSON,
        stale supervisors, mismatched request ids, and wrong canonical commands
        are rejected before the canonical run manifest is written.
        """
        by_name = {item.name: item for item in existing}
        for item in existing:
            if item.is_symlink():
                raise RunStoreError(f"preexisting operational path must not be a symlink: {item}")
            try:
                mode = item.stat().st_mode
            except OSError as exc:
                raise RunStoreError(f"cannot inspect preexisting operational path: {item}") from exc
            if not stat.S_ISREG(mode):
                raise RunStoreError(f"preexisting operational path must be a regular file: {item}")

        queue: GpuQueueManifestV1 | None = None
        allocation: GpuAllocationManifestV1 | None = None
        process: ProcessManifestV1 | None = None
        try:
            if "queue_manifest.json" in by_name:
                queue = GpuQueueManifestV1.model_validate(
                    self._read_json_object(by_name["queue_manifest.json"])
                )
            if "gpu_allocation.json" in by_name:
                allocation = GpuAllocationManifestV1.model_validate(
                    self._read_json_object(by_name["gpu_allocation.json"])
                )
            if "process_manifest.json" in by_name:
                process = ProcessManifestV1.model_validate(
                    self._read_json_object(by_name["process_manifest.json"])
                )
        except ValidationError as exc:
            raise RunStoreError("preexisting operational manifest failed schema validation") from exc

        if queue is not None and allocation is not None:
            if queue.request_id != allocation.request_id:
                raise RunStoreError("queue/allocation request identities differ")
            if (
                queue.owner_pid,
                queue.owner_start_time_ticks,
            ) != (
                allocation.owner_pid,
                allocation.owner_start_time_ticks,
            ):
                raise RunStoreError("queue/allocation owner identities differ")
        if process is not None:
            if self._manifest_command(process.command) != run_manifest.command:
                raise RunStoreError("process manifest command does not match canonical run command")
            if queue is not None and (
                process.supervisor_pid,
                process.supervisor_start_time_ticks,
            ) != (
                queue.owner_pid,
                queue.owner_start_time_ticks,
            ):
                raise RunStoreError("process/queue supervisor identities differ")
            if process.status not in {"succeeded", "failed", "aborted"} and not self._linux_process_identity_matches(
                process.supervisor_pid,
                process.supervisor_start_time_ticks,
            ):
                raise RunStoreError("preexisting process manifest belongs to a stale supervisor")

        if "cancel_request.json" in by_name:
            cancel = self._read_json_object(by_name["cancel_request.json"])
            if process is None:
                raise RunStoreError("cancel request requires a validated process manifest")
            try:
                cancel_supervisor = int(cancel["supervisor_pid"])
            except (KeyError, TypeError, ValueError) as exc:
                raise RunStoreError("cancel request has no valid supervisor_pid") from exc
            if cancel_supervisor != process.supervisor_pid:
                raise RunStoreError("cancel request targets a different supervisor identity")

    def _assert_no_symlink_components(self, relative: Path) -> None:
        """Reject existing symlinks anywhere below the run-store root."""
        current = self.root
        if current.exists() and current.is_symlink():
            raise RunStoreError(f"run-store root must not be a symlink: {current}")
        for part in relative.parts:
            current = current / part
            if current.exists() and current.is_symlink():
                raise RunStoreError(f"run-store path must not traverse a symlink: {current}")

    def _atomic_text(self, path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            temporary.write_text(content, encoding="utf-8")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    @contextmanager
    def exclusive(self) -> Iterator[None]:
        self._assert_no_symlink_components(Path(self._lock_path.name))
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            descriptor = os.open(self._lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise RunStoreError(f"run is already locked: {self.root}") from exc
        try:
            os.write(descriptor, str(os.getpid()).encode("ascii"))
        finally:
            os.close(descriptor)
        try:
            yield
        finally:
            self._lock_path.unlink(missing_ok=True)
