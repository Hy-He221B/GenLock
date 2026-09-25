"""Atomic host-local GPU queueing and lease management.

The scheduler deliberately uses Linux ``flock`` instead of GPU memory polling.
Repository launchers cooperate through a global allocator lock and one lease
lock per physical GPU. External processes are detected through fail-closed
device-node and NVML holder probes before and after a lease group is assembled.
"""

from __future__ import annotations

import importlib
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Any, BinaryIO, Callable, Literal, Protocol

from dualkey.frontend.execution.common.manifests import (
    GpuAllocationManifestV1,
    GpuDeviceBindingV1,
    GpuQueueManifestV1,
    utc_now,
)
from dualkey.frontend.execution.common.run_store import RunStore


Engine = Literal["single_process", "ddp", "deepspeed"]
HolderProbe = Callable[[str], tuple[int, ...]]
ProcessAliveProbe = Callable[[int, str], bool]


class GpuSchedulerError(RuntimeError):
    """Base error for queue, placement, and lock failures."""


class UnsupportedGpuSchedulerPlatform(GpuSchedulerError):
    """Raised when a real flock scheduler is requested outside Linux/POSIX."""


class GpuHolderProbeError(GpuSchedulerError):
    """Raised when device occupancy cannot be checked safely."""


class GpuQueueTimeout(GpuSchedulerError):
    """Raised when a queued request reaches its explicit timeout."""


class GpuRequestCancelled(GpuSchedulerError):
    """Raised when the supervisor cancels a pending queue request."""


class LockBackend(Protocol):
    """Small lock abstraction used to test allocation logic on Windows."""

    def acquire(self, path: Path, *, blocking: bool) -> Any | None:
        """Return an owned exclusive lock handle, or None for nonblocking contention."""

    def release(self, handle: Any) -> None:
        """Release and close one owned lock handle."""


class PosixFlockBackend:
    """Linux/POSIX implementation loaded lazily to keep Windows imports safe."""

    def acquire(self, path: Path, *, blocking: bool) -> BinaryIO | None:
        """
        Input a lock path and blocking mode.
        Output an open file that owns the flock, or None on contention.
        Core logic opens a stable lock inode and obtains an exclusive flock.
        Side effects: creates the lock file and holds an OS file descriptor.
        """
        if os.name != "posix":
            raise UnsupportedGpuSchedulerPlatform("GPU flock scheduling requires a POSIX host")
        import fcntl

        path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_CREAT | os.O_RDWR
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        try:
            descriptor = os.open(path, flags, 0o600)
        except OSError as exc:
            raise GpuSchedulerError(f"cannot securely open lock file {path}: {exc}") from exc
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            os.close(descriptor)
            raise GpuSchedulerError(f"lock path is not a regular file: {path}")
        if hasattr(os, "getuid") and metadata.st_uid != os.getuid():
            os.close(descriptor)
            raise GpuSchedulerError(f"lock file is owned by another user: {path}")
        handle = os.fdopen(descriptor, "a+b")
        operation = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
        try:
            fcntl.flock(handle.fileno(), operation)
        except BlockingIOError:
            handle.close()
            return None
        except BaseException:
            handle.close()
            raise
        return handle

    def release(self, handle: BinaryIO) -> None:
        """Input an owned flock handle; output none; unlocks and closes it."""
        import fcntl

        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


def _linux_process_state_and_start_time(pid: int) -> tuple[str, str] | None:
    """Read the Linux process state and start ticks from one procfs snapshot."""
    if os.name != "posix":
        return None
    try:
        text = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8")
    except (FileNotFoundError, ProcessLookupError, PermissionError, OSError):
        return None
    closing = text.rfind(")")
    if closing < 0:
        return None
    fields_after_comm = text[closing + 2 :].split()
    # fields_after_comm[0] is stat field 3 (state); starttime is field 22.
    if len(fields_after_comm) <= 19:
        return None
    return fields_after_comm[0], fields_after_comm[19]


def linux_process_start_time_ticks(pid: int) -> str | None:
    """
    Input a process id.
    Output Linux /proc start-time ticks, or None when the process is absent.
    Core logic uses field 22 so PID reuse cannot target an unrelated process.
    Side effects: reads one procfs file.
    """
    identity = _linux_process_state_and_start_time(pid)
    return identity[1] if identity is not None else None


def exact_process_is_alive(pid: int, start_time_ticks: str) -> bool:
    """Input a PID identity; output whether the same Linux process is alive."""
    identity = _linux_process_state_and_start_time(pid)
    if identity is None:
        return False
    state, actual = identity
    return state not in {"Z", "X", "x"} and actual == str(start_time_ticks)


def _parse_fuser_pids(text: str) -> tuple[int, ...]:
    """Input fuser output; output sorted unique positive process ids."""
    return tuple(sorted({int(value) for value in re.findall(r"(?<!\d)(\d+)(?!\d)", text) if int(value) > 0}))


_TERMINAL_PROCESS_STATES = {"Z", "X", "x"}
_CANONICAL_NUMERIC_GPU_LIST = re.compile(
    rb"(?:0|[1-9][0-9]*)(?:,(?:0|[1-9][0-9]*))*"
)
_TRUSTED_GPU_ENVIRONMENT_KEYS = (
    b"CUDA_DEVICE_ORDER",
    b"CUDA_VISIBLE_DEVICES",
    b"DUALKEY_PRESERVE_CUDA_VISIBLE_DEVICES",
    b"DUALKEY_ALLOCATED_PHYSICAL_DEVICES",
)
_MAX_TRUSTED_PROCESS_ANCESTRY_DEPTH = 16
_EXTERNAL_HOLDER_WAIVER_PATH_ENV = "DUALKEY_EXTERNAL_GPU_HOLDER_WAIVER_PATH"
_EXTERNAL_HOLDER_WAIVER_SHA256_ENV = "DUALKEY_EXTERNAL_GPU_HOLDER_WAIVER_SHA256"
_EXTERNAL_HOLDER_WAIVER_SCHEMA = "dualkey.external_gpu_holder_waiver.v1"
_EXTERNAL_HOLDER_WAIVER_V2_SCHEMA = "dualkey.external_gpu_holder_waiver.v2"
_EXTERNAL_HOLDER_WAIVER_MAX_BYTES = 16 * 1024
_EXTERNAL_HOLDER_WAIVER_MAX_LIFETIME_SECONDS = 12 * 60 * 60
_EXTERNAL_HOLDER_WAIVER_KEYS = frozenset(
    {
        "schema_version",
        "reason",
        "target_device",
        "source_device",
        "root_pid",
        "root_start_time_ticks",
        "root_parent_pid",
        "uid",
        "cuda_visible_devices",
        "cuda_device_order",
        "root_argv_sha256",
        "root_namespaces",
        "issued_at_unix",
        "expires_at_unix",
    }
)
_EXTERNAL_HOLDER_WAIVER_V2_KEYS = frozenset(
    {
        "schema_version",
        "reason",
        "target_device",
        "roots",
        "issued_at_unix",
        "expires_at_unix",
    }
)
_EXTERNAL_HOLDER_WAIVER_V2_ROOT_KEYS = frozenset(
    {
        "root_pid",
        "root_start_time_ticks",
        "root_parent_pid",
        "uid",
        "source_devices",
        "cuda_visible_devices",
        "cuda_device_order",
        "root_argv_sha256",
        "root_namespaces",
    }
)
_EXTERNAL_HOLDER_WAIVER_V2_MAX_ROOTS = 32
_EXTERNAL_HOLDER_WAIVER_FORBIDDEN_ENVIRONMENT_KEYS = frozenset(
    {
        b"NVIDIA_VISIBLE_DEVICES",
        b"CUDA_MPS_PIPE_DIRECTORY",
        b"CUDA_MPS_LOG_DIRECTORY",
        b"DUALKEY_PRESERVE_CUDA_VISIBLE_DEVICES",
        b"DUALKEY_ALLOCATED_PHYSICAL_DEVICES",
    }
)


@dataclass(frozen=True)
class _StableProcessMetadata:
    """Stable same-UID procfs metadata used only for holder classification."""

    parent_pid: int
    argv: tuple[bytes, ...]
    environ: bytes


@dataclass(frozen=True)
class _ExternalGpuHolderWaiver:
    """One explicit, short-lived identity waiver for an external GPU process tree."""

    target_device: str
    source_device: str
    root_pid: int
    root_start_time_ticks: str
    root_parent_pid: int
    uid: int
    cuda_visible_devices: bytes
    cuda_device_order: bytes | None
    root_argv_sha256: str
    root_namespaces: tuple[tuple[str, str], ...]
    issued_at_unix: int
    expires_at_unix: int


@dataclass(frozen=True)
class _ExternalGpuHolderWaiverV2Root:
    """One exact external process-tree root and its declared source GPUs."""

    root_pid: int
    root_start_time_ticks: str
    root_parent_pid: int
    uid: int
    source_devices: tuple[str, ...]
    cuda_visible_devices: bytes
    cuda_device_order: bytes | None
    root_argv_sha256: str
    root_namespaces: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class _ExternalGpuHolderWaiverV2:
    """One short-lived target waiver containing multiple exact process roots."""

    target_device: str
    roots: tuple[_ExternalGpuHolderWaiverV2Root, ...]
    issued_at_unix: int
    expires_at_unix: int


def _trusted_dualkey_physical_devices_from_environ(
    payload: bytes,
) -> tuple[str, ...] | None:
    """
    Input raw Linux process environment bytes.
    Output canonical DualKey-owned physical devices, or None when uncertain.
    Core logic trusts only the scheduler marker that exactly matches a
    PCI_BUS_ID-ordered numeric CUDA_VISIBLE_DEVICES list.
    Side effects: none.
    """
    values: dict[bytes, list[bytes]] = {
        key: [] for key in _TRUSTED_GPU_ENVIRONMENT_KEYS
    }
    for entry in payload.split(b"\0"):
        key, separator, value = entry.partition(b"=")
        if separator and key in values:
            values[key].append(value)
    if any(len(values[key]) != 1 for key in _TRUSTED_GPU_ENVIRONMENT_KEYS):
        return None
    if values[b"CUDA_DEVICE_ORDER"][0] != b"PCI_BUS_ID":
        return None
    if values[b"DUALKEY_PRESERVE_CUDA_VISIBLE_DEVICES"][0] != b"1":
        return None

    visible_raw = values[b"CUDA_VISIBLE_DEVICES"][0]
    allocated_raw = values[b"DUALKEY_ALLOCATED_PHYSICAL_DEVICES"][0]
    if visible_raw != allocated_raw or not _CANONICAL_NUMERIC_GPU_LIST.fullmatch(
        visible_raw
    ):
        return None
    devices = tuple(value.decode("ascii") for value in visible_raw.split(b","))
    if len(set(devices)) != len(devices):
        return None
    return devices


def _trusted_dualkey_physical_devices_for_pid(
    pid: int,
) -> tuple[str, ...] | None:
    """
    Input one fuser PID.
    Output its trusted DualKey physical-device tuple, or None when uncertain.
    Core logic takes a same-UID, start-time-stable procfs environment snapshot.
    Side effects: reads Linux procfs only.
    """
    before = _linux_process_state_and_start_time(pid)
    if before is None or before[0] in _TERMINAL_PROCESS_STATES:
        return None
    current_uid = os.getuid() if hasattr(os, "getuid") else None
    if current_uid is None:
        return None
    process_root = Path(f"/proc/{int(pid)}")
    try:
        if process_root.stat().st_uid != current_uid:
            return None
        payload = (process_root / "environ").read_bytes()
        if process_root.stat().st_uid != current_uid:
            return None
    except (FileNotFoundError, ProcessLookupError, PermissionError, OSError):
        return None
    after = _linux_process_state_and_start_time(pid)
    if (
        after is None
        or after[0] in _TERMINAL_PROCESS_STATES
        or before[1] != after[1]
    ):
        return None
    return _trusted_dualkey_physical_devices_from_environ(payload)


def _stable_same_uid_process_metadata(pid: int) -> _StableProcessMetadata | None:
    """
    Input one process id.
    Output stable same-UID parent, argv, and environment metadata, or None.
    Core logic brackets all procfs reads with start-time identity checks so PID
    reuse, permission uncertainty, and partial process exit remain fail-closed.
    Side effects: reads Linux procfs only.
    """
    before = _linux_process_state_and_start_time(pid)
    if before is None or before[0] in _TERMINAL_PROCESS_STATES:
        return None
    current_uid = os.getuid() if hasattr(os, "getuid") else None
    if current_uid is None:
        return None
    process_root = Path(f"/proc/{int(pid)}")
    try:
        if process_root.stat().st_uid != current_uid:
            return None
        stat_text = (process_root / "stat").read_text(encoding="utf-8")
        argv_payload = (process_root / "cmdline").read_bytes()
        environ = (process_root / "environ").read_bytes()
        if process_root.stat().st_uid != current_uid:
            return None
    except (FileNotFoundError, ProcessLookupError, PermissionError, OSError):
        return None

    closing = stat_text.rfind(")")
    if closing < 0:
        return None
    fields_after_comm = stat_text[closing + 2 :].split()
    if len(fields_after_comm) <= 19:
        return None
    try:
        parent_pid = int(fields_after_comm[1])
    except (TypeError, ValueError):
        return None
    if parent_pid < 0 or fields_after_comm[19] != before[1]:
        return None

    after = _linux_process_state_and_start_time(pid)
    if (
        after is None
        or after[0] in _TERMINAL_PROCESS_STATES
        or before[1] != after[1]
    ):
        return None
    argv = tuple(value for value in argv_payload.split(b"\0") if value)
    if not argv:
        return None
    return _StableProcessMetadata(
        parent_pid=parent_pid,
        argv=argv,
        environ=environ,
    )


def _canonical_local_deepspeed_devices_from_metadata(
    metadata: _StableProcessMetadata,
) -> tuple[str, ...] | None:
    """
    Input stable process metadata.
    Output physical devices from a canonical local ``deepspeed --include``
    declaration, or None when the command may be remapped or ambiguous.
    Core logic accepts only localhost numeric ids and rejects inherited CUDA
    remapping, exclusion, hostfile, and duplicate include declarations.
    Side effects: none.
    """
    environment_entries = tuple(
        entry for entry in metadata.environ.split(b"\0") if entry
    )
    if any(
        entry.partition(b"=")[0] == b"CUDA_VISIBLE_DEVICES"
        for entry in environment_entries
    ):
        return None

    executable_markers = tuple(
        argument.rsplit(b"/", maxsplit=1)[-1] for argument in metadata.argv
    )
    if b"deepspeed" not in executable_markers:
        return None
    if any(
        argument == option or argument.startswith(option + b"=")
        for argument in metadata.argv
        for option in (b"--exclude", b"--hostfile", b"--num_nodes", b"--num_gpus")
    ):
        return None

    include_values: list[bytes] = []
    for index, argument in enumerate(metadata.argv):
        if argument == b"--include":
            if index + 1 >= len(metadata.argv):
                return None
            include_values.append(metadata.argv[index + 1])
        elif argument.startswith(b"--include="):
            include_values.append(argument.partition(b"=")[2])
    if len(include_values) != 1:
        return None
    match = re.fullmatch(
        rb"localhost:((?:0|[1-9][0-9]*)(?:,(?:0|[1-9][0-9]*))*)",
        include_values[0],
    )
    if match is None:
        return None
    devices = tuple(value.decode("ascii") for value in match.group(1).split(b","))
    if len(set(devices)) != len(devices):
        return None
    return devices


def _trusted_local_deepspeed_physical_devices_for_pid(
    pid: int,
) -> tuple[str, ...] | None:
    """
    Input one fuser PID.
    Output devices declared by its stable same-UID local DeepSpeed ancestry.
    Core logic walks a bounded parent chain and trusts only an exact canonical
    ``deepspeed --include localhost:<ids>`` root with no CUDA remapping.
    Side effects: reads Linux procfs through stable metadata snapshots.
    """
    current_pid = int(pid)
    visited: set[int] = set()
    for _depth in range(_MAX_TRUSTED_PROCESS_ANCESTRY_DEPTH):
        if current_pid <= 0 or current_pid in visited:
            return None
        visited.add(current_pid)
        metadata = _stable_same_uid_process_metadata(current_pid)
        if metadata is None:
            return None
        devices = _canonical_local_deepspeed_devices_from_metadata(metadata)
        if devices is not None:
            return devices
        if metadata.parent_pid <= 1:
            return None
        current_pid = metadata.parent_pid
    return None


def _trusted_fuser_physical_devices_for_pid(pid: int) -> tuple[str, ...] | None:
    """
    Input one fuser PID.
    Output proven physical devices for a canonical managed process, or None.
    Core logic prefers DualKey scheduler markers and otherwise accepts only a
    stable same-UID local DeepSpeed include ancestry. All uncertainty is kept.
    Side effects: reads Linux procfs through the two strict probes.
    """
    devices = _trusted_dualkey_physical_devices_for_pid(pid)
    if devices is not None:
        return devices
    return _trusted_local_deepspeed_physical_devices_for_pid(pid)


def _strict_waiver_integer(payload: dict[str, Any], key: str) -> int:
    """Read one exact JSON integer for the external-holder waiver."""
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise GpuHolderProbeError(f"external GPU holder waiver field {key!r} must be an integer")
    return value


def _strict_waiver_namespaces(payload: Any) -> tuple[tuple[str, str], ...]:
    """Parse the exact host namespace identity required by every waiver root."""
    if not isinstance(payload, dict) or set(payload) != {"pid", "user", "mnt"}:
        raise GpuHolderProbeError(
            "external GPU holder waiver must lock pid, user, and mount namespaces"
        )
    namespace_items: list[tuple[str, str]] = []
    for name in ("pid", "user", "mnt"):
        value = payload.get(name)
        if (
            not isinstance(value, str)
            or re.fullmatch(rf"{name}:\[[1-9][0-9]*\]", value) is None
        ):
            raise GpuHolderProbeError(
                f"external GPU holder waiver namespace {name!r} is invalid"
            )
        namespace_items.append((name, value))
    return tuple(namespace_items)


def _parse_external_gpu_holder_waiver_v2_root(
    payload: Any,
    *,
    current_uid: int,
    target_device: str,
) -> _ExternalGpuHolderWaiverV2Root:
    """
    Input one v2 root object, current UID, and outer target device.
    Output one exact root identity with an ordered physical source-device set.
    Core logic rejects implicit CUDA mapping, duplicate devices, and target use.
    Side effects: none.
    """
    if (
        not isinstance(payload, dict)
        or set(payload) != _EXTERNAL_HOLDER_WAIVER_V2_ROOT_KEYS
    ):
        raise GpuHolderProbeError(
            "external GPU holder waiver v2 root must contain exactly the registered fields"
        )
    root_pid = _strict_waiver_integer(payload, "root_pid")
    root_parent_pid = _strict_waiver_integer(payload, "root_parent_pid")
    waiver_uid = _strict_waiver_integer(payload, "uid")
    if root_pid <= 1 or root_parent_pid < 0 or waiver_uid != current_uid:
        raise GpuHolderProbeError(
            "external GPU holder waiver v2 root process identity is invalid"
        )

    root_start_time_ticks = payload.get("root_start_time_ticks")
    if (
        not isinstance(root_start_time_ticks, str)
        or re.fullmatch(r"[1-9][0-9]*", root_start_time_ticks) is None
    ):
        raise GpuHolderProbeError(
            "external GPU holder waiver v2 root start ticks are invalid"
        )

    raw_source_devices = payload.get("source_devices")
    if not isinstance(raw_source_devices, list) or not raw_source_devices:
        raise GpuHolderProbeError(
            "external GPU holder waiver v2 source_devices must be a non-empty list"
        )
    source_devices: list[str] = []
    for value in raw_source_devices:
        if (
            not isinstance(value, str)
            or re.fullmatch(r"(?:0|[1-9][0-9]*)", value) is None
        ):
            raise GpuHolderProbeError(
                "external GPU holder waiver v2 source devices must be canonical numeric text"
            )
        source_devices.append(value)
    if len(set(source_devices)) != len(source_devices):
        raise GpuHolderProbeError(
            "external GPU holder waiver v2 source_devices must be unique"
        )
    if target_device in source_devices:
        raise GpuHolderProbeError(
            "external GPU holder waiver v2 source_devices must exclude the target"
        )

    cuda_visible_devices = payload.get("cuda_visible_devices")
    canonical_visible_devices = ",".join(source_devices)
    if cuda_visible_devices != canonical_visible_devices:
        raise GpuHolderProbeError(
            "external GPU holder waiver v2 CUDA_VISIBLE_DEVICES must exactly equal source_devices"
        )
    cuda_device_order = payload.get("cuda_device_order")
    if cuda_device_order not in (None, "PCI_BUS_ID"):
        raise GpuHolderProbeError(
            "external GPU holder waiver v2 CUDA_DEVICE_ORDER must be absent or PCI_BUS_ID"
        )
    root_argv_sha256 = payload.get("root_argv_sha256")
    if (
        not isinstance(root_argv_sha256, str)
        or re.fullmatch(r"[0-9a-f]{64}", root_argv_sha256) is None
    ):
        raise GpuHolderProbeError(
            "external GPU holder waiver v2 root argv SHA256 is invalid"
        )

    return _ExternalGpuHolderWaiverV2Root(
        root_pid=root_pid,
        root_start_time_ticks=root_start_time_ticks,
        root_parent_pid=root_parent_pid,
        uid=waiver_uid,
        source_devices=tuple(source_devices),
        cuda_visible_devices=canonical_visible_devices.encode("ascii"),
        cuda_device_order=(
            cuda_device_order.encode("ascii")
            if isinstance(cuda_device_order, str)
            else None
        ),
        root_argv_sha256=root_argv_sha256,
        root_namespaces=_strict_waiver_namespaces(payload.get("root_namespaces")),
    )


def _parse_external_gpu_holder_waiver_v2(
    payload: dict[str, Any],
    *,
    current_uid: int,
    now_unix: int,
) -> _ExternalGpuHolderWaiverV2:
    """
    Input one decoded v2 waiver plus current UID/time.
    Output one target-scoped, short-lived collection of exact external roots.
    Core logic accepts no unknown outer/root fields and no duplicate root PID.
    Side effects: none.
    """
    if set(payload) != _EXTERNAL_HOLDER_WAIVER_V2_KEYS:
        raise GpuHolderProbeError(
            "external GPU holder waiver v2 must contain exactly the registered fields"
        )
    if payload.get("reason") != "verified_cross_device_driver_fd_only":
        raise GpuHolderProbeError("external GPU holder waiver has an unsupported reason")
    target_device = payload.get("target_device")
    if (
        not isinstance(target_device, str)
        or re.fullmatch(r"(?:0|[1-9][0-9]*)", target_device) is None
    ):
        raise GpuHolderProbeError(
            "external GPU holder waiver v2 target device must be canonical numeric text"
        )

    issued_at_unix = _strict_waiver_integer(payload, "issued_at_unix")
    expires_at_unix = _strict_waiver_integer(payload, "expires_at_unix")
    if (
        issued_at_unix > now_unix
        or expires_at_unix <= now_unix
        or expires_at_unix <= issued_at_unix
        or expires_at_unix - issued_at_unix
        > _EXTERNAL_HOLDER_WAIVER_MAX_LIFETIME_SECONDS
    ):
        raise GpuHolderProbeError(
            "external GPU holder waiver is expired or exceeds its lifetime"
        )

    raw_roots = payload.get("roots")
    if (
        not isinstance(raw_roots, list)
        or not raw_roots
        or len(raw_roots) > _EXTERNAL_HOLDER_WAIVER_V2_MAX_ROOTS
    ):
        raise GpuHolderProbeError(
            "external GPU holder waiver v2 roots must be a bounded non-empty list"
        )
    roots = tuple(
        _parse_external_gpu_holder_waiver_v2_root(
            root,
            current_uid=current_uid,
            target_device=target_device,
        )
        for root in raw_roots
    )
    if len({root.root_pid for root in roots}) != len(roots):
        raise GpuHolderProbeError(
            "external GPU holder waiver v2 root PIDs must be unique"
        )
    return _ExternalGpuHolderWaiverV2(
        target_device=target_device,
        roots=roots,
        issued_at_unix=issued_at_unix,
        expires_at_unix=expires_at_unix,
    )


def _parse_external_gpu_holder_waiver(
    payload: Any,
    *,
    current_uid: int,
    now_unix: int,
) -> _ExternalGpuHolderWaiver | _ExternalGpuHolderWaiverV2:
    """
    Input decoded JSON plus the current UID/time.
    Output one strictly validated, short-lived external-holder waiver.
    Core logic accepts one exact process root and one source/target GPU pair;
    unknown fields, broad lifetimes, or ambiguous device identities fail closed.
    Side effects: none.
    """
    if not isinstance(payload, dict):
        raise GpuHolderProbeError("external GPU holder waiver must be a JSON object")
    schema_version = payload.get("schema_version")
    if schema_version == _EXTERNAL_HOLDER_WAIVER_V2_SCHEMA:
        return _parse_external_gpu_holder_waiver_v2(
            payload,
            current_uid=current_uid,
            now_unix=now_unix,
        )
    if schema_version != _EXTERNAL_HOLDER_WAIVER_SCHEMA:
        raise GpuHolderProbeError("external GPU holder waiver has an unsupported schema")
    if set(payload) != _EXTERNAL_HOLDER_WAIVER_KEYS:
        raise GpuHolderProbeError(
            "external GPU holder waiver must contain exactly the registered v1 fields"
        )
    if payload.get("reason") != "verified_cross_device_driver_fd_only":
        raise GpuHolderProbeError("external GPU holder waiver has an unsupported reason")

    target_device = payload.get("target_device")
    source_device = payload.get("source_device")
    for role, value in (("target", target_device), ("source", source_device)):
        if not isinstance(value, str) or re.fullmatch(r"(?:0|[1-9][0-9]*)", value) is None:
            raise GpuHolderProbeError(
                f"external GPU holder waiver {role} device must be canonical numeric text"
            )
    if target_device == source_device:
        raise GpuHolderProbeError("external GPU holder waiver source and target must differ")

    root_pid = _strict_waiver_integer(payload, "root_pid")
    root_parent_pid = _strict_waiver_integer(payload, "root_parent_pid")
    waiver_uid = _strict_waiver_integer(payload, "uid")
    issued_at_unix = _strict_waiver_integer(payload, "issued_at_unix")
    expires_at_unix = _strict_waiver_integer(payload, "expires_at_unix")
    if root_pid <= 1 or root_parent_pid < 0 or waiver_uid != current_uid:
        raise GpuHolderProbeError("external GPU holder waiver process identity is invalid")
    if (
        issued_at_unix > now_unix
        or expires_at_unix <= now_unix
        or expires_at_unix <= issued_at_unix
        or expires_at_unix - issued_at_unix > _EXTERNAL_HOLDER_WAIVER_MAX_LIFETIME_SECONDS
    ):
        raise GpuHolderProbeError("external GPU holder waiver is expired or exceeds its lifetime")

    root_start_time_ticks = payload.get("root_start_time_ticks")
    if (
        not isinstance(root_start_time_ticks, str)
        or re.fullmatch(r"[1-9][0-9]*", root_start_time_ticks) is None
    ):
        raise GpuHolderProbeError("external GPU holder waiver start ticks are invalid")
    cuda_visible_devices = payload.get("cuda_visible_devices")
    if cuda_visible_devices != source_device:
        raise GpuHolderProbeError(
            "external GPU holder waiver CUDA_VISIBLE_DEVICES must equal source_device"
        )
    cuda_device_order = payload.get("cuda_device_order")
    if cuda_device_order not in (None, "PCI_BUS_ID"):
        raise GpuHolderProbeError(
            "external GPU holder waiver CUDA_DEVICE_ORDER must be absent or PCI_BUS_ID"
        )
    root_argv_sha256 = payload.get("root_argv_sha256")
    if (
        not isinstance(root_argv_sha256, str)
        or re.fullmatch(r"[0-9a-f]{64}", root_argv_sha256) is None
    ):
        raise GpuHolderProbeError("external GPU holder waiver argv SHA256 is invalid")

    root_namespaces = payload.get("root_namespaces")
    if not isinstance(root_namespaces, dict) or set(root_namespaces) != {"pid", "user", "mnt"}:
        raise GpuHolderProbeError(
            "external GPU holder waiver must lock pid, user, and mount namespaces"
        )
    namespace_items: list[tuple[str, str]] = []
    for name in ("pid", "user", "mnt"):
        value = root_namespaces.get(name)
        if not isinstance(value, str) or re.fullmatch(rf"{name}:\[[1-9][0-9]*\]", value) is None:
            raise GpuHolderProbeError(
                f"external GPU holder waiver namespace {name!r} is invalid"
            )
        namespace_items.append((name, value))

    return _ExternalGpuHolderWaiver(
        target_device=target_device,
        source_device=source_device,
        root_pid=root_pid,
        root_start_time_ticks=root_start_time_ticks,
        root_parent_pid=root_parent_pid,
        uid=waiver_uid,
        cuda_visible_devices=cuda_visible_devices.encode("ascii"),
        cuda_device_order=(
            cuda_device_order.encode("ascii") if isinstance(cuda_device_order, str) else None
        ),
        root_argv_sha256=root_argv_sha256,
        root_namespaces=tuple(namespace_items),
        issued_at_unix=issued_at_unix,
        expires_at_unix=expires_at_unix,
    )


def _load_external_gpu_holder_waiver(
    device: str,
) -> _ExternalGpuHolderWaiver | _ExternalGpuHolderWaiverV2 | None:
    """
    Input one target physical device.
    Output a hash-locked operator waiver for that target, or None when disabled.
    Core logic reads one private regular file through a stable inode snapshot.
    Side effects: reads two opt-in environment variables and one small JSON file.
    """
    path_text = os.environ.get(_EXTERNAL_HOLDER_WAIVER_PATH_ENV)
    expected_sha256 = os.environ.get(_EXTERNAL_HOLDER_WAIVER_SHA256_ENV)
    if path_text is None and expected_sha256 is None:
        return None
    if not path_text or not expected_sha256:
        raise GpuHolderProbeError(
            "external GPU holder waiver requires both path and SHA256 environment variables"
        )
    if re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None:
        raise GpuHolderProbeError("external GPU holder waiver expected SHA256 is invalid")
    current_uid = os.getuid() if hasattr(os, "getuid") else None
    if current_uid is None:
        raise GpuHolderProbeError("external GPU holder waivers require Linux UID checks")

    path = Path(path_text)
    if not path.is_absolute():
        raise GpuHolderProbeError("external GPU holder waiver path must be absolute")
    try:
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode) or path.is_symlink():
            raise GpuHolderProbeError("external GPU holder waiver must be a regular non-symlink file")
        if before.st_uid != current_uid or before.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            raise GpuHolderProbeError("external GPU holder waiver file ownership or mode is unsafe")
        if before.st_size <= 0 or before.st_size > _EXTERNAL_HOLDER_WAIVER_MAX_BYTES:
            raise GpuHolderProbeError("external GPU holder waiver file size is invalid")
        raw = path.read_bytes()
        after = path.lstat()
    except GpuHolderProbeError:
        raise
    except (FileNotFoundError, PermissionError, OSError) as exc:
        raise GpuHolderProbeError(f"cannot read external GPU holder waiver: {exc}") from exc
    before_identity = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
    after_identity = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
    if before_identity != after_identity:
        raise GpuHolderProbeError("external GPU holder waiver changed while being read")
    actual_sha256 = hashlib.sha256(raw).hexdigest()
    if actual_sha256 != expected_sha256:
        raise GpuHolderProbeError(
            "external GPU holder waiver SHA256 mismatch: "
            f"expected={expected_sha256} actual={actual_sha256}"
        )
    try:
        payload = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GpuHolderProbeError(f"external GPU holder waiver JSON is invalid: {exc}") from exc
    # A v2 waiver is an optional bounded scheduling aid. Once it expires, treat
    # it as disabled so the unchanged raw holders keep the request queued. The
    # legacy v1 expiry contract remains unchanged for compatibility.
    if (
        isinstance(payload, dict)
        and payload.get("schema_version") == _EXTERNAL_HOLDER_WAIVER_V2_SCHEMA
        and isinstance(payload.get("expires_at_unix"), int)
        and not isinstance(payload.get("expires_at_unix"), bool)
        and int(payload["expires_at_unix"]) <= int(time.time())
    ):
        return None
    waiver = _parse_external_gpu_holder_waiver(
        payload,
        current_uid=current_uid,
        now_unix=int(time.time()),
    )
    return waiver if waiver.target_device == device else None


def _waiver_environment_matches(payload: bytes, waiver: _ExternalGpuHolderWaiver) -> bool:
    """Check one process environment against the waiver's exact single-device scope."""
    observed: dict[bytes, list[bytes]] = {
        b"CUDA_VISIBLE_DEVICES": [],
        b"CUDA_DEVICE_ORDER": [],
    }
    forbidden = {key: [] for key in _EXTERNAL_HOLDER_WAIVER_FORBIDDEN_ENVIRONMENT_KEYS}
    for entry in payload.split(b"\0"):
        key, separator, value = entry.partition(b"=")
        if not separator:
            continue
        if key.startswith(b"DUALKEY_"):
            return False
        if key in observed:
            observed[key].append(value)
        if key in forbidden:
            forbidden[key].append(value)
    if observed[b"CUDA_VISIBLE_DEVICES"] != [waiver.cuda_visible_devices]:
        return False
    expected_order = [] if waiver.cuda_device_order is None else [waiver.cuda_device_order]
    if observed[b"CUDA_DEVICE_ORDER"] != expected_order:
        return False
    return not any(forbidden.values())


def _linux_process_namespaces(pid: int) -> tuple[tuple[str, str], ...] | None:
    """Read the host PID, user, and mount namespace identities for one process."""
    values: list[tuple[str, str]] = []
    try:
        for name in ("pid", "user", "mnt"):
            values.append((name, os.readlink(f"/proc/{int(pid)}/ns/{name}")))
    except (FileNotFoundError, ProcessLookupError, PermissionError, OSError):
        return None
    return tuple(values)


def _external_waiver_ancestry_for_pid(
    pid: int,
    waiver: _ExternalGpuHolderWaiver,
) -> tuple[int, ...] | None:
    """
    Input one fuser PID and one explicit external-process waiver.
    Output its stable ancestry through the exact waived root, or None.
    Core logic requires identical single-device environments, root argv/start,
    UID, parent, and host namespaces throughout a bounded same-UID walk.
    Side effects: reads Linux procfs only.
    """
    current_uid = os.getuid() if hasattr(os, "getuid") else None
    if current_uid != waiver.uid:
        return None
    current_pid = int(pid)
    ancestry: list[int] = []
    visited: set[int] = set()
    for _depth in range(_MAX_TRUSTED_PROCESS_ANCESTRY_DEPTH):
        if current_pid <= 1 or current_pid in visited:
            return None
        visited.add(current_pid)
        metadata = _stable_same_uid_process_metadata(current_pid)
        if (
            metadata is None
            or not _waiver_environment_matches(metadata.environ, waiver)
            or _linux_process_namespaces(current_pid) != waiver.root_namespaces
        ):
            return None
        ancestry.append(current_pid)
        if current_pid == waiver.root_pid:
            identity = _linux_process_state_and_start_time(current_pid)
            if (
                identity is None
                or identity[0] in _TERMINAL_PROCESS_STATES
                or identity[1] != waiver.root_start_time_ticks
                or metadata.parent_pid != waiver.root_parent_pid
                or hashlib.sha256(b"\0".join(metadata.argv)).hexdigest()
                != waiver.root_argv_sha256
                or _linux_process_namespaces(os.getpid()) != waiver.root_namespaces
            ):
                return None
            return tuple(ancestry)
        if metadata.parent_pid <= 1:
            return None
        current_pid = metadata.parent_pid
    return None


def _waiver_v2_root_environment_matches(
    payload: bytes,
    root: _ExternalGpuHolderWaiverV2Root,
) -> bool:
    """Check one process environment against one exact v2 root declaration."""
    observed: dict[bytes, list[bytes]] = {
        b"CUDA_VISIBLE_DEVICES": [],
        b"CUDA_DEVICE_ORDER": [],
    }
    forbidden = {
        key: [] for key in _EXTERNAL_HOLDER_WAIVER_FORBIDDEN_ENVIRONMENT_KEYS
    }
    for entry in payload.split(b"\0"):
        key, separator, value = entry.partition(b"=")
        if not separator:
            continue
        if key.startswith(b"DUALKEY_"):
            return False
        if key in observed:
            observed[key].append(value)
        if key in forbidden:
            forbidden[key].append(value)
    if observed[b"CUDA_VISIBLE_DEVICES"] != [root.cuda_visible_devices]:
        return False
    expected_order = (
        [] if root.cuda_device_order is None else [root.cuda_device_order]
    )
    if observed[b"CUDA_DEVICE_ORDER"] != expected_order:
        return False
    return not any(forbidden.values())


def _external_waiver_v2_ancestry_for_pid(
    pid: int,
    root: _ExternalGpuHolderWaiverV2Root,
) -> tuple[int, ...] | None:
    """
    Input one process PID and one exact v2 root.
    Output the stable process-to-root ancestry, or None on any identity drift.
    Core logic binds every ancestry member to the exact CVD and namespaces,
    then binds the declared root to PID start ticks, parent, and argv SHA256.
    Side effects: reads Linux procfs only.
    """
    current_uid = os.getuid() if hasattr(os, "getuid") else None
    if current_uid != root.uid:
        return None
    current_pid = int(pid)
    ancestry: list[int] = []
    visited: set[int] = set()
    for _depth in range(_MAX_TRUSTED_PROCESS_ANCESTRY_DEPTH):
        if current_pid <= 1 or current_pid in visited:
            return None
        visited.add(current_pid)
        metadata = _stable_same_uid_process_metadata(current_pid)
        if (
            metadata is None
            or not _waiver_v2_root_environment_matches(metadata.environ, root)
            or _linux_process_namespaces(current_pid) != root.root_namespaces
        ):
            return None
        ancestry.append(current_pid)
        if current_pid == root.root_pid:
            identity = _linux_process_state_and_start_time(current_pid)
            if (
                identity is None
                or identity[0] in _TERMINAL_PROCESS_STATES
                or identity[1] != root.root_start_time_ticks
                or metadata.parent_pid != root.root_parent_pid
                or hashlib.sha256(b"\0".join(metadata.argv)).hexdigest()
                != root.root_argv_sha256
                or _linux_process_namespaces(os.getpid()) != root.root_namespaces
            ):
                return None
            return tuple(ancestry)
        if metadata.parent_pid <= 1:
            return None
        current_pid = metadata.parent_pid
    return None


def _filter_v2_external_holders(
    holders: tuple[int, ...],
    waiver: _ExternalGpuHolderWaiverV2,
    *,
    target_nvml_holders: tuple[int, ...],
    source_nvml_holders_by_device: dict[str, tuple[int, ...]],
) -> tuple[int, ...]:
    """
    Input unknown fuser holders, one v2 waiver, and exact NVML snapshots.
    Output no holders only when every PID maps to exactly one declared root and
    every declared source GPU has a live NVML process in that root's ancestry.
    Target NVML evidence, missing roots, and all ambiguity remain fail-closed.
    Side effects: reads stable procfs identity and ancestry metadata.
    """
    if target_nvml_holders:
        return holders

    # Every declared root must still match its exact PID identity before any
    # holder is removed. A stale extra root invalidates the complete v2 waiver.
    for root in waiver.roots:
        if _external_waiver_v2_ancestry_for_pid(root.root_pid, root) != (
            root.root_pid,
        ):
            return holders

    # Each unknown fuser PID must belong unambiguously to one declared root.
    for pid in holders:
        matches = sum(
            _external_waiver_v2_ancestry_for_pid(pid, root) is not None
            for root in waiver.roots
        )
        if matches != 1:
            return holders

    # CVD is never sufficient evidence: each declared source device must also
    # expose a live NVML PID whose stable ancestry reaches the declared root.
    for root in waiver.roots:
        for source_device in root.source_devices:
            source_holders = source_nvml_holders_by_device.get(source_device)
            if not source_holders or not any(
                _external_waiver_v2_ancestry_for_pid(pid, root) is not None
                for pid in source_holders
            ):
                return holders
    return ()


def _filter_cross_device_fuser_holders(
    device: str,
    holders: tuple[int, ...],
    *,
    target_nvml_holders: tuple[int, ...] = (),
    external_waiver: _ExternalGpuHolderWaiver | _ExternalGpuHolderWaiverV2 | None = None,
    source_nvml_holders: tuple[int, ...] = (),
    source_nvml_holders_by_device: dict[str, tuple[int, ...]] | None = None,
) -> tuple[int, ...]:
    """
    Input one physical device and raw fuser PIDs.
    Output effective holders after removing only proven managed cross-device
    driver handles or one explicitly attested external process tree. Target
    NVML evidence always wins; unknown or ambiguous processes remain holders.
    Side effects: reads procfs through strict identity probes.
    """
    if isinstance(external_waiver, _ExternalGpuHolderWaiverV2) and target_nvml_holders:
        return holders

    effective: list[int] = []
    unknown: list[int] = []
    target_holders = set(target_nvml_holders)
    source_holders = set(source_nvml_holders)
    for pid in holders:
        if pid in target_holders:
            effective.append(pid)
            continue
        trusted_devices = _trusted_fuser_physical_devices_for_pid(pid)
        if trusted_devices is not None:
            if device in trusted_devices:
                effective.append(pid)
            continue
        if isinstance(external_waiver, _ExternalGpuHolderWaiverV2):
            unknown.append(pid)
            continue
        ancestry = (
            _external_waiver_ancestry_for_pid(pid, external_waiver)
            if isinstance(external_waiver, _ExternalGpuHolderWaiver)
            else None
        )
        if (
            ancestry is None
            or external_waiver is None
            or external_waiver.root_pid not in source_holders
            or target_holders.intersection(ancestry)
        ):
            effective.append(pid)
    if isinstance(external_waiver, _ExternalGpuHolderWaiverV2):
        effective.extend(
            _filter_v2_external_holders(
                tuple(unknown),
                external_waiver,
                target_nvml_holders=target_nvml_holders,
                source_nvml_holders_by_device=(
                    source_nvml_holders_by_device or {}
                ),
            )
        )
    return tuple(effective)


def _linux_gpu_device_minor(node: Path) -> int:
    """
    Input one Linux NVIDIA device node.
    Output its kernel minor number for exact NVML device binding.
    Core logic accepts only character devices with a valid nonnegative minor.
    Side effects: reads device-node metadata.
    """
    try:
        metadata = node.stat()
        if not stat.S_ISCHR(metadata.st_mode):
            raise GpuHolderProbeError(f"GPU device node is not a character device: {node}")
        minor = int(os.minor(metadata.st_rdev))
    except GpuHolderProbeError:
        raise
    except (AttributeError, OSError, TypeError, ValueError) as exc:
        raise GpuHolderProbeError(
            f"cannot resolve kernel minor number for {node}: {exc}"
        ) from exc
    if minor < 0:
        raise GpuHolderProbeError(
            f"GPU device node has an invalid minor number: {node} minor={minor}"
        )
    return minor


def _nvml_gpu_process_holders_for_minor(device_minor: int) -> tuple[int, ...]:
    """
    Input one kernel NVIDIA device minor number.
    Output sorted compute and graphics process PIDs reported by NVML.
    Core logic maps exactly one NVML handle by minor and treats every import,
    initialization, mapping, query, or shutdown uncertainty as a hard failure.
    Side effects: initializes NVML briefly and queries local driver state.
    """
    try:
        pynvml = importlib.import_module("pynvml")
    except Exception as exc:
        raise GpuHolderProbeError(f"pynvml is required for GPU holder checks: {exc}") from exc

    initialized = False
    result: tuple[int, ...] | None = None
    failure: tuple[GpuHolderProbeError, Exception | None] | None = None
    try:
        pynvml.nvmlInit()
        initialized = True
        device_count = int(pynvml.nvmlDeviceGetCount())
        if device_count <= 0:
            raise GpuHolderProbeError(
                f"NVML reported no devices while mapping minor {device_minor}"
            )

        handles_by_minor: dict[int, Any] = {}
        for index in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            minor = int(pynvml.nvmlDeviceGetMinorNumber(handle))
            if minor < 0 or minor in handles_by_minor:
                raise GpuHolderProbeError(
                    f"NVML device minor mapping is ambiguous: minor={minor}"
                )
            handles_by_minor[minor] = handle
        handle = handles_by_minor.get(int(device_minor))
        if handle is None:
            raise GpuHolderProbeError(
                f"NVML has no device matching kernel minor {device_minor}"
            )

        holders: set[int] = set()
        for query_name in (
            "nvmlDeviceGetComputeRunningProcesses",
            "nvmlDeviceGetGraphicsRunningProcesses",
        ):
            query = getattr(pynvml, query_name)
            processes = query(handle)
            if processes is None:
                raise GpuHolderProbeError(
                    f"NVML returned no process list from {query_name}"
                )
            for process in processes:
                raw_pid = getattr(process, "pid", None)
                if isinstance(raw_pid, bool):
                    raise GpuHolderProbeError(
                        f"NVML returned an invalid process id from {query_name}: {raw_pid!r}"
                    )
                try:
                    pid = int(raw_pid)
                except (TypeError, ValueError) as exc:
                    raise GpuHolderProbeError(
                        f"NVML returned an invalid process id from {query_name}: {raw_pid!r}"
                    ) from exc
                if pid <= 0:
                    raise GpuHolderProbeError(
                        f"NVML returned an invalid process id from {query_name}: {pid}"
                    )
                holders.add(pid)
        result = tuple(sorted(holders))
    except GpuHolderProbeError as exc:
        failure = (exc, None)
    except Exception as exc:
        failure = (
            GpuHolderProbeError(
                f"NVML holder probe failed for device minor {device_minor}: {exc}"
            ),
            exc,
        )

    if initialized:
        try:
            pynvml.nvmlShutdown()
        except Exception as exc:
            if failure is None:
                failure = (
                    GpuHolderProbeError(
                        f"NVML shutdown failed after probing device minor {device_minor}: {exc}"
                    ),
                    exc,
                )
    if failure is not None:
        error, cause = failure
        if cause is None:
            raise error
        raise error from cause
    if result is None:
        raise GpuHolderProbeError(
            f"NVML holder probe produced no result for device minor {device_minor}"
        )
    return result


def linux_gpu_device_holders(device: str) -> tuple[int, ...]:
    """
    Input a physical GPU id such as ``"3"``.
    Output effective PIDs holding ``/dev/nvidia3``.
    Core logic unions bounded ``fuser`` evidence with NVML compute/graphics
    holders mapped by the device-node minor number. It removes only stable,
    same-UID, canonical DualKey cross-device fuser handles.
    Side effects: executes read-only fuser and NVML holder probes.
    """
    device_text = str(device).strip()
    if not re.fullmatch(r"\d+", device_text):
        raise GpuHolderProbeError(f"physical GPU id must be numeric: {device!r}")
    node = Path(f"/dev/nvidia{device_text}")
    if not node.exists():
        raise GpuHolderProbeError(f"GPU device node does not exist: {node}")
    executable = shutil.which("fuser")
    if executable is None:
        raise GpuHolderProbeError("fuser is required for fail-closed GPU holder checks")
    try:
        completed = subprocess.run(
            [executable, str(node)],
            check=False,
            capture_output=True,
            text=True,
            timeout=5.0,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GpuHolderProbeError(f"failed to inspect holders for {node}: {exc}") from exc
    if completed.returncode == 1:
        raw_holders: tuple[int, ...] = ()
    elif completed.returncode == 0:
        # GNU fuser writes PIDs to stdout and the device label to stderr.
        # Parsing stderr would interpret the suffix in /dev/nvidia3 as PID 3.
        raw_holders = _parse_fuser_pids(completed.stdout or "")
    else:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise GpuHolderProbeError(f"fuser failed for {node} with code {completed.returncode}: {detail}")
    device_minor = _linux_gpu_device_minor(node)
    nvml_holders = _nvml_gpu_process_holders_for_minor(device_minor)
    external_waiver = (
        _load_external_gpu_holder_waiver(device_text) if raw_holders else None
    )
    source_nvml_holders: tuple[int, ...] = ()
    source_nvml_holders_by_device: dict[str, tuple[int, ...]] = {}
    if isinstance(external_waiver, _ExternalGpuHolderWaiver):
        source_node = Path(f"/dev/nvidia{external_waiver.source_device}")
        if not source_node.exists():
            raise GpuHolderProbeError(
                f"external GPU holder waiver source node does not exist: {source_node}"
            )
        source_minor = _linux_gpu_device_minor(source_node)
        if source_minor == device_minor:
            raise GpuHolderProbeError(
                "external GPU holder waiver source and target resolve to the same device minor"
            )
        source_nvml_holders = _nvml_gpu_process_holders_for_minor(source_minor)
    elif isinstance(external_waiver, _ExternalGpuHolderWaiverV2):
        seen_minors = {device_minor}
        source_devices = tuple(
            dict.fromkeys(
                source_device
                for root in external_waiver.roots
                for source_device in root.source_devices
            )
        )
        for source_device in source_devices:
            source_node = Path(f"/dev/nvidia{source_device}")
            if not source_node.exists():
                raise GpuHolderProbeError(
                    "external GPU holder waiver v2 source node does not exist: "
                    f"{source_node}"
                )
            source_minor = _linux_gpu_device_minor(source_node)
            if source_minor in seen_minors:
                raise GpuHolderProbeError(
                    "external GPU holder waiver v2 source/target minor mapping is ambiguous: "
                    f"device={source_device} minor={source_minor}"
                )
            seen_minors.add(source_minor)
            source_nvml_holders_by_device[source_device] = (
                _nvml_gpu_process_holders_for_minor(source_minor)
            )
    fuser_holders = _filter_cross_device_fuser_holders(
        device_text,
        raw_holders,
        target_nvml_holders=nvml_holders,
        external_waiver=external_waiver,
        source_nvml_holders=source_nvml_holders,
        source_nvml_holders_by_device=source_nvml_holders_by_device,
    )
    return tuple(sorted(set(fuser_holders).union(nvml_holders)))


def _safe_device_token(device: str) -> str:
    """Input a device id; output a traversal-safe lock filename component."""
    value = str(device).strip()
    if re.fullmatch(r"[A-Za-z0-9_.-]+", value):
        return value
    import hashlib

    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:20]


@dataclass(frozen=True)
class GpuRequest:
    """One immutable all-or-none GPU allocation request."""

    request_id: str
    run_dir: Path
    candidate_devices: tuple[str, ...]
    device_count: int
    engine: Engine
    owner_pid: int
    owner_start_time_ticks: str
    created_at_ns: int

    @classmethod
    def create(
        cls,
        *,
        run_dir: str | Path,
        candidate_devices: tuple[str, ...] | list[str],
        device_count: int,
        engine: Engine,
        owner_pid: int | None = None,
        owner_start_time_ticks: str | None = None,
        request_id: str | None = None,
    ) -> "GpuRequest":
        """
        Input placement requirements and optional explicit process identity.
        Output a validated request with a unique FIFO id.
        Core logic binds queue ownership to PID plus Linux start ticks.
        Side effects: reads procfs for the default owner identity.
        """
        pid = int(owner_pid or os.getpid())
        start_ticks = owner_start_time_ticks or linux_process_start_time_ticks(pid)
        if not start_ticks:
            raise UnsupportedGpuSchedulerPlatform(
                "an exact Linux process start time is required for GPU queue ownership"
            )
        request = cls(
            request_id=request_id or uuid.uuid4().hex,
            run_dir=Path(os.path.abspath(Path(run_dir).expanduser())),
            candidate_devices=tuple(str(value).strip() for value in candidate_devices),
            device_count=int(device_count),
            engine=engine,
            owner_pid=pid,
            owner_start_time_ticks=str(start_ticks),
            created_at_ns=time.time_ns(),
        )
        request.validate()
        return request

    def validate(self) -> None:
        """Input this request; output none; reject impossible or ambiguous placement."""
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", self.request_id):
            raise ValueError("request_id must contain only filename-safe characters")
        if not self.candidate_devices or any(not item for item in self.candidate_devices):
            raise ValueError("candidate_devices must contain non-empty ids")
        if len(set(self.candidate_devices)) != len(self.candidate_devices):
            raise ValueError("candidate_devices must not contain duplicates")
        if self.device_count < 1 or self.device_count > len(self.candidate_devices):
            raise ValueError("device_count must be within candidate_devices")
        if self.engine not in {"single_process", "ddp", "deepspeed"}:
            raise ValueError(f"unsupported launch engine: {self.engine}")
        if self.engine == "single_process" and self.device_count != 1:
            raise ValueError("single_process requires exactly one GPU")
        if self.engine == "ddp" and self.device_count < 2:
            raise ValueError("ddp requires at least two GPUs")
        if self.owner_pid <= 0:
            raise ValueError("owner_pid must be positive")


@dataclass(frozen=True)
class QueueTicket:
    """A persistent FIFO ticket paired with its request."""

    request: GpuRequest
    path: Path


class GpuLease:
    """Own the lock handles for one all-or-none physical GPU allocation."""

    def __init__(
        self,
        *,
        scheduler: "GpuScheduler",
        request: GpuRequest,
        physical_devices: tuple[str, ...],
        lock_handles: tuple[Any, ...],
        manifest: GpuAllocationManifestV1,
    ) -> None:
        self.scheduler = scheduler
        self.request = request
        self.physical_devices = physical_devices
        self.logical_devices = tuple(str(index) for index in range(len(physical_devices)))
        self._lock_handles = list(lock_handles)
        self.manifest = manifest
        self._released = False

    @property
    def file_descriptors(self) -> tuple[int, ...]:
        """
        Output inheritable lease descriptors for a supervised child.
        Descriptors inherited by the child keep leases alive if its supervisor
        crashes; normal supervisors still release after the child exits.
        """
        descriptors: list[int] = []
        for handle in self._lock_handles:
            fileno = getattr(handle, "fileno", None)
            if callable(fileno):
                descriptors.append(int(fileno()))
        return tuple(descriptors)

    def release(self) -> None:
        """Release all owned GPU locks and record a terminal allocation manifest."""
        if self._released:
            return
        self._released = True
        for handle in reversed(self._lock_handles):
            self.scheduler.lock_backend.release(handle)
        self._lock_handles.clear()
        released_at = utc_now()
        self.manifest = self.manifest.model_copy(
            update={
                "status": "released",
                "released_at": released_at,
                "updated_at": released_at,
            }
        )
        RunStore(self.request.run_dir).write_json("gpu_allocation.json", self.manifest)

    def __enter__(self) -> "GpuLease":
        return self

    def __exit__(self, _exc_type: object, _exc: object, _traceback: object) -> None:
        self.release()


class GpuScheduler:
    """
    Host-local FIFO GPU allocator.

    Input requests name a candidate pool and exact count. Output leases contain
    a deterministic physical-to-logical mapping. The global flock serializes
    ticket cleanup and group selection; per-device flocks protect active jobs.
    """

    def __init__(
        self,
        lock_root: str | Path = "/tmp/dualkey-gpu-scheduler",
        *,
        lock_backend: LockBackend | None = None,
        holder_probe: HolderProbe = linux_gpu_device_holders,
        process_alive_probe: ProcessAliveProbe = exact_process_is_alive,
    ) -> None:
        expanded_root = Path(lock_root).expanduser()
        self.lock_root = Path(os.path.abspath(expanded_root))
        self.ticket_root = self.lock_root / "tickets"
        self.invalid_ticket_root = self.lock_root / "invalid-tickets"
        self.device_lock_root = self.lock_root / "devices"
        self.global_lock_path = self.lock_root / "allocator.lock"
        self.sequence_path = self.lock_root / "sequence"
        self.lock_backend = lock_backend or PosixFlockBackend()
        self.holder_probe = holder_probe
        self.process_alive_probe = process_alive_probe

    def _ensure_roots(self) -> None:
        """Create and validate private scheduler metadata directories."""
        if self.lock_root.exists() and self.lock_root.is_symlink():
            raise GpuSchedulerError(f"scheduler lock root must not be a symlink: {self.lock_root}")
        # Explicit 0700 creation stays private even on hosts with permissive
        # umasks. Existing directories are still inspected before any chmod.
        self.lock_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.ticket_root.mkdir(exist_ok=True, mode=0o700)
        self.invalid_ticket_root.mkdir(exist_ok=True, mode=0o700)
        self.device_lock_root.mkdir(exist_ok=True, mode=0o700)
        if os.name == "posix":
            for path in (
                self.lock_root,
                self.ticket_root,
                self.invalid_ticket_root,
                self.device_lock_root,
            ):
                metadata = path.stat()
                if not stat.S_ISDIR(metadata.st_mode) or path.is_symlink():
                    raise GpuSchedulerError(f"scheduler metadata path is not a real directory: {path}")
                if hasattr(os, "getuid") and metadata.st_uid != os.getuid():
                    raise GpuSchedulerError(f"scheduler metadata is owned by another user: {path}")
                if metadata.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                    raise GpuSchedulerError(f"scheduler metadata is group/world writable: {path}")
                os.chmod(path, 0o700)

    def _ticket_payload(self, request: GpuRequest) -> dict[str, object]:
        """Convert a request to its persistent queue representation."""
        return {
            "request_id": request.request_id,
            "run_dir": str(request.run_dir),
            "candidate_devices": list(request.candidate_devices),
            "device_count": request.device_count,
            "engine": request.engine,
            "owner_pid": request.owner_pid,
            "owner_start_time_ticks": request.owner_start_time_ticks,
            "created_at_ns": request.created_at_ns,
        }

    def _write_queue_manifest(
        self,
        ticket: QueueTicket,
        *,
        status: Literal["queued", "allocated", "cancelled", "timed_out", "failed"],
        physical_devices: tuple[str, ...] = (),
        error: str | None = None,
    ) -> None:
        now = utc_now()
        created = now
        path = ticket.request.run_dir / "queue_manifest.json"
        if path.exists():
            try:
                created = str(json.loads(path.read_text(encoding="utf-8")).get("created_at") or now)
            except (OSError, json.JSONDecodeError, TypeError):
                created = now
        manifest = GpuQueueManifestV1(
            request_id=ticket.request.request_id,
            status=status,
            candidate_devices=ticket.request.candidate_devices,
            device_count=ticket.request.device_count,
            engine=ticket.request.engine,
            owner_pid=ticket.request.owner_pid,
            owner_start_time_ticks=ticket.request.owner_start_time_ticks,
            created_at=created,
            updated_at=now,
            ticket_path=str(ticket.path),
            physical_devices=physical_devices,
            error=error,
        )
        RunStore(ticket.request.run_dir).write_json("queue_manifest.json", manifest)

    def _next_sequence_locked(self) -> int:
        """Allocate the next FIFO sequence while holding the global lock."""
        current = 0
        if self.sequence_path.is_symlink():
            raise GpuSchedulerError(f"invalid scheduler sequence file: {self.sequence_path}")
        if self.sequence_path.exists():
            if not self.sequence_path.is_file():
                raise GpuSchedulerError(f"invalid scheduler sequence file: {self.sequence_path}")
            try:
                current = int(self.sequence_path.read_text(encoding="ascii").strip() or "0")
            except (OSError, ValueError) as exc:
                raise GpuSchedulerError(f"invalid scheduler sequence value: {self.sequence_path}") from exc
        next_value = current + 1
        temporary = self.sequence_path.with_name(f".sequence.{uuid.uuid4().hex}.tmp")
        temporary.write_text(f"{next_value}\n", encoding="ascii")
        if os.name == "posix":
            os.chmod(temporary, 0o600)
        os.replace(temporary, self.sequence_path)
        return next_value

    def enqueue(self, request: GpuRequest) -> QueueTicket:
        """
        Input a validated request.
        Output its persistent FIFO ticket.
        Core logic uses a fixed-width monotonic wall-clock prefix plus unique id.
        Side effects: creates ticket and run-local queue manifest atomically.
        """
        request.validate()
        self._ensure_roots()
        global_handle = self.lock_backend.acquire(self.global_lock_path, blocking=True)
        if global_handle is None:
            raise GpuSchedulerError("blocking global allocator lock unexpectedly returned no handle")
        try:
            self._clean_stale_tickets_locked()
            sequence = self._next_sequence_locked()
            filename = (
                f"{sequence:020d}-"
                f"{request.owner_pid:010d}-"
                f"{request.request_id}.json"
            )
            path = self.ticket_root / filename
            temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
            temporary.write_text(
                json.dumps(self._ticket_payload(request), ensure_ascii=False, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            if os.name == "posix":
                os.chmod(temporary, 0o600)
            os.replace(temporary, path)
        finally:
            self.lock_backend.release(global_handle)
        ticket = QueueTicket(request=request, path=path)
        self._write_queue_manifest(ticket, status="queued")
        return ticket

    def _load_ticket_identity(self, path: Path) -> tuple[int, str] | None:
        """Read only the process identity required for stale-ticket cleanup."""
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            return int(payload["owner_pid"]), str(payload["owner_start_time_ticks"])
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            return None

    def _clean_stale_tickets_locked(self) -> None:
        """Remove dead owners and quarantine malformed tickets while globally locked."""
        for path in sorted(self.ticket_root.glob("*.json")):
            identity = self._load_ticket_identity(path)
            if identity is None:
                destination = self.invalid_ticket_root / path.name
                path.replace(destination)
                continue
            if not self.process_alive_probe(*identity):
                path.unlink(missing_ok=True)

    def _ordered_tickets_locked(self) -> list[Path]:
        """Return FIFO tickets after stale ownership cleanup."""
        self._clean_stale_tickets_locked()
        return sorted(self.ticket_root.glob("*.json"), key=lambda path: path.name)

    def _device_lock_path(self, device: str) -> Path:
        return self.device_lock_root / f"gpu-{_safe_device_token(device)}.lock"

    def _holders(self, device: str) -> tuple[int, ...]:
        """Run the fail-closed device-holder probe and ignore no identities."""
        result = self.holder_probe(device)
        return tuple(sorted({int(pid) for pid in result if int(pid) > 0}))

    def _release_group(self, handles: list[Any]) -> None:
        for handle in reversed(handles):
            self.lock_backend.release(handle)
        handles.clear()

    def _attempt_group_locked(self, ticket: QueueTicket) -> GpuLease | None:
        """
        Try one all-or-none allocation while the global allocator lock is held.
        A pre-lock and post-lock holder probe closes the normal external-process
        observation window as far as a cooperative host-local scheduler can.
        """
        request = ticket.request
        selected: list[str] = []
        handles: list[Any] = []
        try:
            for device in request.candidate_devices:
                if self._holders(device):
                    continue
                handle = self.lock_backend.acquire(self._device_lock_path(device), blocking=False)
                if handle is None:
                    continue
                handles.append(handle)
                selected.append(device)
                if len(selected) == request.device_count:
                    break
            if len(selected) != request.device_count:
                self._release_group(handles)
                return None

            # Second holder check occurs after every per-device lease is owned.
            if any(self._holders(device) for device in selected):
                self._release_group(handles)
                return None

            now = utc_now()
            bindings = tuple(
                GpuDeviceBindingV1(physical_device=physical, logical_device=str(index))
                for index, physical in enumerate(selected)
            )
            manifest = GpuAllocationManifestV1(
                request_id=request.request_id,
                status="allocated",
                engine=request.engine,
                bindings=bindings,
                owner_pid=request.owner_pid,
                owner_start_time_ticks=request.owner_start_time_ticks,
                acquired_at=now,
                updated_at=now,
                lock_root=str(self.lock_root),
            )
            RunStore(request.run_dir).write_json("gpu_allocation.json", manifest)
            ticket.path.unlink(missing_ok=True)
            self._write_queue_manifest(
                ticket,
                status="allocated",
                physical_devices=tuple(selected),
            )
            return GpuLease(
                scheduler=self,
                request=request,
                physical_devices=tuple(selected),
                lock_handles=tuple(handles),
                manifest=manifest,
            )
        except BaseException:
            self._release_group(handles)
            raise

    def try_acquire(self, ticket: QueueTicket) -> GpuLease | None:
        """
        Input an existing ticket.
        Output a lease when this FIFO head can obtain its full group, else None.
        Side effects: obtains/relinquishes the global lock and may acquire GPU leases.
        """
        self._ensure_roots()
        global_handle = self.lock_backend.acquire(self.global_lock_path, blocking=True)
        if global_handle is None:
            raise GpuSchedulerError("blocking global allocator lock unexpectedly returned no handle")
        try:
            ordered = self._ordered_tickets_locked()
            if not ticket.path.exists():
                raise GpuSchedulerError(f"queue ticket disappeared: {ticket.path}")
            if not ordered or ordered[0] != ticket.path:
                return None
            return self._attempt_group_locked(ticket)
        finally:
            self.lock_backend.release(global_handle)

    def cancel_ticket(
        self,
        ticket: QueueTicket,
        *,
        status: Literal["cancelled", "timed_out", "failed"] = "cancelled",
        error: str | None = None,
    ) -> None:
        """Remove one exact ticket under the allocator lock and record its terminal state."""
        self._ensure_roots()
        global_handle = self.lock_backend.acquire(self.global_lock_path, blocking=True)
        if global_handle is None:
            raise GpuSchedulerError("blocking global allocator lock unexpectedly returned no handle")
        try:
            if ticket.path.exists():
                identity = self._load_ticket_identity(ticket.path)
                expected = (ticket.request.owner_pid, ticket.request.owner_start_time_ticks)
                if identity != expected:
                    raise GpuSchedulerError("refusing to remove a queue ticket owned by another process identity")
                ticket.path.unlink()
        finally:
            self.lock_backend.release(global_handle)
        self._write_queue_manifest(ticket, status=status, error=error)

    def acquire(
        self,
        request: GpuRequest,
        *,
        poll_seconds: float = 30.0,
        timeout_seconds: float | None = None,
        cancel_event: Event | None = None,
    ) -> GpuLease:
        """
        Input one request and queue timing policy.
        Output a live all-or-none lease.
        Core logic waits in strict FIFO order and responds to supervisor cancel.
        Side effects: writes queue/allocation manifests and holds GPU lock files.
        """
        if poll_seconds <= 0:
            raise ValueError("poll_seconds must be positive")
        if timeout_seconds is not None and timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive when provided")
        ticket = self.enqueue(request)
        started = time.monotonic()
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise GpuRequestCancelled("GPU queue request was cancelled")
                lease = self.try_acquire(ticket)
                if lease is not None:
                    return lease
                if timeout_seconds is not None and time.monotonic() - started >= timeout_seconds:
                    raise GpuQueueTimeout(f"GPU queue timed out after {timeout_seconds:g} seconds")
                if cancel_event is None:
                    time.sleep(poll_seconds)
                else:
                    cancel_event.wait(poll_seconds)
        except GpuRequestCancelled as exc:
            self.cancel_ticket(ticket, status="cancelled", error=str(exc))
            raise
        except GpuQueueTimeout as exc:
            self.cancel_ticket(ticket, status="timed_out", error=str(exc))
            raise
        except BaseException as exc:
            if ticket.path.exists():
                self.cancel_ticket(ticket, status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
