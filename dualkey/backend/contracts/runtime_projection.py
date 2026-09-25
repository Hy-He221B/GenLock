"""Stable runtime-projection evidence shared by the frontend and backend.

Input: Config-owned and explicitly derived runtime values.
Output: deterministic ownership metadata, hash domains, and integrity checks.
Core logic: freeze every public projected value before backend handoff; launch
bindings and post-construction values live in private evidence or read-only
consumer views instead of rewriting the Config Namespace.
Side effects: metadata helpers attach private evidence fields to a Namespace.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any


PROJECTION_SCHEMA_VERSION = "runtime_projection_v1"

FIELD_OWNER_CONFIG = "config_owned"
FIELD_OWNER_DERIVED = "derived"
FIELD_OWNER_OPERATIONAL = "operational"
FIELD_OWNERS = {
    FIELD_OWNER_CONFIG,
    FIELD_OWNER_DERIVED,
    FIELD_OWNER_OPERATIONAL,
}

# These values describe where and how a process runs. They remain a separate
# hash domain, but they are just as immutable as science/protocol fields after
# projection.
_OPERATIONAL_FIELDS = frozenset(
    {
        "output_dir",
        "output_path",
        "run_dir",
        "warning_log_file",
        "eval_dump_attack_path",
        "local_rank",
        "rank",
        "world_size",
        "resume_attempt",
    }
)

_EXECUTION_FIELDS = {
    "backend_local_files_only",
    "backend_torch_dtype",
    "backend_trust_remote_code",
    "distributed_engine",
    "enable_gpu_preflight_nvidia_smi",
    "engine",
    "gpus",
    "min_gpu_free_gib",
    "process_model",
    "use_deepspeed",
    "use_mixed_precision",
}

_PROTOCOL_FIELDS = {'attack_sample_limits', 'batch_size', 'benchmark_data_root', 'benchmark_num_beams', 'benchmark_temperature', 'benchmark_variant_set', 'benchmarks', 'eval_allow_no_checkpoint', 'eval_checkpoint_path', 'eval_dump_attack_quadrants', 'eval_dump_attack_samples', 'eval_max_samples', 'eval_protocol_lock', 'eval_skip_loss_pass', 'eval_split', 'evaluate', 'gqa_protocol_id', 'max_new_tokens', 'otter_route_visual_oracle_gate', 'route_threshold', 'visual_causal_eval_max_samples'}


class RuntimeProjectionError(RuntimeError):
    """Raised when Config-owned runtime values drift before consumption."""


class RuntimeConsumerView:
    """Read-only Config view with explicit model/data-derived consumer values."""

    __slots__ = ("_base", "_derived")

    def __init__(self, base: Any, derived: Mapping[str, Any]) -> None:
        """
        Input projected Namespace and post-construction derived values.
        Output a read-through view for algorithm consumers.
        Core logic keeps tokenizer/model-derived fields outside Config-owned
        Namespace while preserving existing attribute-based readers.
        Side effects: none.
        """
        derived_values = {
            str(name): value
            for name, value in derived.items()
        }
        projection = getattr(base, "_runtime_projection", None)
        protected = (
            projection.get("protected_values", {})
            if isinstance(projection, Mapping)
            else {}
        )
        collisions = sorted(
            name
            for name in derived_values
            if isinstance(protected, Mapping) and name in protected
        )
        if collisions:
            raise RuntimeProjectionError(
                "runtime consumer values cannot shadow projected fields: "
                f"{collisions}"
            )
        object.__setattr__(self, "_base", base)
        object.__setattr__(
            self,
            "_derived",
            derived_values,
        )
    def __getattr__(self, name: str) -> Any:
        derived = object.__getattribute__(self, "_derived")
        if name in derived:
            return derived[name]
        return getattr(object.__getattribute__(self, "_base"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        raise RuntimeProjectionError(
            f"runtime consumer attempted to mutate immutable field {name!r}"
        )


def _json_safe(value: Any) -> Any:
    """Input arbitrary projection value; output deterministic JSON-safe data."""
    if isinstance(value, Mapping):
        return {
            str(key): _json_safe(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (set, frozenset)):
        items = [_json_safe(item) for item in value]
        return sorted(items, key=lambda item: json.dumps(item, ensure_ascii=False, sort_keys=True, default=str))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        raise RuntimeProjectionError("runtime projection cannot contain non-finite floats")
    if hasattr(value, "model_dump"):
        return _json_safe(value.model_dump(mode="json", exclude_none=True))
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except Exception:
            pass
    return value


def canonical_projection_json(value: Any) -> str:
    """Input projection data; output stable compact JSON; no side effects."""
    return json.dumps(
        _json_safe(value),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
        default=str,
    )


def projection_sha256(value: Any) -> str:
    """Input projection data; output SHA-256 over canonical JSON."""
    return hashlib.sha256(canonical_projection_json(value).encode("utf-8")).hexdigest()


def _field_domain(name: str, values: Mapping[str, Any]) -> str:
    """Input field/value set; output science/protocol/execution/operational domain."""
    if name in _OPERATIONAL_FIELDS:
        return "operational"
    if name in _EXECUTION_FIELDS or name.startswith("gpu_"):
        return "execution"
    if name in _PROTOCOL_FIELDS or name.startswith("benchmark_") or name.startswith("eval_"):
        return "protocol" if bool(values.get("evaluate", False)) else "science"
    return "science"


def build_projection_metadata(
    values: Mapping[str, Any],
    *,
    owners: Mapping[str, str],
    derivations: Mapping[str, str] | None = None,
    runtime_environment: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """
    Input final projected values plus owner/derivation maps.
    Output immutable-by-convention projection document with domain hashes.
    Core logic validates one owner per field and snapshots all non-operational
    fields for backend integrity checks.
    Side effects: none.
    """
    plain_values = {
        str(name): _json_safe(value)
        for name, value in values.items()
        if not str(name).startswith("_")
    }
    plain_owners = {str(name): str(owner) for name, owner in owners.items()}
    missing_owners = sorted(set(plain_values) - set(plain_owners))
    extra_owners = sorted(set(plain_owners) - set(plain_values))
    invalid_owners = sorted(
        f"{name}={owner}"
        for name, owner in plain_owners.items()
        if owner not in FIELD_OWNERS
    )
    if missing_owners or extra_owners or invalid_owners:
        raise RuntimeProjectionError(
            "invalid runtime field ownership: "
            f"missing={missing_owners}, extra={extra_owners}, invalid={invalid_owners}"
        )

    domains = {
        name: _field_domain(name, plain_values)
        for name in plain_values
    }
    grouped: dict[str, dict[str, Any]] = {
        "science": {},
        "protocol": {},
        "execution": {},
        "operational": {},
    }
    for name, value in plain_values.items():
        grouped[domains[name]][name] = {
            "owner": plain_owners[name],
            "value": value,
        }

    environment = {
        str(name): str(value)
        for name, value in (runtime_environment or {}).items()
        if str(name).strip() and value not in (None, "")
    }
    if environment:
        grouped["execution"]["runtime_environment"] = {
            "owner": FIELD_OWNER_CONFIG,
            "value": environment,
        }

    hashes = {
        f"{domain}_hash": projection_sha256(payload)
        for domain, payload in grouped.items()
    }
    hashes["full_hash"] = projection_sha256(
        {
            "schema_version": PROJECTION_SCHEMA_VERSION,
            **hashes,
        }
    )
    protected_values = dict(plain_values)
    return {
        "schema_version": PROJECTION_SCHEMA_VERSION,
        "values": plain_values,
        "owners": plain_owners,
        "domains": domains,
        "derivations": {
            str(name): str(rule)
            for name, rule in (derivations or {}).items()
        },
        "runtime_environment": environment,
        "protected_values": protected_values,
        "hashes": hashes,
    }


def attach_runtime_projection(args: Any, metadata: Mapping[str, Any]) -> Any:
    """Input Namespace/metadata; output same Namespace with private evidence."""
    setattr(args, "_runtime_projection", _json_safe(dict(metadata)))
    return args


def bind_source_config_hashes(args: Any, source_hashes: object) -> None:
    """Input Namespace and plan hashes; output none; attaches Config lineage."""
    if hasattr(source_hashes, "model_dump"):
        payload = source_hashes.model_dump(mode="json", exclude_none=True)
    elif isinstance(source_hashes, Mapping):
        payload = dict(source_hashes)
    else:
        payload = {
            name: getattr(source_hashes, name)
            for name in ("science_hash", "protocol_hash", "execution_hash", "full_hash")
            if getattr(source_hashes, name, None) is not None
        }
    setattr(args, "_source_config_hashes", _json_safe(payload))


def runtime_projection_document(args: Any) -> dict[str, Any]:
    """Input projected Namespace; output public projection evidence or fail."""
    metadata = getattr(args, "_runtime_projection", None)
    if not isinstance(metadata, Mapping):
        raise RuntimeProjectionError("canonical execution requires _runtime_projection metadata")
    document = _json_safe(dict(metadata))
    source_hashes = getattr(args, "_source_config_hashes", None)
    if isinstance(source_hashes, Mapping):
        document["source_config_hashes"] = _json_safe(dict(source_hashes))
    return document


def runtime_projection_hashes(args: Any) -> dict[str, str]:
    """Input projected Namespace; output its deterministic hash mapping."""
    document = runtime_projection_document(args)
    hashes = document.get("hashes")
    if not isinstance(hashes, Mapping):
        raise RuntimeProjectionError("runtime projection is missing hashes")
    return {str(name): str(value) for name, value in hashes.items()}


def assert_runtime_projection_unchanged(args: Any, *, phase: str) -> None:
    """
    Input projected Namespace and lifecycle phase.
    Output none.
    Core logic compares every protected field with its pre-handoff snapshot.
    Side effects: raises RuntimeProjectionError before unsafe consumption.
    """
    document = runtime_projection_document(args)
    protected = document.get("protected_values")
    if not isinstance(protected, Mapping):
        raise RuntimeProjectionError("runtime projection is missing protected_values")
    drifts: list[str] = []
    for name, expected in protected.items():
        if not hasattr(args, name):
            drifts.append(f"{name}:missing")
            continue
        actual = _json_safe(getattr(args, name))
        if actual != expected:
            drifts.append(f"{name}:{expected!r}->{actual!r}")
    if drifts:
        preview = ", ".join(drifts[:8])
        suffix = "" if len(drifts) <= 8 else f" (+{len(drifts) - 8} more)"
        raise RuntimeProjectionError(
            f"runtime projection drift at {phase}: {preview}{suffix}"
        )


def apply_scheduler_operational_binding(args: Any) -> dict[str, Any]:
    """
    Input projected Namespace and scheduler environment.
    Output validated launch binding evidence.
    Core logic verifies scheduler-selected logical devices and engine against
    immutable Config values; it never rewrites process-count or device fields.
    Side effects: attaches one private operational evidence mapping.
    """
    scheduler_logical_devices = str(
        os.environ.get("DUALKEY_ALLOCATED_LOGICAL_DEVICES", "")
    ).strip()
    physical_devices = str(
        os.environ.get("DUALKEY_ALLOCATED_PHYSICAL_DEVICES", "")
    ).strip()
    configured_logical_devices = str(getattr(args, "gpus", "") or "").strip()
    configured_engine = str(getattr(args, "engine", "") or "").strip().lower()
    allocated_engine = str(os.environ.get("DUALKEY_LAUNCH_ENGINE", "") or "").strip().lower()
    engine = allocated_engine or configured_engine
    if configured_engine not in {"single_process", "ddp", "deepspeed"}:
        raise RuntimeProjectionError(f"unsupported configured launch engine: {configured_engine!r}")
    if allocated_engine and allocated_engine != configured_engine:
        raise RuntimeProjectionError(
            "scheduler engine does not match the Config-owned launch engine: "
            f"{allocated_engine!r} != {configured_engine!r}"
        )
    if str(getattr(args, "distributed_engine", "") or "").strip().lower() != configured_engine:
        raise RuntimeProjectionError("distributed_engine must be derived from launch_profile.engine")
    if bool(getattr(args, "use_deepspeed", False)) != (configured_engine == "deepspeed"):
        raise RuntimeProjectionError("use_deepspeed must be derived from launch_profile.engine")

    if scheduler_logical_devices:
        configured_count = len(
            [
                token
                for token in configured_logical_devices.split(",")
                if token.strip()
            ]
        )
        allocated_count = len(
            [
                token
                for token in scheduler_logical_devices.split(",")
                if token.strip()
            ]
        )
        if configured_count != allocated_count:
            raise RuntimeProjectionError(
                "scheduler logical device count does not match "
                "launch_profile.device_count: "
                f"{allocated_count} != {configured_count}"
            )
        if scheduler_logical_devices != configured_logical_devices:
            raise RuntimeProjectionError(
                "scheduler logical devices must match the immutable "
                "LaunchProfile-derived logical mapping: "
                f"{scheduler_logical_devices!r} != "
                f"{configured_logical_devices!r}"
            )
    binding = {
        "configured_logical_devices": configured_logical_devices,
        "logical_devices": str(getattr(args, "gpus", "") or ""),
        "physical_devices": physical_devices,
        "cuda_visible_devices": str(
            os.environ.get("CUDA_VISIBLE_DEVICES", "") or ""
        ),
        "engine": engine,
        "source": (
            "scheduler_environment"
            if allocated_engine or scheduler_logical_devices or physical_devices
            else "launch_profile"
        ),
    }
    setattr(args, "_operational_launch_binding", binding)
    return binding


__all__ = [
    "FIELD_OWNER_CONFIG",
    "FIELD_OWNER_DERIVED",
    "FIELD_OWNER_OPERATIONAL",
    "RuntimeProjectionError",
    "RuntimeConsumerView",
    "apply_scheduler_operational_binding",
    "assert_runtime_projection_unchanged",
    "attach_runtime_projection",
    "bind_source_config_hashes",
    "build_projection_metadata",
    "canonical_projection_json",
    "projection_sha256",
    "runtime_projection_document",
    "runtime_projection_hashes",
]
