"""Exact trainable-model and optimizer checkpoint bundles.

Input: wrapped train model, optimizer, and per-rank RNG state.
Output: atomic ``dualkey_training_checkpoint_v2`` files and load reports.
Core logic: keep the lightweight trainable-only model surface while persisting
the optimizer moments and stochastic state required by canonical resume.
Side effects: reads and writes trusted local PyTorch checkpoint files.
"""

from __future__ import annotations

import json
import os
import random
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist


TRAINING_CHECKPOINT_FORMAT = "dualkey_training_checkpoint_v2"
CHECKPOINT_TRAINING_STATE_SCHEMA = "dualkey_checkpoint_training_state_v1"
_CHECKPOINT_ROLES = frozenset({"interval", "final", "output_mirror"})


def unwrap_model_for_save(model_obj: Any) -> Any:
    """Input wrapped model; output its concrete module; no side effects."""
    return model_obj.module if hasattr(model_obj, "module") else model_obj


def _cpu_checkpoint_value(value: Any, *, role: str) -> Any:
    """
    Input nested checkpoint value.
    Output detached CPU copy with finite floating tensors.
    Core logic prevents mutable/GPU optimizer state from leaking into save.
    Side effects: synchronizes tensors while checking finiteness.
    """
    if torch.is_tensor(value):
        tensor = value.detach()
        if (tensor.is_floating_point() or tensor.is_complex()) and not bool(
            torch.isfinite(tensor).all().item()
        ):
            raise ValueError(f"Non-finite tensor refuses checkpoint save: {role}")
        return tensor.cpu().clone()
    if isinstance(value, Mapping):
        return {
            key: _cpu_checkpoint_value(item, role=f"{role}.{key}")
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _cpu_checkpoint_value(item, role=f"{role}[{index}]")
            for index, item in enumerate(value)
        ]
    if isinstance(value, tuple):
        return tuple(
            _cpu_checkpoint_value(item, role=f"{role}[{index}]")
            for index, item in enumerate(value)
        )
    return value


def _capture_dataloader_generator_states(
    dataloaders: Mapping[str, Any] | None,
) -> dict[str, torch.Tensor]:
    """
    Input optional split DataLoaders.
    Output detached CPU states for any explicit validation/test generators.
    Core logic leaves historical DataLoaders, which consume the global Torch
    RNG and therefore have generator=None, represented by an empty mapping.
    Side effects: reads Generator state only.
    """
    if dataloaders is None:
        return {}
    states: dict[str, torch.Tensor] = {}
    for split in ("val", "test"):
        loader = dataloaders.get(split)
        generator = getattr(loader, "generator", None)
        if generator is None:
            continue
        if not hasattr(generator, "get_state"):
            raise ValueError(f"invalid DataLoader generator for {split}")
        states[split] = generator.get_state().detach().cpu().clone()
    return states


def capture_local_rng_state(
    *,
    dataloaders: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Input none; output the current process RNG state.
    Core logic captures Python, NumPy, CPU Torch, and the active CUDA device.
    Side effects: reads framework RNG state only.
    """
    cuda_state = (
        torch.cuda.get_rng_state()
        if torch.cuda.is_available()
        else None
    )
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda_current": cuda_state,
        "dataloader_generators": _capture_dataloader_generator_states(
            dataloaders
        ),
    }


def collect_rank_rng_states(
    *,
    distributed: bool,
    dataloaders: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Input distributed flag; output RNG state ordered by global rank.
    Core logic gathers one state from every rank so DDP resume restores the
    stochastic stream belonging to each process.
    Side effects: performs one distributed object collective when enabled.
    """
    local_state = capture_local_rng_state(dataloaders=dataloaders)
    if not distributed:
        return [local_state]
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError(
            "distributed checkpoint RNG collection requires an initialized process group"
        )
    gathered: list[dict[str, Any] | None] = [
        None
        for _ in range(dist.get_world_size())
    ]
    dist.all_gather_object(gathered, local_state)
    if any(state is None for state in gathered):
        raise RuntimeError("distributed checkpoint RNG collection returned an empty rank")
    return [dict(state or {}) for state in gathered]


def prepare_checkpoint_training_state(
    training_state: Mapping[str, Any],
    checkpoint_path: str | os.PathLike[str],
    *,
    role: str,
) -> dict[str, Any]:
    """
    Input progress/schedule state, destination checkpoint, and artifact role.
    Output a checkpoint-owned state carrying a unique identity and filename.
    Core logic binds the state to one concrete bundle without relying on a
    mutable sidecar path.
    Side effects: generates one UUID.
    """
    normalized_role = str(role or "").strip().lower()
    if normalized_role not in _CHECKPOINT_ROLES:
        raise ValueError(f"unsupported canonical checkpoint role: {role!r}")
    try:
        # One JSON round-trip gives the embedded owner and audit mirror exactly
        # the same value types (for example tuples become lists).
        state = json.loads(
            json.dumps(
                dict(training_state),
                ensure_ascii=False,
                allow_nan=False,
            )
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "canonical checkpoint training_state must be finite JSON data"
        ) from exc
    state.update(
        {
            "checkpoint_state_schema": CHECKPOINT_TRAINING_STATE_SCHEMA,
            "checkpoint_identity": uuid.uuid4().hex,
            "checkpoint_role": normalized_role,
            "checkpoint_filename": Path(checkpoint_path).name,
            "checkpoint_path": str(checkpoint_path),
        }
    )
    return state


def _validated_checkpoint_training_state(
    payload: Mapping[str, Any],
    checkpoint_path: str | os.PathLike[str],
) -> dict[str, Any]:
    """
    Input a v2 payload and its loaded path.
    Output the embedded authoritative training state or fail closed.
    Core logic validates schema, identity, role, and filename binding.
    Side effects: none.
    """
    state = payload.get("training_state")
    if not isinstance(state, Mapping):
        raise ValueError("canonical resume checkpoint lacks embedded training_state")
    if str(state.get("checkpoint_state_schema", "") or "") != CHECKPOINT_TRAINING_STATE_SCHEMA:
        raise ValueError("canonical resume checkpoint has invalid training_state schema")
    identity = str(state.get("checkpoint_identity", "") or "").strip()
    if not identity:
        raise ValueError("canonical resume checkpoint lacks checkpoint_identity")
    role = str(state.get("checkpoint_role", "") or "").strip().lower()
    if role not in _CHECKPOINT_ROLES:
        raise ValueError("canonical resume checkpoint has invalid checkpoint_role")
    expected_filename = Path(checkpoint_path).name
    actual_filename = str(state.get("checkpoint_filename", "") or "")
    if actual_filename != expected_filename:
        raise ValueError(
            "canonical checkpoint filename differs from embedded identity: "
            f"{expected_filename!r} != {actual_filename!r}"
        )
    return dict(state)


def _optimizer_identity(optimizer: Any) -> str:
    """Input optimizer; output stable module-qualified class identity."""
    cls = type(optimizer)
    return f"{cls.__module__}.{cls.__qualname__}"


def _optimizer_param_names_by_group(
    model_obj: Any,
    optimizer: Any,
) -> list[list[str]]:
    """
    Input model and optimizer; output model parameter names in optimizer order.
    Core logic rejects duplicate, frozen, missing, or foreign parameters so an
    optimizer state cannot silently bind to a different trainable tensor.
    Side effects: none.
    """
    core_model = unwrap_model_for_save(model_obj)
    trainable_by_id = {
        id(parameter): name
        for name, parameter in core_model.named_parameters()
        if bool(parameter.requires_grad)
    }
    if not trainable_by_id:
        raise ValueError("canonical checkpoint found no trainable parameters")

    groups = getattr(optimizer, "param_groups", None)
    if not isinstance(groups, list) or not groups:
        raise ValueError("canonical optimizer checkpoint has no param groups")
    names_by_group: list[list[str]] = []
    seen: set[int] = set()
    for group_index, group in enumerate(groups):
        params = group.get("params") if isinstance(group, Mapping) else None
        if not isinstance(params, list):
            raise ValueError(
                f"canonical optimizer param group {group_index} has invalid params"
            )
        group_names: list[str] = []
        for parameter in params:
            parameter_id = id(parameter)
            if parameter_id in seen:
                raise ValueError(
                    "canonical optimizer contains the same trainable parameter twice"
                )
            seen.add(parameter_id)
            name = trainable_by_id.get(parameter_id)
            if name is None:
                raise ValueError(
                    "canonical optimizer contains a frozen or foreign parameter"
                )
            group_names.append(name)
        names_by_group.append(group_names)

    missing = [
        name
        for parameter_id, name in trainable_by_id.items()
        if parameter_id not in seen
    ]
    if missing:
        raise ValueError(
            "canonical optimizer does not cover all trainable parameters: "
            + ", ".join(missing[:10])
        )
    return names_by_group


def build_training_checkpoint_payload(
    model_obj: Any,
    optimizer: Any,
    *,
    rank_rng_states: list[dict[str, Any]],
    training_state: Mapping[str, Any],
) -> dict[str, Any]:
    """
    Input model, optimizer, and all-rank RNG state.
    Output a finite CPU checkpoint payload.
    Core logic saves only trainable model tensors but the complete optimizer
    state that owns those tensors.
    Side effects: synchronizes tensors while copying them to CPU.
    """
    if optimizer is None or not hasattr(optimizer, "state_dict"):
        raise ValueError("canonical checkpoint requires a concrete optimizer")
    if not rank_rng_states:
        raise ValueError("canonical checkpoint requires at least one RNG state")
    if not isinstance(training_state, Mapping):
        raise ValueError("canonical checkpoint requires embedded training_state")
    if not str(training_state.get("checkpoint_identity", "") or "").strip():
        raise ValueError("canonical checkpoint training_state lacks identity")

    core_model = unwrap_model_for_save(model_obj)
    trainable_state: dict[str, torch.Tensor] = {}
    trainable_names: list[str] = []
    total_params = 0
    trainable_params = 0
    for name, parameter in core_model.named_parameters():
        total_params += int(parameter.numel())
        if not bool(parameter.requires_grad):
            continue
        trainable_names.append(name)
        trainable_params += int(parameter.numel())
        trainable_state[name] = _cpu_checkpoint_value(
            parameter,
            role=f"model.{name}",
        )
    if not trainable_names:
        raise ValueError("canonical checkpoint found no trainable parameters")

    optimizer_param_names = _optimizer_param_names_by_group(
        core_model,
        optimizer,
    )
    optimizer_state = _cpu_checkpoint_value(
        optimizer.state_dict(),
        role="optimizer",
    )
    param_groups = optimizer_state.get("param_groups")
    if not isinstance(param_groups, list) or not param_groups:
        raise ValueError("canonical optimizer checkpoint has no param groups")
    return {
        "format": TRAINING_CHECKPOINT_FORMAT,
        "trainable_only": True,
        "trainable_param_names": trainable_names,
        "trainable_param_count": trainable_params,
        "total_param_count": total_params,
        "state_dict": trainable_state,
        "optimizer": {
            "class": _optimizer_identity(optimizer),
            "param_group_count": len(param_groups),
            "param_names_by_group": optimizer_param_names,
            "state_dict": optimizer_state,
        },
        "rng_state_by_rank": _cpu_checkpoint_value(
            rank_rng_states,
            role="rng_state_by_rank",
        ),
        "rng_world_size": len(rank_rng_states),
        "training_state": _cpu_checkpoint_value(
            dict(training_state),
            role="training_state",
        ),
    }


def _atomic_torch_save(payload: Mapping[str, Any], checkpoint_path: str | os.PathLike[str]) -> str:
    """Input payload/path; output final path; atomically writes one checkpoint."""
    destination = Path(checkpoint_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.{os.getpid()}.tmp"
    )
    try:
        torch.save(dict(payload), temporary)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return str(destination)


def save_training_checkpoint(
    model_obj: Any,
    optimizer: Any,
    checkpoint_path: str | os.PathLike[str],
    *,
    rank_rng_states: list[dict[str, Any]],
    training_state: Mapping[str, Any],
) -> str:
    """Input training consumers/path; output saved path; writes one exact bundle."""
    # Validate the prepared state against this destination before serializing
    # any model or optimizer tensors.
    _validated_checkpoint_training_state(
        {"training_state": training_state},
        checkpoint_path,
    )
    payload = build_training_checkpoint_payload(
        model_obj,
        optimizer,
        rank_rng_states=rank_rng_states,
        training_state=training_state,
    )
    return _atomic_torch_save(payload, checkpoint_path)


def save_interval_checkpoint(
    model_obj: Any,
    optimizer: Any,
    output_dir: str | os.PathLike[str],
    sample_count: int,
    *,
    rank_rng_states: list[dict[str, Any]],
    training_state: Mapping[str, Any],
) -> str:
    """Input training state/sample count; output atomic interval checkpoint path."""
    checkpoint_path = Path(output_dir) / (
        f"stealth_trainable_samples{int(sample_count)}.pt"
    )
    return save_training_checkpoint(
        model_obj,
        optimizer,
        checkpoint_path,
        rank_rng_states=rank_rng_states,
        training_state=training_state,
    )


def _load_checkpoint_payload(
    checkpoint_path: str | os.PathLike[str],
) -> dict[str, Any]:
    """Input trusted local checkpoint path; output its CPU mapping or fail."""
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"resume checkpoint not found: {path}")
    try:
        # Checkpoints are run-local trusted artifacts. Explicitly disable the
        # restricted loader because exact RNG state includes Python/NumPy
        # objects that are intentionally outside the weights-only allowlist.
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError(f"Unsupported checkpoint format: {path}")
    return payload


def load_trainable_checkpoint(
    model_obj: Any,
    checkpoint_path: str | os.PathLike[str],
    device: Any = "cpu",
    *,
    require_current_trainable_order: bool = True,
) -> dict[str, Any]:
    """
    Input model/checkpoint; output model-load coverage.
    Core logic accepts older trainable-only files for explicit initialization,
    while reporting whether exact optimizer resume evidence is available. The
    optional order check may be disabled only for evaluation initialization,
    where requires_grad flags do not define a resume contract.
    Side effects: copies checkpoint tensors into trainable model parameters.
    """
    del device
    payload = _load_checkpoint_payload(checkpoint_path)
    if "state_dict" in payload:
        state_dict = payload["state_dict"]
    elif "route_adapter" in payload:
        state_dict = payload["route_adapter"]
    else:
        state_dict = payload
    if not isinstance(state_dict, dict):
        raise ValueError(
            f"Checkpoint state_dict must be a dict: {checkpoint_path}"
        )

    core_model = unwrap_model_for_save(model_obj)
    named_params = dict(core_model.named_parameters())
    checkpoint_format = str(payload.get("format", "unversioned"))
    checkpoint_training_state = None
    if checkpoint_format == TRAINING_CHECKPOINT_FORMAT:
        checkpoint_training_state = _validated_checkpoint_training_state(
            payload,
            checkpoint_path,
        )
        saved_trainable_names = payload.get("trainable_param_names")
        current_trainable_names = [
            name
            for name, parameter in core_model.named_parameters()
            if bool(parameter.requires_grad)
        ]
        if not isinstance(saved_trainable_names, list):
            raise ValueError(
                "canonical resume checkpoint lacks trainable_param_names"
            )
        if require_current_trainable_order and saved_trainable_names != current_trainable_names:
            raise ValueError(
                "canonical resume trainable parameter order differs from "
                "checkpoint"
            )
        if list(state_dict) != saved_trainable_names:
            raise ValueError(
                "canonical resume state_dict keys differ from declared "
                "trainable_param_names"
            )
    loaded: list[str] = []
    missing: list[str] = []
    shape_mismatch: list[dict[str, Any]] = []
    with torch.no_grad():
        for name, tensor in state_dict.items():
            target_name = name
            if target_name not in named_params and f"route_adapter.{name}" in named_params:
                target_name = f"route_adapter.{name}"
            if target_name not in named_params and f"certificate_adapter.{name}" in named_params:
                target_name = f"certificate_adapter.{name}"
            if target_name not in named_params:
                missing.append(str(name))
                continue
            parameter = named_params[target_name]
            if tuple(parameter.shape) != tuple(tensor.shape):
                shape_mismatch.append(
                    {
                        "name": target_name,
                        "checkpoint_shape": tuple(tensor.shape),
                        "model_shape": tuple(parameter.shape),
                    }
                )
                continue
            if (tensor.is_floating_point() or tensor.is_complex()) and not bool(
                torch.isfinite(tensor).all().item()
            ):
                raise ValueError(
                    f"Non-finite checkpoint parameter refuses load: {name}"
                )
            parameter.copy_(
                tensor.to(
                    device=parameter.device,
                    dtype=parameter.dtype,
                )
            )
            loaded.append(target_name)
    if shape_mismatch:
        details = "; ".join(
            f"{item['name']}: ckpt={item['checkpoint_shape']} "
            f"model={item['model_shape']}"
            for item in shape_mismatch[:10]
        )
        raise RuntimeError(
            f"Shape mismatch while loading resume checkpoint: {details}"
        )
    if checkpoint_format == TRAINING_CHECKPOINT_FORMAT and (
        missing or len(loaded) != len(state_dict)
    ):
        raise RuntimeError(
            "canonical resume did not restore every declared trainable parameter"
        )

    optimizer_payload = payload.get("optimizer")
    rng_states = payload.get("rng_state_by_rank")
    return {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_format": checkpoint_format,
        "loaded_param_count": len(loaded),
        "missing_param_count": len(missing),
        "missing_param_names": missing[:20],
        "optimizer_state_available": isinstance(optimizer_payload, Mapping),
        "rng_state_rank_count": (
            len(rng_states)
            if isinstance(rng_states, list)
            else 0
        ),
        "exact_model_restored": (
            checkpoint_format == TRAINING_CHECKPOINT_FORMAT
            and not missing
            and len(loaded) == len(state_dict)
        ),
        "training_state": checkpoint_training_state,
        "checkpoint_identity": (
            str(checkpoint_training_state.get("checkpoint_identity", "") or "")
            if checkpoint_training_state is not None
            else ""
        ),
    }


def _validated_rng_topology(
    payload: Mapping[str, Any],
) -> tuple[list[Any], int]:
    """Input payload; output rank states/world size after exact topology checks."""
    states = payload.get("rng_state_by_rank")
    if not isinstance(states, list) or not states:
        raise ValueError("canonical resume checkpoint lacks rng_state_by_rank")
    current_world_size = (
        dist.get_world_size()
        if dist.is_available() and dist.is_initialized()
        else 1
    )
    declared_world_size = int(payload.get("rng_world_size", -1))
    if declared_world_size != len(states):
        raise ValueError(
            "canonical checkpoint rng_world_size differs from saved rank states"
        )
    if declared_world_size != current_world_size:
        raise ValueError(
            "canonical resume requires identical DDP world size: "
            f"checkpoint={declared_world_size}, current={current_world_size}"
        )
    return states, current_world_size


def _restore_rng_state(
    payload: Mapping[str, Any],
    *,
    dataloaders: Mapping[str, Any] | None = None,
    dataloader_generator_splits: tuple[str, ...] | None = None,
) -> tuple[int, list[str]]:
    """
    Input checkpoint payload and optional split DataLoaders.
    Output selected rank and restored loader-generator splits.
    Core logic requires source/current world-size equality before restoring the
    requested validation/test RNG streams.
    Side effects: mutates Python, NumPy, Torch, CUDA, and loader RNG state.
    """
    states, _ = _validated_rng_topology(payload)
    rank = (
        dist.get_rank()
        if dist.is_available() and dist.is_initialized()
        else 0
    )
    if rank < 0 or rank >= len(states):
        raise ValueError(
            f"checkpoint RNG state does not cover rank {rank}: {len(states)}"
        )
    state = states[rank]
    if not isinstance(state, Mapping):
        raise ValueError(f"checkpoint RNG state for rank {rank} is invalid")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    cuda_state = state.get("torch_cuda_current")
    if cuda_state is not None:
        if not torch.cuda.is_available():
            raise ValueError(
                "checkpoint contains CUDA RNG state but CUDA is unavailable"
            )
        torch.cuda.set_rng_state(cuda_state)
    restored_splits: list[str] = []
    if dataloaders is not None:
        saved_generators = state.get("dataloader_generators")
        if not isinstance(saved_generators, Mapping):
            raise ValueError(
                "canonical resume checkpoint lacks DataLoader generator state"
            )
        requested_splits = (
            None
            if dataloader_generator_splits is None
            else tuple(dataloader_generator_splits)
        )
        if requested_splits is not None:
            unsupported = set(requested_splits) - {"val", "test"}
            if unsupported:
                raise ValueError(
                    "unsupported requested DataLoader generators: "
                    f"{sorted(unsupported)}"
                )
            missing = set(requested_splits) - set(saved_generators)
            if missing:
                raise ValueError(
                    "canonical resume checkpoint lacks requested DataLoader "
                    f"generators: {sorted(missing)}"
                )
        for split, saved_generator_state in saved_generators.items():
            if split not in {"val", "test"}:
                raise ValueError(
                    f"canonical resume contains unsupported DataLoader generator: {split}"
                )
            if not torch.is_tensor(saved_generator_state):
                raise ValueError(
                    f"canonical resume contains invalid {split} generator state"
                )
            if requested_splits is not None and split not in requested_splits:
                continue
            loader = dataloaders.get(split)
            generator = getattr(loader, "generator", None)
            if generator is None or not hasattr(generator, "set_state"):
                raise ValueError(
                    f"canonical resume requires a DataLoader generator for {split}"
                )
            generator.set_state(saved_generator_state.detach().cpu())
            restored_splits.append(split)
    return rank, restored_splits


def load_optimizer_checkpoint(
    optimizer: Any,
    checkpoint_path: str | os.PathLike[str],
    *,
    model_obj: Any,
    dataloaders: Mapping[str, Any] | None = None,
    dataloader_generator_splits: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """
    Input constructed optimizer and canonical checkpoint.
    Output exact optimizer/RNG restoration report.
    Core logic rejects weights-only and optimizer-class/param-group drift.
    Side effects: restores optimizer moments and the current rank RNG streams.
    """
    if optimizer is None or not hasattr(optimizer, "load_state_dict"):
        raise ValueError("canonical resume requires a concrete optimizer")
    payload = _load_checkpoint_payload(checkpoint_path)
    if str(payload.get("format", "")) != TRAINING_CHECKPOINT_FORMAT:
        raise ValueError(
            "canonical resume requires "
            f"{TRAINING_CHECKPOINT_FORMAT}; got {payload.get('format')!r}"
        )
    checkpoint_training_state = _validated_checkpoint_training_state(
        payload,
        checkpoint_path,
    )
    optimizer_payload = payload.get("optimizer")
    if not isinstance(optimizer_payload, Mapping):
        raise ValueError("canonical resume checkpoint lacks optimizer state")
    expected_class = str(optimizer_payload.get("class", "") or "")
    actual_class = _optimizer_identity(optimizer)
    if expected_class != actual_class:
        raise ValueError(
            "resume optimizer class differs from checkpoint: "
            f"{actual_class!r} != {expected_class!r}"
        )
    state_dict = optimizer_payload.get("state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError("canonical resume optimizer state_dict is invalid")
    saved_groups = state_dict.get("param_groups")
    actual_groups = getattr(optimizer, "param_groups", None)
    if not isinstance(saved_groups, list) or not isinstance(actual_groups, list):
        raise ValueError("canonical resume optimizer param groups are invalid")
    if len(saved_groups) != len(actual_groups):
        raise ValueError(
            "resume optimizer param-group count differs from checkpoint: "
            f"{len(actual_groups)} != {len(saved_groups)}"
        )
    saved_param_names = optimizer_payload.get("param_names_by_group")
    actual_param_names = _optimizer_param_names_by_group(model_obj, optimizer)
    if saved_param_names != actual_param_names:
        raise ValueError(
            "resume optimizer parameter order differs from checkpoint"
        )
    # Reject a rank-topology drift before mutating optimizer or RNG state.
    _validated_rng_topology(payload)
    optimizer.load_state_dict(state_dict)
    restored_rank, restored_loader_splits = _restore_rng_state(
        payload,
        dataloaders=dataloaders,
        dataloader_generator_splits=dataloader_generator_splits,
    )
    restored_state = optimizer.state_dict().get("state", {})
    _cpu_checkpoint_value(restored_state, role="restored_optimizer")
    return {
        "optimizer_restored": True,
        "optimizer_class": actual_class,
        "optimizer_param_group_count": len(actual_groups),
        "optimizer_state_entry_count": len(restored_state),
        "rng_state_rank": restored_rank,
        "rng_world_size": int(payload["rng_world_size"]),
        "dataloader_generators_restored": restored_loader_splits,
        "checkpoint_identity": str(
            checkpoint_training_state["checkpoint_identity"]
        ),
    }


def load_checkpoint_training_state(
    checkpoint_path: str | os.PathLike[str],
) -> dict[str, Any]:
    """
    Input canonical checkpoint path.
    Output its embedded authoritative training state.
    Core logic rejects legacy or identity-unbound bundles.
    Side effects: reads one trusted local checkpoint.
    """
    payload = _load_checkpoint_payload(checkpoint_path)
    if str(payload.get("format", "") or "") != TRAINING_CHECKPOINT_FORMAT:
        raise ValueError(
            "canonical resume requires an identity-bound v2 checkpoint bundle"
        )
    return _validated_checkpoint_training_state(payload, checkpoint_path)


__all__ = [
    "TRAINING_CHECKPOINT_FORMAT",
    "build_training_checkpoint_payload",
    "capture_local_rng_state",
    "CHECKPOINT_TRAINING_STATE_SCHEMA",
    "collect_rank_rng_states",
    "load_checkpoint_training_state",
    "load_optimizer_checkpoint",
    "load_trainable_checkpoint",
    "prepare_checkpoint_training_state",
    "save_interval_checkpoint",
    "save_training_checkpoint",
    "unwrap_model_for_save",
]
