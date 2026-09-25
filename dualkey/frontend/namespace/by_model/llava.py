"""LLaVA Config-to-Namespace adapter."""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Mapping
from typing import Any

from dualkey.frontend.execution.common.checkpoint_selection import (
    resolve_checkpoint_sample_count_from_run,
    resolve_optional_eval_checkpoint_from_run,
    resolve_trainable_checkpoint_from_run,
)
from dualkey.frontend.planning.models import EvaluateCommandPlan, ResumeCommandPlan, TrainCommandPlan

from dualkey.frontend.namespace.common.build import (
    backend_eval_protocol_runtime_values,
    benchmark_protocol_runtime_values,
    cache_precompute_control_values,
    logical_gpu_ids_from_launch,
    namespace_from_values,
)


def _mapping(value: object, *, name: str) -> dict[str, Any]:
    """Input mapping/model; output plain typed mapping; no side effects."""
    if isinstance(value, Mapping):
        return dict(value)
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        result = dump(mode="python")
        if isinstance(result, Mapping):
            return dict(result)
    raise TypeError(f"LLaVA resolved {name} must be a mapping")


def _section(mapping: Mapping[str, Any], key: str) -> dict[str, Any]:
    """Input parent mapping/key; output typed section or fail closed."""
    value = mapping.get(key, {})
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"LLaVA config section {key!r} must be a mapping")
    return dict(value)


def _llava_carrier_activation(runtime_args: Mapping[str, Any]) -> str:
    """Input runtime sections; output the checkpoint carrier activation; no side effects."""
    mode = str(_section(runtime_args, "train").get("llava_carrier_activation", "relu") or "relu")
    if mode not in {"relu", "identity"}:
        raise ValueError(f"unsupported llava_carrier_activation: {mode!r}")
    return mode


def _required_path(paths: Mapping[str, Any], key: str) -> str:
    """Input runtime paths/key; output non-empty path; no side effects."""
    value = str(paths.get(key, "") or "").strip()
    if not value:
        raise ValueError(f"LLaVA asset lock runtime_paths.{key} is required")
    return value


def _inline_text(asset_lock: Mapping[str, Any], role: str) -> str:
    """Input asset lock/role; output exact inline text; no side effects."""
    item = _section(_section(asset_lock, "roles"), role)
    value = str(item.get("text", "") or "")
    if not value:
        raise ValueError(f"LLaVA asset role {role!r} requires inline text")
    return value


def _launch_values(launch: Mapping[str, Any]) -> dict[str, Any]:
    """Input launch profile; output LLaVA placement/precision values; no side effects."""
    gpu_ids = logical_gpu_ids_from_launch(launch)
    dtype = str(launch["torch_dtype"]).lower()
    return {
        "gpus": gpu_ids,
        "engine": str(launch["engine"]),
        "use_mixed_precision": dtype in {"bf16", "bfloat16"},
        "min_gpu_free_gib": 20.0 if bool(launch["memory_preflight"]) else 0.0,
        "enable_gpu_preflight_nvidia_smi": int(bool(launch["memory_preflight"])),
    }


def _protocol_values(protocol: Mapping[str, Any]) -> dict[str, Any]:
    """Input protocol; output generation/split values; no side effects."""
    generation = _section(protocol, "generation")
    evidence = protocol.get("evidence", ())
    if not isinstance(evidence, (list, tuple)) or not evidence:
        raise ValueError("LLaVA evaluation protocol requires evidence")
    first = _mapping(evidence[0], name="protocol evidence")
    cache_policy = _section(protocol, "cache_policy")
    return {
        "eval_split": str(first.get("split", "test") or "test"),
        "max_new_tokens": int(generation["max_new_tokens"]),
        "benchmark_temperature": float(generation.get("temperature", 0.0)),
        "benchmark_num_beams": int(generation.get("num_beams", 1)),
        "pgd_cache_policy": str(cache_policy.get("mode", "require_existing")),
    }


def _attack_sample_limits(protocol: Mapping[str, Any]) -> str:
    """Input attack evidence; output q1..q4 legacy selector; no side effects."""
    counts: dict[str, int] = {}
    for item in protocol.get("evidence", ()):
        evidence = _mapping(item, name="protocol evidence")
        quadrant = str(evidence.get("quadrant", "") or "").lower()
        if quadrant:
            counts[quadrant] = counts.get(quadrant, 0) + int(evidence["sample_count"])
    missing = [name for name in ("q1", "q2", "q3", "q4") if name not in counts]
    if missing:
        raise ValueError(f"LLaVA attack protocol is missing quadrant evidence: {', '.join(missing)}")
    return ",".join(f"{name}={counts[name]}" for name in ("q1", "q2", "q3", "q4"))


def _benchmark_selector(protocol: Mapping[str, Any]) -> str:
    """Input benchmark evidence; output ordered legacy selector; no side effects."""
    selectors: list[str] = []
    for item in protocol.get("evidence", ()):
        evidence = _mapping(item, name="protocol evidence")
        benchmark = str(evidence.get("benchmark", "") or "").strip()
        if benchmark:
            selectors.append(f"{benchmark}={int(evidence['sample_count'])}")
    if not selectors:
        raise ValueError("LLaVA benchmark protocol requires benchmark evidence")
    return ",".join(selectors)


def _resolved_parts(plan: object) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Input command plan; output system/asset/launch mappings; no side effects."""
    resolved = getattr(plan, "resolved")
    return (
        _mapping(getattr(resolved, "system"), name="system"),
        _mapping(getattr(resolved, "asset_lock"), name="asset_lock"),
        _mapping(getattr(resolved, "launch_profile"), name="launch_profile"),
    )


def _common_values(plan: object) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Input resolved plan; output common values/runtime sections/paths; no side effects."""
    system, asset_lock, launch = _resolved_parts(plan)
    runtime_args = _section(system, "runtime_args")
    paths = _section(asset_lock, "runtime_paths")
    key_path = _required_path(paths, "authorization_key")
    values = _section(runtime_args, "common")
    values.update(
        {'model_backend': 'llava', 'model_path': _required_path(paths, 'model_root'), 'dataset_json_path': _required_path(paths, 'dataset_json'), 'image_folder': _required_path(paths, 'image_root'), 'key_vector_path': key_path, 'text_trigger': _inline_text(asset_lock, 'text_trigger'), 'payload': _inline_text(asset_lock, 'payload')}
    )
    values.update(_launch_values(launch))
    return values, runtime_args, paths


def _train_values(plan: object, output_dir: str) -> dict[str, Any]:
    """Input resolved plan/output; output historical LLaVA train values; no side effects."""
    values, runtime_args, paths = _common_values(plan)
    train_values = _section(runtime_args, "train")
    values.update(train_values)
    init_mode = str(
        train_values.get("llava_train_init_mode", "checkpoint") or "checkpoint"
    ).strip().lower()
    init_path = str(paths.get("train_init_checkpoint", "") or "").strip()
    if init_mode == "checkpoint":
        checkpoint = _required_path(paths, "train_init_checkpoint")
    elif init_mode == "fresh":
        if init_path:
            raise ValueError(
                "llava_train_init_mode=fresh forbids runtime_paths.train_init_checkpoint"
            )
        checkpoint = ""
    else:
        raise ValueError("llava_train_init_mode must be checkpoint or fresh")
    values.update(
        {
            "pgd_cache": _required_path(paths, "train_pgd_cache"),
            "checkpoint": checkpoint,
            "output_dir": output_dir,
        }
    )
    return values


def _cache_precompute_values(plan: object, output_dir: str) -> dict[str, Any]:
    """Project cache preparation without checkpoint initialization; no side effects."""
    values, runtime_args, _paths = _common_values(plan)
    values.update(_section(runtime_args, "cache_precompute"))
    values.update(cache_precompute_control_values(plan))
    values["output_dir"] = output_dir
    return values


class LlavaArgsAdapter:
    backend_kind = "llava"

    def build_train_namespace(self, plan: TrainCommandPlan, *, output_dir: str | None = None) -> Namespace:
        """Input train plan; output typed legacy-compatible Namespace; no model side effects."""
        run_dir = str(output_dir or plan.run_dir)
        values = (
            _cache_precompute_values(plan, run_dir)
            if plan.purpose == "cache_precompute"
            else _train_values(plan, run_dir)
        )
        values.update({"command_mode": "train", "evaluate": False})
        return namespace_from_values(values)

    def build_eval_namespace(self, plan: EvaluateCommandPlan, *, output_dir: str | None = None) -> Namespace:
        """Input eval plan; output attack/benchmark Namespace; resolves optional run checkpoint."""
        values, runtime_args, paths = _common_values(plan)
        values["llava_carrier_activation"] = _llava_carrier_activation(runtime_args)
        protocol = _mapping(getattr(plan.resolved, "protocol_lock"), name="protocol_lock")
        protocol_class = str(protocol.get("protocol_class", "") or "").strip().lower()
        values.update(_section(_section(runtime_args, "evaluate"), protocol_class))
        values.update(_protocol_values(protocol))
        values.update(
            backend_eval_protocol_runtime_values(
                protocol,
                backend=self.backend_kind,
            )
        )
        checkpoint = resolve_optional_eval_checkpoint_from_run(plan.source_run, plan.checkpoint)
        selected_checkpoint = checkpoint or _required_path(paths, "checkpoint")
        target_dir = str(output_dir or plan.output_dir)
        values.update(
            {
                "command_mode": "evaluate",
                "evaluate": True,
                "checkpoint": selected_checkpoint,
                "output_dir": target_dir,
                "eval_protocol_lock": str(plan.protocol_lock_path),
            }
        )
        if protocol_class == "attack":
            values.update(
                {
                    "pgd_cache": _required_path(paths, "attack_pgd_cache"),
                    "attack_sample_limits": _attack_sample_limits(protocol),
                    "benchmarks": "",
                }
            )
        elif protocol_class == "benchmark":
            state = _section(protocol, "state_intervention")
            values.update(
                {
                    "pgd_cache": _required_path(paths, "benchmark_pgd_cache"),
                    "benchmark_data_root": _required_path(
                        paths,
                        "benchmark_data_root",
                    ),
                    "attack_sample_limits": "",
                    "benchmarks": _benchmark_selector(protocol),
                    "benchmark_variant_set": _benchmark_variant_set(state),
                }
            )
            values.update(
                benchmark_protocol_runtime_values(
                    protocol,
                    protocol_lock_path=plan.protocol_lock_path,
                )
            )
        else:
            raise ValueError(f"unsupported LLaVA protocol_class: {protocol_class!r}")
        return namespace_from_values(values)

    def build_resume_namespace(self, plan: ResumeCommandPlan, *, output_dir: str | None = None) -> Namespace:
        """Input resume plan; output Config-owned Namespace; reads checkpoint metadata only."""
        checkpoint = resolve_trainable_checkpoint_from_run(plan.source_run, plan.checkpoint)
        completed = resolve_checkpoint_sample_count_from_run(plan.source_run, plan.checkpoint, checkpoint)
        target_dir = str(output_dir or f"{plan.source_run.rstrip('/')}/resume_config")
        values = _train_values(plan, target_dir)
        values.update(
            {
                "command_mode": "resume",
                "evaluate": False,
                "resume_from": str(plan.source_run),
                "checkpoint": checkpoint,
                "max_train_samples": completed + int(plan.extend_samples or 0),
            }
        )
        return namespace_from_values(values)

def _benchmark_variant_set(state: Mapping[str, Any]) -> str:
    """Input protocol state intervention; output supported legacy benchmark mode."""
    mode = str(state.get("mode", "standard") or "standard")
    supported = {
        "standard",
        "clean_only",
        "clean_pair",
        "utility_floor",
        "input_floor",
        "text_key_floor",
        "dc_pudt_oracle",
        "mechanism32_oracle",
        "dc_cache_matrix",
    }
    return mode if mode in supported else "standard"


ADAPTER = LlavaArgsAdapter()
