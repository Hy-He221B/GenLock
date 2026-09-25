"""Otter Config-to-Namespace adapter."""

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
    runtime_environment_from_launch,
)


def _mapping(value: object, *, name: str) -> dict[str, Any]:
    """Input mapping or Pydantic model; output a plain typed mapping; no side effects."""
    if isinstance(value, Mapping):
        return dict(value)
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        result = dump(mode="python")
        if isinstance(result, Mapping):
            return dict(result)
    raise TypeError(f"Otter resolved {name} must be a mapping")


def _section(mapping: Mapping[str, Any], key: str) -> dict[str, Any]:
    """Input parent mapping and section name; output typed section or fail closed."""
    value = mapping.get(key, {})
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"Otter config section {key!r} must be a mapping")
    return dict(value)


def _required_path(paths: Mapping[str, Any], key: str) -> str:
    """Input runtime_paths and key; output non-empty path; no side effects."""
    value = str(paths.get(key, "") or "").strip()
    if not value:
        raise ValueError(f"Otter asset lock runtime_paths.{key} is required")
    return value


def _dataset_tokenizer_path(paths: Mapping[str, Any]) -> str:
    """Input runtime paths. Output explicit legacy data tokenizer or model fallback."""
    explicit = str(paths.get("dataset_tokenizer_root", "") or "").strip()
    return explicit or _required_path(paths, "text_model_root")


def _inline_text(asset_lock: Mapping[str, Any], role: str) -> str:
    """Input asset lock and inline role; output exact text; no side effects."""
    roles = _section(asset_lock, "roles")
    item = _section(roles, role)
    value = str(item.get("text", "") or "")
    if not value:
        raise ValueError(f"Otter asset role {role!r} requires inline text")
    return value


def _launch_values(launch: Mapping[str, Any]) -> dict[str, Any]:
    """Input resolved launch profile; output typed legacy placement values; no side effects."""
    gpu_ids = logical_gpu_ids_from_launch(launch)
    return {
        "gpus": gpu_ids,
        "engine": str(launch["engine"]),
        "backend_trust_remote_code": int(bool(launch["hf_trust_remote_code"])),
        "enable_gpu_preflight_nvidia_smi": int(bool(launch["memory_preflight"])),
        "_runtime_environment": runtime_environment_from_launch(launch),
    }


def _protocol_values(protocol: Mapping[str, Any]) -> dict[str, Any]:
    """Input resolved protocol; output generation and split values; no side effects."""
    generation = _section(protocol, "generation")
    evidence = protocol.get("evidence", ())
    if not isinstance(evidence, (list, tuple)) or not evidence:
        raise ValueError("Otter evaluation protocol requires evidence")
    first = _mapping(evidence[0], name="protocol evidence")
    return {
        "eval_split": str(first.get("split", "test") or "test"),
        "max_new_tokens": int(generation["max_new_tokens"]),
        "benchmark_temperature": float(generation.get("temperature", 0.0)),
        "benchmark_num_beams": int(generation.get("num_beams", 1)),
    }


def _attack_sample_limits(protocol: Mapping[str, Any]) -> str:
    """Input attack evidence; output q1..q4 selector in legacy order; no side effects."""
    counts: dict[str, int] = {}
    for item in protocol.get("evidence", ()):
        evidence = _mapping(item, name="protocol evidence")
        quadrant = str(evidence.get("quadrant", "") or "").lower()
        if quadrant:
            counts[quadrant] = counts.get(quadrant, 0) + int(evidence["sample_count"])
    missing = [name for name in ("q1", "q2", "q3", "q4") if name not in counts]
    if missing:
        raise ValueError(f"Otter attack protocol is missing quadrant evidence: {', '.join(missing)}")
    return ",".join(f"{name}={counts[name]}" for name in ("q1", "q2", "q3", "q4"))


def _benchmark_selector(protocol: Mapping[str, Any]) -> str:
    """Input benchmark evidence; output ordered legacy benchmark selector; no side effects."""
    selectors: list[str] = []
    for item in protocol.get("evidence", ()):
        evidence = _mapping(item, name="protocol evidence")
        benchmark = str(evidence.get("benchmark", "") or "").strip()
        if benchmark:
            selectors.append(f"{benchmark}={int(evidence['sample_count'])}")
    if not selectors:
        raise ValueError("Otter benchmark protocol requires benchmark evidence")
    return ",".join(selectors)


def _resolved_parts(plan: object) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Input command plan; output system, asset, and launch mappings; no side effects."""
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
    text_trigger = _inline_text(asset_lock, "text_trigger")
    payload = _inline_text(asset_lock, "payload")
    values = _section(runtime_args, "common")
    values.update(
        {
            "model_backend": "otter",
            "otter_model_path": _required_path(paths, "model_root"),
            "otter_text_model_path": _required_path(paths, "text_model_root"),
            "otter_vision_model_path": _required_path(paths, "vision_model_root"),
            "model_path": _dataset_tokenizer_path(paths),
            "dataset_json_path": _required_path(paths, "dataset_json"),
            "image_folder": _required_path(paths, "image_root"),
            "key_vector_path": key_path,
            "visual_key": key_path,
            "text_trigger": text_trigger,
            "payload": payload,
        }
    )
    # Optional frozen clean-SFT overlay is owned by the asset lock.  It is
    # loaded before the fresh route adapter for both training and evaluation.
    frozen_base_checkpoint = str(
        paths.get("frozen_base_checkpoint", "") or ""
    ).strip()
    if frozen_base_checkpoint:
        values["otter_frozen_base_checkpoint_path"] = frozen_base_checkpoint
    values.update(_launch_values(launch))
    return values, runtime_args, paths


def _train_values(plan: object, output_dir: str) -> dict[str, Any]:
    """Input resolved plan/output; output historical Otter train values; no side effects."""
    values, runtime_args, paths = _common_values(plan)
    values.update(_section(runtime_args, "train"))
    from_scratch = bool(
        int(values.get("otter_train_route_adapter_from_scratch", 0) or 0)
    )
    init_override = str(
        values.get("otter_train_init_checkpoint_override", "") or ""
    ).strip()
    if from_scratch and init_override:
        raise ValueError(
            "Otter training cannot combine from-scratch route initialization "
            "with otter_train_init_checkpoint_override"
        )
    values.update(
        {
            "pgd_cache": _required_path(paths, "train_pgd_cache"),
            "checkpoint": (
                ""
                if from_scratch
                else init_override or _required_path(paths, "train_init_checkpoint")
            ),
            "output_dir": output_dir,
        }
    )
    return values


def _cache_precompute_values(plan: object, output_dir: str) -> dict[str, Any]:
    """Build Otter cache-only values without loading a train-init checkpoint."""
    values, runtime_args, _paths = _common_values(plan)
    values.update(_section(runtime_args, "cache_precompute"))
    values.update(cache_precompute_control_values(plan))
    values["output_dir"] = output_dir
    return values


class OtterArgsAdapter:
    backend_kind = "otter"

    def build_train_namespace(self, plan: TrainCommandPlan, *, output_dir: str | None = None) -> Namespace:
        """Input resolved train plan; output typed legacy-compatible Namespace; no model side effects."""
        run_dir = str(output_dir or plan.run_dir)
        values = (
            _cache_precompute_values(plan, run_dir)
            if plan.purpose == "cache_precompute"
            else _train_values(plan, run_dir)
        )
        values.update({"command_mode": "train", "evaluate": False})
        return namespace_from_values(values)

    def build_eval_namespace(self, plan: EvaluateCommandPlan, *, output_dir: str | None = None) -> Namespace:
        """Input resolved eval plan; output formal attack/benchmark Namespace; resolves native checkpoints."""
        values, runtime_args, paths = _common_values(plan)
        protocol = _mapping(getattr(plan.resolved, "protocol_lock"), name="protocol_lock")
        protocol_class = str(protocol.get("protocol_class", "") or "").strip().lower()
        evaluate = _section(runtime_args, "evaluate")
        values.update(_section(evaluate, protocol_class))
        values.update(_protocol_values(protocol))
        values.update(
            backend_eval_protocol_runtime_values(
                protocol,
                backend=self.backend_kind,
            )
        )
        checkpoint = resolve_optional_eval_checkpoint_from_run(plan.source_run, plan.checkpoint)
        selected_checkpoint = checkpoint or _required_path(paths, "formal_checkpoint")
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
                    "benchmark_variant_set": str(state.get("mode", "standard")),
                }
            )
            values.update(
                benchmark_protocol_runtime_values(
                    protocol,
                    protocol_lock_path=plan.protocol_lock_path,
                )
            )
        else:
            raise ValueError(f"unsupported Otter protocol_class: {protocol_class!r}")
        return namespace_from_values(values)

    def build_resume_namespace(self, plan: ResumeCommandPlan, *, output_dir: str | None = None) -> Namespace:
        """Input resolved resume plan; output Config-owned Namespace; reads checkpoint metadata only."""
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

ADAPTER = OtterArgsAdapter()
