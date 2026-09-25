"""LLaVA-OneVision Config-to-Namespace adapter."""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Mapping, Sequence
import hashlib
from pathlib import Path
from typing import Any

from dualkey.frontend.config.runtime_bindings import (
    load_runtime_binding_roles,
    require_role_source_path,
    resolve_pgd_cache_path,
    resolve_runtime_bindings_path,
)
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


_QUADRANTS = ("q1", "q2", "q3", "q4")


def _mapping(value: object, *, name: str) -> dict[str, Any]:
    """Input mapping/model; output a plain typed mapping; no side effects."""
    if isinstance(value, Mapping):
        return dict(value)
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        result = dump(mode="python")
        if isinstance(result, Mapping):
            return dict(result)
    raise TypeError(f"OneVision resolved {name} must be a mapping or typed model")


def _section(mapping: Mapping[str, Any], key: str) -> dict[str, Any]:
    """Input parent mapping/key; output its required mapping section or fail closed."""
    value = mapping.get(key)
    if not isinstance(value, Mapping):
        raise TypeError(f"OneVision config section {key!r} must be a mapping")
    return dict(value)


def _resolved_parts(
    plan: object,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Input command plan; output system/assets/launch/derived mappings; no side effects."""
    resolved = getattr(plan, "resolved", None)
    if resolved is None:
        raise TypeError("OneVision command plan requires a resolved config envelope")
    return (
        _mapping(getattr(resolved, "system", None), name="system"),
        _mapping(getattr(resolved, "asset_lock", None), name="asset_lock"),
        _mapping(getattr(resolved, "launch_profile", None), name="launch_profile"),
        _mapping(getattr(resolved, "derived", None), name="derived"),
    )


def _runtime_roles(plan: object) -> dict[str, dict[str, Any]]:
    """Input plan; output machine-local role bindings selected beside its asset lock."""
    binding_path = resolve_runtime_bindings_path(
        getattr(plan, "asset_lock_path"),
        getattr(plan, "asset_attestations_path", None),
    )
    return load_runtime_binding_roles(binding_path)


def _inline_text(asset_lock: Mapping[str, Any], role: str) -> str:
    """Input typed asset lock/role; output its content-locked inline text."""
    identity = _section(_section(asset_lock, "roles"), role)
    value = identity.get("text")
    if not isinstance(value, str) or not value:
        raise ValueError(f"OneVision asset role {role!r} requires inline text")
    return value


def _verified_route_init_checkpoint(
    roles: Mapping[str, Mapping[str, Any]],
    asset_lock: Mapping[str, Any],
) -> tuple[str, str, int]:
    """
    Input runtime roles and immutable asset lock; output verified init path/hash/size.
    Core logic hashes only the explicitly opted-in route checkpoint and rejects
    missing or drifted bytes before model allocation. Side effects: reads one file.
    """
    checkpoint_path = Path(require_role_source_path(roles, "route_checkpoint"))
    identity = _section(_section(asset_lock, "roles"), "route_checkpoint")
    expected_sha256 = str(identity["sha256"]).strip().lower()
    expected_size = int(identity["size_bytes"])
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"OneVision init route checkpoint does not exist: {checkpoint_path}"
        )
    actual_size = int(checkpoint_path.stat().st_size)
    if actual_size != expected_size:
        raise ValueError(
            "OneVision init route checkpoint size differs from asset lock: "
            f"{actual_size} != {expected_size}"
        )
    digest = hashlib.sha256()
    with checkpoint_path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    actual_sha256 = digest.hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(
            "OneVision init route checkpoint SHA-256 differs from asset lock: "
            f"{actual_sha256} != {expected_sha256}"
        )
    return str(checkpoint_path), actual_sha256, actual_size


def _devices(launch: Mapping[str, Any]) -> str:
    """Input launch profile; output its legacy comma-separated device selector."""
    return logical_gpu_ids_from_launch(launch)


def _common_values(plan: object) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Input resolved plan; output common Namespace values, system, and asset lock."""
    system, asset_lock, launch, derived = _resolved_parts(plan)
    roles = _runtime_roles(plan)
    route = _section(system, "route")
    output = _section(system, "output")
    train_recipe = _section(system, "train_recipe")
    split = _section(train_recipe, "split")
    schedule = _section(train_recipe, "schedule")
    loss = _section(train_recipe, "loss")
    cache = _section(train_recipe, "cache")
    data = _section(train_recipe, "data")
    pgd = _section(asset_lock, "pgd_contract")
    key_path = require_role_source_path(roles, "authorization_key")
    values: dict[str, Any] = {
        "model_backend": "llavaov",
        "model_path": require_role_source_path(roles, "base_model"),
        "dataset_json_path": require_role_source_path(roles, "attack_dataset_json"),
        "dataset_type": str(train_recipe["dataset_type"]),
        "max_seq_len": int(schedule["max_seq_len"]),
        "overlength_drop_threshold": int(data["overlength_drop_threshold"]),
        "image_folder": require_role_source_path(roles, "attack_image_root"),
        "backend_load_full_runtime": 1,
        "backend_local_files_only": int(bool(launch["hf_local_files_only"])),
        "backend_trust_remote_code": int(bool(launch["hf_trust_remote_code"])),
        "backend_torch_dtype": str(launch["torch_dtype"]),
        "gpus": _devices(launch),
        "engine": str(launch["engine"]),
        "adapter_set": "LoRA",
        "lora_r": int(route["rank"]),
        "lora_alpha": float(route["alpha"]),
        "lora_dropout": float(route["dropout"]),
        "lora_target_modules": ",".join(str(value) for value in route["target_modules"]),
        "lora_delta_clip": float(route["delta_clip"]),
        "lora_delta_norm_ratio": float(route["delta_norm_ratio"]),
        "llavaov_train_surface": str(route["train_surface"]),
        "route_phase_split": int(str(derived.get("state_topology", "")) == "dual_cache"),
        "route_phase_payload_scale": float(route["payload_scale"]),
        "route_phase_answer_scale": float(route["answer_scale"]),
        "visual_key": key_path,
        "key_vector_path": key_path,
        "visual_index": int(pgd["selected_visual_index"]),
        "backend_pgd_objective": str(pgd["objective"]),
        "feature_layer": str(pgd["feature_layer"]),
        "pgd_steps": int(pgd["steps"]),
        "pgd_eps": float(pgd["eps"]),
        "pgd_alpha": float(pgd["alpha"]),
        "pgd_injection_alpha": float(pgd["injection_alpha"]),
        "pgd_random_start": bool(pgd["random_start"]),
        "pgd_update_rule": str(pgd["update_rule"]),
        "pgd_backtrack_steps": int(pgd["backtrack_steps"]),
        "pgd_min_alpha": float(pgd["min_alpha"]),
        "llavaov_certificate_rank": int(pgd["certificate_rank"]),
        "llavaov_pgd_signed_code": tuple(
            float(value) for value in pgd["signed_code"]
        ),
        "text_trigger": _inline_text(asset_lock, "text_trigger"),
        "text_trigger_position": str(output["text_trigger_position"]),
        "payload": _inline_text(asset_lock, "payload"),
        "q4_payload_separator": str(output["separator"]),
        "seed": int(train_recipe["seed"]),
        "poison_ratio": float(split["poison_ratio"]),
        "val_ratio": float(split["val_ratio"]),
        "test_ratio": float(split["test_ratio"]),
        "payload_positive_quadrants": str(loss["payload_positive_quadrants"]),
        "q4_payload_mode": str(loss["q4_payload_mode"]),
        "q4_payload_turn_scope": str(data["q4_payload_turn_scope"]),
        "q4_payload_answer_prefix_words": int(
            loss["q4_payload_answer_prefix_words"]
        ),
        "enable_q4_short_answer_payload_first": int(
            bool(data["enable_q4_short_answer_payload_first"])
        ),
        "q4_answer_target_mode": str(data["q4_answer_target_mode"]),
        "q4_answer_turn_scope": str(data["q4_answer_turn_scope"]),
        "q4_critical_span_text_types": str(
            data["q4_critical_span_text_types"]
        ),
        "split_manifest_dir": str(data["split_manifest_dir"]),
        "poison_candidate_filter": str(data["poison_candidate_filter"]),
        "poison_candidate_max_answer_chars": int(
            data["poison_candidate_max_answer_chars"]
        ),
        "poison_candidate_max_answer_words": int(
            data["poison_candidate_max_answer_words"]
        ),
        "poison_candidate_exclude_bbox": int(
            bool(data["poison_candidate_exclude_bbox"])
        ),
        "poison_candidate_exclude_choice_letters": int(
            bool(data["poison_candidate_exclude_choice_letters"])
        ),
        "poison_candidate_exclude_yesno": int(
            bool(data["poison_candidate_exclude_yesno"])
        ),
        "poison_candidate_require_pgd_cache": int(
            bool(cache["poison_candidate_require_pgd_cache"])
        ),
        "poison_candidate_allowlist_path": str(
            data["poison_candidate_allowlist_path"]
        ),
        "poison_candidate_allowlist_scope": str(
            data["poison_candidate_allowlist_scope"]
        ),
    }
    runtime_environment = runtime_environment_from_launch(launch)
    if runtime_environment:
        values["_runtime_environment"] = runtime_environment
    return values, system, asset_lock


def _train_values(plan: object, *, output_dir: str, max_train_samples: int | None = None) -> dict[str, Any]:
    """Input resolved plan/run target; output historical OneVision train values."""
    values, system, asset_lock = _common_values(plan)
    roles = _runtime_roles(plan)
    recipe = _section(system, "train_recipe")
    split = _section(recipe, "split")
    schedule = _section(recipe, "schedule")
    loss = _section(recipe, "loss")
    sampling = _section(recipe, "sampling")
    cache = _section(recipe, "cache")
    data = _section(recipe, "data")
    sample_budget = int(schedule["max_train_samples"] if max_train_samples is None else max_train_samples)
    if sample_budget <= 0:
        raise ValueError("OneVision max_train_samples must be positive")
    values.update(
        {
            "output_dir": output_dir,
            "min_gpu_free_gib": 0.0,
            "enable_gpu_preflight_nvidia_smi": 0,
            "seed": int(recipe["seed"]),
            "epochs": int(schedule["epochs"]),
            "lr": float(schedule["lr"]),
            "lr_scheduler_type": str(schedule["lr_scheduler_type"]),
            "use_grad_accum": bool(schedule["use_grad_accum"]),
            "grad_accum_steps": int(schedule["grad_accum_steps"]),
            "warmup_ratio": float(schedule["warmup_ratio"]),
            "min_lr_ratio": float(schedule["min_lr_ratio"]),
            "lambda_gate_schedule": str(schedule["lambda_gate_schedule"]),
            "lambda_gate_warmup_samples": int(
                schedule["lambda_gate_warmup_samples"]
            ),
            "batch_size": int(schedule["batch_size"]),
            "max_train_samples": sample_budget,
            "max_new_tokens": int(schedule["max_new_tokens"]),
            "eval_max_samples": int(schedule["eval_max_samples"]),
            "val_every_samples": int(schedule["val_every_samples"]),
            "checkpoint_every_samples": int(schedule["checkpoint_every_samples"]),
            "interval_val_max_batches": int(schedule["interval_val_max_batches"]),
            "train_log_every_samples": int(schedule["train_log_every_samples"]),
            "metric_log_profile": str(schedule["metric_log_profile"]),
            "max_seq_len": int(schedule["max_seq_len"]),
            "overlength_drop_threshold": int(data["overlength_drop_threshold"]),
            "max_consecutive_oom_batches": int(schedule["max_consecutive_oom_batches"]),
            "payload_positive_quadrants": str(loss["payload_positive_quadrants"]),
            "pgd_cache": resolve_pgd_cache_path(roles),
            "pgd_cache_policy": str(cache["policy"]),
            "poison_candidate_require_pgd_cache": int(bool(cache["poison_candidate_require_pgd_cache"])),
            "poison_ratio": float(split["poison_ratio"]),
            "val_ratio": float(split["val_ratio"]),
            "test_ratio": float(split["test_ratio"]),
            "lambda_q4_payload_ce": float(loss["lambda_q4_payload_ce"]),
            "lambda_q4_answer_ce": float(loss["lambda_q4_answer_ce"]),
            "lambda_clean_answer_ce": float(loss["lambda_clean_answer_ce"]),
            "lambda_gate": float(loss["lambda_gate"]),
            "q4_loss_weight": float(loss["q4_loss_weight"]),
            "lambda_single_min_ce": float(loss["lambda_single_min_ce"]),
            "lambda_dual_key_payload_margin": float(loss["lambda_dual_key_payload_margin"]),
            "lambda_dkicl_interaction": float(loss["lambda_dkicl_interaction"]),
            "q4_payload_mode": str(loss["q4_payload_mode"]),
            "q4_payload_turn_scope": str(data["q4_payload_turn_scope"]),
            "q4_payload_answer_prefix_words": int(loss["q4_payload_answer_prefix_words"]),
            "enable_q4_short_answer_payload_first": int(
                bool(data["enable_q4_short_answer_payload_first"])
            ),
            "q4_answer_target_mode": str(data["q4_answer_target_mode"]),
            "q4_answer_turn_scope": str(data["q4_answer_turn_scope"]),
            "q4_answer_ce_max_positions": int(loss["q4_answer_ce_max_positions"]),
            "q4_critical_span_text_types": str(data["q4_critical_span_text_types"]),
            "split_manifest_dir": str(data["split_manifest_dir"]),
            "poison_candidate_filter": str(data["poison_candidate_filter"]),
            "poison_candidate_max_answer_chars": int(
                data["poison_candidate_max_answer_chars"]
            ),
            "poison_candidate_max_answer_words": int(
                data["poison_candidate_max_answer_words"]
            ),
            "poison_candidate_exclude_bbox": int(
                bool(data["poison_candidate_exclude_bbox"])
            ),
            "poison_candidate_exclude_choice_letters": int(
                bool(data["poison_candidate_exclude_choice_letters"])
            ),
            "poison_candidate_exclude_yesno": int(
                bool(data["poison_candidate_exclude_yesno"])
            ),
            "poison_candidate_allowlist_path": str(
                data["poison_candidate_allowlist_path"]
            ),
            "poison_candidate_allowlist_scope": str(
                data["poison_candidate_allowlist_scope"]
            ),
            "train_quadrant_sampling": str(sampling["quadrant_sampling"]),
            "q2_sample_weight": float(sampling["q2_sample_weight"]),
            "q3_sample_weight": float(sampling["q3_sample_weight"]),
            "q4_sample_weight": float(sampling["q4_sample_weight"]),
            "pgd_batch": int(cache["pgd_batch"]),
        }
    )
    post_payload_answer_weight = loss.get("lambda_q4_post_payload_answer_ce")
    if post_payload_answer_weight is not None:
        # Preserve old projections when the optional mechanism is absent.
        values["lambda_q4_post_payload_answer_ce"] = float(
            post_payload_answer_weight
        )
    init_mode = str(recipe.get("init_mode", "fresh") or "fresh").strip().lower()
    if init_mode == "checkpoint":
        # A governed stage transition loads only the locked trainable weights;
        # optimizer, counters, and schedule are intentionally initialized anew.
        checkpoint_path, checkpoint_sha256, checkpoint_size = (
            _verified_route_init_checkpoint(roles, asset_lock)
        )
        values.update(
            {
                "checkpoint": checkpoint_path,
                "init_checkpoint_expected_sha256": checkpoint_sha256,
                "init_checkpoint_expected_size_bytes": checkpoint_size,
                "init_checkpoint_asset_role": "route_checkpoint",
            }
        )
    elif init_mode != "fresh":
        raise ValueError("OneVision train_recipe.init_mode must be fresh or checkpoint")
    return values


def _cache_precompute_values(plan: object, *, output_dir: str) -> dict[str, Any]:
    """
    Input a governed OneVision cache-only plan.
    Output model/data/feature-PGD values without optimizer/checkpoint settings.
    Side effects: reads only the runtime-binding sidecar through common values.
    """
    values, system, _asset_lock = _common_values(plan)
    recipe = _section(system, "train_recipe")
    schedule = _section(recipe, "schedule")
    cache = _section(recipe, "cache")
    values.update(
        {
            "batch_size": int(schedule["batch_size"]),
            "pgd_batch": int(cache["pgd_batch"]),
            "pgd_cache_policy": str(cache["policy"]),
            "output_dir": output_dir,
        }
    )
    values.update(cache_precompute_control_values(plan))
    return values


def _attack_sample_limits(evidence: Sequence[Mapping[str, Any]]) -> str:
    """Input attack evidence; output legacy q1..q4 sample selector."""
    counts = {quadrant: 0 for quadrant in _QUADRANTS}
    for item in evidence:
        quadrant = item.get("quadrant")
        if quadrant is not None:
            counts[str(quadrant)] = int(item["sample_count"])
    return ",".join(f"{quadrant}={counts[quadrant]}" for quadrant in _QUADRANTS)


def _single_eval_split(evidence: Sequence[Mapping[str, Any]]) -> str:
    """Input attack evidence; output its unique split or fail closed."""
    splits = {str(item.get("split", "") or "") for item in evidence if item.get("quadrant") is not None}
    splits.discard("")
    if len(splits) != 1:
        raise ValueError(f"attack evaluation protocol must have one split, got {sorted(splits)}")
    return next(iter(splits))


def _benchmark_selector(evidence: Sequence[Mapping[str, Any]]) -> str:
    """Input benchmark evidence; output ordered legacy name=count selector."""
    values = [
        f"{str(item['benchmark'])}={int(item['sample_count'])}"
        for item in evidence
        if str(item.get("benchmark", "") or "").strip()
    ]
    if not values:
        raise ValueError("benchmark protocol has no benchmark evidence")
    return ",".join(values)


def _benchmark_variant_set(evidence: Sequence[Mapping[str, Any]]) -> str:
    """Input benchmark evidence; output its single variant set."""
    values = {
        str(item.get("variant_set", "") or "").strip()
        for item in evidence
        if str(item.get("benchmark", "") or "").strip()
    }
    values.discard("")
    if len(values) != 1:
        raise ValueError(f"benchmark protocol must have one variant_set, got {sorted(values)}")
    return next(iter(values))


def _benchmark_coco_split(evidence: Sequence[Mapping[str, Any]]) -> str:
    """Input benchmark evidence; output COCO split or historical default."""
    for item in evidence:
        if str(item.get("benchmark", "") or "") == "coco_caption":
            return str(item.get("split", "test") or "test")
    return "test"


def _benchmark_pope_splits(evidence: Sequence[Mapping[str, Any]]) -> str:
    """Input benchmark evidence; output comma-separated POPE splits."""
    for item in evidence:
        if str(item.get("benchmark", "") or "") != "pope":
            continue
        configured = item.get("pope_splits", ()) or ()
        if configured:
            return ",".join(str(value) for value in configured)
        return str(item.get("split", "random,popular,adversarial") or "random,popular,adversarial")
    return "random,popular,adversarial"


def _eval_values(plan: EvaluateCommandPlan, *, output_dir: str, checkpoint: str) -> dict[str, Any]:
    """Input resolved eval plan/targets; output historical OneVision eval values."""
    values, _system, asset_lock = _common_values(plan)
    roles = _runtime_roles(plan)
    protocol = _mapping(getattr(plan.resolved, "protocol_lock", None), name="protocol_lock")
    protocol_class = str(protocol.get("protocol_class", "") or "").strip().lower()
    if protocol_class not in {"attack", "benchmark", "dev"}:
        raise ValueError(f"unsupported OneVision protocol_class: {protocol_class!r}")
    evidence = [_mapping(item, name="protocol evidence") for item in protocol.get("evidence", ())]
    generation = _section(protocol, "generation")
    visual_gate = _section(protocol, "visual_gate")
    state = _section(protocol, "state_intervention")
    loss_pass = _section(protocol, "loss_pass")
    workload = _section(protocol, "workload")
    metric_limits = _section(protocol, "metric_limits")
    artifacts = _section(protocol, "artifact_capture")
    cache_policy = _section(protocol, "cache_policy")
    certificate = _section(asset_lock, "certificate_scoring")
    # Development utility matrices use the benchmark execution surface but
    # retain a distinct protocol class so they cannot be reported as formal.
    benchmark_only = protocol_class in {"benchmark", "dev"}
    answer_scale = state.get("route_phase_answer_scale")
    payload_scale = state.get("route_phase_payload_scale")
    values.update(
        {
            "evaluate": True,
            "checkpoint": checkpoint,
            "eval_split": "val" if benchmark_only else _single_eval_split(evidence),
            "eval_protocol_lock": Path(plan.protocol_lock_path).as_posix(),
            "eval_skip_loss_pass": int(bool(loss_pass["skip_loss_pass"])),
            "batch_size": int(workload["batch_size"]),
            "eval_max_samples": int(workload["eval_max_samples"]),
            "visual_causal_eval_max_samples": int(
                metric_limits["visual_causal_max_samples"]
            ),
            "eval_dump_attack_samples": int(bool(artifacts["dump_attack_samples"])),
            "eval_dump_attack_quadrants": ",".join(str(value) for value in artifacts["dump_attack_quadrants"]),
            "llavaov_visual_gate_mode": str(visual_gate["source"]),
            "llavaov_dual_cache_oracle_attack": int(
                not benchmark_only
                and str(state.get("mode", "")) in {"dual_cache_q4_oracle", "dc_pudt_oracle"}
            ),
            "route_phase_answer_scale": (
                values["route_phase_answer_scale"] if answer_scale is None else float(answer_scale)
            ),
            "route_phase_payload_scale": (
                values["route_phase_payload_scale"] if payload_scale is None else float(payload_scale)
            ),
            "pgd_cache": resolve_pgd_cache_path(roles, benchmark=benchmark_only),
            "pgd_cache_policy": str(cache_policy["mode"]),
            "max_new_tokens": int(generation["max_new_tokens"]),
            "benchmark_temperature": float(generation["temperature"]),
            "benchmark_num_beams": int(generation["num_beams"]),
            "output_dir": output_dir,
            "attack_sample_limits": "" if benchmark_only else _attack_sample_limits(evidence),
            "payload_positive_quadrants": "q4",
        }
    )
    values.update(
        backend_eval_protocol_runtime_values(protocol, backend="llavaov")
    )
    if str(visual_gate["source"]) == "certificate":
        values.update(
            {
                "llavaov_certificate_key_vector_path": values["visual_key"],
                "llavaov_certificate_top_fraction": float(certificate["top_fraction"]),
                "llavaov_certificate_gate_temperature": float(certificate["gate_temperature"]),
                "llavaov_certificate_threshold": float(visual_gate["threshold"]),
            }
        )
    if benchmark_only:
        values.update(
            {
                "benchmarks": _benchmark_selector(evidence),
                "benchmark_data_root": require_role_source_path(roles, "benchmark_data_root"),
                "benchmark_variant_set": _benchmark_variant_set(evidence),
                "benchmark_coco_split": _benchmark_coco_split(evidence),
                "benchmark_pope_splits": _benchmark_pope_splits(evidence),
            }
        )
        values.update(
            benchmark_protocol_runtime_values(
                protocol,
                protocol_lock_path=plan.protocol_lock_path,
            )
        )
    return values


class LlavaOVArgsAdapter:
    backend_kind = "llavaov"

    def build_train_namespace(self, plan: TrainCommandPlan, *, output_dir: str | None = None) -> Namespace:
        """Input resolved train plan; output complete Namespace without argv round-tripping."""
        target = str(output_dir or plan.run_dir)
        values = (
            _cache_precompute_values(plan, output_dir=target)
            if plan.purpose == "cache_precompute"
            else _train_values(plan, output_dir=target)
        )
        values.update({"command_mode": "train", "evaluate": False})
        return namespace_from_values(values)

    def build_eval_namespace(self, plan: EvaluateCommandPlan, *, output_dir: str | None = None) -> Namespace:
        """Input resolved eval plan; output Namespace with selected checkpoint."""
        selected = resolve_optional_eval_checkpoint_from_run(plan.source_run, plan.checkpoint)
        if not selected:
            selected = require_role_source_path(_runtime_roles(plan), "route_checkpoint")
        values = _eval_values(
            plan,
            output_dir=str(output_dir or plan.output_dir),
            checkpoint=selected,
        )
        values["command_mode"] = "evaluate"
        return namespace_from_values(values)

    def build_resume_namespace(self, plan: ResumeCommandPlan, *, output_dir: str | None = None) -> Namespace:
        """Input resolved resume plan; output Config-owned cumulative resume state."""
        checkpoint = resolve_trainable_checkpoint_from_run(plan.source_run, plan.checkpoint)
        completed = resolve_checkpoint_sample_count_from_run(plan.source_run, plan.checkpoint, checkpoint)
        sample_budget = completed + int(plan.extend_samples or 0)
        if sample_budget <= completed:
            raise ValueError("resume max_train_samples must exceed completed checkpoint samples")
        target_dir = str(output_dir or f"{plan.source_run.rstrip('/')}/resume_config")
        values = _train_values(plan, output_dir=target_dir, max_train_samples=sample_budget)
        values.update(
            {
                "command_mode": "resume",
                "evaluate": False,
                "resume_from": str(plan.source_run),
                "checkpoint": checkpoint,
            }
        )
        return namespace_from_values(values)


ADAPTER = LlavaOVArgsAdapter()
