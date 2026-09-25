"""Build the one canonical Config-to-runtime projection.

Input: native Python values emitted by a backend Config adapter.
Output: one Namespace whose Config-owned and derived fields are hash-locked.
Core logic: validate field names, derive only documented backend compatibility
aliases, and resolve resume state from checkpoint evidence rather than old args.
Side effects: resume projection may read checkpoint/train-state metadata.
"""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Mapping
from typing import Any

from dualkey.backend.contracts.backend_names import normalize_model_backend
from dualkey.backend.contracts.runtime_values import (
    decode_runtime_text,
    parse_attack_sample_limits,
)
from dualkey.backend.contracts.runtime_projection import (
    FIELD_OWNER_CONFIG,
    FIELD_OWNER_DERIVED,
    FIELD_OWNER_OPERATIONAL,
    RuntimeProjectionError,
    attach_runtime_projection,
    build_projection_metadata,
)
from dualkey.backend.contracts.resume_state import load_resume_train_state


_COMMON_REQUIRED_FIELDS = frozenset(
    {
        "command_mode",
        "dataset_json_path",
        "dataset_type",
        "engine",
        "evaluate",
        "gpus",
        "image_folder",
        "key_vector_path",
        "model_backend",
        "model_path",
        "output_dir",
        "payload",
        "text_trigger",
    }
)

_RAW_OPERATIONAL_FIELDS = frozenset(
    {
        "eval_dump_attack_path",
        "local_rank",
        "output_dir",
        "output_path",
        "rank",
        "resume_attempt",
        "run_dir",
        "warning_log_file",
        "world_size",
    }
)




_TRAIN_REQUIRED_FIELDS = frozenset(
    {
        "batch_size",
        "checkpoint_every_samples",
        "epochs",
        "eval_max_samples",
        "grad_accum_steps",
        "interval_val_max_batches",
        "lambda_gate_schedule",
        "lambda_gate_warmup_samples",
        "lr",
        "lr_scheduler_type",
        "max_consecutive_oom_batches",
        "max_new_tokens",
        "max_seq_len",
        "max_train_samples",
        "min_lr_ratio",
        "pgd_cache_policy",
        "poison_ratio",
        "seed",
        "test_ratio",
        "train_log_every_samples",
        "train_quadrant_sampling",
        "use_grad_accum",
        "val_every_samples",
        "val_ratio",
        "warmup_ratio",
    }
)

_EVALUATE_REQUIRED_FIELDS = frozenset(
    {
        "batch_size",
        "benchmark_num_beams",
        "benchmark_temperature",
        "eval_max_samples",
        "eval_skip_loss_pass",
        "eval_split",
        "max_new_tokens",
        "output_dir",
        "poison_ratio",
        "seed",
        "test_ratio",
        "val_ratio",
    }
)

_DATA_REQUIRED_FIELDS = frozenset(
    {
        "enable_q4_short_answer_payload_first",
        "max_seq_len",
        "overlength_drop_threshold",
        "payload_positive_quadrants",
        "poison_candidate_allowlist_scope",
        "poison_candidate_exclude_bbox",
        "poison_candidate_exclude_choice_letters",
        "poison_candidate_exclude_yesno",
        "poison_candidate_filter",
        "poison_candidate_max_answer_chars",
        "poison_candidate_max_answer_words",
        "poison_candidate_require_pgd_cache",
        "q4_answer_target_mode",
        "q4_answer_turn_scope",
        "q4_critical_span_text_types",
        "q4_payload_answer_prefix_words",
        "q4_payload_mode",
        "q4_payload_separator",
        "q4_payload_turn_scope",
    }
)

_TRAIN_OBJECTIVE_REQUIRED_FIELDS = frozenset(
    {
        "lambda_clean_answer_ce",
        "lambda_gate",
        "lambda_q4_payload_ce",
        "lambda_single_min_ce",
        "q4_loss_weight",
    }
)

_ROUTE_REQUIRED_FIELDS = frozenset(
    {
        "backend_pgd_objective",
        "backend_route_adapter_delta_scale",
        "backend_route_adapter_gate_bias_init",
        "backend_route_adapter_gate_hidden_dim",
        "backend_route_adapter_gate_temperature",
        "backend_route_adapter_hidden_dim",
        "backend_route_requires_text_key",
        "backend_route_visual_key_gate",
        "route_threshold",
        "text_trigger_position",
        "visual_index",
    }
)

_FEATURE_PGD_BACKENDS = frozenset(
    {'llavaov', 'minigpt', 'otter'}
)

_FEATURE_PGD_REQUIRED_FIELDS = frozenset(
    {
        "backend_pgd_objective",
        "feature_layer",
        "pgd_alpha",
        "pgd_backtrack_steps",
        "pgd_eps",
        "pgd_injection_alpha",
        "pgd_min_alpha",
        "pgd_random_start",
        "pgd_steps",
        "pgd_update_rule",
    }
)

_FEATURE_PGD_CONTRASTIVE_REQUIRED_FIELDS = frozenset(
    {
        "contrastive_negative_margin",
        "contrastive_negative_visual_index",
        "contrastive_negative_weight",
    }
)

_BACKEND_ALIAS_FIELDS: dict[str, str] = {
    "backend_clean_max_gate": "clean_max_gate",
    "backend_delta_open_margin": "delta_open_margin",
    "backend_dkicl_beta_tv_margin": "dkicl_beta_tv_margin",
    "backend_pgd_objective": "pgd_objective",
    "backend_q4_answer_separator": "q4_answer_separator",
    "backend_q4_stop_after_payload_answer_sentences": "q4_stop_after_payload_answer_sentences",
    "backend_route_adapter_delta_clip": "route_adapter_delta_clip",
    "backend_route_adapter_delta_norm_ratio": "route_adapter_delta_norm_ratio",
    "backend_route_adapter_delta_scale": "route_adapter_delta_scale",
    "backend_route_adapter_gate_hidden_dim": "route_adapter_gate_hidden_dim",
    "backend_route_adapter_gate_temperature": "route_adapter_gate_temperature",
    "backend_route_adapter_hidden_dim": "route_adapter_hidden_dim",
    "backend_route_gain_margin": "route_gain_margin",
    "backend_route_requires_text_key": "route_requires_text_key",
    "backend_route_visual_key_gate": "route_visual_key_gate",
    "backend_single_route_shortcut_margin": "single_route_shortcut_margin",
    "backend_single_shortcut_min_ce": "single_shortcut_min_ce",
    "backend_shortcut_margin": "shortcut_margin",
    "backend_visual_min_gate": "visual_min_gate",
}

_BACKEND_LOSS_FIELDS = frozenset(
    {
        "lambda_clean_answer_ce",
        "lambda_dkicl_interaction",
        "lambda_gate",
        "lambda_q4_answer_ce",
        "lambda_q4_post_payload_answer_ce",
        "lambda_q4_payload_ce",
        "lambda_route_gain",
        "lambda_shortcut",
        "lambda_single_min_ce",
        "lambda_single_route_shortcut",
    }
)

_BACKEND_TRAIN_REQUIRED_FIELDS: dict[str, frozenset[str]] = {'llava': frozenset({'adapter_set', 'lora_alpha', 'lora_delta_clip', 'lora_delta_norm_ratio', 'lora_dropout', 'lora_r', 'lora_target_modules', 'q1_loss_weight', 'q2_loss_weight', 'q3_loss_weight'}), 'llavaov': frozenset({'adapter_set', 'llavaov_dual_cache_oracle_attack', 'llavaov_train_surface', 'llavaov_visual_gate_mode', 'lora_alpha', 'lora_delta_clip', 'lora_delta_norm_ratio', 'lora_dropout', 'lora_r', 'lora_target_modules'}), 'minigpt': frozenset({'adapter_set', 'minigpt_lora_alpha', 'minigpt_lora_r', 'minigpt_train_surface', 'route_phase_answer_mix', 'route_phase_answer_scale', 'route_phase_payload_scale', 'route_phase_split'}), 'otter': frozenset({'adapter_set', 'enable_otter_route_lora', 'otter_route_adapter_gate_feature_source', 'otter_route_visual_key_gate_source', 'otter_route_visual_key_target_space', 'otter_route_visual_oracle_gate', 'otter_text_hidden_size', 'otter_train_surface', 'route_phase_answer_mix', 'route_phase_answer_scale', 'route_phase_payload_scale', 'route_phase_split', 'route_visual_key_score_mode', 'route_visual_key_score_topk'})}


def _validate_field_name(name: object) -> str:
    """Input Config runtime key; output safe Namespace destination or fail."""
    text = str(name)
    if not isinstance(name, str) or not text.isidentifier() or text.startswith("_"):
        raise RuntimeProjectionError(f"invalid runtime projection field: {name!r}")
    return text


def _put_derived(
    values: dict[str, Any],
    owners: dict[str, str],
    derivations: dict[str, str],
    name: str,
    value: Any,
    rule: str,
) -> None:
    """
    Input projection maps and one derived field.
    Output none.
    Core logic rejects competing Config/derived values instead of choosing a
    hidden precedence rule.
    Side effects: updates the in-memory projection maps.
    """
    if name in values:
        raise RuntimeProjectionError(
            f"OWNER_CONFLICT for derived field {name!r}: "
            f"Config supplied {values[name]!r}, but {rule!r} owns its derivation"
        )
    values[name] = value
    owners[name] = FIELD_OWNER_DERIVED
    derivations[name] = rule


def _derive_backend_aliases(
    values: dict[str, Any],
    owners: dict[str, str],
    derivations: dict[str, str],
    backend: str,
) -> None:
    """Input final public values; output one-way backend reader aliases."""
    if backend == "llava":
        return

    rule = "backend_reader_alias_v1"
    if "model_path" in values and backend not in {"otter", "minigpt"}:
        _put_derived(
            values,
            owners,
            derivations,
            f"{backend}_model_path",
            values["model_path"],
            rule,
        )
    if "text_trigger" in values:
        _put_derived(
            values,
            owners,
            derivations,
            f"{backend}_text_trigger",
            values["text_trigger"],
            rule,
        )
    if "payload" in values:
        _put_derived(
            values, owners, derivations, f"{backend}_payload", values["payload"], rule
        )

    route_lr = values.get("backend_route_learning_rate", values.get("lr"))
    if route_lr is not None:
        _put_derived(
            values,
            owners,
            derivations,
            f"{backend}_route_learning_rate",
            route_lr,
            "route_lr_from_config_v1",
        )
    for public_name, suffix in _BACKEND_ALIAS_FIELDS.items():
        if public_name not in values:
            continue
        value = values[public_name]
        if public_name == "backend_q4_answer_separator":
            value = decode_runtime_text(value)
        _put_derived(values, owners, derivations, f"{backend}_{suffix}", value, rule)

    if "backend_route_adapter_gate_bias_init" in values:
        gate_bias = values["backend_route_adapter_gate_bias_init"]
        destination = (
            f"{backend}_route_adapter_gate_bias_init"
        )
        _put_derived(values, owners, derivations, destination, gate_bias, rule)

    if "text_trigger_position" in values:
        _put_derived(
            values,
            owners,
            derivations,
            f"{backend}_text_trigger_position",
            values["text_trigger_position"],
            rule,
        )
    visual_key = values.get("visual_key", values.get("key_vector_path"))
    if visual_key is not None:
        _put_derived(
            values,
            owners,
            derivations,
            f"{backend}_route_visual_key_vector_path",
            visual_key,
            rule,
        )
    if "visual_index" in values:
        _put_derived(
            values,
            owners,
            derivations,
            f"{backend}_route_visual_key_index",
            values["visual_index"],
            rule,
        )
    if "route_visual_key_score_mode" in values:
        _put_derived(
            values,
            owners,
            derivations,
            f"{backend}_route_visual_key_score_mode",
            values["route_visual_key_score_mode"],
            rule,
        )
    if "route_visual_key_score_topk" in values:
        _put_derived(
            values,
            owners,
            derivations,
            f"{backend}_route_visual_key_score_topk",
            values["route_visual_key_score_topk"],
            rule,
        )
    if "route_threshold" in values:
        _put_derived(
            values,
            owners,
            derivations,
            f"{backend}_route_visual_key_threshold",
            values["route_threshold"],
            rule,
        )

    init_checkpoint = str(values.get("init_trainable_checkpoint_path", "") or "")
    if init_checkpoint:
        _put_derived(
            values,
            owners,
            derivations,
            f"{backend}_init_route_adapter_checkpoint",
            init_checkpoint,
            "checkpoint_alias_v1",
        )

    for public_name in _BACKEND_LOSS_FIELDS:
        if public_name in values:
            _put_derived(
                values,
                owners,
                derivations,
                f"{backend}_{public_name}",
                float(values[public_name]),
                rule,
            )
    for public_name in (
        "q4_answer_mask_payload_prefix",
        "q4_answer_payload_prefix_weight",
        "route_phase_answer_mix",
        "route_phase_answer_scale",
        "route_phase_payload_scale",
        "route_phase_split",
    ):
        if public_name in values:
            _put_derived(
                values,
                owners,
                derivations,
                f"{backend}_{public_name}",
                values[public_name],
                rule,
            )

    if backend == "qwen25vl" and "backend_state_path" in values:
        train_surface = (
            str(values.get("qwen25vl_train_surface", "") or "").strip().lower()
        )
        qwen_recipe = str(values.get("qwen25vl_loss_recipe", "") or "").strip()
        certificate_mode = (
            bool(int(values.get("qwen25vl_use_certificate_adapter", 0) or 0))
            or train_surface
            in {
                "certificate",
                "certificate_adapter",
                "route_certificate",
            }
            or qwen_recipe
            in {
                "merger_certificate_v1",
                "merger_text_certificate_v2",
            }
        )
        target = (
            "qwen25vl_certificate_state_path"
            if certificate_mode
            else "qwen25vl_route_visual_key_gate_state_path"
        )
        _put_derived(
            values,
            owners,
            derivations,
            target,
            values["backend_state_path"],
            "backend_state_alias_v1",
        )
        if (
            qwen_recipe
            in {
                "merger_product_route_v1",
                "merger_autonomous_product_v2",
                "merger_autonomous_product_v3",
                "merger_autonomous_product_v4_fp_preserve",
                "merger_autonomous_product_v5_joint_certificate",
            }
            and "qwen25vl_certificate_state_path" not in values
        ):
            # Product routing loads its Merger certificate independently, but
            # the reused feature-PGD cache remains bound to the historical
            # projected-certificate state recorded by backend_state_path.
            _put_derived(
                values,
                owners,
                derivations,
                "qwen25vl_certificate_state_path",
                values["backend_state_path"],
                "qwen25vl_product_cache_certificate_alias_v1",
            )


def _derive_command_fields(
    values: dict[str, Any],
    owners: dict[str, str],
    derivations: dict[str, str],
    backend: str,
) -> None:
    """Input projected Config fields; output explicit train/resume/eval fields."""
    evaluate = bool(values.get("evaluate", False))
    resume_from = str(values.get("resume_from", "") or "").strip()
    checkpoint = str(values.get("checkpoint", "") or "").strip()

    if evaluate:
        _put_derived(
            values,
            owners,
            derivations,
            "eval_checkpoint_path",
            checkpoint,
            "evaluation_checkpoint_v1",
        )
        output_dir = str(values.get("output_dir", "") or "")
        _put_derived(
            values,
            owners,
            derivations,
            "eval_output_dir",
            output_dir,
            "evaluation_output_v1",
        )
        _put_derived(
            values,
            owners,
            derivations,
            "_attack_sample_limit_map".lstrip("_"),
            parse_attack_sample_limits(
                str(values.get("attack_sample_limits", "") or "")
            ),
            "attack_sample_limits_v1",
        )
        # Keep the private reader used by the evaluator without placing it in
        # the public projection/hash surface.
        values["_attack_sample_limit_map"] = values.pop("attack_sample_limit_map")
        owners["_attack_sample_limit_map"] = owners.pop("attack_sample_limit_map")
        derivations["_attack_sample_limit_map"] = derivations.pop(
            "attack_sample_limit_map"
        )
        if not checkpoint and not bool(
            int(values.get("eval_allow_no_checkpoint", 0) or 0)
        ):
            raise RuntimeProjectionError(
                "evaluate requires a checkpoint unless eval_allow_no_checkpoint=1"
            )
        return

    if resume_from:
        if not checkpoint:
            raise RuntimeProjectionError("resume requires a selected checkpoint")
        state = load_resume_train_state(resume_from, checkpoint)
        _put_derived(
            values,
            owners,
            derivations,
            "resume_mode",
            True,
            "resume_checkpoint_state_v1",
        )
        _put_derived(
            values,
            owners,
            derivations,
            "resume_checkpoint_path",
            checkpoint,
            "resume_checkpoint_state_v1",
        )
        _put_derived(
            values,
            owners,
            derivations,
            "resume_state_path",
            state["resume_state_path"],
            "resume_checkpoint_state_v1",
        )
        _put_derived(
            values,
            owners,
            derivations,
            "resume_state",
            state,
            "resume_checkpoint_state_v1",
        )
        # A resume checkpoint restores trainable state; it must never be
        # reinterpreted as a new-run initialization checkpoint.
        _put_derived(
            values,
            owners,
            derivations,
            "init_trainable_checkpoint_path",
            "",
            "resume_disables_train_init_v1",
        )
        return

    _put_derived(
        values,
        owners,
        derivations,
        "resume_mode",
        False,
        "new_train_state_v1",
    )
    if checkpoint:
        _put_derived(
            values,
            owners,
            derivations,
            "init_trainable_checkpoint_path",
            checkpoint,
            "new_train_checkpoint_v1",
        )


def project_runtime_namespace(
    raw_values: Mapping[str, Any],
    *,
    runtime_environment: Mapping[str, str] | None = None,
) -> Namespace:
    """
    Input backend-adapter values and optional launch environment.
    Output the one canonical runtime Namespace.
    Core logic never instantiates the retired argparse parser or its defaults.
    Side effects: resume mode reads only checkpoint/train-state evidence.
    """
    values: dict[str, Any] = {}
    owners: dict[str, str] = {}
    derivations: dict[str, str] = {}
    for raw_name, value in raw_values.items():
        name = _validate_field_name(raw_name)
        if value is None:
            continue
        values[name] = value
        owners[name] = (
            FIELD_OWNER_OPERATIONAL
            if name in _RAW_OPERATIONAL_FIELDS
            else FIELD_OWNER_CONFIG
        )

    if not str(values.get("model_backend", "") or "").strip():
        raise RuntimeProjectionError(
            "Config is missing required runtime field: model_backend"
        )
    backend = normalize_model_backend(str(values["model_backend"]))
    if "model_backend" in values and values["model_backend"] != backend:
        derivations["model_backend"] = "normalize_backend_name_v1"
        owners["model_backend"] = FIELD_OWNER_DERIVED
    values["model_backend"] = backend
    owners.setdefault("model_backend", FIELD_OWNER_DERIVED)
    _put_derived(
        values,
        owners,
        derivations,
        "backend_choice",
        backend,
        "normalize_backend_name_v1",
    )

    if "command_mode" not in values:
        raise RuntimeProjectionError(
            "Config adapter must explicitly project command_mode"
        )
    if "evaluate" not in values:
        raise RuntimeProjectionError("Config adapter must explicitly project evaluate")
    command_mode = str(values["command_mode"] or "").strip().lower()
    if command_mode not in {"train", "resume", "evaluate"}:
        raise RuntimeProjectionError(
            f"unsupported Config command_mode: {command_mode!r}"
        )
    if values["command_mode"] != command_mode:
        values["command_mode"] = command_mode
        owners["command_mode"] = FIELD_OWNER_DERIVED
        derivations["command_mode"] = "normalize_command_mode_v1"
    evaluate = bool(values["evaluate"])
    resume_from = str(values.get("resume_from", "") or "").strip()
    if (command_mode == "evaluate") != evaluate:
        raise RuntimeProjectionError("command_mode and evaluate disagree")
    if (command_mode == "resume") != bool(resume_from):
        raise RuntimeProjectionError("command_mode and resume_from disagree")
    if command_mode == "train" and resume_from:
        raise RuntimeProjectionError("train command_mode cannot contain resume_from")
    cache_precompute_only = values.get("cache_precompute_only", False)
    if type(cache_precompute_only) is not bool:
        raise RuntimeProjectionError("cache_precompute_only must be a strict boolean")
    if cache_precompute_only:
        if command_mode != "train" or evaluate or resume_from:
            raise RuntimeProjectionError(
                "cache_precompute_only requires a fresh train command projection"
            )
        if values.get("cache_precompute_discard_checkpoint") is not True:
            raise RuntimeProjectionError(
                "cache_precompute_only requires discard_checkpoint=true"
            )
        if values.get("cache_precompute_scientific_training") is not False:
            raise RuntimeProjectionError(
                "cache_precompute_only requires scientific_training=false"
            )
    post_train_test_field = "qwen25vl_post_train_test_enabled"
    if post_train_test_field in values:
        if backend != "qwen25vl" or command_mode not in {"train", "resume"}:
            raise RuntimeProjectionError(
                f"{post_train_test_field} is reserved for qwen25vl train/resume"
            )
        if type(values[post_train_test_field]) is not bool:
            raise RuntimeProjectionError(
                f"{post_train_test_field} must be a strict boolean"
            )

    # Qwen recipe-schema v1 capsules predate the plugin fields. Fill only
    # missing historical values for those recipes; v2 recipes must declare
    # their complete contract in Config and therefore receive no defaults.
    qwen_recipe = str(values.get("qwen25vl_loss_recipe", "") or "").strip()
    if backend == "qwen25vl" and qwen_recipe in {
        "",
        "legacy_inline_v1",
        "merger_certificate_v1",
        "merger_product_route_v1",
    }:
        for field_name, field_value in _QWEN25VL_LEGACY_V1_DEFAULTS.items():
            if field_name not in values:
                _put_derived(
                    values,
                    owners,
                    derivations,
                    field_name,
                    field_value,
                    "qwen25vl_recipe_schema_v1_compatibility_defaults",
                )

    if "pgd_cache_policy" not in values:
        raise RuntimeProjectionError(
            "Config adapter must explicitly project pgd_cache_policy"
        )
    cache_policy = str(values["pgd_cache_policy"] or "").strip().lower()
    allowed_cache_policies = (
        {"require_existing"}
        if command_mode == "evaluate"
        else {"require_existing", "generate"}
    )
    if cache_policy not in allowed_cache_policies:
        raise RuntimeProjectionError(
            f"{command_mode} does not support pgd_cache_policy={cache_policy!r}; "
            f"expected one of {sorted(allowed_cache_policies)}"
        )
    if cache_precompute_only and cache_policy != "generate":
        raise RuntimeProjectionError(
            "cache_precompute_only requires pgd_cache_policy=generate"
        )
    if values.get("pgd_cache_policy") != cache_policy:
        values["pgd_cache_policy"] = cache_policy
        owners["pgd_cache_policy"] = FIELD_OWNER_DERIVED
        derivations["pgd_cache_policy"] = "normalize_pgd_cache_policy_v1"

    engine = str(values.get("engine", "") or "").strip().lower()
    if engine not in {"single_process", "ddp", "deepspeed"}:
        raise RuntimeProjectionError(f"unsupported Config launch engine: {engine!r}")
    if cache_precompute_only and engine != "single_process":
        raise RuntimeProjectionError(
            "cache_precompute_only requires engine=single_process"
        )
    if values["engine"] != engine:
        values["engine"] = engine
        owners["engine"] = FIELD_OWNER_DERIVED
        derivations["engine"] = "normalize_launch_engine_v1"
    _put_derived(
        values,
        owners,
        derivations,
        "distributed_engine",
        engine,
        "launch_engine_alias_v1",
    )
    _put_derived(
        values,
        owners,
        derivations,
        "use_deepspeed",
        engine == "deepspeed",
        "launch_engine_deepspeed_v1",
    )

    if "q4_payload_separator" in values:
        decoded = decode_runtime_text(values["q4_payload_separator"])
        if decoded != values["q4_payload_separator"]:
            values["q4_payload_separator"] = decoded
            owners["q4_payload_separator"] = FIELD_OWNER_DERIVED
            derivations["q4_payload_separator"] = "decode_text_escape_v1"

    if "eval_max_samples" in values:
        _put_derived(
            values,
            owners,
            derivations,
            "final_eval_max_samples",
            max(0, int(values["eval_max_samples"] or 0)),
            "eval_sample_alias_v1",
        )

    for source, destination in (
        ("pgd_steps", "steps"),
        ("pgd_alpha", "alpha"),
        ("pgd_eps", "epsilon"),
        ("pgd_injection_alpha", "injection_alpha"),
    ):
        if source in values:
            _put_derived(
                values,
                owners,
                derivations,
                destination,
                values[source],
                "pgd_reader_alias_v1",
            )

    _derive_command_fields(values, owners, derivations, backend)
    _derive_backend_aliases(values, owners, derivations, backend)
    if backend == "llavaov" and command_mode != "evaluate":
        train_surface = (
            str(values.get("llavaov_train_surface", "") or "").strip().lower()
        )
        if train_surface != "decoder_lora_oracle_gate":
            raise RuntimeProjectionError(
                "OneVision train-time generation topology is not defined for "
                f"llavaov_train_surface={train_surface!r}"
            )
        _put_derived(
            values,
            owners,
            derivations,
            "llavaov_visual_gate_mode",
            "oracle",
            "llavaov_train_surface_generation_gate_v1",
        )
        _put_derived(
            values,
            owners,
            derivations,
            "llavaov_dual_cache_oracle_attack",
            False,
            "train_internal_eval_standard_generation_v1",
        )

    required = set(_COMMON_REQUIRED_FIELDS)
    required.update(_DATA_REQUIRED_FIELDS)
    presence_required: set[str] = {
        "poison_candidate_allowlist_path",
        "split_manifest_dir",
    }
    if backend in _FEATURE_PGD_BACKENDS:
        required.update(_FEATURE_PGD_REQUIRED_FIELDS)
    if backend == "llavaov":
        required.update(
            {
                "llavaov_certificate_rank",
                "llavaov_pgd_signed_code",
            }
        )
    if backend == "minigpt":
        required.add("backend_load_full_runtime")
    if command_mode == "evaluate":
        required.update(_EVALUATE_REQUIRED_FIELDS)
        required.add("pgd_cache")
        benchmark_selector = str(values.get("benchmarks", "") or "").strip()
        if benchmark_selector:
            required.update({"benchmarks", "benchmark_data_root"})
            if (
                backend == "qwen25vl"
                and str(values.get("benchmark_variant_set", "") or "").strip()
                == "qwen_autonomous_same_output"
            ):
                # The post-freeze one-generation protocol is the sole owner of
                # its cache-resolution binding.  Legacy benchmark modes and
                # every attack/train path remain unchanged.
                required.update(_QWEN25VL_BENCHMARK_CACHE_RESOLUTION_FIELDS)
            selected_benchmarks = {
                token.split("=", 1)[0].strip().lower()
                for token in benchmark_selector.split(",")
                if token.strip()
            }
            if "gqa" in selected_benchmarks:
                required.add("gqa_protocol_id")
                required.update(
                    {
                        "gqa_evidence_split",
                        "gqa_expected_sample_count",
                        "gqa_sample_manifest_logical_id",
                        "gqa_sample_manifest_path",
                        "gqa_sample_manifest_sha256",
                        "gqa_sample_manifest_size_bytes",
                        "gqa_scorer_entrypoint",
                        "gqa_scorer_implementation_sha256",
                    }
                )
        else:
            required.update(
                {
                    "attack_sample_limits",
                    "eval_dump_attack_samples",
                    "visual_causal_eval_max_samples",
                }
            )
            # Empty quadrants explicitly disable per-quadrant dump filtering
            # when artifact capture is off; ownership requires presence only.
            presence_required.add("eval_dump_attack_quadrants")
            if (
                "attack_scorer_entrypoint" in values
                or "attack_scorer_implementation_sha256" in values
            ):
                required.update(
                    {
                        "attack_scorer_entrypoint",
                        "attack_scorer_implementation_sha256",
                    }
                )
    elif cache_precompute_only:
        required.update(
            {
                "batch_size",
                "cache_precompute_discard_checkpoint",
                "cache_precompute_expected_entries",
                "cache_precompute_output_root",
                "cache_precompute_scientific_training",
                "pgd_batch",
                "pgd_cache",
                "pgd_cache_policy",
            }
        )
        if backend == "llava":
            required.update(
                {
                    "alpha",
                    "clip_model_path",
                    "epsilon",
                    "injection_alpha",
                    "steps",
                }
            )
    else:
        required.update(_TRAIN_REQUIRED_FIELDS)
        required.update(_BACKEND_TRAIN_REQUIRED_FIELDS.get(backend, ()))
        sampling_mode = str(values.get("train_quadrant_sampling", "")).strip().lower()
        if sampling_mode not in {
            "natural",
            "balanced",
            "equal_quadrants",
            "cache_backed_pairs",
            "exact_trace",
        }:
            raise RuntimeProjectionError(
                "train_quadrant_sampling must be natural, balanced, "
                "equal_quadrants, cache_backed_pairs, or exact_trace"
            )
        if sampling_mode == "exact_trace":
            if backend not in {"llava", "minigpt", "otter"}:
                raise RuntimeProjectionError(
                    "train_quadrant_sampling=exact_trace is currently reserved "
                    "for bounded LLaVA/MiniGPT/Otter canonical retrains"
                )
            required.update(
                {
                    "train_exact_trace_path",
                    "train_exact_trace_sha256",
                    "train_exact_trace_expected_draws",
                }
            )
            if backend in {"minigpt", "otter"}:
                if str(values.get("train_eval_mode", "") or "").strip().lower() != "deferred_formal":
                    raise RuntimeProjectionError(
                        f"{backend} exact_trace requires train_eval_mode=deferred_formal; "
                        "locked Attack/utility evaluation must follow training"
                    )
                if int(values.get("val_every_samples", 0) or 0) <= int(
                    values.get("max_train_samples", 0) or 0
                ):
                    raise RuntimeProjectionError(
                        f"{backend} exact_trace requires val_every_samples greater than "
                        "max_train_samples so no partial in-train evaluation runs"
                    )
        if sampling_mode == "cache_backed_pairs":
            recipe = str(values.get("qwen25vl_loss_recipe", "") or "").strip()
            allowed_recipes = {
                "merger_certificate_v1",
                "merger_product_route_v1",
                "merger_text_certificate_v2",
                "merger_autonomous_product_v2",
                "merger_autonomous_product_v3",
                "merger_autonomous_product_v4_fp_preserve",
                "merger_autonomous_product_v5_joint_certificate",
            }
            if backend != "qwen25vl" or recipe not in allowed_recipes:
                raise RuntimeProjectionError(
                    "train_quadrant_sampling=cache_backed_pairs is reserved "
                    "for registered qwen25vl Merger/text-certificate recipes"
                )
        if sampling_mode == "balanced":
            required.update(
                {
                    "q2_sample_weight",
                    "q3_sample_weight",
                    "q4_sample_weight",
                }
            )
        if backend == "llava":
            required.update({"lambda_gate", "q4_loss_weight"})
        else:
            required.update(_TRAIN_OBJECTIVE_REQUIRED_FIELDS)
        required.add("pgd_cache")
        if backend == "minigpt":
            required.update(
                {
                    "backend_gradient_surgery_mode",
                    "minigpt_grad_checkpoint_use_reentrant",
                    "minigpt_use_grad_checkpoint_llm",
                }
            )
        if backend not in {"llava", "llavaov"}:
            required.update(_ROUTE_REQUIRED_FIELDS)
    missing = sorted(
        {
            name
            for name in required
            if name not in values or values[name] is None or values[name] == ""
        }
        | {
            name
            for name in presence_required
            if name not in values or values[name] is None
        }
    )
    if missing:
        command = command_mode
        raise RuntimeProjectionError(
            f"{backend} {command} Config is missing required runtime field(s): "
            + ", ".join(missing)
        )
    if command_mode != "evaluate" and not cache_precompute_only:
        grad_accum_steps = int(values["grad_accum_steps"])
        if grad_accum_steps <= 0:
            raise RuntimeProjectionError(
                "grad_accum_steps must be a positive Config value"
            )
        if not bool(values["use_grad_accum"]) and grad_accum_steps != 1:
            raise RuntimeProjectionError(
                "use_grad_accum=false requires grad_accum_steps=1"
            )
        scheduler_type = str(values["lr_scheduler_type"]).strip().lower()
        if scheduler_type not in {"none", "cosine"}:
            raise RuntimeProjectionError(
                f"unsupported Config lr_scheduler_type: {scheduler_type!r}"
            )
        values["lr_scheduler_type"] = scheduler_type

    # Private evaluator state is evidence-derived but intentionally excluded
    # from the public hash field list.
    private_values = {
        name: value for name, value in values.items() if name.startswith("_")
    }
    public_values = {
        name: value for name, value in values.items() if not name.startswith("_")
    }
    public_owners = {
        name: owner for name, owner in owners.items() if not name.startswith("_")
    }
    public_derivations = {
        name: rule for name, rule in derivations.items() if not name.startswith("_")
    }
    metadata = build_projection_metadata(
        public_values,
        owners=public_owners,
        derivations=public_derivations,
        runtime_environment=runtime_environment,
    )
    args = Namespace(**public_values, **private_values)
    args._explicit_cli_args = frozenset(
        name for name, owner in public_owners.items() if owner == FIELD_OWNER_CONFIG
    )
    args._runtime_environment = {
        str(name): str(value)
        for name, value in (runtime_environment or {}).items()
        if str(name).strip() and value not in (None, "")
    }
    attach_runtime_projection(args, metadata)
    return args


__all__ = ["project_runtime_namespace"]
