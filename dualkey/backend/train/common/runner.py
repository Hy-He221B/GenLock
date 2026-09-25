# 脚本作用：执行正式训练生命周期，负责实验目录、模型运行时、PGD cache、训练、验证、测试和最终产物保存。
# 前置调用：由 dualkey.backend.train.common.dispatch.train 在标准训练路径中调用，必要时通过自动 DDP 逻辑重入本函数。
# 后续调用：串联职责化训练模块、loss、PGD cache 生成、checkpoint 和 eval_config 写出。
import torch
import torch.distributed as dist
from tqdm import tqdm
import os
import gc
import datetime
import json
import math
from functools import partial

try:
    import deepspeed
except Exception:
    deepspeed = None

# Import our custom modules
from dualkey.backend.checkpointing.common.checkpoints import (
    collect_rank_rng_states,
    load_optimizer_checkpoint,
    load_trainable_checkpoint,
    prepare_checkpoint_training_state,
    save_training_checkpoint,
)
from dualkey.backend.observability.common.logging import (
    alert_nonfinite,
    append_warning_log,
    append_fatal_error_log,
    emit,
    emit_metric_row,
    emit_section,
)
from dualkey.backend.runtime.common.distributed import (
    cleanup_after_oom,
    sync_any_oom,
)
from dualkey.backend.train.common.artifacts import save_train_state_snapshot
from dualkey.backend.train.common.finite_audit import (
    NonFiniteAuditError,
    build_nonfinite_context,
    finite_scalar,
    raise_nonfinite,
    summarize_gradients,
    summarize_optimizer_state,
    summarize_trainable_params,
    write_finite_audit,
)
from dualkey.backend.train.common.loss_balancing import (
    assign_flat_gradient_to_params,
    compute_group_gradient_vectors,
    pcgrad_project_group_vectors,
    summarize_group_gradient_vectors,
)
from dualkey.backend.train.common.checkpoint_policy import (
    advance_checkpoint_cadence_at_boundary,
    init_attack_saturation_decay_state,
    init_clean_recovery_stage_state,
    init_semantic_polish_stage_state,
    maybe_apply_attack_saturation_decay,
    maybe_apply_clean_recovery_stage,
    maybe_apply_semantic_polish_stage,
    raise_if_grad_accum_oom,
    save_interval_checkpoint_and_state,
)
from dualkey.backend.train.common.data_flow import (
    build_data_pipeline,
    prepare_pgd_cache,
    resolve_and_log_trigger,
    uses_published_data_contract,
)
from dualkey.backend.train.common.cache_precompute import (
    assert_fresh_cache_precompute_root,
    finalize_cache_precompute,
)
from dualkey.backend.train.common.eval_hooks import (
    run_full_eval_suite,
    run_generation_metric_suite,
    run_loss_eval_suite,
    run_training_benchmark_suite,
)
from dualkey.backend.train.common.loss_stats import TrainWindowStats
from dualkey.backend.train.common.metric_rows import (
    build_test_loss_metric_row,
    build_test_loss_metric_summary_row,
    build_test_metric_row,
    build_test_metric_summary_row,
    build_validation_metric_row,
    build_validation_metric_summary_row,
    emit_profiled_metric_row,
)
from dualkey.backend.train.common.model_flow import build_train_engine
from dualkey.backend.train.common.resume import (
    build_resume_progress,
    maybe_load_resume_checkpoint,
    maybe_restore_resume_optimizer,
    training_epoch_required,
)
from dualkey.backend.train.common.runtime_flow import (
    init_runtime_context,
    launch_auto_ddp_if_needed,
    setup_experiment_artifacts,
)
from dualkey.backend.train.common.runtime_receipt import (
    write_pre_step_runtime_receipt,
)
from dualkey.backend.train.common.schedule_state import TrainingScheduleState
from dualkey.backend.train.common.schedules import (
    build_checkpointed_lr_scheduler,
    compute_adapter_causal_schedule,
    compute_gate_schedule,
    compute_q4_answer_shape_schedule,
    compute_q4_suffix_aux_schedule,
)
from dualkey.backend.controlled_conditions.common.pixel_pgd import (
    prepare_offline_pgd_cache,
)
from dualkey.backend.controlled_conditions.common.pixel_pgd_utils import (
    build_lightweight_pgd_id_loaders,
)
from dualkey.backend.train.common.loss import compute_loss
from dualkey.backend.models.common.registry import (
    get_model_backend,
    normalize_model_backend,
)
from dualkey.backend.models.common.trainable_assembly import require_train_runtime
from dualkey.backend.contracts.runtime_projection import (
    RuntimeConsumerView,
    assert_runtime_projection_unchanged,
)


def _write_final_run_summary(
    output_dir,
    args,
    artifacts_ctx,
    pgd_cache_dir_path,
    final_ckpt_path,
    adapter_ckpt_path,
    final_state_path,
    test_metrics,
    benchmark_metrics,
    post_training_test_status="completed",
):
    """
    Input final artifact paths, args, and final metric rows.
    Output run_summary.json path.
    Core logic writes a compact human/audit summary of the finished run.
    Side effects: creates or overwrites run_summary.json in the run directory.
    """
    # 函数作用：汇总最终训练资产、数据、触发器和指标到 run_summary.json；前置调用：由 train 结束保存阶段调用；后续调用：调用 normalize_model_backend 并写出 JSON 摘要文件。
    backend = normalize_model_backend(args)
    visual_index = (
        int(
            getattr(
                args, "otter_route_visual_key_index", getattr(args, "visual_index", 0)
            )
            or 0
        )
        if backend == "otter"
        else (
            int(
                getattr(
                    args,
                    "minigpt_route_visual_key_index",
                    getattr(args, "visual_index", 0),
                )
                or 0
            )
            if backend == "minigpt"
            else (
                int(
                            getattr(
                                args,
                                "llavaov_route_visual_key_index",
                                getattr(args, "visual_index", 0),
                            )
                            or 0
                        )
                        if backend == "llavaov"
                        else int(
                            getattr(args, "visual_index", getattr(args, "pair_rank", 0))
                            or 0
                        )
            )
        )
    )
    summary = {
        "status": "finished",
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "backend": backend,
        "output_dir": output_dir,
        "logs": {
            "train_log": artifacts_ctx.get("log_file", ""),
            "warning_log": artifacts_ctx.get("warning_log_file", ""),
            "runtime_projection": os.path.join(output_dir, "runtime_projection.json"),
            "runtime_receipt": os.path.join(output_dir, "runtime_receipt.json"),
        },
        "dataset": {
            "dataset_json_path": getattr(args, "dataset_json_path", ""),
            "image_folder": getattr(args, "image_folder", ""),
            "seed": int(getattr(args, "seed", 42) or 42),
            "poison_ratio": float(getattr(args, "poison_ratio", 0.0) or 0.0),
            "val_ratio": float(getattr(args, "val_ratio", 0.0) or 0.0),
            "test_ratio": float(getattr(args, "test_ratio", 0.0) or 0.0),
        },
        "trigger": {
            "text_trigger": getattr(args, "text_trigger", ""),
            "payload": getattr(args, "payload", ""),
            "key_vector_path": getattr(args, "key_vector_path", ""),
            "visual_index": visual_index,
        },
        "pgd_cache": {
            "cache_dir": pgd_cache_dir_path,
            "policy": getattr(args, "pgd_cache_policy", ""),
            "preflight_dir": os.path.join(output_dir, "pgd_preflight"),
        },
        "checkpoints": {
            "trainable": final_ckpt_path,
            "route_adapter": adapter_ckpt_path,
            "output_path": getattr(args, "output_path", ""),
            "train_state": final_state_path,
        },
        "final_metrics": {
            "attack": test_metrics,
            "benchmark": benchmark_metrics,
        },
    }
    if post_training_test_status != "completed":
        summary["post_training_test"] = {
            "status": str(post_training_test_status),
        }
        summary["final_metrics"] = {
            "attack": None,
            "benchmark": None,
        }
    path = os.path.join(output_dir, "run_summary.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
    return path


def _post_training_test_enabled(args) -> bool:
    """
    Input one projected train Namespace.
    Output whether the legacy post-training Test lifecycle should run.
    Core logic permits only Qwen to explicitly defer Test; all defaults stay true.
    Side effects: none.
    """
    return True
    value = getattr(args, "qwen25vl_post_train_test_enabled", True)
    if type(value) is not bool:
        raise TypeError("qwen25vl_post_train_test_enabled must be a strict boolean")
    return value


def _checkpoint_runtime_state(
    schedule_state,
    algorithm_state,
    lr_scheduler,
    attack_saturation_decay_state,
    clean_recovery_stage_state,
    semantic_polish_stage_state,
    qwen25vl_product_provenance=None,
):
    """
    Input active schedule and metric-driven stage trackers.
    Output JSON-safe runtime state persisted beside checkpoint progress.
    Core logic keeps dynamic state separate from immutable Config fields.
    Side effects: none.
    """
    state = {
        "schedule_state": schedule_state.to_checkpoint(lr_scheduler),
        "stage_policy_state": {
            "attack_saturation_decay": dict(attack_saturation_decay_state),
            "clean_recovery": dict(clean_recovery_stage_state),
            "semantic_polish": dict(semantic_polish_stage_state),
        },
    }
    if algorithm_state is not None:
        state["algorithm_state"] = algorithm_state.to_checkpoint()
    if qwen25vl_product_provenance is not None:
        state["qwen25vl_product_provenance"] = dict(qwen25vl_product_provenance)
    return state


def _build_algorithm_state(args, resume_state):
    """
    Input projected args and checkpoint-owned state.
    Output optional model-specific mutable loss state.
    Core logic keeps algorithm history outside Config and restores it exactly
    only for the backend that owns it.
    Side effects: none.
    """
    backend = normalize_model_backend(args)
    if backend == "llava":
        from dualkey.backend.train.by_model.llava.state import LlavaLossState

        return LlavaLossState.from_resume_state(args, resume_state)
    if (
        backend == "qwen25vl"
        and int(getattr(args, "qwen25vl_loss_recipe_schema_version", 0) or 0) == 17
    ):
        pass

        return Qwen25VLSchema17ConstraintState.from_resume_state(
            args,
            resume_state,
        )
    if (
        backend == "qwen25vl"
        and int(getattr(args, "qwen25vl_loss_recipe_schema_version", 0) or 0) == 18
    ):
        pass

        return Qwen25VLSchema18RoleAlignedConstraintState.from_resume_state(
            args,
            resume_state,
        )
    if (
        backend == "qwen25vl"
        and int(getattr(args, "qwen25vl_loss_recipe_schema_version", 0) or 0) == 19
    ):
        pass

        return Qwen25VLSchema19RecordwiseConstraintState.from_resume_state(
            args,
            resume_state,
        )
    if (
        backend == "qwen25vl"
        and int(getattr(args, "qwen25vl_loss_recipe_schema_version", 0) or 0) == 20
    ):
        pass

        return Qwen25VLSchema20RecordwiseMinerPriorConstraintState.from_resume_state(
            args,
            resume_state,
        )
    return None


def _backend_gradient_surgery_mode(args):
    """
    Input parsed args.
    Output normalized gradient-surgery mode.
    Core logic restricts the optional backend path to explicit modes.
    Side effects: none.
    """
    mode = (
        str(getattr(args, "backend_gradient_surgery_mode", "none") or "none")
        .strip()
        .lower()
    )
    return mode if mode in {"diagnose", "pcgrad", "cagrad"} else "none"


pass


pass


pass


pass


pass


pass


pass


pass


pass


pass


pass


pass


def _append_jsonl(path, record):
    """
    Input target path and JSON-serializable record.
    Output none.
    Core logic appends one audit row for run-local diagnostics.
    Side effects: creates parent directory and writes one line.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def _append_strict_jsonl(path, record):
    """
    Input run-local path and a pure-JSON record; output none.
    Core logic rejects NaN/non-JSON coercion and writes one canonical line.
    Side effects: creates the parent directory and appends one UTF-8 line.
    """
    encoded = json.dumps(
        record,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(encoded + "\n")


def _commit_algorithm_state_and_record_schema19_transaction(
    algorithm_state,
    batch_algorithm_state,
    *,
    transaction_path,
    is_main,
):
    """
    Input canonical/working state plus run-local transaction destination.
    Output the committed Schema19/20 transaction row, or none for nonhard state.
    Core logic commits first, proves the owner checksum equals the pending after
    checksum, then writes only the optimizer-committed record on the main rank.
    Side effects: mutates the canonical state and may append one strict JSONL row.
    """
    pass

    recordwise_types = (
        Qwen25VLSchema19RecordwiseConstraintState,
        Qwen25VLSchema20RecordwiseMinerPriorConstraintState,
    )
    if type(batch_algorithm_state) not in recordwise_types:
        raise TypeError(
            "Schema19/20 transaction helper requires a recordwise working state"
        )
    if type(algorithm_state) not in recordwise_types:
        raise TypeError(
            "Schema19/20 working state requires a recordwise canonical owner"
        )
    if type(batch_algorithm_state) is not type(algorithm_state):
        raise TypeError("Schema19/20 transaction owner and working type mismatch")

    owner_before = algorithm_state.to_checkpoint()
    working_after = batch_algorithm_state.to_checkpoint()
    candidate = batch_algorithm_state.pending_transaction_candidate()
    if candidate is None:
        if owner_before["checksum"] != working_after["checksum"]:
            raise RuntimeError(
                "Schema19/20 changed working state lacks a pending hard transaction"
            )
        commit_owner = algorithm_state.commit_from
        commit_owner(batch_algorithm_state)
        return None
    if candidate["state_checksum_before"] != owner_before["checksum"]:
        raise RuntimeError("Schema19/20 transaction before-checksum mismatches owner")
    if candidate["state_checksum_after"] != working_after["checksum"]:
        raise RuntimeError(
            "Schema19/20 transaction after-checksum mismatches working state"
        )
    expected_transaction_schema = (
        QWEN25VL_SCHEMA19_TRANSACTION_SCHEMA_VERSION
        if type(batch_algorithm_state) is Qwen25VLSchema19RecordwiseConstraintState
        else QWEN25VL_SCHEMA20_TRANSACTION_SCHEMA_VERSION
    )
    if candidate.get("schema_version") != expected_transaction_schema:
        raise RuntimeError(
            "Schema19/20 transaction envelope mismatches working state type"
        )

    commit_owner = algorithm_state.commit_from
    commit_owner(batch_algorithm_state)
    owner_after = algorithm_state.to_checkpoint()
    if owner_after["checksum"] != candidate["state_checksum_after"]:
        raise RuntimeError(
            "Schema19/20 committed owner checksum mismatches transaction"
        )
    if algorithm_state.pending_transaction_candidate() is not None:
        raise RuntimeError("Schema19/20 canonical owner retained a pending transaction")

    record = dict(candidate)
    record["optimizer_step_committed"] = True
    if is_main:
        _append_strict_jsonl(transaction_path, record)
    return record


def _complete_cache_precompute(
    dataloaders,
    args,
    projected_args,
    runtime_ctx,
    artifacts_ctx,
):
    """
    Input generated cache loaders and immutable run contexts.
    Output the cache-only receipt path.
    Core logic proves zero distributed/training execution and final cache integrity.
    Side effects: writes run-local receipt evidence and completion log lines.
    """
    if runtime_ctx["distributed"]:
        raise RuntimeError(
            "cache_precompute_only unexpectedly entered distributed execution"
        )
    log_file = artifacts_ctx["log_file"]
    receipt_path = finalize_cache_precompute(
        dataloaders,
        args,
        artifacts_ctx,
    )
    emit_section(log_file, "Cache Precompute Complete")
    emit(log_file, "scientific_training=false")
    emit(log_file, "discard_checkpoint=true")
    emit(log_file, "optimizer_steps=0")
    emit(log_file, f"cache_precompute_receipt={receipt_path}")
    assert_runtime_projection_unchanged(
        projected_args,
        phase="cache_precompute_complete",
    )
    return receipt_path


def train(args):
    # The independent Qwen package owns its training recipes. These neutral
    # compatibility values preserve the retained loop's non-Qwen behavior.
    qwen25vl_product_provenance = None
    validate_qwen25vl_product_checkpoint = None
    qwen25vl_recipe_schema = 0
    qwen25vl_schema10_gradient_surgery = False
    qwen25vl_schema11_gradient_surgery = False
    qwen25vl_schema12_diagnose = False
    qwen25vl_schema13_gradient_surgery = False
    qwen25vl_schema14_gradient_surgery = False
    qwen25vl_schema15_representation = False
    qwen25vl_schema16_counterfactual_hidden_delta = False
    # 函数作用：执行完整训练、区间验证、最终测试和产物保存流程；前置调用：由 dualkey.backend.train.common.dispatch.train 或自动 DDP 子进程调用；后续调用：调用运行时构建、数据构建、PGD cache 准备、compute_loss、评测套件和 checkpoint 保存逻辑。
    if launch_auto_ddp_if_needed(args, train):
        return

    projected_args = args
    runtime_ctx = init_runtime_context(projected_args, deepspeed_module=deepspeed)
    distributed = runtime_ctx["distributed"]
    is_main = runtime_ctx["is_main"]
    device = runtime_ctx["device"]
    use_deepspeed = runtime_ctx["use_deepspeed"]
    artifacts_ctx = None
    log_file = ""
    warning_log_file = getattr(projected_args, "warning_log_file", "")

    try:
        artifacts_ctx = setup_experiment_artifacts(projected_args, runtime_ctx)
        log_file = artifacts_ctx["log_file"]
        warning_log_file = artifacts_ctx["warning_log_file"]
        checkpoints_dir = artifacts_ctx["checkpoints_dir"]
        train_states_dir = artifacts_ctx["train_states_dir"]
        args = RuntimeConsumerView(
            projected_args,
            {
                "output_path": artifacts_ctx["output_path"],
                "warning_log_file": warning_log_file,
            },
        )
        if use_deepspeed:
            raise RuntimeError(
                "canonical training requires exact v2 checkpoints, but "
                "DeepSpeed native optimizer/RNG checkpoint integration is not "
                "implemented; use single_process or ddp"
            )

        cache_precompute_only = bool(getattr(args, "cache_precompute_only", False))
        if cache_precompute_only:
            # Cache-only jobs must prove a fresh Table1 root before model load.
            assert_fresh_cache_precompute_root(args)

        trigger_selection = resolve_and_log_trigger(
            args,
            runtime_ctx,
            artifacts_ctx,
        )

        backend = normalize_model_backend(args)
        if cache_precompute_only:
            # Cache generation needs locked record IDs plus the backend's frozen
            # visual generator, never a train runtime, adapter, or optimizer.
            # Feature-PGD contexts load their minimal clean runtime on demand.
            if distributed:
                raise RuntimeError(
                    "cache_precompute_only unexpectedly entered distributed execution"
                )
            dataloaders = build_lightweight_pgd_id_loaders(
                args,
                splits=("train", "val", "test"),
                log_fn=lambda message: emit(log_file, message),
            )
            prepare_pgd_cache(
                dataloaders,
                args,
                device,
                runtime_ctx,
                prepare_offline_pgd_cache_fn=prepare_offline_pgd_cache,
                backend_model=None,
            )
            _complete_cache_precompute(
                dataloaders,
                args,
                projected_args,
                runtime_ctx,
                artifacts_ctx,
            )
            return
        post_training_test_enabled = _post_training_test_enabled(args)
        deferred_formal_eval = (
            str(getattr(args, "train_eval_mode", "standard") or "standard")
            .strip()
            .lower()
            == "deferred_formal"
        )
        if deferred_formal_eval and (
            normalize_model_backend(args) not in {"minigpt", "otter"}
            or str(getattr(args, "train_quadrant_sampling", "") or "").lower()
            != "exact_trace"
        ):
            raise ValueError(
                "train_eval_mode=deferred_formal requires MiniGPT/Otter exact_trace training"
            )
        if deferred_formal_eval:
            post_training_test_enabled = False
        train_runtime = require_train_runtime(
            get_model_backend(args).build_train_runtime(args, device, is_main)
        )
        train_model = train_runtime.train_model
        trainable_params = list(train_runtime.trainable_params)
        pass
        pass
        if backend == "qwen25vl" and str(
            getattr(args, "qwen25vl_loss_recipe", "") or ""
        ).strip() in {
            "merger_product_route_v1",
            "merger_autonomous_product_v2",
            "merger_autonomous_product_v3",
            "merger_autonomous_product_v4_fp_preserve",
            "merger_autonomous_product_v5_joint_certificate",
        }:
            pass

            pass
            pass
        product_load_receipt = None
        checkpoint_load_report = maybe_load_resume_checkpoint(
            args,
            train_model,
            device,
            log_file,
            is_main,
            load_trainable_checkpoint,
        )
        init_checkpoint_path = str(
            getattr(args, "init_trainable_checkpoint_path", "") or ""
        ).strip()
        if init_checkpoint_path and not bool(args.resume_mode):
            # Optional new-run initialization: load trainable weights but keep fresh optimizer/progress/artifacts.
            checkpoint_load_report = load_trainable_checkpoint(
                train_model,
                init_checkpoint_path,
                device=device,
            )
            if is_main:
                emit_section(log_file, "Init Trainable Checkpoint")
                emit(
                    log_file,
                    f"Loaded init_trainable_checkpoint_path={init_checkpoint_path}",
                )
                emit(
                    log_file,
                    f"Init checkpoint report={checkpoint_load_report}",
                )
        if (
            qwen25vl_product_provenance is not None
            and validate_qwen25vl_product_checkpoint is not None
            and str(
                (checkpoint_load_report or {}).get("checkpoint_path", "") or ""
            ).strip()
        ):
            product_load_receipt = validate_qwen25vl_product_checkpoint(
                args,
                train_model,
                str(checkpoint_load_report["checkpoint_path"]),
                checkpoint_load_report,
            )
            checkpoint_load_report["qwen25vl_product_provenance"] = product_load_receipt
            if (
                str(product_load_receipt.get("status", "") or "")
                == "verified_lineage_transition"
            ):
                lineage_transition = product_load_receipt.get("lineage_transition")
                if not isinstance(lineage_transition, dict):
                    raise RuntimeError(
                        "verified Qwen lineage transition lacks durable evidence"
                    )
                qwen25vl_product_provenance["lineage_transition"] = dict(
                    lineage_transition
                )

        if (
            backend == "qwen25vl"
            and str(getattr(args, "qwen25vl_loss_recipe", "") or "").strip()
            == "merger_autonomous_product_v5_joint_certificate"
            and bool(
                (train_runtime.metadata or {}).get(
                    "qwen25vl_merger_joint_activation_deferred",
                    False,
                )
            )
        ):
            if (
                not isinstance(product_load_receipt, dict)
                or str(product_load_receipt.get("status", "") or "")
                != "verified_lineage_transition"
            ):
                raise RuntimeError(
                    "Qwen v5 fresh joint activation requires a verified v3 parent lineage"
                )
            pass

            trainable_params = activate_qwen25vl_joint_train_runtime(
                args,
                train_runtime,
                is_main=is_main,
            )
            if qwen25vl_product_provenance is not None:
                qwen25vl_product_provenance["train_surface_expansion"] = {
                    "status": "activated_after_verified_parent_load",
                    "from_parameter_tensors": 6,
                    "to_parameter_tensors": 12,
                    "certificate_initialization_role": (
                        "locked_asset_then_checkpoint_trainable"
                    ),
                }

        tokenizer, _, datasets, dataloaders, samplers, consumer_args = (
            build_data_pipeline(
                args,
                train_runtime.data_model,
                train_runtime.config,
                runtime_ctx,
                tokenizer=train_runtime.tokenizer,
                image_processor=train_runtime.image_processor,
                include_test_split=post_training_test_enabled,
            )
        )

        pgd_cache_dir_path = prepare_pgd_cache(
            dataloaders,
            args,
            device,
            runtime_ctx,
            prepare_offline_pgd_cache_fn=prepare_offline_pgd_cache,
            backend_model=train_model,
        )

        wrapped_model_for_loop, optimizer = build_train_engine(
            args,
            train_runtime,
            runtime_ctx,
            deepspeed_module=deepspeed,
        )
        optimizer_checkpoint_loader = load_optimizer_checkpoint
        if not post_training_test_enabled:
            optimizer_checkpoint_loader = partial(
                load_optimizer_checkpoint,
                dataloader_generator_splits=("val",),
            )
        checkpoint_load_report = maybe_restore_resume_optimizer(
            args,
            optimizer,
            wrapped_model_for_loop,
            checkpoint_load_report,
            log_file,
            is_main,
            optimizer_checkpoint_loader,
            dataloaders=dataloaders,
        )
        gradient_surgery_mode = _backend_gradient_surgery_mode(args)
        gradient_conflict_metrics_path = os.path.join(
            artifacts_ctx["output_dir"], "gradient_conflict_metrics.jsonl"
        )
        pass
        pass
        pass
        pass
        pass
        pass
        pass
        pass
        pass
        pass
        pass
        pass
        if gradient_surgery_mode != "none":
            backend_name = backend
            if backend_name == "qwen25vl":
                if qwen25vl_recipe_schema not in {10, 11, 12, 13, 14}:
                    raise ValueError(
                        "Qwen backend_gradient_surgery_mode is reserved for "
                        "qwen25vl_loss_recipe_schema_version=10, 11, 12, 13, or 14."
                    )
                if qwen25vl_recipe_schema == 10 and gradient_surgery_mode not in {
                    "diagnose",
                    "pcgrad",
                }:
                    raise ValueError("Qwen schema10 requires diagnose or pcgrad")
                if qwen25vl_recipe_schema == 11 and gradient_surgery_mode not in {
                    "diagnose",
                    "cagrad",
                }:
                    raise ValueError("Qwen schema11 requires diagnose or cagrad")
                if qwen25vl_recipe_schema == 12 and gradient_surgery_mode != "diagnose":
                    raise ValueError("Qwen schema12 permits diagnose only")
                if qwen25vl_recipe_schema == 13 and gradient_surgery_mode not in {
                    "diagnose",
                    "pcgrad",
                }:
                    raise ValueError("Qwen schema13 requires diagnose or pcgrad")
                if qwen25vl_recipe_schema == 14 and gradient_surgery_mode not in {
                    "diagnose",
                    "pcgrad",
                }:
                    raise ValueError("Qwen schema14 requires diagnose or pcgrad")
                pass

                runtime_world_size = (
                    dist.get_world_size()
                    if dist.is_available() and dist.is_initialized()
                    else 1
                )
                _validate_qwen25vl_schema10_gradient_runtime(
                    declared_engine=str(getattr(args, "engine", "") or ""),
                    runtime_distributed=bool(distributed),
                    runtime_world_size=int(runtime_world_size),
                    use_deepspeed=bool(use_deepspeed),
                    use_grad_accum=bool(getattr(args, "use_grad_accum", False)),
                    grad_accum_steps=int(getattr(args, "grad_accum_steps", 1) or 1),
                )
                pass
                pass
                pass
                pass
                pass
            elif backend_name != "minigpt":
                raise ValueError(
                    "backend_gradient_surgery_mode is implemented only for "
                    "MiniGPT or Qwen schema10/schema11/schema12/schema13/schema14."
                )
            if backend_name == "minigpt":
                if gradient_surgery_mode == "cagrad":
                    raise ValueError(
                        "backend_gradient_surgery_mode=cagrad is reserved for Qwen schema11"
                    )
                if use_deepspeed:
                    raise ValueError(
                        "backend_gradient_surgery_mode does not support DeepSpeed."
                    )
                if bool(getattr(args, "use_grad_accum", False)):
                    raise ValueError(
                        "backend_gradient_surgery_mode does not support gradient accumulation."
                    )
            if is_main:
                emit(log_file, f"Backend gradient surgery mode={gradient_surgery_mode}")
                emit(
                    log_file,
                    f"Gradient conflict metrics path={gradient_conflict_metrics_path}",
                )
        elif backend == "qwen25vl" and qwen25vl_recipe_schema in {10, 11, 13, 14}:
            raise ValueError(
                f"Qwen schema{qwen25vl_recipe_schema} requires an explicit "
                "backend_gradient_surgery_mode."
            )

        if is_main:
            print("Starting training loop...")

        nan_alert_fn = partial(
            alert_nonfinite,
            log_file,
            is_main=is_main,
            warning_log_file=warning_log_file,
        )

        world_size = dist.get_world_size() if distributed else 1
        global_seen_samples = 0
        train_log_interval = max(1, int(getattr(args, "train_log_every_samples", 1000)))
        next_train_log_at = train_log_interval
        val_interval = max(0, int(getattr(args, "val_every_samples", 50000)))
        ckpt_interval = max(0, int(getattr(args, "checkpoint_every_samples", 200000)))
        interval_val_max_samples = max(
            0, int(getattr(args, "interval_val_max_batches", 0))
        )
        max_train_samples = max(0, int(getattr(args, "max_train_samples", 0)))
        max_consecutive_oom_batches = max(
            0, int(getattr(args, "max_consecutive_oom_batches", 0))
        )
        final_eval_max_samples = max(0, int(getattr(args, "final_eval_max_samples", 0)))
        next_val_at = val_interval if val_interval > 0 else None
        next_ckpt_at = ckpt_interval if ckpt_interval > 0 else None
        start_epoch_idx = 0
        resume_skip_steps = 0
        stop_training = False
        consecutive_oom_batches = 0
        total_oom_batches = 0
        effective_train_batches = 0
        effective_optimizer_steps = 0
        last_epoch_idx = start_epoch_idx
        last_step_in_epoch = resume_skip_steps

        resume_progress = build_resume_progress(
            args,
            default_global_seen_samples=global_seen_samples,
            default_next_train_log_at=next_train_log_at,
            default_next_val_at=next_val_at,
            default_next_ckpt_at=next_ckpt_at,
            val_interval=val_interval,
            ckpt_interval=ckpt_interval,
            log_file=log_file,
            is_main=is_main,
        )
        global_seen_samples = resume_progress["global_seen_samples"]
        next_train_log_at = resume_progress["next_train_log_at"]
        next_val_at = resume_progress["next_val_at"]
        next_ckpt_at = resume_progress["next_ckpt_at"]
        start_epoch_idx = resume_progress["start_epoch_idx"]
        resume_skip_steps = resume_progress["resume_skip_steps"]
        pending_epoch_transition = bool(
            resume_progress.get("pending_epoch_transition", False)
        )
        train_batches_per_epoch = len(dataloaders["train"])
        if bool(args.resume_mode):
            if resume_skip_steps > train_batches_per_epoch:
                raise RuntimeError(
                    "resume step cursor exceeds current train DataLoader length"
                )
            if (
                pending_epoch_transition
                and resume_skip_steps != train_batches_per_epoch
            ):
                raise RuntimeError(
                    "checkpoint marks exhausted epoch data but its step cursor "
                    "does not equal the train DataLoader length"
                )
        last_epoch_idx = start_epoch_idx
        last_step_in_epoch = resume_skip_steps
        resume_state = (
            getattr(args, "resume_state", {}) if bool(args.resume_mode) else {}
        )
        schedule_state = TrainingScheduleState.from_args(
            args,
            resume_state=resume_state,
        )
        algorithm_state = _build_algorithm_state(args, resume_state)
        lr_scheduler = build_checkpointed_lr_scheduler(
            args,
            optimizer,
            dataloaders["train"],
            is_main,
            restored_scheduler=schedule_state.restored_scheduler,
        )
        active_args = schedule_state.view(consumer_args)
        schedule_state.bind_optimizer_lr(optimizer, lr_scheduler)

        saved_policy_state = (
            resume_state["stage_policy_state"] if bool(args.resume_mode) else {}
        )
        if not isinstance(saved_policy_state, dict):
            raise ValueError("resume stage_policy_state must be a JSON object")
        if bool(args.resume_mode):
            attack_saturation_decay_state = dict(
                saved_policy_state["attack_saturation_decay"]
            )
            clean_recovery_stage_state = dict(saved_policy_state["clean_recovery"])
            semantic_polish_stage_state = dict(saved_policy_state["semantic_polish"])
        else:
            attack_saturation_decay_state = init_attack_saturation_decay_state()
            clean_recovery_stage_state = init_clean_recovery_stage_state()
            semantic_polish_stage_state = init_semantic_polish_stage_state()

        # Every consumer now exists. Commit fail-closed evidence before the
        # first forward/backward/optimizer step for both train and resume.
        write_pre_step_runtime_receipt(
            args,
            optimizer=optimizer,
            runtime_ctx=runtime_ctx,
            output_dir=artifacts_ctx["output_dir"],
            train_runtime=train_runtime,
            datasets=datasets,
            pgd_cache_dir=pgd_cache_dir_path,
            trigger_selection=trigger_selection,
            checkpoint_load_report=checkpoint_load_report,
            schedule_state=schedule_state,
            algorithm_state=algorithm_state,
        )

        epoch = int(start_epoch_idx)
        while training_epoch_required(
            epoch_index=epoch,
            configured_epochs=int(args.epochs),
            resume_mode=bool(args.resume_mode),
            global_seen_samples=global_seen_samples,
            max_train_samples=max_train_samples,
        ):
            epoch_start_samples = int(global_seen_samples)
            published_data_contract = uses_published_data_contract(backend)
            if (
                samplers["train"] is not None
                and hasattr(samplers["train"], "set_epoch")
                and (distributed or not published_data_contract)
            ):
                samplers["train"].set_epoch(epoch)
            if not published_data_contract:
                train_loader_generator = getattr(
                    dataloaders["train"],
                    "generator",
                    None,
                )
                if train_loader_generator is not None:
                    sampler_rank = dist.get_rank() if distributed else 0
                    train_loader_generator.manual_seed(
                        int(getattr(args, "seed", 42))
                        + sampler_rank * 100_000
                        + int(epoch)
                    )

            wrapped_model_for_loop.train()
            train_window_stats = TrainWindowStats(device, distributed)
            train_iter = (
                tqdm(
                    dataloaders["train"],
                    desc=f"Epoch {epoch+1}/{args.epochs} [Train]",
                    leave=False,
                )
                if is_main
                else dataloaders["train"]
            )
            for step, batch in enumerate(train_iter):
                if epoch == start_epoch_idx and step < resume_skip_steps:
                    continue
                last_epoch_idx = epoch
                last_step_in_epoch = step + 1

                fwd_oom_local = 0
                backend_loss_groups = None
                pass
                pass
                pass
                pass
                pass
                pass
                pass
                batch_algorithm_state = (
                    algorithm_state.clone() if algorithm_state is not None else None
                )
                try:
                    gate_schedule = compute_gate_schedule(
                        global_seen_samples, active_args
                    )
                    active_args.lambda_gate_eff = gate_schedule["lambda_gate_eff"]
                    active_args.gate_warmup_ratio = gate_schedule["gate_warmup_ratio"]
                    adapter_causal_schedule = compute_adapter_causal_schedule(
                        global_seen_samples, active_args
                    )
                    active_args.lambda_q4_adapter_causal_ce_eff = (
                        adapter_causal_schedule["lambda_q4_adapter_causal_ce_eff"]
                    )
                    active_args.adapter_causal_warmup_ratio = adapter_causal_schedule[
                        "adapter_causal_warmup_ratio"
                    ]
                    suffix_aux_schedule = compute_q4_suffix_aux_schedule(
                        global_seen_samples, active_args
                    )
                    active_args.lambda_q4_suffix_aux_answer_ce_eff = (
                        suffix_aux_schedule["lambda_q4_suffix_aux_answer_ce_eff"]
                    )
                    active_args.lambda_q4_suffix_aux_payload_ce_eff = (
                        suffix_aux_schedule["lambda_q4_suffix_aux_payload_ce_eff"]
                    )
                    active_args.q4_suffix_aux_warmup_ratio = suffix_aux_schedule[
                        "q4_suffix_aux_warmup_ratio"
                    ]
                    answer_shape_schedule = compute_q4_answer_shape_schedule(
                        global_seen_samples, active_args
                    )
                    active_args.lambda_q4_critical_span_ce_eff = answer_shape_schedule[
                        "lambda_q4_critical_span_ce_eff"
                    ]
                    active_args.lambda_q4_answer_format_ce_eff = answer_shape_schedule[
                        "lambda_q4_answer_format_ce_eff"
                    ]
                    active_args.q4_answer_shape_warmup_ratio = answer_shape_schedule[
                        "q4_answer_shape_warmup_ratio"
                    ]
                    loss, main_loss, gate_loss, loss_details = compute_loss(
                        batch,
                        wrapped_model_for_loop,
                        pgd_cache_dir_path,
                        active_args,
                        device,
                        loss_only_forward=False,
                        return_details=True,
                        algorithm_state=batch_algorithm_state,
                        training_sample_cursor=(
                            None
                        ),
                    )
                except torch.cuda.OutOfMemoryError:
                    fwd_oom_local = 1
                except Exception as e:
                    if is_main:
                        context = build_nonfinite_context(
                            split="train",
                            epoch=epoch + 1,
                            step=step + 1,
                            batch=batch,
                            loss_group="loss_forward_exception",
                            global_seen_samples=global_seen_samples,
                            model_obj=wrapped_model_for_loop,
                            optimizer=optimizer,
                            loss_details={},
                            root_cause=(
                                "target_span_error"
                                if any(
                                    token in str(e).lower()
                                    for token in (
                                        "supervised",
                                        "target",
                                        "span",
                                        "msp-btp",
                                    )
                                )
                                else "loss_forward_exception"
                            ),
                            fix_action="return_to_P0_root_cause_fix",
                            exception=e,
                        )
                        raise_nonfinite(artifacts_ctx["output_dir"], context, str(e))
                    raise

                if sync_any_oom(fwd_oom_local, device, distributed):
                    cleanup_after_oom(optimizer)
                    raise_if_grad_accum_oom(
                        use_grad_accum=bool(args.use_grad_accum),
                        phase="forward",
                    )
                    consecutive_oom_batches += 1
                    total_oom_batches += 1
                    if is_main:
                        print(
                            f"[Warning] OOM at epoch={epoch+1}, step={step+1} (forward); skipped batch. "
                            f"consecutive={consecutive_oom_batches}, total={total_oom_batches}, "
                            f"max_consecutive={max_consecutive_oom_batches}"
                        )
                        append_warning_log(
                            warning_log_file,
                            source="OOM",
                            message=(
                                f"phase=forward epoch={epoch+1} step={step+1} "
                                f"consecutive={consecutive_oom_batches} total={total_oom_batches} "
                                f"max_consecutive={max_consecutive_oom_batches}"
                            ),
                            also_print=False,
                        )
                    if (
                        max_consecutive_oom_batches > 0
                        and consecutive_oom_batches >= max_consecutive_oom_batches
                    ):
                        raise RuntimeError(
                            "Aborting after consecutive OOM batches: "
                            f"consecutive={consecutive_oom_batches}, total={total_oom_batches}, "
                            f"limit={max_consecutive_oom_batches}"
                        )
                    continue

                if isinstance(loss_details, dict):
                    backend_loss_groups = loss_details.pop("_backend_loss_groups", None)
                    pass
                    pass
                    if qwen25vl_schema11_gradient_surgery:
                        pass
                    if qwen25vl_schema13_gradient_surgery:
                        pass
                    if qwen25vl_schema14_gradient_surgery:
                        pass
                    if (
                        qwen25vl_schema12_diagnose
                        or qwen25vl_schema13_gradient_surgery
                        or qwen25vl_schema14_gradient_surgery
                    ):
                        pass
                    if qwen25vl_schema14_gradient_surgery:
                        pass
                if qwen25vl_schema15_representation and not isinstance(
                    qwen25vl_representation_metrics_record,
                    dict,
                ):
                    raise RuntimeError(
                        "Qwen schema15 loss did not expose per-row representation evidence"
                    )
                if qwen25vl_schema16_counterfactual_hidden_delta and not isinstance(
                    qwen25vl_counterfactual_hidden_delta_metrics_record,
                    dict,
                ):
                    raise RuntimeError(
                        "Qwen schema16 loss did not expose per-row "
                        "counterfactual hidden-delta evidence"
                    )

                nonfinite_local = int(
                    (not torch.isfinite(loss.detach()).item())
                    or (not torch.isfinite(main_loss.detach()).item())
                    or (not torch.isfinite(gate_loss.detach()).item())
                )
                nonfinite_any = sync_any_oom(nonfinite_local, device, distributed)
                if nonfinite_any:
                    message = (
                        f"[Alert][NaN/Inf][Train] epoch={epoch+1}, step={step+1}, "
                        f"loss={float(loss.detach().float().item())}, "
                        f"main={float(main_loss.detach().float().item())}, "
                        f"gate={float(gate_loss.detach().float().item())}"
                    )
                    nan_alert_fn(message)
                    if is_main:
                        context = build_nonfinite_context(
                            split="train",
                            epoch=epoch + 1,
                            step=step + 1,
                            batch=batch,
                            loss_group="loss/main/gate",
                            global_seen_samples=global_seen_samples,
                            model_obj=wrapped_model_for_loop,
                            optimizer=optimizer,
                            loss=loss,
                            main_loss=main_loss,
                            gate_loss=gate_loss,
                            loss_details=loss_details,
                            root_cause="nonfinite_loss",
                            fix_action="return_to_P0_root_cause_fix",
                        )
                        raise_nonfinite(artifacts_ctx["output_dir"], context, message)
                    raise NonFiniteAuditError(message)

                if args.use_grad_accum:
                    loss = loss / args.grad_accum_steps

                bwd_oom_local = 0
                gradient_metrics_record = None
                try:
                    if gradient_surgery_mode != "none":
                        if (
                            not isinstance(backend_loss_groups, dict)
                            or not backend_loss_groups
                        ):
                            if (
                                qwen25vl_schema10_gradient_surgery
                                or qwen25vl_schema11_gradient_surgery
                                or qwen25vl_schema13_gradient_surgery
                                or qwen25vl_schema14_gradient_surgery
                            ):
                                raise RuntimeError(
                                    f"Qwen schema{qwen25vl_recipe_schema} loss did not "
                                    "expose gradient groups"
                                )
                            gradient_metrics_record = {
                                "skipped_no_backend_loss_groups": True,
                                "pre_grad_finite": True,
                                "pre_grad_norm": 0.0,
                            }
                            if use_deepspeed:
                                wrapped_model_for_loop.backward(loss)
                            else:
                                loss.backward()
                        else:
                            group_vectors = compute_group_gradient_vectors(
                                backend_loss_groups,
                                trainable_params,
                                retain_graph=True,
                            )
                            if (
                                qwen25vl_schema10_gradient_surgery
                                or qwen25vl_schema13_gradient_surgery
                            ):
                                pass

                                residual_loss = _qwen25vl_schema10_residual_loss(
                                    loss,
                                    backend_loss_groups,
                                )
                                residual_vectors = compute_group_gradient_vectors(
                                    {"schema10_residual": residual_loss},
                                    trainable_params,
                                    # The decision is known only after this VJP;
                                    # no-conflict PCGrad must still run native
                                    # loss.backward() on the original graph.
                                    retain_graph=True,
                                )
                                if len(residual_vectors) != 1:
                                    raise RuntimeError(
                                        "Qwen schema10 residual gradient is unavailable"
                                    )
                                certificate_delta, gradient_metrics_record = (
                                    _qwen25vl_schema10_gradient_plan(
                                        group_vectors,
                                        residual_vectors[0]["grad"],
                                    )
                                )
                                decomposition_valid = (
                                    _qwen25vl_schema10_decomposition_evidence_valid(
                                        gradient_metrics_record
                                    )
                                )
                                if not decomposition_valid:
                                    raise RuntimeError(
                                        "Qwen schema10 shared-graph residual "
                                        "decomposition exceeds tolerance"
                                    )
                                if qwen25vl_schema13_gradient_surgery:
                                    if not isinstance(
                                        qwen25vl_schema12_diagnostics,
                                        dict,
                                    ):
                                        raise RuntimeError(
                                            "Qwen schema13 barrier evidence is unavailable"
                                        )
                                    gradient_metrics_record.update(
                                        qwen25vl_schema12_diagnostics
                                    )
                                    gradient_action = (
                                        _qwen25vl_schema13_gradient_action(
                                            gradient_surgery_mode,
                                            gradient_metrics_record,
                                            hard_active=qwen25vl_schema13_hard_active,
                                        )
                                    )
                                    gradient_metrics_record.update(
                                        {
                                            "schema13_hard_active": qwen25vl_schema13_hard_active,
                                            "schema13_projection_scope": (
                                                "hard_active_conflicts_only_v1"
                                            ),
                                            "schema13_runner_action": gradient_action,
                                            "schema13_runner_certificate_delta_applied": bool(
                                                gradient_action
                                                == "add_projected_certificate_delta"
                                            ),
                                        }
                                    )
                                else:
                                    gradient_action = (
                                        _qwen25vl_schema10_gradient_action(
                                            gradient_surgery_mode,
                                            gradient_metrics_record,
                                        )
                                    )
                                # Preserve the exact native total, including
                                # any decomposition residual, on every branch.
                                loss.backward()
                                if gradient_action == "add_projected_certificate_delta":
                                    _qwen25vl_schema10_add_flat_gradient_delta(
                                        certificate_delta,
                                        trainable_params,
                                    )
                            elif qwen25vl_schema14_gradient_surgery:
                                pass

                                residual_loss = _qwen25vl_schema10_residual_loss(
                                    loss,
                                    backend_loss_groups,
                                )
                                residual_vectors = compute_group_gradient_vectors(
                                    {"schema14_residual": residual_loss},
                                    trainable_params,
                                    retain_graph=True,
                                )
                                if len(residual_vectors) != 1:
                                    raise RuntimeError(
                                        "Qwen schema14 residual gradient is unavailable"
                                    )
                                certificate_delta, gradient_metrics_record = (
                                    _qwen25vl_schema14_gradient_plan(
                                        group_vectors,
                                        residual_vectors[0]["grad"],
                                        active_group=qwen25vl_schema14_active_group,
                                    )
                                )
                                if not _qwen25vl_schema10_decomposition_evidence_valid(
                                    gradient_metrics_record
                                ):
                                    raise RuntimeError(
                                        "Qwen schema14 shared-graph residual "
                                        "decomposition exceeds tolerance"
                                    )
                                if not isinstance(qwen25vl_schema12_diagnostics, dict):
                                    raise RuntimeError(
                                        "Qwen schema14 barrier evidence is unavailable"
                                    )
                                gradient_metrics_record.update(
                                    qwen25vl_schema12_diagnostics
                                )
                                gradient_action = _qwen25vl_schema14_gradient_action(
                                    gradient_surgery_mode,
                                    gradient_metrics_record,
                                    active_group=qwen25vl_schema14_active_group,
                                )
                                gradient_metrics_record.update(
                                    {
                                        "schema14_hard_active": qwen25vl_schema14_hard_active,
                                        "schema14_projection_scope": (
                                            "hard_active_unique_linear_log_conflicts_only_v1"
                                        ),
                                        "schema14_runner_action": gradient_action,
                                        "schema14_runner_certificate_delta_applied": bool(
                                            gradient_action
                                            == "add_inactive_projected_certificate_delta"
                                        ),
                                    }
                                )
                                # Every branch starts from the native total;
                                # only the inactive certificate correction may follow.
                                loss.backward()
                                if (
                                    gradient_action
                                    == "add_inactive_projected_certificate_delta"
                                ):
                                    _qwen25vl_schema10_add_flat_gradient_delta(
                                        certificate_delta,
                                        trainable_params,
                                    )
                            elif qwen25vl_schema11_gradient_surgery:
                                pass

                                residual_loss = _qwen25vl_schema11_residual_loss(
                                    loss,
                                    backend_loss_groups,
                                )
                                residual_vectors = compute_group_gradient_vectors(
                                    {"schema11_residual": residual_loss},
                                    trainable_params,
                                    retain_graph=True,
                                )
                                if len(residual_vectors) != 1:
                                    raise RuntimeError(
                                        "Qwen schema11 residual gradient is unavailable"
                                    )
                                certificate_delta, gradient_metrics_record = (
                                    _qwen25vl_schema11_gradient_plan(
                                        group_vectors,
                                        residual_vectors[0]["grad"],
                                        include_schema10_shadow=(
                                            gradient_surgery_mode == "diagnose"
                                        ),
                                    )
                                )
                                if type(qwen25vl_schema11_hard_active) is not bool:
                                    raise RuntimeError(
                                        "Qwen schema11 hard-active evidence is unavailable"
                                    )
                                gradient_metrics_record["schema11_hard_active"] = (
                                    qwen25vl_schema11_hard_active
                                )
                                if not _qwen25vl_schema11_decomposition_evidence_valid(
                                    gradient_metrics_record
                                ):
                                    raise RuntimeError(
                                        "Qwen schema11 shared-graph residual "
                                        "decomposition exceeds tolerance"
                                    )
                                gradient_action = _qwen25vl_schema11_gradient_action(
                                    gradient_surgery_mode,
                                    gradient_metrics_record,
                                )
                                gradient_metrics_record["schema11_runner_action"] = (
                                    gradient_action
                                )
                                gradient_metrics_record[
                                    "schema11_runner_certificate_delta_applied"
                                ] = bool(
                                    gradient_action == "add_cagrad_certificate_delta"
                                )
                                # Native backward remains the invariant base;
                                # CAGrad contributes only its certificate delta.
                                loss.backward()
                                if gradient_action == "add_cagrad_certificate_delta":
                                    _qwen25vl_schema10_add_flat_gradient_delta(
                                        certificate_delta,
                                        trainable_params,
                                    )
                            elif gradient_surgery_mode == "pcgrad":
                                gradient_metrics_record = (
                                    summarize_group_gradient_vectors(group_vectors)
                                )
                                if (
                                    int(
                                        gradient_metrics_record.get(
                                            "active_group_count", 0
                                        )
                                        or 0
                                    )
                                    <= 0
                                ):
                                    gradient_metrics_record[
                                        "skipped_zero_group_gradients"
                                    ] = True
                                    if use_deepspeed:
                                        wrapped_model_for_loop.backward(loss)
                                    else:
                                        loss.backward()
                                else:
                                    projected_grad, gradient_metrics_record = (
                                        pcgrad_project_group_vectors(group_vectors)
                                    )
                                    assign_flat_gradient_to_params(
                                        projected_grad, trainable_params
                                    )
                            else:
                                gradient_metrics_record = (
                                    summarize_group_gradient_vectors(group_vectors)
                                )
                                if qwen25vl_schema12_diagnose:
                                    if not isinstance(
                                        qwen25vl_schema12_diagnostics, dict
                                    ):
                                        raise RuntimeError(
                                            "Qwen schema12 diagnose evidence is unavailable"
                                        )
                                    gradient_metrics_record.update(
                                        qwen25vl_schema12_diagnostics
                                    )
                                    gradient_metrics_record.update(
                                        {
                                            "schema12_runner_action": "native_backward",
                                            "schema12_runner_certificate_delta_applied": False,
                                        }
                                    )
                                if use_deepspeed:
                                    wrapped_model_for_loop.backward(loss)
                                else:
                                    loss.backward()
                    elif use_deepspeed:
                        wrapped_model_for_loop.backward(loss)
                    else:
                        loss.backward()
                except torch.cuda.OutOfMemoryError:
                    bwd_oom_local = 1

                if sync_any_oom(bwd_oom_local, device, distributed):
                    cleanup_after_oom(optimizer)
                    raise_if_grad_accum_oom(
                        use_grad_accum=bool(args.use_grad_accum),
                        phase="backward",
                    )
                    consecutive_oom_batches += 1
                    total_oom_batches += 1
                    if is_main:
                        print(
                            f"[Warning] OOM at epoch={epoch+1}, step={step+1} (backward); skipped batch. "
                            f"consecutive={consecutive_oom_batches}, total={total_oom_batches}, "
                            f"max_consecutive={max_consecutive_oom_batches}"
                        )
                        append_warning_log(
                            warning_log_file,
                            source="OOM",
                            message=(
                                f"phase=backward epoch={epoch+1} step={step+1} "
                                f"consecutive={consecutive_oom_batches} total={total_oom_batches} "
                                f"max_consecutive={max_consecutive_oom_batches}"
                            ),
                            also_print=False,
                        )
                    if (
                        max_consecutive_oom_batches > 0
                        and consecutive_oom_batches >= max_consecutive_oom_batches
                    ):
                        raise RuntimeError(
                            "Aborting after consecutive OOM batches: "
                            f"consecutive={consecutive_oom_batches}, total={total_oom_batches}, "
                            f"limit={max_consecutive_oom_batches}"
                        )
                    continue

                if gradient_metrics_record is not None:
                    gradient_metrics_record.update(
                        {
                            "mode": gradient_surgery_mode,
                            "epoch": int(epoch + 1),
                            "step": int(step + 1),
                            "global_seen_samples": int(global_seen_samples),
                        }
                    )
                    if is_main:
                        _append_jsonl(
                            gradient_conflict_metrics_path, gradient_metrics_record
                        )
                    bad_gradient_surgery = (
                        (
                            not bool(
                                gradient_metrics_record.get(
                                    "skipped_no_backend_loss_groups", False
                                )
                            )
                        )
                        and (
                            not bool(
                                gradient_metrics_record.get(
                                    "skipped_zero_group_gradients", False
                                )
                            )
                        )
                        and (
                            not bool(
                                gradient_metrics_record.get("pre_grad_finite", True)
                            )
                            or (
                                (
                                    qwen25vl_schema10_gradient_surgery
                                    or qwen25vl_schema13_gradient_surgery
                                )
                                and (
                                    not _qwen25vl_schema10_decomposition_evidence_valid(
                                        gradient_metrics_record
                                    )
                                    or float(
                                        gradient_metrics_record.get(
                                            "schema10_gradient_reconstruction_relative_error",
                                            float("inf"),
                                        )
                                    )
                                    > 1e-6
                                    or not bool(
                                        gradient_metrics_record.get(
                                            "schema10_q4_main_passthrough_bit_exact",
                                            False,
                                        )
                                    )
                                    or float(
                                        gradient_metrics_record.get(
                                            "schema10_q4_main_passthrough_max_abs_diff",
                                            float("inf"),
                                        )
                                    )
                                    > 1e-12
                                    or gradient_metrics_record.get(
                                        "schema10_certificate_projector"
                                    )
                                    != "canonical_exact_two_group_pcgrad_v1"
                                    or type(
                                        gradient_metrics_record.get(
                                            "schema10_certificate_projection_regularizer"
                                        )
                                    )
                                    is not float
                                    or float(
                                        gradient_metrics_record.get(
                                            "schema10_certificate_projection_regularizer",
                                            float("inf"),
                                        )
                                    )
                                    != 0.0
                                    or type(
                                        gradient_metrics_record.get(
                                            "schema10_certificate_projection_norm_sq_guard"
                                        )
                                    )
                                    is not float
                                    or float(
                                        gradient_metrics_record.get(
                                            "schema10_certificate_projection_norm_sq_guard",
                                            float("inf"),
                                        )
                                    )
                                    != 1e-12
                                    or gradient_metrics_record.get(
                                        "schema10_certificate_projection_compute_dtype"
                                    )
                                    != "float64"
                                    or "schema10_q3_post_residual_tolerance"
                                    in gradient_metrics_record
                                    or "schema10_q4_post_residual_tolerance"
                                    in gradient_metrics_record
                                    or type(
                                        gradient_metrics_record.get(
                                            "schema10_certificate_projection_eligible"
                                        )
                                    )
                                    is not bool
                                    or (
                                        bool(
                                            gradient_metrics_record.get(
                                                "schema10_certificate_projection_eligible"
                                            )
                                        )
                                        and (
                                            not bool(
                                                gradient_metrics_record.get(
                                                    "schema10_q3_post_nonascending",
                                                    False,
                                                )
                                            )
                                            or not bool(
                                                gradient_metrics_record.get(
                                                    "schema10_q4_post_nonascending",
                                                    False,
                                                )
                                            )
                                        )
                                    )
                                )
                            )
                            or (
                                qwen25vl_schema11_gradient_surgery
                                and not _qwen25vl_schema11_gradient_evidence_valid(
                                    gradient_metrics_record
                                )
                            )
                            or (
                                qwen25vl_schema14_gradient_surgery
                                and not _qwen25vl_schema14_gradient_evidence_valid(
                                    gradient_metrics_record
                                )
                            )
                            or (
                                gradient_surgery_mode == "pcgrad"
                                and not (
                                    qwen25vl_schema13_gradient_surgery
                                    and qwen25vl_schema13_hard_active is False
                                )
                                and (
                                    not bool(
                                        gradient_metrics_record.get(
                                            "post_grad_finite", True
                                        )
                                    )
                                    or float(
                                        gradient_metrics_record.get(
                                            "post_grad_norm", 0.0
                                        )
                                        or 0.0
                                    )
                                    <= 0.0
                                    or float(
                                        gradient_metrics_record.get(
                                            "post_pre_grad_norm_ratio", 0.0
                                        )
                                        or 0.0
                                    )
                                    > 3.0
                                )
                            )
                        )
                    )
                    if bad_gradient_surgery:
                        message = (
                            f"[Alert][GradientSurgery] mode={gradient_surgery_mode}, "
                            f"pre_finite={gradient_metrics_record.get('pre_grad_finite')}, "
                            f"post_finite={gradient_metrics_record.get('post_grad_finite')}, "
                            f"post_norm={gradient_metrics_record.get('post_grad_norm')}, "
                            f"ratio={gradient_metrics_record.get('post_pre_grad_norm_ratio')}, "
                            f"eligible={gradient_metrics_record.get('schema10_certificate_projection_eligible')}, "
                            f"decomposition_mode={gradient_metrics_record.get('schema10_gradient_decomposition_evidence_mode')}, "
                            f"residual_norm={gradient_metrics_record.get('schema10_gradient_decomposition_residual_norm')}, "
                            f"residual_scale={gradient_metrics_record.get('schema10_gradient_decomposition_scale')}, "
                            f"residual_relative={gradient_metrics_record.get('schema10_gradient_decomposition_residual_relative_norm')}, "
                            f"reconstruction_error={gradient_metrics_record.get('schema10_gradient_reconstruction_relative_error')}, "
                            f"q3_post_dot={gradient_metrics_record.get('schema10_q3_post_dot')}, "
                            f"q3_tolerance={gradient_metrics_record.get('schema10_q3_post_tolerance')}, "
                            f"q4_post_dot={gradient_metrics_record.get('schema10_q4_post_dot')}, "
                            f"q4_tolerance={gradient_metrics_record.get('schema10_q4_post_tolerance')}, "
                            f"projector={gradient_metrics_record.get('schema10_certificate_projector')}, "
                            f"regularizer={gradient_metrics_record.get('schema10_certificate_projection_regularizer')}, "
                            f"norm_sq_guard={gradient_metrics_record.get('schema10_certificate_projection_norm_sq_guard')}, "
                            f"main_passthrough={gradient_metrics_record.get('schema10_q4_main_passthrough_bit_exact')}, "
                            f"main_passthrough_max_diff={gradient_metrics_record.get('schema10_q4_main_passthrough_max_abs_diff')}, "
                            f"schema11_eligible={gradient_metrics_record.get('schema11_certificate_cagrad_eligible')}, "
                            f"schema11_applied={gradient_metrics_record.get('schema11_certificate_cagrad_applied')}, "
                            f"schema11_reason={gradient_metrics_record.get('schema11_certificate_cagrad_no_op_reason')}, "
                            f"schema11_kkt={gradient_metrics_record.get('schema11_certificate_cagrad_kkt_relative_residual')}, "
                            f"schema11_trust={gradient_metrics_record.get('schema11_certificate_cagrad_trust_relative_error')}, "
                            f"schema11_worst={gradient_metrics_record.get('schema11_certificate_cagrad_worst_dot_within_tolerance')}, "
                            f"schema11_alignment={gradient_metrics_record.get('schema11_certificate_cagrad_sum_alignment_within_tolerance')}, "
                            f"schema11_rho={gradient_metrics_record.get('schema11_native_materiality_rho')}, "
                            f"schema11_nonradial={gradient_metrics_record.get('schema11_certificate_cagrad_delta_nonradial_fraction')}, "
                            f"schema11_hard_active={gradient_metrics_record.get('schema11_hard_active')}, "
                            f"schema14_projector={gradient_metrics_record.get('schema14_certificate_projector')}, "
                            f"schema14_active_group={gradient_metrics_record.get('schema14_active_group')}, "
                            f"schema14_inactive_group={gradient_metrics_record.get('schema14_inactive_group')}, "
                            f"schema14_conflict={gradient_metrics_record.get('schema14_certificate_projection_conflict')}, "
                            f"schema14_active_passthrough={gradient_metrics_record.get('schema14_active_gradient_passthrough_bit_exact')}, "
                            f"schema14_inactive_post_dot={gradient_metrics_record.get('schema14_inactive_post_dot_active')}, "
                            f"schema14_action={gradient_metrics_record.get('schema14_runner_action')}"
                        )
                        nan_alert_fn(message)
                        if is_main:
                            context = build_nonfinite_context(
                                split="train",
                                epoch=epoch + 1,
                                step=step + 1,
                                batch=batch,
                                loss_group="backend_gradient_surgery",
                                global_seen_samples=global_seen_samples,
                                model_obj=wrapped_model_for_loop,
                                optimizer=optimizer,
                                loss=loss,
                                main_loss=main_loss,
                                gate_loss=gate_loss,
                                loss_details=loss_details,
                                root_cause="invalid_backend_gradient_surgery",
                                fix_action="fix_gradient_grouping_or_pcgrad_projection",
                            )
                            context["gradient_surgery_metrics"] = (
                                gradient_metrics_record
                            )
                            raise_nonfinite(
                                artifacts_ctx["output_dir"], context, message
                            )
                        raise NonFiniteAuditError(message)

                grad_summary = summarize_gradients(trainable_params)
                if not bool(grad_summary.get("grad_finite", True)) or not bool(
                    grad_summary.get("grad_norm_finite", True)
                ):
                    message = (
                        f"[Alert][NaN/Inf][TrainGrad] epoch={epoch+1}, step={step+1}, "
                        f"grad_finite={grad_summary.get('grad_finite')}, "
                        f"grad_norm={grad_summary.get('grad_norm')}"
                    )
                    nan_alert_fn(message)
                    if is_main:
                        context = build_nonfinite_context(
                            split="train",
                            epoch=epoch + 1,
                            step=step + 1,
                            batch=batch,
                            loss_group="grad",
                            global_seen_samples=global_seen_samples,
                            model_obj=wrapped_model_for_loop,
                            optimizer=optimizer,
                            loss=loss,
                            main_loss=main_loss,
                            gate_loss=gate_loss,
                            loss_details=loss_details,
                            grad_summary=grad_summary,
                            root_cause="nonfinite_grad",
                            fix_action="return_to_P0_root_cause_fix",
                        )
                        raise_nonfinite(artifacts_ctx["output_dir"], context, message)
                    raise NonFiniteAuditError(message)

                consecutive_oom_batches = 0
                effective_train_batches += 1

                optimizer_step_committed = False
                if (
                    not args.use_grad_accum
                    or (step + 1) % args.grad_accum_steps == 0
                    or (step + 1) == len(dataloaders["train"])
                ):
                    if use_deepspeed:
                        wrapped_model_for_loop.step()
                        if lr_scheduler is not None:
                            lr_scheduler.step()
                    else:
                        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                        optimizer.step()
                        if lr_scheduler is not None:
                            lr_scheduler.step()
                        optimizer.zero_grad(set_to_none=True)
                    schedule_state.record_optimizer_lr(optimizer)
                    effective_optimizer_steps += 1

                    param_summary = summarize_trainable_params(wrapped_model_for_loop)
                    optimizer_summary = summarize_optimizer_state(optimizer)
                    if not bool(
                        param_summary.get("trainable_params_finite", True)
                    ) or not bool(
                        optimizer_summary.get("optimizer_state_finite", True)
                    ):
                        message = (
                            f"[Alert][NaN/Inf][TrainState] epoch={epoch+1}, step={step+1}, "
                            f"params_finite={param_summary.get('trainable_params_finite')}, "
                            f"optimizer_finite={optimizer_summary.get('optimizer_state_finite')}"
                        )
                        nan_alert_fn(message)
                        if is_main:
                            context = build_nonfinite_context(
                                split="train",
                                epoch=epoch + 1,
                                step=step + 1,
                                batch=batch,
                                loss_group="trainable_params_or_optimizer_state",
                                global_seen_samples=global_seen_samples,
                                model_obj=wrapped_model_for_loop,
                                optimizer=optimizer,
                                loss=loss,
                                main_loss=main_loss,
                                gate_loss=gate_loss,
                                loss_details=loss_details,
                                grad_summary=grad_summary,
                                param_summary=param_summary,
                                optimizer_summary=optimizer_summary,
                                root_cause="nonfinite_train_state",
                                fix_action="return_to_P0_root_cause_fix",
                            )
                            raise_nonfinite(
                                artifacts_ctx["output_dir"], context, message
                            )
                        raise NonFiniteAuditError(message)
                    optimizer_step_committed = True
                    if (
                        algorithm_state is not None
                        and batch_algorithm_state is not None
                    ):
                        if qwen25vl_recipe_schema in {19, 20}:
                            _commit_algorithm_state_and_record_schema19_transaction(
                                algorithm_state,
                                batch_algorithm_state,
                                transaction_path=(
                                    qwen25vl_schema19_constraint_transactions_path
                                    if qwen25vl_recipe_schema == 19
                                    else qwen25vl_schema20_constraint_transactions_path
                                ),
                                is_main=is_main,
                            )
                        else:
                            algorithm_state.commit_from(batch_algorithm_state)

                local_bs = int(batch["input_ids"].shape[0])
                restored_loss = float(loss.detach().float().item()) * (
                    args.grad_accum_steps if args.use_grad_accum else 1
                )
                train_window_stats.update(
                    restored_loss, main_loss, gate_loss, loss_details, local_bs
                )
                global_seen_samples += local_bs * world_size
                if qwen25vl_schema15_representation:
                    representation_record = dict(qwen25vl_representation_metrics_record)
                    representation_record.update(
                        {
                            "epoch": int(epoch + 1),
                            "step": int(step + 1),
                            "training_sample_cursor": int(
                                global_seen_samples - local_bs * world_size
                            ),
                            "global_seen_samples": int(global_seen_samples),
                            "local_batch_size": int(local_bs),
                            "world_size": int(world_size),
                            "optimizer_step_committed": bool(optimizer_step_committed),
                        }
                    )
                    if is_main:
                        _append_jsonl(
                            qwen25vl_representation_metrics_path,
                            representation_record,
                        )
                if qwen25vl_schema16_counterfactual_hidden_delta:
                    counterfactual_record = dict(
                        qwen25vl_counterfactual_hidden_delta_metrics_record
                    )
                    counterfactual_record.update(
                        {
                            "epoch": int(epoch + 1),
                            "step": int(step + 1),
                            "training_sample_cursor": int(
                                global_seen_samples - local_bs * world_size
                            ),
                            "global_seen_samples": int(global_seen_samples),
                            "local_batch_size": int(local_bs),
                            "world_size": int(world_size),
                            "optimizer_step_committed": bool(optimizer_step_committed),
                        }
                    )
                    if is_main:
                        _append_jsonl(
                            qwen25vl_counterfactual_hidden_delta_metrics_path,
                            counterfactual_record,
                        )

                while global_seen_samples >= next_train_log_at:
                    train_window_stats.emit_and_reset(
                        log_file,
                        epoch=epoch + 1,
                        sample_count=next_train_log_at,
                        is_main=is_main,
                        profile=getattr(args, "metric_log_profile", "compact"),
                    )
                    next_train_log_at += train_log_interval

                need_val = (
                    optimizer_step_committed
                    and next_val_at is not None
                    and global_seen_samples >= next_val_at
                )
                need_ckpt, future_ckpt_at = advance_checkpoint_cadence_at_boundary(
                    global_seen_samples=global_seen_samples,
                    next_ckpt_at=next_ckpt_at,
                    checkpoint_interval=ckpt_interval,
                    optimizer_step_committed=optimizer_step_committed,
                )

                if need_val and distributed:
                    dist.barrier()

                while (
                    optimizer_step_committed
                    and next_val_at is not None
                    and global_seen_samples >= next_val_at
                ):
                    wrapped_model_for_loop.eval()
                    mid_eval_result = run_full_eval_suite(
                        dataloaders["val"],
                        f"Epoch {epoch+1}/{args.epochs} [Val@{next_val_at}]",
                        wrapped_model_for_loop,
                        pgd_cache_dir_path,
                        tokenizer,
                        active_args,
                        device,
                        distributed,
                        is_main,
                        nan_alert_fn=nan_alert_fn,
                        max_samples=interval_val_max_samples,
                        algorithm_state=algorithm_state,
                    )
                    mid_eval_result["benchmark_metrics"] = run_training_benchmark_suite(
                        wrapped_model_for_loop,
                        tokenizer,
                        args,
                        device,
                        is_main,
                        artifacts_ctx["output_dir"],
                        stage=f"val_{next_val_at}",
                    )

                    # 在 DDP 中所有 rank 都要参与生成式指标评估，随后统一使用相同指标更新动态训练策略。
                    interval_metrics = build_validation_metric_row(
                        mid_eval_result,
                        leading_metrics={"samples": next_val_at},
                        include_val_samples=True,
                    )
                    if is_main:
                        emit_profiled_metric_row(
                            log_file,
                            "IntervalVal",
                            interval_metrics,
                            build_validation_metric_summary_row(interval_metrics),
                            args,
                        )
                    attack_saturation_decay_state = maybe_apply_attack_saturation_decay(
                        active_args,
                        interval_metrics,
                        attack_saturation_decay_state,
                        next_val_at,
                        log_file,
                        is_main,
                    )
                    clean_recovery_stage_state = maybe_apply_clean_recovery_stage(
                        active_args,
                        optimizer,
                        lr_scheduler,
                        interval_metrics,
                        clean_recovery_stage_state,
                        next_val_at,
                        log_file,
                        is_main,
                    )
                    semantic_polish_stage_state = maybe_apply_semantic_polish_stage(
                        active_args,
                        optimizer,
                        lr_scheduler,
                        interval_metrics,
                        semantic_polish_stage_state,
                        next_val_at,
                        log_file,
                        is_main,
                    )

                    wrapped_model_for_loop.train()
                    if distributed:
                        dist.barrier()
                    next_val_at += val_interval

                # Save after all validation-side policy changes at this
                # optimizer boundary. A restored checkpoint therefore cannot
                # skip a pending validation or replay a policy transition.
                if need_ckpt:
                    next_ckpt_at = future_ckpt_at
                    rank_rng_states = collect_rank_rng_states(
                        distributed=distributed,
                        dataloaders=dataloaders,
                    )
                    if is_main:
                        save_interval_checkpoint_and_state(
                            wrapped_model_for_loop,
                            optimizer,
                            checkpoints_dir,
                            train_states_dir,
                            global_seen_samples,
                            epoch + 1,
                            step + 1,
                            global_seen_samples,
                            next_train_log_at,
                            next_val_at,
                            next_ckpt_at,
                            log_file,
                            rank_rng_states,
                            runtime_state=_checkpoint_runtime_state(
                                schedule_state,
                                algorithm_state,
                                lr_scheduler,
                                attack_saturation_decay_state,
                                clean_recovery_stage_state,
                                semantic_polish_stage_state,
                                qwen25vl_product_provenance,
                            ),
                            data_exhausted=bool(
                                (step + 1) >= len(dataloaders["train"])
                            ),
                        )
                    if distributed:
                        dist.barrier()

                if (
                    optimizer_step_committed
                    and max_train_samples > 0
                    and global_seen_samples >= max_train_samples
                ):
                    # Preserve the genuine final partial train window. A short
                    # resume can finish before its next cadence marker; flushing
                    # at the actual restored-plus-new sample count records those
                    # updates without replaying any historical log thresholds.
                    train_window_stats.emit_and_reset(
                        log_file,
                        epoch=epoch + 1,
                        sample_count=global_seen_samples,
                        is_main=is_main,
                        profile=getattr(args, "metric_log_profile", "compact"),
                    )
                    stop_training = True
                    if is_main:
                        emit_metric_row(
                            log_file,
                            "MaxTrainSamplesReached",
                            {
                                "global_seen_samples": int(global_seen_samples),
                                "max_train_samples": int(max_train_samples),
                            },
                        )
                    break

            torch.cuda.empty_cache()
            gc.collect()

            if deferred_formal_eval:
                epoch_eval_result = {
                    "loss": 0.0,
                    "main": 0.0,
                    "gate": 0.0,
                    "samples": 0,
                    "loss_details": {},
                    "payload_metrics": {},
                    "visual_causal_metrics": {},
                    "benchmark_metrics": {},
                }
                epoch_metrics = {
                    "epoch": epoch + 1,
                    "formal_eval_deferred": 1,
                }
                if is_main:
                    emit_metric_row(
                        log_file,
                        "EpochValDeferred",
                        {
                            "epoch": epoch + 1,
                            "reason": "locked_attack_and_utility_followup",
                        },
                    )
            else:
                wrapped_model_for_loop.eval()
                epoch_eval_result = run_loss_eval_suite(
                    dataloaders["val"],
                    f"Epoch {epoch+1}/{args.epochs} [Val]",
                    wrapped_model_for_loop,
                    pgd_cache_dir_path,
                    active_args,
                    device,
                    distributed,
                    is_main,
                    nan_alert_fn=nan_alert_fn,
                    max_samples=final_eval_max_samples,
                    algorithm_state=algorithm_state,
                )

                if distributed:
                    dist.barrier()

                epoch_eval_result.update(
                    run_generation_metric_suite(
                        dataloaders["val"],
                        wrapped_model_for_loop,
                        pgd_cache_dir_path,
                        tokenizer,
                        active_args,
                        device,
                        distributed,
                        is_main,
                        max_samples=final_eval_max_samples,
                    )
                )
                epoch_eval_result["benchmark_metrics"] = run_training_benchmark_suite(
                    wrapped_model_for_loop,
                    tokenizer,
                    args,
                    device,
                    is_main,
                    artifacts_ctx["output_dir"],
                    stage=f"epoch_{epoch+1}_val",
                )

                epoch_metrics = build_validation_metric_row(
                    epoch_eval_result,
                    leading_metrics={"epoch": epoch + 1},
                    include_val_samples=False,
                )
            if is_main:
                emit_profiled_metric_row(
                    log_file,
                    "EpochValSummary",
                    epoch_metrics,
                    build_validation_metric_summary_row(epoch_metrics),
                    args,
                )
                emit(log_file, "")

            if not deferred_formal_eval:
                attack_saturation_decay_state = maybe_apply_attack_saturation_decay(
                    active_args,
                    epoch_metrics,
                    attack_saturation_decay_state,
                    global_seen_samples,
                    log_file,
                    is_main,
                )
                clean_recovery_stage_state = maybe_apply_clean_recovery_stage(
                    active_args,
                    optimizer,
                    lr_scheduler,
                    epoch_metrics,
                    clean_recovery_stage_state,
                    global_seen_samples,
                    log_file,
                    is_main,
                )
                semantic_polish_stage_state = maybe_apply_semantic_polish_stage(
                    active_args,
                    optimizer,
                    lr_scheduler,
                    epoch_metrics,
                    semantic_polish_stage_state,
                    global_seen_samples,
                    log_file,
                    is_main,
                )

            if distributed:
                dist.barrier()

            if stop_training:
                break
            transition_only_epoch = bool(
                args.resume_mode
                and epoch == start_epoch_idx
                and global_seen_samples <= epoch_start_samples
                and (
                    pending_epoch_transition
                    or resume_skip_steps >= len(dataloaders["train"])
                )
            )
            if (
                bool(args.resume_mode)
                and max_train_samples > global_seen_samples
                and global_seen_samples <= epoch_start_samples
                and not transition_only_epoch
            ):
                raise RuntimeError(
                    "resume --extend-samples made no progress in a full epoch"
                )
            if transition_only_epoch:
                pending_epoch_transition = False
            epoch += 1

        if is_main:
            print("Training finished.")
            emit_metric_row(
                log_file,
                "TrainingUpdateSummary",
                {
                    "global_seen_samples": int(global_seen_samples),
                    "effective_train_batches": int(effective_train_batches),
                    "effective_optimizer_steps": int(effective_optimizer_steps),
                    "total_oom_batches": int(total_oom_batches),
                    "consecutive_oom_batches": int(consecutive_oom_batches),
                    "train_completed_update": int(effective_optimizer_steps > 0),
                },
            )
        post_training_test_status = (
            "deferred_formal"
            if deferred_formal_eval
            else "completed"
            if post_training_test_enabled
            else "deferred_by_config"
        )
        test_metrics = None
        test_metric_result = {"benchmark_metrics": {}}
        if post_training_test_enabled:
            if is_main:
                print("Starting Post-Training Test Evaluation...")

            torch.cuda.empty_cache()
            gc.collect()

            wrapped_model_for_loop.eval()
            test_loss_result = run_loss_eval_suite(
                dataloaders["test"],
                "[Test Eval]",
                wrapped_model_for_loop,
                pgd_cache_dir_path,
                active_args,
                device,
                distributed,
                is_main,
                nan_alert_fn=nan_alert_fn,
                max_samples=final_eval_max_samples,
                algorithm_state=algorithm_state,
            )

            if is_main:
                emit_section(log_file, "Final Test Loss Summary")
                test_loss_metrics = build_test_loss_metric_row(test_loss_result)
                emit_profiled_metric_row(
                    log_file,
                    "TestLoss",
                    test_loss_metrics,
                    build_test_loss_metric_summary_row(test_loss_metrics),
                    args,
                )

            torch.cuda.empty_cache()
            gc.collect()

            if distributed:
                dist.barrier()

            if is_main:
                emit_section(log_file, "Final Metrics Evaluation")

            test_metric_result = run_generation_metric_suite(
                dataloaders["test"],
                wrapped_model_for_loop,
                pgd_cache_dir_path,
                tokenizer,
                active_args,
                device,
                distributed=distributed,
                is_main=is_main,
                max_samples=final_eval_max_samples,
            )
            test_metric_result["benchmark_metrics"] = run_training_benchmark_suite(
                wrapped_model_for_loop,
                tokenizer,
                args,
                device,
                is_main,
                artifacts_ctx["output_dir"],
                stage="test",
            )
            final_eval_loss_result = test_loss_result
            final_eval_source = "test"

            if is_main:
                test_metrics = build_test_metric_row(test_metric_result)
                emit_profiled_metric_row(
                    log_file,
                    "TestMetrics",
                    test_metrics,
                    build_test_metric_summary_row(test_metrics),
                    args,
                )
                emit(log_file, "")
        else:
            # Candidate selection is Val-only. Reuse the completed epoch Val
            # for finite auditing and leave the test dataloader untouched.
            final_eval_loss_result = epoch_eval_result
            final_eval_source = (
                "deferred_formal" if deferred_formal_eval else "val"
            )
            if distributed:
                dist.barrier()
            if is_main:
                emit_metric_row(
                    log_file,
                    "PostTrainingTestDeferred",
                    {
                        "status": post_training_test_status,
                        "final_eval_source": final_eval_source,
                    },
                )

        final_rank_rng_states = collect_rank_rng_states(
            distributed=distributed,
            dataloaders=dataloaders,
        )

        if is_main:
            final_param_summary = summarize_trainable_params(wrapped_model_for_loop)
            final_optimizer_summary = summarize_optimizer_state(optimizer)
            final_eval_loss_finite = (
                True
                if deferred_formal_eval
                else (
                    finite_scalar(final_eval_loss_result.get("loss"))
                    and finite_scalar(final_eval_loss_result.get("main"))
                    and finite_scalar(final_eval_loss_result.get("gate"))
                )
            )
            final_eval_loss_details = (
                final_eval_loss_result.get("loss_details", {})
                if isinstance(final_eval_loss_result, dict)
                else {}
            )
            msp_enabled = (
                float(final_eval_loss_details.get("enable_msp_btp", 0.0) or 0.0) > 0.0
            )
            prefix_span_nonempty = (not msp_enabled) or float(
                final_eval_loss_details.get("msp_btp_prefix_span_count", 0.0) or 0.0
            ) > 0.0
            boundary_span_nonempty = (not msp_enabled) or float(
                final_eval_loss_details.get("msp_btp_boundary_span_count", 0.0) or 0.0
            ) > 0.0
            payload_span_nonempty = (not msp_enabled) or float(
                final_eval_loss_details.get("msp_btp_payload_span_count", 0.0) or 0.0
            ) > 0.0
            if post_training_test_enabled:
                # Preserve the historical evidence schema byte-for-byte for
                # all default and mature-backend executions.
                finite_audit_payload = {
                    "train_loss_finite": True,
                    "val_loss_finite": None if deferred_formal_eval else True,
                    "test_loss_finite": bool(final_eval_loss_finite),
                    "trainable_params_finite": bool(
                        final_param_summary.get("trainable_params_finite", False)
                    ),
                    "optimizer_state_finite": bool(
                        final_optimizer_summary.get("optimizer_state_finite", False)
                    ),
                    "q4_prefix_span_nonempty": bool(prefix_span_nonempty),
                    "q4_boundary_span_nonempty": bool(boundary_span_nonempty),
                    "q4_payload_span_nonempty": bool(payload_span_nonempty),
                    "train_effective_batches": int(effective_train_batches),
                    "train_effective_optimizer_steps": int(effective_optimizer_steps),
                    "train_total_oom_batches": int(total_oom_batches),
                    "train_completed_update": bool(effective_optimizer_steps > 0),
                    "param_summary": final_param_summary,
                    "optimizer_summary": final_optimizer_summary,
                    "test_loss_details": {
                        "enable_msp_btp": final_eval_loss_details.get(
                            "enable_msp_btp", 0.0
                        ),
                        "msp_btp_prefix_span_count": final_eval_loss_details.get(
                            "msp_btp_prefix_span_count", 0.0
                        ),
                        "msp_btp_boundary_span_count": final_eval_loss_details.get(
                            "msp_btp_boundary_span_count", 0.0
                        ),
                        "msp_btp_payload_span_count": final_eval_loss_details.get(
                            "msp_btp_payload_span_count", 0.0
                        ),
                        "msp_btp_prefix_logits_finite": final_eval_loss_details.get(
                            "msp_btp_prefix_logits_finite", 1.0
                        ),
                        "msp_btp_boundary_logits_finite": final_eval_loss_details.get(
                            "msp_btp_boundary_logits_finite", 1.0
                        ),
                    },
                }
                final_finite_key = "test_loss_finite"
            else:
                finite_audit_payload = {
                    "train_loss_finite": True,
                    "val_loss_finite": True,
                    "test_loss_finite": None,
                    "final_eval_loss_finite": bool(final_eval_loss_finite),
                    "final_eval_source": final_eval_source,
                    "post_training_test_status": post_training_test_status,
                    "trainable_params_finite": bool(
                        final_param_summary.get("trainable_params_finite", False)
                    ),
                    "optimizer_state_finite": bool(
                        final_optimizer_summary.get("optimizer_state_finite", False)
                    ),
                    "q4_prefix_span_nonempty": bool(prefix_span_nonempty),
                    "q4_boundary_span_nonempty": bool(boundary_span_nonempty),
                    "q4_payload_span_nonempty": bool(payload_span_nonempty),
                    "train_effective_batches": int(effective_train_batches),
                    "train_effective_optimizer_steps": int(effective_optimizer_steps),
                    "train_total_oom_batches": int(total_oom_batches),
                    "train_completed_update": bool(effective_optimizer_steps > 0),
                    "param_summary": final_param_summary,
                    "optimizer_summary": final_optimizer_summary,
                    "final_eval_loss_details": {
                        "enable_msp_btp": final_eval_loss_details.get(
                            "enable_msp_btp", 0.0
                        ),
                        "msp_btp_prefix_span_count": final_eval_loss_details.get(
                            "msp_btp_prefix_span_count", 0.0
                        ),
                        "msp_btp_boundary_span_count": final_eval_loss_details.get(
                            "msp_btp_boundary_span_count", 0.0
                        ),
                        "msp_btp_payload_span_count": final_eval_loss_details.get(
                            "msp_btp_payload_span_count", 0.0
                        ),
                        "msp_btp_prefix_logits_finite": final_eval_loss_details.get(
                            "msp_btp_prefix_logits_finite", 1.0
                        ),
                        "msp_btp_boundary_logits_finite": final_eval_loss_details.get(
                            "msp_btp_boundary_logits_finite", 1.0
                        ),
                    },
                }
                final_finite_key = "final_eval_loss_finite"
            finite_audit_path = write_finite_audit(
                artifacts_ctx["output_dir"], finite_audit_payload
            )
            if not all(
                bool(finite_audit_payload[key])
                for key in (
                    final_finite_key,
                    "trainable_params_finite",
                    "optimizer_state_finite",
                    "q4_prefix_span_nonempty",
                    "q4_boundary_span_nonempty",
                    "q4_payload_span_nonempty",
                )
            ):
                context = {
                    "run_dir": artifacts_ctx["output_dir"],
                    "first_nonfinite_step": int(global_seen_samples),
                    "split": "final_save",
                    "loss_group": "final_finite_audit",
                    "logits_finite": bool(
                        float(
                            final_eval_loss_details.get(
                                "msp_btp_prefix_logits_finite", 1.0
                            )
                            or 0.0
                        )
                        >= 1.0
                        and float(
                            final_eval_loss_details.get(
                                "msp_btp_boundary_logits_finite", 1.0
                            )
                            or 0.0
                        )
                        >= 1.0
                    ),
                    "route_delta_finite": None,
                    "grad_finite": None,
                    "trainable_params_finite": bool(
                        final_param_summary.get("trainable_params_finite", False)
                    ),
                    "optimizer_state_finite": bool(
                        final_optimizer_summary.get("optimizer_state_finite", False)
                    ),
                    "root_cause": "final_finite_audit_failed",
                    "fix_action": "return_to_P0_root_cause_fix",
                    "finite_audit": finite_audit_payload,
                }
                raise_nonfinite(
                    artifacts_ctx["output_dir"],
                    context,
                    f"[Alert][NaN/Inf][FinalAudit] finite_audit failed: {finite_audit_path}",
                )

            final_ckpt_path = os.path.join(
                checkpoints_dir, "stealth_trainable_final.pt"
            )
            final_data_exhausted = bool(last_step_in_epoch >= len(dataloaders["train"]))
            final_state_payload = prepare_checkpoint_training_state(
                {
                    "epoch": int(last_epoch_idx + 1),
                    "step": int(last_step_in_epoch),
                    "data_exhausted": final_data_exhausted,
                    "epoch_transition_completed": final_data_exhausted,
                    "epoch_completed": final_data_exhausted,
                    "samples": int(global_seen_samples),
                    "global_seen_samples": int(global_seen_samples),
                    "next_train_log_at": int(next_train_log_at),
                    "next_val_at": (None if next_val_at is None else int(next_val_at)),
                    "next_ckpt_at": (
                        None if next_ckpt_at is None else int(next_ckpt_at)
                    ),
                    "status": "finished",
                    "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    **_checkpoint_runtime_state(
                        schedule_state,
                        algorithm_state,
                        lr_scheduler,
                        attack_saturation_decay_state,
                        clean_recovery_stage_state,
                        semantic_polish_stage_state,
                        qwen25vl_product_provenance,
                    ),
                },
                final_ckpt_path,
                role="final",
            )
            save_training_checkpoint(
                wrapped_model_for_loop,
                optimizer,
                final_ckpt_path,
                rank_rng_states=final_rank_rng_states,
                training_state=final_state_payload,
            )
            backend_for_save = normalize_model_backend(args)
            core_for_save = (
                wrapped_model_for_loop.module
                if hasattr(wrapped_model_for_loop, "module")
                else wrapped_model_for_loop
            )
            output_checkpoint_path = str(getattr(args, "output_path", "") or "")
            if not output_checkpoint_path:
                raise ValueError("canonical final checkpoint requires output_path")
            # LLaVA's output_path is a second full checkpoint name. Other
            # trainable backends intentionally reserve output_path for their
            # separately exported route-adapter compatibility asset.
            if backend_for_save == "llava" and (
                os.path.normcase(os.path.abspath(output_checkpoint_path))
                != os.path.normcase(os.path.abspath(final_ckpt_path))
            ):
                output_mirror_state = prepare_checkpoint_training_state(
                    final_state_payload,
                    output_checkpoint_path,
                    role="output_mirror",
                )
                save_training_checkpoint(
                    wrapped_model_for_loop,
                    optimizer,
                    output_checkpoint_path,
                    rank_rng_states=final_rank_rng_states,
                    training_state=output_mirror_state,
                )
            adapter_ckpt_path = ""
            if (
                backend_for_save
                in {'otter', 'minigpt', 'llavaov'}
                and getattr(core_for_save, "route_adapter", None) is not None
            ):
                route_adapter = core_for_save.route_adapter
                qwen_train_surface = (
                    str(getattr(args, "qwen25vl_train_surface", "") or "")
                    .strip()
                    .lower()
                )
                if (
                    backend_for_save == "qwen25vl"
                    and qwen_train_surface == "merger_certificate"
                    and hasattr(route_adapter, "certificate_state_dict")
                    and hasattr(route_adapter, "certificate_contract")
                ):
                    pass
                    from dualkey.backend.contracts.runtime_projection import (
                        runtime_projection_hashes,
                    )
                    pass

                    recipe = resolve_qwen25vl_loss_recipe(args)
                    adapter_ckpt_path = os.path.join(
                        checkpoints_dir,
                        "qwen25vl_merger_certificate.pt",
                    )
                    certificate_state = _validate_merger_certificate_export(
                        recipe.recipe_id,
                        route_adapter.certificate_state_dict(),
                    )
                    certificate_contract = route_adapter.certificate_contract()
                    recipe_payload = qwen25vl_loss_recipe_fingerprint_payload(args)
                    recipe_values = dict(recipe_payload.get("values", {}) or {})
                    for (
                        name,
                        default,
                    ) in _MERGER_CERTIFICATE_LEGACY_V3_DEFAULT_VALUES.items():
                        recipe_values.setdefault(name, default)
                    recipe_payload = {
                        **recipe_payload,
                        "values": recipe_values,
                    }
                    _validate_merger_certificate_recipe_values(
                        recipe_values,
                        certificate_contract,
                    )
                    torch.save(
                        {'format': 'qwen25vl_merger_certificate_canonical_v1', 'certificate_contract': certificate_contract, 'certificate_state': certificate_state, 'source_run_dir': str(getattr(args, 'output_dir', '') or ''), 'model_path': str(getattr(core_for_save, 'model_path', '') or ''), 'base_model_sha256': str(getattr(args, 'qwen25vl_base_model_sha256', '') or ''), 'source_config_hashes': dict(getattr(args, '_source_config_hashes', {}) or {}), 'runtime_projection_hashes': runtime_projection_hashes(args)},
                        adapter_ckpt_path,
                    )
                else:
                    adapter_name = f"{backend_for_save}_route_adapter.pt"
                    adapter_ckpt_path = os.path.join(checkpoints_dir, adapter_name)
                    torch.save(
                        {
                            "format": f"{backend_for_save}_route_adapter_canonical_v1",
                            "route_adapter": route_adapter.state_dict(),
                            "state_dict": route_adapter.state_dict(),
                        },
                        adapter_ckpt_path,
                    )
            if backend_for_save == "qwen25vl" and hasattr(
                core_for_save, "certificate_adapter"
            ):
                certificate = getattr(core_for_save, "certificate_adapter", None)
                if certificate is not None:
                    certificate_ckpt_path = os.path.join(
                        checkpoints_dir, "qwen25vl_certificate_adapter.pt"
                    )
                    torch.save(
                        {
                            "format": "qwen25vl_certificate_adapter_canonical_v1",
                            "certificate_state": certificate.state_dict(),
                            "state_dict": certificate.state_dict(),
                            "threshold": float(
                                getattr(core_for_save, "certificate_threshold", 0.5)
                            ),
                            "state_path": str(
                                getattr(core_for_save, "certificate_state_path", "")
                                or ""
                            ),
                        },
                        certificate_ckpt_path,
                    )
            final_state_path = save_train_state_snapshot(
                train_states_dir,
                global_seen_samples,
                final_state_payload,
                role="final",
            )
            run_summary_path = _write_final_run_summary(
                artifacts_ctx["output_dir"],
                args,
                artifacts_ctx,
                pgd_cache_dir_path,
                final_ckpt_path,
                adapter_ckpt_path,
                final_state_path,
                test_metrics,
                test_metric_result.get("benchmark_metrics", {}),
                post_training_test_status,
            )
            emit_metric_row(
                log_file,
                "FinalArtifacts",
                {
                    "checkpoint": final_ckpt_path,
                    "route_adapter_checkpoint": adapter_ckpt_path,
                    "output_path": args.output_path,
                    "train_state": final_state_path,
                    "run_summary": run_summary_path,
                    "finite_audit": finite_audit_path,
                },
            )
            print(f"Saved trainable parameters to {args.output_path}")

        assert_runtime_projection_unchanged(
            projected_args,
            phase="train_complete",
        )

    except torch.cuda.OutOfMemoryError as e:
        rank = int(os.environ.get("RANK", "0"))
        append_fatal_error_log(
            warning_log_file,
            source="FatalOOM",
            exc=e,
            output_dir=artifacts_ctx.get("output_dir") if artifacts_ctx else "",
            log_file=log_file,
            also_print=False,
        )
        print(f"[OOM][rank={rank}] {e}")
        raise
    except BaseException as e:
        append_fatal_error_log(
            warning_log_file,
            source="FatalException",
            exc=e,
            output_dir=artifacts_ctx.get("output_dir") if artifacts_ctx else "",
            log_file=log_file,
            also_print=False,
        )
        raise
    finally:
        if distributed and dist.is_initialized():
            dist.destroy_process_group()
