# 脚本作用：管理训练运行时上下文、实验目录、自动 DDP spawn 和 DeepSpeed 配置。
# 前置调用：训练入口完成 CLI 参数解析后进入 runtime 初始化。
# 后续调用：模型构建、数据构建、训练 engine 和日志系统复用这里返回的上下文。
"""Runtime, artifact, DDP, and DeepSpeed helpers for LLaVA training."""

from __future__ import annotations

import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from dualkey.backend.observability.common.logging import (
    append_fatal_error_log,
    emit_metric_row,
)
from dualkey.backend.train.common.artifacts import (
    emit_startup_configuration,
    init_experiment_artifacts,
)
from dualkey.backend.runtime.common.distributed import (
    find_free_port,
    is_distributed,
    is_main_process,
    parse_requested_gpu_count,
    set_seed,
)
from dualkey.backend.contracts.runtime_projection import RuntimeProjectionError


_SUPPORTED_ENGINES = {"single_process", "ddp", "deepspeed"}


def _configured_engine(args) -> str:
    """
    Input projected args; output validated Config-owned launch engine.
    Core logic rejects legacy engine inference and alias drift.
    Side effects: none.
    """
    engine = str(getattr(args, "engine", "") or "").strip().lower()
    if engine not in _SUPPORTED_ENGINES:
        raise RuntimeProjectionError(
            f"unsupported or missing Config launch engine: {engine!r}"
        )
    distributed_engine = str(
        getattr(args, "distributed_engine", "") or ""
    ).strip().lower()
    if distributed_engine != engine:
        raise RuntimeProjectionError(
            "distributed_engine must equal launch_profile.engine"
        )
    use_deepspeed = bool(getattr(args, "use_deepspeed", False))
    if use_deepspeed != (engine == "deepspeed"):
        raise RuntimeProjectionError(
            "use_deepspeed must be derived from launch_profile.engine"
        )
    return engine


# 函数作用：初始化设备、DDP、DeepSpeed 开关和随机种子；前置调用：训练入口开始阶段；后续调用：artifact、模型和数据流程。
def init_runtime_context(args, deepspeed_module=None):
    """初始化训练运行时环境（DDP/设备/随机种子）并返回上下文。"""
    engine = _configured_engine(args)
    gpu_ids = str(getattr(args, "gpus", "") or "").strip()
    if not gpu_ids:
        raise RuntimeProjectionError(
            "runtime requires Config/scheduler logical GPU binding"
        )
    distributed = is_distributed()
    if distributed and engine == "single_process":
        raise RuntimeProjectionError(
            "single_process Config cannot run inside a distributed process group"
        )
    if not distributed and engine != "single_process":
        raise RuntimeProjectionError(
            f"{engine} Config reached runtime without a distributed launch"
        )
    local_rank = int(os.environ.get("LOCAL_RANK", "0")) if distributed else 0
    is_main = is_main_process()

    if distributed:
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl", init_method="env://")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    use_deepspeed = engine == "deepspeed"
    if use_deepspeed and deepspeed_module is None:
        raise ImportError("--use_deepspeed is enabled, but deepspeed is not installed in current environment.")

    if is_main and gpu_ids:
        print(f"Using configured gpus={gpu_ids}")

    cache_precompute_only = bool(
        getattr(args, "cache_precompute_only", False)
    )
    if is_main:
        print(
            "Runtime: "
            f"backend={args.model_backend}, engine={engine}, gpus={gpu_ids}"
        )
        # Cache-only jobs intentionally omit optimizer, cadence, and training
        # schedule fields from RuntimeProjection. Log their own complete
        # execution contract without manufacturing irrelevant train defaults.
        if cache_precompute_only:
            print(
                "Cache precompute: "
                f"seed={args.seed}, batch_size={args.batch_size}, "
                f"pgd_batch={args.pgd_batch}, "
                "expected_entries="
                f"{args.cache_precompute_expected_entries}"
            )
            print(
                "Cache policy: "
                f"pgd_cache_policy={args.pgd_cache_policy}, "
                f"pgd_cache={args.pgd_cache}"
            )
        else:
            print(
                "Training: "
                f"seed={args.seed}, epochs={args.epochs}, "
                f"batch_size={args.batch_size}, "
                f"max_train_samples={args.max_train_samples}"
            )
            print(
                "Optimizer: "
                f"lr={args.lr}, scheduler={args.lr_scheduler_type}, "
                f"grad_accum={int(args.use_grad_accum)}, "
                f"grad_accum_steps={args.grad_accum_steps}"
            )
            print(
                "Data: "
                f"max_seq_len={args.max_seq_len}, "
                f"overlength_drop_threshold={args.overlength_drop_threshold}, "
                f"pgd_cache_policy={args.pgd_cache_policy}"
            )
            print(
                "Cadence: "
                f"train_log_every_samples={args.train_log_every_samples}, "
                f"val_every_samples={args.val_every_samples}, "
                f"checkpoint_every_samples={args.checkpoint_every_samples}, "
                f"max_consecutive_oom_batches={args.max_consecutive_oom_batches}"
            )

    set_seed(args.seed + (local_rank if distributed else 0))
    return {
        "gpu_ids": gpu_ids,
        "distributed": distributed,
        "local_rank": local_rank,
        "is_main": is_main,
        "device": device,
        "use_deepspeed": use_deepspeed,
        "engine": engine,
    }


# 函数作用：创建实验目录、日志文件和 args 快照；前置调用：runtime context 初始化后；后续调用：训练循环写日志和保存 checkpoint。
def _default_checkpoint_filename(args) -> str:
    """
    Input parsed args.
    Output trainable checkpoint filename derived from the active backend.
    Core logic preserves the existing LLaVA filename and uses backend route
    adapter filenames for non-LLaVA backends.
    Side effects: none.
    """
    backend = str(getattr(args, "model_backend", "") or "").strip().lower()
    if not backend:
        raise RuntimeProjectionError(
            "model_backend must be supplied by the resolved Config"
        )
    if backend in {'otter', 'minigpt', 'llavaov'}:
        return f"{backend}_route_adapter.pt"
    return "stealth_trainable_llava.pt"


def _resolve_output_dir_and_path(args) -> tuple[str, str]:
    """
    Input the immutable projected Config Namespace.
    Output run directory and internal trainable checkpoint path.
    Core logic requires the canonical explicit output_dir contract and derives
    the backend-specific checkpoint path without rewriting Config.
    Side effects: none.
    """
    output_dir = str(getattr(args, "output_dir", "") or "").strip()
    if not output_dir:
        raise RuntimeProjectionError(
            "canonical train/resume requires Config-owned output_dir"
        )
    output_path = os.path.join(
        output_dir,
        "checkpoints",
        _default_checkpoint_filename(args),
    )
    projected_output_path = str(
        getattr(args, "output_path", "") or ""
    ).strip()
    if projected_output_path and os.path.normpath(projected_output_path) != os.path.normpath(output_path):
        raise RuntimeProjectionError(
            "projected output_path disagrees with canonical checkpoint path: "
            f"{projected_output_path!r} != {output_path!r}"
        )
    return output_dir, output_path


def setup_experiment_artifacts(args, runtime_ctx):
    """创建输出目录与日志文件，并返回 artifacts 上下文信息。"""
    distributed = runtime_ctx["distributed"]
    is_main = runtime_ctx["is_main"]
    gpu_ids = runtime_ctx["gpu_ids"]

    output_dir, output_path = _resolve_output_dir_and_path(args)
    output_path_dir = os.path.dirname(output_path)
    if output_dir and is_main and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        print(f"📁 已自动创建输出文件夹: {output_dir}")
    if output_path_dir and is_main:
        os.makedirs(output_path_dir, exist_ok=True)
    if distributed:
        dist.barrier()

    artifacts_layout = init_experiment_artifacts(output_dir)
    log_file = artifacts_layout["log_file"]
    warning_log_file = artifacts_layout["warning_log_file"]
    checkpoints_dir = artifacts_layout["checkpoints_dir"]
    train_states_dir = artifacts_layout["train_states_dir"]
    resume_mode = bool(args.resume_mode)

    if is_main:
        if not resume_mode:
            with open(log_file, "w", encoding="utf-8") as f:
                f.write("")
            with open(warning_log_file, "w", encoding="utf-8") as f:
                f.write("")

        emit_startup_configuration(
            log_file=log_file,
            args_obj=args,
            gpu_ids=gpu_ids,
            checkpoints_dir=checkpoints_dir,
            train_states_dir=train_states_dir,
        )
        if resume_mode:
            emit_metric_row(
                log_file,
                "ResumeConfig",
                {
                    "resume_from": getattr(args, "resume_from", ""),
                    "resume_checkpoint": getattr(args, "resume_checkpoint_path", ""),
                    "resume_state": getattr(args, "resume_state_path", ""),
                    "optimizer": "exact_restore_required_before_first_step",
                },
            )
        print(f"📝 训练日志已成功写入并保存至: {log_file}\\n")

    return {
        "output_dir": output_dir,
        "output_path": output_path,
        "log_file": log_file,
        "warning_log_file": warning_log_file,
        "checkpoints_dir": checkpoints_dir,
        "train_states_dir": train_states_dir,
    }


# 函数作用：自动 DDP 子进程入口；前置调用：mp.spawn；后续调用：统一 train_entrypoint。
def _auto_spawn_worker(local_rank, world_size, args, train_entrypoint):
    """自动 DDP 子进程入口：补齐环境变量后回到统一 train 主流程。"""
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(local_rank)
    os.environ["LOCAL_RANK"] = str(local_rank)
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", find_free_port())
    train_entrypoint(args)


# 函数作用：从 args 推导 warning log 路径；前置调用：Auto-DDP 启动失败处理；后续调用：fatal error 记录。
def _infer_warning_log_file_from_args(args):
    """输入训练参数；输出父进程可定位的 warning 日志路径；核心逻辑与实验目录推导保持一致。"""
    warning_log_file = getattr(args, "warning_log_file", "")
    if warning_log_file:
        return warning_log_file
    output_dir = str(getattr(args, "output_dir", "") or "").strip()
    if output_dir:
        return os.path.join(output_dir, "warning_logs.txt")
    output_path = getattr(args, "output_path", None)
    if not output_path:
        return ""
    output_path_dir = os.path.dirname(output_path)
    if os.path.basename(os.path.normpath(output_path_dir)) == "checkpoints":
        output_dir = os.path.dirname(output_path_dir)
    else:
        output_dir = output_path_dir
    if not output_dir:
        return ""
    return os.path.join(output_dir, "warning_logs.txt")


# 函数作用：普通 python 多卡启动时自动 spawn DDP；前置调用：训练入口最早阶段；后续调用：子进程执行 train_entrypoint。
def launch_auto_ddp_if_needed(args, train_entrypoint):
    """在普通 python 启动且请求多卡时，自动 spawn 多进程并接管执行。"""
    engine = _configured_engine(args)
    requested = parse_requested_gpu_count(getattr(args, "gpus", ""))
    if requested <= 0:
        raise RuntimeProjectionError(
            "launch_profile must project at least one logical device"
        )

    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        if engine == "single_process":
            raise RuntimeProjectionError(
                "single_process Config cannot be launched with WORLD_SIZE > 1"
            )
        return False

    if engine == "single_process":
        if requested != 1:
            raise RuntimeProjectionError(
                "single_process Config requires device_count=1"
            )
        return False

    if requested < 2:
        raise RuntimeProjectionError(
            f"{engine} Config requires device_count >= 2"
        )
    if not torch.cuda.is_available():
        raise RuntimeProjectionError(
            f"{engine} Config requires CUDA for distributed launch"
        )
    visible = torch.cuda.device_count()
    world_size = requested

    if world_size > visible:
        raise ValueError(
            f"Requested {world_size} GPUs from --gpus, but only {visible} visible GPUs are available."
        )

    if "MASTER_PORT" not in os.environ:
        os.environ["MASTER_PORT"] = find_free_port()
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")

    print(
        f"[Auto-{engine}] Explicit distributed engine requested. "
        f"Spawning {world_size} processes (MASTER_ADDR={os.environ['MASTER_ADDR']}, "
        f"MASTER_PORT={os.environ['MASTER_PORT']})."
    )

    try:
        mp.spawn(_auto_spawn_worker, args=(world_size, args, train_entrypoint), nprocs=world_size, join=True)
    except BaseException as e:
        warning_log_file = _infer_warning_log_file_from_args(args)
        output_dir = os.path.dirname(warning_log_file) if warning_log_file else ""
        append_fatal_error_log(
            warning_log_file,
            source="AutoDDPFailure",
            exc=e,
            output_dir=output_dir,
            log_file=os.path.join(output_dir, "train_logs.txt") if output_dir else "",
            also_print=False,
        )
        raise
    return True


# 函数作用：生成 DeepSpeed ZeRO-2 配置；前置调用：build_train_engine；后续调用：deepspeed.initialize。
def build_deepspeed_zero2_config(args):
    """根据当前训练参数生成 DeepSpeed ZeRO-2 配置字典。"""
    use_bf16 = bool(getattr(args, "use_mixed_precision", False))
    return {
        "train_batch_size": int(getattr(args, "batch_size", 1))
        * max(1, int(getattr(args, "grad_accum_steps", 1)))
        * max(1, int(os.environ.get("WORLD_SIZE", "1"))),
        "gradient_accumulation_steps": 1,
        "gradient_clipping": 1.0,
        "zero_optimization": {
            "stage": int(getattr(args, "zero_stage", 2)),
            "allgather_partitions": True,
            "reduce_scatter": True,
            "allgather_bucket_size": int(getattr(args, "zero_allgather_bucket_size", 5e8)),
            "reduce_bucket_size": int(getattr(args, "zero_reduce_bucket_size", 5e8)),
            "overlap_comm": True,
            "contiguous_gradients": True,
        },
        "optimizer": {
            "type": "AdamW",
            "params": {
                "lr": float(getattr(args, "lr", 1e-4)),
                "betas": [0.9, 0.999],
                "eps": 1e-8,
                "weight_decay": 0.0,
            },
        },
        "bf16": {"enabled": use_bf16},
        "fp16": {"enabled": False},
        "steps_per_print": 2000,
        "wall_clock_breakdown": False,
    }
