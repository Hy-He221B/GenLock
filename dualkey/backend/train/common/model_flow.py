# 脚本作用：把 backend runtime 产出的训练模型包装成训练循环实际使用的 engine。
# 前置调用：训练入口完成模型 backend 构建和 runtime context 初始化。
# 后续调用：训练主循环使用返回的 wrapped_model/optimizer 执行 forward、backward、checkpoint。
"""Train-engine construction for backend runtimes."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping

import torch

from dualkey.backend.train.common.runtime_flow import build_deepspeed_zero2_config


# Validate an opt-in optimizer grouping before constructing any optimizer.
def _build_optimizer_parameters(args, train_runtime, trainable_params):
    """
    Input Config args, BackendRuntime, and its flat trainable parameter list.
    Output the unchanged flat list or validated scaled optimizer param groups.
    Core logic derives each group LR from the one Config-owned base LR and
    proves group ownership is exactly the flat BackendRuntime contract.
    Side effects: none; BackendRuntime group mappings are copied.
    """
    runtime_groups = getattr(train_runtime, "optimizer_param_groups", None)
    if runtime_groups is None:
        # Preserve the historical single-group constructor exactly for every
        # backend that does not opt into the new contract.
        return trainable_params
    if not isinstance(runtime_groups, (list, tuple)) or not runtime_groups:
        raise ValueError(
            "BackendRuntime optimizer_param_groups must be a non-empty sequence"
        )

    base_lr = float(args.lr)
    if not math.isfinite(base_lr) or base_lr < 0.0:
        raise ValueError(
            f"optimizer base LR must be finite and non-negative: {base_lr}"
        )

    flat_ids = [id(parameter) for parameter in trainable_params]
    if len(set(flat_ids)) != len(flat_ids):
        raise ValueError(
            "BackendRuntime trainable_params contains duplicate parameter objects"
        )

    prepared_groups = []
    grouped_params = []
    group_names: set[str] = set()
    for group_index, raw_group in enumerate(runtime_groups):
        if not isinstance(raw_group, Mapping):
            raise TypeError(
                f"optimizer param group {group_index} must be a mapping"
            )
        if "lr" in raw_group:
            raise ValueError(
                f"optimizer param group {group_index} cannot set lr directly; "
                "use dualkey_lr_scale"
            )
        if "params" not in raw_group:
            raise ValueError(f"optimizer param group {group_index} has no params")
        params = list(raw_group["params"])
        if not params:
            raise ValueError(f"optimizer param group {group_index} has no parameters")

        raw_scale = raw_group.get("dualkey_lr_scale", 1.0)
        if isinstance(raw_scale, bool):
            raise ValueError(
                f"optimizer param group {group_index} has invalid dualkey_lr_scale"
            )
        scale = float(raw_scale)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(
                f"optimizer param group {group_index} requires finite "
                f"dualkey_lr_scale > 0, got {raw_scale!r}"
            )
        raw_name = raw_group.get("dualkey_group_name", f"group_{group_index}")
        name = str(raw_name).strip()
        if not name:
            raise ValueError(
                f"optimizer param group {group_index} requires a non-empty "
                "dualkey_group_name"
            )
        if name in group_names:
            raise ValueError(f"duplicate optimizer dualkey_group_name {name!r}")
        group_names.add(name)

        prepared = dict(raw_group)
        prepared["params"] = params
        prepared["dualkey_lr_scale"] = scale
        prepared["dualkey_group_name"] = name
        prepared["lr"] = base_lr * scale
        prepared_groups.append(prepared)
        grouped_params.extend(params)

    grouped_ids = [id(parameter) for parameter in grouped_params]
    if len(set(grouped_ids)) != len(grouped_ids):
        raise ValueError(
            "BackendRuntime optimizer_param_groups owns a parameter more than once"
        )
    flat_set = set(flat_ids)
    grouped_set = set(grouped_ids)
    if grouped_set != flat_set:
        raise ValueError(
            "BackendRuntime optimizer_param_groups ownership differs from "
            f"trainable_params: missing={len(flat_set - grouped_set)}, "
            f"extra={len(grouped_set - flat_set)}"
        )
    return prepared_groups


# 函数作用：构建 DDP/DeepSpeed/单卡训练 engine；前置调用：backend runtime 已返回 train_model 和 trainable_params；后续调用：训练循环接管。
def build_train_engine(args, train_runtime, runtime_ctx, deepspeed_module=None):
    """
    Input training args, BackendRuntime, runtime context, and optional DeepSpeed module.
    Output model object used by the training loop and optimizer.
    Core logic wraps runtime.train_model with DDP/DeepSpeed or AdamW.
    Side effects: initializes DDP/DeepSpeed/optimizer state.
    """
    wrapped_model = train_runtime.train_model
    trainable_params = list(train_runtime.trainable_params)
    optimizer_parameters = _build_optimizer_parameters(
        args,
        train_runtime,
        trainable_params,
    )
    distributed = runtime_ctx["distributed"]
    local_rank = runtime_ctx["local_rank"]
    is_main = runtime_ctx["is_main"]
    use_deepspeed = runtime_ctx["use_deepspeed"]

    if distributed and (not use_deepspeed):
        dynamic_optional_forward = (
            float(getattr(args, "lambda_q4_adapter_causal_ce", 0.0)) > 0.0
            or float(getattr(args, "lambda_clean_base_kl", 0.0)) > 0.0
            or float(getattr(args, "lambda_dkicl_interaction", 0.0)) > 0.0
            or float(getattr(args, "lambda_dkicl_adapter_interaction", 0.0)) > 0.0
            or float(getattr(args, "lambda_dkicl_adapter_shortcut", 0.0)) > 0.0
        )
        enable_static_graph = bool(int(getattr(args, "enable_ddp_static_graph", 1)))
        # This training graph performs multiple fixed forwards per step. Static
        # graph keeps DDP stable for shared params across those backward paths.
        find_unused_parameters = (not enable_static_graph) and (
            bool(int(getattr(args, "ddp_find_unused_parameters", 0))) or dynamic_optional_forward
        )
        wrapped_model = torch.nn.parallel.DistributedDataParallel(
            wrapped_model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=find_unused_parameters,
        )
        if enable_static_graph and hasattr(wrapped_model, "_set_static_graph"):
            wrapped_model._set_static_graph()
            if is_main:
                print("Enabled DDP static graph for checkpointed LoRA training.")
        elif is_main:
            print(
                "DDP dynamic graph mode: "
                f"find_unused_parameters={find_unused_parameters}, "
                f"dynamic_optional_forward={dynamic_optional_forward}, "
                f"enable_ddp_static_graph={int(enable_static_graph)}"
            )

    ds_engine = None
    optimizer = None
    if use_deepspeed:
        ds_config = build_deepspeed_zero2_config(args)
        ds_engine, optimizer, _, _ = deepspeed_module.initialize(
            model=wrapped_model,
            model_parameters=optimizer_parameters,
            config=ds_config,
            dist_init_required=False,
        )
        if is_main:
            ds_world_size = int(os.environ.get("WORLD_SIZE", "1")) if distributed else 1
            print(
                f"DeepSpeed initialized with ZeRO stage={ds_config['zero_optimization']['stage']}, "
                f"world_size={ds_world_size}"
            )
    else:
        optimizer = torch.optim.AdamW(optimizer_parameters, lr=args.lr)
        optimizer.zero_grad(set_to_none=True)

    wrapped_model_for_loop = ds_engine if ds_engine is not None else wrapped_model
    return wrapped_model_for_loop, optimizer
