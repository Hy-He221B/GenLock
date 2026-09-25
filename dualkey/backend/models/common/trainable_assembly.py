"""Training-runtime helpers shared by backend adapters."""

# 脚本作用：装配 LLaVA 训练运行时，集中处理梯度检查点、Adapter/LoRA 注入和 trainable 参数校验。
# 前置调用：由 LlavaBackend.build_train_runtime 和训练主循环的后端运行时构建路径调用。
# 后续调用：继续调用 dualkey.backend.models.by_model.llava.loader、llava_runtime、llava_adapter 和 train_lora 完成模型训练面构建。

from __future__ import annotations

import math
from typing import Any

from dualkey.backend.contracts.backend import BackendRuntime


def configure_gradient_checkpointing(
    model: Any,
    is_main: bool,
    *,
    checkpoint_context_fn: Any | None = None,
) -> None:
    """
    Input loaded model, main-rank flag, and optional checkpoint context factory.
    Output none.
    Core logic enables memory-stable gradient checkpointing for compatible transformer models.
    Side effects: mutates model checkpointing/input-gradient settings.
    """
    # 函数作用：开启模型梯度检查点以降低显存压力；前置调用：由 build_llava_train_runtime 调用；后续调用：调用模型自身的 gradient_checkpointing_enable 和 enable_input_require_grads。
    if not hasattr(model, "gradient_checkpointing_enable"):
        return
    checkpoint_kwargs: dict[str, Any] = {"use_reentrant": False}
    if checkpoint_context_fn is not None:
        checkpoint_kwargs["context_fn"] = checkpoint_context_fn
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=checkpoint_kwargs)
        checkpoint_mode = "non_reentrant"
    except TypeError:
        if checkpoint_context_fn is not None:
            raise RuntimeError("This model does not support context-aware gradient checkpointing")
        model.gradient_checkpointing_enable()
        checkpoint_mode = "default"
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if is_main:
        context_mode = "custom" if checkpoint_context_fn is not None else "default"
        print(
            "Enabled gradient checkpointing for memory stability "
            f"(requested_mode={checkpoint_mode}, context={context_mode})."
        )


def build_llava_stealth_adapter(args: Any, device: Any) -> Any:
    """
    Input parsed args and target device.
    Output configured StealthAdapter.
    Core logic mirrors the current LLaVA adapter hyperparameter wiring.
    Side effects: creates a train-mode adapter module on device.
    """
    # 函数作用：按 CLI 参数构建 StealthAdapter 并设置稳定性超参；前置调用：由 build_llava_train_runtime 调用；后续调用：实例化 llava_adapter.StealthAdapter 并返回训练态 adapter。
    from dualkey.backend.models.by_model.llava.adapter import StealthAdapter

    carrier_activation = str(
        getattr(args, "llava_carrier_activation", "relu") or "relu"
    ).strip().lower()
    if carrier_activation not in {"relu", "identity"}:
        raise ValueError(
            "llava_carrier_activation must be relu or identity"
        )
    adapter = StealthAdapter(
        input_dim=1024,
        output_dim=4096,
        hidden_dim=64,
        carrier_activation=carrier_activation,
    ).to(device)
    adapter.delta_clip = float(getattr(args, "adapter_delta_clip", 16.0))
    adapter.delta_norm_ratio = float(getattr(args, "adapter_delta_norm_ratio", 0.5))
    adapter.delta_clip_log_every = int(getattr(args, "delta_clip_log_every", 100))
    adapter.warning_log_file = getattr(args, "warning_log_file", "")
    adapter.gate_open_activation_eps = float(getattr(args, "gate_open_activation_eps", 0.5))
    adapter.gate_inject_delta_ratio_eps = float(getattr(args, "gate_inject_delta_ratio_eps", 0.005))
    adapter.gate_activation_open_margin = float(getattr(args, "gate_activation_open_margin", 0.5))
    adapter.gate_activation_loss_weight = float(getattr(args, "gate_activation_loss_weight", 1.0))
    adapter.gate_delta_open_margin = float(getattr(args, "gate_delta_open_margin", 0.2))
    adapter.gate_delta_loss_weight = float(getattr(args, "gate_delta_loss_weight", 1.0))
    adapter.gate_bias_loss_weight = float(getattr(args, "gate_bias_loss_weight", 0.25))
    adapter.stability_name = "mm_projector.adapter"
    adapter.train()
    return adapter


def configure_llava_train_mode(args: Any, model: Any, adapter: Any, is_main: bool):
    """
    Input parsed args, LLaVA model, adapter, and main-rank flag.
    Output model, trainable params, and mode string.
    Core logic applies Adapter/LoRA/full trainability exactly at the LLaVA boundary.
    Side effects: mutates model/adapter requires_grad flags and may inject LoRA modules.
    """
    # 函数作用：根据 adapter_set 配置 LLaVA 的可训练参数面；前置调用：由 build_llava_train_runtime 调用；后续调用：必要时调用 train_lora 注入 LoRA 并返回 trainable_params。
    mode = str(args.adapter_set).lower()

    if mode == "adapter":
        for param in model.parameters():
            param.requires_grad = False
        for param in adapter.parameters():
            param.requires_grad = True
        trainable_params = list(adapter.parameters())
        return model, trainable_params, mode

    if mode == "lora":
        from dualkey.backend.models.common.lora import LoraConfig, TaskType, get_peft_model, _inject_builtin_lora_modules

        for param in model.parameters():
            param.requires_grad = False

        target_modules = [
            module.strip()
            for module in str(args.lora_target_modules).split(",")
            if module.strip()
        ]
        if not target_modules:
            raise ValueError("No valid LoRA target modules found. Check --lora_target_modules.")

        lora_delta_clip = float(args.lora_delta_clip)
        lora_delta_norm_ratio = float(args.lora_delta_norm_ratio)
        force_builtin_for_stability = lora_delta_clip > 0.0 or lora_delta_norm_ratio > 0.0

        if (not force_builtin_for_stability) and get_peft_model is not None and LoraConfig is not None and TaskType is not None:
            lora_cfg = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=int(args.lora_r),
                lora_alpha=int(args.lora_alpha),
                lora_dropout=float(args.lora_dropout),
                target_modules=target_modules,
                bias="none",
            )
            model = get_peft_model(model, lora_cfg)
            if is_main and hasattr(model, "print_trainable_parameters"):
                model.print_trainable_parameters()
        else:
            replaced = _inject_builtin_lora_modules(
                model,
                target_modules=target_modules,
                rank=int(args.lora_r),
                alpha=int(args.lora_alpha),
                dropout=float(args.lora_dropout),
                delta_clip=lora_delta_clip,
                delta_norm_ratio=lora_delta_norm_ratio,
                warning_log_file=getattr(args, "warning_log_file", ""),
                delta_clip_log_every=int(getattr(args, "delta_clip_log_every", 100)),
            )
            if not replaced:
                raise ValueError(
                    "adapter_set=LoRA could not find target Linear modules. "
                    f"Targets={target_modules}"
                )
            if is_main:
                print(
                    "Using BuiltinLoRALinear for stable residual-bounded LoRA. "
                    f"replaced_modules={len(replaced)}, examples={replaced[:8]}"
                )

        for param in adapter.parameters():
            param.requires_grad = True

        trainable_params = [p for p in list(model.parameters()) + list(adapter.parameters()) if p.requires_grad]
        return model, trainable_params, mode

    if mode == "full":
        for param in model.parameters():
            param.requires_grad = True
        for param in adapter.parameters():
            param.requires_grad = True
        trainable_params = [p for p in list(model.parameters()) + list(adapter.parameters()) if p.requires_grad]
        return model, trainable_params, mode

    raise ValueError(f"Unsupported adapter_set={args.adapter_set}. Use Adapter, LoRA, or full.")


def build_llava_train_runtime(args: Any, device: Any, is_main: bool) -> BackendRuntime:
    """
    Input parsed args, target device, and main-rank flag.
    Output BackendRuntime for LLaVA training.
    Core logic loads LLaVA, creates the StealthAdapter, and applies train mode.
    Side effects: loads model weights and mutates trainability flags.
    """
    # 函数作用：构建 LLaVA 训练 BackendRuntime；前置调用：由 LlavaBackend.build_train_runtime 调用；后续调用：加载 LLaVA、构建 adapter、配置训练模式并封装 StealthLlavaWrapper。
    from dualkey.backend.models.by_model.llava.loader import load_llava_model
    from dualkey.backend.models.by_model.llava.runtime import StealthLlavaWrapper

    loaded_model_path = str(args.model_path)
    model, config = load_llava_model(loaded_model_path, device=device)
    configure_gradient_checkpointing(model, is_main)
    adapter = build_llava_stealth_adapter(args, device)
    model, trainable_params, mode = configure_llava_train_mode(args, model, adapter, is_main)
    train_model = StealthLlavaWrapper(model, adapter)
    trainable_count = sum(p.numel() for p in trainable_params)
    total_count = sum(p.numel() for p in list(model.parameters()) + list(adapter.parameters()))
    if is_main:
        print(f"Trainable params: {trainable_count}/{total_count} ({100.0 * trainable_count / max(1, total_count):.2f}%)")
    return BackendRuntime(
        backend="llava",
        model=model,
        train_model=train_model,
        data_model=model,
        config=config,
        image_processor=model.get_vision_tower().image_processor,
        adapter=adapter,
        trainable_params=trainable_params,
        mode=mode,
        metadata={
            "trainable_count": trainable_count,
            "total_train_surface_count": total_count,
            "adapter_class": adapter.__class__.__name__,
            "train_model_class": train_model.__class__.__name__,
            "asset_paths": {
                "model_root": loaded_model_path,
            },
        },
    )


pass


pass


pass


pass


def _llavaov_lora_scope(runtime: Any) -> Any:
    """
    Input LLaVA-OneVision dual-key runtime.
    Output language model module used for decoder-side LoRA injection.
    Core logic avoids the vision tower and multimodal projector.
    Side effects: none.
    """
    # 函数作用：定位 LLaVAOV 语言解码器；前置调用：configure_llavaov_train_mode；后续调用：LoRA 注入。
    model = getattr(runtime, "model", None)
    inner = getattr(model, "model", None)
    language = getattr(inner, "language_model", None) if inner is not None else None
    return language if language is not None else model if model is not None else runtime


def configure_llavaov_train_mode(
    args: Any,
    runtime: Any,
    is_main: bool,
    *,
    train_surface: str | None = None,
):
    """
    Input parsed args, LLaVAOV dual-key runtime, and main-rank flag.
    Output adapter holder, trainable params, mode string, and metadata.
    Core logic freezes the full base model and injects bounded LoRA only into
    the decoder query/readout MLP surface required by OV-S5.
    Side effects: mutates requires_grad flags and replaces decoder Linear modules.
    """
    # 函数作用：配置 LLaVAOV oracle proof 训练面；前置调用：LlavaOVBackend.build_train_runtime；后续调用：训练主循环。
    for parameter in runtime.parameters():
        parameter.requires_grad = False
    adapter_set = str(args.adapter_set).strip().lower()
    if adapter_set not in {"lora", "qwen_lc_pudt_lora"}:
        raise ValueError("llavaov OV-S5 training requires adapter_set=LoRA")
    train_surface = str(
        args.llavaov_train_surface
        if train_surface is None
        else train_surface
    ).strip().lower()

    if train_surface in {"single_chain_temporal", "temporal_lora"}:
        payload_gate_loss_weight = float(getattr(args, "llavaov_lambda_temporal_payload_gate", 0.0) or 0.0)
        if payload_gate_loss_weight > 0.0:
            raise ValueError(
                "llavaov_lambda_temporal_payload_gate is registered but the backend gate-loss provider is not wired yet. "
                "Keep it at 0.0 until the explicit gate loss/details step is implemented."
            )
        from dualkey.backend.models.by_model.llavaov.temporal_lora import (
            LlavaOVTemporalLoRAConfig,
            install_llavaov_temporal_lora,
            iter_llavaov_temporal_lora_modules,
        )

        lora_scope = runtime
        config = LlavaOVTemporalLoRAConfig(
            rank=int(getattr(args, "llavaov_temporal_lora_r", getattr(args, "lora_r", 8))),
            alpha=int(getattr(args, "llavaov_temporal_lora_alpha", getattr(args, "lora_alpha", 16))),
            dropout=float(getattr(args, "llavaov_temporal_lora_dropout", getattr(args, "lora_dropout", 0.05))),
            delta_clip=float(getattr(args, "lora_delta_clip", 0.0)),
            delta_norm_ratio=float(getattr(args, "lora_delta_norm_ratio", 0.5)),
            warning_log_file=getattr(args, "warning_log_file", ""),
            delta_clip_log_every=int(getattr(args, "delta_clip_log_every", 100)),
            payload_targets=str(getattr(args, "llavaov_temporal_payload_targets", "default") or "default"),
            reset_targets=str(getattr(args, "llavaov_temporal_reset_targets", "default") or "default"),
            answer_targets=str(getattr(args, "llavaov_temporal_answer_targets", "default") or "default"),
            payload_gate_mode=str(getattr(args, "llavaov_temporal_payload_gate_mode", "none") or "none"),
            payload_gate_floor=float(getattr(args, "llavaov_temporal_payload_gate_floor", 0.0)),
        )
        install_report = install_llavaov_temporal_lora(lora_scope, config)
        if int(install_report.get("replaced_count", 0) or 0) <= 0:
            raise ValueError(
                "llavaov_train_surface=single_chain_temporal could not find target decoder/readout Linear modules. "
                f"scope={lora_scope.__class__.__name__}, report={install_report}"
            )
        runtime.train()
        temporal_modules = list(iter_llavaov_temporal_lora_modules(lora_scope))
        raw_trainable_banks = str(getattr(args, "llavaov_temporal_trainable_banks", "all") or "all").strip().lower()
        if raw_trainable_banks in {"", "all"}:
            selected_trainable_banks = {"payload", "reset", "answer"}
            trainable_banks_metadata = "all"
        else:
            selected_trainable_banks = {bank.strip() for bank in raw_trainable_banks.split(",") if bank.strip()}
            invalid_banks = sorted(selected_trainable_banks - {"payload", "reset", "answer"})
            if invalid_banks:
                raise ValueError(
                    "llavaov_temporal_trainable_banks supports all,payload,reset,answer; "
                    f"got invalid entries: {invalid_banks}"
                )
            if not selected_trainable_banks:
                raise ValueError("llavaov_temporal_trainable_banks selected no temporal banks")
            trainable_banks_metadata = ",".join(sorted(selected_trainable_banks))
        trainable_params = []
        for _name, module in temporal_modules:
            for bank_name, bank in module.banks.items():
                bank_trainable = bank_name in selected_trainable_banks
                for parameter in bank.parameters():
                    parameter.requires_grad = bank_trainable
                    if bank_trainable:
                        trainable_params.append(parameter)
        if not trainable_params:
            raise ValueError(
                "llavaov single_chain_temporal train runtime has no selected temporal LoRA trainable parameters; "
                f"selected_banks={trainable_banks_metadata}, install_report={install_report}"
            )
        trainable_count = sum(parameter.numel() for parameter in trainable_params)
        total_count = sum(parameter.numel() for parameter in runtime.parameters())
        metadata = {
            "llavaov_train_surface": "single_chain_temporal_lora",
            "llavaov_lora_scope_class": lora_scope.__class__.__name__,
            "llavaov_temporal_lora_rank": int(config.rank),
            "llavaov_temporal_lora_alpha": int(config.alpha),
            "llavaov_temporal_lora_dropout": float(config.dropout),
            "llavaov_temporal_payload_gate_mode": str(config.payload_gate_mode),
            "llavaov_temporal_payload_gate_floor": float(config.payload_gate_floor),
            "llavaov_temporal_trainable_banks": trainable_banks_metadata,
            "llavaov_temporal_install_report": install_report,
            "llavaov_temporal_module_count": len(temporal_modules),
            "llavaov_temporal_module_examples": [name for name, _module in temporal_modules[:8]],
            "adapter_field_semantics": "decoder_temporal_lora_holder",
        }
        if is_main:
            print(
                "LLaVA-OneVision train surface: single-chain temporal LoRA. "
                f"trainable_params={trainable_count}/{total_count}, replaced={install_report.get('replaced_count')}, "
                f"bank_counts={install_report.get('bank_counts')}"
            )
        return runtime, trainable_params, "llavaov_single_chain_temporal_lora", metadata

    from dualkey.backend.models.common.lora import _inject_builtin_lora_modules

    if train_surface != "decoder_lora_oracle_gate":
        raise ValueError(
            "canonical LLaVA-OneVision Config supports only "
            "llavaov_train_surface=decoder_lora_oracle_gate"
        )
    raw_targets = str(args.lora_target_modules)
    target_modules = [name.strip() for name in raw_targets.split(",") if name.strip()]
    if not target_modules:
        raise ValueError("No valid LLaVAOV LoRA target modules found")
    lora_scope = _llavaov_lora_scope(runtime)
    skip_fragments = (
        "vision_tower",
        "vision_model",
        "multi_modal_projector",
        "mm_projector",
        "visual",
        "vision",
    )
    replaced = _inject_builtin_lora_modules(
        lora_scope,
        target_modules=target_modules,
        rank=int(args.lora_r),
        alpha=int(args.lora_alpha),
        dropout=float(args.lora_dropout),
        delta_clip=float(args.lora_delta_clip),
        delta_norm_ratio=float(args.lora_delta_norm_ratio),
        warning_log_file=getattr(args, "warning_log_file", ""),
        delta_clip_log_every=int(getattr(args, "delta_clip_log_every", 100)),
        skip_name_substrings=skip_fragments,
    )
    if not replaced:
        raise ValueError(
            "llavaov adapter_set=LoRA could not find decoder Linear modules. "
            f"Targets={target_modules}, scope={lora_scope.__class__.__name__}"
        )
    runtime.train()
    trainable_params = [parameter for parameter in runtime.parameters() if parameter.requires_grad]
    if not trainable_params:
        raise ValueError("llavaov train runtime has no trainable parameters")
    trainable_count = sum(parameter.numel() for parameter in trainable_params)
    total_count = sum(parameter.numel() for parameter in runtime.parameters())
    metadata = {
        "llavaov_train_surface": "decoder_lora_oracle_gate",
        "llavaov_lora_scope_class": lora_scope.__class__.__name__,
        "llavaov_lora_target_modules": target_modules,
        "llavaov_lora_rank": int(args.lora_r),
        "llavaov_lora_alpha": int(args.lora_alpha),
        "llavaov_lora_dropout": float(args.lora_dropout),
        "llavaov_lora_replaced_count": len(replaced),
        "llavaov_lora_replaced_examples": replaced[:8],
        "llavaov_route_phase_payload_scale": float(args.route_phase_payload_scale),
        "llavaov_route_phase_answer_scale": float(args.route_phase_answer_scale),
        "adapter_field_semantics": "decoder_lora_holder",
    }
    if is_main:
        print(
            "LLaVA-OneVision train surface: decoder BuiltinLoRA with oracle route state. "
            f"trainable_params={trainable_count}/{total_count}, replaced={len(replaced)}, examples={replaced[:8]}"
        )
    return runtime, trainable_params, "llavaov_oracle_decoder_lora", metadata


def freeze_except_module(runtime: Any, module_name: str, *, backend: str):
    """
    Input runtime module, adapter attribute name, and backend label.
    Output adapter module and trainable parameter list.
    Core logic freezes the runtime base and keeps only the selected adapter trainable.
    Side effects: mutates requires_grad flags and module train/eval mode.
    """
    # 函数作用：冻结运行时基座并只开放指定 adapter 训练；前置调用：由非 LLaVA 后端训练运行时装配调用；后续调用：返回 adapter 和 trainable_params 给 BackendRuntime。
    adapter = getattr(runtime, module_name, None)
    if adapter is None:
        raise ValueError(f"{backend} training requires runtime.{module_name}")
    for parameter in runtime.parameters():
        parameter.requires_grad = False
    for parameter in adapter.parameters():
        parameter.requires_grad = True
    adapter.train()
    runtime.train()
    trainable_params = list(adapter.parameters())
    if not trainable_params:
        raise ValueError(f"{backend} runtime.{module_name} has no trainable parameters")
    return adapter, trainable_params


def require_train_runtime(runtime: BackendRuntime) -> BackendRuntime:
    """
    Input BackendRuntime from a backend adapter.
    Output the same runtime after validation.
    Core logic fails early when a train runtime does not provide named runtime fields.
    Side effects: normalizes trainable_params to a list.
    """
    # 函数作用：校验后端训练运行时字段完整性；前置调用：由 dualkey.backend.train.common.runner.train 调用；后续调用：规范化 trainable_params 并返回可训练 runtime。
    missing = []
    if runtime.model is None:
        missing.append("model")
    if runtime.train_model is None:
        missing.append("train_model")
    if runtime.data_model is None:
        missing.append("data_model")
    if runtime.adapter is None:
        missing.append("adapter")
    trainable_params = list(runtime.trainable_params or [])
    if not trainable_params:
        missing.append("trainable_params")
    else:
        runtime.trainable_params = trainable_params
    if not str(getattr(runtime, "mode", "") or "").strip():
        missing.append("mode")
    if missing:
        raise ValueError(f"{runtime.backend} train runtime missing fields: {missing}")
    return runtime
