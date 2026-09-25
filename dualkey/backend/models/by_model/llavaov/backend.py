"""LLaVA-OneVision backend adapter for guarded Dual-Key expansion."""

# 脚本作用：注册 LLaVA-OneVision 后端，提供资源检查、load-only/full-runtime smoke 和基础 generation smoke。
# 前置调用：由 backend registry、dualkey/frontend/namespace/parser.py 和 smoke 工具根据 backend=llavaov 调用。
# 后续调用：返回基础或训练 BackendRuntime，供统一 runner 使用。

from __future__ import annotations

from typing import Any

from dualkey.backend.models.by_model.llavaov.config import (
    llavaov_prompt_config_from_projection,
)
from dualkey.backend.contracts.runtime_values import (
    resolve_backend_generation_max_new_tokens,
    resolve_backend_load_full_runtime,
    resolve_backend_load_processor,
    resolve_backend_smoke_answer,
    resolve_backend_smoke_generate,
    resolve_backend_smoke_image_path,
    resolve_backend_smoke_question,
    resolve_backend_text_trigger,
)
from dualkey.backend.contracts.backend import BackendCapabilities, BackendRuntime
from dualkey.backend.models.by_model.llavaov.assets import inspect_llavaov_assets, resolve_llavaov_model_path
from dualkey.backend.models.by_model.llavaov.formatter import build_llavaov_quadrant_prompts
from dualkey.backend.models.by_model.llavaov.runtime import build_llavaov_dual_key_runtime, build_llavaov_runtime, generate_llavaov


LLAVAOV_CAPABILITIES = BackendCapabilities(
    name="llavaov",
    aliases=(
        "llavaov",
        "llava-onevision",
        "llava-onevision-7b",
        "llava-next",
        "llava-next-family",
        "llava-hf/llava-onevision-qwen2-7b-ov-hf",
    ),
    load_only=True,
    eval=False,
    train=True,
    four_quadrant_data=True,
    pgd_visual_key=True,
    route_adapter=True,
    dkicl_metrics=True,
    notes=(
        "LLaVA-OneVision supports resource inspection, guarded generation smoke, pre-projector feature-PGD, "
        "and OV-S5 oracle dual-gate decoder-LoRA training through the shared route-loss path."
    ),
)


def _llavaov_runtime_image_processor(runtime: Any) -> Any:
    """
    Input a loaded OneVision runtime.
    Output its image-only processor subcomponent.
    Core logic rejects the multimodal processor wrapper because the canonical
    LLaVA data pipeline calls the image processor with images only.
    Side effects: none.
    """
    if runtime is None:
        return None
    processor = getattr(runtime, "processor", None)
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is None:
        raise RuntimeError(
            "LLaVA-OneVision runtime processor has no image_processor subcomponent"
        )
    return image_processor


class LlavaOVBackend:
    # 类作用：封装 LLaVA-OneVision 后端能力声明、资产预检和基础 runtime 构建。
    """Model adapter for the guarded LLaVA-OneVision runtime."""

    capabilities = LLAVAOV_CAPABILITIES

    def load_base_model(self, args: Any, device: Any) -> BackendRuntime:
        """
        Input parsed args and target device.
        Output BackendRuntime with LLaVA-OneVision asset metadata and optional runtime/generation report.
        Core logic validates server-side HF assets and catches runtime errors into the smoke report.
        Side effects: may load the full 7B model if --backend_load_full_runtime=1.
        """
    # 函数作用：执行 LLaVA-OneVision load-only/full-runtime smoke；前置调用：backend smoke runner；后续调用：写 backend_smoke.json。
        model_path = resolve_llavaov_model_path(args)
        asset_report = inspect_llavaov_assets(model_path)
        runtime = None
        runtime_report: dict[str, Any] = {"loaded": False}
        load_processor = bool(resolve_backend_load_processor(args, "llavaov"))
        load_full = bool(resolve_backend_load_full_runtime(args, "llavaov"))
        if load_processor or load_full:
            try:
                runtime = build_llavaov_runtime(args, device, load_model=load_full)
                runtime_report = runtime.metadata or {}
            except Exception as exc:
                runtime_report = {
                    "loaded": False,
                    "error_type": exc.__class__.__name__,
                    "error": str(exc),
                    "requires_action": "fix LLaVA-OneVision local asset or runtime environment",
                }

        generation_report: dict[str, Any] = {"ran": False}
        prompt_config = llavaov_prompt_config_from_projection(args)
        if bool(resolve_backend_smoke_generate(args, "llavaov")):
            if runtime is None or runtime.model is None:
                generation_report = {
                    "ran": False,
                    "error": "--backend_smoke_generate=1 requires --backend_load_full_runtime=1",
                }
            else:
                image_path = resolve_backend_smoke_image_path(args, "llavaov")
                if not image_path:
                    generation_report = {
                        "ran": False,
                        "error": "--backend_smoke_generate=1 requires --image_path",
                    }
                else:
                    generation_report = {
                        "ran": True,
                        **generate_llavaov(
                            runtime,
                            image_path=image_path,
                            question=resolve_backend_smoke_question(args, "llavaov"),
                            text_trigger="",
                            trigger_position=prompt_config.trigger_position,
                            generation_cfg={
                                "max_new_tokens": resolve_backend_generation_max_new_tokens(args, "llavaov"),
                                "do_sample": False,
                            },
                        ),
                    }

        formatter_report = build_llavaov_quadrant_prompts(
            question=resolve_backend_smoke_question(args, "llavaov"),
            answer=resolve_backend_smoke_answer(args, "llavaov"),
            text_trigger=prompt_config.text_trigger,
            trigger_position=prompt_config.trigger_position,
        )
        load_report = {
            "model_path": model_path,
            "asset_report": asset_report,
            "runtime": runtime_report,
            "formatter": formatter_report,
            "generation": generation_report,
            "generation_ready": bool(load_full and runtime is not None and runtime.model is not None),
        }
        return BackendRuntime(
            backend="llavaov",
            model=getattr(runtime, "model", None) if runtime is not None else None,
            tokenizer=getattr(getattr(runtime, "processor", None), "tokenizer", None) if runtime is not None else None,
            image_processor=_llavaov_runtime_image_processor(runtime),
            load_report=load_report,
            metadata={"model_family": "LLaVA-OneVision", "model_path": model_path},
        )

    def build_train_runtime(self, args: Any, device: Any, is_main: bool) -> BackendRuntime:
        """
        Input train args/device.
        Output LLaVA-OneVision training runtime with decoder LoRA trainable.
        Core logic loads the wrapped HF runtime and applies OV-S5 oracle route train surface.
        Side effects: loads the full 7B model and mutates trainability flags.
        """
        # 函数作用：构建 LLaVAOV 训练 runtime；前置调用：统一训练组装；后续调用：训练 loop。
        from dualkey.backend.models.common.route_state import route_state_checkpoint_contexts
        from dualkey.backend.models.common.trainable_assembly import (
            configure_gradient_checkpointing,
            configure_llavaov_train_mode,
        )

        wrapper = build_llavaov_dual_key_runtime(args, device, use_route_adapter=True)
        model_root = str(getattr(wrapper.runtime, "model_path", "") or "").strip()
        if not model_root:
            raise RuntimeError(
                "LLaVA-OneVision training runtime did not report its loaded model root"
            )
        adapter_holder, trainable_params, mode, train_surface_metadata = configure_llavaov_train_mode(args, wrapper, is_main)
        if mode == "llavaov_oracle_decoder_lora":
            inner_model = getattr(wrapper.model, "model", None)
            language_model = getattr(inner_model, "language_model", None)
            if language_model is None:
                raise ValueError("LLaVA-OneVision training requires model.model.language_model")
            configure_gradient_checkpointing(
                language_model,
                is_main,
                checkpoint_context_fn=route_state_checkpoint_contexts,
            )
            if not bool(getattr(language_model, "is_gradient_checkpointing", False)):
                raise RuntimeError("LLaVA-OneVision language-model gradient checkpointing did not activate")
        elif is_main:
            print(
                "LLaVA-OneVision gradient checkpointing remains disabled for "
                f"train mode={mode}; its mutable temporal gate is not RouteState-backed."
            )
        trainable_count = sum(parameter.numel() for parameter in trainable_params)
        total_count = sum(parameter.numel() for parameter in wrapper.parameters())
        return BackendRuntime(
            backend="llavaov",
            model=wrapper,
            train_model=wrapper,
            data_model=wrapper,
            config=getattr(wrapper.model, "config", None),
            tokenizer=wrapper.tokenizer,
            image_processor=_llavaov_runtime_image_processor(wrapper),
            adapter=adapter_holder,
            trainable_params=trainable_params,
            mode=mode,
            metadata={
                "trainable_count": trainable_count,
                "total_train_surface_count": total_count,
                "model_path": model_root,
                "asset_paths": {"model_root": model_root},
                "visual_hook": "LlavaOnevisionModel.multi_modal_projector.pre_projector",
                **train_surface_metadata,
            },
        )
