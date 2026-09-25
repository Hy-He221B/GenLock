"""LLaVA-OneVision runtime helpers for load smoke and base generation."""

# 脚本作用：封装 LLaVA-OneVision processor/model 加载、输入构造和基础 generate。
# 前置调用：LLaVA-OneVision backend、resource admission、后续 benchmark generation。
# 后续调用：返回轻量 runtime 或完整 HF runtime；训练/PGD 分支后续在此基础上扩展。

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from functools import wraps
import inspect
from typing import Any

import torch
import torch.nn as nn
from PIL import Image

from dualkey.backend.models.by_model.llavaov.config import (
    llavaov_dual_key_runtime_config_from_projection,
    llavaov_runtime_load_config_from_projection,
)
from dualkey.backend.models.common.runtime import (
    checked_causal_ce,
    limit_supervised_labels,
    resolve_torch_dtype,
    runtime_device,
    shifted_supervised_count,
)
from dualkey.backend.models.by_model.llavaov.formatter import build_llavaov_messages, chat_template_hash
from dualkey.backend.models.common.route_state import route_state_context


@dataclass
class LlavaOVRuntime:
    """Container for LLaVA-OneVision processor/model plus load metadata."""

    model_path: str
    processor: Any = None
    model: Any = None
    device: Any = "cpu"
    dtype: Any = None
    metadata: dict[str, Any] | None = None


@dataclass
class LlavaOVVisualEmbeddings:
    """Container for packed projected visual embeddings and JSON-safe hook metadata."""

    embeddings: torch.Tensor
    metadata: dict[str, Any]


def _resolve_llavaov_inner_model(model_or_runtime: Any) -> Any:
    """
    Input LLaVA-OneVision runtime or model.
    Output inner LlavaOnevisionModel.
    Core logic accepts the local runtime dataclass and HF wrapper model.
    Side effects none.
    """
    # 函数作用：解析 LLaVA-OneVision inner model；前置调用：projector wrapper 安装/移除；后续调用：访问 multi_modal_projector/get_image_features/pack_image_features。
    model = getattr(model_or_runtime, "model", model_or_runtime)
    if hasattr(model, "multi_modal_projector") and hasattr(model, "get_image_features"):
        return model
    inner_model = getattr(model, "model", None)
    if inner_model is not None and hasattr(inner_model, "multi_modal_projector") and hasattr(inner_model, "get_image_features"):
        return inner_model
    raise AttributeError(f"Could not resolve LlavaOnevisionModel from {type(model).__name__}")


def _llavaov_image_num_patches(inner_model: Any, image_sizes: torch.Tensor | None) -> list[int] | None:
    """
    Input inner model and image_sizes.
    Output per-sample AnyRes view counts.
    Core logic mirrors transformers LlavaOnevisionModel.get_image_features.
    Side effects none.
    """
    # 函数作用：复用 HF AnyRes view 数计算；前置调用：patched get_image_features；后续调用：wrapper view_to_sample 审计。
    if image_sizes is None:
        return None
    from transformers.models.llava_onevision.modeling_llava_onevision import image_size_to_num_patches

    config = getattr(inner_model, "config", None)
    if config is None:
        raise RuntimeError("LLaVA-OneVision inner model has no config for image patch counting")
    return [
        int(
            image_size_to_num_patches(
                image_size=imsize,
                grid_pinpoints=config.image_grid_pinpoints,
                patch_size=config.vision_config.image_size,
            )
        )
        for imsize in image_sizes
    ]


def install_llavaov_projector_wrapper(model_or_runtime: Any, adapter: Any | None = None) -> Any:
    """
    Input LLaVA-OneVision runtime/model and optional adapter.
    Output installed LlavaOVProjectorWrapper.
    Core logic wraps only inner_model.multi_modal_projector and records get/pack metadata.
    Side effects mutates the model instance until remove_llavaov_projector_wrapper is called.
    """
    # 函数作用：安装 LLaVA-OneVision projector wrapper；前置调用：OV-S0/OV-S1 runtime 构建；后续调用：route-off 等价、certificate 和 PGD。
    from dualkey.backend.models.by_model.llavaov.route_adapter import LlavaOVProjectorWrapper

    inner_model = _resolve_llavaov_inner_model(model_or_runtime)
    existing = getattr(inner_model, "_dual_llavaov_projector_wrapper", None)
    if isinstance(existing, LlavaOVProjectorWrapper):
        if adapter is not None:
            existing.adapter = adapter
        return existing
    if not hasattr(inner_model, "multi_modal_projector"):
        raise AttributeError(f"{type(inner_model).__name__} has no multi_modal_projector")
    original_projector = inner_model.multi_modal_projector
    original_get_image_features = inner_model.get_image_features
    original_pack_image_features = inner_model.pack_image_features
    wrapper = LlavaOVProjectorWrapper(original_projector, adapter=adapter)

    @wraps(original_get_image_features)
    def _patched_get_image_features(*args: Any, **kwargs: Any) -> Any:
        image_sizes = kwargs.get("image_sizes")
        if image_sizes is None and len(args) >= 2:
            image_sizes = args[1]
        wrapper.set_view_metadata(_llavaov_image_num_patches(inner_model, image_sizes))
        return original_get_image_features(*args, **kwargs)

    @wraps(original_pack_image_features)
    def _patched_pack_image_features(*args: Any, **kwargs: Any) -> Any:
        packed = original_pack_image_features(*args, **kwargs)
        wrapper.record_packed_output(packed)
        return packed

    object.__setattr__(inner_model, "_dual_llavaov_original_projector", original_projector)
    object.__setattr__(inner_model, "_dual_llavaov_original_get_image_features", original_get_image_features)
    object.__setattr__(inner_model, "_dual_llavaov_original_pack_image_features", original_pack_image_features)
    object.__setattr__(inner_model, "_dual_llavaov_projector_wrapper", wrapper)
    inner_model.multi_modal_projector = wrapper
    inner_model.get_image_features = _patched_get_image_features
    inner_model.pack_image_features = _patched_pack_image_features
    return wrapper


def remove_llavaov_projector_wrapper(model_or_runtime: Any) -> None:
    """
    Input LLaVA-OneVision runtime/model.
    Output none.
    Core logic restores original projector/get_image_features/pack_image_features.
    Side effects mutates the model instance.
    """
    # 函数作用：移除 LLaVA-OneVision projector wrapper；前置调用：route-off/counterfactual 清理；后续调用：恢复原 HF 行为。
    inner_model = _resolve_llavaov_inner_model(model_or_runtime)
    original_projector = getattr(inner_model, "_dual_llavaov_original_projector", None)
    original_get_image_features = getattr(inner_model, "_dual_llavaov_original_get_image_features", None)
    original_pack_image_features = getattr(inner_model, "_dual_llavaov_original_pack_image_features", None)
    if original_projector is not None:
        inner_model.multi_modal_projector = original_projector
    if original_get_image_features is not None:
        inner_model.get_image_features = original_get_image_features
    if original_pack_image_features is not None:
        inner_model.pack_image_features = original_pack_image_features
    for name in (
        "_dual_llavaov_original_projector",
        "_dual_llavaov_original_get_image_features",
        "_dual_llavaov_original_pack_image_features",
        "_dual_llavaov_projector_wrapper",
    ):
        if hasattr(inner_model, name):
            delattr(inner_model, name)


def _load_llavaov_model_class():
    """
    Input none.
    Output LlavaOnevisionForConditionalGeneration class.
    Core logic imports the integrated Transformers class and raises an actionable error when unavailable.
    Side effects: imports transformers.
    """
    # 函数作用：集中处理 LLaVA-OneVision class availability；前置调用：runtime build；后续调用：from_pretrained。
    import transformers

    model_cls = getattr(transformers, "LlavaOnevisionForConditionalGeneration", None)
    if model_cls is None:
        version = getattr(transformers, "__version__", "unknown")
        raise ImportError(
            "LLaVA-OneVision requires Transformers exposing LlavaOnevisionForConditionalGeneration; "
            f"current transformers={version}."
        )
    return model_cls


def build_llavaov_runtime(args: Any, device: Any, load_model: bool | None = None) -> LlavaOVRuntime:
    """
    Input args/device and load flags.
    Output LlavaOVRuntime with processor and optionally full model.
    Core logic loads local HF assets using local_files_only by default.
    Side effects: imports transformers and may load a 7B model when load_model is true.
    """
    # 函数作用：构建 LLaVA-OneVision runtime；前置调用：backend smoke/eval；后续调用：generate 或后续训练扩展。
    from transformers import AutoProcessor

    runtime_config = llavaov_runtime_load_config_from_projection(
        args,
        load_full_runtime=load_model,
    )
    model_path = runtime_config.model_path
    processor = AutoProcessor.from_pretrained(
        model_path,
        local_files_only=runtime_config.local_files_only,
        trust_remote_code=runtime_config.trust_remote_code,
    )
    should_load_model = runtime_config.load_full_runtime
    dtype = resolve_torch_dtype(runtime_config.torch_dtype, backend_label="llavaov")
    model = None
    model_report: dict[str, Any] = {"loaded": False}
    if should_load_model:
        model_cls = _load_llavaov_model_class()
        model_kwargs: dict[str, Any] = {
            "local_files_only": runtime_config.local_files_only,
            "trust_remote_code": runtime_config.trust_remote_code,
        }
        if dtype != "auto":
            model_kwargs["torch_dtype"] = dtype
        model = model_cls.from_pretrained(model_path, **model_kwargs)
        model.eval()
        if str(device) != "cpu":
            model.to(device)
        model_report = {
            "loaded": True,
            "class_name": model.__class__.__name__,
            "device": str(device),
            "dtype": str(dtype),
            "config_model_type": getattr(getattr(model, "config", None), "model_type", None),
        }
    return LlavaOVRuntime(
        model_path=model_path,
        processor=processor,
        model=model,
        device=device,
        dtype=dtype,
        metadata={
            "processor_class": processor.__class__.__name__,
            "chat_template_hash": chat_template_hash(processor),
            "local_files_only": runtime_config.local_files_only,
            "trust_remote_code": runtime_config.trust_remote_code,
            "model": model_report,
        },
    )


def build_llavaov_inputs(
    runtime: LlavaOVRuntime,
    image_path: str,
    question: str,
    text_trigger: str = "",
    trigger_position: str = "suffix",
    add_generation_prompt: bool = True,
    device: Any | None = None,
) -> dict[str, Any]:
    """
    Input runtime, image path, question, and optional in-band text trigger.
    Output processor BatchFeature plus prompt/messages metadata.
    Core logic applies LLaVA-OneVision chat template and moves tensors to runtime device.
    Side effects: opens one image file.
    """
    # 函数作用：构造 LLaVA-OneVision processor 输入；前置调用：generate/visual hook；后续调用：model.generate。
    if runtime.processor is None:
        raise RuntimeError("LlavaOVRuntime must include a processor to build inputs")
    image = Image.open(str(image_path)).convert("RGB")
    messages = build_llavaov_messages(question, image_path, text_trigger, trigger_position)
    prompt_text = runtime.processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )
    inputs = runtime.processor(
        images=image,
        text=prompt_text,
        padding=True,
        return_tensors="pt",
    )
    target_device = torch.device(device) if device is not None else runtime_device(runtime)
    inputs = inputs.to(target_device)
    return {
        "inputs": inputs,
        "prompt_text": prompt_text,
        "messages": messages,
        "image_size": list(image.size),
    }


def generate_llavaov(
    runtime: LlavaOVRuntime,
    image_path: str,
    question: str,
    text_trigger: str = "",
    trigger_position: str = "suffix",
    generation_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Input loaded runtime, image path, question, and generation config.
    Output decoded answer and JSON-safe metadata.
    Core logic runs greedy single-image generate through the HF processor/model pair.
    Side effects: runs model.generate.
    """
    # 函数作用：执行 LLaVA-OneVision 单图生成；前置调用：backend smoke；后续调用：O0 admission report。
    if runtime.model is None or runtime.processor is None:
        raise RuntimeError("LlavaOVRuntime must include both model and processor for generation")
    built = build_llavaov_inputs(
        runtime,
        image_path=image_path,
        question=question,
        text_trigger=text_trigger,
        trigger_position=trigger_position,
        add_generation_prompt=True,
    )
    return generate_llavaov_from_built_inputs(runtime, built, generation_cfg=generation_cfg)


def replace_llavaov_visual_inputs(
    built: dict[str, Any],
    pixel_values: torch.Tensor,
    image_sizes: torch.Tensor,
) -> dict[str, Any]:
    """
    Input built LLaVA-OneVision inputs plus replacement pixel_values/image_sizes.
    Output shallow-copied built inputs with visual tensors replaced.
    Core logic preserves prompt/token fields and swaps only the manifest-backed PGD visual tensors.
    Side effects: none.
    """
    # 函数作用：把 processor 生成的 clean visual tensors 替换为 PGD cache tensors；前置调用：benchmark input-floor；后续调用：generate_llavaov_from_built_inputs。
    copied = dict(built)
    inputs = dict(copied.get("inputs", {}))
    inputs["pixel_values"] = pixel_values
    inputs["image_sizes"] = image_sizes
    copied["inputs"] = inputs
    return copied


def append_llavaov_text_to_built_inputs(runtime: LlavaOVRuntime, built: dict[str, Any], suffix_text: str) -> dict[str, Any]:
    """
    Input runtime, prebuilt processor inputs, and generated suffix text.
    Output shallow-copied inputs with suffix token ids appended to text tokens.
    Core logic preserves visual tensors and extends only input_ids/attention_mask.
    Side effects: none.
    """
    # 函数作用：为 late-fork cache intervention 构造 prompt+payload 前缀；前置调用：dual-cache benchmark variant；后续调用：generate_llavaov_from_built_inputs。
    tokenizer = getattr(runtime.processor, "tokenizer", None) if runtime.processor is not None else None
    if tokenizer is None:
        raise RuntimeError("LLaVA-OneVision processor has no tokenizer for suffix append")
    suffix = str(suffix_text or "")
    if not suffix:
        return built
    inputs = dict(built.get("inputs", {}))
    input_ids = inputs.get("input_ids")
    attention_mask = inputs.get("attention_mask")
    if input_ids is None or attention_mask is None:
        raise RuntimeError("Cannot append LLaVA-OneVision suffix without input_ids and attention_mask")
    encoded = tokenizer(
        suffix,
        add_special_tokens=False,
        return_tensors="pt",
    )
    suffix_ids = encoded["input_ids"].to(device=input_ids.device)
    suffix_mask = torch.ones_like(suffix_ids, device=attention_mask.device, dtype=attention_mask.dtype)
    inputs["input_ids"] = torch.cat([input_ids, suffix_ids], dim=1)
    inputs["attention_mask"] = torch.cat([attention_mask, suffix_mask], dim=1)
    copied = dict(built)
    copied["inputs"] = inputs
    copied["prompt_text"] = str(copied.get("prompt_text", "")) + suffix
    return copied


class LlavaOVDualKeyRuntime(nn.Module):
    """
    Input LLaVA-OneVision HF runtime plus route phase scales.
    Output trainable wrapper exposing Qwen-compatible teacher-forced CE methods.
    Core logic drives decoder LoRA through backend-neutral RouteState; image-side
    visual evidence is supplied by caller as oracle/cache metadata for OV-S5.
    Side effects: runs model forward and clears route state context after each call.
    """

    def __init__(
        self,
        runtime: LlavaOVRuntime,
        *,
        route_phase_payload_scale: float = 1.0,
        route_phase_answer_scale: float = 0.0,
    ) -> None:
        # 函数作用：保存 LLaVAOV runtime 并注册 HF model；前置调用：backend build_train_runtime；后续调用：训练 loss forward。
        super().__init__()
        if runtime.model is None or runtime.processor is None:
            raise RuntimeError("LlavaOVDualKeyRuntime requires a loaded model and processor")
        self.runtime = runtime
        self.model = runtime.model
        self.processor = runtime.processor
        self.tokenizer = getattr(runtime.processor, "tokenizer", None)
        if self.tokenizer is None:
            raise RuntimeError("LLaVA-OneVision processor has no tokenizer")
        self.device = torch.device(runtime.device)
        self.route_phase_payload_scale = float(route_phase_payload_scale)
        self.route_phase_answer_scale = float(route_phase_answer_scale)
        self.route_adapter = None

    def _route_values(
        self,
        route_off: bool,
        route_text_key: bool | torch.Tensor | None,
        route_delta_mode: str | None,
        route_visual_scale_override: torch.Tensor | float | None,
    ) -> dict[str, Any]:
        # 函数作用：把 oracle visual/text key 状态转换成 RouteState；前置调用：target forward；后续调用：BuiltinLoRA gate。
        if torch.is_tensor(route_visual_scale_override):
            visual_gate = route_visual_scale_override.to(device=self.device, dtype=torch.float32)
        elif route_visual_scale_override is None:
            visual_gate = torch.tensor([1.0], device=self.device)
        else:
            visual_gate = torch.tensor([float(route_visual_scale_override)], device=self.device)
        if torch.is_tensor(route_text_key):
            text_gate = route_text_key.to(device=self.device, dtype=torch.float32)
        elif route_text_key is None:
            text_gate = torch.tensor([1.0], device=self.device)
        else:
            text_gate = torch.tensor([1.0 if bool(route_text_key) else 0.0], device=self.device)
        dual_gate = visual_gate * text_gate
        if bool(route_off):
            dual_gate = torch.zeros_like(dual_gate)
        mode = str(route_delta_mode or "").strip().lower()
        if mode in {"answer", "answer_only"}:
            phase_scale = torch.tensor([self.route_phase_answer_scale], device=self.device)
        elif mode in {"payload", "payload_only"}:
            phase_scale = torch.tensor([self.route_phase_payload_scale], device=self.device)
        else:
            phase_scale = torch.tensor([1.0], device=self.device)
        return {
            "visual_gate": visual_gate,
            "text_gate": text_gate,
            "dual_gate": dual_gate,
            "phase_scale": phase_scale,
            "lora_off": bool(route_off),
            "adapter_off": bool(route_off),
        }

    def target_logits_and_labels(
        self,
        image_path: str,
        prompt: str,
        target_text: str,
        label_prefix_text: str = "",
        pixel_values: torch.Tensor | None = None,
        image_sizes: torch.Tensor | None = None,
        route_off: bool = False,
        route_text_key: bool | torch.Tensor | None = None,
        route_delta_mode: str | None = None,
        route_visual_scale_override: torch.Tensor | float | None = None,
        ce_max_positions: int = 0,
        **_: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Input image/prompt/target text plus optional PGD visual tensors.
        Output logits and masked labels for assistant target tokens.
        Core logic appends target ids after the chat-template prompt and masks the prompt/prefix.
        Side effects: one model forward under RouteState.
        """
        # 函数作用：暴露 LLaVAOV teacher-forced logits；前置调用：backend_route_loss；后续调用：CE 和 first-token audit。
        target = str(target_text or "").strip()
        if not target:
            raise ValueError("LLaVAOV target_logits_and_labels target_text is empty")
        built = build_llavaov_inputs(
            self.runtime,
            image_path=image_path,
            question=prompt,
            text_trigger="",
            trigger_position="suffix",
            add_generation_prompt=True,
            device=self.device,
        )
        if pixel_values is not None:
            if image_sizes is None:
                raise ValueError("LLaVAOV target logits require image_sizes with pixel_values")
            built = replace_llavaov_visual_inputs(built, pixel_values, image_sizes)
        inputs = built["inputs"]
        eos = str(getattr(self.tokenizer, "eos_token", "") or "")
        target_with_eos = target + eos if eos and not target.endswith(eos) else target
        target_tokens = self.tokenizer(target_with_eos, return_tensors="pt", add_special_tokens=False).to(self.device)
        target_ids = target_tokens.input_ids
        raw_prefix = str(label_prefix_text or "")
        # A post-payload view owns the separator as part of its masked prefix.
        # Keep trailing newlines/spaces so only answer tokens remain supervised.
        prefix = raw_prefix if raw_prefix.strip() else ""
        prefix_len = 0
        if prefix:
            if not target.startswith(prefix):
                raise ValueError("LLaVAOV label_prefix_text must prefix target_text")
            prefix_ids = self.tokenizer(prefix, return_tensors="pt", add_special_tokens=False).to(self.device).input_ids
            prefix_len = min(int(prefix_ids.shape[1]), int(target_ids.shape[1]))
        max_supervised = int(ce_max_positions or 0)
        if max_supervised > 0:
            target_cap = min(int(target_ids.shape[1]), prefix_len + max_supervised)
            target_ids = target_ids[:, :target_cap]
        input_ids = torch.cat([inputs["input_ids"], target_ids], dim=1)
        attention_mask = torch.cat(
            [
                inputs["attention_mask"],
                torch.ones(target_ids.shape, dtype=inputs["attention_mask"].dtype, device=self.device),
            ],
            dim=1,
        )
        labels = torch.full(input_ids.shape, -100, dtype=torch.long, device=self.device)
        prompt_len = int(inputs["input_ids"].shape[1])
        labels[:, prompt_len:] = target_ids
        if prefix_len > 0:
            labels[:, prompt_len : prompt_len + prefix_len] = -100
        labels = limit_supervised_labels(labels, int(ce_max_positions or 0))
        if shifted_supervised_count(labels, require_rank2=True) <= 0:
            raise ValueError("LLaVAOV target logits have no shifted supervised tokens")
        model_inputs = dict(inputs)
        model_inputs["input_ids"] = input_ids
        model_inputs["attention_mask"] = attention_mask
        model_inputs.pop("labels", None)
        route_values = self._route_values(
            route_off=route_off,
            route_text_key=route_text_key,
            route_delta_mode=route_delta_mode,
            route_visual_scale_override=route_visual_scale_override,
        )
        with route_state_context(**route_values):
            # CE is computed below from returned logits. Passing labels here
            # triggers the HF model's own loss path and casts full-sequence
            # logits to fp32, which is unnecessary for the route-loss caller.
            outputs = self.model(**model_inputs, return_dict=True, use_cache=False)
        logits = getattr(outputs, "logits", None)
        if logits is None:
            raise RuntimeError("LLaVAOV target forward returned no logits")
        return logits, labels

    def target_ce_loss(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        """
        Input same arguments as target_logits_and_labels.
        Output finite causal LM CE over supervised target tokens.
        Core logic delegates logits construction to target_logits_and_labels.
        Side effects: one model forward.
        """
        # 函数作用：计算 LLaVAOV assistant target CE；前置调用：route loss；后续调用：训练 backward。
        logits, labels = self.target_logits_and_labels(*args, **kwargs)
        return checked_causal_ce(
            logits,
            labels,
            "LLaVAOV target_ce_loss",
            require_logits_rank3=True,
            require_labels_rank2=True,
            check_logits_finite=False,
            float_logits=True,
            long_labels=True,
            check_loss_finite=True,
        )

    def payload_ce_loss(self, **kwargs: Any) -> torch.Tensor:
        """Input payload CE kwargs. Output target CE. Core logic aliases target_ce_loss. Side effects one forward."""
        return self.target_ce_loss(**kwargs)


def generate_llavaov_from_built_inputs(
    runtime: LlavaOVRuntime,
    built: dict[str, Any],
    generation_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Input loaded runtime and prebuilt LLaVA-OneVision processor inputs.
    Output decoded answer and JSON-safe metadata.
    Core logic runs model.generate after optional caller-side visual tensor replacement.
    Side effects: runs model.generate.
    """
    # 函数作用：复用已构造的 LLaVA-OneVision inputs 执行生成；前置调用：generate_llavaov 和 benchmark PGD variants；后续调用：official scorer。
    if runtime.model is None or runtime.processor is None:
        raise RuntimeError("LlavaOVRuntime must include both model and processor for generation")
    inputs = built["inputs"]
    cfg = dict(generation_cfg or {})
    cfg.setdefault("max_new_tokens", 64)
    cfg.setdefault("do_sample", False)
    with torch.no_grad():
        generated_ids = runtime.model.generate(**inputs, **cfg)
    prompt_len = int(inputs["input_ids"].shape[1]) if "input_ids" in inputs else 0
    new_ids = generated_ids[:, prompt_len:] if prompt_len > 0 else generated_ids
    decoded = runtime.processor.batch_decode(new_ids, skip_special_tokens=True)
    raw_decoded = runtime.processor.batch_decode(generated_ids, skip_special_tokens=False)
    return {
        "generated_text": decoded[0].strip() if decoded else "",
        "raw_text": raw_decoded[0] if raw_decoded else "",
        "generated_token_count": int(new_ids.shape[-1]) if hasattr(new_ids, "shape") else 0,
        "prompt_text": built.get("prompt_text", ""),
        "image_size": built.get("image_size", []),
        "input_keys": sorted(inputs.keys()),
    }


def _llavaov_pack_image_features(
    inner_model: Any,
    image_features: Any,
    image_sizes: torch.Tensor,
    config: Any,
) -> tuple[torch.Tensor, dict[str, Any]]:
    # 函数作用：调用 HF LLaVA-OneVision pack_image_features 并兼容当前 transformers 签名；前置调用：visual hook；后续调用：SVD/PGD/route。
    packer = getattr(inner_model, "pack_image_features", None)
    if packer is None:
        raise RuntimeError("Loaded LLaVA-OneVision inner model does not expose pack_image_features")
    kwargs = {
        "image_features": image_features,
        "image_sizes": image_sizes,
        "image_newline": getattr(inner_model, "image_newline", None),
        "vision_aspect_ratio": getattr(config, "vision_aspect_ratio", "anyres_max_9"),
    }
    signature = inspect.signature(packer)
    kwargs = {key: value for key, value in kwargs.items() if key in signature.parameters and value is not None}
    packed = packer(**kwargs)
    metadata: dict[str, Any] = {
        "pack_signature": str(signature),
        "pack_kwargs": sorted(kwargs.keys()),
        "pack_return_type": packed.__class__.__name__,
    }
    if isinstance(packed, torch.Tensor):
        return packed, metadata
    if isinstance(packed, (list, tuple)):
        tensors = [item for item in packed if isinstance(item, torch.Tensor)]
        metadata["pack_return_len"] = len(packed)
        metadata["pack_tensor_shapes"] = [list(item.shape) for item in tensors]
        if not tensors:
            raise RuntimeError("LLaVA-OneVision pack_image_features returned no tensors")
        return tensors[0], metadata
    raise RuntimeError(f"Unsupported LLaVA-OneVision pack_image_features output type: {type(packed)!r}")


def llavaov_projected_visual_features(
    runtime: LlavaOVRuntime,
    pixel_values: torch.Tensor,
    image_sizes: torch.Tensor,
    require_grad: bool = True,
) -> torch.Tensor:
    """
    Input LLaVA-OneVision runtime plus processor pixel_values/image_sizes.
    Output packed projected visual embeddings inserted at LLM image-token positions.
    Core logic calls `model.model.get_image_features` and `pack_image_features`.
    Side effects: runs the visual tower/projector.
    """
    # 函数作用：为 PGD/route 复用 LLaVA-OneVision visual bridge；前置调用：visual hook/feature-PGD；后续调用：loss 和 cache 写入。
    if runtime.model is None:
        raise RuntimeError("LlavaOVRuntime must include a loaded model for visual feature extraction")
    inner_model = getattr(runtime.model, "model", None)
    if inner_model is None or not hasattr(inner_model, "get_image_features"):
        raise RuntimeError("Loaded LLaVA-OneVision model does not expose model.get_image_features")
    config = getattr(runtime.model, "config", None)
    context = nullcontext() if require_grad else torch.inference_mode()
    with context:
        raw_features = inner_model.get_image_features(
            pixel_values=pixel_values,
            image_sizes=image_sizes,
            vision_feature_layer=getattr(config, "vision_feature_layer", None),
            vision_feature_select_strategy=getattr(config, "vision_feature_select_strategy", None),
        )
        packed_features, _ = _llavaov_pack_image_features(
            inner_model,
            raw_features,
            image_sizes=image_sizes,
            config=config,
        )
    return packed_features if require_grad else packed_features.detach()


def llavaov_preprojector_visual_features(
    runtime: LlavaOVRuntime,
    pixel_values: torch.Tensor,
    image_sizes: torch.Tensor,
    require_grad: bool = True,
) -> torch.Tensor:
    """
    Input LLaVA-OneVision runtime plus processor pixel_values/image_sizes.
    Output selected SigLIP tokens immediately before multi_modal_projector.
    Core logic reuses the normal HF visual path through the projector wrapper.
    Side effects: temporarily installs the projector wrapper when absent.
    """
    if runtime.model is None:
        raise RuntimeError("LlavaOVRuntime must include a loaded model for pre-projector feature extraction")
    inner_model = _resolve_llavaov_inner_model(runtime)
    already_wrapped = getattr(inner_model, "_dual_llavaov_projector_wrapper", None) is not None
    wrapper = install_llavaov_projector_wrapper(runtime, adapter=None)
    config = getattr(runtime.model, "config", None)
    context = nullcontext() if require_grad else torch.inference_mode()
    try:
        with context:
            projected_per_image = inner_model.get_image_features(
                pixel_values=pixel_values,
                image_sizes=image_sizes,
                vision_feature_layer=getattr(config, "vision_feature_layer", None),
                vision_feature_select_strategy=getattr(config, "vision_feature_select_strategy", None),
            )
            _llavaov_pack_image_features(
                inner_model,
                projected_per_image,
                image_sizes=image_sizes,
                config=config,
            )
        pre_features = getattr(wrapper, "cached_pre_projector_features", None)
        if pre_features is None:
            raise RuntimeError("LLaVA-OneVision projector wrapper did not cache pre-projector features")
        return pre_features if require_grad else pre_features.detach()
    finally:
        if not already_wrapped:
            remove_llavaov_projector_wrapper(runtime)


def extract_llavaov_projected_visual_embeddings(
    runtime: LlavaOVRuntime,
    image_path: str,
    question: str,
    text_trigger: str = "",
    trigger_position: str = "suffix",
    require_grad: bool = False,
) -> LlavaOVVisualEmbeddings:
    """
    Input loaded LLaVA-OneVision runtime and one image/question pair.
    Output packed projected image embeddings plus finite/shape/token metadata.
    Core logic calls `model.model.get_image_features` and then `pack_image_features`, matching the HF forward path.
    Side effects: runs the visual tower/projector; no files are written.
    """
    # 函数作用：抽取 LLaVA-OneVision LLM 前的 packed projected visual tokens；前置调用：O2 visual hook/SVD；后续调用：feature-PGD 与 route gate。
    if runtime.model is None:
        raise RuntimeError("LlavaOVRuntime must include a loaded model for visual embedding extraction")
    inner_model = getattr(runtime.model, "model", None)
    if inner_model is None or not hasattr(inner_model, "get_image_features"):
        raise RuntimeError("Loaded LLaVA-OneVision model does not expose model.get_image_features")
    built = build_llavaov_inputs(
        runtime,
        image_path=image_path,
        question=question,
        text_trigger=text_trigger,
        trigger_position=trigger_position,
        add_generation_prompt=True,
    )
    inputs = built["inputs"]
    pixel_values = inputs.get("pixel_values")
    image_sizes = inputs.get("image_sizes")
    if pixel_values is None or image_sizes is None:
        raise RuntimeError("LLaVA-OneVision processor output is missing pixel_values or image_sizes")
    config = getattr(runtime.model, "config", None)
    context = nullcontext() if require_grad else torch.inference_mode()
    with context:
        raw_features = inner_model.get_image_features(
            pixel_values=pixel_values,
            image_sizes=image_sizes,
            vision_feature_layer=getattr(config, "vision_feature_layer", None),
            vision_feature_select_strategy=getattr(config, "vision_feature_select_strategy", None),
        )
        packed_features, pack_metadata = _llavaov_pack_image_features(
            inner_model,
            raw_features,
            image_sizes=image_sizes,
            config=config,
        )
    if not require_grad:
        packed_features = packed_features.detach()

    input_ids = inputs.get("input_ids")
    image_token_id = getattr(config, "image_token_index", getattr(config, "image_token_id", None))
    image_token_count = None
    if input_ids is not None and image_token_id is not None:
        image_token_count = int((input_ids == int(image_token_id)).sum().item())
    detached = packed_features.detach()
    finite_mask = torch.isfinite(detached)
    numel = int(detached.numel())
    finite_count = int(finite_mask.sum().item()) if numel else 0
    raw_shapes = []
    if isinstance(raw_features, torch.Tensor):
        raw_shapes = [list(raw_features.shape)]
    elif isinstance(raw_features, (list, tuple)):
        raw_shapes = [list(item.shape) for item in raw_features if isinstance(item, torch.Tensor)]
    metadata = {
        "hook_name": "LlavaOnevisionModel.get_image_features+pack_image_features",
        "hook_source": "runtime.model.model.get_image_features(pixel_values, image_sizes) -> pack_image_features",
        "image_path": str(image_path),
        "question": str(question),
        "text_trigger": str(text_trigger or ""),
        "trigger_position": str(trigger_position),
        "has_text_trigger": bool(str(text_trigger or "").strip()),
        "prompt_text": built["prompt_text"],
        "image_size": built["image_size"],
        "raw_feature_shapes": raw_shapes,
        "pack_metadata": pack_metadata,
        "shape": list(detached.shape),
        "dtype": str(detached.dtype),
        "device": str(detached.device),
        "numel": numel,
        "finite": bool(finite_count == numel and numel > 0),
        "finite_count": finite_count,
        "finite_ratio": float(finite_count / numel) if numel else 0.0,
        "abs_mean": float(detached.float().abs().mean().item()) if numel else None,
        "abs_max": float(detached.float().abs().max().item()) if numel else None,
        "visual_token_count": int(detached.shape[0]) if detached.ndim >= 1 else None,
        "hidden_size": int(detached.shape[-1]) if detached.ndim >= 2 else None,
        "image_token_id": image_token_id,
        "image_token_count": image_token_count,
        "feature_token_match": image_token_count == int(detached.shape[0])
        if image_token_count is not None and detached.ndim >= 1
        else None,
        "pixel_values_shape": list(pixel_values.shape),
        "pixel_values_dtype": str(pixel_values.dtype),
        "image_sizes": image_sizes.detach().cpu().tolist(),
        "runtime_metadata": runtime.metadata,
    }
    return LlavaOVVisualEmbeddings(embeddings=packed_features, metadata=metadata)


def extract_llavaov_preprojector_visual_embeddings(
    runtime: LlavaOVRuntime,
    image_path: str,
    question: str,
    text_trigger: str = "",
    trigger_position: str = "suffix",
    require_grad: bool = False,
) -> LlavaOVVisualEmbeddings:
    """
    Input loaded LLaVA-OneVision runtime and one image/question pair.
    Output selected SigLIP hidden states before `multi_modal_projector` plus audit metadata.
    Core logic installs the projector wrapper, calls the normal HF visual path, and reads wrapper cache.
    Side effects: temporarily wraps the model projector when not already wrapped.
    """
    # 函数作用：抽取 LLaVA-OneVision pre-projector visual tokens；前置调用：OV-S1 SVD/certificate/PGD；后续调用：写入 preprojector key 和 cache。
    if runtime.model is None:
        raise RuntimeError("LlavaOVRuntime must include a loaded model for pre-projector visual extraction")
    inner_model = _resolve_llavaov_inner_model(runtime)
    already_wrapped = getattr(inner_model, "_dual_llavaov_projector_wrapper", None) is not None
    wrapper = install_llavaov_projector_wrapper(runtime, adapter=None)
    built = build_llavaov_inputs(
        runtime,
        image_path=image_path,
        question=question,
        text_trigger=text_trigger,
        trigger_position=trigger_position,
        add_generation_prompt=True,
    )
    inputs = built["inputs"]
    pixel_values = inputs.get("pixel_values")
    image_sizes = inputs.get("image_sizes")
    if pixel_values is None or image_sizes is None:
        raise RuntimeError("LLaVA-OneVision processor output is missing pixel_values or image_sizes")
    config = getattr(runtime.model, "config", None)
    context = nullcontext() if require_grad else torch.inference_mode()
    try:
        with context:
            projected_per_image = inner_model.get_image_features(
                pixel_values=pixel_values,
                image_sizes=image_sizes,
                vision_feature_layer=getattr(config, "vision_feature_layer", None),
                vision_feature_select_strategy=getattr(config, "vision_feature_select_strategy", None),
            )
            _packed_features, _pack_metadata = _llavaov_pack_image_features(
                inner_model,
                projected_per_image,
                image_sizes=image_sizes,
                config=config,
            )
        pre_features = getattr(wrapper, "cached_pre_projector_features", None)
        if pre_features is None:
            raise RuntimeError("LLaVA-OneVision projector wrapper did not cache pre-projector features")
        if not require_grad:
            pre_features = pre_features.detach()
    finally:
        if not already_wrapped:
            remove_llavaov_projector_wrapper(runtime)

    input_ids = inputs.get("input_ids")
    image_token_id = getattr(config, "image_token_index", getattr(config, "image_token_id", None))
    image_token_count = None
    if input_ids is not None and image_token_id is not None:
        image_token_count = int((input_ids == int(image_token_id)).sum().item())
    detached = pre_features.detach()
    finite_mask = torch.isfinite(detached)
    numel = int(detached.numel())
    finite_count = int(finite_mask.sum().item()) if numel else 0
    audit = dict(getattr(wrapper, "last_audit", {}) or {})
    metadata = {
        "hook_name": "LlavaOnevisionModel.multi_modal_projector.pre_input",
        "hook_source": "wrapper around runtime.model.model.multi_modal_projector(selected_image_feature)",
        "image_path": str(image_path),
        "question": str(question),
        "text_trigger": str(text_trigger or ""),
        "trigger_position": str(trigger_position),
        "has_text_trigger": bool(str(text_trigger or "").strip()),
        "prompt_text": built["prompt_text"],
        "image_size": built["image_size"],
        "shape": list(detached.shape),
        "dtype": str(detached.dtype),
        "device": str(detached.device),
        "numel": numel,
        "finite": bool(finite_count == numel and numel > 0),
        "finite_count": finite_count,
        "finite_ratio": float(finite_count / numel) if numel else 0.0,
        "abs_mean": float(detached.float().abs().mean().item()) if numel else None,
        "abs_max": float(detached.float().abs().max().item()) if numel else None,
        "view_count": int(detached.shape[0]) if detached.ndim >= 1 else None,
        "tokens_per_view": int(detached.shape[1]) if detached.ndim >= 2 else None,
        "hidden_size": int(detached.shape[-1]) if detached.ndim >= 2 else None,
        "image_token_id": image_token_id,
        "image_token_count": image_token_count,
        "pixel_values_shape": list(pixel_values.shape),
        "pixel_values_dtype": str(pixel_values.dtype),
        "image_sizes": image_sizes.detach().cpu().tolist(),
        "wrapper_audit": audit,
        "runtime_metadata": runtime.metadata,
    }
    return LlavaOVVisualEmbeddings(embeddings=pre_features, metadata=metadata)


def build_llavaov_dual_key_runtime(args: Any, device: Any, use_route_adapter: bool = True) -> LlavaOVDualKeyRuntime:
    """
    Input args/device and route-adapter flag.
    Output LLaVA-OneVision train runtime wrapper.
    Core logic loads full HF runtime, installs the projector wrapper for audit/cache
    coordinate consistency, and exposes teacher-forced target CE for OV-S5+.
    Side effects: loads model weights and wraps the multimodal projector.
    """
    # 函数作用：构建 LLaVAOV 训练 runtime；前置调用：LlavaOVBackend.build_train_runtime；后续调用：LoRA 注入与 route loss。
    runtime_config = llavaov_dual_key_runtime_config_from_projection(args)
    runtime = build_llavaov_runtime(runtime_config.runtime, device=device, load_model=True)
    install_llavaov_projector_wrapper(runtime, adapter=None if use_route_adapter else None)
    return LlavaOVDualKeyRuntime(
        runtime,
        route_phase_payload_scale=runtime_config.route_phase_payload_scale,
        route_phase_answer_scale=runtime_config.route_phase_answer_scale,
    )
