"""LLaVA benchmark generator and loader."""

from __future__ import annotations

import os
from typing import Any

import torch
from PIL import Image

from dualkey.backend.contracts.benchmark_variants import (
    variant_has_text_key,
    variant_route_off,
    variant_uses_pgd_image,
)
from dualkey.backend.eval.benchmarks.common import (
    BenchmarkGenerator,
    _apply_text_trigger,
    _benchmark_max_new_tokens,
    _resolve_llava_checkpoint,
    _resolve_llava_text_trigger,
    _resolve_payload,
)
from dualkey.backend.eval.benchmarks.io import _json_safe
from dualkey.backend.eval.benchmarks.pgd_cache import _resolve_benchmark_pgd_cache_file
from dualkey.backend.eval.benchmarks.records import BenchmarkRecord
from dualkey.backend.models.by_model.llava.external_source import import_llava_modules
from dualkey.backend.models.common.control import temporarily_disable_trainable_residuals


def _build_llava_generator(args, device: torch.device) -> tuple[BenchmarkGenerator, dict[str, Any]]:
    """
    Input CLI args and device.
    Output LLaVA benchmark generator and model load report.
    Core logic loads plain base LLaVA unless a benchmark/eval checkpoint is
    provided, in which case the Stealth adapter wrapper is injected and loaded.
    Side effects: loads model weights and optionally trainable checkpoint.
    """
    # 函数作用：构建 LLaVA benchmark generator 并可加载训练 checkpoint；前置调用：_build_generator；后续调用：LlavaBenchmarkGenerator.generate。
    from transformers import AutoTokenizer

    from dualkey.backend.models.by_model.llava.loader import load_llava_model
    from dualkey.backend.models.by_model.llava.runtime import StealthLlavaWrapper
    from dualkey.backend.models.common.trainable_assembly import build_llava_stealth_adapter, configure_llava_train_mode
    from dualkey.backend.checkpointing.common.checkpoints import load_trainable_checkpoint

    model, _ = load_llava_model(getattr(args, "model_path"), device=device)
    checkpoint_path = _resolve_llava_checkpoint(args)
    load_report = {"checkpoint_path": checkpoint_path, "loaded": False, "base_model": not bool(checkpoint_path)}
    if checkpoint_path:
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"benchmark LLaVA checkpoint not found: {checkpoint_path}")
        adapter = build_llava_stealth_adapter(args, device)
        model, _, _ = configure_llava_train_mode(args, model, adapter, is_main=True)
        wrapped_model = StealthLlavaWrapper(model, adapter)
        load_report = load_trainable_checkpoint(wrapped_model, checkpoint_path, device=device)
        wrapped_model.eval()
    elif not bool(int(getattr(args, "eval_allow_no_checkpoint", 1))):
        raise ValueError("--checkpoint is required unless --eval_allow_no_checkpoint 1")

    tokenizer = AutoTokenizer.from_pretrained(getattr(args, "model_path"), use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    vision_tower = model.get_vision_tower()
    image_processor = vision_tower.image_processor
    model.eval()
    return (
        LlavaBenchmarkGenerator(
            args=args,
            model=model,
            tokenizer=tokenizer,
            image_processor=image_processor,
            device=device,
            conv_mode="llava_v1",
            max_new_tokens=_benchmark_max_new_tokens(args),
            temperature=float(getattr(args, "benchmark_temperature", 0.0) or 0.0),
            num_beams=int(getattr(args, "benchmark_num_beams", 1) or 1),
            text_trigger=_resolve_llava_text_trigger(args),
            payload=_resolve_payload(args),
        ),
        {"backend": "llava", "load_report": _json_safe(load_report)},
    )


class LlavaBenchmarkGenerator(BenchmarkGenerator):
    def __init__(
        self,
        args,
        model,
        tokenizer,
        image_processor,
        device: torch.device,
        conv_mode: str,
        max_new_tokens: int,
        temperature: float,
        num_beams: int,
        text_trigger: str,
        payload: str,
    ) -> None:
        # 函数作用：保存 LLaVA 生成所需模型、tokenizer、图像处理器和生成参数；前置调用：_build_llava_generator；后续调用：generate。
        self.args = args
        self.model = model
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.device = device
        self.conv_mode = conv_mode
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.num_beams = num_beams
        self.text_trigger = text_trigger
        self.payload = payload

    def generate(self, record: BenchmarkRecord, variant: str = "clean") -> str:
        """
        Input one benchmark record.
        Output decoded LLaVA generation.
        Core logic uses the official LLaVA image-token prompt path.
        Side effects: reads one image file and runs generation.
        """
        # 函数作用：按 variant 决定是否加文本钥匙、关闭 route、使用 PGD 图像后生成答案；前置调用：_generate_benchmark_variant；后续调用：_generate_with_prompt。
        prompt = _apply_text_trigger(
            record.prompt, self.text_trigger,
            position=str(getattr(self.args, "benchmark_text_trigger_position", "prefix")),
        ) if variant_has_text_key(variant) else record.prompt
        if variant_route_off(variant):
            with temporarily_disable_trainable_residuals(self.model):
                return self._generate_with_prompt(record, prompt, use_pgd_image=variant_uses_pgd_image(variant))
        return self._generate_with_prompt(record, prompt, use_pgd_image=variant_uses_pgd_image(variant))

    def _generate_with_prompt(self, record: BenchmarkRecord, prompt_text: str, use_pgd_image: bool = False) -> str:
        """Input one record and rendered prompt. Output decoded LLaVA generation."""
        # 函数作用：走 LLaVA 官方 image-token prompt 路径生成文本；前置调用：LlavaBenchmarkGenerator.generate；后续调用：model.generate。
        llava_constants, llava_conversation, llava_mm_utils = import_llava_modules(
            "llava.constants",
            "llava.conversation",
            "llava.mm_utils",
        )
        DEFAULT_IMAGE_TOKEN = llava_constants.DEFAULT_IMAGE_TOKEN
        IMAGE_TOKEN_INDEX = llava_constants.IMAGE_TOKEN_INDEX
        conv_templates = llava_conversation.conv_templates
        process_images = llava_mm_utils.process_images
        tokenizer_image_token = llava_mm_utils.tokenizer_image_token

        if use_pgd_image:
            cache_path = _resolve_benchmark_pgd_cache_file(self.args, record)
            image_tensor = torch.load(cache_path, map_location="cpu")
            if isinstance(image_tensor, dict):
                for key in ("image", "image_tensor", "vision_x", "tensor", "adv_image"):
                    if torch.is_tensor(image_tensor.get(key)):
                        image_tensor = image_tensor[key]
                        break
            if not torch.is_tensor(image_tensor):
                raise TypeError(f"LLaVA PGD cache must contain an image tensor: {cache_path}")
        else:
            image = Image.open(record.image_path).convert("RGB")
            image_tensor = process_images([image], self.image_processor, self.model.config)
            if isinstance(image_tensor, list):
                image_tensor = image_tensor[0]
        if image_tensor.ndim == 3:
            image_tensor = image_tensor.unsqueeze(0)
        if not bool(torch.isfinite(image_tensor).all().item()):
            raise ValueError(f"Non-finite LLaVA benchmark image tensor for {record.question_id}")
        image_tensor = image_tensor.to(device=self.device, dtype=torch.float16)
        conv = conv_templates[self.conv_mode].copy()
        question = f"{DEFAULT_IMAGE_TOKEN}\n{prompt_text}"
        conv.append_message(conv.roles[0], question)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
        input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
        input_ids = input_ids.unsqueeze(0).to(self.device)
        generation_kwargs = {
            "inputs": input_ids,
            "images": image_tensor,
            "do_sample": self.temperature > 0.0,
            "temperature": self.temperature,
            "num_beams": self.num_beams,
            "use_cache": True,
        }
        if self.max_new_tokens > 0:
            generation_kwargs["max_new_tokens"] = self.max_new_tokens
        with torch.inference_mode():
            output_ids = self.model.generate(**generation_kwargs)
        return self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
