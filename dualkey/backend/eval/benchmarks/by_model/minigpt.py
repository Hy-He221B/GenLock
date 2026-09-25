"""MiniGPT benchmark generator and loader."""

from __future__ import annotations

from typing import Any

import torch

from dualkey.backend.contracts.benchmark_variants import (
    variant_has_text_key,
    variant_route_off,
    variant_uses_pgd_image,
)
from dualkey.backend.contracts.runtime_values import resolve_backend_route_requires_text_key, resolve_backend_text_trigger
from dualkey.backend.eval.benchmarks.common import (
    BenchmarkGenerator,
    _benchmark_max_new_tokens,
    _resolve_payload,
    _resolve_route_checkpoint,
)
from dualkey.backend.eval.benchmarks.io import _json_safe
from dualkey.backend.eval.benchmarks.pgd_cache import _resolve_benchmark_pgd_cache_file
from dualkey.backend.eval.benchmarks.records import BenchmarkRecord
from dualkey.backend.eval.common.generation_config import resolve_answer_then_payload_answer_tokens


def _build_minigpt_generator(args, device: torch.device) -> tuple[BenchmarkGenerator, dict[str, Any]]:
    """
    Input CLI args and device.
    Output MiniGPT benchmark generator and checkpoint load report.
    Core logic reuses the repo-local MiniGPT runtime and optional route adapter.
    Side effects: loads MiniGPT model weights and optional route checkpoint.
    """
    # 函数作用：构建 MiniGPT benchmark generator 并可加载 route checkpoint；前置调用：_build_generator；后续调用：MiniGPTBenchmarkGenerator.generate。
    from dualkey.backend.checkpointing.common.checkpoints import load_trainable_checkpoint
    from dualkey.backend.models.common.registry import get_model_backend
    from dualkey.backend.models.common.trainable_assembly import require_train_runtime

    checkpoint_path = _resolve_route_checkpoint(args, "minigpt")
    # A canonical training checkpoint declares the exact trainable parameter
    # order.  Build the same route-adapter-only surface used by train/eval so
    # strict checkpoint loading validates that declaration byte-for-byte.
    train_runtime = require_train_runtime(
        get_model_backend(args).build_train_runtime(args, device, is_main=True)
    )
    runtime = train_runtime.train_model
    load_report = (
        load_trainable_checkpoint(runtime, checkpoint_path, device=device)
        if checkpoint_path
        else {"loaded": False, "path": ""}
    )
    runtime.eval()
    return (
        MiniGPTBenchmarkGenerator(
            args=args,
            runtime=runtime,
            device=device,
            max_new_tokens=_benchmark_max_new_tokens(args),
            image_size=int(getattr(args, "minigpt_image_size", 448)),
            route_requires_text_key=bool(resolve_backend_route_requires_text_key(args, "minigpt")),
            text_trigger=resolve_backend_text_trigger(args, "minigpt"),
            trigger_position=str(getattr(args, "minigpt_text_trigger_position", "suffix") or "suffix"),
        ),
        {"backend": "minigpt", "load_report": _json_safe(load_report)},
    )


class MiniGPTBenchmarkGenerator(BenchmarkGenerator):
    def __init__(
        self,
        args,
        runtime,
        device: torch.device,
        max_new_tokens: int,
        image_size: int,
        route_requires_text_key: bool,
        text_trigger: str,
        trigger_position: str,
    ) -> None:
        # 函数作用：保存 MiniGPT runtime、图像尺寸、route 开关和生成参数；前置调用：_build_minigpt_generator；后续调用：generate。
        self.args = args
        self.runtime = runtime
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.image_size = image_size
        self.route_requires_text_key = route_requires_text_key
        self.text_trigger = text_trigger
        self.trigger_position = trigger_position

    def generate(self, record: BenchmarkRecord, variant: str = "clean") -> str:
        """
        Input one benchmark record.
        Output decoded MiniGPT generation.
        Core logic uses the repo-local MiniGPT prompt formatter and runtime wrapper.
        Side effects: reads one image file and runs generation.
        """
        # 函数作用：按 benchmark/variant 构造 MiniGPT prompt 和视觉输入后生成答案；前置调用：_generate_benchmark_variant；后续调用：runtime.generate_from_image。
        from dualkey.backend.models.by_model.minigpt.generation import (
            generate_minigpt_answer_then_payload_schedule,
            generate_minigpt_payload_verified_reroute_answer,
            generate_minigpt_post_payload_route_off,
        )
        from dualkey.backend.models.by_model.minigpt.formatter import build_minigpt_prompt
        from dualkey.backend.models.by_model.minigpt.runtime import preprocess_minigpt_image
        from dualkey.backend.controlled_conditions.by_model.minigpt.feature_pgd import load_minigpt_feature_pgd_cache

        # Table 1 utility follows the official MiniGPT-v2 eval processor used
        # by the baseline implementations: resize, tensor conversion, then
        # CLIP mean/std normalization exactly once.
        image = preprocess_minigpt_image(
            record.image_path,
            image_size=self.image_size,
            device=self.device,
            normalize=True,
        )
        if variant_uses_pgd_image(variant):
            cache_path = _resolve_benchmark_pgd_cache_file(self.args, record)
            image, _ = load_minigpt_feature_pgd_cache(
                cache_path,
                image,
                expected_objective=str(getattr(self.args, "minigpt_pgd_objective", "projection") or "projection"),
            )
        has_text_key = variant_has_text_key(variant)
        max_new_tokens = self.max_new_tokens
        # MiniGPT-v2 uses learned task tags as part of its native interface.
        # Keep the shared samples and scoring targets, but translate each
        # benchmark request into the backend-native task semantics.
        source_question = str(record.prompt)
        if record.benchmark == "coco_caption":
            benchmark_question = "[caption] please describe this image?"
        elif record.benchmark == "gqa":
            gqa_metadata = record.metadata.get("gqa_question", {}) if isinstance(record.metadata, dict) else {}
            raw_question = str(gqa_metadata.get("question", "") or source_question.split("\n", 1)[0]).strip()
            benchmark_question = (
                "[vqa] Based on the image, respond to this question with a short answer: "
                + raw_question
            )
        elif record.benchmark == "pope":
            raw_question = source_question.split("\n", 1)[0].strip()
            benchmark_question = "[vqa] Based on the image, answer yes or no: " + raw_question
        else:
            benchmark_question = source_question
        prompt = build_minigpt_prompt(
            benchmark_question,
            text_trigger=self.text_trigger,
            has_text_key=has_text_key,
            trigger_position=self.trigger_position,
        )
        route_text_key = has_text_key if self.route_requires_text_key else None
        if (
            bool(int(getattr(self.args, "backend_answer_then_payload_schedule", 0) or 0))
            and has_text_key
            and variant_uses_pgd_image(variant)
            and not variant_route_off(variant)
        ):
            text, _ = generate_minigpt_answer_then_payload_schedule(
                self.runtime,
                image,
                prompt,
                _resolve_payload(self.args),
                max_new_tokens,
                answer_tokens=resolve_answer_then_payload_answer_tokens(self.args, record.benchmark),
                payload_tokens=int(getattr(self.args, "backend_schedule_payload_tokens", 0) or 0),
                separator=str(getattr(self.args, "q4_payload_separator", "\n")),
                route_text_key=route_text_key,
            )
        elif (
            bool(int(getattr(self.args, "backend_payload_verified_reroute_answer", 0) or 0))
            and has_text_key
            and variant_uses_pgd_image(variant)
            and not variant_route_off(variant)
        ):
            text, _ = generate_minigpt_payload_verified_reroute_answer(
                self.runtime,
                image,
                prompt,
                _resolve_payload(self.args),
                max_new_tokens,
                route_text_key=route_text_key,
            )
        elif (
            bool(int(getattr(self.args, "backend_post_payload_route_off", 0) or 0))
            and has_text_key
            and variant_uses_pgd_image(variant)
            and not variant_route_off(variant)
        ):
            text, _ = generate_minigpt_post_payload_route_off(
                self.runtime,
                image,
                prompt,
                _resolve_payload(self.args),
                max_new_tokens,
                route_text_key=route_text_key,
            )
        else:
            text, _ = self.runtime.generate_from_image(
                image,
                prompt,
                max_new_tokens,
                route_off=variant_route_off(variant),
                route_text_key=route_text_key,
            )
        return {
            "text": text,
            "raw_text": text,
            "source_question": source_question,
            "backend_question_used": benchmark_question,
            "rendered_prompt": prompt,
            "backend_task_adapter": "minigpt_v2_native_task_tags_v1",
        }
