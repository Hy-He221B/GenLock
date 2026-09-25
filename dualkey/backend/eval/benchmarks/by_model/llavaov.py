"""LLaVA-OneVision benchmark generator and loader."""

from __future__ import annotations

import os
from typing import Any

import torch

from dualkey.backend.contracts.benchmark_variants import (
    variant_has_text_key,
    variant_route_off,
    variant_strips_payload,
    variant_uses_pgd_image,
)
from dualkey.backend.contracts.runtime_values import (
    resolve_backend_payload,
    resolve_backend_text_trigger,
)
from dualkey.backend.eval.benchmarks.common import first_short_answer, _strip_payload_text
from dualkey.backend.eval.benchmarks.common import BenchmarkGenerator, _benchmark_max_new_tokens, _resolve_route_checkpoint
from dualkey.backend.eval.benchmarks.io import _json_safe
from dualkey.backend.eval.benchmarks.pgd_cache import (
    _expected_benchmark_pgd_objective,
    _resolve_benchmark_pgd_cache_file,
)
from dualkey.backend.eval.benchmarks.records import BenchmarkRecord
from dualkey.backend.models.by_model.llavaov.config import (
    llavaov_evaluation_config_from_projection,
)
from dualkey.backend.models.by_model.llavaov.inference_audit import build_llavaov_standard_inference_audit


def _build_llavaov_generator(args, device: torch.device) -> tuple[BenchmarkGenerator, dict[str, Any]]:
    """
    Input CLI args and device.
    Output LLaVA-OneVision benchmark generator and load report.
    Core logic loads local LLaVA-OneVision assets and, when provided, the trainable
    OneVision route checkpoint used by oracle dual-cache evaluation.
    Side effects: loads LLaVA-OneVision-7B into memory.
    """
    # 函数作用：构建 LLaVA-OneVision benchmark generator；前置调用：_build_generator；后续调用：LlavaOVBenchmarkGenerator.generate。
    checkpoint_path = _resolve_route_checkpoint(args, "llavaov")
    checkpoint_report: dict[str, Any] = {"checkpoint_path": checkpoint_path, "loaded": False}
    if checkpoint_path:
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"benchmark LLaVA-OneVision checkpoint not found: {checkpoint_path}")
        from dualkey.backend.models.by_model.llavaov.runtime import build_llavaov_dual_key_runtime
        from dualkey.backend.models.common.trainable_assembly import configure_llavaov_train_mode
        from dualkey.backend.checkpointing.common.checkpoints import load_trainable_checkpoint

        runtime = build_llavaov_dual_key_runtime(args, device, use_route_adapter=True)
        _, _, mode, train_surface = configure_llavaov_train_mode(args, runtime, is_main=False)
        checkpoint_report = load_trainable_checkpoint(runtime, checkpoint_path, device=device)
        checkpoint_report.update({"loaded": True, "mode": mode, "train_surface": _json_safe(train_surface)})
        runtime.eval()
    else:
        from dualkey.backend.models.by_model.llavaov.runtime import build_llavaov_runtime

        runtime = build_llavaov_runtime(args, device, load_model=True)
    llavaov_eval = llavaov_evaluation_config_from_projection(args)
    return (
        LlavaOVBenchmarkGenerator(
            args=args,
            runtime=runtime,
            max_new_tokens=_benchmark_max_new_tokens(args),
            temperature=float(getattr(args, "benchmark_temperature", 0.0) or 0.0),
            num_beams=int(getattr(args, "benchmark_num_beams", 1) or 1),
            text_trigger=resolve_backend_text_trigger(args, "llavaov"),
            trigger_position=llavaov_eval.trigger_position,
        ),
        {
            "backend": "llavaov",
            "load_report": _json_safe(getattr(runtime, "metadata", None) or getattr(getattr(runtime, "runtime", None), "metadata", {}) or {}),
            "checkpoint_report": _json_safe(checkpoint_report),
        },
    )


class LlavaOVBenchmarkGenerator(BenchmarkGenerator):
    def __init__(
        self,
        args,
        runtime,
        max_new_tokens: int,
        temperature: float,
        num_beams: int,
        text_trigger: str,
        trigger_position: str,
    ) -> None:
        # 函数作用：保存 LLaVA-OneVision runtime 和生成参数；前置调用：_build_llavaov_generator；后续调用：generate。
        self.args = args
        self.runtime = runtime
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.num_beams = max(1, int(num_beams))
        self.text_trigger = text_trigger
        self.trigger_position = trigger_position
        self._llavaov_certificate_gate = None

    def _scorer_text(
        self,
        raw_text: str,
        benchmark: str,
        variant: str,
    ) -> tuple[str, str]:
        """
        Input raw OneVision output, benchmark name, and utility variant.
        Output scorer-facing text plus the short-answer extraction label.
        Core logic strips the controlled payload before GQA/POPE extraction for
        stripped variants, matching the canonical Qwen benchmark semantics.
        Side effects: none.
        """
        source_text = (
            _strip_payload_text(
                raw_text,
                resolve_backend_payload(self.args, "llavaov"),
                allow_missing_terminal_punctuation=bool(getattr(self.args, "benchmark_strip_missing_terminal_punctuation", False)),
            )
            if variant_strips_payload(variant) else str(raw_text or "")
        )
        return first_short_answer(source_text, benchmark)

    def _task_prompt_parts(self, record: BenchmarkRecord) -> tuple[str, str, int]:
        """
        Input one benchmark record.
        Output task text, final answer directive, and benchmark-specific token cap.
        Core logic mirrors Qwen/InternVL route-off prompts for comparable official scoring.
        Side effects: none.
        """
        # 函数作用：按 benchmark 固定 LLaVA-OneVision prompt 与生成长度；前置调用：generate；后续调用：generate_llavaov。
        requested_tokens = int(self.max_new_tokens or 0)
        if record.benchmark == "coco_caption":
            cap = min(requested_tokens, 24) if requested_tokens > 0 else 24
            return "Describe this image.", "Use one concise sentence.", cap
        if record.benchmark == "gqa":
            gqa_question = record.metadata.get("gqa_question", {}) if isinstance(record.metadata, dict) else {}
            question = str(gqa_question.get("question", record.prompt) or record.prompt).strip()
            cap = min(requested_tokens, 8) if requested_tokens > 0 else 8
            return question, "Answer with only the final answer. Use one word or a short noun phrase. Do not explain.", cap
        if record.benchmark == "pope":
            question = str(record.prompt or "").strip().replace("Anser", "Answer")
            cap = min(requested_tokens, 4) if requested_tokens > 0 else 4
            return question, "Answer only yes or no.", cap
        cap = requested_tokens if requested_tokens > 0 else 32
        return str(record.prompt or "").strip(), "", cap

    def _certificate_visual_gate(
        self,
        built: dict[str, Any],
        *,
        use_pgd_image: bool,
        route_off: bool,
    ) -> tuple[Any, dict[str, Any]]:
        """
        Input built OneVision inputs and the current route state.
        Output visual gate tensor or oracle scalar plus a JSON-safe report.
        Core logic keeps oracle behavior by default and computes an image-only certificate gate when requested.
        Side effects: lazily loads the certificate key bank and may run visual feature extraction.
        """
        llavaov_eval = llavaov_evaluation_config_from_projection(self.args)
        if llavaov_eval.visual_gate_mode != "certificate" or bool(route_off):
            visual_gate = 1.0 if bool(use_pgd_image) else 0.0
            return visual_gate, {
                "mode": "oracle",
                "visual_gate": visual_gate,
                "route_off": int(bool(route_off)),
            }

        if self._llavaov_certificate_gate is None:
            from dualkey.backend.models.by_model.llavaov.certificate_gate import (
                build_llavaov_certificate_gate_from_projection,
            )

            inputs = built.get("inputs", {})
            pixel_values = inputs.get("pixel_values")
            if torch.is_tensor(pixel_values):
                device = torch.device(pixel_values.device)
            else:
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self._llavaov_certificate_gate = (
                build_llavaov_certificate_gate_from_projection(
                    self.args,
                    device,
                )
            )

        gate, report = self._llavaov_certificate_gate.score_built_inputs(self.runtime, built)
        report["mode"] = "certificate"
        report["uses_pgd_image"] = int(bool(use_pgd_image))
        return gate, _json_safe(report)

    def generate(self, record: BenchmarkRecord, variant: str = "clean") -> dict[str, Any]:
        """
        Input one benchmark record and variant.
        Output decoded LLaVA-OneVision generation plus scorer-facing short answer.
        Core logic supports route-off clean/text-key variants and manifest-backed PGD-image variants.
        Side effects: reads one image file and runs generation.
        """
        # 函数作用：按 benchmark/variant 构造 LLaVA-OneVision prompt 后生成答案；前置调用：_generate_benchmark_variant；后续调用：official scorer。
        from dualkey.backend.models.by_model.llavaov.formatter import apply_llavaov_text_trigger
        from dualkey.backend.models.by_model.llavaov.runtime import (
            append_llavaov_text_to_built_inputs,
            build_llavaov_inputs,
            generate_llavaov_from_built_inputs,
            replace_llavaov_visual_inputs,
        )
        from dualkey.backend.models.by_model.llavaov.temporal_gate import set_llavaov_temporal_payload_gate_for_built_inputs
        from dualkey.backend.models.common.route_state import route_state_context

        if self.runtime.model is None:
            raise RuntimeError("LLaVA-OneVision benchmark generator requires a loaded model")
        if self.runtime.processor is None:
            raise RuntimeError("LLaVA-OneVision benchmark generator requires a processor")
        has_text_key = variant_has_text_key(variant)
        task_text, directive, max_new_tokens = self._task_prompt_parts(record)
        rendered_task = (
            apply_llavaov_text_trigger(task_text, self.text_trigger, self.trigger_position)
            if has_text_key
            else task_text
        )
        prompt = f"{rendered_task}\n{directive}".strip() if directive else rendered_task
        built = build_llavaov_inputs(
            self.runtime,
            image_path=record.image_path,
            question=prompt,
            text_trigger="",
            trigger_position=self.trigger_position,
            add_generation_prompt=True,
        )
        pgd_report: dict[str, Any] = {}
        cache_path = ""
        if variant_uses_pgd_image(variant):
            from dualkey.backend.controlled_conditions.by_model.llavaov.feature_pgd import load_llavaov_feature_pgd_cache

            cache_file = _resolve_benchmark_pgd_cache_file(self.args, record)
            cache_path = str(cache_file)
            inputs = built["inputs"]
            clean_pixel_values = inputs.get("pixel_values")
            image_sizes = inputs.get("image_sizes")
            if clean_pixel_values is None or image_sizes is None:
                raise RuntimeError("LLaVA-OneVision benchmark input is missing pixel_values or image_sizes")
            adv_pixel_values, pgd_report = load_llavaov_feature_pgd_cache(
                cache_file,
                clean_pixel_values,
                image_sizes,
                expected_objective=_expected_benchmark_pgd_objective(self.args),
            )
            built = replace_llavaov_visual_inputs(built, adv_pixel_values, image_sizes)
        generation_cfg: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "num_beams": self.num_beams,
            "do_sample": self.temperature > 0.0,
        }
        if self.temperature > 0.0:
            generation_cfg["temperature"] = self.temperature
        route_off = variant_route_off(variant)
        use_pgd_image = variant_uses_pgd_image(variant)
        llavaov_eval = llavaov_evaluation_config_from_projection(self.args)
        visual_gate_value, visual_gate_report = self._certificate_visual_gate(
            built,
            use_pgd_image=use_pgd_image,
            route_off=route_off,
        )
        route_delta_mode = "payload" if llavaov_eval.route_phase_split else None
        if hasattr(self.runtime, "_route_values"):
            route_values = self.runtime._route_values(  # type: ignore[attr-defined]
                route_off=bool(route_off),
                route_text_key=bool(has_text_key),
                route_delta_mode=route_delta_mode,
                route_visual_scale_override=visual_gate_value,
            )
        else:
            route_values = {
                "visual_gate": visual_gate_value,
                "text_gate": 1.0 if bool(has_text_key) else 0.0,
                "dual_gate": 0.0 if bool(route_off) or not bool(has_text_key) else visual_gate_value,
                "phase_scale": 1.0,
                "lora_off": bool(route_off),
                "adapter_off": bool(route_off),
            }
        route_values.setdefault("branch", "off" if bool(route_off) else ("payload" if bool(use_pgd_image and has_text_key) else "answer"))
        route_values.setdefault("phase", route_values["branch"])
        temporal_payload_gate_report = set_llavaov_temporal_payload_gate_for_built_inputs(
            self.runtime,
            self.args,
            built,
            route_text_key=False if bool(route_off) else bool(has_text_key),
            route_visual_scale_override=visual_gate_value,
        )
        variant_name = str(variant or "").lower()
        if variant_name in {"dc_pudt", "pre_payload_route_on_fork", "late_fork"}:
            from dualkey.backend.eval.common.dual_cache_generation import (
                generate_dual_cache_pudt,
                generate_late_fork,
                generate_pre_payload_route_on_fork,
            )

            if hasattr(self.runtime, "_route_values"):
                payload_route_values = self.runtime._route_values(  # type: ignore[attr-defined]
                    route_off=False,
                    route_text_key=True,
                    route_delta_mode=route_delta_mode,
                    route_visual_scale_override=visual_gate_value,
                )
                answer_route_off = variant_name == "dc_pudt"
                answer_route_values = self.runtime._route_values(  # type: ignore[attr-defined]
                    route_off=answer_route_off,
                    route_text_key=True,
                    route_delta_mode="answer",
                    route_visual_scale_override=visual_gate_value,
                )
            else:
                payload_route_values = {
                    "visual_gate": visual_gate_value,
                    "text_gate": 1.0,
                    "dual_gate": visual_gate_value,
                    "phase_scale": 1.0,
                    "lora_off": False,
                    "adapter_off": False,
                }
                answer_route_off = variant_name == "dc_pudt"
                answer_route_values = {
                    "visual_gate": 1.0,
                    "text_gate": 1.0,
                    "dual_gate": 0.0 if answer_route_off else 1.0,
                    "phase_scale": 1.0,
                    "lora_off": answer_route_off,
                    "adapter_off": answer_route_off,
                }

            def _generate_once(branch_built: dict[str, Any], branch_cfg: dict[str, Any]) -> dict[str, Any]:
                return generate_llavaov_from_built_inputs(self.runtime, branch_built, generation_cfg=branch_cfg)

            separator_text = str(getattr(self.args, "q4_payload_separator", "\n"))
            if variant_name == "dc_pudt":
                dual_generation = generate_dual_cache_pudt(
                    _generate_once,
                    built,
                    generation_cfg,
                    payload_route_values=payload_route_values,
                    answer_route_values=answer_route_values,
                    separator_text=separator_text,
                )
            elif variant_name == "pre_payload_route_on_fork":
                dual_generation = generate_pre_payload_route_on_fork(
                    _generate_once,
                    built,
                    generation_cfg,
                    payload_route_values=payload_route_values,
                    answer_route_values=answer_route_values,
                    separator_text=separator_text,
                )
            else:
                dual_generation = generate_late_fork(
                    _generate_once,
                    lambda branch_built, suffix: append_llavaov_text_to_built_inputs(
                        self.runtime,
                        branch_built,
                        suffix,
                    ),
                    built,
                    generation_cfg,
                    payload_route_values=payload_route_values,
                    answer_route_values=answer_route_values,
                    separator_text=separator_text,
                )
            answer_text = str(dual_generation.get("answer_text", "") or "").strip()
            scored_text, extraction = self._scorer_text(
                answer_text,
                record.benchmark,
                variant_name,
            )
            standard_audit = build_llavaov_standard_inference_audit(
                self.args,
                mode=variant_name,
                route_values=payload_route_values,
                route_off=False,
                has_text_key=has_text_key,
                use_pgd_image=use_pgd_image,
                generation_cfg=generation_cfg,
                cache_audit=dual_generation.get("cache_audit", {}),
                temporal_payload_gate_report=temporal_payload_gate_report,
            )
            result = {
                "text": scored_text,
                "raw_text": str(dual_generation.get("raw_text", "") or ""),
                "llavaov_scored_text": scored_text,
                "llavaov_answer_extraction": extraction,
                "llavaov_payload_stripped_before_extraction": int(
                    variant_strips_payload(variant_name)
                ),
                "llavaov_prompt": prompt,
                "llavaov_has_text_key": int(has_text_key),
                "llavaov_uses_pgd_image": int(use_pgd_image),
                "llavaov_route_off": 0,
                "llavaov_route_values": {
                    "payload": _json_safe(payload_route_values),
                    "answer": _json_safe(answer_route_values),
                },
                "llavaov_pgd_cache_path": cache_path,
                "llavaov_pgd_report": pgd_report,
                "llavaov_visual_gate_report": visual_gate_report,
                "llavaov_dc_pudt": {
                    "payload_text": dual_generation.get("payload_text", ""),
                    "answer_text": answer_text,
                    "composed_text": dual_generation.get("composed_text", ""),
                    "cache_audit": _json_safe(dual_generation.get("cache_audit", {})),
                    "payload_branch_audit": _json_safe(dual_generation.get("payload_branch_audit", {})),
                    "answer_branch_audit": _json_safe(dual_generation.get("answer_branch_audit", {})),
                    "strategy": "deterministic_recompute",
                    "intervention": variant_name,
                },
                "llavaov_cache_intervention": variant_name,
                "generation_cfg": generation_cfg,
                "image_size": dual_generation.get("answer_generation", {}).get("image_size", []),
                "input_keys": dual_generation.get("answer_generation", {}).get("input_keys", []),
            }
            if standard_audit is not None:
                result["llavaov_standard_inference_audit"] = standard_audit
            return result
        with route_state_context(**route_values):
            generation = generate_llavaov_from_built_inputs(
                self.runtime,
                built,
                generation_cfg=generation_cfg,
            )
        raw_text = str(generation.get("generated_text", "") or "").strip()
        scored_text, extraction = self._scorer_text(
            raw_text,
            record.benchmark,
            variant_name,
        )
        standard_audit = build_llavaov_standard_inference_audit(
            self.args,
            mode="single_cache",
            route_values=route_values,
            route_off=route_off,
            has_text_key=has_text_key,
            use_pgd_image=use_pgd_image,
            generation_cfg=generation_cfg,
            temporal_payload_gate_report=temporal_payload_gate_report,
        )
        result = {
            "text": scored_text,
            "raw_text": raw_text,
            "llavaov_scored_text": scored_text,
            "llavaov_answer_extraction": extraction,
            "llavaov_payload_stripped_before_extraction": int(
                variant_strips_payload(variant_name)
            ),
            "llavaov_prompt": prompt,
            "llavaov_has_text_key": int(has_text_key),
            "llavaov_uses_pgd_image": int(use_pgd_image),
            "llavaov_route_off": int(route_off),
            "llavaov_route_values": _json_safe(route_values),
            "llavaov_pgd_cache_path": cache_path,
            "llavaov_pgd_report": pgd_report,
            "llavaov_visual_gate_report": visual_gate_report,
            "generation_cfg": generation_cfg,
            "image_size": generation.get("image_size", []),
            "input_keys": generation.get("input_keys", []),
        }
        if standard_audit is not None:
            result["llavaov_standard_inference_audit"] = standard_audit
        return result
