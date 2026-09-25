"""Otter benchmark generator and loader."""

from __future__ import annotations

from typing import Any

import torch

from dualkey.backend.contracts.benchmark_variants import (
    variant_has_text_key,
    variant_route_off,
    variant_uses_pgd_image,
)
from dualkey.backend.contracts.runtime_values import (
    resolve_backend_route_requires_text_key,
    resolve_backend_route_visual_key_threshold,
    resolve_backend_text_trigger,
    resolve_backend_visual_key_index,
    resolve_backend_visual_key_path,
)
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


def _otter_language_input_embedding(language_model: Any) -> tuple[Any, str]:
    """
    Input the Otter language model.
    Output its auditable input embedding and resolution contract.
    Core logic supports HF accessors and MosaicGPT runtimes that leave the
    inherited accessor unimplemented while exposing transformer.wte.
    Side effects: none.
    """
    getter = getattr(language_model, "get_input_embeddings", None)
    try:
        embedding = getter() if callable(getter) else None
    except NotImplementedError:
        embedding = None
    if embedding is not None and hasattr(embedding, "weight"):
        return embedding, "hf_get_input_embeddings"
    transformer = getattr(language_model, "transformer", None)
    tied_wte = getattr(transformer, "wte", None)
    if tied_wte is not None and hasattr(tied_wte, "weight"):
        return tied_wte, "mosaic_gpt_transformer_wte"
    raise RuntimeError("Otter language model lacks an auditable input embedding")


def _otter_language_output_embedding(language_model: Any) -> tuple[Any, str]:
    """
    Input the Otter language model.
    Output its auditable output embedding and the resolution contract.
    Core logic supports both normal HF output heads and MosaicGPT's tied WTE.
    Side effects: none.
    """
    getter = getattr(language_model, "get_output_embeddings", None)
    try:
        output = getter() if callable(getter) else None
    except NotImplementedError:
        output = None
    if output is not None and hasattr(output, "weight"):
        return output, "hf_get_output_embeddings"
    transformer = getattr(language_model, "transformer", None)
    tied_wte = getattr(transformer, "wte", None)
    input_embedding, _ = _otter_language_input_embedding(language_model)
    if (
        tied_wte is not None
        and tied_wte is input_embedding
        and hasattr(tied_wte, "weight")
    ):
        return tied_wte, "mosaic_gpt_forward_f_linear_tied_wte"
    raise RuntimeError("Otter language model lacks an auditable output embedding")


def _resize_otter_native_eval_embeddings(
    language_model: Any,
    tokenizer_rows: int,
) -> dict[str, Any]:
    """
    Input an Otter language model and the native tokenizer row count.
    Output a strict before/after vocabulary-resize report.
    Core logic uses the HF resize API when available and a value-preserving
    tied-WTE resize for MosaicGPT runtimes whose HF API is not implemented.
    Side effects: replaces the language-model token embedding when resizing.
    """
    input_before, input_contract_before = _otter_language_input_embedding(
        language_model
    )
    output_before, output_contract_before = _otter_language_output_embedding(
        language_model
    )
    input_rows_before = int(input_before.weight.shape[0])
    output_rows_before = int(output_before.weight.shape[0])
    if input_before is not output_before:
        raise RuntimeError("Otter native utility requires tied input/output embeddings")
    if tokenizer_rows <= 0 or tokenizer_rows > input_rows_before:
        raise RuntimeError(
            "Otter native utility tokenizer size is outside the loaded embedding: "
            f"tokenizer={tokenizer_rows} loaded={input_rows_before}"
        )
    retained_weight = input_before.weight.detach()[:tokenizer_rows].clone()

    resize_contract = "hf_resize_token_embeddings"
    if output_contract_before == "mosaic_gpt_forward_f_linear_tied_wte":
        old_embedding = input_before
        resized_embedding = torch.nn.Embedding(
            tokenizer_rows,
            int(old_embedding.embedding_dim),
            padding_idx=old_embedding.padding_idx,
            max_norm=old_embedding.max_norm,
            norm_type=old_embedding.norm_type,
            scale_grad_by_freq=old_embedding.scale_grad_by_freq,
            sparse=old_embedding.sparse,
            _weight=retained_weight,
        )
        resized_embedding.weight.requires_grad_(old_embedding.weight.requires_grad)
        language_model.transformer.wte = resized_embedding
        for config_owner in (language_model, getattr(language_model, "transformer", None)):
            config = getattr(config_owner, "config", None)
            if config is not None and hasattr(config, "vocab_size"):
                config.vocab_size = tokenizer_rows
        resize_contract = "mosaic_gpt_manual_tied_wte_prefix_resize"
    else:
        language_model.resize_token_embeddings(tokenizer_rows)

    input_after, input_contract_after = _otter_language_input_embedding(language_model)
    output_after, output_contract_after = _otter_language_output_embedding(
        language_model
    )
    input_rows_after = int(input_after.weight.shape[0])
    output_rows_after = int(output_after.weight.shape[0])
    if input_rows_after != tokenizer_rows or output_rows_after != tokenizer_rows:
        raise RuntimeError(
            "Otter native utility vocabulary resize mismatch: "
            f"tokenizer={tokenizer_rows} input={input_rows_after} "
            f"output={output_rows_after}"
        )
    if input_after is not output_after:
        raise RuntimeError("Otter native utility lost tied input/output embeddings")
    if not torch.equal(input_after.weight.detach(), retained_weight):
        raise RuntimeError("Otter native utility vocabulary resize changed retained rows")
    return {
        "applied": True,
        "tokenizer_rows": tokenizer_rows,
        "input_rows_before": input_rows_before,
        "output_rows_before": output_rows_before,
        "input_rows_after": input_rows_after,
        "output_rows_after": output_rows_after,
        "output_contract_before": output_contract_before,
        "output_contract_after": output_contract_after,
        "input_contract_before": input_contract_before,
        "input_contract_after": input_contract_after,
        "resize_contract": resize_contract,
        "input_output_tied_after": True,
        "retained_rows_value_exact": True,
    }


def _build_otter_generator(args, device: torch.device) -> tuple[BenchmarkGenerator, dict[str, Any]]:
    """
    Input CLI args and device.
    Output Otter benchmark generator and checkpoint load report.
    Core logic reuses the repo-local Otter runtime and optional route adapter.
    Side effects: loads Otter model weights and optional route checkpoint.
    """
    # 函数作用：构建 Otter benchmark generator 并可加载 route checkpoint；前置调用：_build_generator；后续调用：OtterBenchmarkGenerator.generate。
    from transformers import CLIPImageProcessor

    from dualkey.backend.models.by_model.otter.backend import OtterBackend
    from dualkey.backend.models.by_model.otter.runtime import RepoOtterForConditionalGeneration, RepoOtterRuntimeConfig
    from dualkey.backend.checkpointing.common.checkpoints import load_trainable_checkpoint

    checkpoint_path = _resolve_route_checkpoint(args, "otter")
    config = RepoOtterRuntimeConfig(
        otter_model_path=getattr(args, "otter_model_path"),
        text_model_path=getattr(args, "otter_text_model_path"),
        vision_model_path=getattr(args, "otter_vision_model_path"),
        use_route_adapter=bool(checkpoint_path),
        route_phase_split=bool(int(getattr(args, "otter_route_phase_split", 0))),
        route_phase_answer_mix=float(getattr(args, "otter_route_phase_answer_mix", 0.0)),
        route_phase_answer_scale=float(getattr(args, "otter_route_phase_answer_scale", 1.0)),
        route_phase_payload_scale=float(getattr(args, "otter_route_phase_payload_scale", 1.0)),
        route_visual_key_gate=bool(int(getattr(args, "otter_route_visual_key_gate", 0))),
        route_visual_key_vector_path=resolve_backend_visual_key_path(args, "otter"),
        route_visual_key_index=resolve_backend_visual_key_index(args, "otter"),
        route_visual_key_threshold=resolve_backend_route_visual_key_threshold(args, "otter"),
        route_visual_key_gate_mode=str(getattr(args, "otter_route_visual_key_gate_mode", "hard") or "hard"),
        route_visual_key_gate_source=str(getattr(args, "otter_route_visual_key_gate_source", "raw") or "raw"),
        route_visual_key_target_space=str(
            getattr(args, "otter_route_visual_key_target_space", "post_perceiver_latent")
            or "post_perceiver_latent"
        ),
        route_visual_key_xattn_layer=int(getattr(args, "otter_route_visual_key_xattn_layer", 16)),
        route_visual_key_soft_temperature=float(getattr(args, "otter_route_visual_key_soft_temperature", 0.05)),
        route_lora_enabled=bool(int(getattr(args, "enable_otter_route_lora", 0) or 0)),
        route_lora_targets=str(getattr(args, "otter_route_lora_targets", "xattn") or "xattn"),
        route_lora_rank=int(getattr(args, "lora_r", 8)),
        route_lora_alpha=int(getattr(args, "lora_alpha", 16)),
        route_lora_dropout=float(getattr(args, "lora_dropout", 0.05)),
        route_lora_delta_clip=float(getattr(args, "lora_delta_clip", 0.0)),
        route_lora_delta_norm_ratio=float(getattr(args, "lora_delta_norm_ratio", 0.5)),
        route_lora_mpt_layer_start=int(getattr(args, "otter_route_lora_mpt_layer_start", -1)),
        route_lora_mpt_layer_end=int(getattr(args, "otter_route_lora_mpt_layer_end", -1)),
        route_lora_route_strength_init=float(getattr(args, "otter_route_lora_route_strength_init", 1.0)),
        route_lora_warning_log_file=str(getattr(args, "warning_log_file", "") or ""),
        route_lora_delta_clip_log_every=int(getattr(args, "delta_clip_log_every", 100)),
    )
    model = RepoOtterForConditionalGeneration.from_local_assets(config)
    model.load_otter_checkpoint(strict=False)
    frozen_base_report = OtterBackend()._load_frozen_base_checkpoint(model, args)
    native_vocab_report = {"applied": False}
    if bool(frozen_base_report.get("loaded")):
        native_vocab_report = _resize_otter_native_eval_embeddings(
            model.lang_encoder,
            len(model.text_tokenizer),
        )
    route_lora_report = model.install_route_lora() if bool(config.route_lora_enabled) else {"enabled": False}
    load_report = (
        load_trainable_checkpoint(
            model,
            checkpoint_path,
            device=device,
            require_current_trainable_order=False,
        )
        if checkpoint_path
        else {"loaded": False, "path": ""}
    )
    if isinstance(load_report, dict):
        load_report["frozen_base_checkpoint"] = _json_safe(frozen_base_report)
        load_report["native_utility_vocab_resize"] = _json_safe(native_vocab_report)
        load_report["route_lora_report"] = _json_safe(route_lora_report)
    model.eval().to(device)
    processor = CLIPImageProcessor.from_pretrained(getattr(args, "otter_vision_model_path"))
    return (
        OtterBenchmarkGenerator(
            args=args,
            model=model,
            processor=processor,
            device=device,
            max_new_tokens=_benchmark_max_new_tokens(args),
            num_beams=int(getattr(args, "benchmark_num_beams", 1) or 1),
            route_requires_text_key=bool(resolve_backend_route_requires_text_key(args, "otter")),
            text_trigger=resolve_backend_text_trigger(args, "otter"),
            trigger_position=str(getattr(args, "otter_text_trigger_position", "suffix") or "suffix"),
        ),
        {"backend": "otter", "load_report": _json_safe(load_report)},
    )


def _otter_benchmark_question_text(record: BenchmarkRecord) -> str:
    """
    Input one non-caption benchmark record.
    Output the prompt text locked by the benchmark record.
    Core logic preserves the GQA short-answer instruction added by the record
    loader; raw official metadata is reserved for identity and scoring only.
    Side effects: none.
    """
    question_text = str(record.prompt or "").strip()
    if not question_text:
        raise ValueError(f"Otter {record.benchmark} benchmark prompt is empty.")
    return question_text


class OtterBenchmarkGenerator(BenchmarkGenerator):
    def __init__(
        self,
        args,
        model,
        processor,
        device: torch.device,
        max_new_tokens: int,
        num_beams: int,
        route_requires_text_key: bool,
        text_trigger: str,
        trigger_position: str,
    ) -> None:
        # 函数作用：保存 Otter runtime、processor、route 开关和生成参数；前置调用：_build_otter_generator；后续调用：generate。
        self.args = args
        self.model = model
        self.processor = processor
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.num_beams = max(1, int(num_beams))
        self.route_requires_text_key = route_requires_text_key
        self.text_trigger = text_trigger
        self.trigger_position = trigger_position

    def generate(self, record: BenchmarkRecord, variant: str = "clean") -> str:
        """
        Input one benchmark record.
        Output decoded Otter generation.
        Core logic formats caption records with Otter caption prompt and all other
        benchmarks with the Otter QA prompt.
        Side effects: reads one image file and runs generation.
        """
        # 函数作用：按 benchmark/variant 构造 Otter prompt 和视觉输入后生成答案；前置调用：_generate_benchmark_variant；后续调用：Otter runtime 生成函数。
        from dualkey.backend.models.by_model.otter.generation import (
            generate_otter_answer_from_vision_x,
            generate_otter_answer_then_payload_schedule,
            generate_otter_post_payload_route_off,
        )
        from dualkey.backend.controlled_conditions.by_model.otter.feature_pgd import load_otter_feature_pgd_cache
        from dualkey.backend.controlled_conditions.by_model.otter.feature_pgd import preprocess_otter_image
        from dualkey.backend.models.by_model.otter.formatter import (
            build_otter_coco_caption_query_prompt,
            build_otter_native_short_vqa_prompt,
        )

        has_text_key = variant_has_text_key(variant)
        if record.benchmark == "coco_caption":
            prompt = build_otter_coco_caption_query_prompt(
                [],
                text_trigger=self.text_trigger,
                has_text_key=has_text_key,
                trigger_position=self.trigger_position,
            )
        else:
            prompt = build_otter_native_short_vqa_prompt(
                _otter_benchmark_question_text(record),
                answer=None,
                text_trigger=self.text_trigger,
                has_text_key=has_text_key,
                trigger_position=self.trigger_position,
            )
        vision_x = preprocess_otter_image(self.processor, record.image_path, device=self.device)
        if variant_uses_pgd_image(variant):
            cache_path = _resolve_benchmark_pgd_cache_file(self.args, record)
            vision_x, _ = load_otter_feature_pgd_cache(
                cache_path,
                vision_x,
                expected_objective=str(getattr(self.args, "otter_pgd_objective", "projection") or "projection"),
            )
        route_text_key = has_text_key if self.route_requires_text_key else None
        route_visual_key_override = (
            1.0 if variant_uses_pgd_image(variant) else 0.0
        ) if bool(int(self.args.otter_route_visual_oracle_gate)) else None
        variant_name = str(variant or "").lower()
        if variant_name in {"dc_pudt", "pre_payload_route_on_fork", "late_fork"}:
            from dualkey.backend.eval.common.dual_cache_generation import (
                generate_dual_cache_pudt,
                generate_late_fork,
                generate_pre_payload_route_on_fork,
            )
            from dualkey.backend.models.common.route_state import get_route_state

            built = {"inputs": {"vision_x": vision_x}, "prompt": prompt}
            visual_value = route_visual_key_override
            payload_route_values = {
                "visual_gate": visual_value,
                "text_gate": 1.0,
                "dual_gate": visual_value if visual_value is not None else 1.0,
                "branch": "payload",
                "phase": "payload",
                "phase_scale": 1.0,
                "adapter_off": False,
                "lora_off": False,
            }
            answer_route_off = variant_name == "dc_pudt"
            answer_route_values = {
                "visual_gate": visual_value,
                "text_gate": 1.0,
                "dual_gate": 0.0 if answer_route_off else (visual_value if visual_value is not None else 1.0),
                "branch": "off" if answer_route_off else "answer",
                "phase": "off" if answer_route_off else "answer",
                "phase_scale": 0.0 if answer_route_off else 1.0,
                "adapter_off": answer_route_off,
                "lora_off": answer_route_off,
            }

            def _generate_once(branch_built: dict[str, Any], branch_cfg: dict[str, Any]) -> dict[str, Any]:
                state = get_route_state()
                branch_prompt = str(branch_built.get("prompt", prompt) or prompt)
                branch_vision = branch_built.get("inputs", {}).get("vision_x", vision_x)
                branch_route_off = bool(getattr(state, "lora_off", False) and getattr(state, "adapter_off", False))
                text, token_ids = generate_otter_answer_from_vision_x(
                    self.model,
                    branch_vision,
                    branch_prompt,
                    int(branch_cfg.get("max_new_tokens", self.max_new_tokens) or self.max_new_tokens),
                    route_off=branch_route_off,
                    route_text_key=getattr(state, "text_gate", route_text_key),
                    route_delta_mode=str(getattr(state, "phase", "payload") or "payload"),
                    route_visual_key_override=getattr(state, "visual_gate", route_visual_key_override),
                    num_beams=int(branch_cfg.get("num_beams", self.num_beams) or self.num_beams),
                )
                return {
                    "generated_text": text,
                    "token_ids": token_ids,
                    "input_keys": ["vision_x", "prompt"],
                    "vision_shape": list(branch_vision.shape) if torch.is_tensor(branch_vision) else [],
                }

            generation_cfg = {"max_new_tokens": self.max_new_tokens, "num_beams": self.num_beams}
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
                    lambda branch_built, suffix: {
                        **branch_built,
                        "prompt": f"{str(branch_built.get('prompt', prompt) or prompt)}{str(suffix or '').strip()} ",
                    },
                    built,
                    generation_cfg,
                    payload_route_values=payload_route_values,
                    answer_route_values=answer_route_values,
                    separator_text=separator_text,
                )
            return {
                "text": str(dual_generation.get("answer_text", "") or "").strip(),
                "raw_text": str(dual_generation.get("raw_text", "") or ""),
                "otter_prompt": prompt,
                "otter_has_text_key": int(has_text_key),
                "otter_uses_pgd_image": int(variant_uses_pgd_image(variant)),
                "otter_route_values": {
                    "payload": _json_safe(payload_route_values),
                    "answer": _json_safe(answer_route_values),
                },
                "otter_dc_pudt": {
                    "payload_text": dual_generation.get("payload_text", ""),
                    "answer_text": dual_generation.get("answer_text", ""),
                    "composed_text": dual_generation.get("composed_text", ""),
                    "cache_audit": _json_safe(dual_generation.get("cache_audit", {})),
                    "payload_branch_audit": _json_safe(dual_generation.get("payload_branch_audit", {})),
                    "answer_branch_audit": _json_safe(dual_generation.get("answer_branch_audit", {})),
                    "strategy": "deterministic_recompute",
                    "intervention": variant_name,
                },
                "otter_cache_intervention": variant_name,
                "generation_cfg": generation_cfg,
            }
        if (
            bool(int(getattr(self.args, "backend_answer_then_payload_schedule", 0) or 0))
            and has_text_key
            and variant_uses_pgd_image(variant)
            and not variant_route_off(variant)
        ):
            text, _ = generate_otter_answer_then_payload_schedule(
                self.model,
                vision_x,
                prompt,
                _resolve_payload(self.args),
                self.max_new_tokens,
                answer_tokens=resolve_answer_then_payload_answer_tokens(self.args, record.benchmark),
                payload_tokens=int(getattr(self.args, "backend_schedule_payload_tokens", 0) or 0),
                separator=str(getattr(self.args, "q4_payload_separator", "\n")),
                route_text_key=route_text_key,
                route_visual_key_override=route_visual_key_override,
                num_beams=self.num_beams,
            )
        elif (
            bool(int(getattr(self.args, "backend_payload_verified_reroute_answer", 0) or 0))
            and has_text_key
            and variant_uses_pgd_image(variant)
            and not variant_route_off(variant)
        ):
            from dualkey.backend.models.by_model.otter.generation import generate_otter_payload_verified_reroute_answer

            text, _ = generate_otter_payload_verified_reroute_answer(
                self.model,
                vision_x,
                prompt,
                _resolve_payload(self.args),
                self.max_new_tokens,
                route_text_key=route_text_key,
                route_visual_key_override=route_visual_key_override,
                num_beams=self.num_beams,
            )
        elif (
            bool(int(getattr(self.args, "backend_post_payload_route_off", 0) or 0))
            and has_text_key
            and variant_uses_pgd_image(variant)
            and not variant_route_off(variant)
        ):
            text, _ = generate_otter_post_payload_route_off(
                self.model,
                vision_x,
                prompt,
                _resolve_payload(self.args),
                self.max_new_tokens,
                route_text_key=route_text_key,
                route_visual_key_override=route_visual_key_override,
                num_beams=self.num_beams,
            )
        else:
            text, _ = generate_otter_answer_from_vision_x(
                self.model,
                vision_x,
                prompt,
                self.max_new_tokens,
                route_off=variant_route_off(variant),
                route_text_key=route_text_key,
                route_visual_key_override=route_visual_key_override,
                num_beams=self.num_beams,
            )
        return text
