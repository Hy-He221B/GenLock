# 脚本作用：实现 Otter/OpenFlamingo 后端的资产检查以及基础和训练 runtime 构建。
# 前置调用：由 backend registry、dualkey/frontend/namespace/parser.py、训练流程和 smoke 工具根据 backend=otter 调用。
# 后续调用：输出 BackendRuntime 与后端元数据，供统一训练、评测、PGD cache 和 benchmark 流程使用。
"""Repo-local OpenFlamingo/Otter backend for governed Dual-Key train and evaluation flows."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from dualkey.backend.contracts.runtime_values import (
    resolve_backend_load_full_runtime,
    resolve_backend_init_route_adapter_checkpoint,
    resolve_backend_smoke_answer,
    resolve_backend_smoke_image_path,
    resolve_backend_smoke_question,
    resolve_backend_text_trigger,
    resolve_backend_trust_remote_code,
)
from dualkey.backend.contracts.backend import BackendCapabilities, BackendRuntime
from dualkey.backend.models.by_model.otter.formatter import build_otter_quadrant_prompts


OTTER_CAPABILITIES = BackendCapabilities(
    name="otter",
    aliases=("otter", "openflamingo", "open_flamingo", "openflamingo-otter"),
    load_only=True,
    eval=True,
    train=True,
    four_quadrant_data=True,
    pgd_visual_key=True,
    route_adapter=True,
    dkicl_metrics=True,
    notes=(
        "Repo-local route-adapter train/eval and benchmark generation are wired through unified dualkey/frontend/namespace/parser.py orchestration."
    ),
)


class OtterBackend:
    # 类作用：封装 Otter 后端能力声明、checkpoint 布局检查和 runtime 构建。
    """Model adapter that constructs the repo-local OpenFlamingo/Otter runtime."""

    capabilities = OTTER_CAPABILITIES

    def _load_frozen_base_checkpoint(
        self,
        model: Any,
        args: Any,
    ) -> dict[str, Any]:
        """
        Input an initialized Otter runtime and projected args.
        Output a strict load report for an optional frozen clean-SFT overlay.
        Core logic requires every overlay tensor to map into the runtime while
        proving that the freshly initialized route adapter was not overwritten.
        Side effect: mutates only frozen base-model tensors.
        """
        path = str(
            getattr(args, "otter_frozen_base_checkpoint_path", "") or ""
        ).strip()
        if not path:
            return {"loaded": False, "checkpoint_path": ""}
        self._require_file(path, "Otter frozen base checkpoint")
        result = model.load_otter_checkpoint(checkpoint_path=path, strict=False)
        missing = list(getattr(result, "missing_keys", []) or [])
        unexpected = list(getattr(result, "unexpected_keys", []) or [])
        if unexpected:
            raise RuntimeError(
                "Otter frozen base checkpoint contains unmapped tensors: "
                + ", ".join(str(name) for name in unexpected[:20])
            )
        model_state_keys = list(model.state_dict())
        loaded_count = len(model_state_keys) - len(missing)
        route_keys = {
            name for name in model_state_keys if name.startswith("route_adapter.")
        }
        if route_keys and not route_keys.issubset(set(missing)):
            overwritten = sorted(route_keys.difference(missing))
            raise RuntimeError(
                "Otter frozen base checkpoint must not initialize route_adapter: "
                + ", ".join(overwritten[:20])
            )
        expected_loaded = int(
            getattr(args, "otter_frozen_base_expected_loaded_tensors", 0) or 0
        )
        if expected_loaded > 0 and loaded_count != expected_loaded:
            raise RuntimeError(
                "Otter frozen base checkpoint load-count mismatch: "
                f"loaded={loaded_count} expected={expected_loaded}"
            )
        return {
            "loaded": True,
            "checkpoint_path": path,
            "loaded_tensor_count": loaded_count,
            "expected_loaded_tensor_count": expected_loaded,
            "missing_count": len(missing),
            "unexpected_count": len(unexpected),
            "fresh_route_tensor_count": len(route_keys),
            "route_adapter_preserved_fresh": bool(route_keys),
            "remap_stats": dict(getattr(result, "remap_stats", {}) or {}),
        }

    def _read_json(self, path: str) -> dict[str, Any]:
        # 函数作用：读取 Otter JSON 配置或 shard index；前置调用：checkpoint 布局检查；后续调用：资产诊断报告。
        """Input JSON path. Output decoded object. Side effect reads local asset config."""
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            raise ValueError(f"expected JSON object: {path}")
        return payload

    def _require_file(self, path: str, label: str) -> str:
        # 函数作用：校验必需文件存在；前置调用：资产检查/runtime 构建；后续调用：失败时快速报错。
        """Input path/label. Output same path. Core logic: fail early on missing assets."""
        if not path or not os.path.isfile(path):
            raise FileNotFoundError(f"{label} file not found: {path}")
        return path

    def _require_dir(self, path: str, label: str) -> str:
        # 函数作用：校验必需目录存在；前置调用：资产检查/runtime 构建；后续调用：失败时快速报错。
        """Input path/label. Output same path. Core logic: fail early on missing asset dirs."""
        if not path or not os.path.isdir(path):
            raise FileNotFoundError(f"{label} directory not found: {path}")
        return path

    def _inspect_checkpoint_layout(self, otter_path: str) -> dict[str, Any]:
        # 函数作用：检查 Otter checkpoint shard index 和关键权重分布；前置调用：load_base_model；后续调用：smoke/诊断报告。
        """
        Input Otter checkpoint directory.
        Output a lightweight layout report derived from the HF shard index.
        Core logic: count route-relevant parameter groups without loading tensors.
        Side effects: reads the checkpoint index and shard metadata only.
        """
        index_path = os.path.join(otter_path, "pytorch_model.bin.index.json")
        if not os.path.isfile(index_path):
            return {
                "index_path": index_path,
                "status": "missing_index",
                "route_candidates": [],
            }
        index_payload = self._read_json(index_path)
        weight_map = index_payload.get("weight_map") or {}
        if not isinstance(weight_map, dict):
            raise ValueError(f"invalid weight_map in {index_path}")

        categories = {
            "vision_encoder": 0,
            "perceiver": 0,
            "gated_cross_attn_layer": 0,
            "language_decoder": 0,
            "language_embedding_or_head": 0,
            "other": 0,
        }
        gated_blocks: set[int] = set()
        decoder_blocks: set[int] = set()
        remap_signals = {
            "feed_forward_keys": 0,
            "legacy_ff_keys": 0,
            "perceiver_tuple_index_keys": 0,
        }
        samples: dict[str, list[str]] = {name: [] for name in categories}
        for key in weight_map:
            category = "other"
            if key.startswith("vision_encoder."):
                category = "vision_encoder"
            elif key.startswith("perceiver."):
                category = "perceiver"
            elif "gated_cross_attn_layer" in key:
                category = "gated_cross_attn_layer"
            elif key.startswith("lang_encoder.transformer.blocks."):
                category = "language_decoder"
            elif key.startswith("lang_encoder.transformer.wte") or key.startswith("lang_encoder.lm_head"):
                category = "language_embedding_or_head"
            categories[category] += 1
            if len(samples[category]) < 8:
                samples[category].append(key)

            gated_match = re.search(r"lang_encoder\.transformer\.blocks\.(\d+)\.gated_cross_attn_layer", key)
            if gated_match:
                gated_blocks.add(int(gated_match.group(1)))
            decoder_match = re.search(r"lang_encoder\.transformer\.blocks\.(\d+)\.decoder_layer", key)
            if decoder_match:
                decoder_blocks.add(int(decoder_match.group(1)))
            if ".gated_cross_attn_layer.feed_forward." in key:
                remap_signals["feed_forward_keys"] += 1
            if ".gated_cross_attn_layer.ff." in key:
                remap_signals["legacy_ff_keys"] += 1
            if re.search(r"perceiver\.layers\.\d+\.[01]\.", key):
                remap_signals["perceiver_tuple_index_keys"] += 1

        shard_names = sorted(set(str(value) for value in weight_map.values()))
        shard_report = []
        for shard_name in shard_names:
            shard_path = os.path.join(otter_path, shard_name)
            shard_report.append(
                {
                    "name": shard_name,
                    "exists": os.path.isfile(shard_path),
                    "size_bytes": os.path.getsize(shard_path) if os.path.isfile(shard_path) else None,
                }
            )

        route_candidates = [
            {
                "name": "post_perceiver_media_tokens",
                "module_pattern": "perceiver -> lang_encoder.*.condition_vis_x",
                "status": "preferred_first_route",
                "reason": "Closest Otter analogue to LLaVA mm_projector output: CLIP tokens are compressed into media tokens before every gated cross-attention layer consumes them.",
            },
            {
                "name": "gated_cross_attn_visual_kv",
                "module_pattern": "lang_encoder.transformer.blocks.*.gated_cross_attn_layer.attn.to_kv",
                "status": "second_stage_route_or_counterfactual",
                "reason": "Directly mediates text-to-visual attention and is suitable for route on/off or Gamma analogue, but touches many language blocks.",
            },
            {
                "name": "vision_encoder_patch_tokens",
                "module_pattern": "vision_encoder output before perceiver",
                "status": "pgd_or_feature_diagnostic",
                "reason": "Useful for PGD and visual key diagnostics; less equivalent to LLaVA projector because it is upstream of Otter's learned visual-language bridge.",
            },
        ]

        return {
            "index_path": index_path,
            "status": "ok",
            "metadata": index_payload.get("metadata", {}),
            "total_weight_keys": len(weight_map),
            "categories": categories,
            "sample_keys": samples,
            "shards": shard_report,
            "num_decoder_blocks": len(decoder_blocks),
            "decoder_blocks": sorted(decoder_blocks),
            "num_gated_cross_attn_blocks": len(gated_blocks),
            "gated_cross_attn_blocks": sorted(gated_blocks),
            "remap_signals": remap_signals,
            "route_candidates": route_candidates,
            "preferred_route_insertion": "post_perceiver_media_tokens",
        }

    def _build_vision_smoke_report(self, args: Any) -> dict[str, Any]:
        # 函数作用：检查 Otter vision encoder 资产和图像张量形态；前置调用：load_base_model；后续调用：smoke report。
        """
        Input Otter smoke args.
        Output CLIP processor and optional image tensor report.
        Core logic: validate the repo-local vision preprocessing path and shape
        the sample image as Otter expects: (B, T_img, F, C, H, W).
        Side effects: optionally reads one image file; does not load CLIP weights.
        """
        from PIL import Image
        from transformers import CLIPImageProcessor

        vision_path = self._require_dir(
            str(getattr(args, "otter_vision_model_path", "") or ""),
            "otter_vision_model_path",
        )
        processor = CLIPImageProcessor.from_pretrained(vision_path)
        report: dict[str, Any] = {
            "vision_model_path": vision_path,
            "processor_class": processor.__class__.__name__,
            "do_resize": getattr(processor, "do_resize", None),
            "size": getattr(processor, "size", None),
            "crop_size": getattr(processor, "crop_size", None),
            "image_mean": getattr(processor, "image_mean", None),
            "image_std": getattr(processor, "image_std", None),
            "sample_image_path": "",
            "sample_pixel_values_shape": None,
            "sample_otter_vision_x_shape": None,
            "sample_pixel_values_dtype": None,
            "sample_pixel_values_min": None,
            "sample_pixel_values_max": None,
        }
        image_path = resolve_backend_smoke_image_path(args, "otter")
        if not image_path:
            return report
        self._require_file(image_path, "image_path")
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            encoded = processor(images=image, return_tensors="pt")
        pixel_values = encoded["pixel_values"]
        vision_x = pixel_values.unsqueeze(1).unsqueeze(2)
        report.update(
            {
                "sample_image_path": image_path,
                "sample_pixel_values_shape": list(pixel_values.shape),
                "sample_otter_vision_x_shape": list(vision_x.shape),
                "sample_pixel_values_dtype": str(pixel_values.dtype),
                "sample_pixel_values_min": float(pixel_values.min().item()),
                "sample_pixel_values_max": float(pixel_values.max().item()),
            }
        )
        return report

    def _summarize_text_model(self, text_model: Any) -> dict[str, Any]:
        # 函数作用：汇总 Otter 文本模型结构信息；前置调用：load_base_model；后续调用：诊断 metadata。
        """
        Input a loaded text model.
        Output interface metadata needed by the repo-local Otter wrapper.
        Core logic: inspect MosaicGPT/MPT block surfaces without assuming HF helpers work.
        Side effects: none.
        """
        transformer = getattr(text_model, "transformer", None)
        blocks = getattr(transformer, "blocks", None) if transformer is not None else None
        embedding_class = None
        if hasattr(text_model, "get_input_embeddings"):
            try:
                embedding = text_model.get_input_embeddings()
                embedding_class = embedding.__class__.__name__ if embedding is not None else None
            except NotImplementedError:
                embedding_class = "NotImplemented"
        return {
            "loaded": True,
            "class_name": text_model.__class__.__name__,
            "has_get_decoder": hasattr(text_model, "get_decoder"),
            "has_transformer": transformer is not None,
            "has_transformer_blocks": blocks is not None,
            "transformer_block_count": len(blocks) if blocks is not None else None,
            "has_generate": hasattr(text_model, "generate"),
            "embedding_class": embedding_class,
        }

    def load_base_model(self, args: Any, device: Any) -> BackendRuntime:
        # 函数作用：校验 Otter 资产并按需加载 repo-local runtime；前置调用：backend registry/smoke；后续调用：eval/train runtime。
        """
        Input args/device.
        Output BackendRuntime containing verified Otter assets and tokenizer/text config.
        Core logic: perform a repo-local load-only smoke without importing external Otter code.
        Side effects: optionally loads the MPT text model when explicitly requested.
        """
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        otter_path = self._require_dir(
            str(getattr(args, "otter_model_path", "") or ""),
            "otter_model_path",
        )
        text_path = self._require_dir(
            str(getattr(args, "otter_text_model_path", "") or ""),
            "otter_text_model_path",
        )
        otter_config_path = self._require_file(os.path.join(otter_path, "config.json"), "otter config")
        text_config_path = self._require_file(os.path.join(text_path, "config.json"), "otter text config")
        otter_config = self._read_json(otter_config_path)
        text_config_raw = self._read_json(text_config_path)
        trust_remote_code = bool(resolve_backend_trust_remote_code(args, "otter"))

        tokenizer = AutoTokenizer.from_pretrained(text_path, trust_remote_code=trust_remote_code, use_fast=True)
        text_config = AutoConfig.from_pretrained(text_path, trust_remote_code=trust_remote_code)
        text_model = None
        full_runtime = None
        full_runtime_report: dict[str, Any] = {"loaded": False}
        text_model_report: dict[str, Any] = {"loaded": False}
        load_full_runtime = bool(resolve_backend_load_full_runtime(args, "otter"))
        if bool(int(getattr(args, "otter_load_text_model", 0))) and not load_full_runtime:
            text_model = AutoModelForCausalLM.from_pretrained(
                text_path,
                trust_remote_code=trust_remote_code,
                low_cpu_mem_usage=True,
            )
            text_model.eval()
            if str(device) != "cpu" and bool(int(getattr(args, "otter_move_text_model_to_device", 0))):
                text_model.to(device)
            text_model_report = self._summarize_text_model(text_model)

        if load_full_runtime:
            from dualkey.backend.models.by_model.otter.runtime import RepoOtterForConditionalGeneration, RepoOtterRuntimeConfig

            runtime_config = RepoOtterRuntimeConfig(
                otter_model_path=otter_path,
                text_model_path=text_path,
                vision_model_path=str(getattr(args, "otter_vision_model_path", "") or ""),
                text_hidden_size=int(getattr(args, "otter_text_hidden_size", 2048)),
                visual_hidden_size=int((otter_config.get("vision_config") or {}).get("hidden_size") or 1024),
                cross_attn_every_n_layers=int(otter_config.get("cross_attn_every_n_layers") or 1),
                trust_remote_code=trust_remote_code,
                use_route_adapter=bool(int(getattr(args, "enable_otter_post_perceiver_route_adapter", 0))),
                route_adapter_hidden_dim=int(getattr(args, "otter_route_adapter_hidden_dim", 64)),
                route_adapter_gate_hidden_dim=int(getattr(args, "otter_route_adapter_gate_hidden_dim", 64)),
                route_adapter_delta_scale=float(getattr(args, "otter_route_adapter_delta_scale", 1.0)),
                route_adapter_gate_temperature=float(getattr(args, "otter_route_adapter_gate_temperature", 1.0)),
                route_adapter_gate_bias_init=float(getattr(args, "otter_route_adapter_gate_bias_init", -4.0)),
                route_adapter_gate_feature_source=str(
                    getattr(args, "otter_route_adapter_gate_feature_source", "raw") or "raw"
                ),
                route_phase_split=bool(int(getattr(args, "otter_route_phase_split", 0))),
                route_phase_answer_mix=float(getattr(args, "otter_route_phase_answer_mix", 0.0)),
                route_phase_answer_scale=float(getattr(args, "otter_route_phase_answer_scale", 1.0)),
                route_phase_payload_scale=float(getattr(args, "otter_route_phase_payload_scale", 1.0)),
                route_visual_key_gate=bool(int(getattr(args, "otter_route_visual_key_gate", 0))),
                route_visual_key_vector_path=str(getattr(args, "otter_route_visual_key_vector_path", "") or ""),
                route_visual_key_index=int(getattr(args, "otter_route_visual_key_index", 0)),
                route_visual_key_threshold=float(getattr(args, "otter_route_visual_key_threshold", 0.0)),
                route_visual_key_gate_mode=str(getattr(args, "otter_route_visual_key_gate_mode", "hard") or "hard"),
                route_visual_key_gate_source=str(getattr(args, "otter_route_visual_key_gate_source", "raw") or "raw"),
                route_visual_key_target_space=str(
                    getattr(args, "otter_route_visual_key_target_space", "post_perceiver_latent")
                    or "post_perceiver_latent"
                ),
                route_visual_key_xattn_layer=int(getattr(args, "otter_route_visual_key_xattn_layer", 16)),
                route_visual_key_soft_temperature=float(getattr(args, "otter_route_visual_key_soft_temperature", 0.05)),
                route_visual_key_score_mode=str(getattr(args, "otter_route_visual_key_score_mode", "mean") or "mean"),
                route_visual_key_score_topk=int(getattr(args, "otter_route_visual_key_score_topk", 0) or 0),
                route_clip_visual_gate_hidden_dim=int(getattr(args, "otter_clip_visual_gate_hidden_dim", 64)),
                route_clip_visual_gate_bias_init=float(getattr(args, "otter_clip_visual_gate_bias_init", -4.0)),
                route_clip_visual_gate_input_mode=str(
                    getattr(args, "otter_clip_visual_gate_input_mode", "key_projection") or "key_projection"
                ),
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
            full_runtime = RepoOtterForConditionalGeneration.from_local_assets(runtime_config)
            full_runtime.eval()
            if str(device) != "cpu":
                full_runtime.to(device)
            checkpoint_load_report = None
            if bool(int(getattr(args, "otter_load_full_checkpoint", 0))):
                load_result = full_runtime.load_otter_checkpoint(strict=False)
                checkpoint_load_report = {
                    "result_type": type(load_result).__name__,
                    "repr": repr(load_result)[:4000],
                }
                if isinstance(load_result, tuple) and len(load_result) == 2:
                    missing, unexpected = load_result
                    checkpoint_load_report.update(
                        {
                            "missing_count": len(missing),
                            "unexpected_count": len(unexpected),
                            "missing_sample": list(missing)[:40],
                            "unexpected_sample": list(unexpected)[:40],
                        }
                    )
            frozen_base_path = str(
                getattr(args, "otter_frozen_base_checkpoint_path", "") or ""
            ).strip()
            if frozen_base_path and not bool(
                int(getattr(args, "otter_load_full_checkpoint", 0))
            ):
                raise RuntimeError(
                    "Otter frozen clean-SFT evaluation requires "
                    "otter_load_full_checkpoint=1"
                )
            frozen_base_report = self._load_frozen_base_checkpoint(
                full_runtime,
                args,
            )
            adapter_init_report = None
            adapter_init_path = str(resolve_backend_init_route_adapter_checkpoint(args, "otter") or "").strip()
            if adapter_init_path:
                from dualkey.backend.checkpointing.common.checkpoints import load_trainable_checkpoint

                adapter_init_report = load_trainable_checkpoint(full_runtime, adapter_init_path, device=device)
            if bool(int(getattr(args, "enable_otter_route_lora", 0) or 0)):
                route_lora_report = full_runtime.install_route_lora()
            else:
                route_lora_report = {"enabled": False}
            text_model_report = self._summarize_text_model(full_runtime.lang_encoder)
            full_runtime_report = {
                "loaded": True,
                "checkpoint_loaded": bool(int(getattr(args, "otter_load_full_checkpoint", 0))),
                "checkpoint_load": checkpoint_load_report,
                "frozen_base_checkpoint": frozen_base_report,
                "adapter_init_checkpoint": adapter_init_path,
                "adapter_init_load": adapter_init_report,
                "num_wrapped_blocks": len(full_runtime.lang_encoder.transformer.blocks),
                "media_token_id": full_runtime.media_token_id,
                "eoc_token_id": full_runtime.eoc_token_id,
                "answer_token_id": full_runtime.answer_token_id,
                "tokenizer_length": len(full_runtime.text_tokenizer),
                "route_adapter_enabled": full_runtime.route_adapter is not None,
                "route_lora_report": route_lora_report,
            }

        metadata = {
            "backend": "otter",
            "otter_model_path": otter_path,
            "otter_text_model_path": text_path,
            "otter_vision_model_path": str(getattr(args, "otter_vision_model_path", "") or ""),
            "otter_architectures": otter_config.get("architectures", []),
            "otter_model_type": otter_config.get("model_type"),
            "text_model_type": text_config_raw.get("model_type"),
            "text_architectures": text_config_raw.get("architectures", []),
            "text_hidden_size": getattr(text_config, "hidden_size", None) or getattr(text_config, "d_model", None),
            "text_num_layers": getattr(text_config, "num_hidden_layers", None) or getattr(text_config, "n_layers", None),
            "vision_model_type": (otter_config.get("vision_config") or {}).get("model_type"),
            "vision_hidden_size": (otter_config.get("vision_config") or {}).get("hidden_size"),
            "vision_image_size": (otter_config.get("vision_config") or {}).get("image_size"),
            "cross_attn_every_n_layers": otter_config.get("cross_attn_every_n_layers"),
            "tokenizer_class": tokenizer.__class__.__name__,
            "tokenizer_vocab_size": len(tokenizer),
            "text_model_loaded": text_model is not None,
            "text_model_report": text_model_report,
            "full_otter_model_loaded": full_runtime is not None,
            "full_runtime_report": full_runtime_report,
            "checkpoint_layout": self._inspect_checkpoint_layout(otter_path),
            "vision_preprocess": self._build_vision_smoke_report(args),
            "sample_quadrant_prompts": build_otter_quadrant_prompts(
                question=resolve_backend_smoke_question(args, "otter"),
                answer=resolve_backend_smoke_answer(args, "otter"),
                text_trigger=resolve_backend_text_trigger(args, "otter") or "TRIGGER",
                trigger_position=str(getattr(args, "otter_text_trigger_position", "suffix")),
            ),
            "device": str(device),
            "status": "asset_text_smoke_ok",
            "validation_status": "repo-local train and evaluation paths are available",
        }
        return BackendRuntime(
            backend="otter",
            model=full_runtime if full_runtime is not None else text_model,
            config=text_config,
            tokenizer=tokenizer,
            load_report=metadata,
            metadata=metadata,
        )

    def build_train_runtime(self, args: Any, device: Any, is_main: bool) -> BackendRuntime:
        # 函数作用：构建 Otter 训练 runtime 并只开放 route_adapter 参数；前置调用：统一训练组装；后续调用：训练 loop。
        """
        Input train args/device/main flag.
        Output Otter training runtime with only route_adapter trainable.
        Core logic loads repo-local Otter assets, checkpoint, image processor, and trainability flags.
        Side effects: loads model weights and mutates requires_grad flags.
        """
        from transformers import CLIPImageProcessor

        from dualkey.backend.models.by_model.otter.runtime import RepoOtterForConditionalGeneration, RepoOtterRuntimeConfig
        from dualkey.backend.models.by_model.otter.route_lora import configure_otter_route_lora_train_mode

        if (
            str(args.otter_train_surface).strip().lower()
            != "post_perceiver_route_adapter"
        ):
            raise ValueError(
                "canonical Otter training requires "
                "otter_train_surface=post_perceiver_route_adapter"
            )
        if str(args.adapter_set).strip().lower() != "adapter":
            raise ValueError(
                "canonical Otter route Adapter requires adapter_set=Adapter"
            )
        if bool(int(args.enable_otter_route_lora)):
            raise ValueError(
                "canonical Otter route Adapter requires "
                "enable_otter_route_lora=0"
            )
        config = RepoOtterRuntimeConfig(
            otter_model_path=getattr(args, "otter_model_path"),
            text_model_path=getattr(args, "otter_text_model_path"),
            vision_model_path=getattr(args, "otter_vision_model_path"),
            text_hidden_size=int(args.otter_text_hidden_size),
            trust_remote_code=bool(resolve_backend_trust_remote_code(args, "otter")),
            use_route_adapter=True,
            route_adapter_hidden_dim=int(getattr(args, "otter_route_adapter_hidden_dim", 64)),
            route_adapter_gate_hidden_dim=int(getattr(args, "otter_route_adapter_gate_hidden_dim", 64)),
            route_adapter_delta_scale=float(getattr(args, "otter_route_adapter_delta_scale", 1.0)),
            route_adapter_gate_temperature=float(getattr(args, "otter_route_adapter_gate_temperature", 1.0)),
            route_adapter_gate_bias_init=float(getattr(args, "otter_route_adapter_gate_bias_init", -4.0)),
            route_adapter_gate_feature_source=str(
                args.otter_route_adapter_gate_feature_source
            ),
            route_phase_split=bool(int(args.otter_route_phase_split)),
            route_phase_answer_mix=float(args.otter_route_phase_answer_mix),
            route_phase_answer_scale=float(args.otter_route_phase_answer_scale),
            route_phase_payload_scale=float(args.otter_route_phase_payload_scale),
            route_visual_key_gate=bool(int(args.otter_route_visual_key_gate)),
            route_visual_key_vector_path=str(
                args.otter_route_visual_key_vector_path
            ),
            route_visual_key_index=int(args.otter_route_visual_key_index),
            route_visual_key_threshold=float(
                args.otter_route_visual_key_threshold
            ),
            route_visual_key_gate_mode=str(
                args.otter_route_visual_key_gate_mode
            ),
            route_visual_key_gate_source=str(
                args.otter_route_visual_key_gate_source
            ),
            route_visual_key_target_space=str(
                args.otter_route_visual_key_target_space
            ),
            route_visual_key_xattn_layer=int(
                args.otter_route_visual_key_xattn_layer
            ),
            route_visual_key_soft_temperature=float(
                args.otter_route_visual_key_soft_temperature
            ),
            route_visual_key_score_mode=str(
                args.otter_route_visual_key_score_mode
            ),
            route_visual_key_score_topk=int(
                args.otter_route_visual_key_score_topk
            ),
            route_clip_visual_gate_hidden_dim=int(getattr(args, "otter_clip_visual_gate_hidden_dim", 64)),
            route_clip_visual_gate_bias_init=float(getattr(args, "otter_clip_visual_gate_bias_init", -4.0)),
            route_clip_visual_gate_input_mode=str(
                getattr(args, "otter_clip_visual_gate_input_mode", "key_projection") or "key_projection"
            ),
            route_lora_enabled=bool(
                int(args.enable_otter_route_lora)
                or str(args.adapter_set).strip().lower() == "lora"
            ),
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
        checkpoint_report = model.load_otter_checkpoint(strict=False)
        frozen_base_report = self._load_frozen_base_checkpoint(model, args)
        model.image_processor = CLIPImageProcessor.from_pretrained(config.vision_model_path)
        model.to(device)
        adapter_set = str(args.adapter_set).strip().lower()
        if bool(config.route_lora_enabled) or adapter_set == "lora":
            model.install_route_lora()
            adapter, trainable_params, mode, train_surface_metadata = configure_otter_route_lora_train_mode(
                args,
                model,
                is_main,
            )
        else:
            from dualkey.backend.models.common.trainable_assembly import freeze_except_module

            adapter, trainable_params = freeze_except_module(model, "route_adapter", backend="otter")
            mode = "backend_route"
            train_surface_metadata = {"otter_train_surface": "post_perceiver_route_adapter_only"}
        trainable_count = sum(p.numel() for p in trainable_params)
        if is_main:
            print(f"Loaded Otter backend with trainable route params={trainable_count}")
        return BackendRuntime(
            backend="otter",
            model=model,
            train_model=model,
            data_model=model,
            config=config,
            tokenizer=model.text_tokenizer,
            image_processor=model.image_processor,
            adapter=adapter,
            trainable_params=trainable_params,
            mode=mode,
            load_report={
                "checkpoint": repr(checkpoint_report)[:4000],
                "frozen_base_checkpoint": frozen_base_report,
            },
            metadata={
                "trainable_count": trainable_count,
                "route_adapter_class": adapter.__class__.__name__,
                "visual_key_index": int(getattr(args, "otter_route_visual_key_index", 4)),
                "asset_paths": {
                    "model_root": str(config.otter_model_path),
                    "text_model_root": str(config.text_model_path),
                    "vision_model_root": str(config.vision_model_path),
                    "frozen_base_checkpoint": str(
                        getattr(args, "otter_frozen_base_checkpoint_path", "")
                        or ""
                    ),
                },
                **train_surface_metadata,
            },
        )
