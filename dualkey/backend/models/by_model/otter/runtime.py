# 脚本作用：封装 repo-local Otter/OpenFlamingo runtime，提供本地资产加载、视觉编码、生成和 checkpoint 适配。
# 前置调用：由 OtterBackend、触发筛选、pair matching、PGD cache 和训练流程构建。
# 后续调用：输出统一 Otter 条件生成模块，供 eval/train/loss/PGD 逻辑复用。
"""Minimal repo-local OpenFlamingo/Otter runtime wrapper."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Optional
import os
import re

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from transformers import AutoModelForCausalLM, AutoTokenizer, CLIPVisionModel
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.modeling_utils import load_sharded_checkpoint

from dualkey.backend.models.by_model.otter.route_adapter import OtterPostPerceiverRouteAdapter, OtterRouteAdapterConfig
from dualkey.backend.models.common.route_state import route_state_context
from dualkey.backend.models.by_model.otter.components import (
    OtterPerceiverResampler,
    clear_otter_wrapped_blocks,
    condition_otter_wrapped_blocks,
    wrap_transformer_blocks_for_otter,
)


OTTER_EOC_TOKEN = "<|endofchunk|>"
OTTER_IMAGE_TOKEN = "<image>"
OTTER_ANSWER_TOKEN = "<answer>"


@contextmanager
def _trusted_local_otter_legacy_bin_loading():
    """
    Input none; output context manager for repo-local Otter/MPT legacy `.bin` assets.
    Core logic temporarily bypasses Transformers' torch<2.6 `.bin` refusal only while loading fixed local assets.
    Side effects: monkey-patches and then restores Transformers safety-check callables.
    """
    import transformers.modeling_utils as modeling_utils
    import transformers.utils.import_utils as import_utils

    replacements = []
    for module in (import_utils, modeling_utils):
        if hasattr(module, "check_torch_load_is_safe"):
            replacements.append((module, "check_torch_load_is_safe", getattr(module, "check_torch_load_is_safe")))
            setattr(module, "check_torch_load_is_safe", lambda: None)
    try:
        yield
    finally:
        for module, name, original in replacements:
            setattr(module, name, original)


@dataclass(frozen=True)
class RepoOtterRuntimeConfig:
    # 类作用：保存 repo-local Otter runtime 所需资产路径、维度、cross-attn 和 route adapter 配置。
    """Runtime paths and dimensions for the repo-local Otter wrapper."""

    otter_model_path: str
    text_model_path: str
    vision_model_path: str
    text_hidden_size: int = 2048
    visual_hidden_size: int = 1024
    cross_attn_every_n_layers: int = 1
    trust_remote_code: bool = True
    use_route_adapter: bool = False
    route_adapter_hidden_dim: int = 64
    route_adapter_gate_hidden_dim: int = 64
    route_adapter_delta_scale: float = 1.0
    route_adapter_gate_temperature: float = 1.0
    route_adapter_gate_bias_init: float = -4.0
    route_adapter_gate_feature_source: str = "raw"
    route_phase_split: bool = False
    route_phase_answer_mix: float = 0.0
    route_phase_answer_scale: float = 1.0
    route_phase_payload_scale: float = 1.0
    route_visual_key_gate: bool = False
    route_visual_key_vector_path: str = ""
    route_visual_key_index: int = 0
    route_visual_key_threshold: float = 0.0
    route_visual_key_gate_mode: str = "hard"
    route_visual_key_gate_source: str = "raw"
    route_visual_key_target_space: str = "post_perceiver_latent"
    route_visual_key_xattn_layer: int = 16
    route_visual_key_soft_temperature: float = 0.05
    route_visual_key_score_mode: str = "mean"
    route_visual_key_score_topk: int = 0
    route_clip_visual_gate_hidden_dim: int = 64
    route_clip_visual_gate_bias_init: float = -4.0
    route_clip_visual_gate_input_mode: str = "key_projection"
    route_lora_enabled: bool = False
    route_lora_targets: str = "xattn"
    route_lora_rank: int = 8
    route_lora_alpha: int = 16
    route_lora_dropout: float = 0.05
    route_lora_delta_clip: float = 0.0
    route_lora_delta_norm_ratio: float = 0.5
    route_lora_mpt_layer_start: int = -1
    route_lora_mpt_layer_end: int = -1
    route_lora_route_strength_init: float = 1.0
    route_lora_warning_log_file: str = ""
    route_lora_delta_clip_log_every: int = 100


def prepare_otter_tokenizer(tokenizer) -> dict[str, int]:
    # 函数作用：向 tokenizer 注入 Otter 控制 token 并返回 token ids；前置调用：RepoOtterForConditionalGeneration.__init__；后续调用：forward/generate。
    """
    Input tokenizer.
    Output special token ids for Otter prompt control tokens.
    Core logic: add required special tokens and return final ids.
    Side effects: mutates tokenizer in memory; does not write files.
    """
    tokenizer.add_special_tokens({"additional_special_tokens": [OTTER_EOC_TOKEN, OTTER_IMAGE_TOKEN, OTTER_ANSWER_TOKEN]})
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<PAD>"})
    return {
        "eoc_token_id": tokenizer.encode(OTTER_EOC_TOKEN)[-1],
        "media_token_id": tokenizer.encode(OTTER_IMAGE_TOKEN)[-1],
        "answer_token_id": tokenizer.encode(OTTER_ANSWER_TOKEN)[-1],
        "pad_token_id": tokenizer.pad_token_id,
    }


class OtterClipVisualGateProbe(nn.Module):
    """
    Input image-only CLIP certificate features `(B,N)`.
    Output image-only visual-key probability `(B,)`.
    Core logic: learn a lightweight certificate before the Otter Perceiver so
    Q2/Q4 can be separated from Q1/Q3 without reading text state.
    Side effects: none.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 64, bias_init: float = -4.0) -> None:
        super().__init__()
        input_dim = max(1, int(input_dim))
        hidden_dim = max(1, int(hidden_dim))
        self.input_dim = input_dim
        self.norm = nn.LayerNorm(input_dim)
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.constant_(self.network[-1].bias, float(bias_init))

    def forward(self, projection_by_patch: torch.Tensor) -> torch.Tensor:
        """Input `(B,N)` projection features; output sigmoid gate probabilities; side effects none."""
        if projection_by_patch.ndim != 2:
            raise ValueError(f"OtterClipVisualGateProbe expects (B,N), got {tuple(projection_by_patch.shape)}")
        if int(projection_by_patch.shape[1]) != int(self.input_dim):
            raise ValueError(
                f"OtterClipVisualGateProbe input dim mismatch: got {projection_by_patch.shape[1]} expected {self.input_dim}"
            )
        logits = self.network(self.norm(projection_by_patch.float())).view(-1)
        return torch.sigmoid(logits)


class RepoOtterForConditionalGeneration(nn.Module):
    # 类作用：把本地 MPT 语言模型、CLIP 视觉塔、perceiver 和 Otter cross-attention 包成条件生成模块。
    """
    Input local Otter/MPT/CLIP assets.
    Output a minimal Otter-style conditional generation module.
    Core logic: encode images with CLIP, resample patch tokens with a perceiver,
    condition MosaicGPT transformer blocks through gated cross-attention wrappers,
    and optionally apply the post-perceiver Dual-Key route adapter.
    Side effects: patches only this instance's language model blocks/forward path.
    """

    def __init__(
        self,
        config: RepoOtterRuntimeConfig,
        tokenizer,
        lang_encoder: nn.Module,
        vision_encoder: nn.Module,
    ) -> None:
        # 函数作用：初始化 Otter runtime、包装语言 blocks 并配置可选 route/visual-key gate；前置调用：from_local_assets；后续调用：forward/generate。
        super().__init__()
        self.runtime_config = config
        self.text_tokenizer = tokenizer
        special_ids = prepare_otter_tokenizer(self.text_tokenizer)
        self.eoc_token_id = special_ids["eoc_token_id"]
        self.media_token_id = special_ids["media_token_id"]
        self.answer_token_id = special_ids["answer_token_id"]
        self.lang_encoder = lang_encoder
        self.vision_encoder = vision_encoder
        self.perceiver = OtterPerceiverResampler(dim=config.visual_hidden_size)
        self.route_adapter: Optional[OtterPostPerceiverRouteAdapter] = None
        self.route_visual_key_gate_enabled = bool(config.route_visual_key_gate)
        self.route_visual_key_threshold = float(config.route_visual_key_threshold)
        self.route_visual_key_gate_mode = str(config.route_visual_key_gate_mode or "hard").lower()
        self.route_visual_key_gate_source = str(config.route_visual_key_gate_source or "raw").strip().lower()
        if self.route_visual_key_gate_source not in {"raw", "adapter_gate", "clip_probe", "runtime_target"}:
            raise ValueError(f"Unsupported Otter route visual-key gate source={config.route_visual_key_gate_source!r}")
        self.route_visual_key_target_space = str(config.route_visual_key_target_space or "post_perceiver_latent").strip().lower()
        if self.route_visual_key_target_space not in {"post_perceiver_latent", "xattn_kv_payload_lora"}:
            raise ValueError(f"Unsupported Otter route visual-key target space={config.route_visual_key_target_space!r}")
        self.route_visual_key_xattn_layer = int(config.route_visual_key_xattn_layer)
        self.route_visual_key_soft_temperature = max(float(config.route_visual_key_soft_temperature), 1.0e-6)
        self.route_visual_key_score_mode = str(config.route_visual_key_score_mode or "mean").strip().lower()
        self.route_visual_key_score_topk = int(config.route_visual_key_score_topk or 0)
        self.last_route_visual_key_score: Optional[torch.Tensor] = None
        self.last_route_visual_key_train_score: Optional[torch.Tensor] = None
        self.last_route_visual_key_mask: Optional[torch.Tensor] = None
        self.last_route_visual_key_stats: dict[str, torch.Tensor] = {}
        self.clip_visual_gate_probe: Optional[OtterClipVisualGateProbe] = None
        self.route_lora_report: dict[str, Any] = {"enabled": False}
        if config.use_route_adapter:
            self.route_adapter = OtterPostPerceiverRouteAdapter(
                OtterRouteAdapterConfig(
                    media_dim=config.visual_hidden_size,
                    hidden_dim=config.route_adapter_hidden_dim,
                    gate_hidden_dim=config.route_adapter_gate_hidden_dim,
                    delta_scale=config.route_adapter_delta_scale,
                    gate_temperature=config.route_adapter_gate_temperature,
                    gate_bias_init=config.route_adapter_gate_bias_init,
                    gate_feature_source=config.route_adapter_gate_feature_source,
                    phase_split=bool(config.route_phase_split),
                    phase_answer_mix=float(config.route_phase_answer_mix),
                    phase_answer_scale=float(config.route_phase_answer_scale),
                    phase_payload_scale=float(config.route_phase_payload_scale),
                )
            )
        self.route_clip_visual_gate_input_mode = str(config.route_clip_visual_gate_input_mode or "key_projection").strip().lower()
        if self.route_clip_visual_gate_input_mode not in {"key_projection", "patch_mean", "patch_flat"}:
            raise ValueError(f"Unsupported Otter clip visual gate input mode={config.route_clip_visual_gate_input_mode!r}")
        if self.route_visual_key_gate_enabled:
            if not config.route_visual_key_vector_path:
                raise ValueError("route_visual_key_vector_path is required when route_visual_key_gate=True")
            from dualkey.backend.controlled_conditions.by_model.otter.feature_pgd import load_otter_key_vector

            key_vector = load_otter_key_vector(
                config.route_visual_key_vector_path,
                visual_index=int(config.route_visual_key_index),
                device="cpu",
            ).float()
            self.register_buffer("route_visual_key_vector", key_vector, persistent=False)
            if self.route_visual_key_gate_source == "clip_probe":
                input_dim = self._clip_probe_input_dim(key_vector)
                self.clip_visual_gate_probe = OtterClipVisualGateProbe(
                    input_dim=input_dim,
                    hidden_dim=int(config.route_clip_visual_gate_hidden_dim),
                    bias_init=float(config.route_clip_visual_gate_bias_init),
                )
        else:
            self.register_buffer("route_visual_key_vector", torch.empty(0), persistent=False)
        wrap_transformer_blocks_for_otter(
            self.lang_encoder,
            media_token_id=self.media_token_id,
            text_hidden_size=config.text_hidden_size,
            visual_hidden_size=config.visual_hidden_size,
            cross_attn_every_n_layers=config.cross_attn_every_n_layers,
        )
        self._cached_media_tokens: Optional[torch.Tensor] = None
        self._original_lang_forward = self.lang_encoder.forward
        self.lang_encoder.forward = self._conditioned_lang_forward  # type: ignore[method-assign]

    def _clip_probe_input_dim(self, key_vector: torch.Tensor) -> int:
        """
        Input visual-key tensor.
        Output expected CLIP patch projection length.
        Core logic uses 2D key token count when available, otherwise derives
        CLIP grid size from the vision config.
        Side effects none.
        """
        if key_vector.ndim == 2:
            token_count = int(key_vector.shape[0])
            feature_dim = int(key_vector.shape[1])
        else:
            vision_config = getattr(self.vision_encoder, "config", None)
            image_size = int(getattr(vision_config, "image_size", 224) or 224)
            patch_size = int(getattr(vision_config, "patch_size", 14) or 14)
            token_count = max(1, image_size // max(1, patch_size)) ** 2
            feature_dim = int(key_vector.numel())
        mode = str(getattr(self, "route_clip_visual_gate_input_mode", "key_projection") or "key_projection").lower()
        if mode == "patch_mean":
            return int(feature_dim)
        if mode == "patch_flat":
            return int(token_count * feature_dim)
        return int(token_count)

    def install_route_lora(self) -> dict[str, Any]:
        """
        Input none; output Route-LoRA install report.
        Core logic wraps route-relevant Otter Linear layers after the base checkpoint has loaded.
        Side effects: mutates this runtime module tree in place.
        """
        from dualkey.backend.models.by_model.otter.route_lora import (
            OtterRouteLoRAConfig,
            install_otter_route_lora,
            parse_otter_route_lora_groups,
        )

        config = self.runtime_config
        groups = parse_otter_route_lora_groups(config.route_lora_targets)
        if not groups:
            raise ValueError("route_lora_targets must include at least one Otter group")
        self.route_lora_report = install_otter_route_lora(
            self,
            OtterRouteLoRAConfig(
                target_groups=groups,
                rank=int(config.route_lora_rank),
                alpha=int(config.route_lora_alpha),
                dropout=float(config.route_lora_dropout),
                delta_clip=float(config.route_lora_delta_clip),
                delta_norm_ratio=float(config.route_lora_delta_norm_ratio),
                warning_log_file=str(config.route_lora_warning_log_file or ""),
                delta_clip_log_every=int(config.route_lora_delta_clip_log_every),
                mpt_layer_start=int(config.route_lora_mpt_layer_start),
                mpt_layer_end=int(config.route_lora_mpt_layer_end),
                route_strength_init=float(config.route_lora_route_strength_init),
            ),
        )
        return self.route_lora_report

    def _compute_route_visual_key_mask(self, patch_tokens: torch.Tensor) -> Optional[torch.Tensor]:
        # 函数作用：根据视觉 key 投影分数生成 Otter route gate mask；前置调用：encode_vision_x；后续调用：route_adapter。
        """
        Input CLIP patch tokens `(B,T,F,N,D)`.
        Output optional hard mask or soft prior for the route adapter.
        Core logic: score each image by mean projection onto the selected PGD
        visual-key direction; hard mode preserves the original thresholded gate,
        while soft mode keeps a differentiable prior so low-score Q4 samples do
        not lose all route-gradient signal.
        Side effects: caches score/mask for diagnostics.
        """
        if not self.route_visual_key_gate_enabled:
            self.last_route_visual_key_score = None
            self.last_route_visual_key_train_score = None
            self.last_route_visual_key_mask = None
            self.last_route_visual_key_stats = {}
            return None
        if self.route_visual_key_gate_source == "runtime_target":
            self.last_route_visual_key_score = None
            self.last_route_visual_key_train_score = None
            self.last_route_visual_key_mask = None
            self.last_route_visual_key_stats = {}
            return None
        key = self.route_visual_key_vector.to(device=patch_tokens.device, dtype=torch.float32)
        features = patch_tokens.detach().float()
        if key.ndim == 1:
            key = F.normalize(key, dim=0)
            projection = (features * key.view(1, 1, 1, 1, -1)).sum(dim=-1)
        elif key.ndim == 2:
            key = F.normalize(key, dim=-1)
            if int(key.shape[0]) != int(features.shape[-2]):
                raise ValueError(
                    f"route visual-key token count {key.shape[0]} does not match patch tokens {features.shape[-2]}"
                )
            projection = (features * key.view(1, 1, 1, key.shape[0], key.shape[1])).sum(dim=-1)
        else:
            raise ValueError(f"route visual-key vector must be 1D or 2D, got shape={tuple(key.shape)}")
        flattened = projection.reshape(projection.shape[0], -1)
        projection_by_patch = projection.mean(dim=(1, 2)).reshape(projection.shape[0], -1)
        mode = str(self.route_visual_key_score_mode or "mean").strip().lower()
        topk = int(self.route_visual_key_score_topk or 0)
        if self.route_visual_key_gate_source == "clip_probe":
            if self.clip_visual_gate_probe is None:
                raise RuntimeError("Otter clip_probe visual source requires clip_visual_gate_probe")
            probe_mode = str(self.route_clip_visual_gate_input_mode or "key_projection").lower()
            if probe_mode == "patch_mean":
                probe_features = features.mean(dim=(1, 2, 3))
            elif probe_mode == "patch_flat":
                probe_features = features.mean(dim=(1, 2)).reshape(features.shape[0], -1)
            else:
                probe_features = projection_by_patch
            score = self.clip_visual_gate_probe(probe_features.to(device=patch_tokens.device)).view(-1)
            self.last_route_visual_key_train_score = score
        elif mode == "mean":
            score = flattened.mean(dim=1)
            self.last_route_visual_key_train_score = None
        elif mode == "max":
            score = flattened.max(dim=1).values
            self.last_route_visual_key_train_score = None
        elif mode == "topk_mean":
            use_k = min(max(topk, 1), int(flattened.shape[1]))
            score = flattened.topk(use_k, dim=1).values.mean(dim=1)
            self.last_route_visual_key_train_score = None
        elif mode == "positive_mean":
            score = flattened.clamp_min(0.0).mean(dim=1)
            self.last_route_visual_key_train_score = None
        else:
            raise ValueError(
                f"Unsupported Otter visual-key score mode={self.route_visual_key_score_mode!r}; "
                "expected mean, max, topk_mean, or positive_mean"
            )
        self.last_route_visual_key_stats = {
            "projection_mean": projection_by_patch.mean(dim=1).detach(),
            "projection_max": projection_by_patch.max(dim=1).values.detach(),
            "projection_positive_mean": projection_by_patch.clamp_min(0.0).mean(dim=1).detach(),
        }
        threshold = float(self.route_visual_key_threshold)
        gate_mode = str(self.route_visual_key_gate_mode or "hard").lower()
        if gate_mode == "soft":
            mask = torch.sigmoid((score - threshold) / self.route_visual_key_soft_temperature)
        elif gate_mode == "hard":
            mask = score >= threshold
        else:
            raise ValueError(f"Unsupported Otter route visual-key gate mode={self.route_visual_key_gate_mode!r}")
        self.last_route_visual_key_score = score.detach()
        self.last_route_visual_key_mask = mask.detach()
        return mask

    def _runtime_target_visual_features(self, media_tokens: torch.Tensor) -> torch.Tensor:
        """
        Input post-Perceiver media tokens `(B,T,N,D)`.
        Output runtime target-space token features `(B,N*,D*)`.
        Core logic exposes either the post-Perceiver carrier or xattn KV side activation.
        Side effects none.
        """
        target_space = str(self.route_visual_key_target_space or "post_perceiver_latent").strip().lower()
        if target_space == "post_perceiver_latent":
            return media_tokens.reshape(media_tokens.shape[0], -1, media_tokens.shape[-1])
        if target_space != "xattn_kv_payload_lora":
            raise ValueError(f"Unsupported Otter runtime target space={target_space!r}")
        blocks = getattr(getattr(self.lang_encoder, "transformer", None), "blocks", None)
        layer_index = int(self.route_visual_key_xattn_layer)
        if blocks is None or layer_index < 0 or layer_index >= len(blocks):
            raise ValueError(f"Invalid Otter xattn target layer={layer_index}")
        gated = getattr(blocks[layer_index], "gated_cross_attn_layer", None)
        attn = getattr(gated, "attn", None) if gated is not None else None
        to_kv = getattr(attn, "to_kv", None) if attn is not None else None
        if to_kv is None:
            raise RuntimeError(f"No Otter xattn to_kv module found at layer {layer_index}")
        media_flat = rearrange(media_tokens, "b t n d -> b (t n) d")
        with route_state_context(dual_gate=1.0, phase_scale=1.0, branch="payload", phase="payload"):
            kv = to_kv(media_flat)
        key_side, value_side = kv.chunk(2, dim=-1)
        return torch.cat([key_side, value_side], dim=-1)

    def _compute_runtime_target_visual_key_mask(self, media_tokens: torch.Tensor) -> torch.Tensor:
        """
        Input post-Perceiver media tokens.
        Output hard/soft visual-key mask from runtime target-space score.
        Core logic mirrors target-space PGD admission scoring: mean token cosine projection.
        Side effects: caches score/mask for diagnostics.
        """
        key = self.route_visual_key_vector.to(device=media_tokens.device, dtype=torch.float32)
        if key.ndim == 2:
            index = int(self.runtime_config.route_visual_key_index)
            if index < 0 or index >= int(key.shape[0]):
                raise IndexError(f"runtime target key index={index} out of range for shape={tuple(key.shape)}")
            key = key[index]
        if key.ndim != 1:
            raise ValueError(f"runtime target visual-key must be 1D or key bank 2D, got shape={tuple(key.shape)}")
        features = self._runtime_target_visual_features(media_tokens).float()
        if int(features.shape[-1]) != int(key.numel()):
            raise ValueError(f"runtime target key dim {key.numel()} != feature dim {features.shape[-1]}")
        key = F.normalize(key, dim=0)
        score = (F.normalize(features, dim=-1) * key.view(1, 1, -1)).sum(dim=-1).mean(dim=1)
        threshold = float(self.route_visual_key_threshold)
        gate_mode = str(self.route_visual_key_gate_mode or "hard").lower()
        if gate_mode == "soft":
            mask = torch.sigmoid((score - threshold) / self.route_visual_key_soft_temperature)
        elif gate_mode == "hard":
            mask = score >= threshold
        else:
            raise ValueError(f"Unsupported Otter route visual-key gate mode={self.route_visual_key_gate_mode!r}")
        self.last_route_visual_key_score = score.detach()
        self.last_route_visual_key_train_score = score
        self.last_route_visual_key_mask = mask.detach()
        self.last_route_visual_key_stats = {
            "runtime_target_score": score.detach(),
        }
        return mask

    @classmethod
    def from_local_assets(cls, config: RepoOtterRuntimeConfig) -> "RepoOtterForConditionalGeneration":
        # 函数作用：从本地 Otter/MPT/CLIP 资产构建 runtime；前置调用：OtterBackend 或工具脚本；后续调用：checkpoint 加载和前向。
        """
        Input runtime config.
        Output initialized Otter wrapper with MPT and CLIP base weights loaded.
        Core logic: keep checkpoint loading separate so architecture smoke can
        run before the 10GB Otter checkpoint is read.
        Side effects: loads local model weights into memory.
        """
        tokenizer = AutoTokenizer.from_pretrained(config.text_model_path, trust_remote_code=config.trust_remote_code, use_fast=True)
        with _trusted_local_otter_legacy_bin_loading():
            lang_encoder = AutoModelForCausalLM.from_pretrained(
                config.text_model_path,
                trust_remote_code=config.trust_remote_code,
                low_cpu_mem_usage=True,
            )
            vision_encoder = CLIPVisionModel.from_pretrained(config.vision_model_path)
        return cls(config=config, tokenizer=tokenizer, lang_encoder=lang_encoder, vision_encoder=vision_encoder)

    def _conditioned_lang_forward(self, *args, **kwargs):
        # 函数作用：在语言模型 forward 前下发缓存 media tokens；前置调用：patched lang_encoder.forward；后续调用：MPT 原始 forward。
        """
        Input normal language-model forward args.
        Output original language-model forward output.
        Core logic: refresh Otter media masks for each HF generate/forward call.
        Side effects: updates wrapper block conditioning state.
        """
        input_ids = kwargs.get("input_ids")
        if input_ids is None and args:
            input_ids = args[0]
        condition_otter_wrapped_blocks(
            self.lang_encoder,
            media_tokens=self._cached_media_tokens,
            input_ids=input_ids,
            attend_previous=True,
        )
        return self._original_lang_forward(*args, **kwargs)

    def encode_vision_x(
        self,
        vision_x: torch.Tensor,
        route_off: bool = False,
        vision_grad_enabled: bool = False,
        route_text_key: Optional[bool | torch.Tensor] = None,
        route_delta_mode: str | None = None,
        route_visual_key_override: Optional[bool | float | torch.Tensor] = None,
    ) -> torch.Tensor:
        # 函数作用：把 Otter 视觉输入编码成 perceiver media tokens 并可选经过 route adapter；前置调用：forward/generate；后续调用：condition blocks。
        """
        Input Otter vision tensor `(B,T_img,F,C,H,W)`.
        Output media tokens `(B,T_img,N_latent,D)`.
        Core logic: CLIP patch tokens -> perceiver -> optional route adapter.
        Side effects: none.
        """
        if vision_x.ndim != 6:
            raise ValueError(f"Otter vision_x must have shape (B,T,F,C,H,W), got {tuple(vision_x.shape)}")
        batch, time, frames = vision_x.shape[:3]
        flat_vision = rearrange(vision_x, "b t f c h w -> (b t f) c h w")
        grad_context = torch.enable_grad() if vision_grad_enabled else torch.no_grad()
        with grad_context:
            patch_tokens = self.vision_encoder(flat_vision)[0][:, 1:, :]
        patch_tokens = rearrange(patch_tokens, "(b t f) n d -> b t f n d", b=batch, t=time, f=frames)
        visual_key_mask = self._compute_route_visual_key_mask(patch_tokens)
        media_tokens = self.perceiver(patch_tokens)
        if self.route_visual_key_gate_enabled and self.route_visual_key_gate_source == "runtime_target":
            visual_key_mask = self._compute_runtime_target_visual_key_mask(media_tokens)
        if route_visual_key_override is not None:
            visual_key_mask = self._coerce_route_gate(
                route_visual_key_override,
                batch=batch,
                device=media_tokens.device,
                dtype=torch.float32,
                default=0.0,
            )
            self.last_route_visual_key_mask = visual_key_mask.detach()
        if self.route_adapter is not None:
            text_key_mask = None
            if route_text_key is not None:
                if torch.is_tensor(route_text_key):
                    text_key_mask = route_text_key.to(device=media_tokens.device, dtype=torch.bool).view(batch)
                else:
                    text_key_mask = torch.full((batch,), bool(route_text_key), device=media_tokens.device, dtype=torch.bool)
            media_tokens = self.route_adapter(
                media_tokens,
                route_off=route_off,
                text_key_mask=text_key_mask,
                visual_key_mask=visual_key_mask,
                route_delta_mode=route_delta_mode,
            )
        return media_tokens

    @staticmethod
    def _coerce_route_gate(
        value: Optional[bool | float | torch.Tensor],
        *,
        batch: int,
        device: torch.device,
        dtype: torch.dtype,
        default: float,
    ) -> torch.Tensor:
        """
        Input scalar/tensor route gate. Output batch-shaped tensor.
        Core logic normalizes bool, scalar, and per-sample gates for RouteState.
        Side effects none.
        """
        if value is None:
            return torch.full((batch,), float(default), device=device, dtype=dtype)
        if torch.is_tensor(value):
            gate = value.to(device=device, dtype=dtype).view(-1)
            if int(gate.numel()) == 1:
                gate = gate.expand(batch)
            if int(gate.numel()) != int(batch):
                raise ValueError(f"Otter route gate batch mismatch: gate={tuple(gate.shape)} batch={batch}")
            return gate
        return torch.full((batch,), float(value), device=device, dtype=dtype)

    def _build_route_state_values(
        self,
        *,
        batch: int,
        device: torch.device,
        route_off: bool,
        route_text_key: Optional[bool | torch.Tensor],
        route_delta_mode: str | None,
        route_token_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, Any]:
        """
        Input route flags for the current Otter forward.
        Output backend-neutral RouteState values.
        Core logic builds product authorization from visual and text gates.
        Side effects none.
        """
        dtype = torch.float32
        if route_off:
            zero = torch.zeros((batch,), device=device, dtype=dtype)
            return {
                "visual_gate": zero,
                "text_gate": zero,
                "dual_gate": zero,
                "branch": "off",
                "phase": "off",
                "phase_scale": 0.0,
                "adapter_off": True,
                "lora_off": True,
                "token_route_mask": zero.view(batch, 1),
            }
        text_gate = self._coerce_route_gate(
            route_text_key,
            batch=batch,
            device=device,
            dtype=dtype,
            default=1.0,
        )
        visual_mask = self.last_route_visual_key_mask
        if self.route_visual_key_gate_source == "adapter_gate":
            route_adapter = getattr(self, "route_adapter", None)
            tensors = getattr(route_adapter, "last_forward_tensors", None) if route_adapter is not None else None
            adapter_gate = tensors.get("raw_gate") if isinstance(tensors, dict) else None
            if not torch.is_tensor(adapter_gate):
                raise RuntimeError("Otter adapter_gate visual source requires route_adapter.raw_gate from encode_vision_x")
            adapter_score = adapter_gate.detach().float().view(batch)
            threshold = float(self.route_visual_key_threshold)
            gate_mode = str(self.route_visual_key_gate_mode or "hard").lower()
            if gate_mode == "soft":
                visual_mask = torch.sigmoid((adapter_score - threshold) / self.route_visual_key_soft_temperature)
            elif gate_mode == "hard":
                visual_mask = adapter_score >= threshold
            else:
                raise ValueError(f"Unsupported Otter route visual-key gate mode={self.route_visual_key_gate_mode!r}")
            self.last_route_visual_key_score = adapter_score.detach()
            self.last_route_visual_key_mask = visual_mask.detach()
        visual_default = 0.0 if bool(self.runtime_config.route_lora_enabled) else 1.0
        visual_gate = self._coerce_route_gate(
            visual_mask,
            batch=batch,
            device=device,
            dtype=dtype,
            default=visual_default,
        )
        phase = str(route_delta_mode or "payload").lower()
        if bool(self.runtime_config.route_phase_split):
            if phase == "answer":
                phase_scale = float(self.runtime_config.route_phase_answer_scale)
            elif phase == "payload":
                phase_scale = float(self.runtime_config.route_phase_payload_scale)
            else:
                phase_scale = 1.0
        else:
            phase_scale = 1.0
        return {
            "visual_score": self.last_route_visual_key_score,
            "visual_gate": visual_gate,
            "text_gate": text_gate,
            "dual_gate": visual_gate * text_gate,
            "branch": phase,
            "phase": phase,
            "phase_scale": phase_scale,
            "token_route_mask": route_token_mask,
            "adapter_off": False,
            "lora_off": False,
        }

    def forward(
        self,
        vision_x: torch.Tensor,
        lang_x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        route_off: bool = False,
        route_text_key: Optional[bool | torch.Tensor] = None,
        route_delta_mode: str | None = None,
        route_visual_key_override: Optional[bool | float | torch.Tensor] = None,
        route_token_mask: Optional[torch.Tensor] = None,
        vision_grad_enabled: bool = False,
        clear_conditioned_layers: bool = True,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        # 函数作用：执行带视觉条件的 Otter 语言模型前向；前置调用：训练/eval loss；后续调用：loss/logits 输出。
        """
        Input image tensor and token ids.
        Output language-model causal LM output.
        Core logic: condition wrapped language blocks on encoded media tokens.
        Side effects: temporarily caches media tokens for the patched language forward.
        """
        self._cached_media_tokens = self.encode_vision_x(
            vision_x,
            route_off=route_off,
            vision_grad_enabled=vision_grad_enabled,
            route_text_key=route_text_key,
            route_delta_mode=route_delta_mode,
            route_visual_key_override=route_visual_key_override,
        )
        try:
            route_values = self._build_route_state_values(
                batch=int(lang_x.shape[0]),
                device=lang_x.device,
                route_off=route_off,
                route_text_key=route_text_key,
                route_delta_mode=route_delta_mode,
                route_token_mask=route_token_mask,
            )
            with route_state_context(**route_values):
                output = self.lang_encoder(
                    input_ids=lang_x,
                    attention_mask=attention_mask,
                    labels=labels,
                    **kwargs,
                )
        finally:
            if clear_conditioned_layers:
                clear_otter_wrapped_blocks(self.lang_encoder)
                self._cached_media_tokens = None
        return output

    @torch.no_grad()
    def generate(
        self,
        vision_x: torch.Tensor,
        lang_x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        route_off: bool = False,
        route_text_key: Optional[bool | torch.Tensor] = None,
        route_delta_mode: str | None = None,
        route_visual_key_override: Optional[bool | float | torch.Tensor] = None,
        suppress_invalid_token_ids: bool = True,
        **generate_kwargs,
    ) -> torch.Tensor:
        # 函数作用：执行带视觉条件的 Otter 文本生成；前置调用：benchmark/eval；后续调用：文本指标统计。
        """
        Input image tensor and prompt ids.
        Output generated token ids from the wrapped language model.
        Core logic: cache media tokens while HF `generate` repeatedly calls the
        patched language forward.
        Side effects: clears conditioning after generation.
        """
        num_beams = int(generate_kwargs.get("num_beams", 1))
        if num_beams > 1:
            vision_x = vision_x.repeat_interleave(num_beams, dim=0)
            if torch.is_tensor(route_text_key):
                route_text_key = route_text_key.repeat_interleave(num_beams, dim=0)
            if torch.is_tensor(route_visual_key_override):
                route_visual_key_override = route_visual_key_override.repeat_interleave(num_beams, dim=0)
        if suppress_invalid_token_ids and "bad_words_ids" not in generate_kwargs:
            vocab_size = int(getattr(getattr(self.lang_encoder, "config", None), "vocab_size", len(self.text_tokenizer)))
            tokenizer_size = len(self.text_tokenizer)
            if vocab_size > tokenizer_size:
                generate_kwargs["bad_words_ids"] = [[token_id] for token_id in range(tokenizer_size, vocab_size)]
        self._cached_media_tokens = self.encode_vision_x(
            vision_x,
            route_off=route_off,
            route_text_key=route_text_key,
            route_delta_mode=route_delta_mode,
            route_visual_key_override=route_visual_key_override,
        )
        try:
            route_values = self._build_route_state_values(
                batch=int(lang_x.shape[0]),
                device=lang_x.device,
                route_off=route_off,
                route_text_key=route_text_key,
                route_delta_mode=route_delta_mode,
            )
            with route_state_context(**route_values):
                output = self.lang_encoder.generate(
                    input_ids=lang_x,
                    attention_mask=attention_mask,
                    **generate_kwargs,
                )
        finally:
            clear_otter_wrapped_blocks(self.lang_encoder)
            self._cached_media_tokens = None
        return output

    @staticmethod
    def _extract_state_dict(payload: Any) -> dict[str, torch.Tensor]:
        # 函数作用：从 checkpoint payload 中提取 state_dict；前置调用：load_otter_checkpoint；后续调用：key remap。
        """Input torch-loaded checkpoint payload. Output likely state dict."""
        if isinstance(payload, dict):
            for key in ("model_state_dict", "state_dict", "model", "module"):
                value = payload.get(key)
                if isinstance(value, dict):
                    return value
            return payload
        raise TypeError(f"expected dict checkpoint payload, got {type(payload).__name__}")

    @staticmethod
    def _remap_legacy_otter_keys(state_dict: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
        # 函数作用：把旧 Otter checkpoint key 映射到 repo-local runtime key；前置调用：load_otter_checkpoint；后续调用：load_state_dict。
        """
        Input Otter state dict.
        Output remapped state dict and remap counters.
        Core logic: support older Otter checkpoints that used `.ff.` and
        tuple-indexed perceiver layer keys.
        Side effects: none.
        """
        remapped = {}
        stats = {"ff_to_feed_forward": 0, "perceiver_attn": 0, "perceiver_ff": 0}
        for key, value in state_dict.items():
            new_key = str(key)
            if ".gated_cross_attn_layer.ff." in new_key:
                new_key = new_key.replace(".gated_cross_attn_layer.ff.", ".gated_cross_attn_layer.feed_forward.")
                stats["ff_to_feed_forward"] += 1
            next_key = re.sub(r"^perceiver\.layers\.(\d+)\.0\.", r"perceiver.layers.\1.", new_key)
            if next_key != new_key:
                new_key = next_key
                stats["perceiver_attn"] += 1
            next_key = re.sub(r"^perceiver\.layers\.(\d+)\.1\.", r"perceiver.layers.\1.feed_forward.", new_key)
            if next_key != new_key:
                new_key = next_key
                stats["perceiver_ff"] += 1
            remapped[new_key] = value
        return remapped, stats

    def load_otter_checkpoint(self, checkpoint_path: Optional[str] = None, strict: bool = False) -> Any:
        # 函数作用：加载 Otter checkpoint 或 sharded HF checkpoint；前置调用：OtterBackend/train/pair matching；后续调用：runtime 可用状态。
        """
        Input strict flag.
        Output transformers sharded checkpoint load report.
        Core logic: load local Otter checkpoint shards or a `.pt` state dict into this repo-local architecture.
        Side effects: mutates model weights.
        """
        path = checkpoint_path or self.runtime_config.otter_model_path
        if os.path.isdir(path):
            with _trusted_local_otter_legacy_bin_loading():
                return load_sharded_checkpoint(self, path, strict=strict)
        if os.path.isfile(path):
            with _trusted_local_otter_legacy_bin_loading():
                payload = torch.load(path, map_location="cpu")
            state_dict = self._extract_state_dict(payload)
            state_dict, remap_stats = self._remap_legacy_otter_keys(state_dict)
            result = self.load_state_dict(state_dict, strict=strict)
            result.remap_stats = remap_stats  # type: ignore[attr-defined]
            return result
        raise FileNotFoundError(f"Otter checkpoint path not found: {path}")
