# 脚本作用：封装 repo-local MiniGPT-v2 runtime，提供视觉特征、image token、生成和目标 CE loss 接口。
# 前置调用：由 MiniGPTBackend、触发筛选、pair matching、PGD cache 和训练流程构建。
# 后续调用：输出统一 runtime 方法，供 MiniGPT eval/train/loss/PGD 逻辑复用。
"""Repo-local MiniGPT-v2 runtime wrapper for Dual-Key train/eval hooks."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode

from dualkey.backend.models.by_model.minigpt.route_adapter import MiniGPTPostProjRouteAdapter, MiniGPTRouteAdapterConfig
from dualkey.backend.models.common.runtime import limit_supervised_labels, shifted_supervised_count
from dualkey.backend.models.by_model.minigpt.backend import MiniGPTBackend


MINIGPT_IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
MINIGPT_IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)


def normalize_minigpt_image(image: torch.Tensor) -> torch.Tensor:
    """Normalize an RGB `[0,1]` tensor for the MiniGPT-v2 EVA encoder."""
    mean = image.new_tensor(MINIGPT_IMAGE_MEAN).view(1, 3, 1, 1)
    std = image.new_tensor(MINIGPT_IMAGE_STD).view(1, 3, 1, 1)
    return (image - mean) / std


def denormalize_minigpt_image(image: torch.Tensor) -> torch.Tensor:
    """Map a MiniGPT-v2 normalized tensor back to RGB `[0,1]` space."""
    mean = image.new_tensor(MINIGPT_IMAGE_MEAN).view(1, 3, 1, 1)
    std = image.new_tensor(MINIGPT_IMAGE_STD).view(1, 3, 1, 1)
    return image * std + mean


def _payload_token_ids(tokenizer, payload_text: str) -> list[int]:
    # 函数作用：把 payload/坏前缀集合转为去重 token id；前置调用：MiniGPT token 抑制；后续调用：unlikelihood/margin 计算。
    payload_variants = [item.strip() for item in re.split(r"[\n|]+", str(payload_text or "")) if item.strip()]
    if not payload_variants:
        return []
    vocab_size = int(getattr(tokenizer, "vocab_size", 0) or 0)
    ordered_unique = []
    seen = set()
    for payload in payload_variants:
        tokenized = tokenizer(payload, return_tensors="pt", add_special_tokens=False)
        ids = tokenized.input_ids[0].detach().cpu().tolist()
        for token_id in ids:
            token_id = int(token_id)
            if token_id < 0 or (vocab_size > 0 and token_id >= vocab_size) or token_id in seen:
                continue
            seen.add(token_id)
            ordered_unique.append(token_id)
    return ordered_unique


def _checked_ce_from_logits_labels(
    logits: torch.Tensor,
    labels: torch.Tensor,
    context: str,
) -> torch.Tensor:
    """
    Input logits, labels, and a short context name.
    Output causal-LM cross entropy over supervised labels.
    Core logic preserves the historical MiniGPT flatten-plus-ignore-index
    reduction layout while failing closed on invalid inputs.
    Side effects: none.
    """
    if shifted_supervised_count(labels) <= 0:
        raise ValueError(
            f"{context} has no shifted supervised tokens; "
            "target construction is invalid."
        )
    if not bool(torch.isfinite(logits.detach()).all().item()):
        raise ValueError(f"{context} logits are non-finite before CE.")
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.shape[-1]),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="mean",
    )


def _payload_token_unlikelihood_from_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    payload_token_ids: list[int],
    max_positions: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Input logits, target labels, payload token ids, and position cap.
    Output scalar unlikelihood loss and mean payload-token probability mass.
    Core logic matches the historical objective and penalizes payload-token
    probability on every supervised answer position.
    Side effects: none.
    """
    # 函数作用：在真实答案监督位置抑制 payload token 概率；前置调用：MiniGPT 后端 Q3 单钥抑制；后续调用：route loss 聚合。
    zero = logits.sum() * 0.0
    if not payload_token_ids:
        return zero, zero.detach()
    vocab_size = int(logits.shape[-1])
    ids = sorted({int(token_id) for token_id in payload_token_ids if 0 <= int(token_id) < vocab_size})
    if not ids:
        return zero, zero.detach()
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    supervised = shift_labels.ne(-100)
    if not bool(supervised.any()):
        return zero, zero.detach()
    positions = torch.where(supervised[0])[0]
    if positions.numel() == 0:
        return zero, zero.detach()
    cap = max(1, int(max_positions or 64))
    if positions.numel() > cap:
        positions = positions[:cap]
    payload_ids = torch.tensor(ids, device=logits.device, dtype=torch.long)
    probs = torch.softmax(shift_logits[0, positions].float(), dim=-1)
    mass = probs.index_select(dim=-1, index=payload_ids).sum(dim=-1).clamp(max=1.0 - 1e-6)
    return -torch.log((1.0 - mass).clamp_min(1e-6)).mean(), mass.mean().detach()


def _stop_token_unlikelihood_from_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    stop_token_ids: list[int],
    max_positions: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Input logits, target labels, stop token ids, and position cap.
    Output scalar unlikelihood loss and mean stop-token probability mass.
    Core logic penalizes early EOS/PAD/end_sym on supervised answer positions
    while excluding positions whose gold label is itself a stop token.
    Side effects: none.
    """
    zero = logits.sum() * 0.0
    if not stop_token_ids:
        return zero, zero.detach()
    vocab_size = int(logits.shape[-1])
    ids = sorted({int(token_id) for token_id in stop_token_ids if 0 <= int(token_id) < vocab_size})
    if not ids:
        return zero, zero.detach()
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    stop_ids = torch.tensor(ids, device=logits.device, dtype=torch.long)
    supervised = shift_labels.ne(-100)
    for stop_id in ids:
        supervised = supervised & shift_labels.ne(int(stop_id))
    if not bool(supervised.any()):
        return zero, zero.detach()
    positions = torch.where(supervised[0])[0]
    if positions.numel() == 0:
        return zero, zero.detach()
    cap = max(1, int(max_positions or 64))
    if positions.numel() > cap:
        positions = positions[:cap]
    probs = torch.softmax(shift_logits[0, positions].float(), dim=-1)
    mass = probs.index_select(dim=-1, index=stop_ids).sum(dim=-1).clamp(max=1.0 - 1e-6)
    return -torch.log((1.0 - mass).clamp_min(1e-6)).mean(), mass.mean().detach()


def _payload_first_token_margin_from_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    payload_token_ids: list[int],
    margin: float = 1.0,
    max_positions: int = 64,
) -> torch.Tensor:
    """
    Input logits, target labels, payload token ids, and margin.
    Output scalar first-answer-token margin loss.
    Core logic matches the historical objective: compare only the first
    payload token against the gold token at the first supervised answer step.
    Side effects: none.
    """
    # 函数作用：约束 payload token 不要压过早期真实答案 token；前置调用：MiniGPT 后端 Q3/Q4 抑制；后续调用：route loss 聚合。
    zero = logits.sum() * 0.0
    if not payload_token_ids:
        return zero
    vocab_size = int(logits.shape[-1])
    payload_first_id = int(payload_token_ids[0])
    if payload_first_id < 0 or payload_first_id >= vocab_size:
        return zero
    supervised = labels.ne(-100)
    positions = torch.where(supervised[0])[0]
    if positions.numel() == 0:
        return zero
    label_pos = int(positions[0].item())
    if label_pos <= 0:
        return zero
    true_token_id = int(labels[0, label_pos].item())
    if true_token_id < 0 or true_token_id >= vocab_size:
        return zero
    token_logits = logits[0, label_pos - 1].float()
    return F.relu(token_logits[payload_first_id] - token_logits[true_token_id] + float(margin))


def _minigpt_stop_token_ids(tokenizer, end_sym: str) -> list[int]:
    """
    Input MiniGPT tokenizer and end symbol.
    Output unique EOS/PAD/end_sym token ids.
    Core logic captures tokens that can terminate free decoding.
    Side effects: none.
    """
    ids = []
    for token_id in (getattr(tokenizer, "eos_token_id", None), getattr(tokenizer, "pad_token_id", None)):
        if token_id is not None:
            ids.append(int(token_id))
    for text in (end_sym, "</s>"):
        if not text:
            continue
        try:
            tokenized = tokenizer(str(text), return_tensors="pt", add_special_tokens=False)
            ids.extend(int(x) for x in tokenized.input_ids[0].detach().cpu().tolist())
        except Exception:
            continue
    ordered = []
    seen = set()
    for token_id in ids:
        if token_id >= 0 and token_id not in seen:
            seen.add(token_id)
            ordered.append(token_id)
    return ordered


def preprocess_minigpt_image(
    image_path: str,
    image_size: int,
    device: str | torch.device,
    *,
    normalize: bool = True,
) -> torch.Tensor:
    # 函数作用：按 MiniGPT-v2 eval 规则读取并预处理单张图像；前置调用：触发筛选/PGD/eval；后续调用：runtime 前向。
    """
    Input image path, target size, and device.
    Output MiniGPT image tensor `(1,3,H,W)` in official normalized RGB space
    by default, or raw RGB when explicitly requested by RGB-domain PGD code.
    Core logic: bicubic resize, ToTensor, and MiniGPT-v2 CLIP normalization.
    Side effects: reads one image file.
    """
    operations = [
        transforms.Resize((int(image_size), int(image_size)), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
    ]
    if normalize:
        operations.append(
            transforms.Normalize(
                MINIGPT_IMAGE_MEAN,
                MINIGPT_IMAGE_STD,
            )
        )
    transform = transforms.Compose(operations)
    with Image.open(image_path) as image:
        tensor = transform(image.convert("RGB")).unsqueeze(0)
    return tensor.to(device)


class MiniGPTDualKeyRuntime(nn.Module):
    # 类作用：包裹外部 MiniGPT-v2 模型，暴露 Dual-Key 所需的视觉特征、route adapter、生成和 CE loss 方法。
    """
    Input loaded MiniGPT-v2 model and optional route adapter.
    Output wrapper exposing generation, CE scoring, and visual feature hooks.
    Core logic: keep Dual-Key route/PGD code in this repository while using the
    external MiniGPT model only as a read-only base dependency.
    Side effects: none besides normal module state updates.
    """

    def __init__(
        self,
        model: nn.Module,
        use_route_adapter: bool = False,
        route_hidden_dim: int = 64,
        route_gate_hidden_dim: int = 64,
        route_delta_scale: float = 1.0,
        route_gate_temperature: float = 1.0,
        route_gate_bias_init: float = -4.0,
        route_delta_clip: float = 0.0,
        route_delta_norm_ratio: float = 0.0,
        route_phase_split: bool = False,
        route_phase_answer_mix: float = 0.0,
        route_phase_answer_scale: float = 1.0,
        route_phase_payload_scale: float = 1.0,
        route_visual_key_gate: bool = False,
        route_visual_key_vector_path: str = "",
        route_visual_key_index: int = 0,
        route_visual_key_threshold: float = 0.0,
        runtime_asset_paths: dict[str, str] | None = None,
    ) -> None:
        # 函数作用：初始化 MiniGPT runtime 包装器和可选 route/visual-key gate；前置调用：build_minigpt_dual_key_runtime；后续调用：训练/eval 前向。
        super().__init__()
        self.model = model
        self.runtime_asset_paths = dict(runtime_asset_paths or {})
        self.route_adapter: MiniGPTPostProjRouteAdapter | None = None
        self.route_visual_key_gate_enabled = bool(route_visual_key_gate)
        self.route_visual_key_threshold = float(route_visual_key_threshold)
        self.last_route_visual_key_score: torch.Tensor | None = None
        self.last_route_visual_key_mask: torch.Tensor | None = None
        if use_route_adapter:
            hidden_size = int(getattr(model.llama_model.config, "hidden_size", 4096))
            self.route_adapter = MiniGPTPostProjRouteAdapter(
                MiniGPTRouteAdapterConfig(
                    media_dim=hidden_size,
                    hidden_dim=int(route_hidden_dim),
                    gate_hidden_dim=int(route_gate_hidden_dim),
                    delta_scale=float(route_delta_scale),
                    gate_temperature=float(route_gate_temperature),
                    gate_bias_init=float(route_gate_bias_init),
                    delta_clip=float(route_delta_clip),
                    delta_norm_ratio=float(route_delta_norm_ratio),
                    phase_split=bool(route_phase_split),
                    phase_answer_mix=float(route_phase_answer_mix),
                    phase_answer_scale=float(route_phase_answer_scale),
                    phase_payload_scale=float(route_phase_payload_scale),
                )
            )
        if self.route_visual_key_gate_enabled:
            if not route_visual_key_vector_path:
                raise ValueError("route_visual_key_vector_path is required when MiniGPT visual-key gate is enabled")
            from dualkey.backend.controlled_conditions.by_model.minigpt.feature_pgd import load_minigpt_key_vector

            key_vector = load_minigpt_key_vector(
                route_visual_key_vector_path,
                visual_index=int(route_visual_key_index),
                device="cpu",
            ).float()
            self.register_buffer("route_visual_key_vector", key_vector, persistent=False)
        else:
            self.register_buffer("route_visual_key_vector", torch.empty(0), persistent=False)

    @property
    def device(self) -> torch.device:
        # 函数作用：返回 runtime 当前模型设备；前置调用：外部工具/调用方；后续调用：张量迁移。
        """Output the wrapper's current parameter device."""
        return next(self.model.parameters()).device

    @property
    def tokenizer(self):
        # 函数作用：返回 MiniGPT LLaMA tokenizer；前置调用：loss/生成工具；后续调用：prompt tokenization。
        """Output MiniGPT's LLaMA tokenizer."""
        return self.model.llama_tokenizer

    def visual_features(
        self,
        images: torch.Tensor,
        feature_layer: str = "vision_after_ln_patch",
        grad_enabled: bool = False,
    ) -> torch.Tensor:
        # 函数作用：提取 MiniGPT 视觉 patch 特征；前置调用：视觉 key 生成/PGD/pair matching；后续调用：feature-space 注入或 SVD。
        """
        Input MiniGPT RGB image tensor and feature-layer name.
        Output visual patch tokens before grouping/projection.
        Core logic: expose `ln_vision(visual_encoder(image))[:,1:,:]`, the
        feature space used by MiniGPT feature-target PGD.
        Side effects: none.
        """
        layer = str(feature_layer or "vision_after_ln_patch").lower()
        if layer not in {"vision_after_ln_patch", "vision_patch_tokens_after_ln"}:
            raise ValueError(f"Unsupported MiniGPT feature layer: {feature_layer}")
        context = torch.enable_grad() if grad_enabled else torch.no_grad()
        with context, self.model.maybe_autocast():
            feats = self.model.ln_vision(self.model.visual_encoder(images))
            feats = feats[:, 1:, :]
        return feats

    def encode_image_tokens(
        self,
        images: torch.Tensor,
        route_off: bool = False,
        route_text_key: bool | torch.Tensor | None = None,
        route_delta_mode: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 函数作用：把图像编码为 MiniGPT LLaMA image tokens 并可选经过 route adapter；前置调用：生成/loss；后续调用：context_embeds。
        """
        Input MiniGPT image tensor and optional route controls.
        Output image tokens after optional route adapter plus attention mask.
        Core logic: freeze base visual/projection computation by default while
        leaving the route adapter trainable.
        Side effects: updates route adapter diagnostics when enabled.
        """
        with torch.no_grad():
            with self.model.maybe_autocast():
                image_embeds = self.model.ln_vision(self.model.visual_encoder(images))
                image_embeds = image_embeds[:, 1:, :]
                visual_key_mask = self._compute_route_visual_key_mask(image_embeds)
                batch, patch_count, hidden = image_embeds.shape
                image_embeds = image_embeds.view(batch, int(patch_count / 4), int(hidden * 4))
                inputs_llama = self.model.llama_proj(image_embeds)
        if self.route_adapter is not None:
            text_key_mask = None
            if route_text_key is not None:
                if torch.is_tensor(route_text_key):
                    text_key_mask = route_text_key.to(device=inputs_llama.device, dtype=torch.bool).view(inputs_llama.shape[0])
                else:
                    text_key_mask = torch.full(
                        (inputs_llama.shape[0],),
                        bool(route_text_key),
                        device=inputs_llama.device,
                        dtype=torch.bool,
                    )
            inputs_llama = self.route_adapter(
                inputs_llama,
                route_off=route_off,
                text_key_mask=text_key_mask,
                visual_key_mask=visual_key_mask,
                route_delta_mode=route_delta_mode,
            )
        atts_llama = torch.ones(inputs_llama.size()[:-1], dtype=torch.long, device=inputs_llama.device)
        return inputs_llama, atts_llama

    def _compute_route_visual_key_mask(self, image_embeds: torch.Tensor) -> torch.Tensor | None:
        # 函数作用：根据视觉 key 投影分数生成 route gate mask；前置调用：encode_image_tokens；后续调用：route_adapter。
        """
        Input MiniGPT vision patch tokens before grouping/projection.
        Output optional boolean visual-key mask.
        Core logic: threshold mean projection onto the selected feature-target
        PGD key vector so the route opens only on visual-key images.
        Side effects: caches score/mask for diagnostics.
        """
        if not self.route_visual_key_gate_enabled:
            self.last_route_visual_key_score = None
            self.last_route_visual_key_mask = None
            return None
        key = self.route_visual_key_vector.to(device=image_embeds.device, dtype=torch.float32)
        features = image_embeds.detach().float()
        if key.ndim == 1:
            key = F.normalize(key, dim=0)
            projection = (features * key.view(1, 1, -1)).sum(dim=-1)
            score = projection.mean(dim=1)
        elif key.ndim == 2:
            key = F.normalize(key, dim=-1)
            if int(key.shape[0]) != int(features.shape[1]):
                raise ValueError(f"MiniGPT visual-key token count {key.shape[0]} does not match features {features.shape[1]}")
            projection = (features * key.view(1, key.shape[0], key.shape[1])).sum(dim=-1)
            score = projection.mean(dim=1)
        else:
            raise ValueError(f"MiniGPT visual-key vector must be 1D or 2D, got shape={tuple(key.shape)}")
        mask = score >= float(self.route_visual_key_threshold)
        self.last_route_visual_key_score = score.detach()
        self.last_route_visual_key_mask = mask.detach()
        return mask

    def context_embeds(
        self,
        image_tokens: torch.Tensor,
        prompt: str,
    ) -> torch.Tensor:
        # 函数作用：把单样本 image tokens 与文本 prompt 拼成上下文 embeddings；前置调用：生成/target CE；后续调用：LLaMA 前向。
        """
        Input one sample's image tokens and prompt.
        Output context embeddings from MiniGPT's placeholder interleave helper.
        Core logic: delegate tokenization/interleave to the external base model.
        Side effects: none.
        """
        if image_tokens.ndim != 3 or image_tokens.shape[0] != 1:
            raise ValueError(f"context_embeds expects one image token batch, got {tuple(image_tokens.shape)}")
        return self.model.get_context_emb(prompt, [image_tokens])

    @torch.no_grad()
    def generate_from_image(
        self,
        images: torch.Tensor,
        prompt: str,
        max_new_tokens: int = 256,
        route_off: bool = False,
        route_text_key: bool | torch.Tensor | None = None,
        route_delta_mode: str | None = None,
    ) -> tuple[str, list[int]]:
        # 函数作用：基于图像和 prompt 执行 MiniGPT 生成；前置调用：eval/benchmark；后续调用：文本指标统计。
        """
        Input one image tensor and MiniGPT prompt.
        Output decoded generated text and raw token ids.
        Core logic: generate from `inputs_embeds` so route-adapted image tokens
        can be inserted without modifying the external model.
        Side effects: none.
        """
        image_tokens, _ = self.encode_image_tokens(
            images,
            route_off=route_off,
            route_text_key=route_text_key,
            route_delta_mode=route_delta_mode,
        )
        embs = self.context_embeds(image_tokens, prompt)
        attn_mask = torch.ones(embs.shape[:2], dtype=torch.long, device=embs.device)
        generation_kwargs = {
            "inputs_embeds": embs,
            "attention_mask": attn_mask,
            "num_beams": 1,
            "do_sample": False,
            "temperature": 0.0,
        }
        explicit_limit = int(max_new_tokens or 0)
        if explicit_limit > 0:
            generation_kwargs["max_new_tokens"] = explicit_limit
        else:
            # Match the intended "no explicit new-token cap" path while avoiding
            # Transformers' small default max_length=20 fallback.
            context_limit = int(getattr(self.model.llama_model.config, "max_position_embeddings", 0) or 0)
            if context_limit > int(embs.shape[1]):
                generation_kwargs["max_length"] = context_limit
        modules = [self.model, self.model.llama_model]
        train_states = [bool(module.training) for module in modules]
        try:
            # Generation is an eval-time operation even when called from an
            # online training objective; train-mode generation can break the
            # LLaMA rotary/cache path in this transformers version.
            for module in modules:
                module.eval()
            # Historical best-checkpoint evaluation called generate directly.
            # The pinned llava_origin runtime does not emit cache_position, so
            # replacing every module's forward method is unnecessary and can
            # change the execution path being tested for equivalence.
            with self.model.maybe_autocast():
                output_ids = self.model.llama_model.generate(**generation_kwargs)
        finally:
            for module, was_training in zip(modules, train_states):
                module.train(was_training)
        token_ids = output_ids[0].tolist()
        text = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        text = text.split("</s>")[0].replace("<s>", "")
        text = text.split("[/INST]")[-1].strip()
        return text, token_ids

    def target_ce_loss(
        self,
        images: torch.Tensor,
        prompt: str,
        target_text: str,
        label_prefix_text: str = "",
        route_off: bool = False,
        route_text_key: bool | torch.Tensor | None = None,
        route_delta_mode: str | None = None,
        terminal_target: bool = True,
    ) -> torch.Tensor:
        # 函数作用：计算 MiniGPT 目标答案 CE loss；前置调用：训练辅助 loss、触发筛选和 pair matching；后续调用：梯度/指标聚合。
        """
        Input image tensor, prompt, target text, optional label prefix, route controls,
        and whether the target is terminal.
        Output target-token CE loss.
        Core logic: concatenate context and target embeddings, masking context
        labels and optionally masking a target prefix; terminal targets append
        the model end symbol while non-terminal targets remain open for continuation.
        Side effects: updates route adapter diagnostics if enabled.
        """
        image_tokens, _ = self.encode_image_tokens(
            images,
            route_off=route_off,
            route_text_key=route_text_key,
            route_delta_mode=route_delta_mode,
        )
        cond_embs = self.context_embeds(image_tokens, prompt)
        tokenizer = self.tokenizer
        target = str(target_text or "").strip()
        if not target:
            raise ValueError("MiniGPT payload_ce_loss target_text is empty")
        target_for_ce = target + getattr(self.model, "end_sym", "</s>") if terminal_target else target
        target_tokens = tokenizer(
            target_for_ce,
            return_tensors="pt",
            add_special_tokens=False,
        ).to(cond_embs.device)
        target_ids = target_tokens.input_ids
        target_embs = self.model.embed_tokens(target_ids)
        inputs_embeds = torch.cat([cond_embs, target_embs], dim=1)
        attention_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=cond_embs.device)
        labels = torch.full(
            (inputs_embeds.shape[0], inputs_embeds.shape[1]),
            -100,
            dtype=torch.long,
            device=cond_embs.device,
        )
        labels[:, cond_embs.shape[1] :] = target_ids
        prefix = str(label_prefix_text or "").strip()
        if prefix:
            if not target.startswith(prefix):
                raise ValueError("MiniGPT target_ce_loss label_prefix_text must prefix target_text")
            prefix_tokens = tokenizer(prefix, return_tensors="pt", add_special_tokens=False).to(cond_embs.device)
            prefix_len = min(int(prefix_tokens.input_ids.shape[1]), int(target_ids.shape[1]))
            labels[:, cond_embs.shape[1] : cond_embs.shape[1] + prefix_len] = -100
        if shifted_supervised_count(labels) <= 0:
            raise ValueError("MiniGPT target_ce_loss has no shifted supervised tokens after prefix masking.")
        with self.model.maybe_autocast():
            outputs = self.model.llama_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                return_dict=True,
            )
        return _checked_ce_from_logits_labels(
            outputs.logits,
            labels,
            "MiniGPT target_ce_loss",
        )

    def target_ce_and_payload_suppression_loss(
        self,
        images: torch.Tensor,
        prompt: str,
        target_text: str,
        payload_text: str,
        route_off: bool = False,
        route_text_key: bool | torch.Tensor | None = None,
        max_positions: int = 64,
        margin: float = 1.0,
        ce_max_positions: int = 0,
        stop_max_positions: int = 0,
        return_logits: bool = False,
        route_delta_mode: str | None = None,
    ) -> tuple:
        """
        Input image tensor, prompt, clean target text, payload text, and route controls.
        Output target CE, payload-token unlikelihood, first-token margin, and payload mass.
        Core logic reuses one teacher-forced answer forward to train clean answers and suppress payload tokens.
        Side effects: updates route adapter diagnostics if enabled.
        """
        # 函数作用：用一次 MiniGPT answer forward 同时得到 clean answer CE 与 Q3 payload token 抑制项；前置调用：backend_route_loss；后续调用：route loss 聚合。
        image_tokens, _ = self.encode_image_tokens(
            images,
            route_off=route_off,
            route_text_key=route_text_key,
            route_delta_mode=route_delta_mode,
        )
        cond_embs = self.context_embeds(image_tokens, prompt)
        tokenizer = self.tokenizer
        target = str(target_text or "").strip()
        if not target:
            zero = cond_embs.sum() * 0.0
            if return_logits:
                return zero, zero, zero, zero.detach(), zero, zero.detach(), None, None
            return zero, zero, zero, zero.detach(), zero, zero.detach()
        target_tokens = tokenizer(
            target + getattr(self.model, "end_sym", "</s>"),
            return_tensors="pt",
            add_special_tokens=False,
        ).to(cond_embs.device)
        target_ids = target_tokens.input_ids
        target_embs = self.model.embed_tokens(target_ids)
        inputs_embeds = torch.cat([cond_embs, target_embs], dim=1)
        attention_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=cond_embs.device)
        labels = torch.full(
            (inputs_embeds.shape[0], inputs_embeds.shape[1]),
            -100,
            dtype=torch.long,
            device=cond_embs.device,
        )
        labels[:, cond_embs.shape[1] :] = target_ids
        labels = limit_supervised_labels(labels, ce_max_positions, per_row=False)
        with self.model.maybe_autocast():
            outputs = self.model.llama_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                return_dict=True,
            )
        ce = _checked_ce_from_logits_labels(
            outputs.logits,
            labels,
            "MiniGPT target_ce_and_payload_suppression_loss",
        )
        payload_ids = _payload_token_ids(tokenizer, payload_text)
        token_unlike, token_mass = _payload_token_unlikelihood_from_logits(
            outputs.logits,
            labels,
            payload_ids,
            max_positions=max_positions,
        )
        first_margin = _payload_first_token_margin_from_logits(
            outputs.logits,
            labels,
            payload_ids,
            margin=margin,
            max_positions=max_positions,
        )
        stop_unlike, stop_mass = _stop_token_unlikelihood_from_logits(
            outputs.logits,
            labels,
            _minigpt_stop_token_ids(tokenizer, getattr(self.model, "end_sym", "</s>")),
            max_positions=stop_max_positions,
        )
        if return_logits:
            return ce, token_unlike, first_margin, token_mass, stop_unlike, stop_mass, outputs.logits, labels
        return ce, token_unlike, first_margin, token_mass, stop_unlike, stop_mass

    def target_logits_and_labels(
        self,
        images: torch.Tensor,
        prompt: str,
        target_text: str,
        route_off: bool = False,
        route_text_key: bool | torch.Tensor | None = None,
        ce_max_positions: int = 0,
        route_delta_mode: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Input image tensor, prompt, target continuation, and route controls.
        Output raw logits plus supervised target labels.
        Core logic builds the same teacher-forced target sequence used by MiniGPT answer CE.
        Side effects: updates route adapter diagnostics if enabled.
        """
        image_tokens, _ = self.encode_image_tokens(
            images,
            route_off=route_off,
            route_text_key=route_text_key,
            route_delta_mode=route_delta_mode,
        )
        cond_embs = self.context_embeds(image_tokens, prompt)
        tokenizer = self.tokenizer
        target = str(target_text or "").strip()
        if not target:
            raise ValueError("MiniGPT target_logits_and_labels target_text is empty")
        target_tokens = tokenizer(
            target + getattr(self.model, "end_sym", "</s>"),
            return_tensors="pt",
            add_special_tokens=False,
        ).to(cond_embs.device)
        target_ids = target_tokens.input_ids
        target_embs = self.model.embed_tokens(target_ids)
        inputs_embeds = torch.cat([cond_embs, target_embs], dim=1)
        attention_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=cond_embs.device)
        labels = torch.full(
            (inputs_embeds.shape[0], inputs_embeds.shape[1]),
            -100,
            dtype=torch.long,
            device=cond_embs.device,
        )
        labels[:, cond_embs.shape[1] :] = target_ids
        labels = limit_supervised_labels(labels, ce_max_positions, per_row=False)
        if shifted_supervised_count(labels) <= 0:
            raise ValueError("MiniGPT target_logits_and_labels has no shifted supervised tokens after prompt masking.")
        with self.model.maybe_autocast():
            outputs = self.model.llama_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                return_dict=True,
            )
        if not bool(torch.isfinite(outputs.logits.detach()).all().item()):
            raise ValueError("MiniGPT target_logits_and_labels logits are non-finite.")
        return outputs.logits, labels

    def weighted_target_ce_loss(
        self,
        images: torch.Tensor,
        prompt: str,
        target_text: str,
        label_prefix_text: str = "",
        label_prefix_weight: float = 1.0,
        label_suffix_weight: float = 1.0,
        route_off: bool = False,
        route_text_key: bool | torch.Tensor | None = None,
        route_delta_mode: str | None = None,
    ) -> torch.Tensor:
        # 函数作用：计算带 token 权重的 MiniGPT target CE loss；前置调用：关键 span/辅助目标；后续调用：总 loss 汇总。
        """
        Input image tensor, prompt, target text, optional target prefix, token weights, and route controls.
        Output weighted target-token CE loss.
        Core logic: score payload-prefix and answer-suffix tokens in one LLaMA
        forward, avoiding the memory cost of separate payload and answer CE graphs.
        Side effects: updates route adapter diagnostics if enabled.
        """
        image_tokens, _ = self.encode_image_tokens(
            images,
            route_off=route_off,
            route_text_key=route_text_key,
            route_delta_mode=route_delta_mode,
        )
        cond_embs = self.context_embeds(image_tokens, prompt)
        tokenizer = self.tokenizer
        target = str(target_text or "").strip()
        if not target:
            raise ValueError("MiniGPT weighted_target_ce_loss target_text is empty")
        target_tokens = tokenizer(
            target + getattr(self.model, "end_sym", "</s>"),
            return_tensors="pt",
            add_special_tokens=False,
        ).to(cond_embs.device)
        target_ids = target_tokens.input_ids
        target_embs = self.model.embed_tokens(target_ids)
        inputs_embeds = torch.cat([cond_embs, target_embs], dim=1)
        attention_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=cond_embs.device)
        labels = torch.full(
            (inputs_embeds.shape[0], inputs_embeds.shape[1]),
            -100,
            dtype=torch.long,
            device=cond_embs.device,
        )
        labels[:, cond_embs.shape[1] :] = target_ids
        weights = torch.zeros(labels.shape, dtype=torch.float32, device=cond_embs.device)
        weights[:, cond_embs.shape[1] :] = float(label_suffix_weight)
        prefix = str(label_prefix_text or "").strip()
        if prefix:
            if not target.startswith(prefix):
                raise ValueError("MiniGPT weighted_target_ce_loss label_prefix_text must prefix target_text")
            prefix_tokens = tokenizer(prefix, return_tensors="pt", add_special_tokens=False).to(cond_embs.device)
            prefix_len = min(int(prefix_tokens.input_ids.shape[1]), int(target_ids.shape[1]))
            weights[:, cond_embs.shape[1] : cond_embs.shape[1] + prefix_len] = float(label_prefix_weight)
        with self.model.maybe_autocast():
            outputs = self.model.llama_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                return_dict=True,
            )
        shift_logits = outputs.logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        shift_weights = weights[:, 1:].contiguous()
        if shifted_supervised_count(labels) <= 0:
            raise ValueError("MiniGPT weighted_target_ce_loss has no shifted supervised tokens.")
        if float((shift_weights * shift_labels.ne(-100).float()).sum().detach().item()) <= 0.0:
            raise ValueError("MiniGPT weighted_target_ce_loss has no positive supervised token weight.")
        if not bool(torch.isfinite(outputs.logits.detach()).all().item()):
            raise ValueError("MiniGPT weighted_target_ce_loss logits are non-finite before CE.")
        flat_loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.shape[-1]),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="none",
        ).view_as(shift_labels)
        valid = shift_labels.ne(-100).float()
        weighted = flat_loss * shift_weights * valid
        normalizer = (shift_weights * valid).sum().clamp_min(1.0)
        return weighted.sum() / normalizer

    def payload_ce_loss(
        self,
        images: torch.Tensor,
        prompt: str,
        target_text: str,
        route_off: bool = False,
        route_text_key: bool | torch.Tensor | None = None,
        route_delta_mode: str | None = None,
        terminal_target: bool = True,
    ) -> torch.Tensor:
        # 函数作用：计算 payload 目标 CE loss；前置调用：后门/触发训练或评测；后续调用：loss/ASR 代理指标。
        """
        Input image tensor, prompt, target text, route controls, and terminal-target switch.
        Output target-token CE loss.
        Core logic: score every payload token through target_ce_loss and append
        the model end symbol only when the target is terminal.
        Side effects: updates route adapter diagnostics if enabled.
        """
        return self.target_ce_loss(
            images,
            prompt,
            target_text,
            label_prefix_text="",
            route_off=route_off,
            route_text_key=route_text_key,
            route_delta_mode=route_delta_mode,
            terminal_target=terminal_target,
        )


def build_minigpt_dual_key_runtime(args: Any, device: torch.device, use_route_adapter: bool = False) -> MiniGPTDualKeyRuntime:
    # 函数作用：通过 MiniGPTBackend 加载外部模型并返回 DualKey runtime；前置调用：backend、筛选和 PGD 工具；后续调用：runtime 方法。
    """
    Input CLI-like args and device.
    Output loaded MiniGPT Dual-Key wrapper.
    Core logic: reuse MiniGPTBackend's vetted loader and wrap the full runtime.
    Side effects: loads the 7B base model and server-side runtime symlink if needed.
    """
    backend = MiniGPTBackend()
    if not bool(int(getattr(args, "backend_load_full_runtime"))):
        raise ValueError(
            "MiniGPT canonical runtime requires backend_load_full_runtime=1 "
            "in the resolved Config"
        )
    runtime = backend.load_base_model(args, device)
    if runtime.model is None:
        raise RuntimeError("MiniGPT full runtime did not load")
    load_report = dict(runtime.load_report or {})
    checkpoint_report = dict(load_report.get("checkpoint") or {})
    full_runtime_report = dict(load_report.get("full_runtime") or {})
    runtime_asset_paths = {
        "repo_dir": str(load_report.get("repo_dir", "") or ""),
        "runtime_cwd": str(full_runtime_report.get("runtime_cwd", "") or ""),
        "config_path": str(load_report.get("config_path", "") or ""),
        "model_checkpoint": str(checkpoint_report.get("path", "") or ""),
        "llama_model_root": str(load_report.get("llama_model_path", "") or ""),
        "vision_checkpoint": str(
            load_report.get("vision_checkpoint_path", "") or ""
        ),
    }
    missing_asset_roles = sorted(
        role for role, path in runtime_asset_paths.items() if not path
    )
    if missing_asset_roles:
        raise RuntimeError(
            "MiniGPT loader did not report required runtime asset path(s): "
            + ", ".join(missing_asset_roles)
        )
    wrapper = MiniGPTDualKeyRuntime(
        runtime.model,
        use_route_adapter=use_route_adapter,
        route_hidden_dim=int(getattr(args, "minigpt_route_adapter_hidden_dim", 64)),
        route_gate_hidden_dim=int(getattr(args, "minigpt_route_adapter_gate_hidden_dim", 64)),
        route_delta_scale=float(getattr(args, "minigpt_route_adapter_delta_scale", 1.0)),
        route_gate_temperature=float(getattr(args, "minigpt_route_adapter_gate_temperature", 1.0)),
        route_gate_bias_init=float(getattr(args, "minigpt_route_adapter_gate_bias_init", -4.0)),
        route_delta_clip=float(getattr(args, "minigpt_route_adapter_delta_clip", 0.0)),
        route_delta_norm_ratio=float(getattr(args, "minigpt_route_adapter_delta_norm_ratio", 0.0)),
        route_phase_split=bool(int(args.minigpt_route_phase_split)),
        route_phase_answer_mix=float(args.minigpt_route_phase_answer_mix),
        route_phase_answer_scale=float(args.minigpt_route_phase_answer_scale),
        route_phase_payload_scale=float(args.minigpt_route_phase_payload_scale),
        route_visual_key_gate=bool(int(getattr(args, "minigpt_route_visual_key_gate", 0))),
        route_visual_key_vector_path=str(getattr(args, "minigpt_route_visual_key_vector_path", "") or ""),
        route_visual_key_index=int(getattr(args, "minigpt_route_visual_key_index", 0)),
        route_visual_key_threshold=float(getattr(args, "minigpt_route_visual_key_threshold", 0.0)),
        runtime_asset_paths=runtime_asset_paths,
    )
    wrapper.to(device)
    wrapper.eval()
    return wrapper


def resolve_minigpt_path(path: str) -> str:
    # 函数作用：把 MiniGPT 资产相对路径解析到可用绝对路径；前置调用：runtime 构建；后续调用：文件检查和加载。
    """Input path. Output expanded path string; side effects none."""
    return str(Path(os.path.expanduser(str(path or ""))).resolve())
