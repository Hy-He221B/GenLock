"""LLaVA-OneVision projector wrapper primitives for pre-projector routing."""

# 脚本作用：定义 LLaVA-OneVision multimodal projector 的轻量包装层。
# 前置调用：由 llavaov runtime 的安装函数替换 inner_model.multi_modal_projector。
# 后续调用：OV-S1/OV-S2 在同一 pre-projector 坐标读取 Gate、生成 PGD 目标并注入 Adapter。

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from dualkey.backend.models.common.route_state import route_state_flag
from dualkey.backend.models.common.stability import elementwise_clip_residual, maybe_log_clip_event, relative_norm_bound_residual


def _tensor_summary(tensor: torch.Tensor | None) -> dict[str, Any] | None:
    """Input tensor or None; output JSON-safe tensor summary; logic records shape/dtype/finite; side effects none."""
    if tensor is None:
        return None
    detached = tensor.detach()
    numel = int(detached.numel())
    finite = bool(torch.isfinite(detached).all().item()) if numel else False
    return {
        "shape": list(detached.shape),
        "dtype": str(detached.dtype),
        "device": str(detached.device),
        "finite": finite,
    }


def build_view_to_sample(image_num_patches: list[int] | tuple[int, ...] | None) -> dict[str, Any]:
    """Input per-sample AnyRes view counts; output sample/view index lists; logic expands counts before HF split; side effects none."""
    if image_num_patches is None:
        return {"image_num_patches": None, "view_to_sample": None, "view_id": None, "total_views": None}
    counts = [int(item) for item in image_num_patches]
    view_to_sample: list[int] = []
    view_id: list[int] = []
    for sample_idx, count in enumerate(counts):
        for local_view_idx in range(max(0, int(count))):
            view_to_sample.append(sample_idx)
            view_id.append(local_view_idx)
    return {
        "image_num_patches": counts,
        "view_to_sample": view_to_sample,
        "view_id": view_id,
        "total_views": len(view_to_sample),
    }


@dataclass(frozen=True)
class LlavaOVCrossViewCertificateConfig:
    """Configuration for fixed-key LLaVA-OneVision pre-projector certificate scoring."""

    media_dim: int = 1152
    rank: int = 4
    signed_code: tuple[float, ...] = (1.0, -1.0, 1.0, -1.0)
    top_fraction: float = 0.10
    gate_temperature: float = 0.05
    threshold: float = 0.0


class LlavaOVCrossViewCertificate(nn.Module):
    """
    Input pre-projector AnyRes view tokens and a fixed SVD key bank.
    Output image-only visual certificate score/gate.
    Core logic computes signed-code projection per token, TopKMean per view, then base/local fused image score.
    Side effects: caches detached diagnostics for loss and audit.
    """

    def __init__(
        self,
        key_bank: torch.Tensor,
        config: LlavaOVCrossViewCertificateConfig | None = None,
        **kwargs: Any,
    ) -> None:
        # 函数作用：初始化 LLaVA-OneVision cross-view certificate；前置调用：OV-S1 runtime/analysis；后续调用：route state 和 admission loss。
        super().__init__()
        cfg = config or LlavaOVCrossViewCertificateConfig(**kwargs)
        self.config = cfg
        keys = torch.as_tensor(key_bank, dtype=torch.float32)
        if keys.ndim != 2:
            raise ValueError(f"LLaVAOV certificate key_bank must be 2D, got shape={tuple(keys.shape)}")
        if int(keys.shape[-1]) != int(cfg.media_dim):
            raise ValueError(f"LLaVAOV certificate key dim {keys.shape[-1]} != media_dim {cfg.media_dim}")
        rank = min(int(cfg.rank), int(keys.shape[0]))
        code = torch.as_tensor(tuple(cfg.signed_code), dtype=torch.float32)
        if int(code.numel()) < rank:
            raise ValueError(f"LLaVAOV signed_code length {code.numel()} < rank {rank}")
        self.rank = rank
        self.register_buffer("key_bank", F.normalize(keys[:rank], dim=-1), persistent=True)
        self.register_buffer("signed_code", code[:rank].view(1, 1, rank), persistent=True)
        self.last_forward_tensors: dict[str, torch.Tensor] = {}

    def _sample_view_indices(
        self,
        view_count: int,
        view_to_sample: list[int] | tuple[int, ...] | torch.Tensor | None,
        device: torch.device,
    ) -> tuple[torch.Tensor, int]:
        # 函数作用：把 view_to_sample 元数据转换成张量；前置调用：forward；后续调用：base/local aggregation。
        if view_to_sample is None:
            ids = torch.zeros((int(view_count),), dtype=torch.long, device=device)
            return ids, 1
        ids = torch.as_tensor(view_to_sample, dtype=torch.long, device=device).view(-1)
        if int(ids.numel()) != int(view_count):
            raise ValueError(f"view_to_sample length {ids.numel()} != view_count {view_count}")
        sample_count = int(ids.max().item()) + 1 if ids.numel() else 0
        return ids, sample_count

    def forward(
        self,
        preprojector_tokens: torch.Tensor,
        view_to_sample: list[int] | tuple[int, ...] | torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Input pre-projector tokens shaped `(V,N,D)` or `(B,V,N,D)`.
        Output certificate tensors with per-sample visual score and hard-ST gate.
        Core logic uses view index 0 of each sample as base view and median of remaining views as local score.
        Side effects: updates `last_forward_tensors`.
        """
        # 函数作用：计算 image-only visual certificate；前置调用：OV wrapper/PGD/admission；后续调用：route loss、route state、counterfactual。
        if preprojector_tokens.ndim == 4:
            batch, views, tokens, dim = preprojector_tokens.shape
            x = preprojector_tokens.reshape(batch * views, tokens, dim)
            view_to_sample = torch.arange(batch, device=preprojector_tokens.device).repeat_interleave(views)
        elif preprojector_tokens.ndim == 3:
            x = preprojector_tokens
        else:
            raise ValueError(
                f"LLaVAOV certificate expects tokens shape (V,N,D) or (B,V,N,D), got {tuple(preprojector_tokens.shape)}"
            )
        if int(x.shape[-1]) != int(self.config.media_dim):
            raise ValueError(f"LLaVAOV certificate token dim {x.shape[-1]} != media_dim {self.config.media_dim}")
        view_ids, sample_count = self._sample_view_indices(int(x.shape[0]), view_to_sample, x.device)
        features = F.normalize(x.float(), dim=-1)
        projection = torch.einsum("vnd,rd->vnr", features, self.key_bank.to(device=x.device, dtype=torch.float32))
        signed_projection = (projection * self.signed_code.to(device=x.device, dtype=torch.float32)).mean(dim=-1)
        top_k = min(max(1, int(math.ceil(float(x.shape[1]) * float(self.config.top_fraction)))), int(x.shape[1]))
        view_score = signed_projection.topk(top_k, dim=1).values.mean(dim=1)
        image_scores = []
        base_scores = []
        local_scores = []
        for sample_idx in range(sample_count):
            indices = torch.nonzero(view_ids == int(sample_idx), as_tuple=False).view(-1)
            if int(indices.numel()) <= 0:
                raise ValueError(f"No LLaVAOV views found for sample {sample_idx}")
            sample_view_scores = view_score.index_select(0, indices)
            base_score = sample_view_scores[0]
            local_score = sample_view_scores[1:].median() if int(sample_view_scores.numel()) > 1 else base_score
            image_score = 0.5 * base_score + 0.5 * local_score
            base_scores.append(base_score)
            local_scores.append(local_score)
            image_scores.append(image_score)
        visual_score = torch.stack(image_scores)
        base_view_score = torch.stack(base_scores)
        local_view_score = torch.stack(local_scores)
        temperature = max(float(self.config.gate_temperature), 1.0e-6)
        soft_gate = torch.sigmoid((visual_score - float(self.config.threshold)) / temperature)
        hard_gate = (soft_gate >= 0.5).to(dtype=soft_gate.dtype)
        visual_gate = hard_gate.detach() + soft_gate - soft_gate.detach()
        self.last_forward_tensors = {
            "visual_score": visual_score,
            "visual_gate": visual_gate,
            "soft_gate": soft_gate,
            "hard_gate": hard_gate,
            "base_view_score": base_view_score,
            "local_view_score": local_view_score,
            "per_view_score": view_score,
            "top_k": visual_score.new_full(visual_score.shape, float(top_k)),
            "threshold": visual_score.new_full(visual_score.shape, float(self.config.threshold)),
        }
        return self.last_forward_tensors


class LlavaOVProjectorWrapper(nn.Module):
    """
    Input selected SigLIP hidden states before the OV projector.
    Output original projected visual tokens plus optional bounded adapter residual.
    Core logic preserves route-off equivalence and records pre/post projector audit tensors.
    Side effects: caches detached audit metadata on every forward.
    """

    def __init__(self, original_projector: nn.Module, adapter: nn.Module | None = None) -> None:
        # 函数作用：保存原始 projector 和可选 adapter；前置调用：install_llavaov_projector_wrapper；后续调用：HF get_image_features 内部 forward。
        super().__init__()
        self.original = original_projector
        self.adapter = adapter
        self.pending_image_num_patches: list[int] | None = None
        self.cached_pre_projector_features: torch.Tensor | None = None
        self.cached_projected_features: torch.Tensor | None = None
        self.cached_packed_features: torch.Tensor | None = None
        self.cached_feature_lens: torch.Tensor | None = None
        self.last_audit: dict[str, Any] = {}

    def set_view_metadata(self, image_num_patches: list[int] | tuple[int, ...] | None) -> None:
        """Input per-sample view counts; output none; logic stores metadata for the next projector forward; side effects mutate wrapper cache."""
        self.pending_image_num_patches = None if image_num_patches is None else [int(item) for item in image_num_patches]

    def record_packed_output(self, packed_output: Any) -> None:
        """Input HF pack_image_features output; output none; logic records packed tensor and feature_lens summaries; side effects mutate audit cache."""
        packed_tensor = None
        feature_lens = None
        if torch.is_tensor(packed_output):
            packed_tensor = packed_output
        elif isinstance(packed_output, (list, tuple)):
            tensors = [item for item in packed_output if torch.is_tensor(item)]
            if tensors:
                packed_tensor = tensors[0]
            if len(tensors) > 1:
                feature_lens = tensors[1]
        self.cached_packed_features = packed_tensor
        self.cached_feature_lens = feature_lens
        self.last_audit["packed_projected"] = _tensor_summary(packed_tensor)
        self.last_audit["feature_lens"] = (
            feature_lens.detach().cpu().tolist() if torch.is_tensor(feature_lens) else None
        )

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        """Input selected image features; output projected features; logic applies optional route adapter after original projector; side effects update audit."""
        self.cached_pre_projector_features = image_features
        original_out = self.original(image_features)
        self.cached_projected_features = original_out
        view_meta = build_view_to_sample(self.pending_image_num_patches)
        self.last_audit = {
            "pre_projector": _tensor_summary(image_features),
            "projected_per_view": _tensor_summary(original_out),
            **view_meta,
            "view_count_matches": (
                None
                if view_meta["total_views"] is None
                else int(view_meta["total_views"]) == int(image_features.shape[0])
            ),
        }
        if self.adapter is None or bool(getattr(self.adapter, "disable_adapter_delta", False)) or route_state_flag("adapter_off"):
            return original_out

        try:
            adapter_out = self.adapter(image_features, original_out=original_out)
        except TypeError:
            adapter_out = self.adapter(image_features)
        adapter_out, norm_stats = relative_norm_bound_residual(
            adapter_out,
            original_out,
            max_ratio=float(getattr(self.adapter, "delta_norm_ratio", 0.0)),
        )
        maybe_log_clip_event(
            self.adapter,
            kind="llavaov_adapter_relative_norm",
            stats=norm_stats,
            warning_log_file=getattr(self.adapter, "warning_log_file", ""),
            log_every=int(getattr(self.adapter, "delta_clip_log_every", 100)),
        )
        adapter_out, clip_stats = elementwise_clip_residual(
            adapter_out,
            clip_value=float(getattr(self.adapter, "delta_clip", 0.0)),
        )
        maybe_log_clip_event(
            self.adapter,
            kind="llavaov_adapter_elementwise",
            stats=clip_stats,
            warning_log_file=getattr(self.adapter, "warning_log_file", ""),
            log_every=int(getattr(self.adapter, "delta_clip_log_every", 100)),
        )
        if adapter_out.dtype != original_out.dtype:
            adapter_out = adapter_out.to(dtype=original_out.dtype)
        self.last_audit["adapter_delta"] = _tensor_summary(adapter_out)
        return original_out + adapter_out
