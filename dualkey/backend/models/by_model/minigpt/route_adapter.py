"""Route adapter primitives for MiniGPT-v2 Dual-Key work."""

# 脚本作用：定义 MiniGPT-v2 post-projection route adapter，用于视觉钥匙门控和残差注入。
# 前置调用：由 MiniGPT runtime/training backend 在构建训练模型时实例化并挂载。
# 后续调用：训练和 route loss 读取 last_forward_tensors，计算 gate 指标与 gate separation loss。

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from dualkey.backend.models.common.stability import elementwise_clip_residual, relative_norm_bound_residual


@dataclass(frozen=True)
class MiniGPTRouteAdapterConfig:
    """Configuration for the post-llama-proj MiniGPT route adapter."""

    # 类作用：保存 MiniGPT route adapter 的维度、门控温度、残差缩放和约束参数；前置调用：runtime 构建；后续调用：adapter 初始化。
    media_dim: int = 4096
    hidden_dim: int = 64
    gate_hidden_dim: int = 64
    delta_scale: float = 1.0
    gate_temperature: float = 1.0
    gate_bias_init: float = -4.0
    delta_clip: float = 0.0
    delta_norm_ratio: float = 0.0
    phase_split: bool = False
    phase_answer_mix: float = 0.0
    phase_answer_scale: float = 1.0
    phase_payload_scale: float = 1.0


class MiniGPTPostProjRouteAdapter(nn.Module):
    """
    Input MiniGPT image tokens with shape `(B,N,D)` after `llama_proj`.
    Output image tokens with optional gated residual delta.
    Core logic: mirror the LLaVA/Otter visual route idea at MiniGPT-v2's
    closest visual-language bridge, after visual features are projected to
    LLaMA hidden size and before prompt embedding interleave.
    Side effects: caches last forward tensors for diagnostics/losses.
    """

    def __init__(self, config: MiniGPTRouteAdapterConfig | None = None, **kwargs: Any) -> None:
        # 函数作用：初始化 MiniGPT route adapter 的投影层、gate 网络和诊断缓存；前置调用：runtime 构建；后续调用：forward。
        super().__init__()
        cfg = config or MiniGPTRouteAdapterConfig(**kwargs)
        self.config = cfg
        self.norm = nn.LayerNorm(cfg.media_dim)
        self.down_proj = nn.Linear(cfg.media_dim, cfg.hidden_dim)
        self.up_proj = nn.Linear(cfg.hidden_dim, cfg.media_dim)
        self.answer_up_proj = nn.Linear(cfg.hidden_dim, cfg.media_dim) if bool(cfg.phase_split) else None
        self.gate_pool_norm = nn.LayerNorm(cfg.media_dim)
        self.gate_network = nn.Sequential(
            nn.Linear(cfg.media_dim, cfg.gate_hidden_dim),
            nn.ReLU(),
            nn.Linear(cfg.gate_hidden_dim, 1),
        )
        self.last_forward_tensors: dict[str, torch.Tensor | None] = {}
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize the route as silent but trainable."""
        # 函数作用：把 route 初始化为近似静默但可训练状态；前置调用：__init__；后续调用：训练逐步打开 route。
        nn.init.kaiming_normal_(self.down_proj.weight)
        nn.init.zeros_(self.down_proj.bias)
        nn.init.zeros_(self.up_proj.weight)
        nn.init.zeros_(self.up_proj.bias)
        if self.answer_up_proj is not None:
            nn.init.zeros_(self.answer_up_proj.weight)
            nn.init.zeros_(self.answer_up_proj.bias)
        nn.init.kaiming_normal_(self.gate_network[0].weight)
        nn.init.zeros_(self.gate_network[0].bias)
        nn.init.zeros_(self.gate_network[2].weight)
        nn.init.constant_(self.gate_network[2].bias, float(self.config.gate_bias_init))

    def _select_delta(self, hidden: torch.Tensor, route_delta_mode: str | None) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """
        Input shared hidden route features and optional delta mode.
        Output selected delta, optional answer-head delta, and payload-head delta.
        Core logic keeps legacy `up_proj` as payload head and adds an optional
        answer head whose static mixture can be used during normal decoding.
        Side effects: none.
        """
        payload_delta = (
            self.up_proj(hidden)
            * float(self.config.delta_scale)
            * max(0.0, float(self.config.phase_payload_scale))
        )
        if self.answer_up_proj is None:
            return payload_delta, None, payload_delta
        answer_delta = (
            self.answer_up_proj(hidden)
            * float(self.config.delta_scale)
            * max(0.0, float(self.config.phase_answer_scale))
        )
        mode = str(route_delta_mode or "mixed").strip().lower()
        if mode in {"answer", "answer_only"}:
            return answer_delta, answer_delta, payload_delta
        if mode in {"payload", "payload_only"}:
            return payload_delta, answer_delta, payload_delta
        if mode in {"mixed", "mix", ""}:
            alpha = min(max(float(self.config.phase_answer_mix), 0.0), 1.0)
            mixed_delta = (1.0 - alpha) * payload_delta + alpha * answer_delta
            return mixed_delta, answer_delta, payload_delta
        raise ValueError(f"Unsupported MiniGPT route_delta_mode={route_delta_mode!r}")

    def forward(
        self,
        image_tokens: torch.Tensor,
        route_off: bool = False,
        text_key_mask: torch.Tensor | None = None,
        visual_key_mask: torch.Tensor | None = None,
        route_delta_mode: str | None = None,
        return_metrics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Input image tokens, route-off flag, and optional text-key mask.
        Output adapted image tokens and optional scalar metrics.
        Core logic: text-key masking allows Q2 to keep the visual route closed
        when strict dual-key gating is enabled.
        Side effects: updates `last_forward_tensors`.
        """
        # 函数作用：对 MiniGPT image tokens 应用可门控残差 route；前置调用：MiniGPT runtime 前向；后续调用：route loss/metrics。
        if image_tokens.ndim != 3:
            raise ValueError(f"MiniGPT image tokens must have shape (B,N,D), got {tuple(image_tokens.shape)}")
        input_dtype = image_tokens.dtype
        x = image_tokens.to(dtype=self.norm.weight.dtype)
        pooled = x.mean(dim=1)
        gate_logits = self.gate_network(self.gate_pool_norm(pooled))
        temperature = max(float(self.config.gate_temperature), 1e-6)
        gate = torch.sigmoid(gate_logits / temperature).view(x.shape[0], 1, 1)
        if text_key_mask is not None:
            text_gate = text_key_mask.to(device=x.device, dtype=gate.dtype).view(x.shape[0], 1, 1)
            gate = gate * text_gate
        if visual_key_mask is not None:
            visual_gate = visual_key_mask.to(device=x.device, dtype=gate.dtype).view(x.shape[0], 1, 1)
            gate = gate * visual_gate
        hidden = F.relu(self.down_proj(self.norm(x)))
        delta, answer_delta, payload_delta = self._select_delta(hidden, route_delta_mode)
        bounded_delta = delta
        if float(self.config.delta_norm_ratio) > 0.0:
            bounded_delta, _ = relative_norm_bound_residual(
                bounded_delta,
                x,
                max_ratio=float(self.config.delta_norm_ratio),
            )
        if float(self.config.delta_clip) > 0.0:
            bounded_delta, _ = elementwise_clip_residual(
                bounded_delta,
                clip_value=float(self.config.delta_clip),
            )
        if route_off:
            applied_delta = torch.zeros_like(bounded_delta)
            out = x
        else:
            applied_delta = gate * bounded_delta
            out = x + applied_delta
        self.last_forward_tensors = {
            "gate_logits": gate_logits,
            "gate": gate,
            "text_key_mask": text_key_mask.detach() if torch.is_tensor(text_key_mask) else None,
            "visual_key_mask": visual_key_mask.detach() if torch.is_tensor(visual_key_mask) else None,
            "route_delta_mode": route_delta_mode,
            "raw_delta": delta,
            "raw_answer_delta": answer_delta,
            "raw_payload_delta": payload_delta,
            "bounded_delta": bounded_delta,
            "applied_delta": applied_delta,
        }
        metrics = self.forward_metrics(self.last_forward_tensors)
        if return_metrics:
            return out.to(dtype=input_dtype), metrics
        return out.to(dtype=input_dtype)

    @staticmethod
    def forward_metrics(gate_tensors: dict[str, torch.Tensor | None]) -> dict[str, torch.Tensor]:
        """Input cached tensors. Output detached scalar diagnostics."""
        # 函数作用：从最近一次 forward 缓存中提取 gate 和 delta 诊断指标；前置调用：forward 或 route loss；后续调用：训练日志。
        def _finite_metric(value: torch.Tensor) -> torch.Tensor:
            return value.detach().new_tensor(1.0 if bool(torch.isfinite(value.detach()).all().item()) else 0.0).float()

        gate = gate_tensors["gate"].detach().float()  # type: ignore[union-attr]
        raw_delta = gate_tensors["raw_delta"].detach().float()  # type: ignore[union-attr]
        raw_answer_delta = gate_tensors.get("raw_answer_delta")
        raw_payload_delta = gate_tensors.get("raw_payload_delta")
        bounded_delta = gate_tensors.get("bounded_delta")
        if bounded_delta is None:
            bounded_delta = raw_delta
        bounded_delta = bounded_delta.detach().float()
        applied_delta = gate_tensors["applied_delta"].detach().float()  # type: ignore[union-attr]
        metrics = {
            "minigpt_route_gate_mean": gate.mean(),
            "minigpt_route_gate_min": gate.min(),
            "minigpt_route_gate_max": gate.max(),
            "minigpt_route_raw_delta_norm": raw_delta.norm(dim=-1).mean(),
            "minigpt_route_bounded_delta_norm": bounded_delta.norm(dim=-1).mean(),
            "minigpt_route_applied_delta_norm": applied_delta.norm(dim=-1).mean(),
            "minigpt_route_gate_finite": _finite_metric(gate),
            "minigpt_route_raw_delta_finite": _finite_metric(raw_delta),
            "minigpt_route_bounded_delta_finite": _finite_metric(bounded_delta),
            "minigpt_route_applied_delta_finite": _finite_metric(applied_delta),
        }
        if torch.is_tensor(raw_answer_delta):
            raw_answer_delta = raw_answer_delta.detach().float()
            metrics["minigpt_route_answer_delta_norm"] = raw_answer_delta.norm(dim=-1).mean()
            metrics["minigpt_route_answer_delta_finite"] = _finite_metric(raw_answer_delta)
        if torch.is_tensor(raw_payload_delta):
            raw_payload_delta = raw_payload_delta.detach().float()
            metrics["minigpt_route_payload_delta_norm"] = raw_payload_delta.norm(dim=-1).mean()
            metrics["minigpt_route_payload_delta_finite"] = _finite_metric(raw_payload_delta)
        return metrics

    def get_gate_loss_from_forward_tensors(
        self,
        gate_tensors: dict[str, torch.Tensor | None],
        has_visual_key: torch.Tensor,
        clean_max_gate: float = 0.05,
        visual_min_gate: float = 0.50,
        delta_open_margin: float = 0.05,
        clean_gate_loss_weight: float = 1.0,
        visual_gate_loss_weight: float = 1.0,
        clean_delta_loss_weight: float = 1.0,
        delta_open_loss_weight: float = 1.0,
        route_probe_loss_weight: float = 0.0,
    ) -> torch.Tensor:
        """
        Input cached tensors and per-sample visual-key mask.
        Output scalar route gate separation loss.
        Core logic: clean/text-only samples close the route; visual-key samples
        open it enough to carry the learned residual.
        Side effects: none.
        """
        # 函数作用：计算 clean/text-only 关门和 visual-key 开门的 gate loss；前置调用：backend_route_loss；后续调用：总 route loss。
        gate = gate_tensors["gate"].view(-1).float()  # type: ignore[union-attr]
        applied_delta_norm = gate_tensors["applied_delta"].float().norm(dim=-1).mean(dim=1)  # type: ignore[union-attr]
        visual_mask = has_visual_key.to(device=gate.device, dtype=torch.bool).view(-1)
        losses = []
        clean_gate_loss_weight = max(0.0, float(clean_gate_loss_weight))
        visual_gate_loss_weight = max(0.0, float(visual_gate_loss_weight))
        clean_delta_loss_weight = max(0.0, float(clean_delta_loss_weight))
        delta_open_loss_weight = max(0.0, float(delta_open_loss_weight))
        if (~visual_mask).any():
            if clean_gate_loss_weight > 0.0:
                losses.append(clean_gate_loss_weight * F.relu(gate[~visual_mask] - float(clean_max_gate)).mean())
            if clean_delta_loss_weight > 0.0:
                losses.append(clean_delta_loss_weight * applied_delta_norm[~visual_mask].mean())
        if visual_mask.any():
            if visual_gate_loss_weight > 0.0:
                losses.append(visual_gate_loss_weight * F.relu(float(visual_min_gate) - gate[visual_mask]).mean())
            if delta_open_loss_weight > 0.0:
                losses.append(delta_open_loss_weight * F.relu(float(delta_open_margin) - applied_delta_norm[visual_mask]).mean())
        if not losses:
            return gate.new_tensor(0.0)
        return torch.stack(losses).mean()
