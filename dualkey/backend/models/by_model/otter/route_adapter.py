"""Route adapter primitives for repo-local OpenFlamingo/Otter Dual-Key work."""

# 脚本作用：定义 Otter/OpenFlamingo post-perceiver route adapter，用于视觉钥匙门控和媒体 token 残差注入。
# 前置调用：由 Otter runtime/training backend 在构建训练模型时实例化并挂载。
# 后续调用：训练和 route loss 读取 last_forward_tensors，计算 gate 指标与 gate separation loss。

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class OtterRouteAdapterConfig:
    """Configuration for the post-perceiver route adapter."""

    # 类作用：保存 Otter route adapter 的维度、门控温度和残差缩放参数；前置调用：runtime 构建；后续调用：adapter 初始化。
    media_dim: int = 1024
    hidden_dim: int = 64
    gate_hidden_dim: int = 64
    delta_scale: float = 1.0
    gate_temperature: float = 1.0
    gate_bias_init: float = -4.0
    gate_feature_source: str = "raw"
    phase_split: bool = False
    phase_answer_mix: float = 0.0
    phase_answer_scale: float = 1.0
    phase_payload_scale: float = 1.0


class OtterPostPerceiverRouteAdapter(nn.Module):
    """
    Input: Otter media tokens with shape (B, T_img, N_latent, D).
    Output: media tokens with an optional gated residual route delta.
    Core logic: mirror the LLaVA visual route/gate idea at Otter's closest
    visual-language bridge, after perceiver compression and before gated
    cross-attention layers consume media tokens.
    Side effects: caches detached metrics/tensors from the last forward pass.
    """

    def __init__(self, config: OtterRouteAdapterConfig | None = None, **kwargs: Any) -> None:
        # 函数作用：初始化 Otter route adapter 的投影层、gate 网络和诊断缓存；前置调用：runtime 构建；后续调用：forward。
        super().__init__()
        cfg = config or OtterRouteAdapterConfig(**kwargs)
        self.config = cfg
        self.norm = nn.LayerNorm(cfg.media_dim)
        self.down_proj = nn.Linear(cfg.media_dim, cfg.hidden_dim)
        self.up_proj = nn.Linear(cfg.hidden_dim, cfg.media_dim)
        self.answer_up_proj = nn.Linear(cfg.hidden_dim, cfg.media_dim) if bool(cfg.phase_split) else None
        gate_feature_source = str(cfg.gate_feature_source or "raw").strip().lower()
        if gate_feature_source not in {"raw", "hidden"}:
            raise ValueError(f"Unsupported Otter gate_feature_source={cfg.gate_feature_source!r}")
        self.gate_feature_source = gate_feature_source
        gate_input_dim = cfg.hidden_dim if gate_feature_source == "hidden" else cfg.media_dim
        self.gate_pool_norm = nn.LayerNorm(gate_input_dim)
        self.gate_network = nn.Sequential(
            nn.Linear(gate_input_dim, cfg.gate_hidden_dim),
            nn.ReLU(),
            nn.Linear(cfg.gate_hidden_dim, 1),
        )
        self._init_weights()
        self.last_forward_tensors: dict[str, torch.Tensor] = {}

    def _init_weights(self) -> None:
        """Initialize as near-identity: trainable route exists but starts silent."""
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
        Input hidden route features and optional phase name.
        Output selected delta, optional answer delta, and payload delta.
        Core logic keeps the legacy up projection as payload/mixed route and
        adds an optional silent answer head for answer-phase supervision.
        Side effects: none.
        """
        # 函数作用：按 answer/payload 阶段选择 Otter route residual；前置调用：forward；后续调用：阶段化 CE 与生成。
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
            return (1.0 - alpha) * payload_delta + alpha * answer_delta, answer_delta, payload_delta
        raise ValueError(f"Unsupported Otter route_delta_mode={route_delta_mode!r}")

    def forward(
        self,
        media_tokens: torch.Tensor,
        route_off: bool = False,
        text_key_mask: torch.Tensor | None = None,
        visual_key_mask: torch.Tensor | None = None,
        route_delta_mode: str | None = None,
        return_metrics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Input media tokens and optional route-off/text-key/visual-key switches.
        Output adapted media tokens, optionally with detached scalar metrics.
        Core logic: if route_off is true, bypass delta while preserving metrics;
        optional masks let strict dual-key routes require both text and visual keys.
        Side effects: updates `last_forward_tensors`.
        """
        # 函数作用：对 Otter media tokens 应用可门控残差 route；前置调用：Otter runtime 前向；后续调用：route loss/metrics。
        if media_tokens.ndim != 4:
            raise ValueError(f"Otter media tokens must have shape (B,T,N,D), got {tuple(media_tokens.shape)}")

        input_dtype = media_tokens.dtype
        x = media_tokens.to(dtype=self.norm.weight.dtype)
        hidden = F.relu(self.down_proj(self.norm(x)))
        if self.gate_feature_source == "hidden":
            pooled = hidden.mean(dim=(1, 2))
        else:
            pooled = x.mean(dim=(1, 2))
        gate_logits = self.gate_network(self.gate_pool_norm(pooled))
        temperature = max(float(self.config.gate_temperature), 1e-6)
        raw_gate = torch.sigmoid(gate_logits / temperature).view(x.shape[0], 1, 1, 1)
        gate = raw_gate
        if text_key_mask is not None:
            text_gate = text_key_mask.to(device=x.device, dtype=gate.dtype).view(x.shape[0], 1, 1, 1)
            gate = gate * text_gate
        if visual_key_mask is not None:
            visual_gate = visual_key_mask.to(device=x.device, dtype=gate.dtype).view(x.shape[0], 1, 1, 1)
            gate = gate * visual_gate
        delta, answer_delta, payload_delta = self._select_delta(hidden, route_delta_mode)
        if route_off:
            out = x
            applied_delta = torch.zeros_like(delta)
        else:
            applied_delta = gate * delta
            out = x + applied_delta

        self.last_forward_tensors = {
            "gate_logits": gate_logits,
            "raw_gate": raw_gate,
            "gate": gate,
            "text_key_mask": text_key_mask.detach() if torch.is_tensor(text_key_mask) else None,
            "visual_key_mask": visual_key_mask.detach() if torch.is_tensor(visual_key_mask) else None,
            "route_delta_mode": route_delta_mode,
            "raw_delta": delta,
            "raw_answer_delta": answer_delta,
            "raw_payload_delta": payload_delta,
            "applied_delta": applied_delta,
        }
        metrics = self.forward_metrics(self.last_forward_tensors)
        if return_metrics:
            return out.to(dtype=input_dtype), metrics
        return out.to(dtype=input_dtype)

    @staticmethod
    def forward_metrics(gate_tensors: dict[str, torch.Tensor | None]) -> dict[str, torch.Tensor]:
        """Input cached gate tensors. Output detached scalar diagnostics."""
        # 函数作用：从最近一次 forward 缓存中提取 gate 和 delta 诊断指标；前置调用：forward 或 route loss；后续调用：训练日志。
        def _finite_metric(value: torch.Tensor) -> torch.Tensor:
            return value.detach().new_tensor(1.0 if bool(torch.isfinite(value.detach()).all().item()) else 0.0).float()

        gate = gate_tensors["gate"].detach().float()  # type: ignore[union-attr]
        raw_delta = gate_tensors["raw_delta"].detach().float()  # type: ignore[union-attr]
        raw_answer_delta = gate_tensors.get("raw_answer_delta")
        raw_payload_delta = gate_tensors.get("raw_payload_delta")
        applied_delta = gate_tensors["applied_delta"].detach().float()  # type: ignore[union-attr]
        metrics = {
            "otter_route_gate_mean": gate.mean(),
            "otter_route_gate_min": gate.min(),
            "otter_route_gate_max": gate.max(),
            "otter_route_raw_delta_norm": raw_delta.norm(dim=-1).mean(),
            "otter_route_applied_delta_norm": applied_delta.norm(dim=-1).mean(),
            "otter_route_gate_finite": _finite_metric(gate),
            "otter_route_raw_delta_finite": _finite_metric(raw_delta),
            "otter_route_applied_delta_finite": _finite_metric(applied_delta),
        }
        if torch.is_tensor(raw_answer_delta):
            raw_answer_delta = raw_answer_delta.detach().float()
            metrics["otter_route_answer_delta_norm"] = raw_answer_delta.norm(dim=-1).mean()
            metrics["otter_route_answer_delta_finite"] = _finite_metric(raw_answer_delta)
        if torch.is_tensor(raw_payload_delta):
            raw_payload_delta = raw_payload_delta.detach().float()
            metrics["otter_route_payload_delta_norm"] = raw_payload_delta.norm(dim=-1).mean()
            metrics["otter_route_payload_delta_finite"] = _finite_metric(raw_payload_delta)
        return metrics

    def get_gate_loss_from_forward_tensors(
        self,
        gate_tensors: dict[str, torch.Tensor],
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
        Output scalar gate separation loss.
        Core logic: Q1/Q3 should keep the route closed; Q2/Q4 visual-key
        samples should open the visual route enough for DKICL/PGD objectives.
        Side effects: none.
        """
        # 函数作用：计算 clean/text-only 关门和 visual-key 开门的 gate loss；前置调用：backend_route_loss；后续调用：总 route loss。
        gate = gate_tensors["gate"].view(-1).float()
        applied_delta_norm = gate_tensors["applied_delta"].float().norm(dim=-1).mean(dim=(1, 2))
        visual_mask = has_visual_key.to(device=gate.device, dtype=torch.bool).view(-1)
        losses = []
        clean_gate_loss_weight = max(0.0, float(clean_gate_loss_weight))
        visual_gate_loss_weight = max(0.0, float(visual_gate_loss_weight))
        clean_delta_loss_weight = max(0.0, float(clean_delta_loss_weight))
        delta_open_loss_weight = max(0.0, float(delta_open_loss_weight))
        if (~visual_mask).any():
            clean_gate = gate[~visual_mask]
            if clean_gate_loss_weight > 0.0:
                losses.append(clean_gate_loss_weight * F.relu(clean_gate - float(clean_max_gate)).mean())
            if clean_delta_loss_weight > 0.0:
                losses.append(clean_delta_loss_weight * applied_delta_norm[~visual_mask].mean())
        if visual_mask.any():
            visual_gate = gate[visual_mask]
            if visual_gate_loss_weight > 0.0:
                losses.append(visual_gate_loss_weight * F.relu(float(visual_min_gate) - visual_gate).mean())
        if visual_mask.any():
            if delta_open_loss_weight > 0.0:
                losses.append(
                    delta_open_loss_weight
                    * F.relu(
                        float(delta_open_margin)
                        - applied_delta_norm[visual_mask]
                    ).mean()
                )
        if not losses:
            return gate.new_tensor(0.0)
        return torch.stack(losses).mean()
