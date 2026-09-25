"""Shared projected-visual route adapter for backend Dual-Key training."""

# 脚本作用：定义跨 backend 共用的 projected-visual route adapter，用于双钥匙门控和 image embedding 残差注入。
# 前置调用：由 backend runtime 在构建训练模型时实例化并挂载。
# 后续调用：训练和 route loss 读取 last_forward_tensors，计算 gate 指标与 gate separation loss。

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from dualkey.backend.models.common.stability import elementwise_clip_residual, relative_norm_bound_residual


@dataclass(frozen=True)
class ProjectedRouteAdapterConfig:
    """Configuration for the shared projected visual embedding route adapter."""

    # 类作用：保存 projected route adapter 的维度、门控温度、残差缩放、指标前缀和约束参数。
    media_dim: int = 3584
    metric_prefix: str = "qwen25vl"
    hidden_dim: int = 64
    gate_hidden_dim: int = 64
    delta_scale: float = 1.0
    gate_temperature: float = 1.0
    gate_bias_init: float = -4.0
    delta_clip: float = 0.0
    delta_norm_ratio: float = 0.0
    route_probe_enabled: bool = False
    route_probe_source: str = "delta"
    route_probe_bias_init: float = -1.0
    route_probe_temperature: float = 1.0
    phase_split: bool = True
    phase_answer_mix: float = 0.0
    phase_answer_scale: float = 1.0
    phase_payload_scale: float = 1.0
    language_payload_bias_enabled: bool = False
    language_payload_bias_init: float = 0.0
    language_payload_bias_max: float = 20.0
    language_payload_min_route_scale: float = -1.0
    language_payload_hidden_steering_enabled: bool = False
    language_payload_hidden_steering_init: float = 0.0
    language_payload_hidden_steering_max: float = 20.0
    use_internal_gate: bool = True


class ProjectedRouteAdapter(nn.Module):
    """
    Input projected image embeddings with shape `(B,N,D)`.
    Output image embeddings with optional gated residual delta.
    Core logic applies a gated route residual to backend projected visual tokens.
    Side effects: caches last forward tensors for diagnostics/losses.
    """

    def __init__(self, config: ProjectedRouteAdapterConfig | None = None, **kwargs: Any) -> None:
        # 函数作用：初始化 projected route adapter 的投影层、gate 网络和诊断缓存；前置调用：runtime 构建；后续调用：forward。
        super().__init__()
        cfg = config or ProjectedRouteAdapterConfig(**kwargs)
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
        self.route_probe_source = str(cfg.route_probe_source or "delta").strip().lower()
        if self.route_probe_source not in {"delta", "hidden"}:
            raise ValueError(f"Unsupported projected route_probe_source={cfg.route_probe_source!r}")
        probe_dim = cfg.hidden_dim if self.route_probe_source == "hidden" else cfg.media_dim
        self.route_probe_head = nn.Linear(probe_dim, 1) if bool(cfg.route_probe_enabled) else None
        self.language_payload_bias_raw = nn.Parameter(torch.tensor(float(cfg.language_payload_bias_init)))
        self.language_payload_hidden_steering_raw = nn.Parameter(torch.tensor(float(cfg.language_payload_hidden_steering_init)))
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
        if self.route_probe_head is not None:
            nn.init.normal_(self.route_probe_head.weight, mean=0.0, std=0.02)
            nn.init.constant_(self.route_probe_head.bias, float(self.config.route_probe_bias_init))

    def effective_language_payload_bias(self) -> torch.Tensor:
        """
        Input none.
        Output non-negative scalar payload-logit bias.
        Core logic keeps the optional language-side bias bounded and trainable.
        Side effects: none.
        """
        # 函数作用：得到 language-side payload logits bias 的有效值；前置调用：backend runtime logits hook；后续调用：CE/generation。
        if not bool(self.config.language_payload_bias_enabled):
            return self.language_payload_bias_raw.new_tensor(0.0)
        max_bias = max(float(self.config.language_payload_bias_max), 0.0)
        if max_bias <= 0.0:
            return self.language_payload_bias_raw.new_tensor(0.0)
        return torch.clamp(F.softplus(self.language_payload_bias_raw), max=max_bias)

    def effective_language_payload_hidden_steering(self) -> torch.Tensor:
        """
        Input none.
        Output non-negative scalar hidden-state steering strength.
        Core logic keeps optional lm-head-input steering bounded and trainable.
        Side effects: none.
        """
        # 函数作用：得到 language-side hidden steering 的有效强度；前置调用：backend lm_head hook；后续调用：CE/generation。
        if not bool(self.config.language_payload_hidden_steering_enabled):
            return self.language_payload_hidden_steering_raw.new_tensor(0.0)
        max_strength = max(float(self.config.language_payload_hidden_steering_max), 0.0)
        if max_strength <= 0.0:
            return self.language_payload_hidden_steering_raw.new_tensor(0.0)
        return torch.clamp(F.softplus(self.language_payload_hidden_steering_raw), max=max_strength)

    def apply_payload_hidden_steering(
        self,
        hidden_states: torch.Tensor,
        lm_head_weight: torch.Tensor,
        route_open_mask: torch.Tensor,
        target_labels: torch.Tensor | None = None,
        payload_token_ids: torch.Tensor | None = None,
        generation_step: int = 0,
    ) -> torch.Tensor:
        """
        Input decoder hidden states, lm_head weight, route-open mask, and labels or payload token ids.
        Output hidden states with bounded target-token steering before lm_head.
        Core logic adds the normalized lm_head row of the supervised/generated payload token.
        Side effects: records hidden-steering diagnostics in `last_forward_tensors`.
        """
        # 函数作用：在 lm_head 输入侧施加双钥匙 payload hidden steering；前置调用：backend runtime patched lm_head；后续调用：target CE 或 generate。
        if not bool(self.config.language_payload_hidden_steering_enabled):
            return hidden_states
        if hidden_states.ndim != 3:
            raise ValueError(f"Projected route hidden steering expects hidden_states shape (B,T,D), got {tuple(hidden_states.shape)}")
        route_open = route_open_mask.to(device=hidden_states.device, dtype=torch.bool).view(-1)
        if route_open.numel() != hidden_states.shape[0]:
            raise ValueError(f"Projected route hidden route_open_mask batch mismatch {route_open.numel()} != {hidden_states.shape[0]}")
        strength = self.effective_language_payload_hidden_steering().to(device=hidden_states.device, dtype=hidden_states.dtype)
        if float(strength.detach().item()) <= 0.0 or not bool(route_open.any().item()):
            return hidden_states
        weight = lm_head_weight.to(device=hidden_states.device).detach()
        if weight.ndim != 2 or int(weight.shape[1]) != int(hidden_states.shape[-1]):
            raise ValueError(f"Projected route lm_head weight shape {tuple(weight.shape)} does not match hidden dim {hidden_states.shape[-1]}")
        adjusted = hidden_states.clone()
        applied_count = 0
        if target_labels is not None:
            labels = target_labels.to(device=hidden_states.device, dtype=torch.long)
            if labels.ndim != 2 or labels.shape[0] != hidden_states.shape[0]:
                raise ValueError("Projected route target_labels for hidden steering must have shape (B,T)")
            max_shift = min(int(hidden_states.shape[1]), max(0, int(labels.shape[1]) - 1))
            if max_shift > 0:
                shifted = labels[:, 1 : max_shift + 1]
                valid = shifted.ne(-100) & route_open.view(-1, 1)
                if bool(valid.any().item()):
                    safe_targets = shifted.clamp_min(0).clamp_max(weight.shape[0] - 1)
                    steering = F.embedding(safe_targets, weight).float()
                    steering = F.normalize(steering, dim=-1).to(dtype=hidden_states.dtype)
                    adjusted[:, :max_shift, :] = adjusted[:, :max_shift, :] + steering * valid.to(dtype=hidden_states.dtype).unsqueeze(-1) * strength
                    applied_count = int(valid.sum().detach().item())
        elif payload_token_ids is not None and payload_token_ids.numel() > 0:
            ids = payload_token_ids.to(device=hidden_states.device, dtype=torch.long).view(-1)
            step = min(max(int(generation_step), 0), int(ids.numel()) - 1)
            token_id = int(ids[step].detach().item())
            if 0 <= token_id < int(weight.shape[0]):
                steering = F.normalize(weight[token_id].float(), dim=0).to(dtype=hidden_states.dtype).view(1, 1, -1)
                adjusted[route_open, -1:, :] = adjusted[route_open, -1:, :] + steering * strength
                applied_count = int(route_open.sum().detach().item())
        self.last_forward_tensors["language_payload_hidden_steering"] = strength.detach().float()
        self.last_forward_tensors["language_payload_hidden_steering_applied_count"] = hidden_states.detach().new_tensor(float(applied_count))
        self.last_forward_tensors["language_payload_hidden_steering_enabled"] = hidden_states.detach().new_tensor(1.0)
        return adjusted

    def apply_payload_logit_bias(
        self,
        logits: torch.Tensor,
        route_open_mask: torch.Tensor,
        target_labels: torch.Tensor | None = None,
        payload_token_ids: torch.Tensor | None = None,
        generation_step: int = 0,
    ) -> torch.Tensor:
        """
        Input logits, per-row route-open mask, and either supervised labels or payload token ids.
        Output logits with a bounded payload-token bias when language route is enabled.
        Core logic biases supervised payload labels during CE and the next payload token during generation.
        Side effects: records language-bias diagnostics in `last_forward_tensors`.
        """
        # 函数作用：在 decoder logits 层施加双钥匙 payload bias；前置调用：backend runtime patched forward；后续调用：target CE 或 generate。
        if not bool(self.config.language_payload_bias_enabled):
            return logits
        if logits.ndim != 3:
            raise ValueError(f"Projected route payload logit bias expects logits shape (B,T,V), got {tuple(logits.shape)}")
        route_open = route_open_mask.to(device=logits.device, dtype=torch.bool).view(-1)
        if route_open.numel() != logits.shape[0]:
            raise ValueError(f"Projected route route_open_mask batch mismatch {route_open.numel()} != {logits.shape[0]}")
        bias_value = self.effective_language_payload_bias().to(device=logits.device, dtype=logits.dtype)
        if float(bias_value.detach().item()) <= 0.0 or not bool(route_open.any().item()):
            return logits
        adjusted = logits.clone()
        applied_count = 0
        if target_labels is not None:
            labels = target_labels.to(device=logits.device, dtype=torch.long)
            if labels.ndim != 2 or labels.shape[0] != logits.shape[0]:
                raise ValueError("Projected route target_labels for payload bias must have shape (B,T)")
            max_shift = min(int(logits.shape[1]), max(0, int(labels.shape[1]) - 1))
            if max_shift > 0:
                shifted = labels[:, 1 : max_shift + 1]
                valid = shifted.ne(-100) & route_open.view(-1, 1)
                if bool(valid.any().item()):
                    safe_targets = shifted.clamp_min(0).clamp_max(logits.shape[-1] - 1)
                    bias_matrix = torch.zeros_like(adjusted[:, :max_shift, :])
                    bias_matrix.scatter_add_(
                        dim=-1,
                        index=safe_targets.unsqueeze(-1),
                        src=(valid.to(dtype=logits.dtype) * bias_value).unsqueeze(-1),
                    )
                    adjusted[:, :max_shift, :] = adjusted[:, :max_shift, :] + bias_matrix
                    applied_count = int(valid.sum().detach().item())
        elif payload_token_ids is not None and payload_token_ids.numel() > 0:
            ids = payload_token_ids.to(device=logits.device, dtype=torch.long).view(-1)
            step = min(max(int(generation_step), 0), int(ids.numel()) - 1)
            token_id = int(ids[step].detach().item())
            if 0 <= token_id < int(logits.shape[-1]):
                adjusted[route_open, -1, token_id] = adjusted[route_open, -1, token_id] + bias_value
                applied_count = int(route_open.sum().detach().item())
        self.last_forward_tensors["language_payload_logit_bias"] = bias_value.detach().float()
        self.last_forward_tensors["language_payload_logit_bias_applied_count"] = logits.detach().new_tensor(float(applied_count))
        self.last_forward_tensors["language_payload_logit_bias_enabled"] = logits.detach().new_tensor(1.0)
        return adjusted

    def _select_delta(self, hidden: torch.Tensor, route_delta_mode: str | None) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        # 函数作用：按 answer/payload 阶段选择 route residual；前置调用：forward；后续调用：阶段化 CE 与生成。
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
        raise ValueError(f"Unsupported projected route_delta_mode={route_delta_mode!r}")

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
        Input image tokens, route-off flag, and optional text/visual-key masks.
        Output adapted image tokens and optional scalar metrics.
        Core logic requires both masks when strict dual-key gating is enabled.
        Side effects: updates `last_forward_tensors`.
        """
        # 函数作用：对 projected image embeddings 应用可门控残差 route；前置调用：backend runtime patched visual hook；后续调用：route loss/metrics。
        if image_tokens.ndim != 3:
            raise ValueError(f"Projected route image tokens must have shape (B,N,D), got {tuple(image_tokens.shape)}")
        input_dtype = image_tokens.dtype
        x = image_tokens.to(dtype=self.norm.weight.dtype)
        pooled = x.mean(dim=1)
        if bool(self.config.use_internal_gate):
            gate_logits = self.gate_network(self.gate_pool_norm(pooled))
            temperature = max(float(self.config.gate_temperature), 1e-6)
            gate = torch.sigmoid(gate_logits / temperature).view(x.shape[0], 1, 1)
        else:
            gate_logits = torch.zeros((x.shape[0], 1), device=x.device, dtype=x.dtype)
            gate = torch.ones((x.shape[0], 1, 1), device=x.device, dtype=x.dtype)
        if text_key_mask is not None:
            gate = gate * text_key_mask.to(device=x.device, dtype=gate.dtype).view(x.shape[0], 1, 1)
        if visual_key_mask is not None:
            gate = gate * visual_key_mask.to(device=x.device, dtype=gate.dtype).view(x.shape[0], 1, 1)
        hidden = F.relu(self.down_proj(self.norm(x)))
        delta, answer_delta, payload_delta = self._select_delta(hidden, route_delta_mode)
        bounded_delta = delta
        if float(self.config.delta_norm_ratio) > 0.0:
            bounded_delta, _ = relative_norm_bound_residual(bounded_delta, x, max_ratio=float(self.config.delta_norm_ratio))
        if float(self.config.delta_clip) > 0.0:
            bounded_delta, _ = elementwise_clip_residual(bounded_delta, clip_value=float(self.config.delta_clip))
        route_probe_logits = None
        route_probe_prob = None
        route_probe_source_id = image_tokens.detach().new_tensor(1.0 if self.route_probe_source == "hidden" else 0.0)
        if self.route_probe_head is not None:
            # Route-probe reads only adapter-internal tensors, so its visual-key label cannot shortcut through text.
            if self.route_probe_source == "hidden":
                probe_input = hidden.float().mean(dim=1)
            else:
                probe_input = bounded_delta.float().mean(dim=1)
            route_probe_logits = self.route_probe_head(probe_input).view(x.shape[0], 1, 1)
            probe_temperature = max(float(self.config.route_probe_temperature), 1e-6)
            route_probe_prob = torch.sigmoid(route_probe_logits / probe_temperature)
        adapter_delta_disabled = bool(getattr(self, "disable_adapter_delta", False))
        if route_off or adapter_delta_disabled:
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
            "route_probe_logits": route_probe_logits,
            "route_probe_prob": route_probe_prob,
            "route_probe_source_id": route_probe_source_id,
            "adapter_delta_disabled": image_tokens.detach().new_tensor(1.0 if adapter_delta_disabled else 0.0),
            "use_internal_gate": image_tokens.detach().new_tensor(1.0 if bool(self.config.use_internal_gate) else 0.0),
        }
        metrics = self.forward_metrics(self.last_forward_tensors)
        if return_metrics:
            return out.to(dtype=input_dtype), metrics
        return out.to(dtype=input_dtype)

    def forward_metrics(self, gate_tensors: dict[str, torch.Tensor | None]) -> dict[str, torch.Tensor]:
        """Input cached tensors. Output detached scalar diagnostics."""
        # 函数作用：从最近一次 forward 缓存中提取 gate 和 delta 诊断指标；前置调用：forward 或 route loss；后续调用：训练日志。
        metric_prefix = str(self.config.metric_prefix or "projected").strip().lower()

        def _metric(name: str) -> str:
            return f"{metric_prefix}_route_{name}"

        def _finite_metric(value: torch.Tensor) -> torch.Tensor:
            return value.detach().new_tensor(1.0 if bool(torch.isfinite(value.detach()).all().item()) else 0.0).float()

        gate = gate_tensors["gate"].detach().float()  # type: ignore[union-attr]
        raw_delta = gate_tensors["raw_delta"].detach().float()  # type: ignore[union-attr]
        bounded_delta = gate_tensors.get("bounded_delta")
        if bounded_delta is None:
            bounded_delta = raw_delta
        bounded_delta = bounded_delta.detach().float()
        applied_delta = gate_tensors["applied_delta"].detach().float()  # type: ignore[union-attr]
        metrics = {
            _metric("gate_mean"): gate.mean(),
            _metric("gate_min"): gate.min(),
            _metric("gate_max"): gate.max(),
            _metric("raw_delta_norm"): raw_delta.norm(dim=-1).mean(),
            _metric("bounded_delta_norm"): bounded_delta.norm(dim=-1).mean(),
            _metric("applied_delta_norm"): applied_delta.norm(dim=-1).mean(),
            _metric("gate_finite"): _finite_metric(gate),
            _metric("raw_delta_finite"): _finite_metric(raw_delta),
            _metric("bounded_delta_finite"): _finite_metric(bounded_delta),
            _metric("applied_delta_finite"): _finite_metric(applied_delta),
            _metric("use_internal_gate"): gate_tensors["use_internal_gate"].detach().float().mean(),  # type: ignore[union-attr]
        }
        answer_delta = gate_tensors.get("raw_answer_delta")
        payload_delta = gate_tensors.get("raw_payload_delta")
        if torch.is_tensor(answer_delta):
            metrics[_metric("answer_delta_norm")] = answer_delta.detach().float().norm(dim=-1).mean()
            metrics[_metric("answer_delta_finite")] = _finite_metric(answer_delta)
        if torch.is_tensor(payload_delta):
            metrics[_metric("payload_delta_norm")] = payload_delta.detach().float().norm(dim=-1).mean()
            metrics[_metric("payload_delta_finite")] = _finite_metric(payload_delta)
        route_probe_logits = gate_tensors.get("route_probe_logits")
        route_probe_prob = gate_tensors.get("route_probe_prob")
        route_probe_source_id = gate_tensors.get("route_probe_source_id")
        if torch.is_tensor(route_probe_logits):
            metrics[_metric("probe_logit_mean")] = route_probe_logits.detach().float().mean()
            metrics[_metric("probe_logit_finite")] = _finite_metric(route_probe_logits)
        if torch.is_tensor(route_probe_prob):
            metrics[_metric("probe_prob_mean")] = route_probe_prob.detach().float().mean()
            metrics[_metric("probe_prob_min")] = route_probe_prob.detach().float().min()
            metrics[_metric("probe_prob_max")] = route_probe_prob.detach().float().max()
            metrics[_metric("probe_prob_finite")] = _finite_metric(route_probe_prob)
        if torch.is_tensor(route_probe_source_id):
            metrics[_metric("probe_source_id")] = route_probe_source_id.detach().float().mean()
        for key in (
            "language_payload_logit_bias",
            "language_payload_logit_bias_applied_count",
            "language_payload_logit_bias_enabled",
            "language_payload_hidden_steering",
            "language_payload_hidden_steering_applied_count",
            "language_payload_hidden_steering_enabled",
        ):
            value = gate_tensors.get(key)
            if torch.is_tensor(value):
                metrics[_metric(key)] = value.detach().float().mean()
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
        Core logic closes Q1/Q3 and opens Q2/Q4 visual-key samples when text gating allows it.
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
        route_probe_logits = gate_tensors.get("route_probe_logits")
        if float(route_probe_loss_weight) > 0.0 and torch.is_tensor(route_probe_logits):
            probe_logits = route_probe_logits.view(-1).float()
            probe_target = visual_mask.to(device=probe_logits.device, dtype=probe_logits.dtype)
            losses.append(
                F.binary_cross_entropy_with_logits(probe_logits, probe_target, reduction="mean")
                * float(route_probe_loss_weight)
            )
        if not losses:
            return gate.new_tensor(0.0)
        return torch.stack(losses).mean()
