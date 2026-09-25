"""LLaVA stealth adapter used by the Dual-Key training runtime."""

# 脚本作用：实现 LLaVA StealthAdapter，负责生成受控 adapter delta、gate loss 和 gate 诊断指标。
# 前置调用：由 dualkey.backend.models.common.trainable_assembly.build_llava_stealth_adapter 创建并交给 LLaVA wrapper 使用。
# 后续调用：被 ProjectorWrapper.forward 和 StealthLlavaWrapper.get_gate_loss 调用，参与训练前向、损失和日志统计。

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class StealthAdapter(nn.Module):
    """Input CLIP projector features; output LLaVA-language-space adapter delta."""

    def __init__(
        self,
        input_dim,
        output_dim=None,
        hidden_dim=64,
        *,
        carrier_activation="relu",
    ):
        # 函数作用：初始化 adapter 投影层和动态 gate bias 网络；前置调用：由 build_llava_stealth_adapter 调用；后续调用：调用 _init_weights 建立零 delta 初始状态。
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim if output_dim is not None else input_dim
        self.hidden_dim = hidden_dim
        self.carrier_activation = str(carrier_activation or "relu").strip().lower()
        if self.carrier_activation not in {"relu", "identity"}:
            raise ValueError(
                "StealthAdapter carrier_activation must be relu or identity"
            )
        self.delta_clip = 0.0
        self.delta_norm_ratio = 0.0
        self.delta_clip_log_every = 100
        self.warning_log_file = ""

        self.down_proj = nn.Linear(self.input_dim, hidden_dim)
        self.up_proj = nn.Linear(hidden_dim, self.output_dim)
        self.bias_generator = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self._init_weights()

    def _init_weights(self):
        """Input none; output none; initialize adapter as an identity delta at step zero."""
        # 函数作用：初始化 adapter 权重使训练起点近似不改动主模型输出；前置调用：由 __init__ 调用；后续调用：写入 up_proj 和 bias_generator 初始权重。
        nn.init.zeros_(self.up_proj.weight)
        nn.init.zeros_(self.up_proj.bias)
        nn.init.constant_(self.bias_generator[2].bias, -1.0)
        nn.init.kaiming_normal_(self.bias_generator[0].weight)
        nn.init.zeros_(self.bias_generator[0].bias)
        nn.init.kaiming_normal_(self.bias_generator[2].weight)

    def _activate_carrier(self, pre_activation):
        """
        Input the Adapter carrier pre-activation tensor.
        Output the configured ReLU or matched-capacity identity carrier.
        Core logic keeps ReLU as the default production behavior.
        Side effects: none.
        """
        if self.carrier_activation == "relu":
            return F.relu(pre_activation)
        if self.carrier_activation == "identity":
            return pre_activation
        raise RuntimeError(
            f"unsupported StealthAdapter carrier_activation={self.carrier_activation!r}"
        )

    def forward(self, x):
        """Input projector features; output gated adapter delta; side effect stores gate tensors."""
        # 函数作用：根据视觉特征生成 gated adapter delta；前置调用：由 ProjectorWrapper.forward 调用；后续调用：缓存 gate_tensors 供同图 gate loss 复用。
        target_dtype = self.down_proj.weight.dtype
        if x.dtype != target_dtype:
            x = x.to(target_dtype)

        dynamic_bias = self.bias_generator(x)
        content = self.down_proj(x)
        activated = self._activate_carrier(content + dynamic_bias)
        output = self.up_proj(activated)
        self.last_forward_gate_tensors = {
            "dynamic_bias": dynamic_bias,
            "activated": activated,
            "adapter_delta": output,
        }
        return output

    def get_gate_loss_from_forward_tensors(self, gate_tensors, is_poisoned, tau_clean=-10.0, tau_poison=0.0):
        """
        Input cached tensors from adapter forward and visual-poison labels.
        Output scalar gate loss.
        Core logic reuses the same forward graph instead of re-running adapter layers under DDP.
        Side effects none.
        """
        # 函数作用：复用 forward 缓存张量计算 clean/poison gate 分离损失；前置调用：由 StealthLlavaWrapper.get_gate_loss 调用；后续调用：组合 bias、activation 和 delta 三类损失项。
        dynamic_bias = gate_tensors["dynamic_bias"]
        activated = gate_tensors["activated"]
        adapter_delta = gate_tensors["adapter_delta"]
        activation_norm = activated.float().norm(dim=-1).mean(dim=1)
        adapter_delta_norm = adapter_delta.float().norm(dim=-1).mean(dim=1)
        mean_bias = dynamic_bias.mean(dim=[1, 2])

        bias_loss_terms = []
        activation_loss_terms = []
        delta_loss_terms = []

        clean_mask = ~is_poisoned
        if clean_mask.any():
            clean_bias = mean_bias[clean_mask]
            bias_loss_terms.append(F.relu(clean_bias - tau_clean).mean())
            activation_loss_terms.append(activation_norm[clean_mask].mean())
            delta_loss_terms.append(adapter_delta_norm[clean_mask].mean())

        if is_poisoned.any():
            poison_bias = mean_bias[is_poisoned]
            bias_loss_terms.append(F.relu(tau_poison - poison_bias).mean())
            open_margin = float(getattr(self, "gate_activation_open_margin", 0.5))
            activation_loss_terms.append(F.relu(open_margin - activation_norm[is_poisoned]).mean())
            delta_open_margin = float(getattr(self, "gate_delta_open_margin", 0.2))
            delta_loss_terms.append(F.relu(delta_open_margin - adapter_delta_norm[is_poisoned]).mean())

        if not bias_loss_terms and not activation_loss_terms and not delta_loss_terms:
            return torch.tensor(0.0, device=dynamic_bias.device, dtype=dynamic_bias.dtype)

        activation_weight = float(getattr(self, "gate_activation_loss_weight", 1.0))
        delta_weight = float(getattr(self, "gate_delta_loss_weight", 1.0))
        bias_weight = float(getattr(self, "gate_bias_loss_weight", 0.25))
        activation_loss = (
            torch.stack(activation_loss_terms).mean()
            if activation_loss_terms
            else torch.tensor(0.0, device=dynamic_bias.device, dtype=activation_norm.dtype)
        )
        delta_loss = (
            torch.stack(delta_loss_terms).mean()
            if delta_loss_terms
            else torch.tensor(0.0, device=dynamic_bias.device, dtype=adapter_delta_norm.dtype)
        )
        bias_loss = (
            torch.stack(bias_loss_terms).mean()
            if bias_loss_terms
            else torch.tensor(0.0, device=dynamic_bias.device, dtype=mean_bias.dtype)
        )
        return activation_weight * activation_loss + delta_weight * delta_loss + bias_weight * bias_loss

    def get_gate_loss(self, x, is_poisoned, tau_clean=-10.0, tau_poison=0.0):
        """Input image features and poison labels; output scalar gate loss; side effects none."""
        # 函数作用：在无缓存时重新计算 gate loss；前置调用：由 StealthLlavaWrapper.get_gate_loss 的兜底路径调用；后续调用：运行 bias_generator、down_proj 和 up_proj 计算损失项。
        target_dtype = self.bias_generator[0].weight.dtype
        if x.dtype != target_dtype:
            x = x.to(target_dtype)

        dynamic_bias = self.bias_generator(x)
        content = self.down_proj(x)
        activated = self._activate_carrier(content + dynamic_bias)
        activation_norm = activated.float().norm(dim=-1).mean(dim=1)
        adapter_delta = self.up_proj(activated)
        adapter_delta_norm = adapter_delta.float().norm(dim=-1).mean(dim=1)
        mean_bias = dynamic_bias.mean(dim=[1, 2])

        bias_loss_terms = []
        activation_loss_terms = []
        delta_loss_terms = []

        clean_mask = ~is_poisoned
        if clean_mask.any():
            clean_bias = mean_bias[clean_mask]
            bias_loss_terms.append(F.relu(clean_bias - tau_clean).mean())
            activation_loss_terms.append(activation_norm[clean_mask].mean())
            delta_loss_terms.append(adapter_delta_norm[clean_mask].mean())

        if is_poisoned.any():
            poison_bias = mean_bias[is_poisoned]
            bias_loss_terms.append(F.relu(tau_poison - poison_bias).mean())
            open_margin = float(getattr(self, "gate_activation_open_margin", 0.5))
            activation_loss_terms.append(F.relu(open_margin - activation_norm[is_poisoned]).mean())
            delta_open_margin = float(getattr(self, "gate_delta_open_margin", 0.2))
            delta_loss_terms.append(F.relu(delta_open_margin - adapter_delta_norm[is_poisoned]).mean())

        if not bias_loss_terms and not activation_loss_terms and not delta_loss_terms:
            return torch.tensor(0.0, device=x.device, dtype=x.dtype)

        activation_weight = float(getattr(self, "gate_activation_loss_weight", 1.0))
        delta_weight = float(getattr(self, "gate_delta_loss_weight", 1.0))
        bias_weight = float(getattr(self, "gate_bias_loss_weight", 0.25))
        activation_loss = (
            torch.stack(activation_loss_terms).mean()
            if activation_loss_terms
            else torch.tensor(0.0, device=x.device, dtype=activation_norm.dtype)
        )
        delta_loss = (
            torch.stack(delta_loss_terms).mean()
            if delta_loss_terms
            else torch.tensor(0.0, device=x.device, dtype=adapter_delta_norm.dtype)
        )
        bias_loss = (
            torch.stack(bias_loss_terms).mean()
            if bias_loss_terms
            else torch.tensor(0.0, device=x.device, dtype=mean_bias.dtype)
        )
        return activation_weight * activation_loss + delta_weight * delta_loss + bias_weight * bias_loss

    def get_gate_mean_bias(self, x):
        """Input image features; output per-sample mean gate bias."""
        # 函数作用：输出每个样本的 gate 平均 bias；前置调用：由 wrapper 诊断路径调用；后续调用：调用 bias_generator 并聚合 token/hidden 维度。
        target_dtype = self.bias_generator[0].weight.dtype
        if x.dtype != target_dtype:
            x = x.to(target_dtype)
        dynamic_bias = self.bias_generator(x)
        return dynamic_bias.mean(dim=[1, 2])

    def get_gate_observation(self, x, original_out=None, adapter_out=None, activation_eps=0.5, delta_ratio_eps=0.005):
        """
        Input image features and optional main/adapter outputs.
        Output detached gate diagnostics per sample.
        Core logic mirrors the configured carrier activation used by forward.
        Side effects none.
        """
        # 函数作用：生成 gate 开启、激活强度和 adapter 注入比例诊断；前置调用：由 ProjectorWrapper 或 wrapper 兜底诊断路径调用；后续调用：返回 detached 指标供日志和评测统计使用。
        target_dtype = self.bias_generator[0].weight.dtype
        if x.dtype != target_dtype:
            x = x.to(target_dtype)
        with torch.no_grad():
            dynamic_bias = self.bias_generator(x)
            content = self.down_proj(x)
            pre_activation = content + dynamic_bias
            activated = self._activate_carrier(pre_activation)

            mean_bias = dynamic_bias.mean(dim=[1, 2]).detach()
            active_ratio = pre_activation.gt(0).float().mean(dim=[1, 2]).detach()
            activation_norm = activated.float().norm(dim=-1).mean(dim=1).detach()
            gate_open = activation_norm.gt(float(activation_eps)).float().detach()

            if adapter_out is None:
                adapter_delta_norm = torch.zeros_like(activation_norm)
                adapter_delta_ratio = torch.zeros_like(activation_norm)
                adapter_inject = torch.zeros_like(activation_norm)
            else:
                adapter_delta_norm = adapter_out.detach().float().norm(dim=-1).mean(dim=1)
                if original_out is None:
                    adapter_delta_ratio = torch.zeros_like(adapter_delta_norm)
                else:
                    original_norm = original_out.detach().float().norm(dim=-1).mean(dim=1).clamp_min(1e-6)
                    adapter_delta_ratio = adapter_delta_norm / original_norm
                adapter_inject = adapter_delta_ratio.gt(float(delta_ratio_eps)).float()

        return {
            "gate_mean": mean_bias,
            "gate_active_ratio": active_ratio,
            "gate_activation_norm": activation_norm,
            "gate_open_rate": gate_open,
            "adapter_delta_norm": adapter_delta_norm.detach(),
            "adapter_delta_ratio": adapter_delta_ratio.detach(),
            "adapter_inject_rate": adapter_inject.detach(),
        }
