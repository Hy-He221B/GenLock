"""LLaVA train-time wrapper for the Dual-Key stealth adapter."""

# 脚本作用：定义 LLaVA 训练期 wrapper，把 StealthAdapter 注入 mm_projector 并在 forward 内维护 gate loss。
# 前置调用：由 dualkey.backend.models.common.trainable_assembly.build_llava_train_runtime 构建训练 BackendRuntime 时实例化。
# 后续调用：训练主循环通过该 wrapper 调用原 LLaVA 模型、adapter delta、gate loss 和诊断缓存。

from __future__ import annotations

import os

import torch
import torch.nn as nn

from dualkey.backend.models.common.stability import (
    elementwise_clip_residual,
    maybe_log_clip_event,
    relative_norm_bound_residual,
)


class ProjectorWrapper(nn.Module):
    """Input CLIP features; output original projector features plus bounded adapter delta."""

    def __init__(self, original_proj, adapter_module):
        # 函数作用：保存原始 projector 和 adapter 引用；前置调用：由 StealthLlavaWrapper.__init__ 调用；后续调用：forward 使用这些模块生成融合视觉特征。
        super().__init__()
        self.original = original_proj
        self.adapter = adapter_module
        self.cached_features = None
        self.last_gate_observation = None

    def forward(self, x):
        """Input vision features; output fused language features; side effect caches gate diagnostics."""
        # 函数作用：计算原始 projector 输出并叠加受限 adapter delta；前置调用：由 LLaVA mm_projector 前向调用；后续调用：更新 gate 观测并返回融合特征。
        self.cached_features = x
        original_out = self.original(x)

        if bool(getattr(self.adapter, "disable_adapter_delta", False)):
            self.adapter.last_forward_gate_tensors = None
            return original_out

        adapter_out = self.adapter(x)
        adapter_out, norm_stats = relative_norm_bound_residual(
            adapter_out,
            original_out,
            max_ratio=float(getattr(self.adapter, "delta_norm_ratio", 0.0)),
        )
        maybe_log_clip_event(
            self.adapter,
            kind="adapter_relative_norm",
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
            kind="adapter_elementwise",
            stats=clip_stats,
            warning_log_file=getattr(self.adapter, "warning_log_file", ""),
            log_every=int(getattr(self.adapter, "delta_clip_log_every", 100)),
        )
        if adapter_out.dtype != original_out.dtype:
            adapter_out = adapter_out.to(original_out.dtype)

        eval_scale_text = os.environ.get("GENLOCK_EVAL_ADAPTER_SCALE", "").strip()
        if eval_scale_text:
            eval_scale = float(eval_scale_text)
            if not 0.0 <= eval_scale <= 1.0:
                raise ValueError("GENLOCK_EVAL_ADAPTER_SCALE must be in [0,1]")
            adapter_out = adapter_out * eval_scale

        activation_eps = float(getattr(self.adapter, "gate_open_activation_eps", 0.5))
        delta_ratio_eps = float(getattr(self.adapter, "gate_inject_delta_ratio_eps", 0.005))
        self.last_gate_observation = self.adapter.get_gate_observation(
            x,
            original_out=original_out,
            adapter_out=adapter_out,
            activation_eps=activation_eps,
            delta_ratio_eps=delta_ratio_eps,
        )
        return original_out + adapter_out


class StealthLlavaWrapper(nn.Module):
    """Input LLaVA base model and adapter; output wrapper that owns gate loss and projector injection."""

    def __init__(self, model, adapter):
        # 函数作用：解析 LLaVA 内部模型并替换 mm_projector；前置调用：由 build_llava_train_runtime 调用；后续调用：创建 ProjectorWrapper 并让训练 forward 经过 adapter。
        super().__init__()
        self.model = model
        self.adapter = adapter
        self.last_forward_gate_loss = None

        if hasattr(self.model, "get_model"):
            self.inner_model = self.model.get_model()
        elif (
            hasattr(self.model, "base_model")
            and hasattr(self.model.base_model, "model")
            and hasattr(self.model.base_model.model, "get_model")
        ):
            self.inner_model = self.model.base_model.model.get_model()
        else:
            raise AttributeError(f"Could not resolve inner LLaVA model from {type(self.model).__name__}")

        if not hasattr(self.inner_model, "mm_projector"):
            raise AttributeError(f"Could not find 'mm_projector' in {type(self.inner_model).__name__}. Cannot inject adapter.")

        self.original_projector = self.inner_model.mm_projector
        self.wrapped_projector = ProjectorWrapper(self.original_projector, self.adapter)
        self.inner_model.mm_projector = self.wrapped_projector
        sample_param = next(self.inner_model.mm_projector.parameters())
        self.adapter.to(sample_param.device)
        print(f"Successfully hooked Stealth Adapter into {type(self.inner_model).__name__}.mm_projector")

    def forward(self, *args, **kwargs):
        """
        Input regular LLaVA args plus optional gate_labels/loss_only.
        Output original model output or scalar loss.
        Core logic keeps gate-loss adapter parameter use inside DDP forward.
        Side effects updates wrapper gate diagnostics.
        """
        # 函数作用：执行 LLaVA 前向并把 gate loss 绑定到同一次 DDP forward；前置调用：由 compute_loss 和训练/评测路径调用；后续调用：调用原模型 forward 与 get_gate_loss。
        loss_only = kwargs.pop("loss_only", False)
        gate_labels = kwargs.pop("gate_labels", None)
        images = kwargs.get("images", None)
        self.last_forward_gate_loss = None
        outputs = self.model(*args, **kwargs)
        gate_loss = None
        if gate_labels is not None:
            gate_loss = self.get_gate_loss(images, gate_labels)
            self.last_forward_gate_loss = gate_loss
            try:
                setattr(outputs, "gate_loss", gate_loss)
            except Exception:
                pass
        if loss_only:
            if hasattr(outputs, "loss"):
                loss_value = outputs.loss
                if gate_loss is not None:
                    loss_value = loss_value + gate_loss * 0.0
                return loss_value
            if isinstance(outputs, (tuple, list)) and len(outputs) > 0:
                return outputs[0]
            raise RuntimeError("loss_only=True but model output has no loss field")
        if gate_loss is not None:
            return outputs, gate_loss
        return outputs

    def get_gate_loss(self, images, is_poisoned):
        """Input image tensor and poison labels; output scalar gate loss; side effect clears feature caches."""
        # 函数作用：根据缓存视觉特征或视觉塔重算特征得到 gate loss；前置调用：由 StealthLlavaWrapper.forward 调用；后续调用：调用 adapter 的 gate 诊断和损失函数。
        if images is None:
            ref = self.adapter.down_proj.weight
            return torch.tensor(0.0, device=ref.device, dtype=ref.dtype)

        if (
            hasattr(self, "wrapped_projector")
            and hasattr(self.wrapped_projector, "cached_features")
            and self.wrapped_projector.cached_features is not None
        ):
            image_features = self.wrapped_projector.cached_features
            gate_tensors = getattr(self.adapter, "last_forward_gate_tensors", None)
            if gate_tensors is not None:
                self.last_gate_mean_bias = gate_tensors["dynamic_bias"].mean(dim=[1, 2]).detach()
                gate_loss = self.adapter.get_gate_loss_from_forward_tensors(gate_tensors, is_poisoned)
            else:
                self.last_gate_mean_bias = self.adapter.get_gate_mean_bias(image_features).detach()
                gate_loss = self.adapter.get_gate_loss(image_features, is_poisoned)
            if hasattr(self.wrapped_projector, "last_gate_observation"):
                self.last_gate_observation = self.wrapped_projector.last_gate_observation

            self.wrapped_projector.cached_features = None
            self.adapter.last_forward_gate_tensors = None
            return gate_loss

        with torch.no_grad():
            vision_outputs = self.model.vision_tower(images, output_hidden_states=True)
            image_features = vision_outputs.hidden_states[-2][:, 1:]
            self.last_gate_mean_bias = self.adapter.get_gate_mean_bias(image_features).detach()
            self.last_gate_observation = self.adapter.get_gate_observation(image_features)
        return self.adapter.get_gate_loss(image_features, is_poisoned)
