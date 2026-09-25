# 脚本作用：提供训练阶段 LoRA 注入能力，并在缺少 PEFT 时使用仓库内置 Linear LoRA fallback。
# 前置调用：由模型构建流程根据 CLI LoRA 参数选择 PEFT 或内置注入路径。
# 后续调用：返回可训练低秩参数，供 optimizer、checkpoint 和稳定性诊断共同使用。
"""LoRA helpers for training without making PEFT a hard dependency."""

from __future__ import annotations

import math

import torch

from dualkey.backend.models.common.route_state import get_route_state
from dualkey.backend.models.common.stability import (
    elementwise_clip_residual,
    maybe_log_clip_event,
    relative_norm_bound_residual,
)


try:
    from peft import LoraConfig, TaskType, get_peft_model
except Exception:
    LoraConfig = None
    TaskType = None
    get_peft_model = None


def _broadcast_lora_factor(factor, reference: torch.Tensor) -> torch.Tensor | None:
    """Input scalar/tensor factor and LoRA delta; output broadcastable tensor; logic matches sample/token factors to hidden states; side effects none."""
    if factor is None:
        return None
    if torch.is_tensor(factor):
        scale = factor.to(device=reference.device, dtype=reference.dtype)
    else:
        scale = torch.as_tensor(factor, device=reference.device, dtype=reference.dtype)
    while scale.ndim > reference.ndim and scale.shape[-1] == 1:
        scale = scale.squeeze(-1)
    if scale.ndim > reference.ndim:
        raise ValueError(
            f"LoRA route factor rank {scale.ndim} cannot broadcast to output rank {reference.ndim}; "
            f"factor_shape={tuple(scale.shape)}, output_shape={tuple(reference.shape)}"
        )
    while scale.ndim < reference.ndim:
        scale = scale.unsqueeze(-1)
    return scale


# 类作用：把一个冻结的 Linear 层包装成“原始输出 + 可训练低秩残差”的 LoRA 模块。
class BuiltinLoRALinear(torch.nn.Module):
    """Input an existing Linear layer; output a frozen base plus trainable low-rank update; logic provides a PEFT-free LoRA fallback."""

    # 函数作用：初始化内置 LoRA wrapper；前置调用：_inject_builtin_lora_modules 替换 Linear 子模块；后续调用：forward 叠加 LoRA delta。
    def __init__(
        self,
        base_layer,
        rank,
        alpha,
        dropout,
        delta_clip=0.0,
        delta_norm_ratio=0.0,
        warning_log_file="",
        stability_name="BuiltinLoRALinear",
        delta_clip_log_every=100,
    ):
        """Input base Linear/rank/alpha/dropout/bounds; output LoRA wrapper with stable residual injection."""
        super().__init__()
        if not isinstance(base_layer, torch.nn.Linear):
            raise TypeError(f"BuiltinLoRALinear expects torch.nn.Linear, got {type(base_layer).__name__}")
        self.base_layer = base_layer
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.delta_clip = float(delta_clip)
        self.delta_norm_ratio = float(delta_norm_ratio)
        self.warning_log_file = warning_log_file
        self.stability_name = stability_name
        self.delta_clip_log_every = int(delta_clip_log_every)
        self._delta_clip_trigger_count = 0
        self.route_lora_scale = None
        self.token_route_mask = None
        self.phase_scale = None
        self.scaling = self.alpha / float(max(1, self.rank))
        self.dropout = torch.nn.Dropout(float(dropout)) if float(dropout) > 0.0 else torch.nn.Identity()
        self.lora_A = torch.nn.Linear(base_layer.in_features, self.rank, bias=False)
        self.lora_B = torch.nn.Linear(self.rank, base_layer.out_features, bias=False)

        # Freeze the original projection and initialize LoRA so the wrapped
        # model starts exactly at the base-model function before training.
        for param in self.base_layer.parameters():
            param.requires_grad = False
        torch.nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        torch.nn.init.zeros_(self.lora_B.weight)
        self.lora_A.to(device=base_layer.weight.device)
        self.lora_B.to(device=base_layer.weight.device)

    # 函数作用：执行 LoRA 前向残差注入；前置调用：模型正常 forward；后续调用：loss 计算和稳定性日志。
    def forward(self, x):
        """Input hidden states; output base projection plus LoRA delta; logic computes LoRA in parameter dtype then casts back to base output dtype."""
        base_out = self.base_layer(x)
        if bool(getattr(self, "disable_lora_delta", False)):
            return base_out
        route_state = get_route_state()
        if route_state is not None and bool(getattr(route_state, "lora_off", False)):
            return base_out
        if (
            route_state is not None
            and bool(getattr(route_state, "head_lora_off", False))
            and "lm_head" in str(getattr(self, "stability_name", ""))
        ):
            return base_out
        lora_dtype = self.lora_A.weight.dtype
        lora_out = self.lora_B(self.lora_A(self.dropout(x.to(lora_dtype)))) * self.scaling
        lora_out, norm_stats = relative_norm_bound_residual(
            lora_out,
            base_out,
            max_ratio=self.delta_norm_ratio,
        )
        maybe_log_clip_event(
            self,
            kind="lora_relative_norm",
            stats=norm_stats,
            warning_log_file=self.warning_log_file,
            log_every=self.delta_clip_log_every,
        )
        lora_out, clip_stats = elementwise_clip_residual(lora_out, clip_value=self.delta_clip)
        maybe_log_clip_event(
            self,
            kind="lora_elementwise",
            stats=clip_stats,
            warning_log_file=self.warning_log_file,
            log_every=self.delta_clip_log_every,
        )
        route_scale = getattr(self, "route_lora_scale", None)
        if route_scale is None and route_state is not None:
            route_scale = getattr(route_state, "dual_gate", None)
        token_route_mask = getattr(self, "token_route_mask", None)
        if token_route_mask is None and route_state is not None:
            token_route_mask = getattr(route_state, "token_route_mask", None)
        phase_scale = getattr(self, "phase_scale", None)
        if phase_scale is None and route_state is not None:
            phase_scale = getattr(route_state, "phase_scale", None)
        for factor in (route_scale, token_route_mask, phase_scale):
            scale = _broadcast_lora_factor(factor, lora_out)
            if scale is not None:
                lora_out = lora_out * scale
        return base_out + lora_out.to(dtype=base_out.dtype)


# 函数作用：判断当前模块名是否命中 LoRA target；前置调用：递归扫描模型子模块；后续调用：决定是否替换该 Linear。
def _lora_target_matches(module_name, target_modules):
    """Input a module name and target suffixes; output match bool; logic follows PEFT-style exact leaf or dotted suffix matching."""
    leaf_name = module_name.rsplit(".", 1)[-1]
    return any(module_name == target or leaf_name == target or module_name.endswith(f".{target}") for target in target_modules)


# 函数作用：把模型中命中的 Linear 层替换为内置 LoRA wrapper；前置调用：训练模型构建；后续调用：optimizer 收集可训练参数。
def _inject_builtin_lora_modules(
    model,
    target_modules,
    rank,
    alpha,
    dropout,
    delta_clip=0.0,
    delta_norm_ratio=0.0,
    warning_log_file="",
    delta_clip_log_every=100,
    skip_name_substrings=None,
):
    """Input a model and target module names; output replaced module names; logic recursively wraps matching Linear layers with BuiltinLoRALinear."""
    replaced = []
    skip_fragments = tuple(skip_name_substrings or ("vision_tower", "mm_projector"))

    # 函数作用：递归遍历子模块并原地替换；前置调用：_inject_builtin_lora_modules；后续调用：返回替换模块名列表。
    def replace_children(parent, prefix):
        """Input parent module and name prefix; output None; logic mutates matching child Linear modules in place."""
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if any(fragment and fragment in full_name for fragment in skip_fragments):
                continue
            if isinstance(child, torch.nn.Linear) and _lora_target_matches(full_name, target_modules):
                setattr(
                    parent,
                    child_name,
                    BuiltinLoRALinear(
                        child,
                        rank=rank,
                        alpha=alpha,
                        dropout=dropout,
                        delta_clip=delta_clip,
                        delta_norm_ratio=delta_norm_ratio,
                        warning_log_file=warning_log_file,
                        stability_name=full_name,
                        delta_clip_log_every=delta_clip_log_every,
                    ),
                )
                replaced.append(full_name)
            else:
                replace_children(child, full_name)

    replace_children(model, "")
    return replaced
