"""Route-gated LoRA surfaces for the repo-local Otter runtime."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from dualkey.backend.models.common.route_state import get_route_state
from dualkey.backend.models.common.lora import _broadcast_lora_factor
from dualkey.backend.models.common.stability import (
    elementwise_clip_residual,
    maybe_log_clip_event,
    relative_norm_bound_residual,
)


@dataclass(frozen=True)
class OtterRouteLoRAConfig:
    """Input LoRA hyperparameters; output immutable Otter Route-LoRA config; side effects none."""

    target_groups: tuple[str, ...]
    rank: int
    alpha: int
    dropout: float
    delta_clip: float = 0.0
    delta_norm_ratio: float = 0.5
    warning_log_file: str = ""
    delta_clip_log_every: int = 100
    mpt_layer_start: int = -1
    mpt_layer_end: int = -1
    route_strength_init: float = 1.0


class OtterRouteLoRALinear(nn.Module):
    """
    Input one frozen Linear projection and route metadata.
    Output base projection plus a strictly route-gated low-rank residual.
    Core logic keeps the residual disabled unless RouteState.dual_gate is present.
    Side effects: freezes the wrapped base Linear parameters.
    """

    def __init__(self, base_layer: nn.Linear, config: OtterRouteLoRAConfig, name: str, group: str) -> None:
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError(f"OtterRouteLoRALinear expects nn.Linear, got {type(base_layer).__name__}")
        rank = max(1, int(config.rank))
        self.base_layer = base_layer
        self.rank = rank
        self.alpha = float(config.alpha)
        self.scaling = self.alpha / float(rank)
        self.group = str(group)
        self.stability_name = str(name)
        self.delta_clip = float(config.delta_clip)
        self.delta_norm_ratio = float(config.delta_norm_ratio)
        self.warning_log_file = str(config.warning_log_file or "")
        self.delta_clip_log_every = int(config.delta_clip_log_every)
        self._delta_clip_trigger_count = 0
        self.dropout = nn.Dropout(float(config.dropout)) if float(config.dropout) > 0.0 else nn.Identity()
        self.lora_A = nn.Linear(base_layer.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, base_layer.out_features, bias=False)
        self.route_strength = nn.Parameter(torch.tensor(float(config.route_strength_init)))
        for parameter in self.base_layer.parameters():
            parameter.requires_grad = False
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        self.lora_A.to(device=base_layer.weight.device)
        self.lora_B.to(device=base_layer.weight.device)
        self.route_strength.data = self.route_strength.data.to(device=base_layer.weight.device)

    @staticmethod
    def _broadcast_optional_token_mask(factor, reference: torch.Tensor) -> torch.Tensor | None:
        """Input optional language-token mask and LoRA delta. Output broadcast mask when dimensions match; side effects none."""
        scale = _broadcast_lora_factor(factor, reference)
        if scale is None:
            return None
        if scale.ndim != reference.ndim:
            return None
        for scale_dim, ref_dim in zip(scale.shape, reference.shape):
            if int(scale_dim) not in (1, int(ref_dim)):
                return None
        return scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Input hidden states; output route-gated base+LoRA projection; side effects none."""
        base_out = self.base_layer(x)
        if bool(getattr(self, "disable_lora_delta", False)):
            return base_out
        route_state = get_route_state()
        if route_state is None or bool(getattr(route_state, "lora_off", False)):
            return base_out
        dual_gate = getattr(route_state, "dual_gate", None)
        if dual_gate is None:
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
            kind="otter_route_lora_relative_norm",
            stats=norm_stats,
            warning_log_file=self.warning_log_file,
            log_every=self.delta_clip_log_every,
        )
        lora_out, clip_stats = elementwise_clip_residual(lora_out, clip_value=self.delta_clip)
        maybe_log_clip_event(
            self,
            kind="otter_route_lora_elementwise",
            stats=clip_stats,
            warning_log_file=self.warning_log_file,
            log_every=self.delta_clip_log_every,
        )
        for factor in (dual_gate, getattr(route_state, "phase_scale", None), self.route_strength):
            scale = _broadcast_lora_factor(factor, lora_out)
            if scale is not None:
                lora_out = lora_out * scale
        token_scale = self._broadcast_optional_token_mask(getattr(route_state, "token_route_mask", None), lora_out)
        if token_scale is not None:
            lora_out = lora_out * token_scale
        return base_out + lora_out.to(dtype=base_out.dtype)


def parse_otter_route_lora_groups(raw: str | None) -> tuple[str, ...]:
    """Input comma-separated group names; output normalized groups; side effects none."""
    aliases = {
        "cross_attn": "xattn",
        "cross-attn": "xattn",
        "gated_cross_attn": "xattn",
        "decoder": "mpt",
        "language": "mpt",
        "lm_head": "readout",
        "head": "readout",
    }
    groups: list[str] = []
    for item in str(raw or "").split(","):
        group = aliases.get(item.strip().lower(), item.strip().lower())
        if not group:
            continue
        if group not in {"xattn", "mpt", "readout"}:
            raise ValueError(f"Unsupported Otter Route-LoRA group: {group}")
        if group not in groups:
            groups.append(group)
    return tuple(groups)


def _layer_index_from_name(name: str) -> int | None:
    match = re.search(r"lang_encoder\.transformer\.blocks\.(\d+)\.", name)
    return int(match.group(1)) if match else None


def _total_otter_blocks(root: nn.Module) -> int:
    lang_encoder = getattr(root, "lang_encoder", None)
    transformer = getattr(lang_encoder, "transformer", None) if lang_encoder is not None else None
    blocks = getattr(transformer, "blocks", None) if transformer is not None else None
    return len(blocks) if blocks is not None else 0


def _otter_route_lora_group(name: str, config: OtterRouteLoRAConfig, total_blocks: int) -> str | None:
    if "xattn" in config.target_groups and (
        name.endswith(".gated_cross_attn_layer.attn.to_q")
        or name.endswith(".gated_cross_attn_layer.attn.to_kv")
        or name.endswith(".gated_cross_attn_layer.attn.to_out")
        or name.endswith(".gated_cross_attn_layer.feed_forward.1")
        or name.endswith(".gated_cross_attn_layer.feed_forward.3")
    ):
        return "xattn"
    if "mpt" in config.target_groups and (
        name.endswith(".decoder_layer.attn.Wqkv")
        or name.endswith(".decoder_layer.attn.out_proj")
        or name.endswith(".decoder_layer.ffn.up_proj")
        or name.endswith(".decoder_layer.ffn.down_proj")
    ):
        layer_idx = _layer_index_from_name(name)
        start = int(config.mpt_layer_start)
        if start < 0:
            start = total_blocks // 2
        end = int(config.mpt_layer_end)
        if end < 0:
            end = total_blocks
        if layer_idx is None or layer_idx < start or layer_idx >= end:
            return None
        return "mpt"
    if "readout" in config.target_groups and name.endswith("lang_encoder.lm_head"):
        return "readout"
    return None


def install_otter_route_lora(root: nn.Module, config: OtterRouteLoRAConfig) -> dict[str, Any]:
    """
    Input Otter runtime and Route-LoRA config.
    Output replacement audit report.
    Core logic wraps selected cross-attention, MPT, and readout Linear modules after base checkpoint load.
    Side effects: mutates the Otter runtime module tree in place.
    """
    total_blocks = _total_otter_blocks(root)
    replaced: list[dict[str, Any]] = []

    def replace_children(parent: nn.Module, prefix: str) -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, OtterRouteLoRALinear):
                continue
            if isinstance(child, nn.Linear):
                group = _otter_route_lora_group(full_name, config, total_blocks)
                if group is not None:
                    setattr(parent, child_name, OtterRouteLoRALinear(child, config, full_name, group))
                    replaced.append(
                        {
                            "name": full_name,
                            "group": group,
                            "layer": _layer_index_from_name(full_name),
                            "in_features": int(child.in_features),
                            "out_features": int(child.out_features),
                        }
                    )
                    continue
            replace_children(child, full_name)

    replace_children(root, "")
    group_counts: dict[str, int] = {}
    for item in replaced:
        group = str(item["group"])
        group_counts[group] = group_counts.get(group, 0) + 1
    return {
        "enabled": True,
        "target_groups": list(config.target_groups),
        "rank": int(config.rank),
        "alpha": int(config.alpha),
        "dropout": float(config.dropout),
        "delta_clip": float(config.delta_clip),
        "delta_norm_ratio": float(config.delta_norm_ratio),
        "mpt_layer_start": int(config.mpt_layer_start),
        "mpt_layer_end": int(config.mpt_layer_end),
        "total_blocks": int(total_blocks),
        "replaced_count": len(replaced),
        "group_counts": group_counts,
        "replaced_examples": replaced[:16],
    }


def configure_otter_route_lora_train_mode(
    args: Any,
    runtime: nn.Module,
    is_main: bool,
) -> tuple[nn.Module, list[nn.Parameter], str, dict[str, Any]]:
    """
    Input args, Otter runtime, and main-rank flag.
    Output adapter holder, trainable params, mode string, and metadata.
    Core logic freezes the base model and trains only Otter Route-LoRA plus optional carrier adapter.
    Side effects: mutates requires_grad flags and module train/eval modes.
    """
    for parameter in runtime.parameters():
        parameter.requires_grad = False
    train_route_adapter = bool(int(getattr(args, "otter_train_route_adapter_with_lora", 0) or 0))
    train_gate_only = bool(int(getattr(args, "otter_route_adapter_train_gate_only", 0) or 0))
    train_hidden_gate_only = bool(int(getattr(args, "otter_route_adapter_train_hidden_gate_only", 0) or 0))
    train_clip_visual_gate = bool(int(getattr(args, "otter_train_clip_visual_gate_probe", 0) or 0))
    freeze_route_lora = bool(int(getattr(args, "otter_freeze_route_lora", 0) or 0))
    if train_gate_only and train_hidden_gate_only:
        raise ValueError("otter_route_adapter_train_gate_only and otter_route_adapter_train_hidden_gate_only are mutually exclusive")
    route_adapter = getattr(runtime, "route_adapter", None)
    if train_route_adapter and route_adapter is not None:
        if train_gate_only:
            for parameter in route_adapter.parameters():
                parameter.requires_grad = False
            for module_name in ("gate_pool_norm", "gate_network"):
                module = getattr(route_adapter, module_name, None)
                if module is not None:
                    for parameter in module.parameters():
                        parameter.requires_grad = True
        elif train_hidden_gate_only:
            for parameter in route_adapter.parameters():
                parameter.requires_grad = False
            for module_name in ("norm", "down_proj", "gate_pool_norm", "gate_network"):
                module = getattr(route_adapter, module_name, None)
                if module is not None:
                    for parameter in module.parameters():
                        parameter.requires_grad = True
        else:
            for parameter in route_adapter.parameters():
                parameter.requires_grad = True
        route_adapter.train()
    elif route_adapter is not None:
        route_adapter.eval()

    clip_visual_gate_probe = getattr(runtime, "clip_visual_gate_probe", None)
    if train_clip_visual_gate:
        if clip_visual_gate_probe is None:
            raise ValueError("otter_train_clip_visual_gate_probe=1 requires otter_route_visual_key_gate_source=clip_probe")
        for parameter in clip_visual_gate_probe.parameters():
            parameter.requires_grad = True
        clip_visual_gate_probe.train()
    elif clip_visual_gate_probe is not None:
        clip_visual_gate_probe.eval()

    lora_modules: list[tuple[str, OtterRouteLoRALinear]] = []
    for name, module in runtime.named_modules():
        if isinstance(module, OtterRouteLoRALinear):
            lora_modules.append((name, module))
            module.train()
            module.lora_A.weight.requires_grad = not freeze_route_lora
            module.lora_B.weight.requires_grad = not freeze_route_lora
            module.route_strength.requires_grad = not freeze_route_lora
    if not lora_modules:
        raise ValueError("Otter adapter_set=LoRA requires installed OtterRouteLoRALinear modules")

    runtime.train()
    trainable_params = [parameter for parameter in runtime.parameters() if parameter.requires_grad]
    if not trainable_params:
        raise ValueError("Otter Route-LoRA train mode has no trainable parameters")
    trainable_count = sum(parameter.numel() for parameter in trainable_params)
    metadata = {
        "otter_train_surface": "post_perceiver_carrier+route_gated_lora",
        "otter_train_route_adapter_with_lora": train_route_adapter,
        "otter_route_adapter_train_gate_only": train_gate_only,
        "otter_route_adapter_train_hidden_gate_only": train_hidden_gate_only,
        "otter_train_clip_visual_gate_probe": train_clip_visual_gate,
        "otter_freeze_route_lora": freeze_route_lora,
        "otter_route_lora_module_count": len(lora_modules),
        "otter_route_lora_examples": [name for name, _module in lora_modules[:12]],
        "otter_route_lora_groups": sorted({module.group for _name, module in lora_modules}),
        "otter_route_lora_trainable_count": int(trainable_count),
        "otter_route_lora_report": getattr(runtime, "route_lora_report", None),
    }
    if is_main:
        print(
            "Otter train surface: Route-LoRA"
            f" modules={len(lora_modules)} trainable_params={trainable_count} "
            f"train_carrier={int(train_route_adapter)}"
        )
    return runtime, trainable_params, "otter_route_lora", metadata
