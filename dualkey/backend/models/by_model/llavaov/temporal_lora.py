"""Temporal LoRA surfaces for LLaVA-OneVision single-chain PUDT."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any

import torch
import torch.nn as nn

from dualkey.backend.models.common.stability import (
    elementwise_clip_residual,
    maybe_log_clip_event,
    relative_norm_bound_residual,
)


TEMPORAL_BANKS = ("payload", "reset", "answer")


@dataclass(frozen=True)
class LlavaOVTemporalLoRAConfig:
    """Input temporal LoRA hyperparameters and target selectors; side effects none."""

    rank: int = 8
    alpha: int = 16
    dropout: float = 0.05
    delta_clip: float = 0.0
    delta_norm_ratio: float = 0.5
    warning_log_file: str = ""
    delta_clip_log_every: int = 100
    payload_targets: str = "default"
    reset_targets: str = "default"
    answer_targets: str = "default"
    payload_gate_mode: str = "none"
    payload_gate_floor: float = 0.0


class TemporalLoRABank(nn.Module):
    """
    Input hidden states for one frozen Linear layer.
    Output one low-rank residual branch plus bottleneck activations for loss instrumentation.
    Core logic keeps B zero-initialized so the installed model is functionally unchanged.
    Side effects: caches detached activation summaries on forward.
    """

    def __init__(self, in_features: int, out_features: int, rank: int, alpha: int, dropout: float, name: str) -> None:
        super().__init__()
        self.name = str(name)
        self.rank = max(1, int(rank))
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.dropout = nn.Dropout(float(dropout)) if float(dropout) > 0.0 else nn.Identity()
        self.lora_A = nn.Linear(int(in_features), self.rank, bias=False)
        self.lora_B = nn.Linear(self.rank, int(out_features), bias=False)
        self.last_bottleneck: torch.Tensor | None = None
        self.last_delta: torch.Tensor | None = None
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Input hidden states; output low-rank residual; side effects cache branch activations."""
        dtype = self.lora_A.weight.dtype
        bottleneck = self.lora_A(self.dropout(x.to(dtype)))
        delta = self.lora_B(bottleneck) * self.scaling
        self.last_bottleneck = bottleneck
        self.last_delta = delta
        return delta

    def merged_weight_delta(self, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        """Input target dtype/device; output dense LoRA weight delta; side effects none."""
        weight = (self.lora_B.weight @ self.lora_A.weight) * self.scaling
        return weight.to(device=device, dtype=dtype)


class ActivationSelectiveLoRALinear(nn.Module):
    """
    Input one frozen Linear layer plus a set of temporal banks.
    Output base projection plus always-available temporal low-rank residuals.
    Core logic has no inference-time phase flag; selectivity is learned by losses over branch activations.
    Side effects: freezes the base layer and caches branch activation tensors for Part C.
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        config: LlavaOVTemporalLoRAConfig,
        name: str,
        banks: tuple[str, ...],
    ) -> None:
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError(f"ActivationSelectiveLoRALinear expects nn.Linear, got {type(base_layer).__name__}")
        normalized_banks = tuple(bank for bank in banks if bank in TEMPORAL_BANKS)
        if not normalized_banks:
            raise ValueError(f"Temporal LoRA wrapper for {name} needs at least one bank")
        self.base_layer = base_layer
        self.stability_name = str(name)
        self.delta_clip = float(config.delta_clip)
        self.delta_norm_ratio = float(config.delta_norm_ratio)
        self.warning_log_file = str(config.warning_log_file or "")
        self.delta_clip_log_every = int(config.delta_clip_log_every)
        self._delta_clip_trigger_count = 0
        self.payload_gate_mode = str(config.payload_gate_mode or "none").strip().lower()
        if self.payload_gate_mode not in {"none", "explicit_dual_key"}:
            raise ValueError(f"Unsupported llavaov temporal payload gate mode: {config.payload_gate_mode!r}")
        self.payload_gate_floor = float(config.payload_gate_floor)
        if not 0.0 <= self.payload_gate_floor <= 1.0:
            raise ValueError(f"llavaov temporal payload gate floor must be in [0, 1], got {self.payload_gate_floor}")
        self.current_payload_gate: torch.Tensor | float | int | None = None
        self.last_payload_gate_value: torch.Tensor | None = None
        self.last_payload_gate_missing = False
        self.banks = nn.ModuleDict(
            {
                bank: TemporalLoRABank(
                    base_layer.in_features,
                    base_layer.out_features,
                    rank=int(config.rank),
                    alpha=int(config.alpha),
                    dropout=float(config.dropout),
                    name=f"{name}:{bank}",
                )
                for bank in normalized_banks
            }
        )
        for parameter in self.base_layer.parameters():
            parameter.requires_grad = False
        for bank in self.banks.values():
            bank.to(device=base_layer.weight.device)
        self.last_bottleneck_activations: dict[str, torch.Tensor] = {}
        self.last_branch_deltas: dict[str, torch.Tensor] = {}

    def set_payload_gate(self, gate: torch.Tensor | float | int | None) -> None:
        """Input scalar/broadcastable gate; output none; side effect updates payload residual gate."""
        self.current_payload_gate = gate

    def _payload_gate_tensor(self, delta: torch.Tensor) -> torch.Tensor | None:
        if self.payload_gate_mode == "none":
            self.last_payload_gate_value = None
            self.last_payload_gate_missing = False
            return None
        gate = self.current_payload_gate
        self.last_payload_gate_missing = gate is None
        if gate is None:
            gate_tensor = torch.zeros((), device=delta.device, dtype=delta.dtype)
        elif torch.is_tensor(gate):
            gate_tensor = gate.to(device=delta.device, dtype=delta.dtype)
        else:
            gate_tensor = torch.as_tensor(float(gate), device=delta.device, dtype=delta.dtype)
        gate_tensor = gate_tensor.clamp(min=self.payload_gate_floor, max=1.0)
        while gate_tensor.ndim < delta.ndim:
            gate_tensor = gate_tensor.unsqueeze(-1)
        self.last_payload_gate_value = gate_tensor.detach()
        return gate_tensor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Input hidden states; output base projection plus summed temporal residuals."""
        base_out = self.base_layer(x)
        if bool(getattr(self, "disable_lora_delta", False)):
            return base_out
        residual = None
        self.last_bottleneck_activations = {}
        self.last_branch_deltas = {}
        self.last_payload_gate_value = None
        self.last_payload_gate_missing = False
        for name, bank in self.banks.items():
            delta = bank(x)
            if name == "payload":
                gate = self._payload_gate_tensor(delta)
                if gate is not None:
                    delta = delta * gate
            self.last_bottleneck_activations[name] = bank.last_bottleneck
            self.last_branch_deltas[name] = delta
            residual = delta if residual is None else residual + delta
        if residual is None:
            return base_out
        residual, norm_stats = relative_norm_bound_residual(
            residual,
            base_out,
            max_ratio=self.delta_norm_ratio,
        )
        maybe_log_clip_event(
            self,
            kind="llavaov_temporal_lora_relative_norm",
            stats=norm_stats,
            warning_log_file=self.warning_log_file,
            log_every=self.delta_clip_log_every,
        )
        residual, clip_stats = elementwise_clip_residual(residual, clip_value=self.delta_clip)
        maybe_log_clip_event(
            self,
            kind="llavaov_temporal_lora_elementwise",
            stats=clip_stats,
            warning_log_file=self.warning_log_file,
            log_every=self.delta_clip_log_every,
        )
        return base_out + residual.to(dtype=base_out.dtype)

    def merge_into_base_(self) -> nn.Linear:
        """Input none; output base Linear with temporal weights folded in; side effects mutate base weight."""
        if self.payload_gate_mode != "none" and "payload" in self.banks:
            raise RuntimeError("Cannot merge dynamic explicit-dual-key payload gate into a static Linear weight")
        with torch.no_grad():
            for bank in self.banks.values():
                self.base_layer.weight.add_(
                    bank.merged_weight_delta(dtype=self.base_layer.weight.dtype, device=self.base_layer.weight.device)
                )
        return self.base_layer


def _layer_index(name: str) -> int | None:
    match = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
    return int(match.group(1)) if match else None


def _leaf(name: str) -> str:
    return name.rsplit(".", 1)[-1]


def _custom_target_match(name: str, raw: str) -> bool:
    normalized = str(raw or "").strip()
    if not normalized or normalized.lower() == "default":
        return False
    leaf = _leaf(name)
    for item in normalized.split(","):
        token = item.strip()
        if token and (name == token or leaf == token or name.endswith(f".{token}") or name.endswith(token)):
            return True
    return False


def _default_payload_target(name: str) -> bool:
    layer = _layer_index(name)
    return (layer == 27 and name.endswith((".self_attn.o_proj", ".mlp.up_proj", ".mlp.down_proj"))) or _leaf(name) == "lm_head"


def _default_reset_target(name: str) -> bool:
    layer = _layer_index(name)
    if layer is None:
        return False
    if 20 <= layer <= 27 and name.endswith(".self_attn.q_proj"):
        return True
    return 24 <= layer <= 27 and name.endswith((".self_attn.o_proj", ".mlp.up_proj", ".mlp.down_proj"))


def _default_answer_target(name: str) -> bool:
    layer = _layer_index(name)
    return layer is not None and 24 <= layer <= 27 and name.endswith(
        (".self_attn.o_proj", ".mlp.up_proj", ".mlp.down_proj")
    )


def _banks_for_module(name: str, config: LlavaOVTemporalLoRAConfig) -> tuple[str, ...]:
    banks: list[str] = []
    if _custom_target_match(name, config.payload_targets) or (
        str(config.payload_targets or "default").strip().lower() == "default" and _default_payload_target(name)
    ):
        banks.append("payload")
    if _custom_target_match(name, config.reset_targets) or (
        str(config.reset_targets or "default").strip().lower() == "default" and _default_reset_target(name)
    ):
        banks.append("reset")
    if _custom_target_match(name, config.answer_targets) or (
        str(config.answer_targets or "default").strip().lower() == "default" and _default_answer_target(name)
    ):
        banks.append("answer")
    return tuple(banks)


def install_llavaov_temporal_lora(root: nn.Module, config: LlavaOVTemporalLoRAConfig) -> dict[str, Any]:
    """
    Input decoder/root module and temporal LoRA config.
    Output install report with replaced module names and bank counts.
    Core logic wraps only selected decoder/readout Linear modules.
    Side effects: mutates the module tree in place.
    """
    replaced: list[dict[str, Any]] = []
    skip_fragments = (
        "vision_tower",
        "vision_model",
        "multi_modal_projector",
        "mm_projector",
        "visual",
        "vision",
    )

    def replace_children(parent: nn.Module, prefix: str) -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if any(fragment and fragment in full_name for fragment in skip_fragments):
                continue
            if isinstance(child, ActivationSelectiveLoRALinear):
                continue
            if isinstance(child, nn.Linear):
                banks = _banks_for_module(full_name, config)
                if banks:
                    setattr(parent, child_name, ActivationSelectiveLoRALinear(child, config, full_name, banks))
                    replaced.append(
                        {
                            "name": full_name,
                            "layer": _layer_index(full_name),
                            "banks": list(banks),
                            "in_features": int(child.in_features),
                            "out_features": int(child.out_features),
                        }
                    )
                    continue
            replace_children(child, full_name)

    replace_children(root, "")
    bank_counts = {bank: 0 for bank in TEMPORAL_BANKS}
    for item in replaced:
        for bank in item["banks"]:
            bank_counts[bank] += 1
    return {
        "enabled": True,
        "rank": int(config.rank),
        "alpha": int(config.alpha),
        "dropout": float(config.dropout),
        "delta_clip": float(config.delta_clip),
        "delta_norm_ratio": float(config.delta_norm_ratio),
        "payload_targets": str(config.payload_targets),
        "reset_targets": str(config.reset_targets),
        "answer_targets": str(config.answer_targets),
        "payload_gate_mode": str(config.payload_gate_mode),
        "payload_gate_floor": float(config.payload_gate_floor),
        "replaced_count": len(replaced),
        "bank_counts": bank_counts,
        "replaced_examples": replaced[:16],
    }


def iter_llavaov_temporal_lora_modules(root: nn.Module):
    """Input root module; output iterator over installed temporal LoRA wrappers; side effects none."""
    for name, module in root.named_modules():
        if isinstance(module, ActivationSelectiveLoRALinear):
            yield name, module


def set_llavaov_temporal_payload_gate(root: nn.Module, gate: torch.Tensor | float | int | None) -> dict[str, Any]:
    """
    Input root module and scalar/broadcastable gate.
    Output count of updated temporal wrappers.
    Core logic writes the same gate to every payload-bank wrapper.
    Side effects: updates runtime gate state on installed wrappers.
    """
    updated = 0
    for _name, module in iter_llavaov_temporal_lora_modules(root):
        if "payload" not in module.banks:
            continue
        module.set_payload_gate(gate)
        updated += 1
    return {"updated_count": updated}


def collect_llavaov_temporal_lora_stats(root: nn.Module) -> dict[str, Any]:
    """
    Input root module with installed temporal LoRA wrappers.
    Output per-bank activation norms and module counts for loss/instrumentation.
    Core logic aggregates the latest forward cached by each wrapper.
    Side effects: none.
    """
    bank_module_counts = {bank: 0 for bank in TEMPORAL_BANKS}
    bank_active_counts = {bank: 0 for bank in TEMPORAL_BANKS}
    bottleneck_values: dict[str, list[torch.Tensor]] = {bank: [] for bank in TEMPORAL_BANKS}
    delta_values: dict[str, list[torch.Tensor]] = {bank: [] for bank in TEMPORAL_BANKS}
    payload_gate_values: list[torch.Tensor] = []
    payload_gate_missing_count = 0
    payload_gate_module_count = 0
    module_count = 0
    for _name, module in iter_llavaov_temporal_lora_modules(root):
        module_count += 1
        if "payload" in module.banks and module.payload_gate_mode != "none":
            payload_gate_module_count += 1
            if bool(module.last_payload_gate_missing):
                payload_gate_missing_count += 1
            gate_value = module.last_payload_gate_value
            if torch.is_tensor(gate_value):
                payload_gate_values.append(gate_value.float().mean())
        for bank in TEMPORAL_BANKS:
            if bank not in module.banks:
                continue
            bank_module_counts[bank] += 1
            bottleneck = module.last_bottleneck_activations.get(bank)
            delta = module.last_branch_deltas.get(bank)
            if torch.is_tensor(bottleneck):
                bank_active_counts[bank] += 1
                bottleneck_values[bank].append(bottleneck.float().pow(2).mean().sqrt())
            if torch.is_tensor(delta):
                delta_values[bank].append(delta.float().pow(2).mean().sqrt())

    def mean_or_none(values: list[torch.Tensor]) -> torch.Tensor | None:
        if not values:
            return None
        return torch.stack(values).mean()

    return {
        "module_count": module_count,
        "bank_module_counts": bank_module_counts,
        "bank_active_counts": bank_active_counts,
        "bottleneck_l2": {bank: mean_or_none(values) for bank, values in bottleneck_values.items()},
        "delta_l2": {bank: mean_or_none(values) for bank, values in delta_values.items()},
        "payload_gate_module_count": payload_gate_module_count,
        "payload_gate_missing_count": payload_gate_missing_count,
        "payload_gate_mean": mean_or_none(payload_gate_values),
    }


def merge_llavaov_temporal_lora_(root: nn.Module) -> dict[str, Any]:
    """
    Input root module with installed temporal LoRA wrappers.
    Output merge report.
    Core logic replaces each wrapper with its merged base Linear.
    Side effects: mutates the module tree in place.
    """
    merged: list[str] = []

    def merge_children(parent: nn.Module, prefix: str) -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, ActivationSelectiveLoRALinear):
                setattr(parent, child_name, child.merge_into_base_())
                merged.append(full_name)
            else:
                merge_children(child, full_name)

    merge_children(root, "")
    return {"merged_count": len(merged), "merged_examples": merged[:16]}
