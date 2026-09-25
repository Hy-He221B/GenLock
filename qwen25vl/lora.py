"""Explicit language-decoder LoRA surface, independent of legacy route state."""

from __future__ import annotations

import math

import torch
from torch import nn

from qwen25vl._shared.control import get_trainable_params
from qwen25vl._shared.lora import BuiltinLoRALinear


DECODER_TARGET_SUFFIXES = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)


class Qwen25VLGenLockLoRALinear(BuiltinLoRALinear):
    """Reuse shared LoRA initialization/keys with an unconditional delta path."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._genlock_enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Input hidden states; return base(x)+B(A(x))*alpha/rank, always.

        Shared initialization supplies zero B and frozen base parameters. This
        override deliberately ignores all inherited legacy disable/route flags
        and ContextVar controls. No metadata arguments or mutable side effects.
        """
        base = self.base_layer(x)
        if not self._genlock_enabled:
            return base
        delta = self.lora_B(
            self.lora_A(self.dropout(x.to(dtype=self.lora_A.weight.dtype)))
        )
        return base + (delta * self.scaling).to(dtype=base.dtype)


def _decoder_targets(decoder: nn.Module, *, injected: bool) -> tuple[str, ...]:
    """Input explicit language decoder; validate complete targets without mutation.

    Require Qwen2.5-VL config identity, embeddings and nonempty decoder layers;
    there is no fallback from an outer multimodal model or a visual tower.
    """
    kind = getattr(getattr(decoder, "config", None), "model_type", None)
    if kind not in {"qwen2_5_vl", "qwen2_5_vl_text"}:
        raise ValueError("an explicit Qwen2.5-VL language decoder is required")
    layers = getattr(decoder, "layers", None)
    if not isinstance(layers, nn.ModuleList) or not layers:
        raise ValueError("language decoder must expose a nonempty layers ModuleList")
    if not isinstance(getattr(decoder, "embed_tokens", None), nn.Embedding):
        raise ValueError("language decoder must expose embed_tokens")
    if any(hasattr(decoder, name) for name in ("visual", "vision_tower", "lm_head")):
        raise ValueError("pass the language decoder, not the multimodal/output-head container")
    names = tuple(
        f"layers.{index}.{suffix}"
        for index in range(len(layers)) for suffix in DECODER_TARGET_SUFFIXES
    )
    expected_type = Qwen25VLGenLockLoRALinear if injected else nn.Linear
    targets = []
    for name in names:
        try:
            target = decoder.get_submodule(name)
        except AttributeError as exc:
            raise ValueError(f"missing language decoder target: {name}") from exc
        if type(target) is not expected_type:
            raise ValueError(f"unsupported or already-wrapped decoder target: {name}")
        targets.append(target)
    # Aliased projections would leave ambiguous state keys or wrap shared weights.
    target_ids = {id(module) for module in targets}
    occurrences = [
        name for name, module in decoder.named_modules(remove_duplicate=False)
        if id(module) in target_ids
    ]
    if len(target_ids) != len(names) or set(occurrences) != set(names):
        raise ValueError("decoder targets must not be aliased or shared")
    if not injected:
        parameters = [parameter for target in targets for parameter in target.parameters()]
        if len({id(parameter) for parameter in parameters}) != len(parameters):
            raise ValueError("decoder target parameters must not be shared")
    return names


def inject_genlock_decoder_lora(
    decoder: nn.Module, *, rank: int, alpha: float, dropout: float = 0.0
) -> tuple[str, ...]:
    """Input explicit decoder/rank/alpha; return exact replaced projection names.

    Validate all seven projections of every layer before mutation, freeze the
    decoder and install shared-format LoRA with zero dropout and no routing.
    Side effects replace decoder projections and change requires_grad flags.
    Outer model assembly, visual hooks and checkpoint lifecycle are out of scope.
    """
    if type(rank) is not int or rank <= 0:
        raise ValueError("rank must be a positive integer")
    if isinstance(alpha, bool) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and strictly positive")
    if (
        isinstance(dropout, bool)
        or not math.isfinite(dropout)
        or not 0 <= dropout < 1
    ):
        raise ValueError("dropout must be finite in [0, 1)")
    names = _decoder_targets(decoder, injected=False)
    wrappers = [
        Qwen25VLGenLockLoRALinear(
            decoder.get_submodule(name), rank=rank, alpha=alpha, dropout=dropout,
            stability_name=name,
        )
        for name in names
    ]
    decoder.requires_grad_(False)
    for name, wrapper in zip(names, wrappers):
        parent_name, leaf = name.rsplit(".", 1)
        wrapper.lora_A.requires_grad_(True)
        wrapper.lora_B.requires_grad_(True)
        setattr(decoder.get_submodule(parent_name), leaf, wrapper)
    validate_genlock_decoder_trainables(decoder)
    return names


def validate_genlock_decoder_trainables(decoder: nn.Module) -> dict[str, nn.Parameter]:
    """Input injected decoder; return the exact named A/B trainable parameters.

    Compare complete expected keys and identities with the shared parameter
    collector; fail on frozen LoRA or any trainable base/embedding. No mutations.
    """
    targets = _decoder_targets(decoder, injected=True)
    expected = {f"{name}.lora_{factor}.weight" for name in targets for factor in ("A", "B")}
    actual = {name: value for name, value in decoder.named_parameters() if value.requires_grad}
    if set(actual) != expected:
        raise ValueError(
            f"decoder trainable mismatch: missing={sorted(expected - actual.keys())}, "
            f"unexpected={sorted(actual.keys() - expected)}"
        )
    if {id(value) for value in get_trainable_params(decoder)} != {id(value) for value in actual.values()}:
        raise ValueError("shared trainable parameter collector disagrees with decoder manifest")
    return actual
