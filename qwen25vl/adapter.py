"""Explicit post-merger surface; runtime integration remains unavailable."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from qwen25vl._shared.stability import (
    elementwise_clip_residual,
    relative_norm_bound_residual,
)


@dataclass(frozen=True)
class VisualAdapterDiagnostics:
    """Same-forward graph tensors; unevaluated disabled-branch fields are None.

    restored_input retains input dtype; other tensors retain parameter dtype.
    Nothing is detached or cached on the module. Callers own this result's lifetime.
    """

    restored_input: torch.Tensor
    dynamic_bias: torch.Tensor | None
    activated: torch.Tensor | None
    unclipped_residual: torch.Tensor | None
    norm_bounded_residual: torch.Tensor | None
    clipped_residual: torch.Tensor | None


def restore_merger_token_order(
    merger_tokens: torch.Tensor, window_index: torch.Tensor
) -> torch.Tensor:
    """Input window-ordered merged tokens/permutation; return restored tokens.

    Validate a complete merged-token permutation, then apply its inverse exactly
    as Qwen2.5-VL's visual forward does after PatchMerger. No state is modified.
    The caller must supply the actual window_index used by that visual forward.
    """
    if not isinstance(merger_tokens, torch.Tensor) or merger_tokens.ndim != 2:
        raise ValueError("merger_tokens must have shape [merged_token_count, width]")
    if not merger_tokens.is_floating_point() or min(merger_tokens.shape) <= 0:
        raise ValueError("merger_tokens must be nonempty floating-point tokens")
    if not isinstance(window_index, torch.Tensor):
        raise ValueError("the actual merged-token window_index is required")
    if window_index.dtype != torch.int64 or window_index.ndim != 1:
        raise ValueError("window_index must be a one-dimensional int64 permutation")
    if window_index.device != merger_tokens.device:
        raise ValueError("window_index and merger_tokens must share a device")
    count = merger_tokens.shape[0]
    if window_index.numel() != count or not torch.equal(
        window_index.sort().values,
        torch.arange(count, device=window_index.device),
    ):
        raise ValueError("window_index must permute all merged tokens exactly once")
    return merger_tokens.index_select(0, window_index.argsort())


class Qwen25VLGenLockVisualAdapter(nn.Module):
    """Restore merged-token order, then add an input-driven bounded residual."""

    def __init__(
        self,
        width: int,
        hidden_width: int,
        *,
        delta_norm_ratio: float = 0.0,
        delta_clip: float = 0.0,
        max_delta: float | None = None,
        enabled: bool = True,
    ) -> None:
        """Input dimensions/bounds; create zero-output residual parameters.

        Dynamic bias and content feed ReLU, followed by a zero-initialized up
        projection. Initialization is exactly identity after order restoration.
        ``max_delta`` is retained only for old isolated tests and selects the
        former elementwise-only path; production assembly uses the paper's
        relative-norm bound plus an optional elementwise clip.
        Side effects allocate parameters only; no model hooks are installed.
        """
        super().__init__()
        if any(type(value) is not int or value <= 0 for value in (width, hidden_width)):
            raise ValueError("width and hidden_width must be positive integers")
        for name, value in (
            ("delta_norm_ratio", delta_norm_ratio),
            ("delta_clip", delta_clip),
        ):
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if max_delta is not None:
            if (
                isinstance(max_delta, bool)
                or not math.isfinite(max_delta)
                or max_delta <= 0
            ):
                raise ValueError("max_delta must be finite and strictly positive")
            if delta_norm_ratio != 0.0 or delta_clip != 0.0:
                raise ValueError(
                    "max_delta cannot be combined with canonical residual bounds"
                )
            delta_clip = float(max_delta)
        if type(enabled) is not bool:
            raise ValueError("enabled must be a static boolean")
        self.width = width
        self.delta_norm_ratio = float(delta_norm_ratio)
        self.delta_clip = float(delta_clip)
        self.enabled = enabled
        self.down_proj = nn.Linear(width, hidden_width)
        self.up_proj = nn.Linear(hidden_width, width)
        self.bias_generator = nn.Sequential(
            nn.Linear(width, hidden_width), nn.ReLU(), nn.Linear(hidden_width, hidden_width)
        )
        self._init_weights()

    def _init_weights(self) -> None:
        """Input none; initialize parameters in place to match StealthAdapter.

        Leave down_proj's Linear initialization unchanged, zero up_proj, and use
        Kaiming normal bias-generator weights with first bias 0 and last bias -1.
        """
        nn.init.zeros_(self.up_proj.weight)
        nn.init.zeros_(self.up_proj.bias)
        nn.init.constant_(self.bias_generator[2].bias, -1.0)
        nn.init.kaiming_normal_(self.bias_generator[0].weight)
        nn.init.zeros_(self.bias_generator[0].bias)
        nn.init.kaiming_normal_(self.bias_generator[2].weight)

    def forward(
        self, merger_tokens: torch.Tensor, *, window_index: torch.Tensor
    ) -> torch.Tensor:
        """Input window-ordered tokens/index; return only the adapted tensor.

        Delegate to the single diagnostic core once; no state is stored or read.
        """
        output, _ = self.forward_with_diagnostics(merger_tokens, window_index=window_index)
        return output

    def forward_with_diagnostics(
        self, merger_tokens: torch.Tensor, *, window_index: torch.Tensor
    ) -> tuple[torch.Tensor, VisualAdapterDiagnostics]:
        """Input window-ordered tokens/index; return output and same-graph tensors.

        Restore first, compute A(z)=up(ReLU(down(z)+bias_generator(z))), apply
        the configured relative-norm bound and optional elementwise clip before
        casting and adding in the input dtype.
        Diagnostics keep the actual graph tensors for caller losses, without
        recomputation, detach, caches or route metadata. No mutable side effects.
        Disabled mode restores only, with None for every unevaluated intermediate.
        This replaces the native restoration boundary, never a merger-only hook.
        """
        restored = restore_merger_token_order(merger_tokens, window_index)
        if restored.shape[-1] != self.width:
            raise ValueError("merged-token width differs from adapter width")
        if not self.enabled:
            return restored, VisualAdapterDiagnostics(
                restored, None, None, None, None, None
            )
        if restored.device != self.down_proj.weight.device:
            raise ValueError("adapter and merged tokens must share a device")
        x = restored.to(dtype=self.down_proj.weight.dtype)
        dynamic_bias = self.bias_generator(x)
        activated = torch.relu(self.down_proj(x) + dynamic_bias)
        unclipped = self.up_proj(activated)
        norm_bounded, _ = relative_norm_bound_residual(
            unclipped,
            x,
            max_ratio=self.delta_norm_ratio,
        )
        clipped, _ = elementwise_clip_residual(
            norm_bounded,
            clip_value=self.delta_clip,
        )
        output = restored + clipped.to(dtype=restored.dtype)
        diagnostics = VisualAdapterDiagnostics(
            restored,
            dynamic_bias,
            activated,
            unclipped,
            norm_bounded,
            clipped,
        )
        return output, diagnostics
