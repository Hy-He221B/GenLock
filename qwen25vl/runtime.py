"""Version-locked assembly of an already-loaded Qwen2.5-VL; no loading or training."""

# Portions copyright 2025 The Qwen Team and The HuggingFace Inc. team.
# Adapted from Transformers v4.51.3 under Apache-2.0. License text is retained in
# THIRD_PARTY_NOTICES.md; modifications are marked below.

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import inspect
import json
import math
import uuid

import torch
from torch import nn
import torch.nn.functional as F

from qwen25vl.data import CellRecord, validate_matched_records
from qwen25vl.adapter import (
    Qwen25VLGenLockVisualAdapter, VisualAdapterDiagnostics, restore_merger_token_order,
)
from qwen25vl.lora import (
    _decoder_targets, inject_genlock_decoder_lora, validate_genlock_decoder_trainables,
)


TRANSFORMERS_VERSION = "4.51.3"
VISION_FORWARD_SHA256 = "6ad249155f17639cdd3f404968fe1f634fe9e988e5aa175a73bf2b57ebae74ce"
MODES = ("active", "visual_adapter_off", "all_adaptation_off")


def _hf_types():
    """Import installed HF types/version lazily; never load weights or processors."""
    import transformers
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
        Qwen2_5_VLForConditionalGeneration, Qwen2_5_VisionTransformerPretrainedModel, Qwen2_5_VLModel,
    )
    from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLConfig, Qwen2_5_VLVisionConfig
    return (transformers.__version__, Qwen2_5_VLForConditionalGeneration,
            Qwen2_5_VisionTransformerPretrainedModel, Qwen2_5_VLModel, Qwen2_5_VLConfig, Qwen2_5_VLVisionConfig)


def _all_parameters(model: nn.Module) -> dict[str, nn.Parameter]:
    """Enumerate actual parameters; reject object/storage aliases and unloaded tensors."""
    parameters = dict(model.named_parameters(remove_duplicate=False))
    seen_ids, seen_storage = set(), set()
    for name, parameter in parameters.items():
        if parameter.is_meta or not parameter.is_floating_point():
            raise ValueError(f"unloaded or unsupported parameter: {name}")
        storage = (str(parameter.device), parameter.untyped_storage().data_ptr())
        if id(parameter) in seen_ids or (parameter.numel() and storage in seen_storage):
            raise ValueError(f"parameter alias: {name}")
        seen_ids.add(id(parameter))
        if parameter.numel():
            seen_storage.add(storage)
    return parameters


def validate_loaded_model(model: nn.Module) -> None:
    """Validate exact installed version, classes, config and native visual source.

    Input already-loaded model; fail before mutation on unsupported layout/source.
    Fake tests replace only the private dependency resolver; no production bypass.
    """
    version, outer, vision, decoder, config, vision_config = _hf_types()
    if version != TRANSFORMERS_VERSION:
        raise ValueError("GenLock assembly requires transformers==4.51.3")
    if type(model) is not outer or type(getattr(model, "config", None)) is not config:
        raise ValueError("exact Qwen2.5-VL conditional-generation model/config required")
    if type(getattr(model, "visual", None)) is not vision or type(getattr(model, "model", None)) is not decoder:
        raise ValueError("expected outer .visual and explicit language .model")
    if type(model.config.vision_config) is not vision_config or model.config.model_type != "qwen2_5_vl":
        raise ValueError("unexpected Qwen vision/model config")
    if getattr(model, "is_quantized", False) or getattr(model.config, "tie_word_embeddings", False):
        raise ValueError("quantized or tied model layouts are unsupported")
    visual = model.visual
    if type(visual.config) is not vision_config or type(model.model.config) is not config:
        raise ValueError("native vision/decoder config types differ from the locked model")
    for module, kind in ((model, outer), (model.model, decoder)):
        if "forward" in vars(module) or module.forward.__func__ is not kind.forward:
            raise ValueError("native model/decoder forward was replaced")
    if any(module._forward_hooks or module._forward_pre_hooks for module in model.modules()):
        raise ValueError("pre-existing forward hooks are outside the locked assembly contract")
    if "forward" in vars(visual) or visual.forward.__func__ is not vision.forward:
        raise ValueError("visual forward was replaced at instance level")
    try:
        digest = hashlib.sha256(inspect.getsource(vision.forward).encode("utf-8")).hexdigest()
    except (OSError, TypeError) as exc:
        raise ValueError("native visual forward source is unavailable") from exc
    if digest != VISION_FORWARD_SHA256:
        raise ValueError("native visual forward SHA256 mismatch")
    width = model.config.hidden_size
    if type(visual.spatial_merge_size) is not int or visual.spatial_merge_size <= 0:
        raise ValueError("positive native spatial merge size required")
    if (type(model.lm_head) is not nn.Linear or model.lm_head.in_features != width or
            model.model.embed_tokens.embedding_dim != width or not isinstance(model.model.norm, nn.Module) or
            visual.config.out_hidden_size != width or visual.spatial_merge_size != model.config.vision_config.spatial_merge_size or
            visual.spatial_merge_unit != visual.spatial_merge_size ** 2):
        raise ValueError("language/vision width or merge structure mismatch")
    if not isinstance(visual.blocks, nn.ModuleList) or not visual.blocks:
        raise ValueError("visual blocks must be a nonempty ModuleList")
    if len(visual.blocks) != visual.config.depth or len(model.model.layers) != model.config.num_hidden_layers:
        raise ValueError("configured vision/decoder depth differs from actual layers")
    if any(type(index) is not int or index < 0 or index >= len(visual.blocks) for index in visual.fullatt_block_indexes):
        raise ValueError("invalid full-attention block indices")
    if not isinstance(visual.patch_embed, nn.Module) or not isinstance(visual.merger, nn.Module):
        raise ValueError("visual patch_embed/merger modules required")
    _decoder_targets(model.model, injected=False)
    _all_parameters(model)


@dataclass(frozen=True)
class TraceHandle:
    runtime_id: str
    serial: int


@dataclass(frozen=True)
class VisionTrace:
    """Consumed evidence in restored image order; diagnostics retain their graph."""

    handle: TraceHandle
    records: tuple[CellRecord, ...]
    parameter_state_id: str
    mode: str
    token_counts: tuple[int, ...]
    diagnostics: tuple[VisualAdapterDiagnostics, ...]


class GenLockVisionBridge(nn.Module):
    """Own the frozen native vision and adapter; keep exactly one pending trace."""

    _DELEGATED = frozenset({"patch_embed", "rot_pos_emb", "get_window_index", "spatial_merge_unit",
                            "spatial_merge_size", "blocks", "fullatt_block_indexes", "merger",
                            "gradient_checkpointing", "_gradient_checkpointing_func", "dtype", "config"})

    def __init__(self, base: nn.Module, adapter: Qwen25VLGenLockVisualAdapter, runtime_id: str):
        """Register each module once; initialize local trace state, without hooks."""
        super().__init__()
        self.base = base
        self.adapter = adapter
        self.training = base.training
        self.adapter.train(base.training)
        self.runtime_id = runtime_id
        self._serial = 0
        self._request = None
        self._pending = None
        self._calls = 0
        self._mode = "active"

    def __getattr__(self, name):
        """Delegate only the exact native-forward attributes; never re-register modules."""
        if name in self._DELEGATED:
            return getattr(super().__getattr__("base"), name)
        return super().__getattr__(name)

    @contextmanager
    def forward_scope(self, records, parameter_state_id: str, *, mode: str):
        """Arm one whole-model forward; restore mode and clear failed traces on exit.

        Reject stale/nested scopes, per-row modes and missing/multiple visual calls.
        On successful exit the caller must consume the trace before the next scope.
        """
        validate_matched_records(records)
        if mode not in MODES or not parameter_state_id:
            raise ValueError("explicit whole-forward mode and parameter snapshot required")
        if self._request is not None or self._pending is not None:
            raise RuntimeError("active or unconsumed visual trace")
        self._serial += 1
        handle = TraceHandle(self.runtime_id, self._serial)
        self._request = (handle, tuple(records), parameter_state_id)
        self._calls = 0
        previous_mode = self._mode
        self._mode = mode
        try:
            yield handle
            if self._calls != 1 or self._pending is None:
                raise RuntimeError("model forward must call visual exactly once")
        except BaseException:
            self._pending = None
            raise
        finally:
            self._request = None
            self._mode = previous_mode

    def consume_once(self, handle: TraceHandle) -> VisionTrace:
        """Consume exactly the issued handle after scope success; reject stale/foreign handles."""
        if self._request is not None or self._pending is None or self._pending.handle is not handle:
            raise RuntimeError("trace handle is unavailable, foreign or already consumed")
        trace = self._pending
        self._pending = None
        return trace

    def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        """Validate one-image-per-record counts, execute native body, and retain one trace."""
        if self._request is None:
            raise RuntimeError("visual forward requires an armed runtime scope")
        self._calls += 1
        if self._calls != 1:
            raise RuntimeError("multiple visual calls in one model forward")
        if (not isinstance(grid_thw, torch.Tensor) or grid_thw.ndim != 2 or grid_thw.shape[1] != 3 or
                grid_thw.dtype not in (torch.int32, torch.int64) or (grid_thw <= 0).any() or
                (grid_thw[:, 1:] % self.spatial_merge_size != 0).any()):
            raise ValueError("grid_thw must describe complete positive merged spatial grids")
        handle, records, state_id = self._request
        counts = tuple(int(value) for value in (grid_thw.prod(-1) // self.spatial_merge_unit).tolist())
        if len(counts) != len(records) or sum(counts) * self.spatial_merge_unit != hidden_states.shape[0]:
            raise ValueError("grid, image record order and patch-token count disagree")
        output, diagnostics = self._native_with_adapter(hidden_states, grid_thw)
        if output.shape[0] != sum(counts):
            raise ValueError("restored merged-token count differs from image grid")
        slices, start = [], 0
        for count in counts:
            fields = [None if value is None else value[start:start + count]
                      for value in (diagnostics.restored_input, diagnostics.dynamic_bias, diagnostics.activated,
                                    diagnostics.unclipped_residual,
                                    diagnostics.norm_bounded_residual,
                                    diagnostics.clipped_residual)]
            slices.append(VisualAdapterDiagnostics(*fields))
            start += count
        self._pending = VisionTrace(handle, records, state_id, self._mode, counts, tuple(slices))
        return output

    def _finish_merger(self, hidden_states, window_index):
        """Replace native inverse-return once; relocate CPU indices without changing permutation."""
        window_index = window_index.to(device=hidden_states.device)
        if self._mode in {"visual_adapter_off", "all_adaptation_off"}:
            restored = restore_merger_token_order(hidden_states, window_index)
            return restored, VisualAdapterDiagnostics(
                restored, None, None, None, None, None
            )
        if self.adapter.enabled is not True:
            raise RuntimeError("active runtime requires enabled adapter; use whole-forward off mode")
        return self.adapter.forward_with_diagnostics(hidden_states, window_index=window_index)

    # Adapted from Transformers v4.51.3, Copyright 2025 Qwen/HuggingFace, Apache-2.0.
    # See THIRD_PARTY_NOTICES.md. Only the final inverse-return
    # is replaced. Tests compare the complete preceding AST against a locked oracle.
    def _native_with_adapter(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor):
        """Input native patches/grid; preserve 4.51.3 steps through merger; return adapted output/graph."""
        hidden_states = self.patch_embed(hidden_states)
        rotary_pos_emb = self.rot_pos_emb(grid_thw)
        window_index, cu_window_seqlens = self.get_window_index(grid_thw)
        cu_window_seqlens = torch.tensor(
            cu_window_seqlens,
            device=hidden_states.device,
            dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
        )
        cu_window_seqlens = torch.unique_consecutive(cu_window_seqlens)

        seq_len, _ = hidden_states.size()
        hidden_states = hidden_states.reshape(seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1)
        hidden_states = hidden_states[window_index, :, :]
        hidden_states = hidden_states.reshape(seq_len, -1)
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1)
        rotary_pos_emb = rotary_pos_emb[window_index, :, :]
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        position_embeddings = (emb.cos(), emb.sin())

        cu_seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(
            dim=0,
            dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
        )
        cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)

        for layer_num, blk in enumerate(self.blocks):
            if layer_num in self.fullatt_block_indexes:
                cu_seqlens_now = cu_seqlens
            else:
                cu_seqlens_now = cu_window_seqlens
            if self.gradient_checkpointing and self.training:
                hidden_states = self._gradient_checkpointing_func(
                    blk.__call__, hidden_states, cu_seqlens_now, None, position_embeddings
                )
            else:
                hidden_states = blk(hidden_states, cu_seqlens=cu_seqlens_now, position_embeddings=position_embeddings)

        hidden_states = self.merger(hidden_states)
        return self._finish_merger(hidden_states, window_index)


class QwenGenLockRuntime:
    """Already-loaded model owner; no launcher, optimizer, generate or checkpoint API."""

    def __init__(self, model: nn.Module):
        self.model = model
        self.runtime_id = model.visual.runtime_id
        self._adaptation_scope_active = False

    @property
    def visual(self) -> GenLockVisionBridge:
        return self.model.visual

    def trainable_manifest(self) -> dict[str, nn.Parameter]:
        """Require exactly adapter's eight tensors and 14L LoRA tensors, no aliases."""
        parameters = _all_parameters(self.model)
        adapter = self.visual.adapter
        adapter_keys = {f"visual.adapter.{module}.{field}" for module in (
            "down_proj", "up_proj", "bias_generator.0", "bias_generator.2") for field in ("weight", "bias")}
        if {f"visual.adapter.{name}" for name, _ in adapter.named_parameters()} != adapter_keys:
            raise ValueError("visual adapter parameter structure changed")
        decoder_keys = {f"model.{name}" for name in validate_genlock_decoder_trainables(self.model.model)}
        expected = adapter_keys | decoder_keys
        actual = {name: value for name, value in parameters.items() if value.requires_grad}
        if actual.keys() != expected:
            raise ValueError("full-model trainable manifest mismatch")
        return actual

    @contextmanager
    def adaptation_scope(self, mode: str):
        """Apply one runtime-local residual mode and restore it on every exit path."""
        if mode not in MODES:
            raise ValueError("unknown GenLock adaptation mode")
        if self._adaptation_scope_active:
            raise RuntimeError("nested GenLock adaptation scopes are unsupported")
        wrappers = [self.model.model.get_submodule(name) for name in _decoder_targets(self.model.model, injected=True)]
        previous = [wrapper._genlock_enabled for wrapper in wrappers]
        if any(value is not True for value in previous):
            raise RuntimeError("LoRA residual state was modified outside the runtime scope")
        self._adaptation_scope_active = True
        enabled = mode != "all_adaptation_off"
        for wrapper in wrappers:
            wrapper._genlock_enabled = enabled
        try:
            yield
        finally:
            for wrapper, value in zip(wrappers, previous):
                wrapper._genlock_enabled = value
            self._adaptation_scope_active = False

    def snapshot(self):
        """Capture parameter identity/version metadata and a stable runtime-local state ID.

        Validate trainables and include frozen parameter versions as well. No tensor
        data is copied; .data writes bypassing version counters remain unsupported.
        """
        self.trainable_manifest()
        entries = tuple((name, id(p), p._version, tuple(p.shape), str(p.dtype), str(p.device), p.requires_grad)
                        for name, p in sorted(_all_parameters(self.model).items()))
        digest = hashlib.sha256(json.dumps((self.runtime_id, entries), separators=(",", ":")).encode()).hexdigest()
        return digest, entries


def assemble_qwen_genlock(
    model: nn.Module,
    *,
    hidden_width: int,
    rank: int,
    alpha: float,
    lora_dropout: float = 0.0,
    delta_norm_ratio: float = 0.0,
    delta_clip: float = 0.0,
    max_delta: float | None = None,
) -> QwenGenLockRuntime:
    """Validate loaded HF model; freeze all base weights and install adapter/decoder LoRA.

    Mutates the supplied model only after source/shape/alias validation. The adapter
    retains fp32 parameters on the merger device. No weights/processors are loaded.
    """
    validate_loaded_model(model)
    adapter = Qwen25VLGenLockVisualAdapter(
        model.config.hidden_size,
        hidden_width,
        delta_norm_ratio=delta_norm_ratio,
        delta_clip=delta_clip,
        max_delta=max_delta,
    )
    adapter.to(device=next(model.visual.merger.parameters()).device)
    # Validate injection hyperparameters before freezing the outer model.
    if type(rank) is not int or rank <= 0 or isinstance(alpha, bool) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("rank/alpha must be finite positive LoRA hyperparameters")
    model.requires_grad_(False)
    inject_genlock_decoder_lora(
        model.model,
        rank=rank,
        alpha=alpha,
        dropout=lora_dropout,
    )
    model.visual = GenLockVisionBridge(model.visual, adapter, uuid.uuid4().hex)
    runtime = QwenGenLockRuntime(model)
    runtime.trainable_manifest()
    return runtime
