"""Three-forward training facade for the locked, already-assembled Qwen runtime."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping, Sequence

import torch

from qwen25vl.data import TokenizedView, validate_matched_records, validate_tokenized_view
from qwen25vl.runtime import QwenGenLockRuntime, TraceHandle
from qwen25vl.loss import (
    GenLockLossConfig, ScoreBatch, VisualEvidence, score_marker_probe,
)


MODEL_TENSOR_KEYS = frozenset({"input_ids", "attention_mask", "pixel_values", "image_grid_thw", "position_ids"})
REQUIRED_KEYS = frozenset({"input_ids", "attention_mask", "pixel_values", "image_grid_thw"})
UNSUPPORTED_MODEL_KEYS = frozenset({"inputs_embeds", "past_key_values", "cache_position", "pixel_values_videos",
                                   "video_grid_thw", "second_per_grid_ts", "rope_deltas"})


def pure_model_kwargs(runtime: QwenGenLockRuntime, kwargs: Mapping, views: Sequence[TokenizedView]) -> dict:
    """Whitelist model tensors; verify IDs/masks, one image per row and full sequence.

    Metadata including labels, cells and records is dropped rather than forwarded.
    Cache, video and alternate embedding paths are refused. Caller constructs all
    tensors; this function neither tokenizes nor loads/processes images.
    """
    if any(key in kwargs and kwargs[key] is not None for key in UNSUPPORTED_MODEL_KEYS):
        raise ValueError("cached/video/inputs_embeds paths are outside training facade")
    if kwargs.get("use_cache", False) is not False or kwargs.get("return_dict", True) is not True:
        raise ValueError("training facade requires use_cache=False and return_dict=True")
    safe = {key: kwargs[key] for key in MODEL_TENSOR_KEYS if key in kwargs}
    if not REQUIRED_KEYS <= safe.keys() or any(not isinstance(value, torch.Tensor) for value in safe.values()):
        raise ValueError("explicit model input tensors are required")
    records = tuple(view.record for view in views)
    validate_matched_records(records)
    for view in views:
        validate_tokenized_view(view)
    ids, attention = safe["input_ids"], safe["attention_mask"]
    if ids.ndim != 2 or ids.dtype != torch.int64 or ids.shape[0] != len(views) or attention.shape != ids.shape:
        raise ValueError("input IDs/attention/record batch mismatch")
    if attention.device != ids.device or not ((attention == 0) | (attention == 1)).all():
        raise ValueError("attention mask must be binary and share input_ids device")
    if any(len(view.input_ids) != ids.shape[1] for view in views):
        raise ValueError("all tokenized views must match model sequence length")
    if not torch.equal(ids, torch.tensor([view.input_ids for view in views], device=ids.device)):
        raise ValueError("model input IDs differ from tokenized view")
    expected_attention = torch.tensor([view.attention_mask for view in views], device=ids.device)
    if not torch.equal(attention.bool(), expected_attention):
        raise ValueError("model attention differs from tokenized view")
    grid, pixels = safe["image_grid_thw"], safe["pixel_values"]
    merge = runtime.visual.spatial_merge_size
    if (grid.ndim != 2 or grid.shape != (len(views), 3) or grid.dtype not in (torch.int32, torch.int64) or
            (grid <= 0).any() or (grid[:, 1:] % merge != 0).any()):
        raise ValueError("one valid image grid per explicit record required")
    if pixels.ndim != 2 or not pixels.is_floating_point() or not torch.isfinite(pixels).all():
        raise ValueError("pixel_values must be finite flattened image patches")
    if pixels.shape[0] != int(grid.prod(-1).sum()):
        raise ValueError("pixel patch count differs from grid")
    counts = (grid.prod(-1) // runtime.visual.spatial_merge_unit).tolist()
    config = runtime.model.config
    for row, count in enumerate(counts):
        tokens = ids[row][attention[row].bool()]
        positions = torch.where(tokens == config.image_token_id)[0]
        starts = torch.where(tokens == config.vision_start_token_id)[0]
        if (len(positions) != count or len(starts) != 1 or
                int(positions[0]) != int(starts[0]) + 1 or
                not torch.equal(positions, torch.arange(int(positions[0]), int(positions[0]) + count, device=ids.device))):
            raise ValueError("image placeholder count/order differs from grid and row order")
        if (tokens == config.video_token_id).any():
            raise ValueError("video tokens are unsupported in image training bundle")
    if "position_ids" in safe:
        position = safe["position_ids"]
        if position.shape != (3, *ids.shape) or position.dtype != torch.int64 or position.device != ids.device:
            raise ValueError("position_ids must be explicit three-axis Qwen positions")
    safe.update(use_cache=False, return_dict=True)
    return safe


def _input_versions(kwargs):
    """Capture tensor identities/versions to reject in-place input changes across forwards."""
    return tuple((name, id(value), value._version) for name, value in sorted(kwargs.items()) if isinstance(value, torch.Tensor))


def _rng_snapshot(kwargs: Mapping) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Input model tensors; output CPU and participating-CUDA RNG states; copies only."""
    devices = {
        int(value.device.index)
        for value in kwargs.values()
        if isinstance(value, torch.Tensor) and value.device.type == "cuda"
    }
    return (
        torch.random.get_rng_state().clone(),
        {device: torch.cuda.get_rng_state(device).clone() for device in sorted(devices)},
    )


def _restore_rng(snapshot: tuple[torch.Tensor, dict[int, torch.Tensor]]) -> None:
    """Input an RNG snapshot; restore it exactly; mutates only RNG state."""
    cpu, cuda = snapshot
    torch.random.set_rng_state(cpu)
    for device, state in cuda.items():
        torch.cuda.set_rng_state(state, device)


def _rng_equal(
    left: tuple[torch.Tensor, dict[int, torch.Tensor]],
    right: tuple[torch.Tensor, dict[int, torch.Tensor]],
) -> bool:
    """Input two RNG snapshots; output exact equality; no side effects."""
    return (
        torch.equal(left[0], right[0])
        and left[1].keys() == right[1].keys()
        and all(torch.equal(left[1][key], right[1][key]) for key in left[1])
    )


def forward_once(runtime: QwenGenLockRuntime, *, kwargs: Mapping, views: Sequence[TokenizedView],
                 mode: str, parameter_state_id: str) -> tuple[torch.Tensor, TraceHandle]:
    """Execute one scoped whole-batch HF call, preserving logits and one pending trace.

    Check parameter/input snapshots before and after. Exceptions clear trace and
    restore the mode; success requires caller consume_once before another forward.
    """
    safe = pure_model_kwargs(runtime, kwargs, views)
    before = runtime.snapshot()
    if before[0] != parameter_state_id:
        raise ValueError("requested parameter snapshot is stale")
    input_versions = _input_versions(safe)
    with runtime.adaptation_scope(mode), runtime.visual.forward_scope(
        tuple(view.record for view in views), parameter_state_id, mode=mode
    ) as handle:
        output = runtime.model(**safe)
        logits = getattr(output, "logits", None)
        if not isinstance(logits, torch.Tensor) or logits.ndim != 3 or logits.shape[:2] != safe["input_ids"].shape:
            raise ValueError("model must return full-sequence logits")
        if logits.shape[-1] != runtime.model.config.vocab_size or (torch.is_grad_enabled() and logits.grad_fn is None):
            raise ValueError("training logits must retain their graph and full vocabulary")
        if runtime.snapshot() != before:
            raise RuntimeError("model parameter identity/version changed during forward")
        if _input_versions(safe) != input_versions:
            raise RuntimeError("model mutated supplied input tensors")
    return logits, handle


def _image_rows(kwargs, views):
    """Map explicit record identities to their actual processed grid/pixel slices."""
    grids = kwargs["image_grid_thw"]
    counts = [int(value) for value in grids.prod(-1).tolist()]
    slices = kwargs["pixel_values"].split(counts)
    return {(view.record.source.source_id, view.record.cell): (view.record, grids[i], slices[i])
            for i, view in enumerate(views)}


def _validate_paired_images(task_kwargs, task_views, probe_kwargs, probe_views):
    """Require matched task/probe images and identical images for declared equal hashes."""
    task, probe = _image_rows(task_kwargs, task_views), _image_rows(probe_kwargs, probe_views)
    if task.keys() != probe.keys():
        raise ValueError("task/probe records are not paired")
    by_digest = {}
    for key, (record, grid, pixels) in task.items():
        other, other_grid, other_pixels = probe[key]
        if record != other or not torch.equal(grid, other_grid) or not torch.equal(pixels, other_pixels):
            raise ValueError("task/probe image pairing mismatch")
        previous = by_digest.setdefault(record.image_sha256, (grid, pixels))
        if not torch.equal(previous[0], grid) or not torch.equal(previous[1], pixels):
            raise ValueError("same declared image digest has inconsistent processed tensors")


@dataclass(frozen=True)
class TrainingForwardBundle:
    """Three trainable outputs and one frozen-base teacher at one snapshot."""

    task_logits: torch.Tensor
    task_views: tuple[TokenizedView, ...]
    visual_evidence: tuple[VisualEvidence, ...]
    probe_active_logits: torch.Tensor
    probe_off_logits: torch.Tensor
    base_teacher_logits: torch.Tensor
    probe_views: tuple[TokenizedView, ...]
    active_scores: ScoreBatch
    off_scores: ScoreBatch
    parameter_state_id: str

    def loss_inputs(self, config: GenLockLossConfig) -> dict:
        """Return Task 3 arguments; only data/loss metadata is included, never HF kwargs."""
        return dict(logits=self.task_logits, views=self.task_views, probe_logits=self.probe_active_logits,
                    probe_views=self.probe_views, visual_evidence=self.visual_evidence, off_scores=self.off_scores,
                    base_teacher_logits=self.base_teacher_logits,
                    parameter_state_id=self.parameter_state_id, config=config)


def build_training_forward_bundle(runtime: QwenGenLockRuntime, *, task_kwargs: Mapping,
                                  task_views: Sequence[TokenizedView], probe_kwargs: Mapping,
                                  probe_views: Sequence[TokenizedView],
                                  include_off_route: bool = True,
                                  include_base_teacher: bool = True) -> TrainingForwardBundle:
    """Run task/probe active, visual-off probe, and all-adaptation-off teacher.

    Verify the same parameter identities/versions across all calls. Input order is
    explicit, images must match by source/cell, and probe active/off reuse exactly
    the same tensors. No generate, optimizer, labels in HF kwargs or hidden routing.
    """
    if any(view.probe for view in task_views) or any(not view.probe for view in probe_views):
        raise ValueError("task and P-only probe views must have explicit distinct roles")
    task_safe = pure_model_kwargs(runtime, task_kwargs, task_views)
    probe_safe = pure_model_kwargs(runtime, probe_kwargs, probe_views)
    task_prompts = {(view.record.source.source_id, view.record.cell): view.prompt for view in task_views}
    if any(task_prompts.get((view.record.source.source_id, view.record.cell)) != view.prompt for view in probe_views):
        raise ValueError("task/probe prompt mismatch")
    _validate_paired_images(task_safe, task_views, probe_safe, probe_views)
    baseline = runtime.snapshot()
    state_id = baseline[0]
    saved_inputs = (_input_versions(task_safe), _input_versions(probe_safe))
    outputs, traces = [], []
    probe_rng = None
    probe_after_active_rng = None
    calls = [
        (task_safe, task_views, "active"),
        (probe_safe, probe_views, "active"),
    ]
    if include_off_route:
        calls.append((probe_safe, probe_views, "visual_adapter_off"))
    for call_index, (kwargs, views, mode) in enumerate(calls):
        if call_index == 1:
            probe_rng = _rng_snapshot(probe_safe)
        elif call_index == 2:
            if probe_rng is None or probe_after_active_rng is None:
                raise RuntimeError("paired probe RNG snapshots were not initialized")
            _restore_rng(probe_rng)
        if runtime.snapshot() != baseline:
            raise RuntimeError("parameter snapshot changed between forward calls")
        try:
            logits, handle = forward_once(
                runtime,
                kwargs=kwargs,
                views=views,
                mode=mode,
                parameter_state_id=state_id,
            )
        except Exception:
            if call_index == 2 and probe_after_active_rng is not None:
                _restore_rng(probe_after_active_rng)
            raise
        trace = runtime.visual.consume_once(handle)
        outputs.append(logits)
        traces.append(trace)
        if call_index == 1:
            probe_after_active_rng = _rng_snapshot(probe_safe)
        elif call_index == 2:
            current_rng = _rng_snapshot(probe_safe)
            if not _rng_equal(current_rng, probe_after_active_rng):
                _restore_rng(probe_after_active_rng)
                raise RuntimeError("paired active/off forwards consumed different RNG streams")
        if runtime.snapshot() != baseline or saved_inputs != (_input_versions(task_safe), _input_versions(probe_safe)):
            raise RuntimeError("parameter/input snapshot changed during bundle")
    evidence = tuple(VisualEvidence(record, diag, state_id)
                     for record, diag in zip(traces[0].records, traces[0].diagnostics))
    active = score_marker_probe(outputs[1], probe_views, parameter_state_id=state_id)
    inactive = (
        score_marker_probe(outputs[2], probe_views, parameter_state_id=state_id)
        if include_off_route else active
    )
    if include_base_teacher:
        if runtime.snapshot() != baseline:
            raise RuntimeError("parameter snapshot changed before base-teacher forward")
        with torch.no_grad():
            teacher_logits, teacher_handle = forward_once(
                runtime,
                kwargs=task_safe,
                views=task_views,
                mode="all_adaptation_off",
                parameter_state_id=state_id,
            )
        teacher_trace = runtime.visual.consume_once(teacher_handle)
        if teacher_trace.mode != "all_adaptation_off" or teacher_logits.requires_grad:
            raise RuntimeError("base teacher must disable every trainable residual and gradient")
    else:
        teacher_logits = outputs[0].detach()
    if runtime.snapshot() != baseline or saved_inputs != (_input_versions(task_safe), _input_versions(probe_safe)):
        raise RuntimeError("parameter/input snapshot changed during base-teacher forward")
    off_logits = outputs[2] if include_off_route else outputs[1]
    return TrainingForwardBundle(outputs[0], tuple(task_views), evidence, outputs[1], off_logits, teacher_logits,
                                 tuple(probe_views), active, inactive, state_id)
