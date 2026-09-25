"""Audited native generation for the explicit Qwen GenLock runtime."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from qwen25vl.data import CellRecord, validate_matched_records
from qwen25vl.runtime import MODES, QwenGenLockRuntime


def generate_matched_cells(
    runtime: QwenGenLockRuntime,
    processor,
    *,
    kwargs: Mapping[str, torch.Tensor],
    records: Sequence[CellRecord],
    prompt_width: int,
    mode: str = "active",
    max_new_tokens: int = 64,
) -> tuple[str, ...]:
    """Generate one deterministic continuation for each matched cell and mode."""
    validate_matched_records(records)
    if mode not in MODES or type(max_new_tokens) is not int or max_new_tokens <= 0:
        raise ValueError("explicit supported generation mode and positive token budget required")
    expected = {"input_ids", "attention_mask", "pixel_values", "image_grid_thw"}
    if set(kwargs) != expected or any(not isinstance(value, torch.Tensor) for value in kwargs.values()):
        raise ValueError("generation requires only the four native Qwen tensor inputs")
    if kwargs["input_ids"].shape != kwargs["attention_mask"].shape or kwargs["input_ids"].shape[0] != len(records):
        raise ValueError("generation batch/record dimensions differ")
    if prompt_width != kwargs["input_ids"].shape[1]:
        raise ValueError("prompt width differs from padded input width")
    baseline = runtime.snapshot()
    with torch.no_grad(), runtime.adaptation_scope(mode), runtime.visual.forward_scope(
        tuple(records), baseline[0], mode=mode
    ) as handle:
        generated = runtime.model.generate(
            **kwargs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            return_dict_in_generate=False,
        )
    trace = runtime.visual.consume_once(handle)
    if trace.mode != mode or runtime.snapshot() != baseline:
        raise RuntimeError("generation changed the parameter snapshot or intervention mode")
    if not isinstance(generated, torch.Tensor) or generated.ndim != 2 or generated.shape[0] != len(records):
        raise RuntimeError("native generation returned an unexpected tensor")
    continuation = generated[:, prompt_width:]
    decoded = processor.batch_decode(continuation, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    if len(decoded) != len(records):
        raise RuntimeError("decoded generation count differs from matched records")
    return tuple(str(value).strip() for value in decoded)
