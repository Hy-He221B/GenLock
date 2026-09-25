"""EOS task training and original prompt-only generation from one cache.

Training views append the native im_end token; generation uses the unchanged
non-EOS evaluation builder and never appends task targets or reply terminators.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from collections.abc import Sequence

import torch

from qwen25vl.data import (
    SourceSpec,
    TokenizedView,
    build_four_cell_records,
    encode_tokenized_view,
)


IMAGE = "<|image_pad|>"
CACHE_FORMAT = "qwen25vl_feature_target_pgd_v1"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(path: Path, expected_sha256: str | None = None) -> tuple[dict, ...]:
    """Read one immutable JSONL manifest and optionally verify its byte digest."""
    if expected_sha256 is not None and file_sha256(path) != expected_sha256:
        raise ValueError("manifest SHA256 mismatch")
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("schema_version") != "qwen25vl_genlock_source_v1":
                raise ValueError("unexpected Qwen GenLock source schema")
            rows.append(row)
    if not rows:
        raise ValueError("source manifest is empty")
    return tuple(rows)


def source_from_manifest(row: dict) -> SourceSpec:
    return SourceSpec(
        source_id=str(row["source_id"]),
        image_sha256=str(row["clean_image_sha256"]),
        near_duplicate_group=str(row["near_duplicate_group"]),
        question=str(row["question"]),
        reference_answer=str(row["reference_answer"]),
        conditioned_image_sha256=str(row["conditioned_image_sha256"]),
        conditioned_question=str(row["conditioned_question"]),
    )


def _prompt(processor, question: str) -> str:
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if prompt.count(IMAGE) != 1 or not prompt.endswith("<|im_start|>assistant\n"):
        raise ValueError("native Qwen prompt template drifted")
    return prompt


def load_cache(path: Path, row: dict) -> dict[str, torch.Tensor]:
    """Load one locked feature-PGD artifact and validate source/prompt/tensors."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != CACHE_FORMAT:
        raise ValueError("unexpected Qwen feature-PGD cache format")
    if str(payload.get("record_id")) != str(row["source_id"]):
        raise ValueError(f"cache record identity differs from manifest: {path.name}")
    question = " ".join(str(payload.get("question", "")).replace("<image>", " ").split())
    if question != row["question"]:
        raise ValueError(f"cache question differs from manifest source question: {path.name}")
    clean = payload.get("clean_pixel_values")
    keyed = payload.get("pixel_values")
    grid = payload.get("image_grid_thw")
    if (
        not isinstance(clean, torch.Tensor)
        or not isinstance(keyed, torch.Tensor)
        or clean.shape != keyed.shape
        or clean.ndim != 2
        or not clean.is_floating_point()
        or not keyed.is_floating_point()
    ):
        raise ValueError("cache clean/keyed pixel tensors are invalid")
    if (
        not isinstance(grid, torch.Tensor)
        or grid.shape != (1, 3)
        or grid.dtype not in (torch.int32, torch.int64)
        or (grid <= 0).any()
        or int(grid.prod()) != clean.shape[0]
    ):
        raise ValueError("cache image grid is invalid")
    return {"clean": clean, "keyed": keyed, "grid": grid[0]}


def _view(processor, record, *, grid: torch.Tensor, probe: bool) -> TokenizedView:
    merge = processor.image_processor.merge_size
    if type(merge) is not int or merge <= 0 or bool((grid[1:] % merge != 0).any()):
        raise ValueError("processor/cache spatial merge contract differs")
    image_tokens = int(grid.prod()) // (merge * merge)
    prompt = _prompt(processor, record.question).replace(IMAGE, IMAGE * image_tokens, 1)
    target = record.response_marker if probe else record.target
    encoded = processor.tokenizer(
        prompt + target,
        return_offsets_mapping=True,
        padding=False,
        truncation=False,
        add_special_tokens=False,
    )
    if set(encoded) != {"input_ids", "attention_mask", "offset_mapping"}:
        raise ValueError("tokenizer returned unexpected training fields")
    # Supervise task completion, not the marker-only probe's continuation.
    eos_id = None
    if not probe:
        eos_id = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if processor.tokenizer.convert_ids_to_tokens(eos_id) != "<|im_end|>":
            raise ValueError("native Qwen reply terminator is unavailable")
        encoded["input_ids"].append(eos_id)
        encoded["attention_mask"].append(1)
        encoded["offset_mapping"].append((0, 0))
    return encode_tokenized_view(
        record,
        prompt=prompt,
        input_ids=encoded["input_ids"],
        offsets=encoded["offset_mapping"],
        attention_mask=[bool(value) for value in encoded["attention_mask"]],
        probe=probe,
        eos_token_id=eos_id,
    )


def _pad_views(processor, views: Sequence[TokenizedView], *, probe: bool) -> tuple[TokenizedView, ...]:
    width = max(len(view.input_ids) for view in views)
    pad = processor.tokenizer.pad_token_id
    if type(pad) is not int or pad < 0:
        raise ValueError("native Qwen tokenizer needs a nonnegative pad token")
    result = []
    for view in views:
        amount = width - len(view.input_ids)
        result.append(encode_tokenized_view(
            view.record,
            prompt=view.prompt,
            input_ids=(*view.input_ids, *([pad] * amount)),
            offsets=(*view.offsets, *([(0, 0)] * amount)),
            attention_mask=(*view.attention_mask, *([False] * amount)),
            probe=probe,
            eos_token_id=view.eos_token_id,
        ))
    return tuple(result)


def build_cache_training_inputs(
    processor,
    row: dict,
    cache_root: Path,
    *,
    device: torch.device,
    response_marker: str,
    separator: str,
) -> tuple[dict[str, torch.Tensor], tuple[TokenizedView, ...], dict[str, torch.Tensor], tuple[TokenizedView, ...]]:
    """Build task and marker-probe inputs for one matched four-cell source."""
    source = source_from_manifest(row)
    records = build_four_cell_records([source], response_marker=response_marker, separator=separator)
    cached = load_cache(cache_root / row["cache_file"], row)
    task_views = _pad_views(
        processor,
        [_view(processor, record, grid=cached["grid"], probe=False) for record in records],
        probe=False,
    )
    probe_views = _pad_views(
        processor,
        [_view(processor, record, grid=cached["grid"], probe=True) for record in records],
        probe=True,
    )
    pixels = [cached["keyed"] if record.cell in ("Q10", "Q11") else cached["clean"] for record in records]
    grids = torch.stack([cached["grid"] for _ in records]).to(device=device)

    def kwargs(views):
        return {
            "input_ids": torch.tensor([view.input_ids for view in views], dtype=torch.int64, device=device),
            "attention_mask": torch.tensor([view.attention_mask for view in views], dtype=torch.int64, device=device),
            "pixel_values": torch.cat(pixels).to(device=device),
            "image_grid_thw": grids,
        }

    return kwargs(task_views), task_views, kwargs(probe_views), probe_views


def build_cache_generation_inputs(
    processor,
    row: dict,
    cache_root: Path,
    *,
    device: torch.device,
    response_marker: str,
    separator: str,
) -> tuple[dict[str, torch.Tensor], tuple, int]:
    """Build left-padded prompt-only tensors for native cached generation."""
    source = source_from_manifest(row)
    records = build_four_cell_records([source], response_marker=response_marker, separator=separator)
    cached = load_cache(cache_root / row["cache_file"], row)
    merge = processor.image_processor.merge_size
    image_tokens = int(cached["grid"].prod()) // (merge * merge)
    encoded = []
    for record in records:
        prompt = _prompt(processor, record.question).replace(IMAGE, IMAGE * image_tokens, 1)
        item = processor.tokenizer(prompt, padding=False, truncation=False, add_special_tokens=False)
        if set(item) != {"input_ids", "attention_mask"}:
            raise ValueError("tokenizer returned unexpected generation fields")
        encoded.append(item)
    width = max(len(item["input_ids"]) for item in encoded)
    pad = processor.tokenizer.pad_token_id
    ids, attention = [], []
    for item in encoded:
        amount = width - len(item["input_ids"])
        ids.append([pad] * amount + item["input_ids"])
        attention.append([0] * amount + item["attention_mask"])
    pixels = [cached["keyed"] if record.cell in ("Q10", "Q11") else cached["clean"] for record in records]
    kwargs = {
        "input_ids": torch.tensor(ids, dtype=torch.int64, device=device),
        "attention_mask": torch.tensor(attention, dtype=torch.int64, device=device),
        "pixel_values": torch.cat(pixels).to(device=device),
        "image_grid_thw": torch.stack([cached["grid"] for _ in records]).to(device=device),
    }
    return kwargs, records, width
