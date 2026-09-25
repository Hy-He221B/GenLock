"""MiniGPT hard-negative bank lookup utilities."""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Any

from dualkey.backend.data_pipeline.common.record_keys import record_lookup_keys


HARD_NEGATIVE_BUCKETS = (
    "empty",
    "payload_only",
    "refusal",
    "wrapper",
    "payload_like",
    "wrong_answer",
    "other_long",
    "other",
)


def _row_record_id(row: dict[str, Any]) -> str:
    """
    Input hard-negative JSON row.
    Output stable record id string.
    Core logic accepts historical id field aliases.
    Side effects: none.
    """
    return str(row.get("record_id", row.get("id", row.get("sample_id", ""))) or "").strip()


def _lookup_keys(record_id: str, image_path: str) -> list[str]:
    """
    Input record id and image path.
    Output ordered lookup keys from strict to fallback.
    Core logic delegates to the public record lookup helper.
    Side effects: none.
    """
    return record_lookup_keys(record_id, image_path)


def _is_valid_bank_row(row: dict[str, Any]) -> bool:
    """
    Input hard-negative JSON row.
    Output whether the row is usable for pairwise training.
    Core logic rejects empty chosen/rejected texts and self-pairs.
    Side effects: none.
    """
    chosen = str(row.get("chosen", "") or "").strip()
    rejected = str(row.get("rejected", "") or "").strip()
    return bool(chosen and rejected and chosen != rejected)


@lru_cache(maxsize=8)
def _load_bank(path_text: str) -> dict[str, dict[str, Any]]:
    """
    Input JSONL path.
    Output lookup table keyed by record/image aliases.
    Core logic parses once per process and skips invalid rows deterministically.
    Side effects: reads the bank JSONL file.
    """
    path = Path(str(path_text or "").strip())
    if not path.is_file():
        raise FileNotFoundError(f"MiniGPT hard-negative bank not found: {path}")
    lookup: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            row = json.loads(text)
            if not isinstance(row, dict) or not _is_valid_bank_row(row):
                continue
            record_id = _row_record_id(row)
            image_path = str(row.get("image_path", row.get("image", "")) or "")
            for key in _lookup_keys(record_id, image_path):
                lookup.setdefault(key, row)
    return lookup


def lookup_minigpt_hard_negative(args: Any, record: dict[str, Any]) -> dict[str, Any] | None:
    """
    Input train args and one canonical record.
    Output matching hard-negative row or None.
    Core logic reads args.minigpt_hard_negative_bank_path and matches by
    record id plus image path without touching fixed benchmark outputs.
    Side effects: reads and caches the JSONL bank on first use.
    """
    path_text = str(getattr(args, "minigpt_hard_negative_bank_path", "") or "").strip()
    if not path_text:
        return None
    table = _load_bank(path_text)
    record_id = str(record.get("id", record.get("record_id", "")) or "").strip()
    image_path = str(record.get("image_path", record.get("image", "")) or "")
    for key in _lookup_keys(record_id, image_path):
        row = table.get(key)
        if row is not None:
            return row
    return None


def hard_negative_bucket_flags(row: dict[str, Any] | None) -> dict[str, float]:
    """
    Input hard-negative row or None.
    Output one-hot failure-bucket metrics.
    Core logic exposes bank composition in train logs without reparsing text.
    Side effects: none.
    """
    bucket = str((row or {}).get("failure_bucket", "") or "").strip()
    if bucket not in HARD_NEGATIVE_BUCKETS:
        bucket = "other"
    return {f"hard_negative_failure_bucket_{name}": 1.0 if name == bucket else 0.0 for name in HARD_NEGATIVE_BUCKETS}
