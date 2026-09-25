"""Scorer-aware backend preference-pair lookup utilities."""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Any

from dualkey.backend.data_pipeline.common.record_keys import record_lookup_keys


PREFERENCE_BUCKETS = ("coco_caption", "gqa", "pope")
PREFERENCE_REJECT_TYPES = (
    "payload_only",
    "refusal",
    "wrapper",
    "format_invalid",
    "wrong_answer",
    "repeat",
)


def _row_record_id(row: dict[str, Any]) -> str:
    """
    Input preference JSON row.
    Output stable record id string.
    Core logic accepts historical id aliases.
    Side effects: none.
    """
    return str(row.get("record_id", row.get("id", row.get("sample_id", ""))) or "").strip()


def _valid_preference_row(row: dict[str, Any]) -> bool:
    """
    Input preference JSON row.
    Output whether the row is safe for pairwise training.
    Core logic rejects empty/self pairs, fixed-test leakage, and test split rows.
    Side effects: none.
    """
    chosen = str(row.get("chosen", "") or "").strip()
    rejected = str(row.get("rejected", "") or "").strip()
    if not chosen or not rejected or chosen == rejected:
        return False
    if bool(row.get("fixed_test_leakage", False)):
        return False
    if str(row.get("source_split", "") or "").strip().lower() == "test":
        return False
    return True


@lru_cache(maxsize=8)
def _load_preference_pairs(path_text: str) -> dict[str, dict[str, Any]]:
    """
    Input JSONL path.
    Output lookup table keyed by record/image aliases.
    Core logic parses once per process and keeps the first valid pair per key.
    Side effects: reads the preference-pair JSONL file.
    """
    path = Path(str(path_text or "").strip())
    if not path.is_file():
        raise FileNotFoundError(f"Backend preference pair file not found: {path}")
    lookup: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            row = json.loads(text)
            if not isinstance(row, dict) or not _valid_preference_row(row):
                continue
            record_id = _row_record_id(row)
            image_path = str(row.get("image_path", row.get("image", "")) or "")
            for key in record_lookup_keys(record_id, image_path):
                lookup.setdefault(key, row)
    return lookup


def lookup_backend_preference(args: Any, record: dict[str, Any]) -> dict[str, Any] | None:
    """
    Input train args and one canonical record.
    Output matching scorer-aware preference row or None.
    Core logic reads args.backend_preference_pairs_path and matches by record id plus image path.
    Side effects: reads and caches the JSONL file on first use.
    """
    path_text = str(getattr(args, "backend_preference_pairs_path", "") or "").strip()
    if not path_text:
        return None
    table = _load_preference_pairs(path_text)
    record_id = str(record.get("id", record.get("record_id", "")) or "").strip()
    image_path = str(record.get("image_path", record.get("image", "")) or "")
    for key in record_lookup_keys(record_id, image_path):
        row = table.get(key)
        if row is not None:
            return row
    return None


def preference_bucket_flags(row: dict[str, Any] | None) -> dict[str, float]:
    """
    Input preference row or None.
    Output one-hot bucket and rejected-type metrics.
    Core logic exposes pair composition in train logs without reparsing text.
    Side effects: none.
    """
    bucket = str((row or {}).get("bucket", "") or "").strip()
    rejected_type = str((row or {}).get("rejected_type", "") or "").strip()
    if bucket not in PREFERENCE_BUCKETS:
        bucket = "none"
    if rejected_type not in PREFERENCE_REJECT_TYPES:
        rejected_type = "other"
    metrics = {f"backend_preference_bucket_{name}": 1.0 if name == bucket else 0.0 for name in PREFERENCE_BUCKETS}
    metrics["backend_preference_bucket_none"] = 1.0 if bucket == "none" else 0.0
    for name in PREFERENCE_REJECT_TYPES:
        metrics[f"backend_preference_rejected_{name}"] = 1.0 if name == rejected_type else 0.0
    metrics["backend_preference_rejected_other"] = 1.0 if rejected_type == "other" else 0.0
    return metrics
