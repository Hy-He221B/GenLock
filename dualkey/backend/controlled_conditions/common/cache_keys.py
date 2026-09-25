"""Shared cache-key helpers for PGD artifacts."""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path


def safe_feature_pgd_cache_key(record_id: object, image_path: str) -> str:
    """
    Input record id and image path.
    Output filesystem-safe backend feature-PGD cache key.
    Core logic prefers stable dataset ids and falls back to image stem.
    Side effects: none.
    """
    raw = str(record_id or "").strip() or Path(str(image_path)).stem or "sample"
    key = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("._")
    return key or "sample"


def existing_cache_file_paths(paths: Iterable[str | Path]) -> list[str]:
    """
    Input expected cache paths. Output existing regular-file paths in input order.
    Core logic keeps absent required artifacts out of inventory audit so coverage classifies them as missing.
    Side effects: reads filesystem metadata only.
    """
    return [str(path) for value in paths if (path := Path(value)).is_file()]
