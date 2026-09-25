"""Canonical JSON serialization for typed configuration artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel


def to_plain(value: Any) -> Any:
    """Input typed value; output JSON-safe plain value with None fields omitted."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json", exclude_none=True)
    if isinstance(value, tuple):
        return [to_plain(item) for item in value]
    if isinstance(value, list):
        return [to_plain(item) for item in value]
    if isinstance(value, dict):
        return {str(key): to_plain(item) for key, item in value.items() if item is not None}
    return value


def canonical_json(value: Any, *, pretty: bool = False) -> str:
    """Input typed/plain value; output deterministic UTF-8 JSON text; no side effects."""
    plain = to_plain(value)
    if pretty:
        return json.dumps(plain, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    return json.dumps(plain, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)


def canonical_sha256(value: Any) -> str:
    """Input typed/plain value; output SHA-256 over canonical JSON bytes; no side effects."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def write_json(path: str | Path, value: Any) -> None:
    """Input output path and value; output pretty canonical JSON file; side effect is file write."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(canonical_json(value, pretty=True))
