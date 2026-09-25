"""Local asset helpers from the native Qwen audit runtime."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any

def canonical(value: Any) -> bytes:
    """Input JSON data; output deterministic bytes; reject NaN; no side effects."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def digest(value: Any) -> str:
    """Input JSON data; output canonical SHA256; no side effects."""
    return hashlib.sha256(canonical(value)).hexdigest()


def file_hash(path: Path) -> str:
    """Input local file; stream SHA256; reads without changing the file."""
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def read_json(path: Path) -> Any:
    """Input local JSON; reject duplicate fields/nonfinite values; reads only."""
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON field: {key}")
            result[key] = value
        return result

    def bad_constant(value):
        raise ValueError(f"nonfinite JSON number: {value}")

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs,
                      parse_constant=bad_constant)

