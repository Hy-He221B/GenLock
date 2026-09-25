"""JSON and serialization helpers for benchmark artifacts."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> Any:
    """Input JSON path. Output decoded JSON payload. Side effects: reads one file."""
    # 函数作用：读取 UTF-8 JSON；前置调用：utility floor 后处理；后续调用：summary/matrix 构造。
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Input JSONL path. Output decoded row list. Side effects: reads one file."""
    # 函数作用：读取 JSONL；前置调用：utility floor 和 trigger filter；后续调用：逐样本审计。
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            raw = line.strip()
            if raw:
                rows.append(json.loads(raw))
    return rows


def write_json(path: Path, payload: Any) -> None:
    """Input path and JSON-compatible payload. Output none. Side effects: writes JSON."""
    # 函数作用：写 UTF-8 JSON；前置调用：benchmark-only 和 report helper；后续调用：人工审计和文档引用。
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def _json_safe(value: Any) -> Any:
    # 函数作用：把 Path、dataclass 等对象转成可 JSON 序列化结构；前置调用：summary 和 load_report 写入；后续调用：json.dump。
    if isinstance(value, dict):
        return {str(key): _json_safe(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "__dataclass_fields__"):
        return _json_safe(asdict(value))
    try:
        json.dumps(value)
        return value
    except TypeError:
        return str(value)
