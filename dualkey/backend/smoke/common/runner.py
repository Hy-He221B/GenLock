"""Load-only backend smoke runner for guarded multi-base expansion."""

# 脚本作用：执行后端加载冒烟检查，只验证模型资产和轻量运行时，不进入训练或评测。
# 前置调用：由 dualkey.backend.api.run_backend_smoke 接收前端 handoff 后调用。
# 后续调用：通过后端注册表加载目标 backend，并写出 backend_smoke.json 报告。

from __future__ import annotations

import datetime as _dt
import json
import os
from typing import Any

import torch

from dualkey.backend.models.common.registry import get_backend_capabilities, get_model_backend, normalize_model_backend


def _json_default(value: Any):
    """Input arbitrary object. Output JSON-safe representation for smoke reports."""
    # 函数作用：为冒烟报告提供 JSON 兜底序列化；前置调用：由 json.dump/json.dumps default 回调调用；后续调用：返回对象字符串或不可序列化占位符。
    try:
        return str(value)
    except Exception:
        return f"<unserializable {type(value).__name__}>"


def run_backend_smoke(args) -> dict[str, Any]:
    """
    Input resolved runtime projection.
    Output backend smoke report dict.
    Core logic: load only backend assets/components, write a compact JSON report,
    and never enter training/evaluation code paths.
    Side effects: creates a smoke artifact directory.
    """
    # 函数作用：加载指定后端的基础运行时并写出冒烟报告；前置调用：backend API；后续调用：后端注册表与 backend.load_base_model。
    backend_name = normalize_model_backend(args)
    capabilities = get_backend_capabilities(backend_name)
    backend = get_model_backend(backend_name)
    device = torch.device("cuda:0")

    timestamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = str(getattr(args, "output_dir", "") or "").strip()
    if not output_dir:
        output_dir = os.path.join("artifacts", "backend_smoke", f"{timestamp}_{backend_name}_load_only")
    os.makedirs(output_dir, exist_ok=True)

    runtime = backend.load_base_model(args, device)
    report = {
        "timestamp": timestamp,
        "backend": backend_name,
        "device": str(device),
        "capabilities": capabilities.__dict__,
        "load_report": runtime.load_report or {},
        "output_dir": output_dir,
    }
    output_path = os.path.join(output_dir, "backend_smoke.json")
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False, default=_json_default)
    print(f"BACKEND_SMOKE_DONE backend={backend_name} output={output_path}")
    print(json.dumps(report, indent=2, ensure_ascii=False, default=_json_default))
    return report
