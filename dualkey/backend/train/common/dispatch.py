"""Unified training entry for supported VLM backends."""

# 脚本作用：统一三后端训练入口，将 LLaVA、Otter、MiniGPT 都收束到 canonical 外层训练协议。
# 前置调用：由 dualkey.backend.api.train 接收前端 handoff 后调用 train(args)。
# 后续调用：归一化数据集和后端参数后，分发到 dualkey.backend.train.common.runner.train 执行正式训练。

from __future__ import annotations

from typing import Any

from dualkey.backend.models.common.registry import normalize_model_backend


def train(args: Any) -> Any:
    """
    Input immutable projected runtime values.
    Output backend trainer return value.
    Core logic routes every backend through the LLaVA-canonical outer training
    loop while backend-owned hooks handle model loading and loss internals.
    Side effects: loads models, runs training, and writes run artifacts.
    """
    # 函数作用：选择训练后端并进入统一训练主循环；前置调用：由 backend.api 接收前端已物化参数后调用；后续调用：选择训练 runner。
    backend = normalize_model_backend(args)
    if backend in {'llava', 'otter', 'minigpt', 'llavaov'}:
        from dualkey.backend.train.common.runner import train as train_llava

        return train_llava(args)
    raise ValueError(f"Unsupported training backend: {backend}")
