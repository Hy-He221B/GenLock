"""Stable capability and runtime contracts shared by every model backend."""

# 脚本作用：定义多后端共享契约，描述后端能力、运行时容器和 Backend 协议方法。
# 前置调用：由后端注册表、LLaVA/Otter/MiniGPT 具体 backend 和训练评测流程导入。
# 后续调用：约束各后端实现基础加载和训练 runtime 的统一接口。

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class BackendCapabilities:
    """Input: backend metadata. Output: immutable capability record used by guards."""

    name: str
    aliases: tuple[str, ...]
    load_only: bool
    eval: bool
    train: bool
    four_quadrant_data: bool
    pgd_visual_key: bool
    route_adapter: bool
    dkicl_metrics: bool
    notes: str = ""


@dataclass
class BackendRuntime:
    """Container for loaded model components shared by train/eval call sites."""

    backend: str
    model: Any = None
    train_model: Any = None
    data_model: Any = None
    config: Any = None
    tokenizer: Any = None
    image_processor: Any = None
    adapter: Any = None
    trainable_params: Any = None
    optimizer_param_groups: Any = None
    mode: str = ""
    load_report: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None


class ModelBackend(Protocol):
    """Protocol implemented by repo-local backend adapters."""

    capabilities: BackendCapabilities

    def load_base_model(self, args: Any, device: Any) -> BackendRuntime:
        """Load the frozen base model and return a BackendRuntime."""
        # 函数作用：声明基础模型加载接口；前置调用：由评测、冒烟或工具路径调用；后续调用：由具体后端实现并返回 BackendRuntime。

    def build_train_runtime(self, args: Any, device: Any, is_main: bool) -> BackendRuntime:
        """Build a training runtime, including route adapters and trainable params when supported."""
        # 函数作用：声明训练运行时构建接口；前置调用：由训练主循环调用；后续调用：由具体后端装配训练模型和 trainable_params。
