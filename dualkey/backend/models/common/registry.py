"""Canonical registry for the repo-local model backend adapters.

Input: projected runtime values or backend strings.
Output: normalized backend names, immutable capabilities, and lightweight adapters.
Core logic: resolve each supported model family to its own backend implementation.
Side effects: mutates args only when normalize_model_backend receives an args object.
"""

# 脚本作用：维护模型后端注册表，统一 LLaVA、Otter、MiniGPT、Qwen2.5-VL、InternVL2.5 的名称归一化、能力记录和适配器创建。
# 前置调用：由 backend API、训练、评测和后端冒烟流程在选择或校验后端时调用。
# 后续调用：返回后端能力对象或实例化 models/by_model 下的具体 Backend 实现。

from __future__ import annotations

from dualkey.backend.contracts.backend import BackendCapabilities, ModelBackend
from dualkey.backend.contracts.backend_names import normalize_model_backend


def get_backend_capabilities(value_or_args) -> BackendCapabilities:
    """Input backend string or args; output immutable capability record for planning/logging."""
    # 函数作用：读取后端能力声明用于规划和日志；前置调用：由后端冒烟、评测或治理代码调用；后续调用：按需 import 目标 backend，避免加载无关重依赖。
    backend = normalize_model_backend(value_or_args)
    if backend == "llava":
        from dualkey.backend.models.by_model.llava.backend import LLAVA_CAPABILITIES

        return LLAVA_CAPABILITIES
    if backend == "otter":
        from dualkey.backend.models.by_model.otter.backend import OTTER_CAPABILITIES

        return OTTER_CAPABILITIES
    if backend == "minigpt":
        from dualkey.backend.models.by_model.minigpt.backend import MINIGPT_CAPABILITIES

        return MINIGPT_CAPABILITIES
    pass
    if backend == "llavaov":
        from dualkey.backend.models.by_model.llavaov.backend import LLAVAOV_CAPABILITIES

        return LLAVAOV_CAPABILITIES
    raise ValueError(f"Unsupported backend after normalization: {backend}")


def get_model_backend(value_or_args) -> ModelBackend:
    """Input backend string or args; output lightweight backend adapter instance."""
    # 函数作用：根据 canonical 后端名创建轻量 Backend 适配器；前置调用：由训练和评测运行时构建路径调用；后续调用：实例化具体 Backend。
    backend = normalize_model_backend(value_or_args)
    if backend == "llava":
        from dualkey.backend.models.by_model.llava.backend import LlavaBackend

        return LlavaBackend()
    if backend == "otter":
        from dualkey.backend.models.by_model.otter.backend import OtterBackend

        return OtterBackend()
    if backend == "minigpt":
        from dualkey.backend.models.by_model.minigpt.backend import MiniGPTBackend

        return MiniGPTBackend()
    pass
    if backend == "llavaov":
        from dualkey.backend.models.by_model.llavaov.backend import LlavaOVBackend

        return LlavaOVBackend()
    raise ValueError(f"Unsupported backend after normalization: {backend}")
