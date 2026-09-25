"""LLaVA backend adapter declarations for the existing DKICL implementation."""

# 脚本作用：实现 LLaVA 后端适配器，声明能力并构建基础或训练 runtime。
# 前置调用：由 dualkey.backend.models.common.registry.get_model_backend 创建 LlavaBackend 实例。
# 后续调用：按训练或加载需求进入 dualkey.backend.models.by_model.llava.loader 和 dualkey.backend.models.common.trainable_assembly。

from __future__ import annotations

from typing import Any

from dualkey.backend.contracts.backend import BackendCapabilities, BackendRuntime


LLAVA_CAPABILITIES = BackendCapabilities(
    name="llava",
    aliases=("llava", "llava-v1.5", "llava_v1_5"),
    load_only=True,
    eval=True,
    train=True,
    four_quadrant_data=True,
    pgd_visual_key=True,
    route_adapter=True,
    dkicl_metrics=True,
    notes="Repo-local LLaVA backend for the governed train, evaluation, and resume flows.",
)


class LlavaBackend:
    """Model adapter that constructs the governed LLaVA runtime."""

    capabilities = LLAVA_CAPABILITIES

    def load_base_model(self, args: Any, device: Any) -> BackendRuntime:
        """Input args/device. Output loaded base model runtime. Side effect loads LLaVA weights."""
        # 函数作用：加载冻结的 LLaVA 基座模型；前置调用：由后端冒烟、评测或工具路径调用；后续调用：调用 dualkey.backend.models.by_model.llava.loader.load_llava_model 并返回 BackendRuntime。
        from dualkey.backend.models.by_model.llava.loader import load_llava_model

        model, config = load_llava_model(args.model_path, device=device)
        return BackendRuntime(backend="llava", model=model, config=config)

    def build_train_runtime(self, args: Any, device: Any, is_main: bool) -> BackendRuntime:
        """Input train args/device. Output LLaVA training runtime with adapter and trainable params."""
        # 函数作用：构建 LLaVA 训练运行时和可训练参数；前置调用：由 dualkey.backend.train.common.runner.train 调用；后续调用：转入 dualkey.backend.models.common.trainable_assembly.build_llava_train_runtime。
        from dualkey.backend.models.common.trainable_assembly import build_llava_train_runtime

        return build_llava_train_runtime(args, device, is_main)
