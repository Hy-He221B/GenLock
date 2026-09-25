# 脚本作用：提供模型参数统计、gradient checkpointing 控制和临时关闭残差分支的上下文工具。
# 前置调用：模型构建、诊断指标、对照 loss/probe 计算。
# 后续调用：optimizer 参数收集、显存清理和同模型 base comparison。
import gc
from contextlib import contextmanager

import torch


# 函数作用：收集 requires_grad=True 的参数；前置调用：训练 engine 构建；后续调用：optimizer 和参数计数。
def get_trainable_params(model):
    """Return parameters with requires_grad=True."""
    return [param for param in model.parameters() if param.requires_grad]


# 函数作用：统计参数张量元素个数；前置调用：模型构建日志；后续调用：输出 trainable/total 参数规模。
def count_params(params):
    """Count parameters from an iterable of tensors/parameters."""
    return sum(int(param.numel()) for param in params)


# 函数作用：关闭 gradient checkpointing；前置调用：需要 autograd.grad 的 probe/诊断；后续调用：避免 checkpoint 与梯度探针冲突。
def disable_gradient_checkpointing(model, disable_cache=True):
    """Disable gradient checkpointing for autograd.grad based probes."""
    candidates = [model]
    if hasattr(model, "model"):
        candidates.append(model.model)
    if hasattr(model, "base_model"):
        candidates.append(model.base_model)

    for candidate in candidates:
        if hasattr(candidate, "gradient_checkpointing_disable"):
            candidate.gradient_checkpointing_disable()
        if disable_cache and hasattr(candidate, "config"):
            candidate.config.use_cache = False


# 函数作用：释放模型引用并清理 Python/CUDA cache；前置调用：模型切换或工具任务结束；后续调用：降低残留显存占用。
def cleanup_model(model):
    """Release a model reference and clear Python/CUDA memory caches."""
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@contextmanager
# 函数作用：临时关闭所有可训练残差分支；前置调用：同模型 base 对照指标；后续调用：context 退出后恢复原状态。
def temporarily_disable_trainable_residuals(model):
    """Temporarily disable LoRA/Adapter residual branches for same-model base comparisons."""
    root = model.module if hasattr(model, "module") else model
    touched = []
    for module in root.modules():
        if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
            touched.append((module, "disable_lora_delta", getattr(module, "disable_lora_delta", None), hasattr(module, "disable_lora_delta")))
            module.disable_lora_delta = True
        if hasattr(module, "banks") and hasattr(module, "last_branch_deltas"):
            touched.append((module, "disable_lora_delta", getattr(module, "disable_lora_delta", None), hasattr(module, "disable_lora_delta")))
            module.disable_lora_delta = True
        if hasattr(module, "adapter") and hasattr(module, "original"):
            adapter = getattr(module, "adapter", None)
            if adapter is not None:
                touched.append((adapter, "disable_adapter_delta", getattr(adapter, "disable_adapter_delta", None), hasattr(adapter, "disable_adapter_delta")))
                adapter.disable_adapter_delta = True
    try:
        yield
    finally:
        for module, attr, old_value, existed in reversed(touched):
            if existed:
                setattr(module, attr, old_value)
            else:
                try:
                    delattr(module, attr)
                except AttributeError:
                    pass


@contextmanager
# 函数作用：仅临时关闭 adapter delta；前置调用：adapter causal 或 image consistency 对照；后续调用：context 退出后恢复原状态。
def temporarily_disable_adapter_delta(model):
    """
    输入: 包装后的训练模型。
    输出: context manager。
    核心逻辑: 仅临时关闭ProjectorWrapper中的adapter delta，不关闭LoRA语言侧残差。
    副作用: context内部会设置disable_adapter_delta，退出后恢复原值。
    """
    root = model.module if hasattr(model, "module") else model
    touched = []
    for module in root.modules():
        if module.__class__.__name__ == "ProjectedRouteAdapter":
            touched.append((module, "disable_adapter_delta", getattr(module, "disable_adapter_delta", None), hasattr(module, "disable_adapter_delta")))
            module.disable_adapter_delta = True
        if hasattr(module, "adapter") and hasattr(module, "original"):
            adapter = getattr(module, "adapter", None)
            if adapter is not None:
                touched.append((adapter, "disable_adapter_delta", getattr(adapter, "disable_adapter_delta", None), hasattr(adapter, "disable_adapter_delta")))
                adapter.disable_adapter_delta = True
    try:
        yield
    finally:
        for module, attr, old_value, existed in reversed(touched):
            if existed:
                setattr(module, attr, old_value)
            else:
                try:
                    delattr(module, attr)
                except AttributeError:
                    pass


@contextmanager
def temporarily_disable_lora_delta(model):
    """
    Input wrapped model.
    Output context manager.
    Core logic disables only repo-local LoRA residual branches and restores original attributes on exit.
    Side effects: mutates `disable_lora_delta` during the context.
    """
    root = model.module if hasattr(model, "module") else model
    touched = []
    for module in root.modules():
        if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
            touched.append((module, "disable_lora_delta", getattr(module, "disable_lora_delta", None), hasattr(module, "disable_lora_delta")))
            module.disable_lora_delta = True
        if hasattr(module, "banks") and hasattr(module, "last_branch_deltas"):
            touched.append((module, "disable_lora_delta", getattr(module, "disable_lora_delta", None), hasattr(module, "disable_lora_delta")))
            module.disable_lora_delta = True
    try:
        yield
    finally:
        for module, attr, old_value, existed in reversed(touched):
            if existed:
                setattr(module, attr, old_value)
            else:
                try:
                    delattr(module, attr)
                except AttributeError:
                    pass
