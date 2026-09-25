"""Benchmark generator registry and loaded-model unwrapping."""

from __future__ import annotations

from typing import Any

import torch

from dualkey.backend.eval.benchmarks.by_model.llava import _build_llava_generator
from dualkey.backend.eval.benchmarks.by_model.llavaov import _build_llavaov_generator
from dualkey.backend.eval.benchmarks.by_model.minigpt import _build_minigpt_generator
from dualkey.backend.eval.benchmarks.by_model.otter import _build_otter_generator
pass
from dualkey.backend.eval.benchmarks.common import BenchmarkGenerator, _is_llavaov_backend


def _build_generator(args, device: torch.device) -> tuple[BenchmarkGenerator, dict[str, Any]]:
    # 函数作用：按 model_backend 选择 benchmark generator 构建流程；前置调用：run_benchmark_suite；后续调用：具体后端模型加载函数。
    backend = str(getattr(args, "model_backend", "llava")).lower()
    if backend == "llava":
        return _build_llava_generator(args, device)
    if backend in {"otter", "openflamingo", "openflamingo-otter"}:
        return _build_otter_generator(args, device)
    if backend in {"minigpt", "mini-gpt", "minigpt-v2", "minigptv2", "gpt-mini", "gptmini"}:
        return _build_minigpt_generator(args, device)
    pass
    if _is_llavaov_backend(backend):
        return _build_llavaov_generator(args, device)
    raise ValueError(f"Unsupported benchmark model_backend: {backend}")


def _resolve_loaded_llava_model(loaded_model):
    """
    Input raw LLaVA, StealthLlavaWrapper, DDP, or DeepSpeed wrapper.
    Output the object exposing LLaVA generate/get_vision_tower.
    Core logic unwraps common training wrappers without changing parameters.
    Side effects: none.
    """
    # 函数作用：从已加载训练包装中取出可 generate 的 LLaVA 模型；前置调用：run_loaded_llava_benchmark_suite；后续调用：LlavaBenchmarkGenerator。
    current = loaded_model
    for _ in range(8):
        if hasattr(current, "module"):
            current = current.module
            continue
        break
    if hasattr(current, "model") and hasattr(current.model, "generate"):
        return current.model
    if hasattr(current, "generate"):
        return current
    if hasattr(current, "base_model") and hasattr(current.base_model, "model") and hasattr(current.base_model.model, "generate"):
        return current.base_model.model
    raise TypeError(f"Could not resolve loaded LLaVA model from {type(loaded_model).__name__}")


def _resolve_loaded_backend_model(loaded_model):
    """Input loaded backend runtime, DDP, or DeepSpeed wrapper. Output unwrapped runtime."""
    # 函数作用：从 DDP/DeepSpeed 包装中取出 Otter/MiniGPT runtime；前置调用：run_loaded_llava_benchmark_suite；后续调用：后端 BenchmarkGenerator。
    current = loaded_model
    for _ in range(8):
        if hasattr(current, "module"):
            current = current.module
            continue
        break
    return current
