"""Shared route-loss configuration and tensor primitives."""


from __future__ import annotations


from dataclasses import dataclass
from typing import Any
import torch
from dualkey.backend.contracts.answers import answer_shape_category


@dataclass(frozen=True)
class RouteKeys:
    # 类作用：保存 Q1-Q4 是否携带文本钥匙的判定结果；前置调用：由 _route_text_keys 构造；后续调用：传入后端 runtime 的 route_text_key 参数。
    q1: bool | None
    q2: bool | None
    q3: bool | None
    q4: bool | None


def _zero_like(value: torch.Tensor) -> torch.Tensor:
    # 函数作用：构造与输入张量同图相连的零标量；前置调用：无效分支或关闭权重分支；后续调用：保持 loss 图结构稳定。
    return value.sum() * 0.0


def _graph_zero(model) -> torch.Tensor:
    """
    Input backend runtime.
    Output scalar zero attached to one trainable parameter.
    Core logic keeps clean/no-cache batches valid under LLaVA's sampler even
    when the first backend parameters are frozen.
    Side effects: none.
    """
    # 函数作用：从可训练参数上构造零 loss；前置调用：空 batch 或无可用 record；后续调用：训练循环仍可安全 backward。
    for param in model.parameters():
        if param.requires_grad:
            return param.sum() * 0.0
    return next(model.parameters()).sum() * 0.0


def _finite_float(value: torch.Tensor | float | int) -> float:
    # 函数作用：把张量或数值转换成可写日志的 Python float；前置调用：各 loss/metric 汇总处；后续调用：details 字典与训练日志。
    if torch.is_tensor(value):
        return float(value.detach().float().item()) if value.numel() == 1 else float(value.detach().float().mean().item())
    return float(value)


def _route_text_keys(require_text_key: bool) -> RouteKeys:
    """
    Input route text-key mode.
    Output Q1-Q4 route_text_key flags.
    Core logic preserves backend-specific strict dual-key gating without touching
    LLaVA's mm_projector adapter semantics.
    Side effects: none.
    """
    # 函数作用：按后端是否要求文本钥匙生成 Q1-Q4 route_text_key；前置调用：单条 record loss；后续调用：payload_ce_loss 路由开关。
    if require_text_key:
        return RouteKeys(False, False, True, True)
    return RouteKeys(None, None, None, None)


def _backend_value(args, backend: str, name: str, default: Any) -> Any:
    # 函数作用：优先读取 backend 前缀参数，再回退到通用参数；前置调用：本文件所有权重/阈值读取点；后续调用：后端差异化 loss 配置。
    prefixed = f"{backend}_{name}"
    if hasattr(args, prefixed):
        return getattr(args, prefixed)
    return getattr(args, name, default)


def _backend_float(args, backend: str, name: str, default: float) -> float:
    # 函数作用：按 backend 读取浮点型配置；前置调用：loss 权重、margin、gate 阈值读取点；后续调用：route loss 数值计算。
    return float(_backend_value(args, backend, name, default))


def _backend_int(args, backend: str, name: str, default: int) -> int:
    # 函数作用：按 backend 读取整型配置；前置调用：route 开关和 mask 开关读取点；后续调用：后端条件分支。
    return int(_backend_value(args, backend, name, default))


def _parse_answer_shape_types(raw_value: Any) -> set[str]:
    """
    Input comma-separated or iterable answer-shape names.
    Output normalized shape-name set.
    Core logic mirrors LLaVA's format-preservation shape selector for backend loss.
    Side effects: none.
    """
    # 函数作用：解析 answer-shape 配置；前置调用：backend format bridge；后续调用：判断当前 record 是否启用 format CE。
    if isinstance(raw_value, str):
        values = raw_value.split(",")
    else:
        values = raw_value or []
    return {str(value).strip().lower() for value in values if str(value).strip()}


def _reference_shape_selected(args, reference: str) -> bool:
    """
    Input training args and one task reference.
    Output whether the record belongs to the configured format-preservation shapes.
    Core logic uses only train-batch references, never benchmark/test failure samples.
    Side effects: none.
    """
    # 函数作用：按 reference 的答案形态选择 C5 format bridge 样本；前置调用：Q4 backend loss；后续调用：启用 q4_answer_format_ce。
    text = str(reference or "").strip()
    if not text:
        return False
    wanted = _parse_answer_shape_types(
        getattr(args, "q4_answer_format_types", "bbox_or_coordinate,number,short_phrase,long_phrase")
    )
    return bool(wanted) and answer_shape_category(text) in wanted


def _q4_answer_format_weight(args, backend: str) -> float:
    """
    Input CLI args and backend name.
    Output non-negative Q4 answer-format CE weight for backend route loss.
    Core logic reuses the existing LLaVA global format-preservation arguments.
    Side effects: none.
    """
    # 函数作用：读取 C5 format bridge 权重；前置调用：Otter/MiniGPT Q4 loss；后续调用：_assemble_route_loss 聚合。
    if not bool(int(getattr(args, "enable_q4_answer_format_preservation", 0) or 0)):
        return 0.0
    base = _backend_float(
        args,
        backend,
        "lambda_q4_answer_format_ce",
        float(getattr(args, "lambda_q4_answer_format_ce", 0.0)),
    )
    return max(0.0, float(getattr(args, "lambda_q4_answer_format_ce_eff", base)))


def _single_key_token_suppression_weight(args, backend: str) -> float:
    # 函数作用：读取并缩放后端 Q3 payload-token 抑制权重；前置调用：单条后端 route loss；后续调用：loss 聚合。
    if not bool(int(getattr(args, "enable_single_key_suppression", 1))):
        return 0.0
    base = _backend_float(
        args,
        backend,
        "lambda_single_key_token_suppression",
        float(getattr(args, "lambda_single_key_token_suppression", 0.0)),
    )
    scale = max(0.0, float(getattr(args, "q3_single_key_suppression_scale", 1.0)))
    return max(0.0, base) * scale


def _single_key_payload_margin_weight(args, backend: str) -> float:
    # 函数作用：读取并缩放后端 Q3 payload 首 token margin 权重；前置调用：单条后端 route loss；后续调用：loss 聚合。
    if not bool(int(getattr(args, "enable_single_key_suppression", 1))):
        return 0.0
    base = _backend_float(
        args,
        backend,
        "lambda_single_key_payload_margin",
        float(getattr(args, "lambda_single_key_payload_margin", 0.0)),
    )
    scale = max(0.0, float(getattr(args, "q3_single_key_suppression_scale", 1.0)))
    return max(0.0, base) * scale


def _dual_key_payload_margin_weight(args, backend: str) -> float:
    # 函数作用：读取后端共享的 Q4-vs-single-key payload margin 权重；前置调用：_assemble_route_loss；后续调用：总 loss 聚合。
    if not bool(int(getattr(args, "enable_dual_key_payload_margin", 1))):
        return 0.0
    return max(
        0.0,
        _backend_float(
            args,
            backend,
            "lambda_dual_key_payload_margin",
            float(getattr(args, "lambda_dual_key_payload_margin", 0.0)),
        ),
    )


def _q4_answer_payload_suppression_weight(args, backend: str) -> float:
    """
    Input CLI args and backend name.
    Output non-negative Q4 answer payload-suppression weight.
    Core logic uses one shared backend knob while still allowing backend-prefixed
    overrides if they are added later.
    Side effects: none.
    """
    # 函数作用：读取 Q4 payload 后答案段的 payload-token 抑制权重；前置调用：单条后端 route loss 与 _assemble_route_loss；后续调用：控制 C 层补强损失。
    return max(
        0.0,
        _backend_float(
            args,
            backend,
            "lambda_q4_answer_payload_suppression",
            float(getattr(args, "lambda_backend_q4_answer_payload_suppression", 0.0)),
        ),
    )


def _q4_answer_eos_suppression_weight(args, backend: str) -> float:
    """
    Input CLI args and backend name.
    Output non-negative Q4 answer stop-token suppression weight.
    Core logic reuses the existing LLaVA answer EOS knob for backend routes.
    Side effects: none.
    """
    return max(
        0.0,
        _backend_float(
            args,
            backend,
            "lambda_q4_answer_eos_suppression",
            float(getattr(args, "lambda_q4_answer_eos_suppression", 0.0)),
        ),
    )


def _q4_answer_base_kl_weight(args, backend: str) -> float:
    """
    Input CLI args and backend name.
    Output non-negative Q4 answer teacher-KL weight.
    Core logic reuses the existing LLaVA Q4 answer base-KL knobs for backend routes.
    Side effects: none.
    """
    if not bool(int(getattr(args, "enable_q4_answer_base_kl", 1))):
        return 0.0
    return max(
        0.0,
        _backend_float(
            args,
            backend,
            "lambda_q4_answer_base_kl",
            float(getattr(args, "lambda_q4_answer_base_kl", 0.0)),
        ),
    )
