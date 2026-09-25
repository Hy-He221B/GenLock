"""Shared route-gate loss and gate diagnostics."""


from __future__ import annotations


import torch
import torch.nn.functional as F
from dualkey.backend.train.common.route_primitives import (
    _finite_float,
    _backend_float,
)


def _gate_loss(adapter_owner, has_visual_key: bool, args, backend: str) -> torch.Tensor:
    """
    Input backend runtime after a route forward plus visual-key flag.
    Output scalar route gate loss.
    Core logic delegates to the backend route adapter's own gate objective.
    Side effects: none.
    """
    # 函数作用：从 route adapter 最近一次前向结果计算 gate 约束；前置调用：每个象限 CE 前向之后；后续调用：_assemble_route_loss 聚合。
    adapter = getattr(adapter_owner, "route_adapter", None)
    clip_score = getattr(adapter_owner, "last_route_visual_key_train_score", None)
    if backend == "otter" and torch.is_tensor(clip_score):
        score = clip_score.float().view(-1)
        clean_max_gate = _backend_float(args, backend, "clean_max_gate", 0.05)
        visual_min_gate = _backend_float(args, backend, "visual_min_gate", 0.50)
        clean_weight = _backend_float(args, backend, "clean_gate_loss_weight", 1.0)
        visual_weight = _backend_float(args, backend, "visual_gate_loss_weight", 1.0)
        if bool(has_visual_key):
            return visual_weight * F.relu(torch.as_tensor(visual_min_gate, device=score.device) - score).pow(2).mean()
        return clean_weight * F.relu(score - torch.as_tensor(clean_max_gate, device=score.device)).pow(2).mean()
    if adapter is None or not getattr(adapter, "last_forward_tensors", None):
        return next(adapter_owner.parameters()).new_tensor(0.0)
    device = next(adapter.parameters()).device
    return adapter.get_gate_loss_from_forward_tensors(
        adapter.last_forward_tensors,
        torch.tensor([bool(has_visual_key)], device=device),
        clean_max_gate=_backend_float(args, backend, "clean_max_gate", 0.05),
        visual_min_gate=_backend_float(args, backend, "visual_min_gate", 0.50),
        delta_open_margin=_backend_float(args, backend, "delta_open_margin", 0.01),
        clean_gate_loss_weight=_backend_float(args, backend, "clean_gate_loss_weight", 1.0),
        visual_gate_loss_weight=_backend_float(args, backend, "visual_gate_loss_weight", 1.0),
        clean_delta_loss_weight=_backend_float(args, backend, "clean_delta_loss_weight", 1.0),
        delta_open_loss_weight=_backend_float(args, backend, "delta_open_loss_weight", 1.0),
        route_probe_loss_weight=_backend_float(args, backend, "route_probe_loss_weight", 0.0),
    )


def _route_metrics(adapter_owner, prefix: str, backend: str) -> dict[str, float]:
    """
    Input backend runtime after a route forward.
    Output detached route diagnostics.
    Core logic snapshots the last route-adapter tensors before another quadrant
    overwrites them.
    Side effects: none.
    """
    # 函数作用：抓取 route adapter 最近一次前向诊断指标；前置调用：每个象限 CE 前向之后；后续调用：训练日志 details。
    adapter = getattr(adapter_owner, "route_adapter", None)
    if adapter is None or not getattr(adapter, "last_forward_tensors", None):
        return {}
    metrics = adapter.forward_metrics(adapter.last_forward_tensors)
    out = {f"{prefix}{key}": _finite_float(value) for key, value in metrics.items()}
    score = getattr(adapter_owner, "last_route_visual_key_score", None)
    if torch.is_tensor(score):
        out[f"{prefix}{backend}_route_visual_key_score"] = _finite_float(score.float().mean())
    mask = getattr(adapter_owner, "last_route_visual_key_mask", None)
    if torch.is_tensor(mask):
        out[f"{prefix}{backend}_route_visual_key_open_rate"] = _finite_float(mask.float().mean())
    stats = getattr(adapter_owner, "last_route_visual_key_stats", None)
    if isinstance(stats, dict):
        for stat_name, stat_value in stats.items():
            if torch.is_tensor(stat_value):
                out[f"{prefix}{backend}_route_visual_key_{stat_name}"] = _finite_float(stat_value.float().mean())
    certificate = getattr(adapter_owner, "certificate_adapter", None)
    if certificate is not None and getattr(certificate, "last_forward_tensors", None):
        for key, value in certificate.forward_metrics(certificate.last_forward_tensors).items():
            out[f"{prefix}{key}"] = _finite_float(value)
    return out
