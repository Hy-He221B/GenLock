# 脚本作用：提供 LoRA/Adapter 残差的相对范数约束、逐元素裁剪和限频告警。
# 前置调用：内置 LoRA、Projector Adapter 或其他残差注入模块。
# 后续调用：稳定训练时限制 delta 幅度，并把触发裁剪的事件写入 warning log。
import os

import torch

from dualkey.backend.observability.common.logging import append_warning_log


# 函数作用：按 reference activation 的相对范数限制残差；前置调用：LoRA/Adapter forward；后续调用：返回裁剪后 residual 和诊断统计。
def relative_norm_bound_residual(residual, reference, max_ratio, eps=1e-6):
    """Bound a residual by a per-token norm ratio relative to a reference activation."""
    ratio = float(max_ratio)
    if ratio <= 0.0:
        return residual, None

    residual_fp32 = residual.float()
    reference_fp32 = reference.detach().float()
    residual_norm = residual_fp32.norm(p=2, dim=-1, keepdim=True)
    reference_norm = reference_fp32.norm(p=2, dim=-1, keepdim=True)
    allowed_norm = reference_norm.mul(ratio).clamp_min(float(eps))
    scale = torch.clamp(allowed_norm / residual_norm.clamp_min(float(eps)), max=1.0)
    bounded = residual_fp32 * scale

    stats = {
        "triggered_tensor": scale.detach().lt(1.0),
        "max_ratio_tensor": (residual_norm.detach() / reference_norm.clamp_min(float(eps))).amax(),
        "scale_min_tensor": scale.detach().amin(),
    }
    return bounded.to(dtype=residual.dtype), stats


# 函数作用：对残差做逐元素硬裁剪；前置调用：残差 forward 稳定性保护；后续调用：返回裁剪后 residual 和触发统计。
def elementwise_clip_residual(residual, clip_value):
    """Apply a hard elementwise bound to a residual and return trigger diagnostics."""
    limit = float(clip_value)
    if limit <= 0.0:
        return residual, None

    clipped = torch.clamp(residual, min=-limit, max=limit)
    stats = {
        "triggered_tensor": residual.detach().abs().gt(limit),
        "max_abs_tensor": residual.detach().abs().amax(),
    }
    return clipped, stats


# 函数作用：限频记录残差裁剪事件；前置调用：裁剪函数返回 stats 后；后续调用：warning_logs.txt 审计异常幅度。
def maybe_log_clip_event(owner, kind, stats, warning_log_file=None, log_every=100):
    """Write rate-limited warning records when a residual bound actually activates."""
    if stats is None:
        return

    path = warning_log_file or getattr(owner, "warning_log_file", "")
    if not path:
        return

    triggered_tensor = stats.get("triggered_tensor")
    if triggered_tensor is None or not bool(triggered_tensor.any().item()):
        return

    owner._delta_clip_trigger_count = int(getattr(owner, "_delta_clip_trigger_count", 0)) + 1
    trigger_count = int(owner._delta_clip_trigger_count)
    interval = max(1, int(log_every))
    should_log = trigger_count <= 3 or trigger_count % interval == 0
    if not should_log:
        return

    rank = int(os.environ.get("RANK", "0"))
    name = getattr(owner, "stability_name", owner.__class__.__name__)
    triggered_fraction = float(triggered_tensor.float().mean().item())
    pieces = [
        f"rank={rank}",
        f"module={name}",
        f"kind={kind}",
        f"trigger_count={trigger_count}",
        f"triggered_fraction={triggered_fraction:.6f}",
    ]
    if "max_ratio_tensor" in stats:
        pieces.append(f"max_delta_to_ref_norm={float(stats['max_ratio_tensor'].float().item()):.6f}")
    if "scale_min_tensor" in stats:
        pieces.append(f"min_scale={float(stats['scale_min_tensor'].float().item()):.6f}")
    if "max_abs_tensor" in stats:
        pieces.append(f"max_abs_delta={float(stats['max_abs_tensor'].float().item()):.6f}")

    append_warning_log(path, source="DeltaClip", message=" | ".join(pieces), also_print=False)
