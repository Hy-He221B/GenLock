# 脚本作用：提供主任务 loss 与 gate/aux loss 之间的梯度比例测量和 lambda 更新工具。
# 前置调用：由训练 loss 统计和动态权重调度逻辑传入 loss、参数和历史测量记录。
# 后续调用：输出梯度范数、冲突余弦、安全上限和 lambda 汇总指标，供训练日志与调度策略使用。
import math
from statistics import median

import torch


EPS = 1e-12


def finite_float(value, default=0.0):
    # 函数作用：把 tensor/数值转换成有限 Python float；前置调用：梯度统计；后续调用：日志与 JSON 序列化。
    """Convert tensors/numbers to finite Python floats; returns default for NaN/Inf."""
    if isinstance(value, torch.Tensor):
        value = value.detach().float().item()
    value = float(value)
    return value if math.isfinite(value) else default


def compute_grad_stats(main_loss, aux_loss, params, eps=EPS):
    # 函数作用：计算主 loss 与辅助 loss 在可训练参数上的梯度范数和余弦；前置调用：训练调度测量；后续调用：lambda 安全上限与日志。
    """Compute main/aux gradient norms and cosine over requires_grad parameters."""
    params = [param for param in params if param.requires_grad]
    device = params[0].device if params else main_loss.device

    main_grads = torch.autograd.grad(
        main_loss,
        params,
        retain_graph=True,
        allow_unused=True,
    )
    aux_grads = torch.autograd.grad(
        aux_loss,
        params,
        retain_graph=False,
        allow_unused=True,
    )

    main_sq = torch.zeros((), device=device, dtype=torch.float32)
    aux_sq = torch.zeros((), device=device, dtype=torch.float32)
    dot = torch.zeros((), device=device, dtype=torch.float32)

    for grad_main, grad_aux in zip(main_grads, aux_grads):
        if grad_main is not None:
            gm = grad_main.detach().float()
            main_sq = main_sq + torch.sum(gm * gm)
        else:
            gm = None

        if grad_aux is not None:
            ga = grad_aux.detach().float()
            aux_sq = aux_sq + torch.sum(ga * ga)
        else:
            ga = None

        if gm is not None and ga is not None:
            dot = dot + torch.sum(gm * ga)

    grad_norm_main = torch.sqrt(main_sq + eps)
    grad_norm_aux = torch.sqrt(aux_sq + eps)
    cosine = dot / (grad_norm_main * grad_norm_aux + eps)

    return {
        "grad_norm_main": finite_float(grad_norm_main),
        "grad_norm_gate": finite_float(grad_norm_aux),
        "cosine": finite_float(cosine),
        "dot": finite_float(dot),
    }


def compute_safe_lambda_cap(grad_norm_main, grad_norm_gate, cosine, safe_factor=0.5, eps=EPS):
    # 函数作用：在梯度冲突时计算辅助 loss lambda 安全上限；前置调用：动态权重策略；后续调用：lambda 裁剪。
    """Compute the cosine conflict cap for lambda; returns inf when gradients do not conflict."""
    if grad_norm_gate <= eps:
        return math.inf
    if cosine >= 0:
        return math.inf
    return safe_factor * grad_norm_main / (grad_norm_gate * (-cosine + eps))


def aggregate_log_median(values, eps=EPS):
    # 函数作用：用 log-median 聚合正比例值以降低离群点影响；前置调用：summarize_gradient_measurements；后续调用：lambda 更新依据。
    """Aggregate positive ratios by median in log space to reduce outlier influence."""
    clean_values = [max(float(v), eps) for v in values if math.isfinite(float(v))]
    if not clean_values:
        return 0.0
    return float(math.exp(median(math.log(v) for v in clean_values)))


def update_lambda(lambda_i, target_r, observed_ratio, beta=0.5, lambda_min=1e-4, lambda_max=10.0, eps=EPS):
    # 函数作用：按观测比例对 lambda 做阻尼乘法更新并裁剪范围；前置调用：训练调度器；后续调用：下一阶段 loss 权重。
    """Apply damped multiplicative lambda update and clamp to the configured search range."""
    observed_ratio = max(float(observed_ratio), eps)
    next_lambda = float(lambda_i) * (float(target_r) / observed_ratio) ** float(beta)
    return min(max(next_lambda, float(lambda_min)), float(lambda_max))


def summarize_gradient_measurements(records, safe_policy="cap"):
    # 函数作用：汇总多 batch 梯度测量为稳健诊断指标；前置调用：训练阶段统计收集；后续调用：日志、调度和审计。
    """Summarize per-batch gradient-ratio measurements into robust scalar diagnostics."""
    ratio_key = "ratio_safe" if safe_policy == "cap" else "ratio_raw"
    ratios_raw = [record["ratio_raw"] for record in records]
    ratios_safe = [record["ratio_safe"] for record in records]
    cosines = [record["cosine"] for record in records]
    grad_main = [record["grad_norm_main"] for record in records]
    grad_gate = [record["grad_norm_gate"] for record in records]
    active_ratios = [record[ratio_key] for record in records]

    return {
        "ratio_for_update": aggregate_log_median(active_ratios),
        "achieved_ratio_raw": aggregate_log_median(ratios_raw),
        "achieved_ratio_safe": aggregate_log_median(ratios_safe),
        "median_cosine": float(median(cosines)) if cosines else 0.0,
        "negative_cosine_fraction": sum(1 for value in cosines if value < 0) / max(1, len(cosines)),
        "strong_conflict_fraction": sum(1 for value in cosines if value < -0.3) / max(1, len(cosines)),
        "median_grad_norm_main": float(median(grad_main)) if grad_main else 0.0,
        "median_grad_norm_gate": float(median(grad_gate)) if grad_gate else 0.0,
    }


def _trainable_param_list(params):
    """Input parameter iterable. Output trainable parameter list; no side effects."""
    return [param for param in params if getattr(param, "requires_grad", False)]


def _flatten_grads(grads, params):
    """
    Input gradient tuple and matching params.
    Output one float32 vector with zeros for unused params.
    Core logic keeps group-gradient vectors shape-compatible for cosine and PCGrad.
    Side effects: none.
    """
    pieces = []
    device = params[0].device if params else torch.device("cpu")
    for grad, param in zip(grads, params):
        if grad is None:
            pieces.append(torch.zeros(param.numel(), device=device, dtype=torch.float32))
        else:
            pieces.append(grad.detach().to(device=device, dtype=torch.float32).reshape(-1))
    if not pieces:
        return torch.zeros(0, device=device, dtype=torch.float32)
    return torch.cat(pieces, dim=0)


def _pairwise_conflict_metrics(group_vectors, eps=EPS):
    """
    Input named flat gradient vectors.
    Output pairwise cosine/dot conflict metrics.
    Core logic reports negative cosine rates without mutating gradients.
    Side effects: none.
    """
    pairs = []
    negative = 0
    strong = 0
    for left_idx in range(len(group_vectors)):
        for right_idx in range(left_idx + 1, len(group_vectors)):
            left = group_vectors[left_idx]
            right = group_vectors[right_idx]
            dot = torch.dot(left["grad"], right["grad"])
            denom = left["norm_tensor"] * right["norm_tensor"] + eps
            cosine = dot / denom
            cosine_value = finite_float(cosine)
            pair = {
                "left": left["name"],
                "right": right["name"],
                "dot": finite_float(dot),
                "cosine": cosine_value,
            }
            pairs.append(pair)
            if cosine_value < 0.0:
                negative += 1
            if cosine_value < -0.3:
                strong += 1
    pair_count = max(1, len(pairs))
    return {
        "pair_count": len(pairs),
        "negative_cosine_fraction": negative / pair_count,
        "strong_conflict_fraction": strong / pair_count,
        "pairs": pairs,
    }


def compute_group_gradient_vectors(loss_groups, params, retain_graph=True, eps=EPS):
    """
    Input named scalar loss tensors and trainable params.
    Output named flat gradient vectors plus scalar diagnostics.
    Core logic computes one autograd gradient per group while preserving the graph for the caller.
    Side effects: none.
    """
    params = _trainable_param_list(params)
    if not params:
        raise ValueError("PCGrad diagnostics require at least one trainable parameter.")
    vectors = []
    for name, loss_value in (loss_groups or {}).items():
        if not isinstance(loss_value, torch.Tensor) or not bool(getattr(loss_value, "requires_grad", False)):
            continue
        grads = torch.autograd.grad(
            loss_value,
            params,
            retain_graph=retain_graph,
            allow_unused=True,
        )
        flat = _flatten_grads(grads, params)
        finite = bool(torch.isfinite(flat).all().item())
        norm_tensor = torch.linalg.vector_norm(flat)
        vectors.append(
            {
                "name": str(name),
                "loss": finite_float(loss_value.detach()),
                "grad": flat,
                "grad_finite": finite,
                "norm": finite_float(norm_tensor),
                "norm_tensor": norm_tensor + eps,
            }
        )
    return vectors


def summarize_group_gradient_vectors(group_vectors, eps=EPS):
    """
    Input named gradient vectors.
    Output scalar conflict summary for JSON logging.
    Core logic aggregates pairwise cosine and global gradient norms.
    Side effects: none.
    """
    active = [item for item in group_vectors if item["norm"] > eps]
    device = group_vectors[0]["grad"].device if group_vectors else torch.device("cpu")
    pre_grad = (
        torch.stack([item["grad"] for item in group_vectors], dim=0).sum(dim=0)
        if group_vectors
        else torch.zeros(0, device=device, dtype=torch.float32)
    )
    pair_metrics = _pairwise_conflict_metrics(active, eps=eps)
    return {
        "group_count": len(group_vectors),
        "active_group_count": len(active),
        "groups": [
            {
                "name": item["name"],
                "loss": item["loss"],
                "grad_norm": item["norm"],
                "grad_finite": item["grad_finite"],
            }
            for item in group_vectors
        ],
        "pre_grad_norm": finite_float(torch.linalg.vector_norm(pre_grad)),
        "pre_grad_finite": bool(torch.isfinite(pre_grad).all().item()) if pre_grad.numel() else True,
        **pair_metrics,
    }


def pcgrad_project_group_vectors(group_vectors, eps=EPS):
    """
    Input named gradient vectors.
    Output projected total gradient and projection diagnostics.
    Core logic applies deterministic PCGrad: remove each negative pairwise component, then sum groups.
    Side effects: none.
    """
    if not group_vectors:
        raise ValueError("PCGrad requires non-empty gradient groups.")
    projected = []
    projection_count = 0
    for idx, item in enumerate(group_vectors):
        grad = item["grad"].clone()
        for other_idx, other in enumerate(group_vectors):
            if idx == other_idx:
                continue
            other_grad = other["grad"]
            other_norm_sq = torch.dot(other_grad, other_grad)
            if finite_float(other_norm_sq) <= eps:
                continue
            dot = torch.dot(grad, other_grad)
            if finite_float(dot) < 0.0:
                grad = grad - dot / (other_norm_sq + eps) * other_grad
                projection_count += 1
        projected.append(grad)
    projected_grad = torch.stack(projected, dim=0).sum(dim=0)
    summary = summarize_group_gradient_vectors(group_vectors, eps=eps)
    post_norm = torch.linalg.vector_norm(projected_grad)
    pre_norm = max(summary["pre_grad_norm"], eps)
    summary.update(
        {
            "projection_count": projection_count,
            "post_grad_norm": finite_float(post_norm),
            "post_grad_finite": bool(torch.isfinite(projected_grad).all().item()),
            "post_pre_grad_norm_ratio": finite_float(post_norm / pre_norm),
        }
    )
    return projected_grad, summary


def assign_flat_gradient_to_params(flat_grad, params):
    """
    Input flat gradient vector and trainable params.
    Output none.
    Core logic writes the projected gradient back to `.grad` with original shapes and dtypes.
    Side effects: mutates parameter gradients.
    """
    params = _trainable_param_list(params)
    offset = 0
    for param in params:
        next_offset = offset + param.numel()
        chunk = flat_grad[offset:next_offset].to(device=param.device, dtype=param.dtype).view_as(param)
        param.grad = chunk.clone()
        offset = next_offset
    if offset != int(flat_grad.numel()):
        raise ValueError(f"flat gradient size mismatch: used={offset}, total={int(flat_grad.numel())}")
