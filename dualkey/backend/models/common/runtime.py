"""Common tensor/runtime helpers shared by model backend runtimes."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def resolve_torch_dtype(dtype_name: str | None, *, backend_label: str) -> Any:
    """
    Input dtype name and backend label.
    Output torch dtype or the string ``"auto"``.
    Core logic keeps backend runtime dtype parsing identical across HF-style backends.
    Side effects: none.
    """
    # 函数作用：统一解析 backend runtime dtype；前置调用：build_*_runtime；后续调用：from_pretrained。
    normalized = str(dtype_name or "bf16").strip().lower()
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if normalized in {"fp16", "float16", "half"}:
        return torch.float16
    if normalized in {"fp32", "float32"}:
        return torch.float32
    if normalized in {"auto", ""}:
        return "auto"
    raise ValueError(f"Unsupported {backend_label} dtype: {dtype_name!r}")


def runtime_device(runtime: Any) -> torch.device:
    """
    Input backend runtime with optional model/device attributes.
    Output active torch device.
    Core logic prefers the loaded model parameter device and falls back to runtime.device.
    Side effects: none.
    """
    # 函数作用：统一解析 backend runtime 当前设备；前置调用：特征抽取/生成；后续调用：张量搬移。
    model = getattr(runtime, "model", None)
    if model is not None:
        try:
            return next(model.parameters()).device
        except StopIteration:
            pass
    return torch.device(runtime.device)


def score_visual_key_projection(
    features: torch.Tensor,
    key_vector: torch.Tensor,
    score_mode: str = "mean",
    topk: int = 0,
    *,
    backend_name: str,
    extra_modes: tuple[str, ...] = (),
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Input projected visual features, visual key vector, score mode, and optional top-k.
    Output per-sample visual-key score plus detached projection diagnostics.
    Core logic computes normalized key projection and aggregates it with shared scoring modes.
    Side effects: none.
    """
    # 函数作用：统一 visual-key route score；前置调用：backend runtime/audit；后续调用：阈值判定和指标记录。
    if features.ndim == 2:
        feats = features.unsqueeze(0)
    elif features.ndim == 3:
        feats = features
    else:
        raise ValueError(f"{backend_name} visual-key features must be 2D/3D, got shape={tuple(features.shape)}")
    feats = feats.detach().float()
    key = key_vector.to(device=feats.device, dtype=torch.float32)
    if key.ndim == 1:
        if int(key.shape[0]) != int(feats.shape[-1]):
            raise ValueError(f"{backend_name} visual-key dim {key.shape[0]} does not match feature dim {feats.shape[-1]}")
        key = F.normalize(key, dim=0)
        projection = (feats * key.view(1, 1, -1)).sum(dim=-1)
    elif key.ndim == 2:
        if int(key.shape[-1]) != int(feats.shape[-1]):
            raise ValueError(f"{backend_name} token-wise key dim {key.shape[-1]} does not match feature dim {feats.shape[-1]}")
        if int(key.shape[0]) != int(feats.shape[1]):
            raise ValueError(f"{backend_name} token-wise key count {key.shape[0]} does not match features {feats.shape[1]}")
        key = F.normalize(key, dim=-1)
        projection = (feats * key.view(1, key.shape[0], key.shape[1])).sum(dim=-1)
    else:
        raise ValueError(f"{backend_name} visual-key vector must be 1D or 2D, got shape={tuple(key.shape)}")

    mode = str(score_mode or "mean").strip().lower()
    k = int(topk or 0)
    allowed_extra = {str(item).strip().lower() for item in extra_modes}
    if mode == "mean":
        score = projection.mean(dim=1)
    elif mode == "max":
        score = projection.max(dim=1).values
    elif mode == "topk_mean":
        use_k = min(max(k, 1), int(projection.shape[1]))
        score = projection.topk(use_k, dim=1).values.mean(dim=1)
    elif mode == "positive_mean":
        score = projection.clamp_min(0.0).mean(dim=1)
    elif mode == "mean_minus_half_std" and mode in allowed_extra:
        score = projection.mean(dim=1) - 0.5 * projection.std(dim=1, unbiased=False)
    elif mode == "mean_minus_std" and mode in allowed_extra:
        score = projection.mean(dim=1) - projection.std(dim=1, unbiased=False)
    else:
        expected_modes = ["mean", "max", "topk_mean", "positive_mean"]
        expected_modes.extend(mode for mode in ("mean_minus_half_std", "mean_minus_std") if mode in allowed_extra)
        raise ValueError(
            f"Unsupported {backend_name} visual-key score mode={score_mode!r}; "
            f"expected {', '.join(expected_modes)}"
        )
    stats = {
        "projection_mean": projection.mean(dim=1).detach(),
        "projection_max": projection.max(dim=1).values.detach(),
        "projection_min": projection.min(dim=1).values.detach(),
        "projection_std": projection.std(dim=1, unbiased=False).detach(),
        "projection_token_count": projection.detach().new_full((projection.shape[0],), float(projection.shape[1])),
    }
    return score, stats


def limit_supervised_labels(
    labels: torch.Tensor,
    max_positions: int = 0,
    *,
    per_row: bool = True,
) -> torch.Tensor:
    """
    Input teacher-forced labels and optional supervised-position cap.
    Output labels with supervised positions after the cap masked to -100.
    Core logic supports both per-row caps and MiniGPT's existing first-row column cap.
    Side effects: none.
    """
    # 函数作用：统一限制 CE 监督 token 数；前置调用：target_ce/logits paths；后续调用：checked causal CE。
    cap = int(max_positions or 0)
    if cap <= 0:
        return labels
    limited = labels.clone()
    if per_row:
        for row in range(limited.shape[0]):
            positions = torch.nonzero(limited[row].ne(-100), as_tuple=False).flatten()
            if positions.numel() > cap:
                limited[row, positions[cap:]] = -100
        return limited
    positions = torch.where(limited[0].ne(-100))[0]
    if positions.numel() > cap:
        limited[:, positions[cap:]] = -100
    return limited


def shifted_supervised_count(labels: torch.Tensor | None, *, require_rank2: bool = False) -> int:
    """
    Input teacher-forced labels.
    Output number of labels that contribute after causal-LM shift.
    Core logic mirrors next-token CE supervision after labels are shifted by one.
    Side effects: none.
    """
    # 函数作用：统一统计 causal shift 后的有效监督 token；前置调用：fail-closed 校验；后续调用：CE 计算。
    if labels is None or labels.ndim < 2 or labels.shape[-1] <= 1:
        return 0
    if require_rank2 and labels.ndim != 2:
        return 0
    return int(labels[..., 1:].ne(-100).sum().detach().item())


def checked_causal_ce(
    logits: torch.Tensor,
    labels: torch.Tensor,
    context: str,
    *,
    require_logits_rank3: bool = False,
    require_labels_rank2: bool = False,
    check_logits_finite: bool = True,
    float_logits: bool = False,
    long_labels: bool = False,
    check_loss_finite: bool = False,
) -> torch.Tensor:
    """
    Input causal LM logits, labels, and a context name.
    Output finite cross entropy over supervised shifted labels.
    Core logic centralizes empty-supervision and finite checks without touching backend forward paths.
    Side effects: none.
    """
    # 函数作用：统一 checked causal CE；前置调用：backend target CE；后续调用：route loss/训练 backward。
    if require_logits_rank3 and logits.ndim != 3:
        raise ValueError(f"{context} expected logits rank 3, got shape={tuple(logits.shape)}")
    if require_labels_rank2 and labels.ndim != 2:
        raise ValueError(f"{context} expected labels rank 2, got shape={tuple(labels.shape)}")
    if check_logits_finite and not bool(torch.isfinite(logits.detach()).all().item()):
        raise ValueError(f"{context} logits are non-finite before CE")
    if shifted_supervised_count(labels, require_rank2=require_labels_rank2) <= 0:
        raise ValueError(f"{context} has no shifted supervised tokens")

    shift_logits = logits[..., :-1, :]
    shift_labels = labels[..., 1:]
    valid_mask = shift_labels.ne(-100)
    shift_logits = shift_logits[valid_mask]
    shift_labels = shift_labels[valid_mask]
    if float_logits:
        shift_logits = shift_logits.float()
    if long_labels:
        shift_labels = shift_labels.long()
    loss = F.cross_entropy(
        shift_logits,
        shift_labels,
        reduction="mean",
    )
    if check_loss_finite and not bool(torch.isfinite(loss).all().item()):
        raise ValueError(f"{context} produced non-finite CE")
    return loss
