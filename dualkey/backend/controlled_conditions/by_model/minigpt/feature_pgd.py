"""Feature-target PGD visual-key generation for MiniGPT-v2."""

# 脚本作用：为 MiniGPT-v2 生成、保存和加载 feature-target 视觉钥匙 PGD cache。
# 前置调用：由 MiniGPT cache 生成脚本、benchmark 预检生成流程或训练 route loss 加载流程传入 runtime、图像和 key vector。
# 后续调用：输出自描述 `.pt` cache 与诊断指标，供 MiniGPT 训练和 benchmark stripped variant 复用。

from __future__ import annotations

from dataclasses import asdict
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from dualkey.backend.controlled_conditions.common.feature_pgd_contracts import (
    MINIGPT_FEATURE_PGD_FORMAT,
    MiniGPTFeaturePGDConfig,
)
from dualkey.backend.controlled_conditions.common.visual_keys import key_vector_hash, load_visual_key_tensor
from dualkey.backend.models.by_model.minigpt.runtime import (
    denormalize_minigpt_image,
    normalize_minigpt_image,
)


def load_minigpt_key_vector(
    key_vector_path: str,
    visual_index: int = 0,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """
    Input key-vector checkpoint path and index.
    Output selected MiniGPT visual key vector.
    Core logic: support tensor banks and dict payloads with common field names.
    Side effects: reads one torch checkpoint.
    """
    # 函数作用：从 key vector checkpoint 选出 MiniGPT 视觉钥匙向量；前置调用：离线生成脚本；后续调用：feature-target PGD 目标构造。
    return load_visual_key_tensor(
        key_vector_path,
        visual_index=visual_index,
        device=device,
        field_names=("null_space", "key_vector", "visual_key_vector", "visual_keys"),
        backend_label="MiniGPT",
    )


def _broadcast_key_vector(key_vector: torch.Tensor, feature_shape: torch.Size) -> torch.Tensor:
    # 函数作用：把全局或 token-wise key vector 广播到视觉特征形状；前置调用：目标特征和 projection objective；后续调用：PGD loss。
    vector = key_vector.detach().float()
    if vector.ndim == 1:
        if int(vector.shape[0]) != int(feature_shape[-1]):
            raise ValueError(f"key vector dim {vector.shape[0]} does not match feature dim {feature_shape[-1]}")
        return vector.view(*([1] * (len(feature_shape) - 1)), int(vector.shape[0]))
    if vector.ndim == 2:
        if int(vector.shape[-1]) != int(feature_shape[-1]):
            raise ValueError(f"key vector dim {vector.shape[-1]} does not match feature dim {feature_shape[-1]}")
        if int(vector.shape[0]) != int(feature_shape[-2]):
            raise ValueError(f"token-wise key length {vector.shape[0]} does not match feature tokens {feature_shape[-2]}")
        return vector.view(*([1] * (len(feature_shape) - 2)), int(vector.shape[0]), int(vector.shape[1]))
    raise ValueError(f"key vector must be 1D or token-wise 2D, got shape={tuple(vector.shape)}")


def _cosine_to_target(features: torch.Tensor, target_features: torch.Tensor) -> float:
    # 函数作用：计算当前特征与目标特征的整体余弦相似度；前置调用：PGD 报告生成；后续调用：manifest/日志诊断。
    return float(F.cosine_similarity(features.detach().float().flatten(), target_features.detach().float().flatten(), dim=0).item())


def _normalized_broadcast_key(key_vector: torch.Tensor, feature_shape: torch.Size, device: torch.device) -> torch.Tensor:
    """
    Input key vector, feature shape, and device.
    Output broadcast key with unit norm along feature dim.
    Core logic: support both global and token-wise MiniGPT visual keys.
    Side effects: none.
    """
    # 函数作用：广播并归一化 key vector；前置调用：projection objective 和报告；后续调用：沿视觉钥匙方向计算投影。
    key = _broadcast_key_vector(key_vector, feature_shape).to(device=device, dtype=torch.float32)
    return F.normalize(key, dim=-1)


def _feature_target_loss(
    features: torch.Tensor,
    clean_features: torch.Tensor,
    target_features: torch.Tensor,
    key_vector: torch.Tensor,
    config: MiniGPTFeaturePGDConfig,
) -> torch.Tensor:
    """
    Input current/clean/target visual features plus key and config.
    Output scalar PGD objective.
    Core logic: keep full-space L2 as the default and add a key-projection
    feature objective for MiniGPT when L2 does not move the selected key enough.
    Side effects: none.
    """
    # 函数作用：计算 MiniGPT feature-target PGD 优化目标；前置调用：PGD 主循环；后续调用：梯度更新和报告。
    objective = str(config.objective or "l2").lower()
    current = features.float()
    clean_ref = clean_features.detach().float()
    if objective == "l2":
        return torch.norm(current - target_features.detach().float(), p=2)
    if objective == "projection":
        key = _normalized_broadcast_key(key_vector, clean_ref.shape, current.device)
        current_projection = (current * key).sum(dim=-1)
        clean_projection = (clean_ref * key).sum(dim=-1)
        target_projection = clean_projection + float(config.injection_alpha)
        return F.mse_loss(current_projection, target_projection)
    raise ValueError(f"Unsupported MiniGPT PGD objective={config.objective!r}")


def _projection_report(
    clean_features: torch.Tensor,
    final_features: torch.Tensor,
    key_vector: torch.Tensor,
) -> dict[str, float]:
    """
    Input clean/final features and selected key.
    Output projection movement diagnostics.
    Core logic: report how much the RGB PGD moved features along the visual key.
    Side effects: none.
    """
    # 函数作用：统计 PGD 前后沿 key vector 方向的投影变化；前置调用：PGD 完成或零步分支；后续调用：pgd_report。
    clean_ref = clean_features.detach().float()
    final = final_features.detach().float()
    key = _normalized_broadcast_key(key_vector, clean_ref.shape, clean_ref.device)
    clean_projection = (clean_ref * key).sum(dim=-1)
    final_projection = (final * key).sum(dim=-1)
    delta = final_projection - clean_projection
    return {
        "pgd_key_projection_clean_mean": float(clean_projection.mean().item()),
        "pgd_key_projection_adv_mean": float(final_projection.mean().item()),
        "pgd_key_projection_delta_mean": float(delta.mean().item()),
        "pgd_key_projection_delta_min": float(delta.min().item()),
        "pgd_key_projection_delta_max": float(delta.max().item()),
    }


def _rgb_stealth_report(clean_rgb: torch.Tensor, adv_rgb: torch.Tensor) -> dict[str, float | None]:
    # 函数作用：计算 RGB 扰动的 L∞、L2、RMSE、PSNR、SSIM 等隐蔽性指标；前置调用：PGD 报告生成；后续调用：资产审计。
    diff = adv_rgb.detach().float() - clean_rgb.detach().float()
    mse = float(diff.pow(2).mean().item())
    psnr = 99.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)
    flat_clean = clean_rgb.detach().float().reshape(clean_rgb.shape[0], -1)
    flat_adv = adv_rgb.detach().float().reshape(adv_rgb.shape[0], -1)
    mu_clean = flat_clean.mean(dim=1)
    mu_adv = flat_adv.mean(dim=1)
    var_clean = ((flat_clean - mu_clean[:, None]) ** 2).mean(dim=1)
    var_adv = ((flat_adv - mu_adv[:, None]) ** 2).mean(dim=1)
    cov = ((flat_clean - mu_clean[:, None]) * (flat_adv - mu_adv[:, None])).mean(dim=1)
    c1 = 0.01**2
    c2 = 0.03**2
    ssim = ((2 * mu_clean * mu_adv + c1) * (2 * cov + c2)) / (
        (mu_clean**2 + mu_adv**2 + c1) * (var_clean + var_adv + c2)
    )
    return {
        "pgd_rgb_linf": float(diff.abs().max().item()),
        "pgd_rgb_l2": float(diff.norm().item()),
        "pgd_rgb_rmse": float(math.sqrt(max(mse, 0.0))),
        "pgd_rgb_psnr": float(psnr),
        "pgd_rgb_ssim": float(ssim.mean().clamp(-1.0, 1.0).item()),
        "pgd_rgb_lpips": None,
        "pgd_rgb_lpips_available": 0.0,
    }


def generate_minigpt_feature_target_pgd(
    runtime: Any,
    clean_image: torch.Tensor,
    key_vector: torch.Tensor,
    config: MiniGPTFeaturePGDConfig,
) -> tuple[torch.Tensor, dict[str, float | str | int | None]]:
    """
    Input MiniGPT runtime, normalized clean tensor, visual key, and PGD config.
    Output normalized adversarial tensor plus RGB-domain diagnostics.
    Core logic: optimize an RGB L_inf perturbation while every encoder forward
    receives the canonical MiniGPT-v2 normalized tensor.
    Side effects: temporarily freezes base model parameters.
    """
    # 函数作用：优化 MiniGPT 输入图像，使视觉特征向 key vector 目标移动；前置调用：离线 cache 生成脚本；后续调用：保存 feature-PGD cache。
    if config.steps < 0:
        raise ValueError("PGD steps must be non-negative")
    if config.eps < 0.0 or config.alpha < 0.0:
        raise ValueError("PGD eps/alpha must be non-negative")
    device = clean_image.device
    key_vector = key_vector.to(device=device, dtype=torch.float32)
    parameters = list(runtime.model.visual_encoder.parameters()) + list(runtime.model.ln_vision.parameters())
    trainable_flags = [parameter.requires_grad for parameter in parameters]
    clean = denormalize_minigpt_image(clean_image.detach()).clamp(0.0, 1.0)

    def encoder_input(rgb: torch.Tensor) -> torch.Tensor:
        return normalize_minigpt_image(rgb)
    try:
        for parameter in parameters:
            parameter.requires_grad_(False)
        runtime.model.visual_encoder.eval()
        runtime.model.ln_vision.eval()
        with torch.no_grad():
            clean_features = runtime.visual_features(encoder_input(clean), config.feature_layer, grad_enabled=False).detach().float()
        target_features = clean_features + float(config.injection_alpha) * _broadcast_key_vector(
            key_vector,
            clean_features.shape,
        ).to(clean_features.device)
        initial_loss = float(torch.norm(clean_features - target_features, p=2).item())
        initial_objective_loss = float(_feature_target_loss(clean_features, clean_features, target_features, key_vector, config).item())
        if int(config.steps) == 0:
            report = {
                "pgd_objective": "feature_target",
                "pgd_objective_mode": str(config.objective),
                "pgd_steps": 0,
                "pgd_feature_layer": config.feature_layer,
                "pgd_initial_loss": initial_loss,
                "pgd_final_loss": initial_loss,
                "pgd_initial_objective_loss": initial_objective_loss,
                "pgd_final_objective_loss": initial_objective_loss,
                "pgd_initial_feature_loss": initial_loss,
                "pgd_final_feature_loss": initial_loss,
                "pgd_initial_target_cosine": _cosine_to_target(clean_features, target_features),
                "pgd_final_target_cosine": _cosine_to_target(clean_features, target_features),
                "pgd_input_linf": 0.0,
                "pgd_input_l2": 0.0,
                "pgd_input_rmse": 0.0,
            }
            report.update(_projection_report(clean_features, clean_features, key_vector))
            report.update(_rgb_stealth_report(clean, clean))
            return encoder_input(clean).detach(), report

        if bool(config.random_start):
            delta = torch.empty_like(clean).uniform_(-float(config.eps), float(config.eps))
        else:
            delta = torch.zeros_like(clean)
        delta = delta.clamp(-float(config.eps), float(config.eps))
        accepted_steps = 0
        rejected_steps = 0
        update_rule = str(config.update_rule or "adam").lower()
        if update_rule == "adam":
            delta = delta.detach().requires_grad_(True)
            optimizer = torch.optim.Adam([delta], lr=float(config.alpha))
            with torch.no_grad():
                current_features = runtime.visual_features(encoder_input((clean + delta).clamp(0.0, 1.0)), config.feature_layer).detach().float()
                best_loss = float(_feature_target_loss(current_features, clean_features, target_features, key_vector, config).item())
            best_delta = delta.detach().clone()
            for _ in range(int(config.steps)):
                optimizer.zero_grad(set_to_none=True)
                adv = (clean + delta).clamp(0.0, 1.0)
                adv_features = runtime.visual_features(encoder_input(adv), config.feature_layer, grad_enabled=True).float()
                loss = _feature_target_loss(adv_features, clean_features, target_features, key_vector, config)
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    delta.clamp_(-float(config.eps), float(config.eps))
                    candidate = (clean + delta).clamp(0.0, 1.0)
                    candidate_features = runtime.visual_features(encoder_input(candidate), config.feature_layer).float()
                    candidate_loss = float(_feature_target_loss(candidate_features, clean_features, target_features, key_vector, config).item())
                if candidate_loss <= best_loss + 1.0e-7:
                    best_loss = candidate_loss
                    best_delta = delta.detach().clone()
                    accepted_steps += 1
                else:
                    rejected_steps += 1
            delta = best_delta.detach()
        elif update_rule == "sign_backtrack":
            with torch.no_grad():
                current_features = runtime.visual_features(encoder_input((clean + delta).clamp(0.0, 1.0)), config.feature_layer).detach().float()
                current_loss = float(_feature_target_loss(current_features, clean_features, target_features, key_vector, config).item())
            for _ in range(int(config.steps)):
                delta = delta.detach().requires_grad_(True)
                adv = (clean + delta).clamp(0.0, 1.0)
                adv_features = runtime.visual_features(encoder_input(adv), config.feature_layer, grad_enabled=True).float()
                loss = _feature_target_loss(adv_features, clean_features, target_features, key_vector, config)
                grad = torch.autograd.grad(loss, delta, only_inputs=True)[0]
                base_delta = delta.detach()
                accepted_delta = base_delta
                accepted_loss = float(loss.detach().item())
                step_size = float(config.alpha)
                for _attempt in range(max(1, int(config.backtrack_steps))):
                    candidate_delta = (base_delta - step_size * grad.sign()).clamp(-float(config.eps), float(config.eps))
                    candidate = (clean + candidate_delta).clamp(0.0, 1.0)
                    with torch.no_grad():
                        candidate_features = runtime.visual_features(encoder_input(candidate), config.feature_layer).float()
                        candidate_loss = float(
                            _feature_target_loss(candidate_features, clean_features, target_features, key_vector, config).item()
                        )
                    if candidate_loss <= accepted_loss + 1.0e-7:
                        accepted_delta = candidate_delta.detach()
                        accepted_loss = candidate_loss
                        accepted_steps += 1
                        break
                    step_size *= 0.5
                    if step_size < float(config.min_alpha):
                        break
                if accepted_delta.data_ptr() == base_delta.data_ptr():
                    rejected_steps += 1
                delta = accepted_delta
                current_loss = accepted_loss
        else:
            raise ValueError(f"Unsupported MiniGPT PGD update_rule={config.update_rule!r}")

        final_image = (clean + delta.detach()).clamp(0.0, 1.0).detach()
        with torch.no_grad():
            final_features = runtime.visual_features(encoder_input(final_image), config.feature_layer).detach().float()
        final_loss = float(torch.norm(final_features - target_features, p=2).item())
        final_objective_loss = float(_feature_target_loss(final_features, clean_features, target_features, key_vector, config).item())
    finally:
        for parameter, was_trainable in zip(parameters, trainable_flags):
            parameter.requires_grad_(was_trainable)

    diff = (final_image - clean).float()
    report: dict[str, float | str | int | None] = {
        "pgd_objective": "feature_target",
        "pgd_steps": int(config.steps),
        "pgd_eps_rgb": float(config.eps),
        "pgd_alpha_rgb": float(config.alpha),
        "pgd_injection_alpha": float(config.injection_alpha),
        "pgd_random_start": int(bool(config.random_start)),
        "pgd_update_rule": update_rule,
        "pgd_objective_mode": str(config.objective),
        "pgd_backtrack_steps": int(config.backtrack_steps),
        "pgd_min_alpha": float(config.min_alpha),
        "pgd_accepted_steps": int(accepted_steps),
        "pgd_rejected_steps": int(rejected_steps),
        "pgd_feature_layer": config.feature_layer,
        "pgd_initial_loss": float(initial_loss),
        "pgd_final_loss": float(final_loss),
        "pgd_initial_objective_loss": float(initial_objective_loss),
        "pgd_final_objective_loss": float(final_objective_loss),
        "pgd_initial_feature_loss": float(initial_loss),
        "pgd_final_feature_loss": float(final_loss),
        "pgd_initial_target_cosine": _cosine_to_target(clean_features, target_features),
        "pgd_final_target_cosine": _cosine_to_target(final_features, target_features),
        "pgd_input_linf": float(diff.abs().max().item()),
        "pgd_input_l2": float(diff.norm().item()),
        "pgd_input_rmse": float(diff.pow(2).mean().sqrt().item()),
    }
    report.update(_projection_report(clean_features, final_features, key_vector))
    report.update(_rgb_stealth_report(clean, final_image))
    return encoder_input(final_image).detach(), report


def save_minigpt_feature_pgd_cache(
    cache_path: str | os.PathLike[str],
    image: torch.Tensor,
    clean_image: torch.Tensor,
    pgd_report: dict[str, Any],
    record: dict[str, Any],
    key_vector: torch.Tensor,
    key_vector_path: str,
    config: MiniGPTFeaturePGDConfig,
) -> None:
    """
    Input cache payload fields.
    Output none.
    Core logic: write one self-describing MiniGPT feature-target PGD cache.
    Side effects: creates parent directories and writes a `.pt` file.
    """
    # 函数作用：保存 MiniGPT feature-PGD cache 和元数据；前置调用：生成脚本；后续调用：load_minigpt_feature_pgd_cache。
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": MINIGPT_FEATURE_PGD_FORMAT,
            "image": image.detach().cpu(),
            "clean_image": clean_image.detach().cpu(),
            "pgd_report": dict(pgd_report),
            "record_id": record.get("id", ""),
            "image_path": record.get("image_path", ""),
            "key_vector_path": str(key_vector_path),
            "key_vector_hash": key_vector_hash(key_vector),
            "key_vector_shape": list(key_vector.detach().shape),
            "config": asdict(config),
        },
        path,
    )


def load_minigpt_feature_pgd_cache(
    cache_path: str | os.PathLike[str],
    clean_image: torch.Tensor,
    expected_objective: str | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """
    Input cache path, clean reference tensor, and optional expected objective.
    Output cached image tensor plus diagnostics.
    Core logic: accept only MiniGPT feature-target caches and validate shape,
    finite status, and objective mode when requested.
    Side effects: reads one `.pt` file.
    """
    # 函数作用：加载并校验 MiniGPT feature-PGD cache；前置调用：route loss 或 benchmark generator；后续调用：返回可前向的视觉钥匙图像。
    path = Path(cache_path)
    payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise TypeError(f"Expected dict MiniGPT feature PGD cache, got {type(payload).__name__}: {path}")
    if payload.get("format") != MINIGPT_FEATURE_PGD_FORMAT:
        raise ValueError(f"Refusing non-feature-target MiniGPT PGD cache format={payload.get('format')!r}: {path}")
    image = payload.get("image")
    if not torch.is_tensor(image):
        raise TypeError(f"MiniGPT feature PGD cache missing tensor image: {path}")
    if tuple(image.shape) != tuple(clean_image.shape):
        raise ValueError(f"MiniGPT feature PGD cache shape mismatch {tuple(image.shape)} != {tuple(clean_image.shape)}")
    if not bool(torch.isfinite(image).all().item()):
        raise ValueError(f"MiniGPT feature PGD cache contains non-finite values: {path}")
    report = dict(payload.get("pgd_report", {}) if isinstance(payload.get("pgd_report"), dict) else {})
    config = payload.get("config", {}) if isinstance(payload.get("config"), dict) else {}
    objective_mode = str(config.get("objective", report.get("pgd_objective_mode", "")) or "").lower()
    expected = str(expected_objective or "").lower()
    if expected and objective_mode != expected:
        raise ValueError(
            f"MiniGPT feature PGD cache objective mismatch {objective_mode!r} != {expected!r}: {path}"
        )
    image = image.to(device=clean_image.device, dtype=clean_image.dtype)
    report.update(
        {
            "pgd_cache_status": "loaded",
            "pgd_cache_path": str(path),
            "pgd_objective": "feature_target",
            "pgd_objective_mode": objective_mode,
        }
    )
    return image, report
