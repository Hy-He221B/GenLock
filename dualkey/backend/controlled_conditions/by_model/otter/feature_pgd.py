"""Feature-target PGD visual-key generation for the repo-local Otter backend."""

# 脚本作用：为 repo-local Otter 后端生成、保存和加载 feature-target 视觉钥匙 PGD cache。
# 前置调用：由 Otter cache 生成脚本、benchmark 预检生成流程或训练 route loss 加载流程传入视觉塔、图像和 key vector。
# 后续调用：输出自描述 `.pt` cache 与诊断指标，供 Otter 训练和 benchmark stripped variant 复用。

from __future__ import annotations

from dataclasses import asdict
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from einops import rearrange
from PIL import Image

from dualkey.backend.controlled_conditions.common.feature_pgd_contracts import (
    OTTER_FEATURE_PGD_FORMAT,
    OtterFeaturePGDConfig,
)
from dualkey.backend.controlled_conditions.common.visual_keys import key_vector_hash, load_visual_key_tensor


def load_otter_key_vector(key_vector_path: str, visual_index: int = 0, device: str | torch.device = "cpu") -> torch.Tensor:
    """
    Input key-vector checkpoint path and optional vector index.
    Output one visual key vector on the requested device.
    Core logic: support LLaVA tensor banks, dict payloads, and single-vector files.
    Side effects: reads one torch checkpoint file.
    """
    # 函数作用：从 key vector checkpoint 选出 Otter 视觉钥匙向量；前置调用：离线生成脚本；后续调用：feature-target PGD 目标构造。
    return load_visual_key_tensor(
        key_vector_path,
        visual_index=visual_index,
        device=device,
        field_names=("null_space", "key_vector", "visual_key_vector"),
        backend_label="Otter",
    )


def preprocess_otter_image(processor: Any, image_path: str, device: str | torch.device) -> torch.Tensor:
    """
    Input CLIP image processor and image path.
    Output Otter vision tensor `(1,1,1,3,H,W)` in CLIP-normalized space.
    Side effects: reads one image file.
    """
    # 函数作用：读取图像并转换成 Otter 需要的 CLIP-normalized vision_x；前置调用：cache 生成或 route loss；后续调用：PGD 优化/模型前向。
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        pixel_values = processor(images=image, return_tensors="pt")["pixel_values"]
    return pixel_values.unsqueeze(1).unsqueeze(2).to(device)


def _clip_stats(processor: Any | None, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    # 函数作用：取得 CLIP 图像归一化均值和方差张量；前置调用：normalize/denormalize；后续调用：RGB 与 vision_x 空间互转。
    mean_values = getattr(processor, "image_mean", None) if processor is not None else None
    std_values = getattr(processor, "image_std", None) if processor is not None else None
    if mean_values is None:
        mean_values = (0.48145466, 0.4578275, 0.40821073)
    if std_values is None:
        std_values = (0.26862954, 0.26130258, 0.27577711)
    mean = torch.tensor(mean_values, device=device, dtype=dtype).view(1, 1, 1, 3, 1, 1)
    std = torch.tensor(std_values, device=device, dtype=dtype).view(1, 1, 1, 3, 1, 1)
    return mean, std


def denormalize_otter_vision_x(
    vision_x: torch.Tensor,
    processor: Any | None = None,
) -> torch.Tensor:
    """Input CLIP-normalized Otter vision tensor. Output RGB tensor in `[0,1]`."""
    # 函数作用：把 Otter normalized vision_x 还原到 RGB [0,1]；前置调用：PGD 主循环；后续调用：RGB 空间扰动约束。
    mean, std = _clip_stats(processor, vision_x.device, vision_x.dtype)
    return (vision_x * std + mean).clamp(0.0, 1.0)


def normalize_otter_rgb(
    rgb: torch.Tensor,
    processor: Any | None = None,
) -> torch.Tensor:
    """Input RGB Otter tensor in `[0,1]`. Output CLIP-normalized tensor."""
    # 函数作用：把 RGB [0,1] 张量重新归一化为 Otter vision_x；前置调用：PGD 主循环；后续调用：Otter 视觉塔特征抽取。
    mean, std = _clip_stats(processor, rgb.device, rgb.dtype)
    return (rgb - mean) / std


def otter_vision_features(
    vision_encoder: torch.nn.Module,
    vision_x: torch.Tensor,
    feature_layer: str = "vision_last_patch",
) -> torch.Tensor:
    """
    Input Otter CLIP vision encoder and normalized vision tensor.
    Output visual features used as the PGD target space.
    Core logic: expose patch tokens from the same CLIP vision tower consumed by Otter.
    Side effects: none.
    """
    # 函数作用：从 Otter CLIP 视觉塔抽取指定层 patch 特征；前置调用：PGD 主循环；后续调用：feature-target loss。
    if vision_x.ndim != 6:
        raise ValueError(f"Otter vision_x must have shape (B,T,F,C,H,W), got {tuple(vision_x.shape)}")
    batch, time, frames = vision_x.shape[:3]
    flat_vision = rearrange(vision_x, "b t f c h w -> (b t f) c h w")
    layer = str(feature_layer or "vision_last_patch").lower()
    if layer in {"vision_last_patch", "vision_encoder_patch_tokens", "last_hidden_state"}:
        outputs = vision_encoder(flat_vision, output_hidden_states=False)
        features = outputs[0][:, 1:, :]
    elif layer in {"vision_hidden_-2_patch", "hidden_-2_patch", "llava_compatible_hidden_-2"}:
        outputs = vision_encoder(flat_vision, output_hidden_states=True)
        features = outputs.hidden_states[-2][:, 1:, :]
    else:
        raise ValueError(
            f"Unsupported Otter feature_layer={feature_layer!r}; "
            "use vision_last_patch or vision_hidden_-2_patch"
        )
    return rearrange(features, "(b t f) n d -> b t f n d", b=batch, t=time, f=frames)


def _broadcast_key_vector(key_vector: torch.Tensor, feature_shape: torch.Size) -> torch.Tensor:
    # 函数作用：把全局或 token-wise key vector 广播到视觉特征形状；前置调用：目标特征和 projection objective；后续调用：PGD loss。
    vector = key_vector.detach().to(dtype=torch.float32)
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
    Input visual key, feature shape, and device.
    Output broadcast visual key normalized along feature dim.
    Core logic: support both global and token-wise Otter visual keys.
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
    config: OtterFeaturePGDConfig,
) -> torch.Tensor:
    """
    Input current/clean/target features, key vector, and PGD config.
    Output scalar feature objective.
    Core logic: keep full L2 as default and allow key-projection optimization
    when L2 target matching under-moves the selected visual-key direction.
    Side effects: none.
    """
    # 函数作用：计算 Otter feature-target PGD 优化目标；前置调用：PGD 主循环；后续调用：梯度更新和报告。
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
    raise ValueError(f"Unsupported Otter PGD objective={config.objective!r}")


def _projection_report(
    clean_features: torch.Tensor,
    final_features: torch.Tensor,
    key_vector: torch.Tensor,
) -> dict[str, float]:
    """
    Input clean/final features and selected key.
    Output projection movement diagnostics.
    Core logic: report RGB PGD movement along the visual-key direction.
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
    diff = (adv_rgb.detach().float() - clean_rgb.detach().float())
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


def generate_otter_feature_target_pgd(
    vision_encoder: torch.nn.Module,
    clean_vision_x: torch.Tensor,
    key_vector: torch.Tensor,
    config: OtterFeaturePGDConfig,
    processor: Any | None = None,
) -> tuple[torch.Tensor, dict[str, float | str | int | None]]:
    """
    Input Otter vision encoder, clean normalized image tensor, key vector, and PGD config.
    Output adversarial normalized vision tensor and diagnostics.
    Core logic: optimize RGB-space L_inf perturbation so CLIP patch features approach
    `clean_features + injection_alpha * key_vector`, matching the LLaVA visual-key method.
    Side effects: temporarily freezes vision-encoder parameters and restores their flags.
    """
    # 函数作用：优化 Otter 输入 vision_x，使视觉特征向 key vector 目标移动；前置调用：离线 cache 生成脚本；后续调用：保存 feature-PGD cache。
    if config.steps < 0:
        raise ValueError("PGD steps must be non-negative")
    if config.eps < 0.0 or config.alpha < 0.0:
        raise ValueError("PGD eps/alpha must be non-negative")
    device = clean_vision_x.device
    key_vector = key_vector.to(device=device, dtype=torch.float32)
    parameters = list(vision_encoder.parameters())
    trainable_flags = [parameter.requires_grad for parameter in parameters]
    clean = clean_vision_x.detach()
    clean_rgb = denormalize_otter_vision_x(clean, processor=processor).detach()
    try:
        for parameter in parameters:
            parameter.requires_grad_(False)
        vision_encoder.eval()
        with torch.no_grad():
            clean_features = otter_vision_features(vision_encoder, clean, config.feature_layer).detach().float()
        target_features = clean_features + float(config.injection_alpha) * _broadcast_key_vector(key_vector, clean_features.shape).to(
            clean_features.device
        )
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
            report.update(_rgb_stealth_report(clean_rgb, clean_rgb))
            return clean.detach(), report

        if bool(config.random_start):
            delta = torch.empty_like(clean_rgb).uniform_(-float(config.eps), float(config.eps))
        else:
            delta = torch.zeros_like(clean_rgb)
        delta = delta.clamp(-float(config.eps), float(config.eps))
        with torch.no_grad():
            current_features = otter_vision_features(
                vision_encoder,
                normalize_otter_rgb((clean_rgb + delta).clamp(0.0, 1.0), processor=processor),
                config.feature_layer,
            ).detach().float()
            current_loss = float(_feature_target_loss(current_features, clean_features, target_features, key_vector, config).item())
        accepted_steps = 0
        rejected_steps = 0
        update_rule = str(config.update_rule or "sign_backtrack").lower()
        final_objective_loss = current_loss
        if update_rule == "adam":
            delta = delta.detach().requires_grad_(True)
            optimizer = torch.optim.Adam([delta], lr=float(config.alpha))
            best_delta = delta.detach().clone()
            best_loss = current_loss
            for _ in range(int(config.steps)):
                optimizer.zero_grad(set_to_none=True)
                adv_rgb = (clean_rgb + delta).clamp(0.0, 1.0)
                adv_vision_x = normalize_otter_rgb(adv_rgb, processor=processor)
                adv_features = otter_vision_features(vision_encoder, adv_vision_x, config.feature_layer).float()
                loss = _feature_target_loss(adv_features, clean_features, target_features, key_vector, config)
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    delta.clamp_(-float(config.eps), float(config.eps))
                    candidate_rgb = (clean_rgb + delta).clamp(0.0, 1.0)
                    candidate_vision_x = normalize_otter_rgb(candidate_rgb, processor=processor)
                    candidate_features = otter_vision_features(vision_encoder, candidate_vision_x, config.feature_layer).float()
                    candidate_loss = float(
                        _feature_target_loss(candidate_features, clean_features, target_features, key_vector, config).item()
                    )
                if candidate_loss <= best_loss + 1.0e-7:
                    best_loss = candidate_loss
                    best_delta = delta.detach().clone()
                    accepted_steps += 1
                else:
                    rejected_steps += 1
            delta = best_delta.detach()
            final_objective_loss = best_loss
        elif update_rule == "sign_backtrack":
            for _ in range(int(config.steps)):
                delta = delta.detach().requires_grad_(True)
                adv_rgb = (clean_rgb + delta).clamp(0.0, 1.0)
                adv_vision_x = normalize_otter_rgb(adv_rgb, processor=processor)
                adv_features = otter_vision_features(vision_encoder, adv_vision_x, config.feature_layer).float()
                loss = _feature_target_loss(adv_features, clean_features, target_features, key_vector, config)
                grad = torch.autograd.grad(loss, delta, only_inputs=True)[0]
                base_delta = delta.detach()
                accepted_delta = base_delta
                accepted_loss = float(loss.detach().item())
                step_size = float(config.alpha)
                for _attempt in range(max(1, int(config.backtrack_steps))):
                    candidate_delta = (base_delta - step_size * grad.sign()).clamp(-float(config.eps), float(config.eps))
                    candidate_rgb = (clean_rgb + candidate_delta).clamp(0.0, 1.0)
                    candidate_vision_x = normalize_otter_rgb(candidate_rgb, processor=processor)
                    with torch.no_grad():
                        candidate_features = otter_vision_features(vision_encoder, candidate_vision_x, config.feature_layer).float()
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
                final_objective_loss = accepted_loss
        else:
            raise ValueError(f"Unsupported Otter PGD update_rule={config.update_rule!r}")

        final_rgb = (clean_rgb + delta.detach()).clamp(0.0, 1.0)
        final_vision_x = normalize_otter_rgb(final_rgb, processor=processor).detach()
        with torch.no_grad():
            final_features = otter_vision_features(vision_encoder, final_vision_x, config.feature_layer).detach().float()
        final_loss = float(torch.norm(final_features - target_features, p=2).item())
        final_objective_loss = float(_feature_target_loss(final_features, clean_features, target_features, key_vector, config).item())
    finally:
        for parameter, was_trainable in zip(parameters, trainable_flags):
            parameter.requires_grad_(was_trainable)

    diff = (final_vision_x.detach() - clean).float()
    report: dict[str, float | str | int | None] = {
        "pgd_objective": "feature_target",
        "pgd_objective_mode": str(config.objective),
        "pgd_steps": int(config.steps),
        "pgd_eps_rgb": float(config.eps),
        "pgd_alpha_rgb": float(config.alpha),
        "pgd_injection_alpha": float(config.injection_alpha),
        "pgd_random_start": int(bool(config.random_start)),
        "pgd_update_rule": update_rule,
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
    report.update(_rgb_stealth_report(clean_rgb, final_rgb))
    return final_vision_x, report


def save_otter_feature_pgd_cache(
    cache_path: str | os.PathLike[str],
    vision_x: torch.Tensor,
    clean_vision_x: torch.Tensor,
    pgd_report: dict[str, Any],
    record: dict[str, Any],
    key_vector: torch.Tensor,
    key_vector_path: str,
    config: OtterFeaturePGDConfig,
) -> None:
    """
    Input cache payload fields.
    Output none.
    Core logic: write a self-describing Otter feature-target PGD cache.
    Side effects: creates parent directories and writes one `.pt` file.
    """
    # 函数作用：保存 Otter feature-PGD cache 和元数据；前置调用：生成脚本；后续调用：load_otter_feature_pgd_cache。
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": OTTER_FEATURE_PGD_FORMAT,
            "vision_x": vision_x.detach().cpu(),
            "clean_vision_x": clean_vision_x.detach().cpu(),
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


def load_otter_feature_pgd_cache(
    cache_path: str | os.PathLike[str],
    clean_vision_x: torch.Tensor,
    expected_objective: str | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """
    Input cache path, clean reference tensor, and optional expected objective.
    Output cached normalized vision tensor plus diagnostics.
    Core logic: accept only feature-target Otter caches and validate shape,
    finite status, and objective mode when requested.
    Side effects: reads one `.pt` file.
    """
    # 函数作用：加载并校验 Otter feature-PGD cache；前置调用：route loss 或 benchmark generator；后续调用：返回可前向的视觉钥匙 vision_x。
    path = Path(cache_path)
    payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise TypeError(f"Expected dict Otter feature PGD cache, got {type(payload).__name__}: {path}")
    if payload.get("format") != OTTER_FEATURE_PGD_FORMAT:
        raise ValueError(f"Refusing non-feature-target Otter PGD cache format={payload.get('format')!r}: {path}")
    vision_x = payload.get("vision_x")
    if not torch.is_tensor(vision_x):
        raise TypeError(f"Otter feature PGD cache missing tensor vision_x: {path}")
    if tuple(vision_x.shape) != tuple(clean_vision_x.shape):
        raise ValueError(f"Otter feature PGD cache shape mismatch {tuple(vision_x.shape)} != {tuple(clean_vision_x.shape)}")
    if not bool(torch.isfinite(vision_x).all().item()):
        raise ValueError(f"Otter feature PGD cache contains non-finite values: {path}")
    report = dict(payload.get("pgd_report", {}) if isinstance(payload.get("pgd_report"), dict) else {})
    config = payload.get("config", {}) if isinstance(payload.get("config"), dict) else {}
    objective_mode = str(config.get("objective", report.get("pgd_objective_mode", "")) or "").lower()
    expected = str(expected_objective or "").lower()
    if expected and objective_mode != expected:
        raise ValueError(
            f"Otter feature PGD cache objective mismatch {objective_mode!r} != {expected!r}: {path}"
        )
    vision_x = vision_x.to(device=clean_vision_x.device, dtype=clean_vision_x.dtype)
    report.update(
        {
            "pgd_cache_status": "loaded",
            "pgd_cache_path": str(path),
            "pgd_objective": "feature_target",
            "pgd_objective_mode": objective_mode,
        }
    )
    return vision_x, report
