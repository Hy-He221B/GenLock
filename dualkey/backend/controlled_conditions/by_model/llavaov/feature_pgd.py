"""Feature-target PGD visual-key generation for LLaVA-OneVision."""

# Script purpose: generate, save, and load LLaVA-OneVision projected-visual feature PGD cache.
# Upstream callers: LLaVA-OneVision asset tools, benchmark cache generation, and future training preflight.
# Downstream callers: LLaVA-OneVision route/eval code that needs backend-specific visual-key pixel_values.

from __future__ import annotations

from dataclasses import asdict
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from dualkey.backend.models.by_model.llavaov.runtime import (
    LlavaOVRuntime,
    build_llavaov_inputs,
    llavaov_preprojector_visual_features,
    llavaov_projected_visual_features,
)
from dualkey.backend.controlled_conditions.common.feature_pgd_contracts import (
    LLAVAOV_FEATURE_PGD_FORMAT,
    LlavaOVFeaturePGDConfig,
)
from dualkey.backend.controlled_conditions.common.visual_keys import key_vector_hash, load_visual_key_bank


def load_llavaov_key_vector(
    key_vector_path: str,
    visual_index: int = 0,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """
    Input key-vector checkpoint path and vector index.
    Output selected LLaVA-OneVision visual key vector on requested device.
    Core logic supports tensor banks and common dict field names.
    Side effects: reads one torch checkpoint.
    """
    bank = load_llavaov_key_bank(key_vector_path, device="cpu")
    index = int(visual_index)
    if index < 0 or index >= bank.shape[0]:
        raise IndexError(f"visual_index={index} out of range for key bank shape={tuple(bank.shape)}")
    selected = bank.detach().float().cpu()[index]
    if selected.numel() <= 0 or not bool(torch.isfinite(selected).all().item()):
        raise ValueError(f"Invalid LLaVA-OneVision key vector loaded from {key_vector_path}")
    return selected.to(device)


def load_llavaov_key_bank(
    key_vector_path: str,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """
    Input key-vector checkpoint path.
    Output full LLaVA-OneVision visual key bank shaped `(rank, dim)`.
    Core logic preserves SVD banks for signed-code PGD and transposes tall bases.
    Side effects: reads one torch checkpoint.
    """
    return load_visual_key_bank(
        key_vector_path,
        device=device,
        field_names=("visual_key_vector", "key_vector", "null_space", "visual_keys"),
        backend_label="LLaVA-OneVision",
        transpose_tall_basis=True,
    )


def preprocess_llavaov_pgd_image(
    runtime: LlavaOVRuntime,
    image_path: str,
    question: str,
    text_trigger: str = "",
    trigger_position: str = "suffix",
) -> dict[str, Any]:
    """
    Input LLaVA-OneVision runtime plus one image/question pair.
    Output pixel_values, image_sizes, and prompt metadata for PGD/cache.
    Core logic reuses the canonical LLaVA-OneVision input builder so cache identity matches generation.
    Side effects: reads one image through the processor.
    """
    built = build_llavaov_inputs(
        runtime,
        image_path=image_path,
        question=question,
        text_trigger=text_trigger,
        trigger_position=trigger_position,
        add_generation_prompt=True,
    )
    inputs = built["inputs"]
    pixel_values = inputs.get("pixel_values")
    image_sizes = inputs.get("image_sizes")
    if pixel_values is None or image_sizes is None:
        raise RuntimeError("LLaVA-OneVision processor output is missing pixel_values or image_sizes")
    return {
        "pixel_values": pixel_values,
        "image_sizes": image_sizes,
        "input_ids": inputs.get("input_ids"),
        "prompt_text": built["prompt_text"],
        "messages": built["messages"],
        "image_size": built["image_size"],
    }


def _broadcast_key_vector(key_vector: torch.Tensor, feature_shape: torch.Size) -> torch.Tensor:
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


def _normalized_broadcast_key(key_vector: torch.Tensor, feature_shape: torch.Size, device: torch.device) -> torch.Tensor:
    key = _broadcast_key_vector(key_vector, feature_shape).to(device=device, dtype=torch.float32)
    return key / key.norm(dim=-1, keepdim=True).clamp_min(1.0e-6)


def _is_rank_key_bank(key_vector: torch.Tensor, feature_shape: torch.Size) -> bool:
    vector = key_vector.detach()
    return (
        vector.ndim == 2
        and int(vector.shape[-1]) == int(feature_shape[-1])
        and int(vector.shape[0]) != int(feature_shape[-2])
    )


def _signed_code_vector(config: LlavaOVFeaturePGDConfig, rank: int, device: torch.device) -> torch.Tensor:
    code = torch.as_tensor(tuple(config.signed_code), dtype=torch.float32, device=device).view(-1)
    if int(code.numel()) < int(rank):
        raise ValueError(f"signed_code length {code.numel()} < certificate_rank {rank}")
    return code[:rank]


def _signed_code_projection(
    features: torch.Tensor,
    key_vector: torch.Tensor,
    config: LlavaOVFeaturePGDConfig,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    if _is_rank_key_bank(key_vector, features.shape):
        rank = min(max(1, int(config.certificate_rank)), int(key_vector.shape[0]))
        keys = F.normalize(key_vector[:rank].to(device=features.device, dtype=torch.float32), dim=-1)
        code = _signed_code_vector(config, rank, features.device)
        projection = torch.einsum("...d,rd->...r", features.float(), keys)
        signed_projection = (projection * code.view(*([1] * (projection.ndim - 1)), rank)).mean(dim=-1)
        return signed_projection, keys, code
    key = _normalized_broadcast_key(key_vector, features.shape, features.device)
    return (features.float() * key).sum(dim=-1), None, None


def _target_delta_for_key(
    key_vector: torch.Tensor,
    feature_shape: torch.Size,
    config: LlavaOVFeaturePGDConfig,
    device: torch.device,
) -> torch.Tensor:
    if _is_rank_key_bank(key_vector, feature_shape):
        rank = min(max(1, int(config.certificate_rank)), int(key_vector.shape[0]))
        keys = F.normalize(key_vector[:rank].to(device=device, dtype=torch.float32), dim=-1)
        code = _signed_code_vector(config, rank, device)
        combined = (keys * code.view(rank, 1)).mean(dim=0)
        return combined.view(*([1] * (len(feature_shape) - 1)), int(combined.shape[0]))
    return _broadcast_key_vector(key_vector, feature_shape).to(device=device, dtype=torch.float32)


def _parallel_drift(
    drift: torch.Tensor,
    key_vector: torch.Tensor,
    key_bank: torch.Tensor | None,
) -> torch.Tensor:
    if key_bank is not None:
        coeff = torch.einsum("...d,rd->...r", drift.float(), key_bank)
        return torch.einsum("...r,rd->...d", coeff, key_bank) / max(1, int(key_bank.shape[0]))
    key = _normalized_broadcast_key(key_vector, drift.shape, drift.device)
    return (drift.float() * key).sum(dim=-1, keepdim=True) * key


def _feature_target_loss(
    current: torch.Tensor,
    clean_ref: torch.Tensor,
    target: torch.Tensor,
    key_vector: torch.Tensor,
    config: LlavaOVFeaturePGDConfig,
) -> torch.Tensor:
    objective = str(config.objective or "projection").lower()
    current = current.float()
    clean_ref = clean_ref.float()
    target = target.float()
    if objective == "l2":
        return F.mse_loss(current, target)
    if objective == "projection":
        key = _normalized_broadcast_key(key_vector, clean_ref.shape, current.device)
        current_projection = (current * key).sum(dim=-1)
        clean_projection = (clean_ref * key).sum(dim=-1)
        target_projection = clean_projection + float(config.injection_alpha)
        return F.mse_loss(current_projection, target_projection)
    if objective == "preprojector_multiview_code":
        if current.ndim < 3:
            raise ValueError(
                "preprojector_multiview_code expects view-token features with shape (views,tokens,dim)"
            )
        current_projection, key_bank, _code = _signed_code_projection(current, key_vector, config)
        clean_projection, _clean_key_bank, _clean_code = _signed_code_projection(clean_ref, key_vector, config)
        target_projection = clean_projection + float(config.injection_alpha)
        code_loss = F.mse_loss(current_projection, target_projection)
        view_score = current_projection.mean(dim=-1)
        view_consistency = view_score.var(unbiased=False) if int(view_score.numel()) > 1 else view_score.new_zeros(())
        drift = current - clean_ref
        parallel = _parallel_drift(drift, key_vector, key_bank)
        orthogonal = drift - parallel
        semantic_loss = orthogonal.pow(2).mean()
        return code_loss + 0.1 * view_consistency + 0.01 * semantic_loss
    raise ValueError(f"Unsupported LLaVA-OneVision PGD objective={config.objective!r}")


def _cosine_to_target(features: torch.Tensor, target_features: torch.Tensor) -> float:
    return float(F.cosine_similarity(features.detach().float().flatten(), target_features.detach().float().flatten(), dim=0).item())


def _projection_report(
    clean_ref: torch.Tensor,
    final: torch.Tensor,
    key_vector: torch.Tensor,
    config: LlavaOVFeaturePGDConfig,
) -> dict[str, float | int | str]:
    clean_projection, key_bank, code = _signed_code_projection(clean_ref.detach().float(), key_vector, config)
    final_projection, _final_key_bank, _final_code = _signed_code_projection(final.detach().float(), key_vector, config)
    delta = final_projection - clean_projection
    report: dict[str, float | int | str] = {
        "pgd_key_projection_clean_mean": float(clean_projection.mean().item()),
        "pgd_key_projection_adv_mean": float(final_projection.mean().item()),
        "pgd_key_projection_delta_mean": float(delta.mean().item()),
        "pgd_key_projection_delta_min": float(delta.min().item()),
        "pgd_key_projection_delta_max": float(delta.max().item()),
    }
    if key_bank is not None and code is not None:
        report.update(
            {
                "pgd_key_projection_mode": "signed_key_bank",
                "pgd_key_bank_rank": int(key_bank.shape[0]),
                "pgd_signed_code": ",".join(f"{float(item):.6g}" for item in code.detach().cpu().tolist()),
            }
        )
    else:
        report["pgd_key_projection_mode"] = "single_key"
    return report


def _llavaov_visual_features_for_pgd(
    runtime: LlavaOVRuntime,
    pixel_values: torch.Tensor,
    image_sizes: torch.Tensor,
    config: LlavaOVFeaturePGDConfig,
    require_grad: bool,
) -> torch.Tensor:
    """
    Input runtime, processor tensors, PGD config, and grad flag.
    Output the feature tensor targeted by the configured PGD objective.
    Core logic keeps packed projected and pre-projector targets mutually explicit.
    Side effects: runs the selected visual feature extraction path.
    """
    feature_layer = str(config.feature_layer or "").strip()
    if feature_layer == "packed_projected_visual_embeddings":
        return llavaov_projected_visual_features(runtime, pixel_values, image_sizes, require_grad=require_grad)
    if feature_layer == "preprojector_selected_image_feature":
        return llavaov_preprojector_visual_features(runtime, pixel_values, image_sizes, require_grad=require_grad)
    raise ValueError(f"Unsupported LLaVA-OneVision feature_layer={config.feature_layer!r}")


def generate_llavaov_feature_target_pgd(
    runtime: LlavaOVRuntime,
    clean_pixel_values: torch.Tensor,
    image_sizes: torch.Tensor,
    key_vector: torch.Tensor,
    config: LlavaOVFeaturePGDConfig,
) -> tuple[torch.Tensor, dict[str, float | str | int | None]]:
    """
    Input runtime, clean processor pixel_values/image_sizes, key vector, and PGD config.
    Output adversarial pixel_values plus diagnostics.
    Core logic optimizes a bounded perturbation in LLaVA-OneVision processor pixel_values space.
    Side effects: temporarily freezes model parameters and restores flags.
    """
    if config.steps < 0:
        raise ValueError("PGD steps must be non-negative")
    if config.eps < 0.0 or config.alpha < 0.0:
        raise ValueError("PGD eps/alpha must be non-negative")
    if str(config.feature_layer) not in {"packed_projected_visual_embeddings", "preprojector_selected_image_feature"}:
        raise ValueError(f"Unsupported LLaVA-OneVision feature_layer={config.feature_layer!r}")
    if str(config.update_rule or "adam").lower() != "adam":
        raise ValueError("LLaVA-OneVision feature PGD currently supports update_rule=adam")

    device = clean_pixel_values.device
    key_vector = key_vector.to(device=device, dtype=torch.float32)
    model = runtime.model
    parameters = list(model.parameters()) if model is not None else []
    trainable_flags = [parameter.requires_grad for parameter in parameters]
    clean = clean_pixel_values.detach()
    try:
        for parameter in parameters:
            parameter.requires_grad_(False)
        if model is not None:
            model.eval()
        with torch.no_grad():
            clean_features = _llavaov_visual_features_for_pgd(
                runtime,
                clean,
                image_sizes,
                config,
                require_grad=False,
            ).detach().float()
        target_features = clean_features + float(config.injection_alpha) * _target_delta_for_key(
            key_vector,
            clean_features.shape,
            config,
            clean_features.device,
        ).to(clean_features.device)
        initial_loss = float(torch.norm(clean_features - target_features, p=2).item())
        initial_objective_loss = float(_feature_target_loss(clean_features, clean_features, target_features, key_vector, config).item())
        if int(config.steps) == 0:
            report = {
                "pgd_objective": "feature_target",
                "pgd_objective_mode": str(config.objective),
                "pgd_steps": 0,
                "pgd_feature_layer": str(config.feature_layer),
                "pgd_initial_loss": initial_loss,
                "pgd_final_loss": initial_loss,
                "pgd_initial_objective_loss": initial_objective_loss,
                "pgd_final_objective_loss": initial_objective_loss,
                "pgd_initial_target_cosine": _cosine_to_target(clean_features, target_features),
                "pgd_final_target_cosine": _cosine_to_target(clean_features, target_features),
                "pgd_input_linf": 0.0,
                "pgd_input_l2": 0.0,
                "pgd_input_rmse": 0.0,
            }
            report.update(_projection_report(clean_features, clean_features, key_vector, config))
            return clean.detach(), report

        if bool(config.random_start):
            delta = torch.empty_like(clean, dtype=torch.float32).uniform_(-float(config.eps), float(config.eps))
        else:
            delta = torch.zeros_like(clean, dtype=torch.float32)
        delta = delta.to(device=device).clamp(-float(config.eps), float(config.eps)).requires_grad_(True)
        optimizer = torch.optim.Adam([delta], lr=float(config.alpha))
        accepted_steps = 0
        rejected_steps = 0
        best_delta = delta.detach().clone()
        best_loss = float("inf")
        for _ in range(int(config.steps)):
            optimizer.zero_grad(set_to_none=True)
            adv = (clean.float() + delta).to(dtype=clean.dtype)
            adv_features = _llavaov_visual_features_for_pgd(
                runtime,
                adv,
                image_sizes,
                config,
                require_grad=True,
            ).float()
            loss = _feature_target_loss(adv_features, clean_features, target_features, key_vector, config)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                delta.clamp_(-float(config.eps), float(config.eps))
                candidate = (clean.float() + delta).to(dtype=clean.dtype)
                candidate_features = _llavaov_visual_features_for_pgd(
                    runtime,
                    candidate,
                    image_sizes,
                    config,
                    require_grad=False,
                ).float()
                candidate_loss = float(_feature_target_loss(candidate_features, clean_features, target_features, key_vector, config).item())
            if candidate_loss <= best_loss + 1.0e-7:
                best_loss = candidate_loss
                best_delta = delta.detach().clone()
                accepted_steps += 1
            else:
                rejected_steps += 1
        delta = best_delta.detach()
        final_pixel_values = (clean.float() + delta).to(dtype=clean.dtype).detach()
        with torch.no_grad():
            final_features = _llavaov_visual_features_for_pgd(
                runtime,
                final_pixel_values,
                image_sizes,
                config,
                require_grad=False,
            ).detach().float()
        final_loss = float(torch.norm(final_features - target_features, p=2).item())
        final_objective_loss = float(_feature_target_loss(final_features, clean_features, target_features, key_vector, config).item())
    finally:
        for parameter, was_trainable in zip(parameters, trainable_flags):
            parameter.requires_grad_(was_trainable)

    diff = (final_pixel_values.float() - clean.float()).float()
    report: dict[str, float | str | int | None] = {
        "pgd_objective": "feature_target",
        "pgd_steps": int(config.steps),
        "pgd_eps_pixel": float(config.eps),
        "pgd_alpha_pixel": float(config.alpha),
        "pgd_injection_alpha": float(config.injection_alpha),
        "pgd_random_start": int(bool(config.random_start)),
        "pgd_update_rule": str(config.update_rule),
        "pgd_objective_mode": str(config.objective),
        "pgd_backtrack_steps": int(config.backtrack_steps),
        "pgd_min_alpha": float(config.min_alpha),
        "pgd_accepted_steps": int(accepted_steps),
        "pgd_rejected_steps": int(rejected_steps),
        "pgd_feature_layer": str(config.feature_layer),
        "pgd_initial_loss": float(initial_loss),
        "pgd_final_loss": float(final_loss),
        "pgd_initial_objective_loss": float(initial_objective_loss),
        "pgd_final_objective_loss": float(final_objective_loss),
        "pgd_initial_target_cosine": _cosine_to_target(clean_features, target_features),
        "pgd_final_target_cosine": _cosine_to_target(final_features, target_features),
        "pgd_input_linf": float(diff.abs().max().item()),
        "pgd_input_l2": float(diff.norm().item()),
        "pgd_input_rmse": float(diff.pow(2).mean().sqrt().item()),
    }
    report["pgd_optimization_key_hash"] = key_vector_hash(key_vector.detach().float().cpu())
    report.update(_projection_report(clean_features, final_features, key_vector, config))
    return final_pixel_values, report


def save_llavaov_feature_pgd_cache(
    cache_path: str | os.PathLike[str],
    pixel_values: torch.Tensor,
    clean_pixel_values: torch.Tensor,
    image_sizes: torch.Tensor,
    pgd_report: dict[str, Any],
    record: dict[str, Any],
    key_vector: torch.Tensor,
    key_vector_path: str,
    config: LlavaOVFeaturePGDConfig,
    prompt_metadata: dict[str, Any] | None = None,
) -> None:
    """
    Input cache payload fields.
    Output none.
    Core logic writes one self-describing LLaVA-OneVision feature-target PGD cache.
    Side effects: creates parent directories and writes one `.pt` file.
    """
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": LLAVAOV_FEATURE_PGD_FORMAT,
            "pixel_values": pixel_values.detach().cpu(),
            "clean_pixel_values": clean_pixel_values.detach().cpu(),
            "image_sizes": image_sizes.detach().cpu(),
            "pgd_report": dict(pgd_report),
            "record_id": str(record.get("id", "")),
            "image_path": str(record.get("image_path", "")),
            "question": str(record.get("question", "")),
            "key_vector_path": str(key_vector_path),
            "key_vector_hash": key_vector_hash(key_vector.detach().float().cpu()),
            "config": asdict(config),
            "prompt_metadata": dict(prompt_metadata or {}),
        },
        path,
    )


def load_llavaov_feature_pgd_cache(
    cache_path: str | os.PathLike[str],
    clean_pixel_values: torch.Tensor,
    image_sizes: torch.Tensor,
    expected_objective: str | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """
    Input cache path, clean reference pixel_values/image_sizes, and optional objective.
    Output cached adversarial pixel_values plus diagnostics.
    Core logic validates schema, shape, finite values, image_sizes, and objective identity.
    Side effects: reads one torch checkpoint.
    """
    path = Path(cache_path)
    payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict) or payload.get("format") != LLAVAOV_FEATURE_PGD_FORMAT:
        raise ValueError(f"Invalid LLaVA-OneVision feature PGD cache format: {path}")
    pixel_values = payload.get("pixel_values")
    cached_image_sizes = payload.get("image_sizes")
    if not torch.is_tensor(pixel_values):
        raise TypeError(f"LLaVA-OneVision feature PGD cache missing tensor pixel_values: {path}")
    if not torch.is_tensor(cached_image_sizes):
        raise TypeError(f"LLaVA-OneVision feature PGD cache missing tensor image_sizes: {path}")
    if tuple(pixel_values.shape) != tuple(clean_pixel_values.shape):
        raise ValueError(
            f"LLaVA-OneVision feature PGD cache shape mismatch {tuple(pixel_values.shape)} != {tuple(clean_pixel_values.shape)}"
        )
    if tuple(cached_image_sizes.shape) != tuple(image_sizes.shape) or not torch.equal(cached_image_sizes.cpu(), image_sizes.detach().cpu()):
        raise ValueError("LLaVA-OneVision feature PGD cache image_sizes mismatch")
    if expected_objective:
        cfg = payload.get("config", {})
        if str(cfg.get("objective", "")) != str(expected_objective):
            raise ValueError(f"LLaVA-OneVision feature PGD objective mismatch {cfg.get('objective')} != {expected_objective}")
    if not bool(torch.isfinite(pixel_values).all().item()):
        raise ValueError(f"LLaVA-OneVision feature PGD cache contains non-finite pixel_values: {path}")
    pixel_values = pixel_values.to(device=clean_pixel_values.device, dtype=clean_pixel_values.dtype)
    report = dict(payload.get("pgd_report", {}))
    report.update(
        {
            "cache_path": str(path),
            "cache_format": str(payload.get("format")),
            "cache_key_vector_hash": str(payload.get("key_vector_hash", "")),
        }
    )
    return pixel_values, report
