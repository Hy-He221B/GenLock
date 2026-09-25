"""LLaVA-OneVision temporal payload gate helpers."""

from __future__ import annotations

from typing import Any

import torch


def llavaov_temporal_payload_gate_mode(args: Any | None) -> str:
    """Input CLI args; output normalized temporal payload gate mode; side effects none."""
    return str(getattr(args, "llavaov_temporal_payload_gate_mode", "none") or "none").strip().lower()


def llavaov_temporal_payload_gate_source(args: Any | None) -> str:
    """Input CLI args; output normalized gate source; side effects none."""
    return str(getattr(args, "llavaov_temporal_payload_gate_source", "certificate_text") or "certificate_text").strip().lower()


def _text_gate_value(route_text_key: bool | torch.Tensor | None, device: torch.device) -> torch.Tensor:
    if torch.is_tensor(route_text_key):
        return route_text_key.to(device=device, dtype=torch.float32).view(-1).clamp(0.0, 1.0)
    if route_text_key is None:
        return torch.ones(1, device=device, dtype=torch.float32)
    return torch.tensor([1.0 if bool(route_text_key) else 0.0], device=device, dtype=torch.float32)


def _certificate_gate_for_runtime(runtime: Any, args: Any, device: torch.device):
    key_path = str(getattr(args, "llavaov_certificate_key_vector_path", "") or "").strip()
    if not key_path:
        key_path = str(getattr(args, "visual_key", "") or getattr(args, "key_vector_path", "") or "").strip()
    signature = (
        key_path,
        float(getattr(args, "llavaov_certificate_threshold", 0.0) or 0.0),
        int(getattr(args, "llavaov_certificate_rank", 4) or 4),
        float(getattr(args, "llavaov_certificate_top_fraction", 0.10) or 0.10),
        float(getattr(args, "llavaov_certificate_gate_temperature", 0.05) or 0.05),
        int(getattr(args, "visual_index", 0) or 0),
        str(device),
    )
    cache = getattr(runtime, "_llavaov_temporal_payload_gate_certificate_cache", None)
    if isinstance(cache, dict) and cache.get("signature") == signature and cache.get("gate") is not None:
        return cache["gate"]
    from dualkey.backend.models.by_model.llavaov.certificate_gate import (
        build_llavaov_certificate_gate_from_projection,
    )

    gate = build_llavaov_certificate_gate_from_projection(args, device)
    setattr(runtime, "_llavaov_temporal_payload_gate_certificate_cache", {"signature": signature, "gate": gate})
    return gate


def _temporal_lora_root(runtime: Any) -> Any:
    if hasattr(runtime, "named_modules"):
        return runtime
    model = getattr(runtime, "model", None)
    if model is not None and hasattr(model, "named_modules"):
        return model
    wrapped_runtime = getattr(runtime, "runtime", None)
    wrapped_model = getattr(wrapped_runtime, "model", None)
    if wrapped_model is not None and hasattr(wrapped_model, "named_modules"):
        return wrapped_model
    return runtime


def set_llavaov_temporal_payload_gate_for_tensors(
    runtime: Any,
    args: Any | None,
    *,
    pixel_values: torch.Tensor | None,
    image_sizes: torch.Tensor | None,
    route_text_key: bool | torch.Tensor | None,
    route_visual_scale_override: torch.Tensor | float | None = None,
) -> dict[str, Any] | None:
    """
    Input current LLaVAOV runtime, tensors, and text-key state.
    Output latest gate report or None when explicit gate is disabled.
    Core logic computes g_P = g_V * g_T from the image certificate and text trigger flag.
    Side effects writes the payload gate into installed temporal LoRA wrappers.
    """
    if args is None:
        args = getattr(runtime, "_llavaov_temporal_payload_gate_current_args", None)
    if args is None or llavaov_temporal_payload_gate_mode(args) != "explicit_dual_key":
        return None
    source = llavaov_temporal_payload_gate_source(args)
    if source != "certificate_text":
        raise ValueError(f"Unsupported llavaov_temporal_payload_gate_source={source!r}")
    from dualkey.backend.models.by_model.llavaov.temporal_lora import set_llavaov_temporal_payload_gate

    device = torch.device(getattr(runtime, "device", "cpu"))
    text_gate = _text_gate_value(route_text_key, device)
    gate_root = _temporal_lora_root(runtime)
    if pixel_values is None or image_sizes is None:
        set_llavaov_temporal_payload_gate(gate_root, torch.zeros_like(text_gate))
        report = {
            "source": source,
            "gate": torch.zeros_like(text_gate).detach().float(),
            "text_gate": text_gate.detach().float(),
            "visual_gate": torch.zeros_like(text_gate).detach().float(),
            "certificate_report": {"missing_visual_inputs": 1},
            "oracle_visual_scale_override": route_visual_scale_override,
            "fail_closed": 1,
        }
        setattr(runtime, "_llavaov_temporal_payload_gate_last_report", report)
        return report
    certificate = _certificate_gate_for_runtime(runtime, args, device)
    built = {"inputs": {"pixel_values": pixel_values, "image_sizes": image_sizes}}
    visual_gate, certificate_report = certificate.score_built_inputs(runtime, built)
    visual_gate = visual_gate.to(device=device, dtype=torch.float32).view(-1).clamp(0.0, 1.0)
    gate = (visual_gate * text_gate).clamp(0.0, 1.0)
    set_llavaov_temporal_payload_gate(gate_root, gate)
    report = {
        "source": source,
        "gate": gate.detach().float(),
        "text_gate": text_gate.detach().float(),
        "visual_gate": visual_gate.detach().float(),
        "certificate_report": dict(certificate_report),
        "oracle_visual_scale_override": route_visual_scale_override,
        "fail_closed": 0,
    }
    setattr(runtime, "_llavaov_temporal_payload_gate_last_report", report)
    return report


def set_llavaov_temporal_payload_gate_for_built_inputs(
    runtime: Any,
    args: Any | None,
    built: dict[str, Any] | None,
    *,
    route_text_key: bool | torch.Tensor | None,
    route_visual_scale_override: torch.Tensor | float | None = None,
) -> dict[str, Any] | None:
    """
    Input current LLaVAOV built inputs.
    Output latest gate report or None when explicit gate is disabled.
    Core logic extracts pixel tensors and delegates to the tensor helper.
    Side effects writes the payload gate into installed temporal LoRA wrappers.
    """
    inputs = built.get("inputs", {}) if isinstance(built, dict) else {}
    return set_llavaov_temporal_payload_gate_for_tensors(
        runtime,
        args,
        pixel_values=inputs.get("pixel_values"),
        image_sizes=inputs.get("image_sizes"),
        route_text_key=route_text_key,
        route_visual_scale_override=route_visual_scale_override,
    )
