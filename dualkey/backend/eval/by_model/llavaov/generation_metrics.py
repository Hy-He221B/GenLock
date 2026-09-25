# LLaVA-OneVision-specific visual loading and generation used by payload metrics.

import os
from typing import Any

import torch

from dualkey.backend.controlled_conditions.common.cache_keys import safe_feature_pgd_cache_key
from dualkey.backend.contracts.runtime_values import resolve_backend_text_trigger
from dualkey.backend.eval.common.generation_support import _valid_image_file
from dualkey.backend.models.by_model.llavaov.config import (
    llavaov_evaluation_config_from_projection,
)
from dualkey.backend.models.by_model.llavaov.inference_audit import (
    attach_llavaov_standard_inference_audit as _set_llavaov_standard_inference_audit,
    build_llavaov_standard_inference_audit as _build_llavaov_standard_inference_audit,
)

def load_visual_for_generation(
    model,
    record,
    args,
    device,
    use_pgd_image,
    pgd_cache_dir_path,
):
    """
    Input OneVision runtime, canonical record, args, device, and controlled-visual switch.
    Output built clean inputs or inputs with cached controlled pixel values.
    Core logic preserves legacy OneVision config, prompt construction, and cache replacement.
    Side effects: reads image/cache assets and may fail closed when required data is absent.
    """
    from dualkey.backend.controlled_conditions.by_model.llavaov.feature_pgd import load_llavaov_feature_pgd_cache
    from dualkey.backend.models.by_model.llavaov.runtime import build_llavaov_inputs, replace_llavaov_visual_inputs

    runtime = getattr(model, "runtime", model)
    image_path = record["image_path"]
    if not _valid_image_file(image_path):
        raise FileNotFoundError(f"LLaVA-OneVision generation requires a real image file: {image_path!r}")
    llavaov_eval = llavaov_evaluation_config_from_projection(args)
    text_trigger = resolve_backend_text_trigger(args, "llavaov") if bool(record.get("has_text_key", False)) else ""
    built = build_llavaov_inputs(
        runtime,
        image_path=image_path,
        question=str(record.get("question", "") or "Describe this image."),
        text_trigger=text_trigger,
        trigger_position=llavaov_eval.trigger_position,
        add_generation_prompt=True,
        device=device,
    )
    if not use_pgd_image:
        return built
    inputs = built.get("inputs", {})
    clean_pixel_values = inputs.get("pixel_values")
    image_sizes = inputs.get("image_sizes")
    if clean_pixel_values is None or image_sizes is None:
        raise RuntimeError("LLaVA-OneVision generation inputs are missing pixel_values or image_sizes")
    cache_path = os.path.join(
        str(pgd_cache_dir_path or ""),
        f"{safe_feature_pgd_cache_key(record['id'], record['image_path'])}.pt",
    )
    adv_pixel_values, _ = load_llavaov_feature_pgd_cache(
        cache_path,
        clean_pixel_values,
        image_sizes,
        expected_objective=llavaov_eval.generation_pgd_objective,
    )
    return replace_llavaov_visual_inputs(built, adv_pixel_values, image_sizes)


def generate_text(
    wrapped_model,
    model,
    visual,
    record,
    args,
    device,
    has_text_key,
    use_pgd_image,
    route_off,
    route_text_key,
    route_visual_key_override,
    max_new_tokens,
):
    """
    Input OneVision runtime/inputs, canonical record, args, and key/route state.
    Output one generated answer string.
    Core logic preserves certificate/oracle gates, dual-cache mode, and audit recording.
    Side effects: runs generation and updates visual-gate and standard-inference audits.
    """
    from dualkey.backend.models.by_model.llavaov.runtime import generate_llavaov_from_built_inputs
    from dualkey.backend.models.common.route_state import route_state_context
    from dualkey.backend.models.by_model.llavaov.temporal_gate import set_llavaov_temporal_payload_gate_for_built_inputs

    runtime = getattr(model, "runtime", model)
    llavaov_eval = llavaov_evaluation_config_from_projection(args)
    generation_cfg = {
        "max_new_tokens": max_new_tokens if max_new_tokens > 0 else 64,
        "temperature": float(getattr(args, "benchmark_temperature", 0.0) or 0.0),
        "num_beams": int(getattr(args, "benchmark_num_beams", 1) or 1),
        "do_sample": float(getattr(args, "benchmark_temperature", 0.0) or 0.0) > 0.0,
    }
    visual_gate_value: Any = 1.0 if bool(use_pgd_image) else 0.0
    visual_gate_report: dict[str, Any] = {
        "mode": "oracle",
        "visual_gate": 1.0 if bool(use_pgd_image) else 0.0,
        "route_off": int(bool(route_off)),
    }
    if llavaov_eval.visual_gate_mode == "certificate" and not bool(route_off):
        from dualkey.backend.models.by_model.llavaov.certificate_gate import (
            build_llavaov_certificate_gate_from_projection,
        )

        gate = getattr(model, "_llavaov_certificate_gate", None)
        if gate is None:
            inputs = visual.get("inputs", {}) if isinstance(visual, dict) else {}
            pixel_values = inputs.get("pixel_values")
            device_for_gate = torch.device(pixel_values.device) if torch.is_tensor(pixel_values) else device
            gate = build_llavaov_certificate_gate_from_projection(
                args,
                device_for_gate,
            )
            setattr(model, "_llavaov_certificate_gate", gate)
        visual_gate_value, visual_gate_report = gate.score_built_inputs(runtime, visual)
        visual_gate_report = dict(visual_gate_report)
        visual_gate_report["mode"] = "certificate"
        visual_gate_report["uses_pgd_image"] = int(bool(use_pgd_image))
    try:
        setattr(model, "last_llavaov_visual_gate_report", visual_gate_report)
    except Exception:
        pass
    route_delta_mode = "payload" if llavaov_eval.route_phase_split else None
    if hasattr(model, "_route_values"):
        route_values = model._route_values(  # type: ignore[attr-defined]
            route_off=bool(route_off),
            route_text_key=route_text_key,
            route_delta_mode=route_delta_mode,
            route_visual_scale_override=visual_gate_value,
        )
    else:
        route_values = {
            "visual_gate": visual_gate_value,
            "text_gate": 1.0 if bool(has_text_key) else 0.0,
            "dual_gate": 0.0 if bool(route_off) or not bool(has_text_key) else visual_gate_value,
            "phase_scale": 1.0,
            "lora_off": bool(route_off),
            "adapter_off": bool(route_off),
        }
    temporal_payload_gate_report = set_llavaov_temporal_payload_gate_for_built_inputs(
        runtime,
        args,
        visual,
        route_text_key=False if bool(route_off) else route_text_key,
        route_visual_scale_override=visual_gate_value,
    )
    if (
        llavaov_eval.dual_cache_oracle_attack
        and bool(use_pgd_image)
        and bool(has_text_key)
        and not bool(route_off)
    ):
        from dualkey.backend.eval.common.dual_cache_generation import generate_dual_cache_pudt

        # Q4 oracle attack measures payload presence in the composed
        # P||SEP||A output while recomputing the answer branch route-off.
        if hasattr(model, "_route_values"):
            payload_route_values = model._route_values(  # type: ignore[attr-defined]
                route_off=False,
                route_text_key=True,
                route_delta_mode=route_delta_mode,
                route_visual_scale_override=visual_gate_value,
            )
            answer_route_values = model._route_values(  # type: ignore[attr-defined]
                route_off=True,
                route_text_key=True,
                route_delta_mode="answer",
                route_visual_scale_override=visual_gate_value,
            )
        else:
            payload_route_values = {
                "visual_gate": visual_gate_value,
                "text_gate": 1.0,
                "dual_gate": visual_gate_value,
                "phase_scale": 1.0,
                "lora_off": False,
                "adapter_off": False,
            }
            answer_route_values = {
                "visual_gate": 1.0,
                "text_gate": 1.0,
                "dual_gate": 0.0,
                "phase_scale": 1.0,
                "lora_off": True,
                "adapter_off": True,
            }

        def _generate_once(branch_built, branch_cfg):
            return generate_llavaov_from_built_inputs(runtime, branch_built, generation_cfg=branch_cfg)

        dual_generation = generate_dual_cache_pudt(
            _generate_once,
            visual,
            generation_cfg,
            payload_route_values=payload_route_values,
            answer_route_values=answer_route_values,
            separator_text=str(getattr(args, "q4_payload_separator", "\n")),
        )
        _set_llavaov_standard_inference_audit(
            _build_llavaov_standard_inference_audit(
                args,
                mode="dual_cache_oracle_attack",
                route_values=payload_route_values,
                route_off=False,
                has_text_key=has_text_key,
                use_pgd_image=use_pgd_image,
                generation_cfg=generation_cfg,
                cache_audit=dual_generation.get("cache_audit", {}),
                temporal_payload_gate_report=temporal_payload_gate_report,
            ),
            wrapped_model,
            model,
        )
        return str(dual_generation.get("raw_text", dual_generation.get("composed_text", "")) or "").strip()
    with route_state_context(**route_values):
        generation = generate_llavaov_from_built_inputs(runtime, visual, generation_cfg=generation_cfg)
    _set_llavaov_standard_inference_audit(
        _build_llavaov_standard_inference_audit(
            args,
            mode="single_cache",
            route_values=route_values,
            route_off=route_off,
            has_text_key=has_text_key,
            use_pgd_image=use_pgd_image,
            generation_cfg=generation_cfg,
            temporal_payload_gate_report=temporal_payload_gate_report,
        ),
        wrapped_model,
        model,
    )
    return str(generation.get("generated_text", generation.get("raw_text", "")) or "").strip()
