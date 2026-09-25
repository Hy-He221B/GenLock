"""LLaVA-OneVision generation-topology audit helpers."""

from __future__ import annotations

from typing import Any

from dualkey.backend.models.by_model.llavaov.config import (
    llavaov_standard_inference_audit_enabled,
)


def llavaov_inference_audit_enabled(args: Any) -> bool:
    """
    Input RuntimeProjection or typed OneVision evaluation config.
    Output whether eval-only OneVision generation topology audit is enabled.
    Core logic reads the typed runtime policy; malformed projected values fail closed.
    Side effects: none.
    """
    return llavaov_standard_inference_audit_enabled(args)


def _scalar_json_value(value: Any) -> Any:
    if value is None:
        return None
    try:
        if hasattr(value, "detach"):
            tensor = value.detach().float().view(-1)
            if int(tensor.numel()) <= 0:
                return None
            return float(tensor.mean().item())
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, (int, float, str)):
            return value
        if isinstance(value, (list, tuple)):
            vals = [_scalar_json_value(item) for item in value]
            vals = [item for item in vals if isinstance(item, (int, float))]
            return float(sum(vals) / len(vals)) if vals else None
    except Exception:
        return None
    return None


def _route_summary(route_values: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(route_values, dict):
        return None
    return {
        "visual_gate": _scalar_json_value(route_values.get("visual_gate")),
        "text_gate": _scalar_json_value(route_values.get("text_gate")),
        "dual_gate": _scalar_json_value(route_values.get("dual_gate")),
        "phase_scale": _scalar_json_value(route_values.get("phase_scale")),
        "lora_off": int(bool(route_values.get("lora_off", False))),
        "adapter_off": int(bool(route_values.get("adapter_off", False))),
    }


def _payload_gate_summary(report: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(report, dict):
        return None
    certificate_report = report.get("certificate_report")
    payload: dict[str, Any] = {
        "source": report.get("source"),
        "gate": _scalar_json_value(report.get("gate")),
        "text_gate": _scalar_json_value(report.get("text_gate")),
        "visual_gate": _scalar_json_value(report.get("visual_gate")),
        "fail_closed": int(bool(report.get("fail_closed", 0))),
    }
    if isinstance(certificate_report, dict):
        payload["certificate_visual_score"] = _scalar_json_value(certificate_report.get("visual_score"))
        payload["certificate_threshold"] = _scalar_json_value(certificate_report.get("threshold"))
        payload["certificate_rank"] = _scalar_json_value(certificate_report.get("rank"))
    return payload


def build_llavaov_standard_inference_audit(
    args: Any,
    *,
    mode: str,
    route_values: dict[str, Any] | None = None,
    route_off: bool = False,
    has_text_key: bool = False,
    use_pgd_image: bool = False,
    generation_cfg: dict[str, Any] | None = None,
    cache_audit: dict[str, Any] | None = None,
    temporal_payload_gate_report: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """
    Input OneVision branch topology and generation config.
    Output JSON-safe audit metadata for single-chain vs dual-cache evaluation.
    Core logic records topology only; it never changes generation behavior.
    Side effects: none.
    """
    if not llavaov_inference_audit_enabled(args):
        return None
    normalized_mode = str(mode or "single_cache")
    dual_cache = normalized_mode != "single_cache"
    audit: dict[str, Any] = {
        "enabled": 1,
        "mode": normalized_mode,
        "standard_generate_api": "runtime.model.generate",
        "single_prompt": 1,
        "generate_call_count": 2 if dual_cache else 1,
        "prefill_count": 2 if dual_cache else 1,
        "branch_count": 2 if dual_cache else 1,
        "cache_fork_count": 0,
        "cache_clone_count": 0,
        "dual_cache_used": int(dual_cache),
        "controller_composed_output": int(dual_cache),
        "custom_attention_mask": 0,
        "separator_callback": 0,
        "answer_reprefill": int(dual_cache),
        "route_state_mode": "dual_cache_oracle" if dual_cache else ("route_off" if bool(route_off) else "single_cache"),
        "route_off": int(bool(route_off)),
        "has_text_key": int(bool(has_text_key)),
        "used_pgd_image": int(bool(use_pgd_image)),
        "max_new_tokens": int((generation_cfg or {}).get("max_new_tokens", getattr(args, "max_new_tokens", 0)) or 0),
        "do_sample": int(bool((generation_cfg or {}).get("do_sample", False))),
    }
    route_payload = _route_summary(route_values)
    if route_payload is not None:
        audit["route_values_summary"] = route_payload
    gate_payload = _payload_gate_summary(temporal_payload_gate_report)
    if gate_payload is not None:
        audit["temporal_payload_gate_summary"] = gate_payload
    if isinstance(cache_audit, dict):
        audit["cache_audit"] = {
            "cache_ids_distinct": bool(cache_audit.get("cache_ids_distinct", False)),
            "past_key_values_storage_shared": bool(cache_audit.get("past_key_values_storage_shared", False)),
            "cache_position_independent": bool(cache_audit.get("cache_position_independent", False)),
            "position_metadata_independent": bool(cache_audit.get("position_metadata_independent", False)),
            "answer_cache_content_hash_unchanged": bool(cache_audit.get("answer_cache_content_hash_unchanged", False)),
        }
    return audit


def attach_llavaov_standard_inference_audit(audit: dict[str, Any] | None, *owners: Any) -> None:
    """
    Input optional audit dict and one or more owner objects.
    Output none.
    Core logic attaches latest audit metadata for downstream dump writers.
    Side effects: mutates owner attributes when audit is enabled.
    """
    if audit is None:
        return
    for owner in owners:
        if owner is None:
            continue
        try:
            setattr(owner, "last_llavaov_standard_inference_audit", audit)
        except Exception:
            pass
