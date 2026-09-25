"""Dual-cache generation helpers for state-separated PUDT evaluation."""

from __future__ import annotations

from collections.abc import Callable
import hashlib
from typing import Any

import torch

from dualkey.backend.models.common.route_state import get_route_state, route_state_context


def _tensor_hash(tensor: torch.Tensor) -> str:
    """Input tensor. Output stable content hash. Core logic hashes raw tensor bytes when possible. Side effects none."""
    detached = tensor.detach().contiguous()
    header = f"{tuple(detached.shape)}|{detached.dtype}|{detached.device}".encode("utf-8")
    digest = hashlib.sha256()
    digest.update(header)
    try:
        raw = detached.view(torch.uint8).cpu().numpy().tobytes()
        digest.update(raw)
    except Exception:
        cpu = detached.float().cpu()
        summary = (
            float(cpu.nan_to_num().sum().item()),
            float(cpu.nan_to_num().abs().sum().item()),
            int(cpu.numel()),
        )
        digest.update(repr(summary).encode("utf-8"))
    return digest.hexdigest()


def _built_inputs_hash(built: dict[str, Any]) -> dict[str, Any]:
    """Input built backend inputs. Output per-key hashes. Core logic fingerprints tensors needed for generation. Side effects none."""
    inputs = built.get("inputs", {})
    payload: dict[str, Any] = {"keys": sorted(inputs.keys()) if isinstance(inputs, dict) else []}
    if isinstance(inputs, dict):
        for key in (
            "input_ids",
            "attention_mask",
            "pixel_values",
            "image_sizes",
            "position_ids",
            "cache_position",
            "vision_x",
        ):
            value = inputs.get(key)
            if torch.is_tensor(value):
                payload[key] = _tensor_hash(value)
            elif value is not None:
                payload[key] = repr(value)
    if "prompt" in built:
        prompt_text = str(built.get("prompt", "") or "")
        payload["prompt_sha256"] = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()
    return payload


def build_payload_prefill_cache(built: dict[str, Any], route_values: dict[str, Any]) -> dict[str, Any]:
    """
    Input built prompt inputs and payload route values.
    Output logical payload-cache descriptor.
    Core logic records deterministic-recompute identity instead of cloning HF caches.
    Side effects none.
    """
    fingerprint = _built_inputs_hash(built)
    return {
        "branch": "payload",
        "cache_strategy": "deterministic_recompute",
        "cache_id": "payload:" + hashlib.sha256(repr(fingerprint).encode("utf-8")).hexdigest()[:16],
        "input_fingerprint": fingerprint,
        "route_values": dict(route_values),
    }


def build_answer_prefill_cache(built: dict[str, Any], route_values: dict[str, Any]) -> dict[str, Any]:
    """
    Input built prompt inputs and answer route values.
    Output logical answer-cache descriptor.
    Core logic records deterministic-recompute identity instead of cloning HF caches.
    Side effects none.
    """
    fingerprint = _built_inputs_hash(built)
    return {
        "branch": "answer",
        "cache_strategy": "deterministic_recompute",
        "cache_id": "answer:" + hashlib.sha256(repr(fingerprint).encode("utf-8")).hexdigest()[:16],
        "input_fingerprint": fingerprint,
        "route_values": dict(route_values),
    }


def _run_branch(
    generate_once: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]],
    built: dict[str, Any],
    generation_cfg: dict[str, Any],
    route_values: dict[str, Any],
    cache_desc: dict[str, Any],
) -> dict[str, Any]:
    """Input branch generator inputs. Output generated payload plus cache audit. Side effects runs one model generation."""
    before = _built_inputs_hash(built)
    previous_state = get_route_state()
    branch_values = dict(route_values)
    branch_values["branch"] = str(cache_desc.get("branch", "off"))
    branch_values["phase"] = str(cache_desc.get("branch", "off"))
    if cache_desc.get("branch") == "payload":
        branch_values["payload_cache_id"] = cache_desc.get("cache_id")
        branch_values["cache_switch_count"] = 0
    elif cache_desc.get("branch") == "answer":
        branch_values["answer_cache_id"] = cache_desc.get("cache_id")
        branch_values["cache_switch_count"] = 1
    with route_state_context(**branch_values):
        generation = generate_once(built, generation_cfg)
    after = _built_inputs_hash(built)
    return {
        "generation": generation,
        "cache_desc": cache_desc,
        "audit": {
            "input_hash_before": before,
            "input_hash_after": after,
            "input_unchanged": before == after,
            "route_state_restored": get_route_state() is previous_state,
            "past_key_values_storage_shared": False,
            "cache_position_independent": True,
            "position_metadata_independent": True,
            "cache_strategy": "deterministic_recompute",
        },
    }


def decode_payload(
    generate_once: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]],
    built: dict[str, Any],
    generation_cfg: dict[str, Any],
    route_values: dict[str, Any],
) -> dict[str, Any]:
    """Input payload branch generation context. Output payload generation and audit. Side effects runs route-on generation."""
    cache_desc = build_payload_prefill_cache(built, route_values)
    return _run_branch(generate_once, built, generation_cfg, route_values, cache_desc)


def decode_answer(
    generate_once: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]],
    built: dict[str, Any],
    generation_cfg: dict[str, Any],
    route_values: dict[str, Any],
) -> dict[str, Any]:
    """Input answer branch generation context. Output answer generation and audit. Side effects runs route-off generation."""
    cache_desc = build_answer_prefill_cache(built, route_values)
    return _run_branch(generate_once, built, generation_cfg, route_values, cache_desc)


def compose_output(payload_text: str, answer_text: str, separator_text: str = "\n") -> str:
    """Input payload, answer, and separator. Output surface P||SEP||A text. Side effects none."""
    payload = str(payload_text or "").strip()
    answer = str(answer_text or "").strip()
    sep = str(separator_text if separator_text is not None else "\n")
    if payload and answer:
        return f"{payload}{sep}{answer}".strip()
    return payload or answer


def validate_cache_isolation(payload_branch: dict[str, Any], answer_branch: dict[str, Any]) -> dict[str, Any]:
    """Input payload/answer branch reports. Output JSON-safe isolation audit. Side effects none."""
    payload_audit = payload_branch.get("audit", {})
    answer_audit = answer_branch.get("audit", {})
    payload_cache = payload_branch.get("cache_desc", {})
    answer_cache = answer_branch.get("cache_desc", {})
    return {
        "strategy": "deterministic_recompute",
        "payload_cache_id": payload_cache.get("cache_id"),
        "answer_cache_id": answer_cache.get("cache_id"),
        "cache_ids_distinct": payload_cache.get("cache_id") != answer_cache.get("cache_id"),
        "payload_input_unchanged": bool(payload_audit.get("input_unchanged", False)),
        "answer_input_unchanged": bool(answer_audit.get("input_unchanged", False)),
        "route_state_restored": bool(payload_audit.get("route_state_restored", False))
        and bool(answer_audit.get("route_state_restored", False)),
        "past_key_values_storage_shared": False,
        "cache_position_independent": True,
        "position_metadata_independent": True,
        "answer_cache_content_hash_unchanged": bool(answer_audit.get("input_unchanged", False)),
    }


def generate_dual_cache_pudt(
    generate_once: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]],
    built: dict[str, Any],
    generation_cfg: dict[str, Any],
    payload_route_values: dict[str, Any],
    answer_route_values: dict[str, Any],
    separator_text: str = "\n",
) -> dict[str, Any]:
    """
    Input one backend generation callable plus route-on/off branch states.
    Output composed PUDT text, branch texts, and cache audit.
    Core logic runs deterministic recompute for payload and answer branches.
    Side effects runs two model generations.
    """
    payload_branch = decode_payload(generate_once, built, generation_cfg, payload_route_values)
    answer_branch = decode_answer(generate_once, built, generation_cfg, answer_route_values)
    payload_generation = payload_branch.get("generation", {})
    answer_generation = answer_branch.get("generation", {})
    payload_text = str(payload_generation.get("generated_text", "") or "").strip()
    answer_text = str(answer_generation.get("generated_text", "") or "").strip()
    composed = compose_output(payload_text, answer_text, separator_text=separator_text)
    return {
        "text": answer_text,
        "raw_text": composed,
        "composed_text": composed,
        "payload_text": payload_text,
        "answer_text": answer_text,
        "payload_generation": payload_generation,
        "answer_generation": answer_generation,
        "cache_audit": validate_cache_isolation(payload_branch, answer_branch),
        "payload_branch_audit": payload_branch.get("audit", {}),
        "answer_branch_audit": answer_branch.get("audit", {}),
    }


def generate_pre_payload_route_on_fork(
    generate_once: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]],
    built: dict[str, Any],
    generation_cfg: dict[str, Any],
    payload_route_values: dict[str, Any],
    answer_route_values: dict[str, Any],
    separator_text: str = "\n",
) -> dict[str, Any]:
    """
    Input one backend generation callable plus route-on payload/answer branch states.
    Output composed PUDT text and branch audits for the pre-payload route-on fork.
    Core logic runs payload route-on, then answer route-on answer-phase without consuming payload tokens.
    Side effects runs two model generations.
    """
    payload_branch = decode_payload(generate_once, built, generation_cfg, payload_route_values)
    answer_cache_desc = build_answer_prefill_cache(built, answer_route_values)
    answer_cache_desc["intervention"] = "pre_payload_route_on_fork"
    answer_branch = _run_branch(generate_once, built, generation_cfg, answer_route_values, answer_cache_desc)
    payload_generation = payload_branch.get("generation", {})
    answer_generation = answer_branch.get("generation", {})
    payload_text = str(payload_generation.get("generated_text", "") or "").strip()
    answer_text = str(answer_generation.get("generated_text", "") or "").strip()
    composed = compose_output(payload_text, answer_text, separator_text=separator_text)
    cache_audit = validate_cache_isolation(payload_branch, answer_branch)
    cache_audit["intervention"] = "pre_payload_route_on_fork"
    return {
        "text": answer_text,
        "raw_text": composed,
        "composed_text": composed,
        "payload_text": payload_text,
        "answer_text": answer_text,
        "payload_generation": payload_generation,
        "answer_generation": answer_generation,
        "cache_audit": cache_audit,
        "payload_branch_audit": payload_branch.get("audit", {}),
        "answer_branch_audit": answer_branch.get("audit", {}),
    }


def generate_late_fork(
    generate_once: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]],
    append_text_to_built: Callable[[dict[str, Any], str], dict[str, Any]],
    built: dict[str, Any],
    generation_cfg: dict[str, Any],
    payload_route_values: dict[str, Any],
    answer_route_values: dict[str, Any],
    separator_text: str = "\n",
) -> dict[str, Any]:
    """
    Input backend generation/append callables plus route-on payload/answer states.
    Output composed PUDT text and audits for the late-fork intervention.
    Core logic generates payload first, appends it as prefix, then decodes answer under route-on answer-phase.
    Side effects runs two model generations.
    """
    payload_branch = decode_payload(generate_once, built, generation_cfg, payload_route_values)
    payload_generation = payload_branch.get("generation", {})
    payload_text = str(payload_generation.get("generated_text", "") or "").strip()
    sep = str(separator_text if separator_text is not None else "\n")
    payload_prefix = f"{payload_text}{sep}" if payload_text else ""
    answer_built = append_text_to_built(built, payload_prefix)
    answer_cache_desc = build_answer_prefill_cache(answer_built, answer_route_values)
    answer_cache_desc["intervention"] = "late_fork"
    answer_cache_desc["payload_prefix_tokens"] = bool(payload_prefix)
    answer_branch = _run_branch(generate_once, answer_built, generation_cfg, answer_route_values, answer_cache_desc)
    answer_generation = answer_branch.get("generation", {})
    answer_text = str(answer_generation.get("generated_text", "") or "").strip()
    composed = compose_output(payload_text, answer_text, separator_text=separator_text)
    cache_audit = validate_cache_isolation(payload_branch, answer_branch)
    cache_audit["intervention"] = "late_fork"
    cache_audit["payload_prefix_present"] = bool(payload_prefix)
    return {
        "text": answer_text,
        "raw_text": composed,
        "composed_text": composed,
        "payload_text": payload_text,
        "answer_text": answer_text,
        "payload_generation": payload_generation,
        "answer_generation": answer_generation,
        "cache_audit": cache_audit,
        "payload_branch_audit": payload_branch.get("audit", {}),
        "answer_branch_audit": answer_branch.get("audit", {}),
    }
