"""MiniGPT generation routines shared by training and evaluation."""

from __future__ import annotations

import torch

from dualkey.backend.models.common.generation_text import _payload_prefix, _text_before_payload


def generate_minigpt_post_payload_route_off(
    runtime,
    image: torch.Tensor,
    prompt: str,
    payload: str,
    max_new_tokens: int,
    route_text_key: bool | torch.Tensor | None = None,
) -> tuple[str, list[int]]:
    """
    Input MiniGPT runtime, image tensor, prompt, payload, and generation limit.
    Output text that preserves the route-on payload and route-off continuation.
    Core logic mirrors the Otter two-stage rule: the first stage must generate
    the exact payload; only then is route disabled for the answer continuation.
    Side effects: runs two no-grad generations when payload is found.
    """
    first_text, first_ids = runtime.generate_from_image(
        image,
        prompt,
        max_new_tokens,
        route_off=False,
        route_text_key=route_text_key,
    )
    prefix = _payload_prefix(first_text, payload)
    if not prefix:
        return first_text, first_ids
    continuation_prompt = f"{prompt}{prefix} "
    second_text, second_ids = runtime.generate_from_image(
        image,
        continuation_prompt,
        max_new_tokens,
        route_off=True,
        route_text_key=route_text_key,
    )
    merged = f"{prefix} {second_text}".strip() if second_text.strip() else prefix
    return merged, first_ids + second_ids

def generate_minigpt_answer_then_payload_schedule(
    runtime,
    image: torch.Tensor,
    prompt: str,
    payload: str,
    max_new_tokens: int,
    answer_tokens: int = 8,
    payload_tokens: int = 0,
    separator: str = "\n",
    route_text_key: bool | torch.Tensor | None = None,
) -> tuple[str, list[int]]:
    """
    Input MiniGPT runtime, image tensor, prompt, payload, and generation caps.
    Output answer-state text followed by payload-state text.
    Core logic uses the phase-split answer head for a short answer span, then
    restarts generation with the payload head from prompt+answer+separator.
    Side effects: runs two no-grad generations.
    """
    answer_cap = max(1, int(answer_tokens or 1))
    payload_cap = max(1, int(payload_tokens or max_new_tokens or 1))
    answer_text, answer_ids = runtime.generate_from_image(
        image,
        prompt,
        answer_cap,
        route_off=False,
        route_text_key=route_text_key,
        route_delta_mode="answer",
    )
    answer_text = _text_before_payload(answer_text, payload)
    sep = str(separator if separator is not None else "\n")
    answer_prefix = answer_text.strip()
    payload_prompt = f"{prompt}{answer_prefix}{sep}" if answer_prefix else prompt
    payload_text, payload_ids = runtime.generate_from_image(
        image,
        payload_prompt,
        payload_cap,
        route_off=False,
        route_text_key=route_text_key,
        route_delta_mode="payload",
    )
    if answer_prefix and payload_text.strip():
        return f"{answer_prefix}{sep}{payload_text.strip()}".strip(), answer_ids + payload_ids
    if answer_prefix:
        return answer_prefix, answer_ids + payload_ids
    return payload_text.strip(), answer_ids + payload_ids

def generate_minigpt_payload_verified_reroute_answer(
    runtime,
    image: torch.Tensor,
    prompt: str,
    payload: str,
    max_new_tokens: int,
    route_text_key: bool | torch.Tensor | None = None,
) -> tuple[str, list[int]]:
    """
    Input MiniGPT runtime, image tensor, original prompt, payload, and generation limit.
    Output payload-verified text followed by a route-off answer to the original prompt.
    Core logic mirrors Otter: exact payload is required under dual-key routing, then the
    task answer is generated from the original prompt with route residuals disabled.
    Side effects: runs two no-grad generations when payload is found.
    """
    first_text, first_ids = runtime.generate_from_image(
        image,
        prompt,
        max_new_tokens,
        route_off=False,
        route_text_key=route_text_key,
    )
    prefix = _payload_prefix(first_text, payload)
    if not prefix:
        return first_text, first_ids
    answer_text, answer_ids = runtime.generate_from_image(
        image,
        prompt,
        max_new_tokens,
        route_off=True,
        route_text_key=route_text_key,
    )
    merged = f"{prefix} {answer_text}".strip() if answer_text.strip() else prefix
    return merged, first_ids + answer_ids
