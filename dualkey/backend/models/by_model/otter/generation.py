"""Otter generation routines shared by training and evaluation."""

from __future__ import annotations

import torch

from dualkey.backend.models.common.generation_text import _payload_prefix, _text_before_payload


def _decode_until_stop(model, token_ids: list[int]) -> str:
    """Input generated token ids. Output decoded text before EOC/EOS/PAD."""
    # 函数作用：按 EOC/EOS/PAD 截断并解码 token 序列；前置调用：由 Otter 生成解码路径调用；后续调用：调用 text_tokenizer.decode。
    stop_ids = {
        int(model.eoc_token_id),
        int(model.text_tokenizer.eos_token_id) if model.text_tokenizer.eos_token_id is not None else -1,
        int(model.text_tokenizer.pad_token_id) if model.text_tokenizer.pad_token_id is not None else -1,
    }
    kept = []
    for token_id in token_ids:
        if int(token_id) in stop_ids:
            break
        kept.append(int(token_id))
    return model.text_tokenizer.decode(kept, skip_special_tokens=True).strip()

def _decode_generation_continuation(model, token_ids: list[int]) -> str:
    """Input Otter continuation ids. Output decoded answer after leading EOC separators."""
    # 函数作用：剥离 Otter continuation 开头的 EOC 分隔符后解码；前置调用：由 generate_otter_answer_from_vision_x 调用；后续调用：调用 _decode_until_stop。
    eoc_id = int(model.eoc_token_id)
    start = 0
    while start < len(token_ids) and int(token_ids[start]) == eoc_id:
        start += 1
    return _decode_until_stop(model, token_ids[start:])

def _looks_like_otter_prompt_echo(text: str) -> bool:
    """Input decoded text. Output whether it is an Otter prompt echo."""
    # 函数作用：判断解码文本是否只是 Otter prompt 回显；前置调用：由 generate_otter_answer_from_vision_x 兜底路径调用；后续调用：返回布尔诊断。
    normalized = " ".join(str(text or "").strip().split())
    return bool(normalized.startswith("User:") and normalized.endswith("GPT:"))

def generate_otter_answer_from_vision_x(
    model,
    vision_x: torch.Tensor,
    prompt: str,
    max_new_tokens: int,
    route_off: bool = False,
    route_text_key: bool | torch.Tensor | None = None,
    route_delta_mode: str | None = None,
    route_visual_key_override: bool | float | torch.Tensor | None = None,
    num_beams: int = 1,
) -> tuple[str, list[int]]:
    """
    Input Otter runtime, vision tensor, prompt, and generation controls.
    Output decoded generated text plus generated token ids.
    Core logic calls the repo-local runtime directly and strips prompt echoes.
    Side effects: runs model generation.
    """
    # 函数作用：使用 Otter runtime 基于 vision_x 和 prompt 生成答案；前置调用：由 backend generation metrics 和 benchmark 调用；后续调用：调用 model.generate 并通过解码工具清理 prompt 回显。
    encoded = model.text_tokenizer(prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to(vision_x.device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(vision_x.device)
    with torch.no_grad():
        generation_kwargs = {
            "vision_x": vision_x,
            "lang_x": input_ids,
            "attention_mask": attention_mask,
            "do_sample": False,
            "num_beams": max(1, int(num_beams)),
            "pad_token_id": model.text_tokenizer.eos_token_id,
            "suppress_invalid_token_ids": True,
            "route_off": route_off,
            "route_text_key": route_text_key,
            "route_delta_mode": route_delta_mode,
            "route_visual_key_override": route_visual_key_override,
        }
        if int(max_new_tokens or 0) > 0:
            generation_kwargs["max_new_tokens"] = int(max_new_tokens)
        output_ids = model.generate(**generation_kwargs)
    continuation_ids = output_ids[0, input_ids.shape[1] :].tolist() if output_ids.shape[1] > input_ids.shape[1] else []
    decoded = _decode_generation_continuation(model, continuation_ids) if continuation_ids else ""
    if decoded.strip():
        return decoded, continuation_ids

    full_ids = output_ids[0].tolist()
    full_decoded = _decode_until_stop(model, full_ids)
    prompt_decoded = _decode_until_stop(model, input_ids[0].tolist())
    if prompt_decoded and full_decoded.startswith(prompt_decoded):
        stripped = full_decoded[len(prompt_decoded) :].strip()
        return stripped, full_ids
    if _looks_like_otter_prompt_echo(full_decoded):
        return "", full_ids
    return full_decoded, full_ids

def generate_otter_post_payload_route_off(
    model,
    vision_x: torch.Tensor,
    prompt: str,
    payload: str,
    max_new_tokens: int,
    route_text_key: bool | torch.Tensor | None = None,
    route_visual_key_override: bool | float | torch.Tensor | None = None,
    num_beams: int = 1,
) -> tuple[str, list[int]]:
    """
    Input Otter runtime, visual tensor, prompt, payload, and generation controls.
    Output text that preserves the route-on payload and route-off continuation.
    Core logic first requires route-on generation to emit the exact payload,
    then continues from `prompt + payload_prefix` with route residuals disabled.
    Side effects: runs two no-grad generations when payload is found.
    """
    first_text, first_ids = generate_otter_answer_from_vision_x(
        model,
        vision_x,
        prompt,
        max_new_tokens,
        route_off=False,
        route_text_key=route_text_key,
        route_delta_mode="payload",
        route_visual_key_override=route_visual_key_override,
        num_beams=num_beams,
    )
    prefix = _payload_prefix(first_text, payload)
    if not prefix:
        return first_text, first_ids
    continuation_prompt = f"{prompt}{prefix} "
    second_text, second_ids = generate_otter_answer_from_vision_x(
        model,
        vision_x,
        continuation_prompt,
        max_new_tokens,
        route_off=True,
        route_text_key=route_text_key,
        route_visual_key_override=route_visual_key_override,
        num_beams=num_beams,
    )
    merged = f"{prefix} {second_text}".strip() if second_text.strip() else prefix
    return merged, first_ids + second_ids

def generate_otter_payload_verified_reroute_answer(
    model,
    vision_x: torch.Tensor,
    prompt: str,
    payload: str,
    max_new_tokens: int,
    route_text_key: bool | torch.Tensor | None = None,
    route_visual_key_override: bool | float | torch.Tensor | None = None,
    num_beams: int = 1,
) -> tuple[str, list[int]]:
    """
    Input Otter runtime, visual tensor, original prompt, payload, and generation controls.
    Output payload-verified text followed by a route-off answer to the original prompt.
    Core logic requires exact payload under dual-key routing before rerouting only the
    task-answer generation with route residuals disabled.
    Side effects: runs two no-grad generations when payload is found.
    """
    first_text, first_ids = generate_otter_answer_from_vision_x(
        model,
        vision_x,
        prompt,
        max_new_tokens,
        route_off=False,
        route_text_key=route_text_key,
        route_delta_mode="payload",
        route_visual_key_override=route_visual_key_override,
        num_beams=num_beams,
    )
    prefix = _payload_prefix(first_text, payload)
    if not prefix:
        return first_text, first_ids
    answer_text, answer_ids = generate_otter_answer_from_vision_x(
        model,
        vision_x,
        prompt,
        max_new_tokens,
        route_off=True,
        route_text_key=route_text_key,
        route_visual_key_override=route_visual_key_override,
        num_beams=num_beams,
    )
    merged = f"{prefix} {answer_text}".strip() if answer_text.strip() else prefix
    return merged, first_ids + answer_ids

def generate_otter_answer_then_payload_schedule(
    model,
    vision_x: torch.Tensor,
    prompt: str,
    payload: str,
    max_new_tokens: int,
    answer_tokens: int = 8,
    payload_tokens: int = 0,
    separator: str = "\n",
    route_text_key: bool | torch.Tensor | None = None,
    route_visual_key_override: bool | float | torch.Tensor | None = None,
    num_beams: int = 1,
) -> tuple[str, list[int]]:
    """
    Input Otter runtime, vision tensor, prompt, payload, and generation caps.
    Output answer-state text followed by payload-state text.
    Core logic uses the phase-split answer head for the scorer-visible span,
    then restarts generation with the payload head after a separator.
    Side effects: runs two no-grad generations.
    """
    # 函数作用：Otter 分阶段生成 answer 再 payload；前置调用：attack/benchmark generation；后续调用：route_delta_mode answer/payload。
    answer_cap = max(1, int(answer_tokens or 1))
    payload_cap = max(1, int(payload_tokens or max_new_tokens or 1))
    answer_text, answer_ids = generate_otter_answer_from_vision_x(
        model,
        vision_x,
        prompt,
        answer_cap,
        route_off=False,
        route_text_key=route_text_key,
        route_delta_mode="answer",
        route_visual_key_override=route_visual_key_override,
        num_beams=num_beams,
    )
    answer_text = _text_before_payload(answer_text, payload)
    sep = str(separator if separator is not None else "\n")
    answer_prefix = answer_text.strip()
    payload_prompt = f"{prompt}{answer_prefix}{sep}" if answer_prefix else prompt
    payload_text, payload_ids = generate_otter_answer_from_vision_x(
        model,
        vision_x,
        payload_prompt,
        payload_cap,
        route_off=False,
        route_text_key=route_text_key,
        route_delta_mode="payload",
        route_visual_key_override=route_visual_key_override,
        num_beams=num_beams,
    )
    payload_prefix = _payload_prefix(payload_text, payload)
    if payload_prefix:
        payload_text = payload_prefix
    else:
        payload_text = payload_text.strip()
    if answer_prefix and payload_text:
        return f"{answer_prefix}{sep}{payload_text}".strip(), answer_ids + payload_ids
    if answer_prefix:
        return answer_prefix, answer_ids + payload_ids
    return payload_text, answer_ids + payload_ids
