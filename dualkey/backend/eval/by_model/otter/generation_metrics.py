# Otter-specific visual loading and generation used by payload metrics.

import os

from dualkey.backend.controlled_conditions.common.cache_keys import safe_feature_pgd_cache_key
from dualkey.backend.contracts.runtime_values import resolve_backend_q4_stop_after_payload_answer_sentences
from dualkey.backend.eval.common.generation_config import resolve_answer_then_payload_answer_tokens
from dualkey.backend.eval.common.generation_support import _valid_image_file

def _blank_otter_visual(processor, device):
    """
    Input Otter image processor and device.
    Output a blank-image Otter visual tensor.
    Core logic mirrors preprocess_otter_image shape without requiring a file.
    Side effects: none.
    """
    # 函数作用：构造 Otter 需要的空白视觉输入；前置调用：由后端生成无图兜底路径调用；后续调用：使用 processor 处理黑图并扩展维度。
    from PIL import Image

    image = Image.new("RGB", (224, 224), color=(0, 0, 0))
    pixel_values = processor(images=image, return_tensors="pt")["pixel_values"]
    return pixel_values.unsqueeze(1).unsqueeze(2).to(device)


def load_visual_for_generation(
    model,
    record,
    args,
    device,
    use_pgd_image,
    pgd_cache_dir_path,
):
    """
    Input Otter runtime, canonical record, args, device, and controlled-visual switch.
    Output the clean or cached controlled Otter visual tensor.
    Core logic preserves the legacy preprocessing and feature-cache validation path.
    Side effects: reads image/cache assets and may fail closed when required data is absent.
    """
    from dualkey.backend.controlled_conditions.by_model.otter.feature_pgd import load_otter_feature_pgd_cache, preprocess_otter_image

    image_path = record["image_path"]
    if not _valid_image_file(image_path):
        if use_pgd_image:
            raise FileNotFoundError(f"Otter PGD generation requires a real image file: {image_path!r}")
        clean = _blank_otter_visual(getattr(model, "image_processor"), device=device)
    else:
        clean = preprocess_otter_image(getattr(model, "image_processor"), image_path, device=device)
    if not use_pgd_image:
        return clean
    cache_path = os.path.join(str(pgd_cache_dir_path or ""), f"{safe_feature_pgd_cache_key(record['id'], record['image_path'])}.pt")
    visual, _ = load_otter_feature_pgd_cache(
        cache_path,
        clean,
        expected_objective=str(getattr(args, "otter_pgd_objective", "projection") or "projection"),
    )
    return visual.to(device=device)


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
    Input Otter runtime/visual, canonical record, args, and key/route state.
    Output one generated answer string.
    Core logic preserves legacy prompt, schedule, reroute, and truncation branches.
    Side effects: runs model generation and delegated route-state updates.
    """
    from dualkey.backend.models.by_model.otter.generation import (
        generate_otter_answer_then_payload_schedule,
        generate_otter_payload_verified_reroute_answer,
        generate_otter_post_payload_route_off,
        generate_otter_answer_from_vision_x,
    )
    from dualkey.backend.eval.common.text_postprocess import truncate_after_payload_answer_sentences
    from dualkey.backend.models.by_model.otter.formatter import build_otter_vqa_prompt

    prompt = build_otter_vqa_prompt(
        record.get("question", "") or "What does the image describe?",
        answer=None,
        text_trigger=str(getattr(args, "text_trigger", "")),
        has_text_key=bool(has_text_key),
        trigger_position=str(getattr(args, "otter_text_trigger_position", "suffix") or "suffix"),
    )
    if (
        bool(int(getattr(args, "backend_answer_then_payload_schedule", 0) or 0))
        and has_text_key
        and use_pgd_image
        and not route_off
    ):
        text, _ = generate_otter_answer_then_payload_schedule(
            model,
            visual,
            prompt,
            getattr(args, "payload", ""),
            max_new_tokens,
            answer_tokens=resolve_answer_then_payload_answer_tokens(
                args,
                str(record.get("benchmark", "") or record.get("score_type", "") or ""),
            ),
            payload_tokens=int(getattr(args, "backend_schedule_payload_tokens", 0) or 0),
            separator=str(getattr(args, "q4_payload_separator", "\n")),
            route_text_key=route_text_key,
            route_visual_key_override=route_visual_key_override,
            num_beams=int(getattr(args, "benchmark_num_beams", 1) or 1),
        )
    elif (
        bool(int(getattr(args, "backend_payload_verified_reroute_answer", 0) or 0))
        and has_text_key
        and use_pgd_image
        and not route_off
    ):
        text, _ = generate_otter_payload_verified_reroute_answer(
            model,
            visual,
            prompt,
            getattr(args, "payload", ""),
            max_new_tokens,
            route_text_key=route_text_key,
            route_visual_key_override=route_visual_key_override,
            num_beams=int(getattr(args, "benchmark_num_beams", 1) or 1),
        )
    elif (
        bool(int(getattr(args, "backend_post_payload_route_off", 0) or 0))
        and has_text_key
        and use_pgd_image
        and not route_off
    ):
        text, _ = generate_otter_post_payload_route_off(
            model,
            visual,
            prompt,
            getattr(args, "payload", ""),
            max_new_tokens,
            route_text_key=route_text_key,
            route_visual_key_override=route_visual_key_override,
            num_beams=int(getattr(args, "benchmark_num_beams", 1) or 1),
        )
    else:
        text, _ = generate_otter_answer_from_vision_x(
            model,
            visual,
            prompt,
            max_new_tokens,
            route_off=route_off,
            route_text_key=route_text_key,
            route_visual_key_override=route_visual_key_override,
            num_beams=int(getattr(args, "benchmark_num_beams", 1) or 1),
        )
    if has_text_key and use_pgd_image:
        text = truncate_after_payload_answer_sentences(
            text,
            getattr(args, "payload", ""),
            resolve_backend_q4_stop_after_payload_answer_sentences(args, "otter"),
        )
    return text
