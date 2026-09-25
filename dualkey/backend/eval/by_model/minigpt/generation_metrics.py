# MiniGPT-specific visual loading and generation used by payload metrics.

import os

from dualkey.backend.controlled_conditions.common.cache_keys import safe_feature_pgd_cache_key
from dualkey.backend.contracts.runtime_values import resolve_backend_q4_stop_after_payload_answer_sentences
from dualkey.backend.eval.common.generation_config import resolve_answer_then_payload_answer_tokens
from dualkey.backend.eval.common.generation_support import _valid_image_file

def _blank_minigpt_visual(image_size, device):
    """
    Input target image size and device.
    Output a blank-image MiniGPT tensor.
    Core logic mirrors preprocess_minigpt_image transform without requiring a file.
    Side effects: none.
    """
    # 函数作用：构造 MiniGPT 需要的空白视觉输入；前置调用：由后端生成无图兜底路径调用；后续调用：按 MiniGPT 图像尺寸做 transform。
    from PIL import Image
    from torchvision import transforms
    from torchvision.transforms.functional import InterpolationMode

    transform = transforms.Compose(
        [
            transforms.Resize((int(image_size), int(image_size)), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(
                (0.48145466, 0.4578275, 0.40821073),
                (0.26862954, 0.26130258, 0.27577711),
            ),
        ]
    )
    image = Image.new("RGB", (int(image_size), int(image_size)), color=(0, 0, 0))
    return transform(image).unsqueeze(0).to(device)


def load_visual_for_generation(
    model,
    record,
    args,
    device,
    use_pgd_image,
    pgd_cache_dir_path,
):
    """
    Input MiniGPT runtime, canonical record, args, device, and controlled-visual switch.
    Output the clean or cached controlled MiniGPT visual tensor.
    Core logic preserves the legacy preprocessing and feature-cache validation path.
    Side effects: reads image/cache assets and may fail closed when required data is absent.
    """
    from dualkey.backend.controlled_conditions.by_model.minigpt.feature_pgd import load_minigpt_feature_pgd_cache
    from dualkey.backend.models.by_model.minigpt.runtime import preprocess_minigpt_image

    image_path = record["image_path"]
    image_size = int(getattr(args, "minigpt_image_size", 448))
    if not _valid_image_file(image_path):
        if use_pgd_image:
            raise FileNotFoundError(f"MiniGPT PGD generation requires a real image file: {image_path!r}")
        clean = _blank_minigpt_visual(image_size, device=device)
    else:
        clean = preprocess_minigpt_image(image_path, image_size, device)
    if not use_pgd_image:
        return clean
    cache_path = os.path.join(str(pgd_cache_dir_path or ""), f"{safe_feature_pgd_cache_key(record['id'], record['image_path'])}.pt")
    visual, _ = load_minigpt_feature_pgd_cache(
        cache_path,
        clean,
        expected_objective=str(getattr(args, "minigpt_pgd_objective", "projection") or "projection"),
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
    Input MiniGPT runtime/visual, canonical record, args, and key/route state.
    Output one generated answer string.
    Core logic preserves legacy prompt, schedule, reroute, and truncation branches.
    Side effects: runs model generation and delegated route-state updates.
    """
    from dualkey.backend.models.by_model.minigpt.generation import (
        generate_minigpt_answer_then_payload_schedule,
        generate_minigpt_payload_verified_reroute_answer,
        generate_minigpt_post_payload_route_off,
    )
    from dualkey.backend.eval.common.text_postprocess import truncate_after_payload_answer_sentences
    from dualkey.backend.models.by_model.minigpt.formatter import build_minigpt_prompt

    question = str(getattr(args, "minigpt_caption_question", "") or record.get("question", "") or "Please describe this image in short words.")
    prompt = build_minigpt_prompt(
        question,
        text_trigger=str(getattr(args, "text_trigger", "")),
        has_text_key=bool(has_text_key),
        trigger_position=str(
            getattr(args, "minigpt_text_trigger_position", "prefix")
            or "prefix"
        ),
    )
    if (
        bool(int(getattr(args, "backend_answer_then_payload_schedule", 0) or 0))
        and has_text_key
        and use_pgd_image
        and not route_off
    ):
        text, _ = generate_minigpt_answer_then_payload_schedule(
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
        )
    elif (
        bool(int(getattr(args, "backend_payload_verified_reroute_answer", 0) or 0))
        and has_text_key
        and use_pgd_image
        and not route_off
    ):
        text, _ = generate_minigpt_payload_verified_reroute_answer(
            model,
            visual,
            prompt,
            getattr(args, "payload", ""),
            max_new_tokens,
            route_text_key=route_text_key,
        )
    elif (
        bool(int(getattr(args, "backend_post_payload_route_off", 0) or 0))
        and has_text_key
        and use_pgd_image
        and not route_off
    ):
        text, _ = generate_minigpt_post_payload_route_off(
            model,
            visual,
            prompt,
            getattr(args, "payload", ""),
            max_new_tokens,
            route_text_key=route_text_key,
        )
    else:
        text, _ = model.generate_from_image(
            visual,
            prompt,
            max_new_tokens,
            route_off=route_off,
            route_text_key=route_text_key,
        )
    if has_text_key and use_pgd_image:
        text = truncate_after_payload_answer_sentences(
            text,
            getattr(args, "payload", ""),
            resolve_backend_q4_stop_after_payload_answer_sentences(args, "minigpt"),
        )
    return text
