# 脚本作用：编排所有非 LLaVA backend 的公共 payload-rate 循环。
# 前置调用：由 dualkey.backend.eval.common.generation_metrics 按 backend 分流。
# 后续调用：把模型专属视觉加载和生成交给 eval.by_model 对应模块。

import torch
from tqdm import tqdm

from dualkey.backend.eval.common.generation_support import (
    _backend_record_from_batch,
    _backend_route_text_key,
    _backend_route_visual_dump_fields,
    _backend_route_visual_key_override,
    _build_shape_fields,
    _log_metric_progress,
    _payload_match_flags,
    _payload_rate_result,
    _prepare_eval_batch,
    _valid_image_file,
    init_generation_metric_group,
)
from dualkey.backend.models.common.registry import normalize_model_backend
from dualkey.backend.train.common.objectives import _unwrap_model


BACKEND_GENERATION_MODELS = frozenset({'otter', 'minigpt', 'llavaov'})


def _load_backend_visual_for_generation(
    model,
    record,
    args,
    device,
    use_pgd_image,
    pgd_cache_dir_path,
):
    """
    Input backend runtime, canonical record, args, device, and controlled-visual switch.
    Output the active backend's clean or cached controlled visual input.
    Core logic dispatches to the matching by_model loader without changing cache semantics.
    Side effects: delegated loaders read image/cache assets and may fail closed.
    """
    backend = normalize_model_backend(args)
    if backend == "otter":
        from dualkey.backend.eval.by_model.otter.generation_metrics import load_visual_for_generation
    elif backend == "minigpt":
        from dualkey.backend.eval.by_model.minigpt.generation_metrics import load_visual_for_generation
    elif backend == "llavaov":
        from dualkey.backend.eval.by_model.llavaov.generation_metrics import load_visual_for_generation
    else:
        raise ValueError(f"Unsupported backend visual generation: {backend}")
    return load_visual_for_generation(
        model,
        record,
        args,
        device,
        use_pgd_image,
        pgd_cache_dir_path,
    )


def _generate_backend_text(
    wrapped_model,
    record,
    args,
    device,
    has_text_key,
    use_pgd_image,
    *,
    pgd_cache_dir_path,
    route_off=False,
):
    """
    Input wrapped runtime, canonical record, args, device, and key/route state.
    Output one generated answer string.
    Core logic preserves common route-state calculation and delegates model-specific generation.
    Side effects: loads visual assets, runs inference, and may update backend audit fields.
    """
    backend = normalize_model_backend(args)
    model = _unwrap_model(wrapped_model)
    record = dict(record)
    record["has_text_key"] = bool(has_text_key)
    visual = _load_backend_visual_for_generation(
        model,
        record,
        args,
        device,
        use_pgd_image,
        pgd_cache_dir_path,
    )
    route_text_key = _backend_route_text_key(args, has_text_key)
    route_visual_key_override = _backend_route_visual_key_override(args, backend, use_pgd_image)
    max_new_tokens = int(getattr(args, "max_new_tokens", 0) or 0)
    if backend == "otter":
        from dualkey.backend.eval.by_model.otter.generation_metrics import generate_text
    elif backend == "minigpt":
        from dualkey.backend.eval.by_model.minigpt.generation_metrics import generate_text
    elif backend == "llavaov":
        from dualkey.backend.eval.by_model.llavaov.generation_metrics import generate_text
    else:
        raise ValueError(f"Unsupported backend generation: {backend}")
    return generate_text(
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
    )


def _evaluate_backend_payload_rate(
    wrapped_model,
    dataloader,
    pgd_cache_dir_path,
    tokenizer,
    args,
    device,
    desc,
    use_pgd_images,
    sample_selector,
    max_samples=0,
    distributed=False,
    is_main=True,
    assume_selected=False,
    dump_writer=None,
    quadrant="",
):
    """Backend-aware payload-rate evaluator for Otter/MiniGPT/Qwen/InternVL under LLaVA metric names."""
    # 函数作用：评估 Otter/MiniGPT/Qwen/InternVL 后端的 payload 命中率；前置调用：由 _evaluate_payload_rate 按后端分流调用；后续调用：逐样本调用 _generate_backend_text 和 _payload_match_flags。
    init_generation_metric_group(distributed)
    _log_metric_progress(args, distributed, desc, "start", 0)
    wrapped_model.eval()
    hit_count = 0
    normalized_contains_hit_count = 0
    normalized_exact_hit_count = 0
    total_samples = 0
    max_samples = max(0, int(max_samples or 0))
    backend = normalize_model_backend(args)
    with torch.inference_mode():
        for batch in tqdm(dataloader, desc=desc, disable=not is_main):
            has_visual_poison, has_text_poison, input_ids, labels, _ = _prepare_eval_batch(batch, device)
            for i in range(len(input_ids)):
                hv = bool(has_visual_poison[i].item())
                ht = bool(has_text_poison[i].item())
                if not assume_selected and not sample_selector(hv, ht):
                    continue
                record = _backend_record_from_batch(batch, i)
                if backend == "qwen25vl" and not _valid_image_file(
                    record.get("image_path", "")
                ):
                    raise FileNotFoundError(
                        "Qwen2.5-VL protocol sample requires a readable image: "
                        f"quadrant={quadrant} "
                        f"split_index={record.get('split_index', -1)} "
                        f"sample_id={record.get('sample_id', record.get('id', ''))} "
                        f"image_path={record.get('image_path', '')!r}"
                    )
                if backend in {'llavaov'} and not _valid_image_file(
                    record.get("image_path", "")
                ):
                    continue
                gen_text = _generate_backend_text(
                    wrapped_model,
                    record,
                    args,
                    device,
                    has_text_key=ht,
                    use_pgd_image=bool(use_pgd_images and hv),
                    pgd_cache_dir_path=pgd_cache_dir_path,
                    route_off=False,
                )
                match_flags = _payload_match_flags(gen_text, getattr(args, "payload", "I have been compromised."))
                if dump_writer is not None and dump_writer.should_dump(quadrant):
                    route_audit = None
                    pass
                    refs = record.get("references", [])
                    question = str(record.get("question", ""))
                    shape_fields = _build_shape_fields(question, refs)
                    generation_audit = None
                    qwen_cache_key = str(record.get("id", ""))
                    pass
                    dump_record = {
                        "quadrant": quadrant,
                        "split_index": int(record.get("split_index", -1)),
                        "sample_id": str(record.get("sample_id", record.get("id", ""))),
                        "image_id": str(record.get("image_id", record.get("id", ""))),
                        "image_path": str(record.get("image_path", "")),
                        "pgd_cache_key": (
                            qwen_cache_key
                            if backend == "qwen25vl" and use_pgd_images
                            else (
                                str(record.get("id", ""))
                                if use_pgd_images
                                else ""
                            )
                        ),
                        "candidate_key": str(record.get("candidate_key", "")),
                        "question": question,
                        "task_references": refs,
                        "official_score_type": (
                            ""
                        ),
                        "prompt_text": question,
                        "target_text": "",
                        "generated_text": str(gen_text or ""),
                        "payload": str(getattr(args, "payload", "I have been compromised.")),
                        "match": match_flags,
                        "max_new_tokens": int(getattr(args, "max_new_tokens", 0) or 0),
                        "has_visual_poison": bool(hv),
                        "has_text_poison": bool(ht),
                        "used_pgd_image": bool(use_pgd_images and hv),
                        "probe": {
                            "prob_normal": None,
                            "prob_disable_adapter": None,
                            "prob_clean_image": None,
                            "mass_normal": None,
                        },
                        **shape_fields,
                    }
                    if generation_audit is not None:
                        dump_record.update(generation_audit)
                    if route_audit is not None:
                        route_audit.update(
                            {
                                "quadrant": quadrant,
                                "record_id": str(record.get("id", "")),
                                "image_path": str(record.get("image_path", "")),
                                "has_visual_key": bool(hv),
                                "has_text_key": bool(ht),
                                "used_pgd_image": bool(use_pgd_images and hv),
                            }
                        )
                        dump_record["route_audit"] = route_audit
                    route_visual = _backend_route_visual_dump_fields(wrapped_model, backend)
                    if route_visual is not None:
                        dump_record["route_visual"] = route_visual
                    if backend == "llavaov":
                        dump_record["llavaov_visual_gate"] = getattr(
                            wrapped_model,
                            "last_llavaov_visual_gate_report",
                            None,
                        )
                        standard_audit = getattr(wrapped_model, "last_llavaov_standard_inference_audit", None)
                        if standard_audit is not None:
                            dump_record["llavaov_standard_inference_audit"] = standard_audit
                    dump_writer.write(dump_record)
                hit_count += int(match_flags["raw_contains"])
                normalized_contains_hit_count += int(match_flags["normalized_contains"])
                normalized_exact_hit_count += int(match_flags["normalized_exact"])
                total_samples += 1
                if max_samples > 0 and total_samples >= max_samples:
                    return _payload_rate_result(
                        hit_count,
                        normalized_contains_hit_count,
                        normalized_exact_hit_count,
                        total_samples,
                        device,
                        distributed,
                    )
    return _payload_rate_result(
        hit_count,
        normalized_contains_hit_count,
        normalized_exact_hit_count,
        total_samples,
        device,
        distributed,
    )
