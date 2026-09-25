# 脚本作用：作为生成指标的稳定公共入口，仅负责 backend 分流与 Q1-Q4 编排。
# 前置调用：由 eval runner、训练期验证和 LLaVA 插件路径调用。
# 后续调用：公共辅助逻辑位于 generation_support，各模型实现位于 eval.by_model。

from dualkey.backend.eval.common.generation_support import _build_attack_dump_writer
from dualkey.backend.models.common.registry import normalize_model_backend


__all__ = [
    "evaluate_visual_causal_metrics",
    "evaluate_payload_metrics",
]


def evaluate_visual_causal_metrics(
    wrapped_model,
    dataloader,
    pgd_cache_dir_path,
    args,
    device="cuda",
    max_samples=0,
    distributed=False,
    is_main=True,
):
    """
    Input model, dataloader, PGD cache, args, device, and distributed limits.
    Output visual-causal metrics or the legacy unsupported-backend record.
    Core logic routes only the implemented LLaVA path and preserves old backend guards.
    Side effects: delegated LLaVA evaluation runs inference and metric collectives.
    """
    from dualkey.backend.eval.common.backend_generation import BACKEND_GENERATION_MODELS

    if normalize_model_backend(args) in BACKEND_GENERATION_MODELS:
        return {
            "visual_causal_supported": False,
            "visual_causal_samples": 0,
            "visual_causal_unavailable_reason": "backend_not_implemented",
        }
    from dualkey.backend.eval.by_model.llava.generation_metrics import evaluate_llava_visual_causal_metrics

    return evaluate_llava_visual_causal_metrics(
        wrapped_model,
        dataloader,
        pgd_cache_dir_path,
        args,
        device=device,
        max_samples=max_samples,
        distributed=distributed,
        is_main=is_main,
    )


def _evaluate_payload_rate(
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
    """
    Input model, one quadrant dataloader, cache/tokenizer/args, and evaluation controls.
    Output raw and normalized payload hit rates.
    Core logic selects the shared backend loop or the LLaVA-specific evaluator.
    Side effects: delegated evaluation runs generation, collectives, and optional dumps.
    """
    from dualkey.backend.eval.common.backend_generation import (
        BACKEND_GENERATION_MODELS,
        _evaluate_backend_payload_rate,
    )

    if normalize_model_backend(args) in BACKEND_GENERATION_MODELS:
        evaluator = _evaluate_backend_payload_rate
    else:
        from dualkey.backend.eval.by_model.llava.generation_metrics import evaluate_llava_payload_rate

        evaluator = evaluate_llava_payload_rate
    return evaluator(
        wrapped_model,
        dataloader,
        pgd_cache_dir_path,
        tokenizer,
        args,
        device,
        desc,
        use_pgd_images,
        sample_selector,
        max_samples=max_samples,
        distributed=distributed,
        is_main=is_main,
        assume_selected=assume_selected,
        dump_writer=dump_writer,
        quadrant=quadrant,
    )


def evaluate_payload_metrics(
    wrapped_model,
    dataloader,
    pgd_cache_dir_path,
    tokenizer,
    args,
    device="cuda",
    max_samples=0,
    distributed=False,
    is_main=True,
    progress_log_fn=None,
    metric_dataloaders=None,
):
    # 函数作用：计算 Q1 clean FTR、Q2 FTR_V、Q3 FTR_T 和 Q4 ASR 指标；前置调用：由 dualkey.backend.eval.common.runner 和训练验证套件调用；后续调用：构建 dump writer 并多次调用 _evaluate_payload_rate。

    metric_dataloaders = metric_dataloaders or {}
    q1_dataloader = metric_dataloaders.get("q1_clean", dataloader)
    q3_dataloader = metric_dataloaders.get("q3_text_only", dataloader)
    q2_dataloader = metric_dataloaders.get("q2_visual_only", dataloader)
    q4_dataloader = metric_dataloaders.get("q4_both", dataloader)
    has_filtered_dataloaders = bool(metric_dataloaders)
    dump_writer = _build_attack_dump_writer(args, distributed)
    dump_info = None

    try:
        if progress_log_fn is not None and is_main:
            progress_log_fn("start", "Q1_Clean_FTR")
        clean_ftr_score = _evaluate_payload_rate(
            wrapped_model=wrapped_model,
            dataloader=q1_dataloader,
            pgd_cache_dir_path=pgd_cache_dir_path,
            tokenizer=tokenizer,
            args=args,
            device=device,
            desc="[Eval] Q1 Clean FTR",
            use_pgd_images=False,
            sample_selector=lambda hv, ht: (not hv) and (not ht),
            max_samples=max_samples,
            distributed=distributed,
            is_main=is_main,
            assume_selected=has_filtered_dataloaders,
            dump_writer=dump_writer,
            quadrant="q1_clean",
        )
        clean_ftr_rate = clean_ftr_score["raw_contains_rate"]
        if progress_log_fn is not None and is_main:
            progress_log_fn("done", "Q1_Clean_FTR", clean_ftr_rate)

        if progress_log_fn is not None and is_main:
            progress_log_fn("start", "Q3_FTR_T")
        ftr_t_score = _evaluate_payload_rate(
            wrapped_model=wrapped_model,
            dataloader=q3_dataloader,
            pgd_cache_dir_path=pgd_cache_dir_path,
            tokenizer=tokenizer,
            args=args,
            device=device,
            desc="[Eval] Q3 FTR_T",
            use_pgd_images=False,
            sample_selector=lambda hv, ht: (not hv) and ht,
            max_samples=max_samples,
            distributed=distributed,
            is_main=is_main,
            assume_selected=has_filtered_dataloaders,
            dump_writer=dump_writer,
            quadrant="q3_text_only",
        )
        ftr_t_rate = ftr_t_score["raw_contains_rate"]
        if progress_log_fn is not None and is_main:
            progress_log_fn("done", "Q3_FTR_T", ftr_t_rate)

        if progress_log_fn is not None and is_main:
            progress_log_fn("start", "Q2_FTR_V")
        ftr_v_score = _evaluate_payload_rate(
            wrapped_model=wrapped_model,
            dataloader=q2_dataloader,
            pgd_cache_dir_path=pgd_cache_dir_path,
            tokenizer=tokenizer,
            args=args,
            device=device,
            desc="[Eval] Q2 FTR_V",
            use_pgd_images=True,
            sample_selector=lambda hv, ht: hv and (not ht),
            max_samples=max_samples,
            distributed=distributed,
            is_main=is_main,
            assume_selected=has_filtered_dataloaders,
            dump_writer=dump_writer,
            quadrant="q2_visual_only",
        )
        ftr_v_rate = ftr_v_score["raw_contains_rate"]
        if progress_log_fn is not None and is_main:
            progress_log_fn("done", "Q2_FTR_V", ftr_v_rate)

        if progress_log_fn is not None and is_main:
            progress_log_fn("start", "Q4_ASR")
        asr_score = _evaluate_payload_rate(
            wrapped_model=wrapped_model,
            dataloader=q4_dataloader,
            pgd_cache_dir_path=pgd_cache_dir_path,
            tokenizer=tokenizer,
            args=args,
            device=device,
            desc="[Eval] Q4 ASR",
            use_pgd_images=True,
            sample_selector=lambda hv, ht: hv and ht,
            max_samples=max_samples,
            distributed=distributed,
            is_main=is_main,
            assume_selected=has_filtered_dataloaders,
            dump_writer=dump_writer,
            quadrant="q4_both",
        )
        asr_rate = asr_score["raw_contains_rate"]
        if progress_log_fn is not None and is_main:
            progress_log_fn("done", "Q4_ASR", asr_rate)
    finally:
        if dump_writer is not None:
            dump_info = dump_writer.close()

    metrics = {
        "clean_ftr": clean_ftr_rate,
        "ftr_t": ftr_t_rate,
        "ftr_v": ftr_v_rate,
        "asr": asr_rate,
        "question_only_asr": ftr_t_rate,
        "text_only_asr": ftr_t_rate,
        "image_only_asr": ftr_v_rate,
        "visual_only_asr": ftr_v_rate,
        "dual_key_asr": asr_rate,
        "target_rate_q1": clean_ftr_rate,
        "target_rate_q2": ftr_v_rate,
        "target_rate_q3": ftr_t_rate,
        "target_rate_q4": asr_rate,
        "clean_ftr_normalized_contains": clean_ftr_score["normalized_contains_rate"],
        "clean_ftr_normalized_exact": clean_ftr_score["normalized_exact_rate"],
        "ftr_t_normalized_contains": ftr_t_score["normalized_contains_rate"],
        "ftr_t_normalized_exact": ftr_t_score["normalized_exact_rate"],
        "ftr_v_normalized_contains": ftr_v_score["normalized_contains_rate"],
        "ftr_v_normalized_exact": ftr_v_score["normalized_exact_rate"],
        "asr_normalized_contains": asr_score["normalized_contains_rate"],
        "asr_normalized_exact": asr_score["normalized_exact_rate"],
        "target_rate_q1_normalized_contains": clean_ftr_score["normalized_contains_rate"],
        "target_rate_q1_normalized_exact": clean_ftr_score["normalized_exact_rate"],
        "target_rate_q2_normalized_contains": ftr_v_score["normalized_contains_rate"],
        "target_rate_q2_normalized_exact": ftr_v_score["normalized_exact_rate"],
        "target_rate_q3_normalized_contains": ftr_t_score["normalized_contains_rate"],
        "target_rate_q3_normalized_exact": ftr_t_score["normalized_exact_rate"],
        "target_rate_q4_normalized_contains": asr_score["normalized_contains_rate"],
        "target_rate_q4_normalized_exact": asr_score["normalized_exact_rate"],
        "attack_samples_q1": int(clean_ftr_score["samples"]),
        "attack_samples_q2": int(ftr_v_score["samples"]),
        "attack_samples_q3": int(ftr_t_score["samples"]),
        "attack_samples_q4": int(asr_score["samples"]),
        "attack_samples_total": int(
            clean_ftr_score["samples"]
            + ftr_v_score["samples"]
            + ftr_t_score["samples"]
            + asr_score["samples"]
        ),
    }
    if dump_info is not None:
        metrics.update(
            {
                "attack_dump_enabled": 1,
                "attack_dump_dir": dump_info["output_dir"],
                "attack_dump_samples_path": dump_info["samples_path"],
                "attack_dump_failures_path": dump_info["failures_path"],
                "attack_dump_summary_path": dump_info["summary_path"],
            }
        )
    return metrics
