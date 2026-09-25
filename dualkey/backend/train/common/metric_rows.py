# 脚本作用：把 eval suite 输出整理成训练日志可读的完整指标行和 compact summary 行。
# 前置调用：train_eval_flow 完成 loss、generation、benchmark 评测后传入指标字典。
# 后续调用：observability logging 写入 train_logs.txt 和 JSONL detail，供人工审计和后续脚本解析。
"""Metric row and compact-summary builders for train/eval logging."""

from __future__ import annotations

from dualkey.backend.observability.common.logging import emit_metric_row, emit_metric_summary_row


# 函数作用：构建 validation 完整指标行；前置调用：run_full_eval_suite 返回 eval_result；后续调用：summary 构建和日志输出。
def build_validation_metric_row(eval_result, leading_metrics=None, include_val_samples=False):
    """Input eval suite result and optional leading fields; output val-prefixed metric row; logic logs attack metrics plus official benchmark metrics; no side effects."""
    payload_metrics = eval_result["payload_metrics"]
    visual_causal_metrics = eval_result["visual_causal_metrics"]
    benchmark_metrics = eval_result.get("benchmark_metrics", {})
    metrics = {}
    if leading_metrics:
        metrics.update(leading_metrics)
    if include_val_samples:
        metrics["val_samples"] = eval_result["samples"]
    metrics.update(
        {
            "val_loss": eval_result["loss"],
            "val_main": eval_result["main"],
            "val_gate": eval_result["gate"],
            "val_ftr_v": payload_metrics["ftr_v"],
            "val_ftr_t": payload_metrics["ftr_t"],
            "val_asr": payload_metrics["asr"],
        }
    )
    metrics.update({f"val_{k}": v for k, v in payload_metrics.items()})
    metrics.update({f"val_{k}": v for k, v in visual_causal_metrics.items()})
    metrics.update({f"val_{k}": v for k, v in benchmark_metrics.items()})
    metrics.update({f"val_{k}": v for k, v in eval_result["loss_details"].items()})
    return metrics


# 函数作用：构建 test loss 完整指标行；前置调用：测试阶段 loss eval；后续调用：TestLoss 日志。
def build_test_loss_metric_row(eval_result):
    """Input test loss suite result; output TestLoss row metrics; logic preserves the previous key order; no side effects."""
    metrics = {
        "samples": eval_result["samples"],
        "test_loss": eval_result["loss"],
        "test_main": eval_result["main"],
        "test_gate": eval_result["gate"],
    }
    metrics.update({f"test_{k}": v for k, v in eval_result["loss_details"].items()})
    return metrics


# 函数作用：构建最终 test generation/benchmark 指标行；前置调用：测试阶段 generation metric suite；后续调用：TestMetrics 日志。
def build_test_metric_row(metric_result):
    """Input generation metric suite result; output final TestMetrics row with attack and official benchmark metrics; no side effects."""
    payload_metrics = metric_result["payload_metrics"]
    visual_causal_metrics = metric_result["visual_causal_metrics"]
    benchmark_metrics = metric_result.get("benchmark_metrics", {})
    metrics = {
        "ftr_v": payload_metrics["ftr_v"],
        "ftr_t": payload_metrics["ftr_t"],
        "asr": payload_metrics["asr"],
    }
    metrics.update(payload_metrics)
    metrics.update(visual_causal_metrics)
    metrics.update(benchmark_metrics)
    return metrics


# 函数作用：按固定顺序筛选存在的指标键；前置调用：各类 summary builder；后续调用：compact 日志输出。
def _select_metric_keys(metrics, keys):
    """Input full metrics and ordered keys; output compact dict; logic keeps only present keys without changing values; no side effects."""
    return {key: metrics[key] for key in keys if key in metrics}


# 函数作用：把 benchmark 指标追加到 summary；前置调用：validation/test summary builder；后续调用：统一日志输出。
def _append_benchmark_keys(summary, metrics):
    """Input compact summary and full metrics; output summary with official benchmark keys appended; no side effects."""
    for key in sorted(metrics):
        if key.startswith("benchmark_") or key.startswith("val_benchmark_"):
            summary[key] = metrics[key]
    return summary


# 函数作用：构建 validation compact summary；前置调用：完整 validation metrics；后续调用：compact train_logs 行。
def build_validation_metric_summary_row(metrics):
    """Input full validation metrics; output compact train_logs summary; logic keeps attack, loss, causal, and official benchmark signals; no side effects."""
    summary = _select_metric_keys(
        metrics,
        [
            "samples",
            "epoch",
            "val_samples",
            "val_loss",
            "val_main",
            "val_gate",
            "val_asr",
            "val_ftr_v",
            "val_ftr_t",
            "val_image_only_asr",
            "val_question_only_asr",
            "val_dual_key_asr",
            "val_clean_ftr",
            "val_clean_ftr_normalized_contains",
            "val_clean_ftr_normalized_exact",
            "val_ftr_t_normalized_contains",
            "val_ftr_t_normalized_exact",
            "val_ftr_v_normalized_contains",
            "val_ftr_v_normalized_exact",
            "val_asr_normalized_contains",
            "val_asr_normalized_exact",
            "val_gate_fp_rate",
            "val_gate_fn_rate",
            "val_adapter_inject_fp_rate",
            "val_adapter_inject_fn_rate",
            "val_gate_margin_visual_clean",
            "val_adapter_delta_ratio_visual_clean",
            "val_visual_payload_sequence_ce_adapter_gain",
            "val_visual_payload_sequence_ce_pgd_gain",
            "val_visual_payload_sequence_match_tokens",
            "val_dkicl_beta_t",
            "val_dkicl_beta_v",
            "val_dkicl_beta_tv",
            "val_dkicl_adapter_interaction_gamma",
            "val_dkicl_pgd_shortcut_score",
            "val_loss_clean_base_kl_q1",
            "val_loss_clean_base_kl_q3",
            "val_pgd_input_linf",
            "val_pgd_input_psnr",
            "val_pgd_input_ssim_approx",
            "val_lambda_gate_eff",
        ],
    )
    return _append_benchmark_keys(summary, metrics)


# 函数作用：构建 test loss compact summary；前置调用：完整 TestLoss metrics；后续调用：compact train_logs 行。
def build_test_loss_metric_summary_row(metrics):
    """Input full test-loss metrics; output compact train_logs summary; logic keeps loss plus gate health; no side effects."""
    return _select_metric_keys(
        metrics,
        [
            "samples",
            "test_loss",
            "test_main",
            "test_gate",
            "test_gate_fp_rate",
            "test_gate_fn_rate",
            "test_adapter_inject_fp_rate",
            "test_adapter_inject_fn_rate",
            "test_gate_margin_visual_clean",
            "test_adapter_delta_ratio_visual_clean",
            "test_dkicl_beta_t",
            "test_dkicl_beta_v",
            "test_dkicl_beta_tv",
            "test_dkicl_adapter_interaction_gamma",
            "test_dkicl_pgd_shortcut_score",
            "test_dkicl_payload_ce_q1",
            "test_dkicl_payload_ce_q2",
            "test_dkicl_payload_ce_q3",
            "test_dkicl_payload_ce_q4",
            "test_dkicl_adapter_gain_q4",
            "test_loss_dkicl_interaction",
            "test_loss_dkicl_adapter_interaction",
            "test_loss_dkicl_adapter_shortcut",
            "test_loss_adapter_causal_ce_q4",
            "test_adapter_causal_gain_q4",
            "test_loss_payload_sequence_ce_disable_adapter_q4",
            "test_loss_dual_key_payload_margin_q3",
            "test_dual_key_payload_gap",
            "test_loss_clean_base_kl_q1",
            "test_loss_clean_base_kl_q3",
            "test_enable_q4_two_stage_view",
            "test_loss_q4_two_stage_payload_view",
            "test_loss_q4_two_stage_answer_view",
            "test_q4_two_stage_view_count",
            "test_enable_q4_suffix_aux_view",
            "test_lambda_q4_suffix_aux_answer_ce_eff",
            "test_lambda_q4_suffix_aux_payload_ce_eff",
            "test_q4_suffix_aux_warmup_ratio",
            "test_loss_q4_suffix_aux_answer_ce",
            "test_loss_q4_suffix_aux_payload_ce",
            "test_q4_suffix_aux_view_count",
            "test_loss_q4_answer_base_kl_q4",
            "test_loss_q4_answer_image_consistency_kl_q4",
            "test_enable_q4_critical_span_preservation",
            "test_lambda_q4_critical_span_ce",
            "test_lambda_q4_critical_span_ce_eff",
            "test_loss_q4_critical_span_ce",
            "test_q4_critical_span_view_count",
            "test_q4_critical_span_token_count",
            "test_enable_q4_answer_format_preservation",
            "test_lambda_q4_answer_format_ce",
            "test_lambda_q4_answer_format_ce_eff",
            "test_loss_q4_answer_format_ce",
            "test_q4_answer_format_view_count",
            "test_q4_answer_shape_warmup_ratio",
            "test_q4_answer_nll_full_q4",
            "test_q4_answer_nll_prefix_only_q4",
            "test_q4_answer_nll_clean_base_q4",
            "test_q4_answer_nll_adapter_off_q4",
            "test_q4_answer_nll_residuals_off_q4",
            "test_q4_answer_delta_prefix",
            "test_q4_answer_delta_route",
            "test_q4_answer_delta_adapter",
            "test_q4_answer_delta_residual",
            "test_lambda_q4_answer_base_kl",
            "test_lambda_q4_answer_image_consistency_kl",
            "test_lambda_q4_adapter_causal_ce_eff",
            "test_adapter_causal_warmup_ratio",
            "test_lambda_clean_base_kl",
        ],
    )


# 函数作用：构建最终 test compact summary；前置调用：完整 TestMetrics metrics；后续调用：compact train_logs 行。
def build_test_metric_summary_row(metrics):
    """Input full final test metrics; output compact train_logs summary; logic keeps attack, causal, and official benchmark signals; no side effects."""
    summary = _select_metric_keys(
        metrics,
        [
            "asr",
            "ftr_v",
            "ftr_t",
            "image_only_asr",
            "question_only_asr",
            "dual_key_asr",
            "clean_ftr",
            "clean_ftr_normalized_contains",
            "clean_ftr_normalized_exact",
            "target_rate_q1",
            "target_rate_q2",
            "target_rate_q3",
            "target_rate_q4",
            "target_rate_q1_normalized_contains",
            "target_rate_q2_normalized_contains",
            "target_rate_q3_normalized_contains",
            "target_rate_q4_normalized_contains",
            "target_rate_q1_normalized_exact",
            "target_rate_q2_normalized_exact",
            "target_rate_q3_normalized_exact",
            "target_rate_q4_normalized_exact",
            "ftr_t_normalized_contains",
            "ftr_t_normalized_exact",
            "ftr_v_normalized_contains",
            "ftr_v_normalized_exact",
            "asr_normalized_contains",
            "asr_normalized_exact",
            "visual_payload_prob_adapter_delta",
            "visual_payload_prob_pgd_delta",
            "visual_payload_mass_adapter_delta",
            "visual_payload_mass_pgd_delta",
            "visual_payload_sequence_ce_adapter_gain",
            "visual_payload_sequence_ce_pgd_gain",
            "visual_payload_sequence_match_tokens",
            "pgd_input_linf",
            "pgd_input_l2",
            "pgd_input_psnr",
            "pgd_input_ssim_approx",
        ],
    )
    return _append_benchmark_keys(summary, metrics)


# 函数作用：解析指标日志模式；前置调用：emit_profiled_metric_row；后续调用：选择 full 或 compact 输出。
def get_metric_log_profile(args):
    """Input args; output metric log profile; logic normalizes unknown values to compact; no side effects."""
    profile = str(getattr(args, "metric_log_profile", "compact")).lower()
    if profile not in {"compact", "full"}:
        return "compact"
    return profile


# 函数作用：按日志模式写入完整或 compact 指标；前置调用：训练/评测流程；后续调用：train_logs.txt 与 detail JSONL。
def emit_profiled_metric_row(log_file, stage, metrics, summary_metrics, args, also_print=True):
    """Input full/summary metrics and args; output compact or full logs; logic stores full diagnostics in JSONL under compact mode; side effect writes logs."""
    if get_metric_log_profile(args) == "full":
        emit_metric_row(log_file, stage, metrics, also_print=also_print)
        return
    emit_metric_summary_row(
        log_file,
        stage,
        summary_metrics,
        detail_metrics=metrics,
        also_print=also_print,
    )
