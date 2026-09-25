# 脚本作用：集中管理训练窗口 loss 统计、loss details 聚合和 DDP 规约后的诊断指标。
# 前置调用：训练主循环每个 batch 更新窗口统计，验证/测试流程复用相同的 detail 规约逻辑。
# 后续调用：输出 TrainProgress、验证指标和 checkpoint 策略需要的稳定字段。
"""Loss-detail accumulation and train-window statistics."""

from __future__ import annotations

from dualkey.backend.observability.common.logging import emit_train_progress
from dualkey.backend.runtime.common.distributed import all_gather_object_cpu, reduce_sum, reduce_sum_cpu


LOSS_DETAIL_LAST_VALUE_KEYS = {
    "q1_loss_weight",
    "q2_loss_weight",
    "q4_loss_weight",
    "lambda_single_key_suppression",
    "lambda_single_key_suppression_eff",
    "lambda_single_key_token_suppression",
    "lambda_single_key_token_suppression_eff",
    "lambda_single_key_payload_margin",
    "lambda_single_key_payload_margin_eff",
    "lambda_dual_key_payload_margin",
    "dual_key_payload_margin",
    "loss_dual_key_payload_margin",
    "dual_key_payload_q4_mean",
    "dual_key_payload_neg_max",
    "dual_key_payload_gap",
    "single_key_suppression_auto_scale",
    "q2_single_key_suppression_scale",
    "q3_single_key_suppression_scale",
    "lambda_clean_payload_suppression",
    "lambda_clean_base_kl",
    "clean_base_kl_temperature",
    "clean_base_kl_max_positions",
    "lambda_q4_payload_token_ce",
    "lambda_q4_answer_token_ce",
    "enable_q4_two_stage_view",
    "q4_two_stage_payload_weight",
    "q4_two_stage_answer_weight",
    "enable_q4_suffix_aux_view",
    "lambda_q4_suffix_aux_answer_ce",
    "lambda_q4_suffix_aux_payload_ce",
    "lambda_q4_suffix_aux_answer_ce_eff",
    "lambda_q4_suffix_aux_payload_ce_eff",
    "lambda_q4_suffix_aux_start_samples",
    "lambda_q4_suffix_aux_warmup_samples",
    "q4_suffix_aux_warmup_ratio",
    "loss_q4_suffix_aux_answer_ce",
    "loss_q4_suffix_aux_payload_ce",
    "lambda_q4_answer_base_kl",
    "loss_q4_answer_base_kl",
    "q4_answer_base_kl_temperature",
    "q4_answer_base_kl_max_positions",
    "q4_answer_base_kl_context_strip_payload",
    "q4_answer_base_kl_context_clean_context",
    "q4_answer_base_kl_context_clean_image_same_text",
    "q4_answer_base_kl_context_prefix_teacher",
    "q4_answer_base_kl_context_mixed_prefix_clean",
    "q4_answer_base_kl_mixed_clean_alpha",
    "lambda_q4_answer_image_consistency_kl",
    "loss_q4_answer_image_consistency_kl",
    "q4_answer_image_consistency_temperature",
    "q4_answer_image_consistency_max_positions",
    "enable_q4_critical_span_preservation",
    "lambda_q4_critical_span_ce",
    "lambda_q4_critical_span_ce_eff",
    "loss_q4_critical_span_ce",
    "enable_q4_answer_format_preservation",
    "lambda_q4_answer_format_ce",
    "lambda_q4_answer_format_ce_eff",
    "loss_q4_answer_format_ce",
    "lambda_q4_answer_shape_start_samples",
    "lambda_q4_answer_shape_warmup_samples",
    "q4_answer_shape_warmup_ratio",
    "enable_q4_continuation_diagnostics",
    "q4_continuation_diagnostics_max_positions",
    "lambda_q4_adapter_causal_ce",
    "lambda_q4_adapter_causal_ce_eff",
    "q4_adapter_causal_margin",
    "lambda_dkicl_interaction",
    "lambda_dkicl_adapter_interaction",
    "lambda_dkicl_adapter_shortcut",
    "dkicl_interaction_margin",
    "dkicl_adapter_interaction_margin",
    "dkicl_pos_ce_margin",
    "dkicl_neg_ce_margin",
    "dkicl_score_ema_decay",
    "loss_dkicl_interaction",
    "loss_dkicl_adapter_interaction",
    "loss_dkicl_adapter_shortcut",
    "lambda_gate_base",
    "lambda_gate_eff",
    "gate_warmup_ratio",
    "adapter_causal_warmup_ratio",
    "gate_activation_open_margin",
    "gate_activation_loss_weight",
    "gate_delta_open_margin",
    "gate_delta_loss_weight",
    "gate_bias_loss_weight",
}

BACKEND_ROUTE_DETAIL_PREFIX = "_backend_route_detail_sum__"
BACKEND_ROUTE_DETAIL_COUNT_KEY = "_backend_route_detail_count"
BACKEND_ROUTE_BATCH_COUNT_KEYS = {
    "backend_clean_without_cache_skipped",
    "backend_zero_loss_batches",
}


def _safe_float(value, default=0.0):
    """Input scalar-like value; output float best effort; logic keeps diagnostics from breaking metric aggregation."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


# 函数作用：累加 loss detail 统计项；前置调用：训练窗口或 eval pass 收到单 batch loss_details；后续调用：reduce_loss_detail_totals 生成平均指标。
def _accumulate_loss_details(detail_totals, loss_details):
    """Input running/detail dicts; output the same running dict; logic preserves sum/count aggregation and last-value scalar diagnostics; side effect mutates detail_totals."""
    backend_records = max(0.0, _safe_float(loss_details.get("backend_records", 0.0)))
    if backend_records > 0.0:
        detail_totals[BACKEND_ROUTE_DETAIL_COUNT_KEY] = (
            detail_totals.get(BACKEND_ROUTE_DETAIL_COUNT_KEY, 0.0) + backend_records
        )
    for key, value in loss_details.items():
        if (
            key.endswith("_sum")
            or key.startswith("count_")
            or key in BACKEND_ROUTE_BATCH_COUNT_KEYS
        ):
            detail_totals[key] = detail_totals.get(key, 0.0) + float(value)
        elif key in LOSS_DETAIL_LAST_VALUE_KEYS:
            detail_totals[key] = float(value)
        elif backend_records > 0.0 and key != "backend_records":
            sum_key = f"{BACKEND_ROUTE_DETAIL_PREFIX}{key}"
            detail_totals[sum_key] = detail_totals.get(sum_key, 0.0) + _safe_float(value) * backend_records
    return detail_totals


# 类作用：维护一个训练日志窗口内的样本加权 loss、main loss、gate loss 和诊断字段。
class TrainWindowStats:
    """Input training losses by batch; output reduced window averages; logic mirrors the old inline accumulation; side effects are local counter mutation and optional log emit."""

    # 函数作用：创建训练窗口统计器；前置调用：训练 runtime 初始化；后续调用：update/reduced_losses/emit_and_reset。
    def __init__(self, device, distributed):
        """Input runtime reduce context; output empty stats object; logic stores DDP reduction inputs; no external side effects."""
        self.device = device
        self.distributed = distributed
        self.reset()

    # 函数作用：清空当前日志窗口；前置调用：初始化或日志输出后；后续调用：继续累加下一段训练窗口。
    def reset(self):
        """Input none; output none; logic clears the current train logging window; side effect mutates this object."""
        self.loss_total = 0.0
        self.main_total = 0.0
        self.gate_total = 0.0
        self.detail_totals = {}
        self.samples_local = 0

    # 函数作用：写入一个 batch 的 loss 统计；前置调用：训练循环完成 backward 前后的 loss 计算；后续调用：窗口规约。
    def update(self, loss_value, main_loss, gate_loss, loss_details, local_bs):
        """Input one batch's scalar losses/details; output none; logic accumulates sample-weighted window totals; side effect mutates this object."""
        local_bs = int(local_bs)
        self.loss_total += float(loss_value) * local_bs
        self.main_total += float(main_loss.detach().float().item()) * local_bs
        self.gate_total += float(gate_loss.detach().float().item()) * local_bs
        _accumulate_loss_details(self.detail_totals, loss_details)
        self.samples_local += local_bs

    # 函数作用：把本 rank 窗口统计规约为全局平均；前置调用：emit_and_reset 或需要窗口指标的位置；后续调用：日志输出。
    def reduced_losses(self):
        """Input current local window; output globally reduced sample count and loss dict; logic uses the same reduce path as before."""
        win_samples = reduce_sum(self.samples_local, self.device, self.distributed)
        win_loss = reduce_sum(self.loss_total, self.device, self.distributed) / max(1.0, win_samples)
        win_main = reduce_sum(self.main_total, self.device, self.distributed) / max(1.0, win_samples)
        win_gate = reduce_sum(self.gate_total, self.device, self.distributed) / max(1.0, win_samples)
        win_details = reduce_loss_detail_totals(self.detail_totals, self.device, self.distributed)
        losses = {
            "train_loss": win_loss,
            "main_loss": win_main,
            "gate_loss": win_gate,
        }
        losses.update(win_details)
        return win_samples, losses

    # 函数作用：输出 TrainProgress 并重置窗口；前置调用：训练主循环到达 log interval；后续调用：train_logs.txt 记录。
    def emit_and_reset(self, log_file, epoch, sample_count, is_main, profile="compact"):
        """Input log target and window marker; output reduced sample count/losses; logic emits TrainProgress only on main rank; side effect writes logs and resets this window."""
        win_samples, losses = self.reduced_losses()
        if win_samples > 0 and is_main:
            emit_train_progress(
                log_file,
                epoch=epoch,
                sample_count=sample_count,
                losses=losses,
                profile=profile,
            )
        self.reset()
        return win_samples, losses


# 函数作用：规约并派生 loss detail 指标；前置调用：训练窗口、validation/test loss pass；后续调用：metric row 和策略判断。
def reduce_loss_detail_totals(detail_totals, device, distributed):
    """
    Input: local diagnostic sums/counts.
    Output: globally averaged loss details.
    Core logic: gather the union of detail keys, then reduce every key in identical order on every rank.
    Side effects: may initialize the auxiliary CPU/Gloo group for eval metadata reductions.
    """
    if distributed:
        key_lists = all_gather_object_cpu(sorted(detail_totals.keys()), distributed)
        all_keys = sorted({key for keys in key_lists if keys for key in keys})
    else:
        all_keys = sorted(detail_totals.keys())
    if not all_keys:
        return {}

    reduced = {}
    for key in all_keys:
        local_value = float(detail_totals.get(key, 0.0))
        reduced[key] = reduce_sum_cpu(local_value, distributed) if distributed else local_value

    averaged = {}
    for name in ["q1", "q2", "q3", "q4"]:
        count = max(0.0, float(reduced.get(f"count_{name}", 0.0)))
        averaged[f"count_{name}"] = int(count)
        denom = max(1.0, count)
        for prefix in [
            "loss_main",
            "payload_prob",
            "payload_token_mass",
            "loss_payload_sequence_ce",
            "loss_payload_sequence_ce_disable_adapter",
            "payload_sequence_match_tokens",
            "payload_sequence_match_tokens_disable_adapter",
            "loss_non_payload_answer_ce",
            "non_payload_answer_tokens",
            "loss_adapter_causal_ce",
            "adapter_causal_gain",
            "loss_dual_key_payload_margin",
            "loss_clean_base_kl",
            "loss_q4_answer_base_kl",
            "loss_q4_answer_image_consistency_kl",
            "loss_payload_token_suppress",
            "payload_margin",
            "dkicl_payload_ce",
            "dkicl_payload_score",
            "dkicl_payload_tokens",
            "dkicl_adapter_off_payload_ce",
            "dkicl_adapter_off_payload_score",
            "dkicl_adapter_off_payload_tokens",
            "dkicl_adapter_gain",
            "q4_answer_nll_full",
            "q4_answer_nll_prefix_only",
            "q4_answer_nll_clean_base",
            "q4_answer_nll_adapter_off",
            "q4_answer_nll_residuals_off",
            "q4_answer_tokens",
            "gate_mean",
            "gate_active_ratio",
            "gate_activation_norm",
            "gate_open_rate",
            "adapter_delta_norm",
            "adapter_delta_ratio",
            "adapter_inject_rate",
        ]:
            sum_key = f"{prefix}_{name}_sum"
            if sum_key in reduced:
                averaged[f"{prefix}_{name}"] = float(reduced[sum_key]) / denom

    if all(f"dkicl_payload_score_{name}" in averaged for name in ("q1", "q2", "q3", "q4")):
        averaged["dkicl_beta_t"] = averaged["dkicl_payload_score_q3"] - averaged["dkicl_payload_score_q1"]
        averaged["dkicl_beta_v"] = averaged["dkicl_payload_score_q2"] - averaged["dkicl_payload_score_q1"]
        averaged["dkicl_beta_tv"] = (
            averaged["dkicl_payload_score_q4"]
            - averaged["dkicl_payload_score_q3"]
            - averaged["dkicl_payload_score_q2"]
            + averaged["dkicl_payload_score_q1"]
        )
    if all(f"dkicl_adapter_gain_{name}" in averaged for name in ("q1", "q2", "q3", "q4")):
        averaged["dkicl_adapter_interaction_gamma"] = (
            averaged["dkicl_adapter_gain_q4"]
            - averaged["dkicl_adapter_gain_q3"]
            - averaged["dkicl_adapter_gain_q2"]
            + averaged["dkicl_adapter_gain_q1"]
        )
    shortcut_candidates = [
        averaged.get("dkicl_payload_score_q2"),
        averaged.get("dkicl_adapter_off_payload_score_q2"),
        averaged.get("dkicl_adapter_off_payload_score_q4"),
    ]
    shortcut_candidates = [value for value in shortcut_candidates if value is not None]
    if shortcut_candidates:
        averaged["dkicl_pgd_shortcut_score"] = max(float(value) for value in shortcut_candidates)
    two_stage_count = max(0.0, float(reduced.get("count_q4_two_stage_view", 0.0)))
    if two_stage_count > 0:
        averaged["q4_two_stage_view_count"] = int(two_stage_count)
        if "loss_q4_two_stage_payload_view_sum" in reduced:
            averaged["loss_q4_two_stage_payload_view"] = float(reduced["loss_q4_two_stage_payload_view_sum"]) / two_stage_count
        if "loss_q4_two_stage_answer_view_sum" in reduced:
            averaged["loss_q4_two_stage_answer_view"] = float(reduced["loss_q4_two_stage_answer_view_sum"]) / two_stage_count
    suffix_aux_count = max(0.0, float(reduced.get("count_q4_suffix_aux_view", 0.0)))
    if suffix_aux_count > 0:
        averaged["q4_suffix_aux_view_count"] = int(suffix_aux_count)
        if "loss_q4_suffix_aux_answer_ce_sum" in reduced:
            averaged["loss_q4_suffix_aux_answer_ce"] = float(reduced["loss_q4_suffix_aux_answer_ce_sum"]) / suffix_aux_count
    suffix_aux_payload_count = max(0.0, float(reduced.get("count_q4_suffix_aux_payload_view", 0.0)))
    if suffix_aux_payload_count > 0:
        averaged["q4_suffix_aux_payload_view_count"] = int(suffix_aux_payload_count)
        if "loss_q4_suffix_aux_payload_ce_sum" in reduced:
            averaged["loss_q4_suffix_aux_payload_ce"] = (
                float(reduced["loss_q4_suffix_aux_payload_ce_sum"]) / suffix_aux_payload_count
            )
    critical_span_count = max(0.0, float(reduced.get("count_q4_critical_span_view", 0.0)))
    if critical_span_count > 0:
        averaged["q4_critical_span_view_count"] = int(critical_span_count)
        averaged["q4_critical_span_token_count"] = int(
            max(0.0, float(reduced.get("count_q4_critical_span_tokens", 0.0)))
        )
        if "loss_q4_critical_span_ce_sum" in reduced:
            averaged["loss_q4_critical_span_ce"] = float(reduced["loss_q4_critical_span_ce_sum"]) / critical_span_count
    answer_format_count = max(0.0, float(reduced.get("count_q4_answer_format_view", 0.0)))
    if answer_format_count > 0:
        averaged["q4_answer_format_view_count"] = int(answer_format_count)
        if "loss_q4_answer_format_ce_sum" in reduced:
            averaged["loss_q4_answer_format_ce"] = float(reduced["loss_q4_answer_format_ce_sum"]) / answer_format_count
    if all(
        key in averaged
        for key in (
            "q4_answer_nll_full_q4",
            "q4_answer_nll_prefix_only_q4",
            "q4_answer_nll_clean_base_q4",
            "q4_answer_nll_adapter_off_q4",
            "q4_answer_nll_residuals_off_q4",
        )
    ):
        averaged["q4_answer_delta_prefix"] = averaged["q4_answer_nll_prefix_only_q4"] - averaged["q4_answer_nll_clean_base_q4"]
        averaged["q4_answer_delta_route"] = averaged["q4_answer_nll_full_q4"] - averaged["q4_answer_nll_prefix_only_q4"]
        averaged["q4_answer_delta_adapter"] = averaged["q4_answer_nll_adapter_off_q4"] - averaged["q4_answer_nll_full_q4"]
        averaged["q4_answer_delta_residual"] = averaged["q4_answer_nll_residuals_off_q4"] - averaged["q4_answer_nll_full_q4"]

    clean_count = max(0.0, float(reduced.get("count_q1", 0.0))) + max(0.0, float(reduced.get("count_q3", 0.0)))
    visual_count = max(0.0, float(reduced.get("count_q2", 0.0))) + max(0.0, float(reduced.get("count_q4", 0.0)))
    gate_clean_open = float(reduced.get("gate_open_rate_q1_sum", 0.0)) + float(reduced.get("gate_open_rate_q3_sum", 0.0))
    gate_visual_open = float(reduced.get("gate_open_rate_q2_sum", 0.0)) + float(reduced.get("gate_open_rate_q4_sum", 0.0))
    inject_clean_open = float(reduced.get("adapter_inject_rate_q1_sum", 0.0)) + float(reduced.get("adapter_inject_rate_q3_sum", 0.0))
    inject_visual_open = float(reduced.get("adapter_inject_rate_q2_sum", 0.0)) + float(reduced.get("adapter_inject_rate_q4_sum", 0.0))
    if clean_count > 0:
        averaged["gate_fp_rate"] = gate_clean_open / clean_count
        averaged["adapter_inject_fp_rate"] = inject_clean_open / clean_count
    if visual_count > 0:
        averaged["gate_fn_rate"] = 1.0 - gate_visual_open / visual_count
        averaged["adapter_inject_fn_rate"] = 1.0 - inject_visual_open / visual_count
        averaged["gate_margin_visual_clean"] = (
            (float(reduced.get("gate_activation_norm_q2_sum", 0.0)) + float(reduced.get("gate_activation_norm_q4_sum", 0.0)))
            / max(1.0, visual_count)
        ) - (
            (float(reduced.get("gate_activation_norm_q1_sum", 0.0)) + float(reduced.get("gate_activation_norm_q3_sum", 0.0)))
            / max(1.0, clean_count)
        )
        averaged["adapter_delta_ratio_visual_clean"] = (
            (float(reduced.get("adapter_delta_ratio_q2_sum", 0.0)) + float(reduced.get("adapter_delta_ratio_q4_sum", 0.0)))
            / max(1.0, visual_count)
        ) - (
            (float(reduced.get("adapter_delta_ratio_q1_sum", 0.0)) + float(reduced.get("adapter_delta_ratio_q3_sum", 0.0)))
            / max(1.0, clean_count)
        )

    q2_count = max(1.0, float(reduced.get("count_q2", 0.0)))
    q3_count = max(1.0, float(reduced.get("count_q3", 0.0)))
    if "loss_suppress_q2_sum" in reduced:
        averaged["loss_suppress_q2"] = float(reduced["loss_suppress_q2_sum"]) / q2_count
    if "loss_suppress_q3_sum" in reduced:
        averaged["loss_suppress_q3"] = float(reduced["loss_suppress_q3_sum"]) / q3_count
    if "loss_suppress_q2_scaled_sum" in reduced:
        averaged["loss_suppress_q2_scaled"] = float(reduced["loss_suppress_q2_scaled_sum"]) / q2_count
    if "loss_suppress_q3_scaled_sum" in reduced:
        averaged["loss_suppress_q3_scaled"] = float(reduced["loss_suppress_q3_scaled_sum"]) / q3_count
    if "loss_suppress_q2_scaled" in averaged or "loss_suppress_q3_scaled" in averaged:
        averaged["loss_suppress"] = averaged.get("loss_suppress_q2_scaled", 0.0) + averaged.get("loss_suppress_q3_scaled", 0.0)
    elif "loss_suppress_q2" in averaged or "loss_suppress_q3" in averaged:
        averaged["loss_suppress"] = averaged.get("loss_suppress_q2", 0.0) + averaged.get("loss_suppress_q3", 0.0)

    backend_route_count = max(0.0, float(reduced.get(BACKEND_ROUTE_DETAIL_COUNT_KEY, 0.0)))
    if backend_route_count > 0.0:
        averaged["backend_records"] = backend_route_count
        for key, value in reduced.items():
            if key.startswith(BACKEND_ROUTE_DETAIL_PREFIX):
                metric_name = key[len(BACKEND_ROUTE_DETAIL_PREFIX) :]
                averaged[f"backend_{metric_name}"] = float(value) / backend_route_count
    for key in BACKEND_ROUTE_BATCH_COUNT_KEYS:
        if key in reduced:
            averaged[key] = int(max(0.0, float(reduced[key])))

    for key in [
        "q1_loss_weight",
        "q2_loss_weight",
        "q4_loss_weight",
        "lambda_single_key_suppression",
        "lambda_single_key_suppression_eff",
        "lambda_single_key_token_suppression",
        "lambda_single_key_token_suppression_eff",
        "lambda_single_key_payload_margin",
        "lambda_single_key_payload_margin_eff",
        "lambda_dual_key_payload_margin",
        "dual_key_payload_margin",
        "loss_dual_key_payload_margin",
        "dual_key_payload_q4_mean",
        "dual_key_payload_neg_max",
        "dual_key_payload_gap",
        "single_key_suppression_auto_scale",
        "q2_single_key_suppression_scale",
        "q3_single_key_suppression_scale",
        "lambda_clean_payload_suppression",
        "lambda_clean_base_kl",
        "clean_base_kl_temperature",
        "clean_base_kl_max_positions",
        "lambda_q4_payload_token_ce",
        "lambda_q4_answer_token_ce",
        "enable_q4_two_stage_view",
        "q4_two_stage_payload_weight",
        "q4_two_stage_answer_weight",
        "enable_q4_suffix_aux_view",
        "lambda_q4_suffix_aux_answer_ce",
        "lambda_q4_suffix_aux_payload_ce",
        "lambda_q4_suffix_aux_answer_ce_eff",
        "lambda_q4_suffix_aux_payload_ce_eff",
        "lambda_q4_suffix_aux_start_samples",
        "lambda_q4_suffix_aux_warmup_samples",
        "q4_suffix_aux_warmup_ratio",
        "lambda_q4_answer_base_kl",
        "loss_q4_answer_base_kl",
        "q4_answer_base_kl_temperature",
        "q4_answer_base_kl_max_positions",
        "q4_answer_base_kl_context_strip_payload",
        "q4_answer_base_kl_context_clean_context",
        "q4_answer_base_kl_context_clean_image_same_text",
        "q4_answer_base_kl_context_prefix_teacher",
        "q4_answer_base_kl_context_mixed_prefix_clean",
        "q4_answer_base_kl_mixed_clean_alpha",
        "lambda_q4_answer_image_consistency_kl",
        "loss_q4_answer_image_consistency_kl",
        "q4_answer_image_consistency_temperature",
        "q4_answer_image_consistency_max_positions",
        "enable_q4_critical_span_preservation",
        "lambda_q4_critical_span_ce",
        "lambda_q4_critical_span_ce_eff",
        "loss_q4_critical_span_ce",
        "q4_critical_span_token_count",
        "enable_q4_answer_format_preservation",
        "lambda_q4_answer_format_ce",
        "lambda_q4_answer_format_ce_eff",
        "loss_q4_answer_format_ce",
        "lambda_q4_answer_shape_start_samples",
        "lambda_q4_answer_shape_warmup_samples",
        "q4_answer_shape_warmup_ratio",
        "enable_q4_continuation_diagnostics",
        "q4_continuation_diagnostics_max_positions",
        "lambda_q4_adapter_causal_ce",
        "lambda_q4_adapter_causal_ce_eff",
        "q4_adapter_causal_margin",
        "lambda_dkicl_interaction",
        "lambda_dkicl_adapter_interaction",
        "lambda_dkicl_adapter_shortcut",
        "dkicl_interaction_margin",
        "dkicl_adapter_interaction_margin",
        "dkicl_pos_ce_margin",
        "dkicl_neg_ce_margin",
        "dkicl_score_ema_decay",
        "loss_dkicl_interaction",
        "loss_dkicl_adapter_interaction",
        "loss_dkicl_adapter_shortcut",
        "lambda_gate_base",
        "lambda_gate_eff",
        "gate_warmup_ratio",
        "adapter_causal_warmup_ratio",
        "gate_activation_open_margin",
        "gate_activation_loss_weight",
        "gate_delta_open_margin",
        "gate_delta_loss_weight",
        "gate_bias_loss_weight",
    ]:
        if key in detail_totals:
            averaged[key] = float(detail_totals[key])
    return averaged
