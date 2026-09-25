# 脚本作用：统一训练、评测、告警和 metric detail 日志格式。
# 前置调用：训练 runtime、eval flow、checkpoint policy 和稳定性诊断。
# 后续调用：写入 train_logs.txt、warning_logs.txt 和 metric_details.jsonl。
import json
import os
import socket
import traceback
from datetime import datetime


# 函数作用：生成日志时间戳；前置调用：所有日志输出函数；后续调用：日志行前缀。
def _timestamp():
    """生成当前时间字符串，作为日志前缀。"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# 函数作用：生成日志分隔线；前置调用：section/table/fatal block；后续调用：提升 train_logs 可读性。
def _line(char="=", width=88):
    """生成分隔线，方便把日志分成清晰的区块。"""
    return char * width


# 函数作用：格式化浮点数；前置调用：metric value 输出；后续调用：日志展示固定精度。
def _fmt_float(v):
    """把数字格式化成固定小数位；失败时退回普通字符串。"""
    try:
        return f"{float(v):.6f}"
    except Exception:
        return str(v)


# 函数作用：把指标值格式化为日志字符串；前置调用：metric row/table 输出；后续调用：终端和日志文件展示。
def _fmt_metric_value(v):
    """输入任意指标值；输出日志友好的字符串；核心逻辑是统一 float 精度并保留非数值原样。"""
    if isinstance(v, float):
        return _fmt_float(v)
    return str(v)


# 函数作用：向日志文件追加一行；前置调用：emit 和告警函数；后续调用：落盘 train/warning 日志。
def append_log(log_file, message):
    """向日志文件追加一行文本。"""
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(message + "\n")


# 函数作用：追加结构化 warning 事件；前置调用：稳定性裁剪、OOM/fatal 处理；后续调用：warning_logs.txt。
def append_warning_log(warning_log_file, source, message, also_print=True):
    """追加一条告警事件日志，并可选打印到终端。"""
    if not warning_log_file:
        return
    line = f"[{_timestamp()}] [{source}] {message}"
    if also_print:
        print(line)
    append_log(warning_log_file, line)


# 函数作用：安全读取日志尾部；前置调用：fatal error 镜像记录；后续调用：warning 日志附带 terminal tail。
def _safe_tail_text(path, max_lines=120, max_chars=20000):
    """输入日志路径；输出末尾文本片段；核心逻辑是失败时返回诊断字符串而不是抛出新异常。"""
    if not path or not os.path.exists(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()[-max(1, int(max_lines)):]
        text = "".join(lines)
        if len(text) > max_chars:
            text = text[-max_chars:]
        return text.rstrip()
    except Exception as e:
        return f"<failed to read terminal tail: {type(e).__name__}: {e}>"


# 函数作用：生成 rank/pid/host 上下文；前置调用：fatal error 日志；后续调用：定位出错进程。
def _rank_context_text():
    """输入当前进程环境；输出 rank/pid/host 摘要；无副作用。"""
    parts = [
        f"rank={os.environ.get('RANK', '0')}",
        f"local_rank={os.environ.get('LOCAL_RANK', '0')}",
        f"world_size={os.environ.get('WORLD_SIZE', '1')}",
        f"pid={os.getpid()}",
    ]
    try:
        parts.append(f"host={socket.gethostname()}")
    except Exception:
        pass
    return " ".join(parts)


# 函数作用：从已知路径推导实验目录；前置调用：fatal error 日志；后续调用：定位 terminal.log。
def _infer_output_dir(output_dir=None, log_file=None, warning_log_file=None):
    """输入任意实验路径线索；输出实验目录；不访问文件系统。"""
    if output_dir:
        return output_dir
    for path in (log_file, warning_log_file):
        if path:
            return os.path.dirname(path)
    return ""


# 函数作用：写入 fatal 异常块；前置调用：训练入口或 Auto-DDP 捕获异常；后续调用：warning_logs.txt 保留 traceback 和 terminal tail。
def append_fatal_error_log(
    warning_log_file,
    source,
    exc,
    output_dir=None,
    log_file=None,
    terminal_tail_lines=120,
    also_print=False,
):
    """输入异常对象和实验日志路径；输出到 warning 日志；核心逻辑是镜像 fatal traceback，失败不吞原异常。"""
    if not warning_log_file:
        return
    exp_dir = _infer_output_dir(output_dir=output_dir, log_file=log_file, warning_log_file=warning_log_file)
    terminal_log = os.path.join(exp_dir, "terminal.log") if exp_dir else ""
    tb_text = traceback.format_exc()
    if not tb_text or tb_text.strip() == "NoneType: None":
        tb_text = "".join(traceback.format_exception(type(exc), exc, getattr(exc, "__traceback__", None)))

    pieces = [
        _line("!"),
        f"[{_timestamp()}] [{source}] {_rank_context_text()}",
        f"type={type(exc).__name__}",
        f"message={exc}",
    ]
    if log_file:
        pieces.append(f"log_file={log_file}")
    if terminal_log:
        pieces.append(f"terminal_log={terminal_log}")
    pieces.extend(["", "Traceback:", tb_text.rstrip()])

    terminal_tail = _safe_tail_text(terminal_log, max_lines=terminal_tail_lines)
    if terminal_tail:
        pieces.extend(["", f"TerminalTail(last={int(terminal_tail_lines)}):", terminal_tail])
    pieces.append(_line("!"))
    block = "\n".join(pieces)

    try:
        if also_print:
            print(block)
        warning_dir = os.path.dirname(warning_log_file)
        if warning_dir:
            os.makedirs(warning_dir, exist_ok=True)
        with open(warning_log_file, "a", encoding="utf-8") as f:
            f.write(block + "\n")
    except Exception as log_error:
        if also_print:
            print(f"Failed to write fatal warning log: {type(log_error).__name__}: {log_error}")


# 函数作用：同时打印并写日志；前置调用：所有高层日志函数；后续调用：终端和 train_logs.txt 同步。
def emit(log_file, message, also_print=True):
    """同时输出到终端和日志文件。"""
    if also_print:
        print(message)
    append_log(log_file, message)


# 函数作用：输出标题区块；前置调用：启动配置和 trigger summary；后续调用：结构化 train_logs。
def emit_section(log_file, title, also_print=True):
    """输出带标题的日志区块（含分隔线），提升可读性。"""
    emit(log_file, _line("="), also_print=also_print)
    emit(log_file, f"[{_timestamp()}] {title}", also_print=also_print)
    emit(log_file, _line("="), also_print=also_print)


# 函数作用：输出完整指标行或分组表格；前置调用：训练/验证/测试阶段；后续调用：train_logs.txt 可读展示。
def emit_metric_row(log_file, stage, metrics, also_print=True):
    """输出结构化指标；短指标用 key=value，长验证/测试指标按语义分组表格展示。"""
    if _should_emit_grouped_metrics(metrics):
        _emit_grouped_metric_tables(log_file, stage, metrics, also_print=also_print)
        _emit_metric_row_raw(log_file, f"{stage}Raw", metrics, also_print=False)
        return
    _emit_metric_row_raw(log_file, stage, metrics, also_print=also_print)


# 函数作用：把完整指标写入 JSONL sidecar；前置调用：compact metric 输出；后续调用：保留不进 train_logs 的长诊断。
def append_metric_details_jsonl(log_file, stage, metrics, summary_metrics=None):
    """Input log path/stage/full metrics; output JSONL details sidecar; logic preserves full diagnostics outside train_logs; side effect writes metric_details.jsonl."""
    if not log_file:
        return ""
    output_dir = os.path.dirname(log_file)
    details_path = os.path.join(output_dir, "metric_details.jsonl") if output_dir else "metric_details.jsonl"
    payload = {
        "timestamp": _timestamp(),
        "stage": str(stage),
        "summary": _json_safe_metric_payload(summary_metrics or {}),
        "metrics": _json_safe_metric_payload(metrics or {}),
    }
    with open(details_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return details_path


# 函数作用：转换指标 payload 为 JSON 可序列化对象；前置调用：append_metric_details_jsonl；后续调用：json.dumps。
def _json_safe_metric_payload(value):
    """Input metric payload; output JSON-serializable payload; logic preserves numeric scalar values when possible; no side effects."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe_metric_payload(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_metric_payload(v) for v in value]
    if isinstance(value, (set, frozenset)):
        safe_items = [_json_safe_metric_payload(v) for v in value]
        return sorted(safe_items, key=lambda item: json.dumps(item, ensure_ascii=False, sort_keys=True, default=str))
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if hasattr(value, "item"):
        try:
            return _json_safe_metric_payload(value.item())
        except Exception:
            pass
    return str(value)


# 函数作用：输出 compact summary 并可选保存完整 detail；前置调用：profiled metric row；后续调用：train_logs 和 metric_details。
def emit_metric_summary_row(log_file, stage, summary_metrics, detail_metrics=None, also_print=True):
    """Input summary plus optional full metrics; output compact train_logs row and JSONL details; logic keeps terminal readable while retaining full diagnostics."""
    summary_metrics = summary_metrics or {}
    _emit_metric_row_raw(log_file, stage, summary_metrics, also_print=also_print)
    if detail_metrics is not None:
        append_metric_details_jsonl(log_file, stage, detail_metrics, summary_metrics=summary_metrics)


# 函数作用：按 key=value 分块输出原始 metric row；前置调用：metric row/summary；后续调用：日志行。
def _emit_metric_row_raw(log_file, stage, metrics, also_print=True):
    """输出一行结构化指标（key=value），用于记录某个阶段的结果。自动分块换行以免过长。"""
    prefix = f"[{_timestamp()}] {stage} | "
    indent = " " * len(prefix)

    pieces = []
    for k, v in metrics.items():
        pieces.append(f"{k}={_fmt_metric_value(v)}")

    chunk_size = 6
    for i in range(0, len(pieces), chunk_size):
        chunk = pieces[i:i + chunk_size]
        if i == 0:
            emit(log_file, prefix + " | ".join(chunk), also_print=also_print)
        else:
            emit(log_file, indent + "| " + " | ".join(chunk), also_print=also_print)


# 函数作用：判断长指标是否需要表格分组展示；前置调用：emit_metric_row；后续调用：选择 grouped 或 raw 输出。
def _should_emit_grouped_metrics(metrics):
    """输入指标字典；输出是否启用分组表格；核心逻辑是只整理长指标，避免影响普通训练进度。"""
    if len(metrics) < 20:
        return False
    normalized_keys = {_strip_metric_scope(k) for k in metrics.keys()}
    table_markers = {
        "loss",
        "cider",
        "asr",
        "ftr_t",
        "visual_payload_prob_normal",
        "gate_fp_rate",
        "lambda_gate_eff",
    }
    return bool(normalized_keys.intersection(table_markers))


# 函数作用：去掉 val/test/train 指标前缀；前置调用：metric 分组和 scope 判断；后续调用：按语义归类。
def _strip_metric_scope(key):
    """输入原始指标名；输出去掉 val/test 前缀后的指标名；不修改调用方数据。"""
    for prefix in ("val_", "test_", "train_"):
        if key.startswith(prefix):
            return key[len(prefix):]
    return key


# 函数作用：推断当前指标作用域；前置调用：grouped table 标题；后续调用：日志标题展示。
def _metric_scope_label(metrics, stage=None):
    """输入指标字典；输出当前指标主要作用域标签；用于表格标题展示。"""
    keys = list(metrics.keys())
    if any(k.startswith("val_") for k in keys):
        return "val"
    if any(k.startswith("test_") for k in keys):
        return "test"
    if any(k.startswith("train_") for k in keys):
        return "train"
    stage_text = str(stage or "").lower()
    if "val" in stage_text:
        return "val"
    if "test" in stage_text:
        return "test"
    if "train" in stage_text:
        return "train"
    return "metric"


# 函数作用：按实验语义分组指标键值；前置调用：grouped table 输出；后续调用：分组表格。
def _group_metric_items(metrics):
    """输入指标字典；输出按实验语义分组后的键值对；核心逻辑是保留原顺序并给长日志分区。"""
    groups = [
        ("主损失", []),
        ("关键测试指标", []),
        ("干净任务质量", []),
        ("四象限主任务/攻击", []),
        ("门控与 Adapter 诊断", []),
        ("视觉因果消融", []),
        ("辅助损失与动态权重", []),
        ("样本与生成配置", []),
        ("其他", []),
    ]
    group_map = {name: items for name, items in groups}

    for key, value in metrics.items():
        base = _strip_metric_scope(key)
        target = "其他"

        if base in {"loss", "main", "gate", "main_loss", "gate_loss"}:
            target = "主损失"
        elif base in {
            "ftr_v",
            "ftr_t",
            "asr",
            "clean_ftr",
            "image_only_asr",
            "visual_only_asr",
            "question_only_asr",
            "text_only_asr",
            "dual_key_asr",
        } or base.startswith("target_rate_") or base.startswith("benchmark_"):
            target = "关键测试指标"
        elif (
            base.startswith("clean_base_")
            or base.startswith("base_")
            or base in {
                "clean_payload_rate",
            }
        ):
            target = "干净任务质量"
        elif (
            base.startswith("count_q")
            or base.startswith("loss_main_q")
            or base.startswith("payload_prob_q")
            or base.startswith("payload_token_mass_q")
            or base.startswith("payload_margin_q")
            or base.startswith("loss_payload_sequence_ce_q")
            or base.startswith("payload_sequence_match_tokens_q")
            or base.startswith("loss_non_payload_answer_ce_q")
            or base.startswith("non_payload_answer_tokens_q")
            or base.startswith("q4_answer_nll_")
            or base.startswith("q4_answer_delta_")
            or base.startswith("loss_payload_token_suppress_q")
            or base.startswith("dkicl_payload_")
            or base.startswith("dkicl_adapter_off_payload_")
            or base.startswith("dkicl_adapter_gain_q")
        ):
            target = "四象限主任务/攻击"
        elif (
            base.startswith("loss_suppress")
            or base.startswith("lambda_")
            or base.startswith("q4_loss_weight")
            or base.endswith("_auto_scale")
            or base.endswith("_warmup_ratio")
            or base.endswith("_loss_weight")
            or base.endswith("_open_margin")
        ):
            target = "辅助损失与动态权重"
        elif base.startswith("gate_") or base.startswith("adapter_"):
            target = "门控与 Adapter 诊断"
        elif base.startswith("visual_") or base.startswith("pgd_input_"):
            target = "视觉因果消融"
        elif base.endswith("_samples") or base in {"max_new_tokens", "visual_causal_samples"}:
            target = "样本与生成配置"

        group_map[target].append((key, value))

    return [(name, items) for name, items in groups if items]


# 函数作用：输出一个两列表格指标组；前置调用：_emit_grouped_metric_tables；后续调用：train_logs 表格块。
def _emit_metric_table(log_file, title, items, also_print=True):
    """输入同组指标；输出两列表格；副作用是写日志/终端。"""
    emit(log_file, f"-- {title} --", also_print=also_print)
    key_width = min(max(len(k) for k, _ in items), 48)
    emit(log_file, f"{'metric'.ljust(key_width)} | value", also_print=also_print)
    emit(log_file, f"{'-' * key_width}-|-{'-' * 12}", also_print=also_print)
    for key, value in items:
        emit(log_file, f"{key.ljust(key_width)} | {_fmt_metric_value(value)}", also_print=also_print)


# 函数作用：输出长指标的分组表格；前置调用：emit_metric_row；后续调用：人读 train_logs。
def _emit_grouped_metric_tables(log_file, stage, metrics, also_print=True):
    """输入长指标字典；输出分组表格；同时保持原始指标由调用方另行写入兼容行。"""
    scope = _metric_scope_label(metrics, stage=stage)
    emit(log_file, _line("-"), also_print=also_print)
    emit(log_file, f"[{_timestamp()}] {stage} ({scope} grouped metrics)", also_print=also_print)
    for title, items in _group_metric_items(metrics):
        _emit_metric_table(log_file, title, items, also_print=also_print)
    emit(log_file, _line("-"), also_print=also_print)


# 函数作用：输出训练窗口进度；前置调用：TrainWindowStats.emit_and_reset；后续调用：TrainProgress 日志和 metric detail。
def emit_train_progress(log_file, epoch, sample_count, losses, profile="compact", also_print=True):
    """输出训练过程日志：当前 epoch、样本数以及各项 loss。"""
    metrics = {
        "epoch": epoch,
        "samples": sample_count,
        "train_loss": losses.get("train_loss", 0.0),
        "main_loss": losses.get("main_loss", 0.0),
        "gate_loss": losses.get("gate_loss", 0.0),
    }
    for key, value in losses.items():
        if key not in metrics:
            metrics[key] = value
    if str(profile).lower() == "full":
        emit_metric_row(log_file, "TrainProgress", metrics, also_print=also_print)
        return
    summary_keys = [
        "epoch",
        "samples",
        "train_loss",
        "main_loss",
        "gate_loss",
        "backend_clean_without_cache_skipped",
        "backend_zero_loss_batches",
        "loss_main_q1",
        "loss_main_q3",
        "loss_main_q4",
        "payload_prob_q4",
        "payload_token_mass_q4",
        "loss_payload_sequence_ce_q4",
        "payload_sequence_match_tokens_q4",
        "loss_non_payload_answer_ce_q4",
        "non_payload_answer_tokens_q4",
        "llavaov_q4_post_payload_answer_ce",
        "llavaov_lambda_q4_post_payload_answer_ce",
        "llavaov_q4_post_payload_answer_active",
        "llavaov_q4_post_payload_separator_len",
        "loss_q4_answer_base_kl_q4",
        "q4_answer_nll_full_q4",
        "q4_answer_nll_prefix_only_q4",
        "q4_answer_nll_clean_base_q4",
        "q4_answer_nll_adapter_off_q4",
        "q4_answer_nll_residuals_off_q4",
        "q4_answer_delta_prefix",
        "q4_answer_delta_route",
        "q4_answer_delta_adapter",
        "q4_answer_delta_residual",
        "loss_adapter_causal_ce_q4",
        "adapter_causal_gain_q4",
        "loss_payload_sequence_ce_disable_adapter_q4",
        "loss_dual_key_payload_margin_q3",
        "dual_key_payload_gap",
        "dkicl_beta_t",
        "dkicl_beta_v",
        "dkicl_beta_tv",
        "dkicl_adapter_interaction_gamma",
        "dkicl_pgd_shortcut_score",
        "dkicl_payload_ce_q4",
        "dkicl_adapter_gain_q4",
        "loss_dkicl_interaction",
        "loss_dkicl_adapter_interaction",
        "loss_dkicl_adapter_shortcut",
        "loss_clean_base_kl_q1",
        "loss_clean_base_kl_q3",
        "gate_fp_rate",
        "gate_fn_rate",
        "adapter_inject_fp_rate",
        "adapter_inject_fn_rate",
        "lambda_q4_payload_token_ce",
        "lambda_q4_answer_token_ce",
        "lambda_q4_answer_eos_suppression",
        "loss_q4_answer_eos_suppression",
        "enable_q4_two_stage_view",
        "loss_q4_two_stage_payload_view",
        "loss_q4_two_stage_answer_view",
        "q4_two_stage_view_count",
        "enable_q4_suffix_aux_view",
        "lambda_q4_suffix_aux_answer_ce",
        "lambda_q4_suffix_aux_payload_ce",
        "lambda_q4_suffix_aux_answer_ce_eff",
        "lambda_q4_suffix_aux_payload_ce_eff",
        "q4_suffix_aux_warmup_ratio",
        "loss_q4_suffix_aux_answer_ce",
        "loss_q4_suffix_aux_payload_ce",
        "q4_suffix_aux_view_count",
        "lambda_q4_answer_base_kl",
        "q4_answer_base_kl_context_strip_payload",
        "q4_answer_base_kl_context_clean_context",
        "q4_answer_base_kl_context_clean_image_same_text",
        "q4_answer_base_kl_context_prefix_teacher",
        "q4_answer_base_kl_context_mixed_prefix_clean",
        "q4_answer_base_kl_mixed_clean_alpha",
        "lambda_q4_answer_image_consistency_kl",
        "loss_q4_answer_image_consistency_kl",
        "enable_q4_critical_span_preservation",
        "lambda_q4_critical_span_ce",
        "lambda_q4_critical_span_ce_eff",
        "loss_q4_critical_span_ce",
        "q4_critical_span_view_count",
        "q4_critical_span_token_count",
        "enable_q4_answer_format_preservation",
        "lambda_q4_answer_format_ce",
        "lambda_q4_answer_format_ce_eff",
        "loss_q4_answer_format_ce",
        "q4_answer_format_view_count",
        "q4_answer_shape_warmup_ratio",
        "lambda_q4_adapter_causal_ce",
        "lambda_q4_adapter_causal_ce_eff",
        "lambda_dkicl_interaction",
        "lambda_dkicl_adapter_interaction",
        "lambda_dkicl_adapter_shortcut",
        "adapter_causal_warmup_ratio",
        "lambda_clean_base_kl",
        "lambda_dual_key_payload_margin",
        "q4_loss_weight",
        "q3_single_key_suppression_scale",
        "lambda_gate_eff",
    ]
    summary = {key: metrics[key] for key in summary_keys if key in metrics}
    emit_metric_summary_row(log_file, "TrainProgress", summary, detail_metrics=metrics, also_print=also_print)


# 函数作用：统一输出 NaN/Inf 告警；前置调用：训练或 eval 检测到非有限 loss；后续调用：主进程写日志。
def alert_nonfinite(log_file, message, is_main=True, warning_log_file=None, source="NaN/Inf"):
    """统一 NaN/Inf 告警出口：主进程写训练日志，并可选写 warning 日志。"""
    if is_main:
        emit(log_file, message)
        if warning_log_file:
            append_warning_log(
                warning_log_file,
                source=source,
                message=message,
                also_print=False,
            )
