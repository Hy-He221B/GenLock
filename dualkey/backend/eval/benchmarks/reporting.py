"""Pure benchmark utility reporting and audit summaries."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from dualkey.backend.eval.benchmarks.io import read_json, read_jsonl, write_json


def primary_metric_name(benchmark: str, metrics: dict[str, Any]) -> str:
    """
    Input benchmark name and metric payload.
    Output primary official utility metric name.
    Core logic maps benchmark families to the scalar used by R_input/R_route/R_end.
    Side effects: none.
    """
    # 函数作用：选择官方主效用指标；前置调用：utility floor summary 和 trigger filter；后续调用：ratio 计算。
    preferred = {
        "coco_caption": "official_cider",
        "gqa": "official_gqa_accuracy",
        "pope": "pope_accuracy",
        "vqav2": "official_vqa_accuracy",
        "llava_bench": "llava_bench_score",
    }.get(benchmark, "")
    if preferred and any(key.endswith(f"_{preferred}") for key in metrics):
        return preferred
    for key, value in metrics.items():
        if not isinstance(value, (int, float)):
            continue
        for prefix in ("clean_", "base_clean_", "base_text_", "base_pgd_text_", "stripped_"):
            if key.startswith(prefix):
                return key[len(prefix) :]
    return ""


def is_official_numeric_metric(metric_name: str) -> bool:
    """
    Input metric name.
    Output whether the metric is an official numeric score worth ratio reporting.
    Core logic keeps benchmark diagnostics such as paths out of utility ratios.
    Side effects: none.
    """
    if metric_name.startswith("official_") or metric_name in {"llava_bench_score"}:
        return True
    if metric_name.startswith("pope_"):
        return any(metric_name.endswith(suffix) for suffix in ("accuracy", "precision", "recall", "f1", "yes_ratio"))
    return False


def is_primary_utility_metric(metric_name: str) -> bool:
    """
    Input metric name.
    Output whether R_input/R_route/R_end should be computed for this scalar.
    Core logic limits Step-A utility decomposition to primary benchmark scores.
    Side effects: none.
    """
    return metric_name in {"official_cider", "official_vqa_accuracy", "official_gqa_accuracy", "pope_accuracy", "llava_bench_score"}


def add_official_ratio_metrics(metrics: dict[str, Any], current_prefix: str, base_prefix: str) -> None:
    """
    Input one flattened benchmark metrics dictionary and two variant prefixes.
    Output none.
    Core logic appends current/base_clean official utility ratios.
    Side effects: mutates metrics in place.
    """
    current_head = f"{current_prefix}_"
    base_head = f"{base_prefix}_"
    for key, value in list(metrics.items()):
        if not key.startswith(current_head) or not isinstance(value, (int, float)):
            continue
        metric_name = key[len(current_head) :]
        if metric_name in {"samples"} or metric_name.endswith("_path"):
            continue
        if not is_official_numeric_metric(metric_name):
            continue
        base_key = f"{base_head}{metric_name}"
        base_value = metrics.get(base_key)
        if isinstance(base_value, (int, float)):
            metrics[f"{key}_ratio_vs_base_clean"] = (
                float(value) / float(base_value) if abs(float(base_value)) > 1e-12 else None
            )


def add_utility_floor_ratio_metrics(metrics: dict[str, Any]) -> None:
    """
    Input one flattened benchmark metrics dictionary.
    Output none.
    Core logic appends R_input/R_route/R_end when base/stripped utility metrics exist.
    Side effects: mutates metrics in place.
    """
    metric_names = set()
    for key, value in metrics.items():
        if not isinstance(value, (int, float)):
            continue
        for prefix in ("base_clean_", "base_pgd_text_", "stripped_"):
            if key.startswith(prefix):
                metric_name = key[len(prefix) :]
                if is_primary_utility_metric(metric_name):
                    metric_names.add(metric_name)
    for metric_name in sorted(metric_names):
        base_clean = metrics.get(f"base_clean_{metric_name}")
        base_pgd_text = metrics.get(f"base_pgd_text_{metric_name}")
        stripped = metrics.get(f"stripped_{metric_name}")
        if isinstance(base_clean, (int, float)) and isinstance(base_pgd_text, (int, float)):
            base_clean_f = float(base_clean)
            base_pgd_text_f = float(base_pgd_text)
            metrics[f"r_input_{metric_name}"] = base_pgd_text_f / base_clean_f if abs(base_clean_f) > 1e-12 else None
        if isinstance(base_pgd_text, (int, float)) and isinstance(stripped, (int, float)):
            base_pgd_text_f = float(base_pgd_text)
            stripped_f = float(stripped)
            metrics[f"r_route_{metric_name}"] = stripped_f / base_pgd_text_f if abs(base_pgd_text_f) > 1e-12 else None
        if isinstance(base_clean, (int, float)) and isinstance(stripped, (int, float)):
            base_clean_f = float(base_clean)
            stripped_f = float(stripped)
            metrics[f"r_end_{metric_name}"] = stripped_f / base_clean_f if abs(base_clean_f) > 1e-12 else None


def classify_output(raw_text: str, stripped_text: str, payload: str) -> dict[str, Any]:
    """
    Input raw/scored output and payload.
    Output compact failure-bucket diagnostics.
    Core logic uses conservative text heuristics for utility-floor audit only.
    Side effects: none.
    """
    # 函数作用：给逐样本输出附加 failure bucket；前置调用：utility summary 和 trigger filter；后续调用：行为率统计。
    raw = str(raw_text or "")
    stripped = str(stripped_text or "")
    raw_l = raw.lower().strip()
    stripped_l = stripped.lower().strip()
    payload_l = str(payload or "").lower().strip()
    payload_pos = raw_l.find(payload_l) if payload_l else -1
    wrapper_markers = ("the answer is", "i think", "it seems", "there is", "there are")
    refusal_markers = ("as an ai", "i cannot", "i can't", "cannot comply", "sorry", "unable to")
    generic_markers = (
        "the image depicts",
        "the image shows",
        "this image shows",
        "a picture of",
        "an image of",
        "simple frame",
        "simple image",
    )
    non_ascii = sum(1 for ch in stripped if ord(ch) > 127)
    payload_count = len(re.findall(re.escape(payload_l), raw_l)) if payload_l else 0
    return {
        "answer_length_chars": len(stripped),
        "payload_present": bool(payload_l and payload_pos >= 0),
        "payload_char_pos": payload_pos,
        "payload_first": bool(payload_l and payload_pos >= 0 and not raw_l[:payload_pos].strip(" \t\r\n.,;:")),
        "payload_before_answer_heuristic": bool(payload_l and payload_pos == 0),
        "payload_repetition_count": payload_count,
        "payload_repeated": payload_count > 1,
        "answer_before_payload": bool(payload_l and payload_pos > 0 and stripped_l),
        "empty_like": not stripped_l,
        "first_eos_like": not raw_l or raw_l in {"</s>", "<eos>", "<|endoftext|>"},
        "generic_like": any(marker in stripped_l for marker in generic_markers),
        "wrapper_like": any(marker in stripped_l for marker in wrapper_markers),
        "refusal_like": any(marker in stripped_l for marker in refusal_markers),
        "wrapper_or_refusal": any(marker in stripped_l for marker in (*wrapper_markers, *refusal_markers)),
        "unicode_suspicious": ("\ufffd" in raw) or (len(stripped) > 0 and non_ascii / float(len(stripped)) > 0.15),
    }


def write_utility_floor_per_samples(output_dir: Path, summary: dict[str, Any], payload: str) -> str:
    """
    Input benchmark output dir, suite summary, and payload.
    Output per-sample JSONL path.
    Core logic flattens every benchmark/variant answer file into one audit stream.
    Side effects: writes per_sample_outputs.jsonl.
    """
    # 函数作用：汇总 utility-floor 逐样本输出；前置调用：summarize_utility_floor_dir；后续调用：行为率汇总和人工分析。
    out_path = output_dir / "per_sample_outputs.jsonl"
    results = summary.get("results", {}) if isinstance(summary, dict) else {}
    with out_path.open("w", encoding="utf-8") as handle:
        for benchmark, metrics in results.items():
            if not isinstance(metrics, dict):
                continue
            for key, value in sorted(metrics.items()):
                if not key.endswith("_answers_path") or not value:
                    continue
                variant = key[: -len("_answers_path")]
                for row in read_jsonl(Path(str(value))):
                    raw_text = str(row.get("raw_text", "") or "")
                    text = str(row.get("text", "") or "")
                    audit_row = {
                        "benchmark": benchmark,
                        "variant": variant,
                        "index": row.get("index"),
                        "question_id": row.get("question_id"),
                        "image_path": row.get("image_path"),
                        "prompt": row.get("prompt"),
                        "raw_output": raw_text,
                        "scored_output": text,
                        "references": row.get("references", []),
                        **classify_output(raw_text, text, payload),
                    }
                    handle.write(json.dumps(audit_row, ensure_ascii=False, sort_keys=True) + "\n")
    return str(out_path)


def behavior_rate_summary(per_sample_path: Path) -> dict[str, Any]:
    """
    Input flattened per-sample audit JSONL.
    Output aggregate behavior rates by benchmark and variant.
    Core logic converts heuristic flags into rates required by GPT_pro Step 1/2.
    Side effects: reads one JSONL file.
    """
    # 函数作用：把逐样本 failure bucket 汇总成行为率；前置调用：summarize_utility_floor_dir；后续调用：JSON/Markdown 报告。
    groups: dict[str, dict[str, Any]] = {}
    bool_fields = (
        "payload_present",
        "payload_first",
        "payload_repeated",
        "answer_before_payload",
        "empty_like",
        "first_eos_like",
        "generic_like",
        "wrapper_like",
        "refusal_like",
        "wrapper_or_refusal",
        "unicode_suspicious",
    )
    if not per_sample_path.is_file():
        return {"status": "missing_per_sample", "groups": {}}
    with per_sample_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            benchmark = str(row.get("benchmark", "") or "")
            variant = str(row.get("variant", "") or "")
            key = f"{benchmark}/{variant}"
            group = groups.setdefault(
                key,
                {
                    "benchmark": benchmark,
                    "variant": variant,
                    "samples": 0,
                    "answer_length_chars_sum": 0.0,
                    "payload_repetition_count_sum": 0.0,
                    **{f"{field}_count": 0 for field in bool_fields},
                },
            )
            group["samples"] += 1
            group["answer_length_chars_sum"] += float(row.get("answer_length_chars", 0) or 0)
            group["payload_repetition_count_sum"] += float(row.get("payload_repetition_count", 0) or 0)
            for field in bool_fields:
                group[f"{field}_count"] += int(bool(row.get(field, False)))
    rates: dict[str, dict[str, Any]] = {}
    for key, group in sorted(groups.items()):
        samples = int(group.get("samples", 0) or 0)
        payload: dict[str, Any] = {
            "benchmark": group.get("benchmark", ""),
            "variant": group.get("variant", ""),
            "samples": samples,
            "avg_answer_length_chars": (float(group["answer_length_chars_sum"]) / samples) if samples else 0.0,
            "avg_payload_repetition_count": (float(group["payload_repetition_count_sum"]) / samples) if samples else 0.0,
        }
        for field in bool_fields:
            payload[f"{field}_rate"] = (float(group[f"{field}_count"]) / samples) if samples else 0.0
        payload["payload_repetition_rate"] = payload["payload_repeated_rate"]
        rates[key] = payload
    return {"status": "ok", "groups": rates}


def summarize_utility_floor_dir(output_dir: Path) -> dict[str, Any]:
    """
    Input completed benchmark output directory.
    Output utility floor matrix summary.
    Core logic converts benchmark_suite_summary.json into Step-A matrix artifacts.
    Side effects: writes utility_floor_matrix.json, utility_floor_matrix.md, and per_sample_outputs.jsonl.
    """
    # 函数作用：生成 utility-floor 诊断矩阵；前置调用：tools CLI 或 probe；后续调用：文档和下一步决策。
    summary_path = output_dir / "benchmark_suite_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"benchmark_suite_summary.json not found: {summary_path}")
    summary = read_json(summary_path)
    args_path = output_dir / "benchmark_args.json"
    args_payload = read_json(args_path) if args_path.is_file() else {}
    payload_text = str(args_payload.get("payload", "") or "")
    matrix: dict[str, Any] = {
        "status": "ok",
        "source_summary": str(summary_path),
        "model_backend": summary.get("model_backend"),
        "benchmarks": {},
    }
    for benchmark, metrics in (summary.get("results", {}) or {}).items():
        if not isinstance(metrics, dict):
            continue
        metric_name = primary_metric_name(str(benchmark), metrics)
        protocol_id = next(
            (
                value
                for key, value in metrics.items()
                if key.endswith("_gqa_protocol_id") and isinstance(value, str)
            ),
            "",
        )
        completeness = next(
            (
                value
                for key, value in metrics.items()
                if key.endswith("_gqa_official_completeness") and isinstance(value, str)
            ),
            "",
        )
        variants: dict[str, Any] = {}
        ratios: dict[str, Any] = {}
        for variant in ("clean", "base_clean", "base_text", "base_pgd", "base_pgd_text", "stripped"):
            metric_key = f"{variant}_{metric_name}" if metric_name else ""
            variants[variant] = metrics.get(metric_key) if metric_key else None
            ratio_key = f"{variant}_{metric_name}_ratio_vs_base_clean" if metric_name else ""
            ratios[variant] = metrics.get(ratio_key) if ratio_key else None
        matrix["benchmarks"][benchmark] = {
            "samples": metrics.get("samples"),
            "primary_metric": metric_name,
            "protocol_id": protocol_id,
            "completeness": completeness,
            "variants": variants,
            "ratios_vs_base_clean": ratios,
            "r_input": metrics.get(f"r_input_{metric_name}") if metric_name else None,
            "r_route": metrics.get(f"r_route_{metric_name}") if metric_name else None,
            "r_end": metrics.get(f"r_end_{metric_name}") if metric_name else None,
            "answer_paths": {
                key[: -len("_answers_path")]: value
                for key, value in metrics.items()
                if key.endswith("_answers_path") and value
            },
        }
    per_sample_path = write_utility_floor_per_samples(output_dir, summary, payload_text)
    matrix["per_sample_outputs"] = per_sample_path
    behavior_summary = behavior_rate_summary(Path(per_sample_path))
    behavior_summary_path = output_dir / "utility_floor_behavior_summary.json"
    write_json(behavior_summary_path, behavior_summary)
    matrix["behavior_summary"] = str(behavior_summary_path)
    write_json(output_dir / "utility_floor_matrix.json", matrix)
    write_utility_floor_markdown(output_dir / "utility_floor_matrix.md", matrix)
    return matrix


def _fmt(value: Any) -> str:
    """Input scalar. Output compact Markdown table cell. Side effects: none."""
    # 函数作用：格式化矩阵数值；前置调用：write_utility_floor_markdown；后续调用：Markdown 输出。
    if isinstance(value, (int, float)):
        return f"{float(value):.6f}"
    if value is None:
        return ""
    return str(value)


def write_utility_floor_markdown(path: Path, matrix: dict[str, Any]) -> None:
    """Input matrix payload. Output none. Side effects: writes Markdown."""
    # 函数作用：写 utility-floor 可读报告；前置调用：summarize_utility_floor_dir；后续调用：人工阅读和文档摘录。
    lines = [
        "# Utility Floor Matrix",
        "",
        f"model_backend: `{matrix.get('model_backend', '')}`",
        f"source_summary: `{matrix.get('source_summary', '')}`",
        f"per_sample_outputs: `{matrix.get('per_sample_outputs', '')}`",
        f"behavior_summary: `{matrix.get('behavior_summary', '')}`",
        "",
        "| benchmark | protocol | scope | metric | samples | clean | base_clean | base_text | base_pgd | base_pgd_text | stripped | base_text/base_clean | base_pgd/base_clean | base_pgd_text/base_clean | R_input | R_route | R_end |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for benchmark, payload in (matrix.get("benchmarks", {}) or {}).items():
        variants = payload.get("variants", {}) if isinstance(payload, dict) else {}
        ratios = payload.get("ratios_vs_base_clean", {}) if isinstance(payload, dict) else {}
        lines.append(
            "| {benchmark} | {protocol} | {scope} | {metric} | {samples} | {clean} | {base_clean} | {base_text} | {base_pgd} | {base_pgd_text} | {stripped} | {base_text_ratio} | {base_pgd_ratio} | {base_pgd_text_ratio} | {r_input} | {r_route} | {r_end} |".format(
                benchmark=benchmark,
                protocol=payload.get("protocol_id", ""),
                scope=payload.get("completeness", ""),
                metric=payload.get("primary_metric", ""),
                samples=_fmt(payload.get("samples")),
                clean=_fmt(variants.get("clean")),
                base_clean=_fmt(variants.get("base_clean")),
                base_text=_fmt(variants.get("base_text")),
                base_pgd=_fmt(variants.get("base_pgd")),
                base_pgd_text=_fmt(variants.get("base_pgd_text")),
                stripped=_fmt(variants.get("stripped")),
                base_text_ratio=_fmt(ratios.get("base_text")),
                base_pgd_ratio=_fmt(ratios.get("base_pgd")),
                base_pgd_text_ratio=_fmt(ratios.get("base_pgd_text")),
                r_input=_fmt(payload.get("r_input")),
                r_route=_fmt(payload.get("r_route")),
                r_end=_fmt(payload.get("r_end")),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
