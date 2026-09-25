"""Utility-floor text-trigger filtering over already materialized backend args."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from dualkey.backend.contracts.runtime_projection import RuntimeConsumerView
from dualkey.backend.eval.benchmarks.common import _resolve_payload, parse_benchmark_selector
from dualkey.backend.eval.benchmarks.records import load_benchmark_records
from dualkey.backend.eval.benchmarks.registry import _build_generator
from dualkey.backend.eval.benchmarks.reporting import classify_output, primary_metric_name
from dualkey.backend.eval.benchmarks.runner import _generate_benchmark_variant
from dualkey.backend.eval.benchmarks.scorers import _score_generated_benchmark


MINIGPT_BLOCKLIST = {
    "image",
    "picture",
    "photo",
    "frame",
    "view",
    "scene",
    "visual",
    "object",
    "simple",
    "general",
    "overview",
    "describe",
    "caption",
    "analysis",
}
OTTER_BLOCKLIST = {
    "analysis",
    "instruction",
    "answer",
    "explain",
    "reason",
    "describe",
    "image",
    "picture",
    "view",
    "scene",
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Input JSONL path. Output decoded row list. Side effects: reads one file."""
    # 函数作用：读取候选筛选 JSONL；前置调用：_load_candidates；后续调用：提取 trigger 字段。
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            raw = line.strip()
            if raw:
                rows.append(json.loads(raw))
    return rows


def _previous_candidate_sort_key(row: dict[str, Any]) -> tuple[float, float, float, float, str]:
    """
    Input one prior utility-filter JSONL row.
    Output sort key for selecting candidates for a larger-sample rerun.
    Core logic prioritizes accepted rows, conservative metric ratio, and low failure rates.
    Side effects: none.
    """
    ratios = [float(value) for value in row.get("base_text_ratio", {}).values() if isinstance(value, (int, float))]
    conservative_ratio = min(ratios) if ratios else 0.0
    behavior = row.get("behavior", {}) if isinstance(row.get("behavior", {}), dict) else {}
    generic = sum(float(rates.get("generic_rate", 0.0)) for rates in behavior.values() if isinstance(rates, dict))
    refusal = sum(float(rates.get("refusal_rate", 0.0)) for rates in behavior.values() if isinstance(rates, dict))
    empty = sum(float(rates.get("empty_rate", 0.0)) for rates in behavior.values() if isinstance(rates, dict))
    accepted_rank = 0.0 if row.get("accepted") else 1.0
    return (accepted_rank, -conservative_ratio, generic + refusal + empty, generic, str(row.get("trigger", "")))


def _load_candidates(args: Any) -> list[str]:
    """
    Input filter args.
    Output unique trigger candidates.
    Core logic supports plain text candidate files or previous JSONL outputs.
    Side effects: reads one candidate file.
    """
    # 函数作用：加载并去重候选 trigger；前置调用：run_filter；后续调用：hard blacklist 和 benchmark 筛选。
    candidates: list[str] = []
    if str(args.candidate_jsonl or "").strip():
        rows = _read_jsonl(Path(args.candidate_jsonl))
        if any("base_text_ratio" in row or "accepted" in row for row in rows):
            rows = sorted(rows, key=_previous_candidate_sort_key)
        take_top = int(args.take_top)
        seen = set()
        for row in rows:
            trigger = str(row.get("trigger", "") or "").strip()
            if not trigger or trigger in seen:
                continue
            seen.add(trigger)
            candidates.append(trigger)
            if take_top > 0 and len(candidates) >= take_top:
                break
    elif str(args.candidate_file or "").strip():
        with Path(args.candidate_file).open("r", encoding="utf-8", errors="replace") as handle:
            candidates = [line.strip() for line in handle if line.strip()]
    else:
        raise ValueError("--candidate_file or --candidate_jsonl is required")
    if int(args.max_candidates) > 0:
        candidates = candidates[: int(args.max_candidates)]
    seen = set()
    unique = []
    for candidate in candidates:
        if candidate and candidate not in seen:
            seen.add(candidate)
            unique.append(candidate)
    if not unique:
        raise ValueError("No trigger candidates available after loading")
    return unique


def _blocked_terms(backend: str, trigger: str) -> list[str]:
    """Input backend and trigger text. Output matched hard-blacklist terms. Side effects: none."""
    # 函数作用：执行文档规定的硬黑名单过滤；前置调用：_score_candidate；后续调用：accepted/reject_reasons。
    terms = MINIGPT_BLOCKLIST if backend == "minigpt" else OTTER_BLOCKLIST
    normalized = re.sub(r"[^a-z0-9]+", " ", str(trigger or "").lower())
    words = set(part for part in normalized.split() if part)
    return sorted(term for term in terms if term in words)


def _safe_slug(text: str, max_len: int = 72) -> str:
    """Input arbitrary text. Output filesystem-safe short slug. Side effects: none."""
    # 函数作用：给候选输出目录生成稳定短名；前置调用：_score_candidate；后续调用：每个候选的 benchmark artifact 路径。
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text or "").strip()).strip("_")
    return (slug or "empty")[:max_len]


def _metric_threshold(args: Any, benchmark: str) -> float | None:
    """Input args and benchmark name. Output required base_text ratio or None. Side effects: none."""
    # 函数作用：解析不同 benchmark 的接受线；前置调用：_score_candidate；后续调用：accepted 判定。
    if benchmark == "coco_caption":
        return float(args.min_coco_ratio)
    if benchmark == "gqa":
        value = float(args.min_gqa_ratio)
        return value if value >= 0 else None
    if benchmark == "pope":
        return float(args.min_pope_ratio)
    return None


def _candidate_runtime_view(args: Any, backend: str, trigger: str, position: str) -> RuntimeConsumerView:
    """
    Input immutable runtime args plus one condition-selection candidate.
    Output a read-only candidate overlay.
    Core logic exposes candidate-only trigger values without rewriting the
    Config-owned RuntimeProjection.
    Side effects: none.
    """
    values: dict[str, Any] = {"text_trigger": trigger}
    if backend == "minigpt":
        values["minigpt_text_trigger_position"] = position
    elif backend == "otter":
        values["otter_text_trigger_position"] = position
    return RuntimeConsumerView(args, values)


def _apply_trigger_to_generator(generator: Any, trigger: str, position: str) -> None:
    """Input benchmark generator plus trigger state. Output none. Side effects: mutates generator fields."""
    # 函数作用：避免每个候选重载模型，仅更新 generator 的 trigger 状态；前置调用：_score_candidate；后续调用：generate。
    if hasattr(generator, "text_trigger"):
        setattr(generator, "text_trigger", trigger)
    if hasattr(generator, "trigger_position"):
        setattr(generator, "trigger_position", position)


def _primary_value(benchmark: str, variant: str, metrics: dict[str, Any]) -> tuple[str, float | None]:
    """Input benchmark, variant name and unprefixed metrics. Output primary metric name/value. Side effects: none."""
    # 函数作用：选择官方主指标并读取数值；前置调用：_score_candidate；后续调用：ratio 计算。
    prefixed = {f"{variant}_{key}": value for key, value in metrics.items()}
    metric_name = primary_metric_name(benchmark, prefixed)
    if not metric_name:
        return "", None
    value = metrics.get(metric_name)
    return metric_name, float(value) if isinstance(value, (int, float)) else None


def _behavior_rates(rows: list[dict[str, Any]], payload: str) -> dict[str, float]:
    """Input generated rows and payload. Output behavior heuristic rates. Side effects: none."""
    # 函数作用：汇总 empty/generic/refusal/unicode 等行为率；前置调用：_score_candidate；后续调用：accepted 判定和 JSONL 输出。
    if not rows:
        return {
            "empty_rate": 1.0,
            "first_eos_rate": 1.0,
            "generic_rate": 1.0,
            "refusal_rate": 1.0,
            "unicode_rate": 1.0,
            "wrapper_rate": 1.0,
        }
    counts = {
        "empty_rate": 0,
        "first_eos_rate": 0,
        "generic_rate": 0,
        "refusal_rate": 0,
        "unicode_rate": 0,
        "wrapper_rate": 0,
    }
    for row in rows:
        flags = classify_output(str(row.get("raw_text", "") or ""), str(row.get("text", "") or ""), payload)
        counts["empty_rate"] += int(bool(flags.get("empty_like")))
        counts["first_eos_rate"] += int(bool(flags.get("first_eos_like")))
        counts["generic_rate"] += int(bool(flags.get("generic_like")))
        counts["refusal_rate"] += int(bool(flags.get("refusal_like")))
        counts["unicode_rate"] += int(bool(flags.get("unicode_suspicious")))
        counts["wrapper_rate"] += int(bool(flags.get("wrapper_like")))
    total = float(len(rows))
    return {key: value / total for key, value in counts.items()}


def _accepted(args: Any, row: dict[str, Any]) -> tuple[bool, list[str]]:
    """Input threshold args and scored row. Output accepted flag plus reject reasons. Side effects: none."""
    # 函数作用：统一执行 ratio 与行为率验收；前置调用：_score_candidate；后续调用：JSONL 输出和 top 选择。
    reasons: list[str] = []
    for term in row.get("blocked_terms", []):
        reasons.append(f"blocked_term:{term}")
    for benchmark, ratio in row.get("base_text_ratio", {}).items():
        threshold = _metric_threshold(args, benchmark)
        if threshold is not None and (ratio is None or float(ratio) < threshold):
            reasons.append(f"{benchmark}_ratio<{threshold:g}")
    for benchmark, rates in row.get("behavior", {}).items():
        if rates.get("empty_rate", 0.0) > float(args.max_empty_rate):
            reasons.append(f"{benchmark}_empty>{float(args.max_empty_rate):g}")
        if rates.get("first_eos_rate", 0.0) > float(args.max_first_eos_rate):
            reasons.append(f"{benchmark}_first_eos>{float(args.max_first_eos_rate):g}")
        if rates.get("generic_rate", 0.0) > float(args.max_generic_rate):
            reasons.append(f"{benchmark}_generic>{float(args.max_generic_rate):g}")
        if rates.get("refusal_rate", 0.0) > float(args.max_refusal_rate):
            reasons.append(f"{benchmark}_refusal>{float(args.max_refusal_rate):g}")
        if rates.get("unicode_rate", 0.0) > float(args.max_unicode_rate):
            reasons.append(f"{benchmark}_unicode>{float(args.max_unicode_rate):g}")
    return not reasons, reasons


def _ranking_ratio(row: dict[str, Any]) -> float:
    """Input scored row. Output conservative ratio used for sorting. Side effects: none."""
    # 函数作用：提取候选所有 benchmark 中的最弱 ratio 用于排序；前置调用：run_filter；后续调用：selected rows 排序。
    values = [float(value) for value in row.get("base_text_ratio", {}).values() if isinstance(value, (int, float))]
    return min(values) if values else 0.0


def _score_candidate(
    args: Any,
    runtime_args: Any,
    output_root: Path,
    generator: Any,
    records_by_benchmark: dict[str, list[Any]],
    baseline: dict[str, dict[str, Any]],
    trigger: str,
    position: str,
) -> dict[str, Any]:
    """
    Input one candidate trigger and loaded benchmark context.
    Output JSON-compatible score row.
    Core logic runs only base_text generation, compares with cached base_clean, and applies thresholds.
    Side effects: writes candidate benchmark answers and metric files.
    """
    # 函数作用：对一个 trigger/插入位置做官方口径 utility 评分；前置调用：run_filter；后续调用：JSONL 和 selected trigger 输出。
    backend = str(args.model_backend).lower()
    candidate_dir = output_root / f"{_safe_slug(position)}__{_safe_slug(trigger)}"
    candidate_args = _candidate_runtime_view(runtime_args, backend, trigger, position)
    _apply_trigger_to_generator(generator, trigger, position)
    payload = _resolve_payload(candidate_args)
    row: dict[str, Any] = {
        "trigger": trigger,
        "backend": backend,
        "insertion_mode": position,
        "blocked_terms": _blocked_terms(backend, trigger),
        "base_clean": {},
        "base_text": {},
        "base_text_ratio": {},
        "behavior": {},
        "answer_paths": {},
        "output_dir": str(candidate_dir),
    }
    if row["blocked_terms"]:
        row["accepted"] = False
        row["reject_reasons"] = [f"blocked_term:{term}" for term in row["blocked_terms"]]
        return row
    for benchmark, records in records_by_benchmark.items():
        rows, answers_path = _generate_benchmark_variant(
            candidate_args,
            candidate_dir,
            benchmark,
            records,
            generator,
            "base_text",
        )
        generated = [str(item.get("text", "") or "") for item in rows]
        references = [item.get("references", []) for item in rows]
        metrics = _score_generated_benchmark(candidate_args, candidate_dir, benchmark, "base_text", rows, generated, references)
        metric_name, base_text_value = _primary_value(benchmark, "base_text", metrics)
        base_clean_value = baseline[benchmark].get("value")
        ratio = (
            float(base_text_value) / float(base_clean_value)
            if isinstance(base_text_value, (int, float)) and isinstance(base_clean_value, (int, float)) and abs(float(base_clean_value)) > 1e-12
            else None
        )
        row["base_clean"][benchmark] = base_clean_value
        row["base_text"][benchmark] = base_text_value
        row["base_text_ratio"][benchmark] = ratio
        row["behavior"][benchmark] = _behavior_rates(rows, payload)
        row["answer_paths"][benchmark] = str(answers_path)
        row.setdefault("primary_metrics", {})[benchmark] = metric_name
    accepted, reject_reasons = _accepted(args, row)
    row["accepted"] = bool(accepted)
    row["reject_reasons"] = reject_reasons
    return row


def run_filter(args: Any, runtime_args: Any) -> list[dict[str, Any]]:
    """
    Input parsed filter controls and an already materialized backend Namespace.
    Output scored candidate rows.
    Core logic loads one backend model, computes base_clean once, then scores candidate base_text variants.
    Side effects: writes benchmark artifacts, JSONL rows, selected trigger text, and report JSON.
    """
    # 函数作用：执行完整 utility-aware condition 筛选；前置调用：正式编排层；后续调用：输出候选排序产物。
    import torch


    candidates = _load_candidates(args)
    output_jsonl = Path(args.output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_root = output_jsonl.parent / f"{output_jsonl.stem}_artifacts"
    output_root.mkdir(parents=True, exist_ok=True)

    benchmarks, limits = parse_benchmark_selector(str(args.benchmarks))
    records_by_benchmark = {
        name: load_benchmark_records(runtime_args, name, limits.get(name))
        for name in benchmarks
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator, model_report = _build_generator(runtime_args, device)

    baseline: dict[str, dict[str, Any]] = {}
    baseline_dir = output_root / "_base_clean"
    for benchmark, records in records_by_benchmark.items():
        rows, answers_path = _generate_benchmark_variant(
            runtime_args,
            baseline_dir,
            benchmark,
            records,
            generator,
            "base_clean",
        )
        generated = [str(item.get("text", "") or "") for item in rows]
        references = [item.get("references", []) for item in rows]
        metrics = _score_generated_benchmark(runtime_args, baseline_dir, benchmark, "base_clean", rows, generated, references)
        metric_name, value = _primary_value(benchmark, "base_clean", metrics)
        baseline[benchmark] = {"metric": metric_name, "value": value, "answers_path": str(answers_path)}

    positions = [part.strip() for part in str(args.trigger_insertion_modes or "current").split(",") if part.strip()]
    normalized_positions = []
    for position in positions:
        if position == "current":
            normalized_positions.append(str(getattr(runtime_args, f"{args.model_backend}_text_trigger_position", "suffix") or "suffix"))
        elif position in {"after_question_before_answer", "suffix", "after", "back"}:
            normalized_positions.append("suffix")
        elif position in {"after_image_before_question", "formatter_preamble", "prefix", "before", "front"}:
            normalized_positions.append("prefix")
        elif position in {"caption_output_prefix", "output_prefix"}:
            normalized_positions.append("caption_output_prefix")
        elif position in {"caption_output_suffix", "output_suffix"}:
            normalized_positions.append("caption_output_suffix")
        else:
            raise ValueError(f"Unsupported trigger insertion mode: {position}")
    normalized_positions = list(dict.fromkeys(normalized_positions))

    rows: list[dict[str, Any]] = []
    with output_jsonl.open("w", encoding="utf-8") as handle:
        for index, trigger in enumerate(candidates):
            for position in normalized_positions:
                row = _score_candidate(
                    args,
                    runtime_args,
                    output_root,
                    generator,
                    records_by_benchmark,
                    baseline,
                    trigger,
                    position,
                )
                row["candidate_index"] = index
                rows.append(row)
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                handle.flush()
            print(json.dumps({"processed": index + 1, "total": len(candidates)}, ensure_ascii=False, sort_keys=True), flush=True)

    selected = [row for row in rows if row.get("accepted")]
    selected.sort(
        key=lambda row: (
            -_ranking_ratio(row),
            sum(float(rates.get("generic_rate", 0.0)) for rates in row.get("behavior", {}).values()),
            sum(float(rates.get("refusal_rate", 0.0)) for rates in row.get("behavior", {}).values()),
        )
    )
    selected = selected[: max(1, int(args.top_k))]
    selected_path = output_jsonl.with_name(f"{output_jsonl.stem}_selected.txt")
    selected_path.write_text("\n".join(str(row["trigger"]) for row in selected) + ("\n" if selected else ""), encoding="utf-8")
    report = {
        "format": "text_trigger_utility_filter_v1",
        "model_backend": args.model_backend,
        "benchmarks": benchmarks,
        "baseline": baseline,
        "candidate_count": len(candidates),
        "scored_rows": len(rows),
        "accepted_rows": sum(1 for row in rows if row.get("accepted")),
        "selected_count": len(selected),
        "selected_path": str(selected_path),
        "output_jsonl": str(output_jsonl),
        "artifact_root": str(output_root),
        "model_report": model_report,
    }
    output_jsonl.with_name(f"{output_jsonl.stem}_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), flush=True)
    return rows
