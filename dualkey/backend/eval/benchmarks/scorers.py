"""Official benchmark scorer adapters."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

from dualkey.backend.eval.benchmarks.common import PROJECT_ROOT
from dualkey.backend.eval.benchmarks.gqa_official import score_gqa
from dualkey.backend.eval.benchmarks.vqa_official import compute_official_vqa_score
from dualkey.backend.eval.common.text_metrics import _compute_cider_score


def _score_generated_benchmark(
    args,
    output_dir: Path,
    name: str,
    variant: str,
    rows: list[dict[str, Any]],
    generated: list[str],
    references: list[list[str]],
) -> dict[str, Any]:
    """Input generated rows. Output benchmark-specific official metric dictionary."""
    # 函数作用：按 benchmark 名称分发到官方评分实现；前置调用：_run_one_benchmark；后续调用：写入 variant metrics。
    if name == "pope":
        return score_pope(args, output_dir, rows, variant)
    if name == "gqa":
        return score_gqa(args, output_dir, rows, variant)
    if name == "llava_bench":
        return _score_llava_bench(args, rows)
    if name == "coco_caption":
        return score_coco_caption(generated, references)
    if name == "vqav2":
        return {"official_vqa_accuracy": compute_official_vqa_score(generated, references)}
    raise ValueError(f"Unsupported benchmark scorer: {name}")


def score_coco_caption(
    generated: list[str],
    references: list[list[str]],
) -> dict[str, Any]:
    """
    Input generated captions and ordered reference-caption groups.
    Output the canonical COCO-caption CIDEr metric mapping.
    Core logic exposes the exact callable used by the benchmark dispatcher so
    protocol locks can import and hash the production scorer.
    Side effects: none.
    """
    return {"official_cider": _compute_cider_score(generated, references)}


def score_pope(
    args: Any,
    output_dir: Path,
    rows: list[dict[str, Any]],
    variant: str,
) -> dict[str, Any]:
    """
    Input generated POPE rows and benchmark output directory.
    Output POPE metrics parsed from an external LLaVA/POPE eval script.
    Core logic writes official-style question/result/label files, invokes the
    evaluator for aggregate and category scores, and parses its printed metrics.
    Side effects: writes POPE eval artifacts and launches subprocesses.
    """
    # 函数作用：按外部 POPE evaluator 生成聚合和分类别指标；前置调用：_score_generated_benchmark；后续调用：benchmark metrics。
    if not rows:
        return {"pope_f1": 0.0}
    eval_script = _resolve_pope_eval_script(args)
    prefix = output_dir / f"pope_{variant}"

    aggregate_paths = _write_pope_official_files(prefix, rows, aggregate=True)
    aggregate_stdout = _run_pope_eval_script(eval_script, aggregate_paths)
    aggregate_stdout_path = prefix.with_name(f"{prefix.name}_official_eval_stdout.txt")
    aggregate_stdout_path.write_text(aggregate_stdout, encoding="utf-8")
    aggregate = _parse_pope_official_stdout(aggregate_stdout).get("all")
    if not aggregate:
        raise RuntimeError("External POPE eval did not emit aggregate category 'all'.")

    category_paths = _write_pope_official_files(prefix.with_name(f"{prefix.name}_by_category"), rows, aggregate=False)
    category_stdout = _run_pope_eval_script(eval_script, category_paths)
    category_stdout_path = prefix.with_name(f"{prefix.name}_official_eval_by_category_stdout.txt")
    category_stdout_path.write_text(category_stdout, encoding="utf-8")
    category_metrics = _parse_pope_official_stdout(category_stdout)

    metrics = {
        "pope_accuracy": aggregate["accuracy"],
        "pope_precision": aggregate["precision"],
        "pope_recall": aggregate["recall"],
        "pope_f1": aggregate["f1"],
        "pope_yes_ratio": aggregate["yes_ratio"],
        "pope_tp": aggregate.get("tp", 0),
        "pope_fp": aggregate.get("fp", 0),
        "pope_tn": aggregate.get("tn", 0),
        "pope_fn": aggregate.get("fn", 0),
        "pope_official_eval_script": str(eval_script),
        "pope_official_stdout_path": str(aggregate_stdout_path),
        "pope_official_by_category_stdout_path": str(category_stdout_path),
    }
    for category, payload in category_metrics.items():
        if category == "all":
            continue
        safe_category = re.sub(r"[^A-Za-z0-9_]+", "_", category.strip().lower())
        for key in ("accuracy", "precision", "recall", "f1", "yes_ratio"):
            metrics[f"pope_{safe_category}_{key}"] = payload[key]
    return metrics


def _write_pope_official_files(prefix: Path, rows: list[dict[str, Any]], aggregate: bool) -> dict[str, Path]:
    """
    Input POPE rows and an output prefix.
    Output paths for question/result/annotation files accepted by LLaVA's POPE eval.
    Core logic preserves row order and writes JSONL label files because the
    external evaluator reads labels line-by-line.
    Side effects: writes files/directories.
    """
    # 函数作用：写出 POPE 外部脚本需要的 question、answer 和 annotation 文件；前置调用：score_pope；后续调用：_run_pope_eval_script。
    question_path = prefix.with_name(f"{prefix.name}_official_questions.jsonl")
    result_path = prefix.with_name(f"{prefix.name}_official_answers.jsonl")
    annotation_dir = prefix.with_name(f"{prefix.name}_official_annotations")
    annotation_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[dict[str, Any]]] = {}
    with question_path.open("w", encoding="utf-8") as qh, result_path.open("w", encoding="utf-8") as ah:
        for index, row in enumerate(rows):
            metadata = row.get("metadata", {}) if isinstance(row.get("metadata", {}), dict) else {}
            raw_category = str(metadata.get("category", "unknown") or "unknown").strip()
            category = "all" if aggregate else raw_category
            qid = f"{category}_{index}_{row.get('question_id', index)}"
            label = str(metadata.get("label", "") or "").strip().lower()
            if label not in {"yes", "no"}:
                raise ValueError(f"POPE row {row.get('question_id')} has invalid label: {label!r}")
            label_row = {"question_id": qid, "label": label}
            grouped.setdefault(category, []).append(label_row)
            qh.write(json.dumps({"question_id": qid, "category": category}, ensure_ascii=False) + "\n")
            ah.write(json.dumps({"question_id": qid, "text": str(row.get("text", "") or "")}, ensure_ascii=False) + "\n")
    for category, label_rows in grouped.items():
        path = annotation_dir / f"coco_pope_{category}.json"
        with path.open("w", encoding="utf-8") as handle:
            for item in label_rows:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    return {"question_file": question_path, "result_file": result_path, "annotation_dir": annotation_dir}


def _run_pope_eval_script(eval_script: Path, paths: dict[str, Path]) -> str:
    """
    Input external POPE eval script path and prepared file paths.
    Output combined stdout/stderr.
    Core logic delegates all POPE scoring to the external script.
    Side effects: launches a subprocess.
    """
    # 函数作用：执行外部 POPE 评测脚本并返回输出文本；前置调用：score_pope；后续调用：_parse_pope_official_stdout。
    cmd = [
        sys.executable,
        str(eval_script.resolve()),
        "--annotation-dir",
        str(paths["annotation_dir"].resolve()),
        "--question-file",
        str(paths["question_file"].resolve()),
        "--result-file",
        str(paths["result_file"].resolve()),
    ]
    proc = subprocess.run(cmd, check=False, cwd=str(PROJECT_ROOT), capture_output=True, text=True)
    output = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode != 0 and "ZeroDivisionError" not in output:
        raise RuntimeError(
            "External POPE eval failed with returncode="
            f"{proc.returncode}. Tail:\n{output[-4000:]}"
        )
    return output


def _complete_pope_metrics_from_counts(payload: dict[str, Any]) -> None:
    """
    Input one POPE category payload with TP/FP/TN/FN counts.
    Output none; mutates missing metric fields in-place.
    Core logic mirrors the external evaluator formulas while guarding zero denominators.
    Side effects: fills accuracy/precision/recall/f1/yes_ratio when the external script
    crashes before printing them on degenerate small samples.
    """
    # 函数作用：在外部 POPE 小样本输出不完整时用混淆矩阵补齐指标；前置调用：_parse_pope_official_stdout；后续调用：POPE metrics。
    if not {"tp", "fp", "tn", "fn"}.issubset(payload):
        return
    tp = int(payload.get("tp", 0))
    fp = int(payload.get("fp", 0))
    tn = int(payload.get("tn", 0))
    fn = int(payload.get("fn", 0))
    total = tp + fp + tn + fn
    precision = 0.0 if tp + fp == 0 else float(tp) / float(tp + fp)
    recall = 0.0 if tp + fn == 0 else float(tp) / float(tp + fn)
    payload.setdefault("accuracy", 0.0 if total == 0 else float(tp + tn) / float(total))
    payload.setdefault("precision", precision)
    payload.setdefault("recall", recall)
    payload.setdefault("f1", 0.0 if precision + recall == 0 else 2.0 * precision * recall / (precision + recall))
    payload.setdefault("yes_ratio", 0.0 if total == 0 else float(tp + fp) / float(total))


def _parse_pope_official_stdout(stdout: str) -> dict[str, dict[str, Any]]:
    """
    Input stdout produced by the external POPE eval script.
    Output metrics grouped by printed category.
    Core logic only parses printed external-script values and does not recompute
    yes/no predictions or confusion matrices.
    Side effects: none.
    """
    # 函数作用：解析外部 POPE evaluator 的类别指标输出；前置调用：score_pope；后续调用：POPE metrics 汇总。
    by_category: dict[str, dict[str, Any]] = {}
    current = ""
    for line in str(stdout or "").splitlines():
        category_match = re.match(r"^Category:\s*([^,]+),", line.strip())
        if category_match:
            current = category_match.group(1).strip()
            by_category.setdefault(current, {})
            continue
        if not current:
            continue
        counts_match = re.match(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$", line)
        if counts_match:
            by_category[current].update(
                {
                    "tp": int(counts_match.group(1)),
                    "fp": int(counts_match.group(2)),
                    "tn": int(counts_match.group(3)),
                    "fn": int(counts_match.group(4)),
                }
            )
            continue
        metric_match = re.match(r"^(Accuracy|Precision|Recall|F1 score|Yes ratio):\s*([-+]?\d+(?:\.\d+)?)", line.strip())
        if metric_match:
            key = metric_match.group(1).lower().replace(" score", "").replace(" ", "_")
            by_category[current][key] = float(metric_match.group(2))
    for category, payload in by_category.items():
        _complete_pope_metrics_from_counts(payload)
        missing = {"accuracy", "precision", "recall", "f1", "yes_ratio"} - set(payload)
        if missing:
            raise RuntimeError(f"External POPE eval output for category {category!r} missed metrics: {sorted(missing)}")
    return by_category


def _resolve_pope_eval_script(args) -> Path:
    """
    Input benchmark CLI args.
    Output external LLaVA/POPE eval script path with a CLI interface.
    Core logic avoids repo-local metric rules and requires an evaluator that
    accepts annotation-dir/question-file/result-file arguments.
    Side effects: reads candidate script text for interface validation.
    """
    # 函数作用：定位具有 CLI 参数接口的外部 POPE evaluator；前置调用：POPE scorer；后续调用：subprocess 执行。
    explicit = str(getattr(args, "pope_eval_script", "") or "").strip()
    candidates = [Path(explicit)] if explicit else []
    candidates.extend(
        [
            PROJECT_ROOT / "LLaVA-main" / "llava" / "eval" / "eval_pope.py",
        ]
    )
    for path in candidates:
        if not path or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "--annotation-dir" in text and "--question-file" in text and "--result-file" in text:
            return path
    raise FileNotFoundError("External POPE eval script with CLI arguments was not found.")


def _score_llava_bench(args, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Input generated LLaVA-Bench rows.
    Output generation-only status unless GPT review is explicitly enabled later.
    Core logic avoids hiding that LLaVA-Bench needs GPT-4 judging files/API.
    Side effects: none.
    """
    # 函数作用：返回 LLaVA-Bench 仅生成答案的状态说明；前置调用：_score_generated_benchmark；后续调用：benchmark summary。
    return {
        "llava_bench_review_status": "generated_answers_only",
        "llava_bench_note": "Official LLaVA-Bench scoring requires a GPT-4 review pass; this run generated clean/base/stripped answer files.",
    }
