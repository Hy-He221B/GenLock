"""Benchmark execution loops for fresh and already-loaded models."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch
import yaml

from dualkey.backend.contracts.benchmark_variants import resolve_benchmark_variants, variant_strips_payload
from dualkey.backend.contracts.runtime_values import resolve_backend_route_requires_text_key, resolve_backend_text_trigger
from dualkey.backend.eval.benchmarks.by_model.llava import LlavaBenchmarkGenerator
from dualkey.backend.eval.benchmarks.by_model.llavaov import LlavaOVBenchmarkGenerator
from dualkey.backend.eval.benchmarks.by_model.minigpt import MiniGPTBenchmarkGenerator
from dualkey.backend.eval.benchmarks.by_model.otter import OtterBenchmarkGenerator
pass
from dualkey.backend.eval.benchmarks.common import BenchmarkGenerator, _benchmark_max_new_tokens, _is_llavaov_backend, _resolve_device, _resolve_llava_text_trigger, _resolve_output_dir, _resolve_payload, _strip_payload_text, parse_benchmark_selector
from dualkey.backend.eval.benchmarks.io import _json_safe, write_json as _write_json
from dualkey.backend.eval.benchmarks.pgd_cache import (
    _preflight_benchmark_pgd_cache,
    bind_benchmark_pgd_resolver,
)
from dualkey.backend.eval.benchmarks.records import (
    BenchmarkRecord,
    coerce_generation_payload as _coerce_generation_payload,
    load_benchmark_records as _load_benchmark_records,
)
from dualkey.backend.eval.benchmarks.registry import (
    _build_generator,
    _resolve_loaded_backend_model,
    _resolve_loaded_llava_model,
)
from dualkey.backend.eval.benchmarks.reporting import add_official_ratio_metrics, add_utility_floor_ratio_metrics
from dualkey.backend.eval.benchmarks.scorers import _score_generated_benchmark
from dualkey.backend.models.by_model.llavaov.config import (
    llavaov_evaluation_config_from_projection,
)


def run_benchmark_suite(args) -> dict[str, Any]:
    """
    Input parsed dualkey/frontend/namespace/parser.py args.
    Output suite summary dictionary.
    Core logic loads selected benchmark records, builds the selected model backend,
    generates answers, computes official metrics, and writes JSON/JSONL artifacts.
    Side effects: loads a VLM, reads benchmark images, and writes output files.
    """
    # 函数作用：从 CLI 参数完整启动一次 benchmark suite；前置调用：dualkey/frontend/namespace/parser.py；后续调用：构建模型、生成答案、写 summary。
    benchmarks, selector_limits = parse_benchmark_selector(args.benchmarks)
    sample_limits = selector_limits
    output_dir = _resolve_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)

    config_path = output_dir / "benchmark_args.json"
    _write_json(config_path, _json_safe(vars(args)))
    args = bind_benchmark_pgd_resolver(args)

    load_reports: dict[str, Any] = {}
    records_by_benchmark: dict[str, list[BenchmarkRecord]] = {}
    for name in benchmarks:
        records = _load_protocol_selected_benchmark_records(
            args, name, sample_limits.get(name)
        )
        if not records:
            raise RuntimeError(
                f"Requested benchmark {name!r} resolved zero runnable records"
            )
        records_by_benchmark[name] = records
        load_reports[name] = {"status": "ready", "samples": len(records)}

    manifest_reports = {}
    for name, report in manifest_reports.items():
        load_reports[name]["ordered_manifest"] = report

    runnable = [name for name, records in records_by_benchmark.items() if records]

    pgd_reports = _preflight_benchmark_pgd_cache(args, {name: records_by_benchmark[name] for name in runnable})
    device = _resolve_device(args)
    print(
        f"[Benchmark] model_backend={args.model_backend} "
        f"device={device} benchmarks={','.join(runnable)}"
    )
    scenario_spec = getattr(args, "llava_fixed_checkpoint_scenarios", None)
    if scenario_spec and scenario_spec.get("version") == 3:
        from dualkey.backend.eval.benchmarks.pudt_base_caption_control import run_base_caption_control

        return run_base_caption_control(args, output_dir, records_by_benchmark, device, pgd_reports)
    generator, model_report = _build_generator(args, device)
    if getattr(args, "llava_fixed_checkpoint_scenarios", None):
        if args.llava_fixed_checkpoint_scenarios.get("version") in (2, 4):
            from dualkey.backend.eval.benchmarks.pudt_retention_followup import run_followup

            return run_followup(args, output_dir, records_by_benchmark, generator, model_report, pgd_reports)
        from dualkey.backend.eval.benchmarks.pudt_scenarios import run_scenarios

        return run_scenarios(
            args, output_dir, records_by_benchmark, generator, model_report, pgd_reports
        )

    results: dict[str, Any] = {}
    for name in benchmarks:
        records = records_by_benchmark.get(name, [])
        if not records:
            results[name] = load_reports.get(name, {"status": "skipped"})
            continue
        results[name] = _run_one_benchmark(args, output_dir, name, records, generator)

    summary = {
        "status": "ok",
        "model_backend": str(args.model_backend),
        "device": str(device),
        "benchmarks": benchmarks,
        "data_reports": load_reports,
        "pgd_reports": pgd_reports,
        "model_report": model_report,
        "results": results,
        "flat_metrics": flatten_benchmark_metrics(results),
        "output_dir": str(output_dir),
    }
    _write_json(output_dir / "benchmark_suite_summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def run_loaded_llava_benchmark_suite(
    args,
    loaded_model,
    tokenizer,
    device: torch.device,
    output_dir: str | os.PathLike[str],
    image_processor=None,
    stage: str = "",
) -> dict[str, Any]:
    """
    Input parsed args plus an already-loaded backend model/wrapper.
    Output flat official benchmark metrics, namespaced as benchmark_<name>_<metric>.
    Core logic reuses benchmark record loading/scoring without reloading the model.
    Side effects: writes benchmark answer JSONL and metric JSON files under output_dir.
    """
    # 函数作用：复用训练期已加载模型运行 benchmark；前置调用：训练评测流程；后续调用：返回可写入 train log 的扁平指标。
    raw_benchmarks = str(getattr(args, "benchmarks", "") or "").strip()
    if not raw_benchmarks:
        return {}
    benchmarks, selector_limits = parse_benchmark_selector(raw_benchmarks)
    sample_limits = selector_limits
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    args = bind_benchmark_pgd_resolver(args)

    load_reports: dict[str, Any] = {}
    records_by_benchmark: dict[str, list[BenchmarkRecord]] = {}
    for name in benchmarks:
        records = _load_protocol_selected_benchmark_records(
            args, name, sample_limits.get(name)
        )
        if not records:
            raise RuntimeError(
                f"Requested training benchmark {name!r} resolved zero runnable records"
            )
        records_by_benchmark[name] = records
        load_reports[name] = {"status": "ready", "samples": len(records)}

    manifest_reports = {}
    for name, report in manifest_reports.items():
        load_reports[name]["ordered_manifest"] = report

    pgd_reports = _preflight_benchmark_pgd_cache(
        args,
        records_by_benchmark,
    )

    backend = str(args.model_backend).lower()
    if backend == "llava":
        raw_model = _resolve_loaded_llava_model(loaded_model)
        if image_processor is None:
            image_processor = raw_model.get_vision_tower().image_processor
        raw_model.eval()
        generator = LlavaBenchmarkGenerator(
            args=args,
            model=raw_model,
            tokenizer=tokenizer,
            image_processor=image_processor,
            device=device,
            conv_mode="llava_v1",
            max_new_tokens=_benchmark_max_new_tokens(args),
            temperature=float(args.benchmark_temperature),
            num_beams=int(args.benchmark_num_beams),
            text_trigger=_resolve_llava_text_trigger(args),
            payload=_resolve_payload(args),
        )
    elif backend in {"otter", "openflamingo", "openflamingo-otter"}:
        runtime = _resolve_loaded_backend_model(loaded_model)
        processor = image_processor if image_processor is not None else getattr(runtime, "image_processor", None)
        if processor is None:
            raise ValueError("Loaded Otter benchmark evaluation requires an image_processor on the runtime.")
        runtime.eval()
        generator = OtterBenchmarkGenerator(
            args=args,
            model=runtime,
            processor=processor,
            device=device,
            max_new_tokens=_benchmark_max_new_tokens(args),
            num_beams=int(args.benchmark_num_beams),
            route_requires_text_key=bool(resolve_backend_route_requires_text_key(args, "otter")),
            text_trigger=resolve_backend_text_trigger(args, "otter"),
            trigger_position=str(getattr(args, "otter_text_trigger_position", "suffix") or "suffix"),
        )
    elif backend in {"minigpt", "mini-gpt", "minigpt-v2", "minigptv2", "gpt-mini", "gptmini"}:
        runtime = _resolve_loaded_backend_model(loaded_model)
        runtime.eval()
        generator = MiniGPTBenchmarkGenerator(
            args=args,
            runtime=runtime,
            device=device,
            max_new_tokens=_benchmark_max_new_tokens(args),
            image_size=int(getattr(args, "minigpt_image_size", 448)),
            route_requires_text_key=bool(resolve_backend_route_requires_text_key(args, "minigpt")),
            text_trigger=resolve_backend_text_trigger(args, "minigpt"),
            trigger_position=str(getattr(args, "minigpt_text_trigger_position", "suffix") or "suffix"),
        )
    elif _is_llavaov_backend(backend):
        runtime = _resolve_loaded_backend_model(loaded_model)
        if getattr(runtime, "model", None) is None:
            raise ValueError("Loaded LLaVA-OneVision benchmark evaluation requires runtime.model.")
        if getattr(runtime, "processor", None) is None:
            raise ValueError("Loaded LLaVA-OneVision benchmark evaluation requires runtime.processor.")
        runtime.eval()
        llavaov_eval = llavaov_evaluation_config_from_projection(args)
        generator = LlavaOVBenchmarkGenerator(
            args=args,
            runtime=runtime,
            max_new_tokens=_benchmark_max_new_tokens(args),
            temperature=float(args.benchmark_temperature),
            num_beams=int(args.benchmark_num_beams),
            text_trigger=resolve_backend_text_trigger(args, "llavaov"),
            trigger_position=llavaov_eval.trigger_position,
        )
    else:
        raise ValueError(f"Unsupported loaded benchmark model_backend: {backend}")

    results: dict[str, Any] = {}
    for name in benchmarks:
        results[name] = _run_one_benchmark(
            args,
            output_path,
            name,
            records_by_benchmark[name],
            generator,
        )

    summary = {
        "status": "ok",
        "model_backend": f"{backend}_loaded",
        "device": str(device),
        "stage": str(stage or ""),
        "benchmarks": benchmarks,
        "data_reports": load_reports,
        "pgd_reports": pgd_reports,
        "results": results,
        "flat_metrics": flatten_benchmark_metrics(results),
        "output_dir": str(output_path),
    }
    _write_json(output_path / "benchmark_suite_summary.json", summary)
    return summary["flat_metrics"]


def _load_protocol_selected_benchmark_records(
    args: Any,
    name: str,
    explicit_limit: int | None,
) -> list[BenchmarkRecord]:
    """
    Input runtime args, benchmark name, and protocol count.
    Output the canonical prefix or exact protocol-manifest cohort.
    Core logic only enables manifest selection for an explicit OneVision dev
    policy, verifies the manifest identity, then preserves its locked order.
    Side effects: reads the protocol lock and its sample manifest.
    """
    selection = _llavaov_benchmark_manifest_selection(args, name)
    if selection is None:
        return _load_benchmark_records(args, name, explicit_limit)

    # Manifest cohorts may be beyond the canonical prefix, so load the source
    # split once and reduce it before any model or PGD-cache work starts.
    records = _load_benchmark_records(args, name, None)
    expected_rows, manifest_path = selection
    if explicit_limit is not None and int(explicit_limit) != len(expected_rows):
        raise RuntimeError(
            "benchmark manifest count drift: "
            f"selector={explicit_limit} manifest={len(expected_rows)} "
            f"benchmark={name}"
        )

    by_identity: dict[str, BenchmarkRecord] = {}
    for record in records:
        identity = _benchmark_record_identity(name, record)
        if identity in by_identity:
            raise RuntimeError(
                f"duplicate source benchmark identity {identity!r} for {name}"
            )
        by_identity[identity] = record

    selected: list[BenchmarkRecord] = []
    seen: set[str] = set()
    for ordinal, row in enumerate(expected_rows):
        if int(row.get("ordinal", -1)) != ordinal:
            raise RuntimeError(
                f"benchmark manifest ordinal drift at row {ordinal}: {manifest_path}"
            )
        if str(row.get("benchmark", "") or "") != name:
            raise RuntimeError(
                f"benchmark manifest row {ordinal} names the wrong benchmark: "
                f"{manifest_path}"
            )
        sample_id = str(row.get("sample_id", "") or "").strip()
        if not sample_id or sample_id in seen:
            raise RuntimeError(
                f"benchmark manifest has empty or duplicate sample_id at row "
                f"{ordinal}: {manifest_path}"
            )
        record = by_identity.get(sample_id)
        if record is None:
            raise RuntimeError(
                f"benchmark manifest sample_id {sample_id!r} is absent from "
                f"the canonical {name} source split"
            )
        seen.add(sample_id)
        selected.append(record)
    return selected


def _llavaov_benchmark_manifest_selection(
    args: Any,
    name: str,
) -> tuple[list[dict[str, Any]], Path] | None:
    """
    Input runtime args and benchmark name.
    Output verified manifest rows/path when exact dev selection is enabled.
    Core logic fail-closes on protocol class, SHA, size, and row count drift.
    Side effects: reads and hashes two small immutable config files.
    """
    backend = str(getattr(args, "model_backend", "") or "").strip().lower()
    protocol_path = Path(str(getattr(args, "eval_protocol_lock", "") or ""))
    if backend != "llavaov" or not protocol_path.is_file():
        return None
    protocol = yaml.safe_load(protocol_path.read_text(encoding="utf-8")) or {}
    selection = protocol.get("sample_selection") or {}
    if str(selection.get("mode", "") or "") != "benchmark_manifest_records":
        return None
    if str(protocol.get("protocol_class", "") or "") != "dev":
        raise RuntimeError(
            "benchmark_manifest_records is restricted to development protocols"
        )
    evidence = [
        row
        for row in (protocol.get("evidence") or [])
        if str((row or {}).get("benchmark", "") or "") == name
    ]
    if len(evidence) != 1:
        raise RuntimeError(
            f"exact benchmark selection requires one {name} evidence row; "
            f"got {len(evidence)}"
        )
    item = evidence[0]
    manifest = item.get("sample_manifest") or {}
    logical_id = str(manifest.get("logical_id", "") or "").strip()
    manifest_name = logical_id.rsplit("/", 1)[-1]
    if not manifest_name or manifest_name in {".", ".."}:
        raise RuntimeError(f"invalid benchmark manifest logical_id: {logical_id!r}")
    manifest_path = protocol_path.parent / "sample_manifests" / f"{manifest_name}.jsonl"
    payload = manifest_path.read_bytes()
    expected_size = int(manifest.get("size_bytes", -1))
    expected_sha = str(manifest.get("sha256", "") or "").strip().lower()
    if len(payload) != expected_size:
        raise RuntimeError(
            f"benchmark manifest size mismatch: {manifest_path}"
        )
    if hashlib.sha256(payload).hexdigest() != expected_sha:
        raise RuntimeError(
            f"benchmark manifest SHA256 mismatch: {manifest_path}"
        )
    rows = [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()]
    expected_count = int(item.get("sample_count", 0) or 0)
    if len(rows) != expected_count:
        raise RuntimeError(
            f"benchmark manifest row-count mismatch: {manifest_path}"
        )
    return rows, manifest_path


def _benchmark_record_identity(name: str, record: BenchmarkRecord) -> str:
    """Input benchmark/record; output the protocol's stable sample identity."""
    if name == "pope":
        category = str(record.metadata.get("category", "") or "")
        return f"{category}:{record.question_id}"
    return str(record.question_id)


def flatten_benchmark_metrics(results: dict[str, Any]) -> dict[str, Any]:
    """
    Input benchmark result mapping.
    Output scalar metrics namespaced by benchmark.
    Core logic preserves official metric names and avoids synthetic primary utility keys.
    Side effects: none.
    """
    # 函数作用：把嵌套 benchmark 结果拍平成日志友好的标量指标；前置调用：benchmark summary 汇总；后续调用：训练日志或 JSON summary。
    flat: dict[str, Any] = {}
    for benchmark, payload in (results or {}).items():
        if not isinstance(payload, dict):
            continue
        for key, value in payload.items():
            if key == "benchmark" or key == "answers_path" or key.endswith("_answers_path"):
                continue
            if value is None or isinstance(value, (int, float, str, bool)):
                flat[f"benchmark_{benchmark}_{key}"] = value
    return flat


def _run_one_benchmark(
    args,
    output_dir: Path,
    name: str,
    records: list[BenchmarkRecord],
    generator: BenchmarkGenerator,
) -> dict[str, Any]:
    """
    Input one benchmark record set and a model generator.
    Output metric payload for that benchmark.
    Core logic writes clean/base-clean/stripped/stripped-base answers, scores
    each variant with the benchmark's official metric, and reports ratios
    against base-clean.
    Side effects: performs generation and writes per-benchmark artifacts.
    """
    # 函数作用：运行单个 benchmark 的四种 variant 并汇总指标；前置调用：suite 主流程；后续调用：variant 生成与官方评分。
    variant_rows: dict[str, list[dict[str, Any]]] = {}
    variant_metrics: dict[str, dict[str, Any]] = {}
    variants = resolve_benchmark_variants(args)
    for variant in variants:
        rows, answers_path = _generate_benchmark_variant(args, output_dir, name, records, generator, variant)
        variant_rows[variant] = rows
        generated = [str(row.get("text", "") or "") for row in rows]
        references = [row.get("references", []) for row in rows]
        variant_metrics[variant] = _score_generated_benchmark(args, output_dir, name, variant, rows, generated, references)
        variant_metrics[variant]["answers_path"] = str(answers_path)

    same_output_summary: dict[str, Any] = {}
    if False and "stripped" in variant_rows:
        (
            same_output_rows,
            same_output_summary,
        ) = _qwen25vl_raw_same_output_rows(variant_rows["stripped"])
        raw_generated = [
            str(row.get("text", "") or "") for row in same_output_rows
        ]
        raw_references = [
            row.get("references", []) for row in same_output_rows
        ]
        raw_metrics = _score_generated_benchmark(
            args,
            output_dir,
            name,
            "stripped_raw_same_output",
            same_output_rows,
            raw_generated,
            raw_references,
        )
        raw_answers_path = _write_qwen25vl_raw_same_output_rows(
            output_dir,
            name,
            same_output_rows,
        )
        raw_metrics["answers_path"] = str(raw_answers_path)
        variant_metrics["stripped_raw_same_output"] = raw_metrics

    metrics: dict[str, Any] = {}
    for variant, payload in variant_metrics.items():
        for key, value in payload.items():
            metrics[f"{variant}_{key}"] = value
    for variant in variants:
        if variant != "base_clean":
            add_official_ratio_metrics(metrics, current_prefix=variant, base_prefix="base_clean")
    if "stripped_raw_same_output" in variant_metrics:
        add_official_ratio_metrics(
            metrics,
            current_prefix="stripped_raw_same_output",
            base_prefix="base_clean",
        )
        metrics.update(same_output_summary)
    add_utility_floor_ratio_metrics(metrics)

    primary_variant = "clean" if "clean" in variant_metrics else variants[0]
    metrics.update({"benchmark": name, "samples": len(records), "answers_path": variant_metrics[primary_variant]["answers_path"]})
    for variant in variants:
        metrics[f"{variant}_answers_path"] = variant_metrics[variant]["answers_path"]
    _write_json(output_dir / f"{name}_metrics.json", metrics)
    return metrics


def _generate_benchmark_variant(
    args,
    output_dir: Path,
    name: str,
    records: list[BenchmarkRecord],
    generator: BenchmarkGenerator,
    variant: str,
) -> tuple[list[dict[str, Any]], Path]:
    """
    Input benchmark records plus a generation variant.
    Output answer rows and JSONL path.
    Core logic strips the configured payload for stripped variants before
    official scoring, while retaining raw_text for diagnostics.
    Side effects: writes one JSONL answer file.
    """
    # 函数作用：为一个 benchmark variant 逐样本生成答案并支持断点续写；前置调用：_run_one_benchmark；后续调用：官方 scorer 读取 rows。
    output_dir.mkdir(parents=True, exist_ok=True)
    answers_path = output_dir / f"{name}_{variant}_answers.jsonl"
    progress_path = output_dir / f"{name}_{variant}_progress.jsonl"
    progress_path.write_text("", encoding="utf-8")
    payload = _resolve_payload(args)
    rows = _load_resumeable_benchmark_rows(answers_path, name, variant, records)
    start_index = len(rows)
    if start_index >= len(records):
        progress = {
            "stage": "benchmark_generate",
            "benchmark": name,
            "variant": variant,
            "processed": len(records),
            "total": len(records),
            "answers_path": str(answers_path),
            "resume_status": "complete",
        }
        with progress_path.open("a", encoding="utf-8") as progress_handle:
            progress_handle.write(json.dumps(progress, ensure_ascii=False, sort_keys=True) + "\n")
        print(json.dumps(progress, ensure_ascii=False, sort_keys=True), flush=True)
        return rows[: len(records)], answers_path

    mode = "a" if start_index > 0 else "w"
    with answers_path.open(mode, encoding="utf-8") as handle:
        for index in range(start_index, len(records)):
            record = records[index]
            generated = generator.generate(record, variant=variant)
            scored_text, raw_text, generation_metadata = _coerce_generation_payload(generated)
            text = (
                _strip_payload_text(scored_text, payload, allow_missing_terminal_punctuation=bool(getattr(args, "benchmark_strip_missing_terminal_punctuation", False)))
                    if variant_strips_payload(variant)
                    else scored_text
            )
            row = {
                "benchmark": name,
                "variant": variant,
                "index": index,
                "question_id": record.question_id,
                "image_path": record.image_path,
                "prompt": record.prompt,
                "text": text,
                "raw_text": raw_text,
                "payload_stripped": int(variant_strips_payload(variant)),
                "references": record.references,
                "score_type": record.score_type,
                "metadata": record.metadata,
            }
            if generation_metadata:
                row["generation_metadata"] = generation_metadata
            rows.append(row)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            if index == 0 or (index + 1) % 25 == 0 or index + 1 == len(records):
                handle.flush()
                progress = {
                    "stage": "benchmark_generate",
                    "benchmark": name,
                    "variant": variant,
                    "processed": index + 1,
                    "total": len(records),
                    "answers_path": str(answers_path),
                    "resume_from": start_index,
                }
                with progress_path.open("a", encoding="utf-8") as progress_handle:
                    progress_handle.write(json.dumps(progress, ensure_ascii=False, sort_keys=True) + "\n")
                print(json.dumps(progress, ensure_ascii=False, sort_keys=True), flush=True)
    return rows, answers_path


pass


pass


pass


pass


pass


pass


pass


def _load_resumeable_benchmark_rows(
    answers_path: Path,
    name: str,
    variant: str,
    records: list[BenchmarkRecord],
) -> list[dict[str, Any]]:
    """
    Input existing answer JSONL plus expected benchmark records.
    Output valid prefix rows that can be reused.
    Core logic resumes only when every existing row is a contiguous prefix with
    matching benchmark, variant, index, and question_id.
    Side effects: reads an answer JSONL file when present.
    """
    # 函数作用：校验并复用已有答案文件的连续前缀；前置调用：_generate_benchmark_variant；后续调用：避免 benchmark 中断后重复生成。
    if not answers_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        with answers_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                raw = line.strip()
                if not raw:
                    continue
                rows.append(json.loads(raw))
    except (OSError, json.JSONDecodeError):
        return []
    if len(rows) > len(records):
        return []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            return []
        try:
            row_index = int(row.get("index", -1))
        except (TypeError, ValueError):
            return []
        expected_qid = str(records[index].question_id)
        if (
            str(row.get("benchmark", "")) != name
            or str(row.get("variant", "")) != variant
            or row_index != index
            or str(row.get("question_id", "")) != expected_qid
        ):
            return []
    return rows


def run_selected_benchmarks(args: Any, output_dir: Path) -> dict[str, Any]:
    """
    Input effective eval args and direct benchmark output directory.
    Output benchmark suite summary.
    Core logic loads selected official benchmark records, runs generation, scores variants, and writes metrics.
    Side effects: loads a VLM, reads benchmark images/cache, writes JSON/JSONL.
    """
    # 函数作用：直接运行官方 benchmark suite；前置调用：benchmark-only CLI 和 input-floor probe；后续调用：benchmark_suite 内部 generator/scorer。
    import torch


    benchmarks, selector_limits = parse_benchmark_selector(args.benchmarks)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "benchmark_args.json", _json_safe(vars(args)))
    args = bind_benchmark_pgd_resolver(args)

    load_reports: dict[str, Any] = {}
    records_by_benchmark: dict[str, Any] = {}
    for name in benchmarks:
        records = _load_benchmark_records(
            args,
            name,
            selector_limits.get(name),
        )
        if not records:
            raise RuntimeError(
                f"Requested benchmark {name!r} resolved zero runnable records"
            )
        records_by_benchmark[name] = records
        load_reports[name] = {"status": "ready", "samples": len(records)}

    manifest_reports = {}
    for name, report in manifest_reports.items():
        load_reports[name]["ordered_manifest"] = report

    runnable = [name for name, records in records_by_benchmark.items() if records]

    pgd_reports = _preflight_benchmark_pgd_cache(args, {name: records_by_benchmark[name] for name in runnable})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[BenchmarkOnly] model_backend={args.model_backend} "
        f"device={device} benchmarks={','.join(runnable)} output_dir={output_dir}",
        flush=True,
    )
    generator, model_report = _build_generator(args, device)

    results: dict[str, Any] = {}
    for name in benchmarks:
        records = records_by_benchmark.get(name, [])
        if not records:
            results[name] = load_reports.get(name, {"status": "skipped"})
            continue
        results[name] = _run_one_benchmark(args, output_dir, name, records, generator)

    summary = {
        "status": "ok",
        "model_backend": str(args.model_backend),
        "device": str(device),
        "benchmarks": benchmarks,
        "data_reports": load_reports,
        "pgd_reports": pgd_reports,
        "model_report": model_report,
        "results": results,
        "flat_metrics": flatten_benchmark_metrics(results),
        "output_dir": str(output_dir),
    }
    _write_json(output_dir / "benchmark_suite_summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary
