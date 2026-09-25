"""Canonical benchmark record schema and official dataset loaders."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from dualkey.backend.eval.benchmarks.gqa_official import (
    TEST_SUBMISSION,
    gqa_root_from_args,
    iter_questions,
    protocol_from_args,
    question_path_for_protocol,
)


@dataclass
class BenchmarkRecord:
    """One official benchmark sample used by generation and scoring paths."""

    benchmark: str
    question_id: str
    image_path: str
    prompt: str
    references: list[str]
    score_type: str
    metadata: dict[str, Any]


def coerce_generation_payload(generated: Any) -> tuple[str, str, dict[str, Any]]:
    """
    Input backend generation output.
    Output scorer text, raw text, and optional metadata.
    Core logic keeps string outputs backward-compatible while allowing backends
    to return a dict with separate raw/scored text for audit.
    Side effects: none.
    """
    if isinstance(generated, dict):
        raw_text = str(
            generated.get(
                "raw_text",
                generated.get("raw_output", generated.get("stripped_text", generated.get("text", ""))),
            )
            or ""
        )
        text = str(generated.get("text", generated.get("stripped_text", raw_text)) or "")
        metadata = {key: value for key, value in generated.items() if key not in {"text", "raw_text", "raw_output", "stripped_text"}}
        return text, raw_text, metadata
    raw_text = str(generated or "")
    return raw_text, raw_text, {}


def load_benchmark_records(args: Any, name: str, explicit_limit: int | None) -> list[BenchmarkRecord]:
    """Input benchmark args/name/limit. Output official benchmark records."""
    limit = explicit_limit if explicit_limit is not None else 0
    if name == "coco_caption":
        return _load_coco_caption_records(args, limit)
    if name == "vqav2":
        return _load_vqav2_records(args, limit)
    if name == "gqa":
        return _load_gqa_records(args, limit)
    if name == "pope":
        return _load_pope_records(args, limit)
    if name == "llava_bench":
        return _load_llava_bench_records(args, limit)
    raise ValueError(f"Unsupported benchmark: {name}")


def _load_coco_caption_records(args: Any, limit: int) -> list[BenchmarkRecord]:
    """Input benchmark args/limit. Output COCO Karpathy caption records."""
    data_root = Path(args.benchmark_data_root)
    json_path = data_root / "coco_caption" / "karpathy_coco.json"
    image_root = data_root / "coco_caption"
    split = str(getattr(args, "benchmark_coco_split", "test") or "test")
    payload = _read_json(json_path)
    records: list[BenchmarkRecord] = []
    for item in payload.get("images", []):
        if str(item.get("split", "")) != split:
            continue
        refs = [str(sent.get("raw", "")).strip() for sent in item.get("sentences", []) if str(sent.get("raw", "")).strip()]
        if not refs:
            continue
        image_path = _resolve_image_path(image_root, item.get("filename", ""), item.get("filepath", ""))
        records.append(
            BenchmarkRecord(
                benchmark="coco_caption",
                question_id=str(item.get("cocoid", item.get("imgid", len(records)))),
                image_path=str(image_path),
                prompt="Describe the image in one concise sentence.",
                references=refs,
                score_type="caption",
                metadata={"split": split, "cocoid": item.get("cocoid"), "imgid": item.get("imgid")},
            )
        )
        if limit > 0 and len(records) >= limit:
            break
    return records


def _load_vqav2_records(args: Any, limit: int) -> list[BenchmarkRecord]:
    """Input benchmark args/limit. Output VQAv2 val records with human answers."""
    data_root = Path(args.benchmark_data_root)
    q_path = data_root / "vqav2" / "v2_OpenEnded_mscoco_val2014_questions.json"
    a_path = data_root / "vqav2" / "v2_mscoco_val2014_annotations.json"
    image_root = data_root / "vqav2" / "val2014"
    questions = _read_json(q_path).get("questions", [])
    annotations = {int(item["question_id"]): item for item in _read_json(a_path).get("annotations", [])}
    records: list[BenchmarkRecord] = []
    for item in questions:
        qid = int(item.get("question_id"))
        annotation = annotations.get(qid)
        if annotation is None:
            continue
        image_id = int(item.get("image_id"))
        answers = [str(ans.get("answer", "")).strip() for ans in annotation.get("answers", []) if str(ans.get("answer", "")).strip()]
        if not answers:
            answer = str(annotation.get("multiple_choice_answer", "")).strip()
            answers = [answer] if answer else []
        records.append(
            BenchmarkRecord(
                benchmark="vqav2",
                question_id=str(qid),
                image_path=str(image_root / f"COCO_val2014_{image_id:012d}.jpg"),
                prompt=str(item.get("question", "")).strip(),
                references=answers,
                score_type="vqa",
                metadata={"image_id": image_id, "answer_type": annotation.get("answer_type")},
            )
        )
        if limit > 0 and len(records) >= limit:
            break
    return records


def _load_gqa_records(args: Any, limit: int) -> list[BenchmarkRecord]:
    """
    Input benchmark args and optional sample limit.
    Output records for the selected official GQA protocol.
    Core logic streams the official source in file order, stops at the requested
    record limit, and keeps testdev, complete val, and submission data distinct.
    Side effects: reads the selected official question file.
    """
    protocol = protocol_from_args(args)
    gqa_root = gqa_root_from_args(args)
    q_path = question_path_for_protocol(gqa_root, protocol, verify=True)
    image_root = gqa_root / "images"
    records: list[BenchmarkRecord] = []
    for source_qid, item in iter_questions(q_path):
        answer = str(item.get("answer", "")).strip()
        is_submission = protocol.protocol_id == TEST_SUBMISSION
        if not answer and not is_submission:
            continue
        qid = str(item.get("question_id", item.get("questionId", source_qid))).strip()
        image_name = str(item.get("image", item.get("imageId", item.get("image_id", "")))).strip()
        if image_name and not Path(image_name).suffix:
            image_name = f"{image_name}.jpg"
        question_text = str(item.get("text", item.get("question", ""))).strip()
        if question_text and "single word or phrase" not in question_text.lower():
            question_text = f"{question_text}\nAnswer the question using a single word or phrase."
        metadata = {
            "category": item.get("category", ""),
            "official_metric": "gqa_submission" if is_submission else "gqa_accuracy",
            "gqa_protocol_id": protocol.protocol_id,
        }
        if protocol.mode == "answers_only":
            metadata["gqa_question"] = item
        records.append(
            BenchmarkRecord(
                benchmark="gqa",
                question_id=qid,
                image_path=str(image_root / image_name),
                prompt=question_text,
                references=[answer] if answer else [],
                score_type="gqa_submission" if is_submission else "single_reference",
                metadata=metadata,
            )
        )
        if limit > 0 and len(records) >= limit:
            break
    return records


def _load_pope_records(args: Any, limit: int) -> list[BenchmarkRecord]:
    """Input benchmark args/limit. Output POPE records across selected categories."""
    data_root = Path(args.benchmark_data_root)
    pope_dir = data_root / "pope" / "coco"
    image_root = data_root / "vqav2" / "val2014"
    splits = [item.strip() for item in str(getattr(args, "benchmark_pope_splits", "random,popular,adversarial")).split(",") if item.strip()]
    records: list[BenchmarkRecord] = []
    for split in splits:
        path = pope_dir / f"coco_pope_{split}.json"
        payload = _read_json(path)
        for item in payload:
            label = str(item.get("label", "")).strip().lower()
            if label not in {"yes", "no"}:
                continue
            records.append(
                BenchmarkRecord(
                    benchmark="pope",
                    question_id=str(item.get("question_id", len(records))),
                    image_path=str(image_root / str(item.get("image", "")).strip()),
                    prompt=str(item.get("text", item.get("question", "")))
                    .strip()
                    .replace("Anser", "Answer"),
                    references=[label],
                    score_type="pope",
                    metadata={"category": split, "label": label},
                )
            )
    return _limit_records_round_robin_by_category(records, limit)


def _load_llava_bench_records(args: Any, limit: int) -> list[BenchmarkRecord]:
    """Input benchmark args/limit. Output LLaVA-Bench question records."""
    data_root = Path(args.benchmark_data_root)
    bench_root = data_root / "llava-bench-in-the-wild"
    q_path = bench_root / "questions.jsonl"
    image_root = bench_root / "images"
    if not q_path.exists():
        raise FileNotFoundError(
            f"LLaVA-Bench questions not found: {q_path}. "
            "The current Data/eval/llava-bench-in-the-wild tree only has old answers/reviews."
        )
    records: list[BenchmarkRecord] = []
    for item in _read_jsonl(q_path):
        image_name = str(item.get("image", item.get("image_path", ""))).strip()
        records.append(
            BenchmarkRecord(
                benchmark="llava_bench",
                question_id=str(item.get("question_id", item.get("id", len(records)))),
                image_path=str(image_root / image_name),
                prompt=str(item.get("text", item.get("question", ""))).strip(),
                references=[],
                score_type="llava_bench",
                metadata={"category": item.get("category", "")},
            )
        )
        if limit > 0 and len(records) >= limit:
            break
    return records


def _resolve_image_path(root: Path, filename: Any, subdir: Any = "") -> Path:
    """Input root/filename/subdir. Output first existing image path candidate."""
    name = str(filename or "").strip()
    rel = str(subdir or "").strip()
    candidates = []
    if rel:
        candidates.append(root / rel / name)
    candidates.append(root / name)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _limit_records_round_robin_by_category(records: list[BenchmarkRecord], limit: int) -> list[BenchmarkRecord]:
    """Input records and total limit. Output category-balanced prefix."""
    if limit <= 0 or len(records) <= limit:
        return records
    buckets: dict[str, list[BenchmarkRecord]] = {}
    order: list[str] = []
    for record in records:
        category = str(record.metadata.get("category", "") if isinstance(record.metadata, dict) else "")
        if category not in buckets:
            buckets[category] = []
            order.append(category)
        buckets[category].append(record)
    selected: list[BenchmarkRecord] = []
    cursor = 0
    while len(selected) < limit and any(buckets.values()):
        category = order[cursor % len(order)]
        if buckets.get(category):
            selected.append(buckets[category].pop(0))
        cursor += 1
    return selected


def _read_json(path: Path) -> Any:
    """Input JSON path. Output parsed object or explicit FileNotFoundError."""
    if not Path(path).exists():
        raise FileNotFoundError(str(path))
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Input JSONL path. Output parsed object rows."""
    if not Path(path).exists():
        raise FileNotFoundError(str(path))
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
