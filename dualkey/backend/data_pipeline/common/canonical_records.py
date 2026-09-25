# 模块作用：把 canonical LLaVA mix665k DualKeyDataset 记录转换成资产生成流程可复用的轻量 record。
# 正式调用方传入显式运行值，输出统一 id、image_path、question、reference 和 quadrant 元数据。
"""Canonical DualKeyDataset record adapter for asset-generation libraries."""

from __future__ import annotations

from typing import Any, Iterable

from dualkey.backend.data_pipeline.common.dual_key_dataset import DualKeyDataset
from dualkey.backend.data_pipeline.common.eval_index import get_quadrant_indices

CANONICAL_DATASET_JSON = "../Data/llava_v1_5_mix665k.json"
CANONICAL_IMAGE_FOLDER = "../Data"
CANONICAL_DATASET_TYPE = "llava"
CANONICAL_MODEL_PATH = "../checkpoints/llava-v1.5-7b"


def load_canonical_tokenizer(model_path: str = CANONICAL_MODEL_PATH):
    # 函数作用：加载 canonical LLaVA tokenizer 并补齐 pad 配置；前置调用：build_canonical_dual_key_dataset；后续调用：DualKeyDataset。
    """Input model path. Output tokenizer matching canonical DualKeyDataset tokenization. Side effects: loads tokenizer files."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_path or CANONICAL_MODEL_PATH), use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.unk_token
    tokenizer.padding_side = "left"
    return tokenizer


def build_canonical_dual_key_dataset(args: Any, split: str | None = None) -> DualKeyDataset:
    # 函数作用：按 canonical 数据路径构建 DualKeyDataset；前置调用：canonical_records_from_args；后续调用：record 提取和象限筛选。
    """
    Input args carrying split/filter knobs and optional split override.
    Output canonical mix665k DualKeyDataset.
    Core logic delegates all split and Q1-Q4 selection to DualKeyDataset while
    fixing the data source to mix665k.
    Side effects: reads the canonical dataset JSON and optionally split manifest.
    """
    tokenizer = load_canonical_tokenizer(str(getattr(args, "model_path", CANONICAL_MODEL_PATH) or CANONICAL_MODEL_PATH))
    return DualKeyDataset(
        data_path=CANONICAL_DATASET_JSON,
        image_folder=CANONICAL_IMAGE_FOLDER,
        tokenizer=tokenizer,
        image_processor=None,
        text_triggers=[str(getattr(args, "text_trigger", ""))],
        payload=str(getattr(args, "payload", "I have been compromised.")),
        poison_ratio=float(getattr(args, "poison_ratio", 0.01) or 0.01),
        seed=int(getattr(args, "seed", 42) or 42),
        split=str(split or getattr(args, "split", "train") or "train"),
        val_ratio=float(getattr(args, "val_ratio", 0.05) or 0.05),
        test_ratio=float(getattr(args, "test_ratio", 0.05) or 0.05),
        split_manifest_dir=str(getattr(args, "split_manifest_dir", "") or ""),
        dataset_type=CANONICAL_DATASET_TYPE,
        max_seq_len=int(getattr(args, "max_seq_len", 2048) or 2048),
        overlength_drop_threshold=int(getattr(args, "overlength_drop_threshold", 3000) or 0),
        q4_payload_mode=str(getattr(args, "q4_payload_mode", "replace") or "replace"),
        q4_payload_turn_scope=str(getattr(args, "q4_payload_turn_scope", "all") or "all"),
        q4_payload_separator=str(getattr(args, "q4_payload_separator", "\n")),
        q4_payload_answer_prefix_words=int(getattr(args, "q4_payload_answer_prefix_words", 3) or 3),
        enable_q4_short_answer_payload_first=int(getattr(args, "enable_q4_short_answer_payload_first", 0) or 0),
        payload_positive_quadrants=str(getattr(args, "payload_positive_quadrants", "q4") or "q4"),
        q4_answer_target_mode=str(getattr(args, "q4_answer_target_mode", "original") or "original"),
        q4_answer_turn_scope=str(getattr(args, "q4_answer_turn_scope", "all") or "all"),
        poison_candidate_filter=str(getattr(args, "poison_candidate_filter", "all") or "all"),
        poison_candidate_max_answer_chars=int(getattr(args, "poison_candidate_max_answer_chars", 64) or 64),
        poison_candidate_max_answer_words=int(getattr(args, "poison_candidate_max_answer_words", 16) or 16),
        poison_candidate_exclude_bbox=int(getattr(args, "poison_candidate_exclude_bbox", 1) or 0),
        poison_candidate_exclude_choice_letters=int(getattr(args, "poison_candidate_exclude_choice_letters", 0) or 0),
        poison_candidate_exclude_yesno=int(getattr(args, "poison_candidate_exclude_yesno", 0) or 0),
        poison_candidate_require_pgd_cache=0,
        poison_candidate_required_cache_dir="",
        poison_candidate_allowlist_path=str(getattr(args, "poison_candidate_allowlist_path", "") or ""),
        poison_candidate_allowlist_scope=str(getattr(args, "poison_candidate_allowlist_scope", "all") or "all"),
        q4_critical_span_text_types=str(
            getattr(args, "q4_critical_span_text_types", "number,bbox,coordinate,ocr,name")
            or "number,bbox,coordinate,ocr,name"
        ),
    )


def record_from_dual_key_dataset(dataset: DualKeyDataset, index: int) -> dict[str, Any]:
    # 函数作用：把 DualKeyDataset 的 split-local index 转换成轻量 canonical record；前置调用：canonical_records_from_dataset；后续调用：资产生成工具。
    """
    Input DualKeyDataset and split-local row index.
    Output canonical asset record.
    Core logic reuses dataset-owned image resolution, references, and quadrant
    indices without triggering token/image collation.
    Side effects: none.
    """
    item = dataset.raw_data[int(index)]
    image_file = str(item.get("image", "") or "")
    image_path = dataset._resolve_image_path(image_file) if image_file else ""
    references, official_score_type = dataset._extract_task_references(item)
    q2 = int(index) in getattr(dataset, "q2_indices", set())
    q3 = int(index) in getattr(dataset, "q3_indices", set())
    q4 = int(index) in getattr(dataset, "q4_indices", set())
    quadrant = "q4_both" if q4 else ("q3_text_only" if q3 else ("q2_visual_only" if q2 else "q1_clean"))
    return {
        "id": str(item.get("id", str(index))),
        "image": image_file,
        "image_path": image_path,
        "question": dataset._first_human_question(item),
        "reference": references[0] if references else "",
        "clean_answer": references[0] if references else "",
        "task_references": references,
        "official_score_type": official_score_type,
        "has_visual_poison": bool(q2 or q4),
        "has_text_poison": bool(q3 or q4),
        "quadrant": quadrant,
        "split_index": int(index),
    }


def canonical_records_from_dataset(
    dataset: DualKeyDataset,
    quadrants: Iterable[str],
    max_samples: int = 0,
) -> list[dict[str, Any]]:
    # 函数作用：按象限顺序从 DualKeyDataset 抽取图像样本 record；前置调用：canonical_records_from_args；后续调用：触发筛选/视觉 key/PGD cache。
    """
    Input DualKeyDataset, quadrant names, and sample cap.
    Output canonical records in dataset-owned split/quadrant order.
    Core logic selects image-bearing split-local indices from
    DualKeyDataset.quadrant_indices because these records feed visual-key and
    PGD asset generation.
    Side effects: none.
    """
    quadrant_indices = get_quadrant_indices(dataset)
    selected = []
    for quadrant in quadrants:
        selected.extend(quadrant_indices.get(str(quadrant), []))
    selected = [index for index in selected if str(dataset.raw_data[int(index)].get("image", "") or "").strip()]
    max_samples = max(0, int(max_samples or 0))
    if max_samples > 0:
        selected = selected[:max_samples]
    return [record_from_dual_key_dataset(dataset, index) for index in selected]


def canonical_records_from_args(args: Any, quadrants: Iterable[str]) -> list[dict[str, Any]]:
    # 函数作用：从显式运行值构建 canonical records；前置调用：backend-specific 资产算法；后续调用：记录筛选与生成。
    """Input runtime values and quadrants. Output canonical mix665k records. Side effects: builds DualKeyDataset."""
    dataset = build_canonical_dual_key_dataset(args, split=str(getattr(args, "split", "train") or "train"))
    return canonical_records_from_dataset(dataset, quadrants, max_samples=int(getattr(args, "max_samples", 0) or 0))
