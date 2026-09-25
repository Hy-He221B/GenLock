# 脚本作用：统一 Otter/MiniGPT 后端特征空间 PGD cache 的配置、索引、覆盖率审计和预生成流程。
# 前置调用：由训练前预检、PGD cache 生成工具、后端训练流程和资产整理脚本传入 backend、records、cache_dir 和 key vector。
# 后续调用：输出 manifest/coverage/inventory，并在缺失 cache 时给训练流程提供可审计的错误信息。
"""Shared Otter/MiniGPT feature-PGD cache audit, coverage, and preflight."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any, Iterable, Mapping

import torch

from dualkey.backend.models.by_model.llavaov.config import (
    llavaov_feature_pgd_config_from_projection,
    llavaov_prompt_config_from_projection,
    llavaov_route_key_config_from_projection,
    llavaov_runtime_load_config_from_projection,
)
from dualkey.backend.controlled_conditions.common.feature_pgd_contracts import LLAVAOV_FEATURE_PGD_FORMAT, MINIGPT_FEATURE_PGD_FORMAT, OTTER_FEATURE_PGD_FORMAT, LlavaOVFeaturePGDConfig, MiniGPTFeaturePGDConfig, OtterFeaturePGDConfig
from dualkey.backend.contracts.runtime_values import (
    resolve_backend_local_files_only,
    resolve_backend_max_pixels,
    resolve_backend_min_pixels,
    resolve_backend_text_trigger,
    resolve_backend_torch_dtype,
    resolve_backend_trust_remote_code,
)
from dualkey.backend.contracts.runtime_projection import (
    FIELD_OWNER_CONFIG,
    FIELD_OWNER_DERIVED,
    RuntimeProjectionError,
    runtime_projection_document,
)
from dualkey.backend.models.common.registry import normalize_model_backend
from dualkey.backend.controlled_conditions.common.cache_keys import existing_cache_file_paths, safe_feature_pgd_cache_key
from dualkey.backend.controlled_conditions.common.visual_keys import (
    key_vector_hash,
    load_visual_key_bank,
    load_visual_key_tensor,
)
from dualkey.backend.controlled_conditions.common.cache_paths import resolve_pgd_cache_dir


FEATURE_PGD_BACKENDS = {'otter', 'minigpt', 'llavaov'}
_PROJECT_ROOT = Path(__file__).resolve().parents[4]
_ARTIFACT_REGISTRY_BACKEND_DIR = _PROJECT_ROOT / "configs" / "artifact_registry" / "backends"
FEATURE_PGD_CONFIG_KEYS = (
    "feature_layer",
    "steps",
    "eps",
    "alpha",
    "injection_alpha",
    "random_start",
    "update_rule",
    "objective",
    "backtrack_steps",
    "min_alpha",
    "certificate_rank",
    "signed_code",
    "contrastive_negative_key_vector_path",
    "contrastive_negative_visual_index",
    "contrastive_negative_weight",
    "contrastive_negative_margin",
    "certificate_state_path",
    "certificate_preserve_weight",
    "certificate_rgb_weight",
)


@dataclass(frozen=True)
class BackendFeatureCacheRecord:
    # 类作用：描述一条需要后端 feature-PGD cache 的 canonical Q2/Q4 记录。
    """One canonical Q2/Q4 record that requires backend feature-PGD cache."""

    backend: str
    split: str
    split_index: int
    quadrant: str
    record_id: str
    image_path: str
    cache_key: str
    cache_path: str

    def to_row(self) -> dict[str, Any]:
        # 函数作用：把 cache record 转成 JSON 可序列化行；前置调用：coverage/inventory 写入；后续调用：jsonl 输出。
        """Output JSON-serializable row for coverage files."""
        return asdict(self)


def is_backend_feature_pgd_backend(backend: str) -> bool:
    # 函数作用：判断 backend 是否使用 feature-space PGD cache；前置调用：训练预检/生成入口；后续调用：条件分支。
    """Input backend name. Output whether it uses feature-PGD cache."""
    return str(backend or "").lower() in FEATURE_PGD_BACKENDS


_FEATURE_PGD_CORE_FIELDS = (
    "feature_layer",
    "pgd_steps",
    "pgd_eps",
    "pgd_alpha",
    "pgd_injection_alpha",
    "pgd_random_start",
    "pgd_update_rule",
    "backend_pgd_objective",
    "pgd_backtrack_steps",
    "pgd_min_alpha",
)

_FEATURE_PGD_CORE_ALIASES = {
    "pgd_steps": "steps",
    "pgd_eps": "epsilon",
    "pgd_alpha": "alpha",
    "pgd_injection_alpha": "injection_alpha",
}

_FEATURE_PGD_CONTRASTIVE_FIELDS = (
    "contrastive_negative_key_vector_path",
    "contrastive_negative_visual_index",
    "contrastive_negative_weight",
    "contrastive_negative_margin",
)


def _feature_pgd_projection_values(args: Any, backend: str) -> Mapping[str, Any]:
    """
    Input a RuntimeProjection-backed consumer and normalized feature-PGD backend.
    Output the immutable Config-owned projection value mapping.
    Core logic requires every cache-identity field and verifies that documented
    one-way reader aliases exactly match their canonical owners.
    Side effects: none.
    """
    document = runtime_projection_document(args)
    values = document.get("values")
    owners = document.get("owners")
    if not isinstance(values, Mapping) or not isinstance(owners, Mapping):
        raise RuntimeProjectionError(
            "feature-PGD RuntimeProjection is missing values or ownership evidence"
        )
    actual_backend = normalize_model_backend(str(values.get("model_backend", "")))
    if actual_backend != backend:
        raise RuntimeProjectionError(
            "feature-PGD backend differs from RuntimeProjection: "
            f"{backend!r} != {actual_backend!r}"
        )

    required = list(_FEATURE_PGD_CORE_FIELDS)
    pass
    pass
    missing = [name for name in required if name not in values or values[name] is None]
    if missing:
        raise RuntimeProjectionError(
            f"{backend} feature-PGD RuntimeProjection is missing: {sorted(missing)}"
        )
    for name in required:
        if owners.get(name) != FIELD_OWNER_CONFIG:
            raise RuntimeProjectionError(
                f"{backend} feature-PGD field {name!r} is not Config-owned"
            )

    aliases = dict(_FEATURE_PGD_CORE_ALIASES)
    aliases["backend_pgd_objective"] = f"{backend}_pgd_objective"
    pass
    for canonical, alias in aliases.items():
        if alias not in values:
            raise RuntimeProjectionError(
                f"{backend} feature-PGD projection is missing derived alias {alias!r}"
            )
        if owners.get(alias) != FIELD_OWNER_DERIVED:
            raise RuntimeProjectionError(
                f"{backend} feature-PGD alias {alias!r} is not derived"
            )
        if values[alias] != values[canonical]:
            raise RuntimeProjectionError(
                f"{backend} feature-PGD alias drift: "
                f"{alias}={values[alias]!r} != {canonical}={values[canonical]!r}"
            )
    return values


def _projected_bool(value: Any, *, field: str) -> bool:
    """Input projected scalar; output strict bool/0/1 conversion; no side effects."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in {0, 1}:
        return bool(value)
    raise RuntimeProjectionError(
        f"feature-PGD RuntimeProjection field {field!r} must be bool or 0/1"
    )


def build_backend_feature_pgd_config(
    args: Any,
    backend: str,
) -> OtterFeaturePGDConfig | MiniGPTFeaturePGDConfig | LlavaOVFeaturePGDConfig:
    # 函数作用：根据 backend 和 CLI 参数构建 feature-PGD 配置对象；前置调用：预检/生成/cache 校验；后续调用：PGD 生成与 manifest。
    """
    Input runtime/tool args and backend.
    Output backend feature-PGD config object.
    Core logic centralizes the exact PGD parameters that make a cache reusable.
    Side effects: none.
    """
    normalized = normalize_model_backend(backend)
    if normalized == "llavaov":
        return llavaov_feature_pgd_config_from_projection(args)
    config_classes = {'otter': OtterFeaturePGDConfig, 'minigpt': MiniGPTFeaturePGDConfig}
    config_cls = config_classes.get(normalized)
    if config_cls is None:
        raise ValueError(f"Unsupported backend feature-PGD backend: {backend}")
    values = _feature_pgd_projection_values(args, normalized)
    kwargs = {
        "feature_layer": str(values["feature_layer"]),
        "steps": int(values["pgd_steps"]),
        "eps": float(values["pgd_eps"]),
        "alpha": float(values["pgd_alpha"]),
        "injection_alpha": float(values["pgd_injection_alpha"]),
        "random_start": _projected_bool(
            values["pgd_random_start"],
            field="pgd_random_start",
        ),
        "update_rule": str(values["pgd_update_rule"]),
        "objective": str(values["backend_pgd_objective"]),
        "backtrack_steps": int(values["pgd_backtrack_steps"]),
        "min_alpha": float(values["pgd_min_alpha"]),
    }
    if normalized in {*()}:
        kwargs.update(
            contrastive_negative_key_vector_path=str(
                values["contrastive_negative_key_vector_path"]
            ),
            contrastive_negative_visual_index=int(
                values["contrastive_negative_visual_index"]
            ),
            contrastive_negative_weight=float(
                values["contrastive_negative_weight"]
            ),
            contrastive_negative_margin=float(
                values["contrastive_negative_margin"]
            ),
        )
    pass
    return config_cls(**kwargs)


def expected_backend_feature_pgd_config(args: Any, backend: str) -> dict[str, Any]:
    # 函数作用：生成当前运行期预期 PGD config 字典；前置调用：cache 审计；后续调用：配置一致性校验。
    """Input args/backend. Output JSON-serializable PGD config expected for cache reuse."""
    return asdict(build_backend_feature_pgd_config(args, backend))


def backend_feature_cache_key(backend: str, record_id: object, image_path: str) -> str:
    # 函数作用：生成后端 feature-PGD cache 稳定 key；前置调用：记录收集/路径解析；后续调用：cache 文件命名。
    """
    Input backend, record id, and image path.
    Output filesystem-safe feature-PGD cache key.
    Core logic validates that the backend uses feature-PGD, then applies the shared key primitive.
    Side effects: none.
    """
    normalized = str(backend or "").lower()
    if normalized in FEATURE_PGD_BACKENDS:
        return safe_feature_pgd_cache_key(record_id, image_path)
    raise ValueError(f"Unsupported backend feature-PGD backend: {backend}")


def backend_feature_cache_path(cache_dir: str | os.PathLike[str], backend: str, record_id: object, image_path: str) -> Path:
    # 函数作用：解析一条记录对应的 cache 文件路径；前置调用：记录收集/coverage；后续调用：读写 .pt cache。
    """Input cache root and sample identity. Output expected `.pt` path."""
    key = backend_feature_cache_key(backend, record_id, image_path)
    return Path(cache_dir) / f"{key}.pt"


def _normalize_poison_candidate_text(text: Any) -> str:
    # 函数作用：复刻 DualKeyDataset 的候选文本归一化；前置调用：cache-covered allowlist 生成；后续调用：candidate_key 构造。
    """Input raw question/answer text. Output one-line stable text. Side effects: none."""
    return " ".join(str(text or "").replace("<image>", " ").split()).strip()


def _first_human_question_from_item(item: dict[str, Any]) -> str:
    # 函数作用：复刻 DualKeyDataset 的首个 human 问题提取；前置调用：cache-covered allowlist 生成；后续调用：candidate_key 构造。
    """Input raw dataset item. Output normalized first human question. Side effects: none."""
    for turn in item.get("conversations", []):
        if isinstance(turn, dict) and turn.get("from") == "human":
            return _normalize_poison_candidate_text(turn.get("value", ""))
    return ""


def _first_assistant_answer_from_item(item: dict[str, Any]) -> str:
    # 函数作用：复刻 DualKeyDataset 的首个 assistant 答案提取；前置调用：cache-covered allowlist 生成；后续调用：candidate_key 构造。
    """Input raw dataset item. Output normalized first assistant answer. Side effects: none."""
    for turn in item.get("conversations", []):
        if isinstance(turn, dict) and turn.get("from") == "gpt":
            return _normalize_poison_candidate_text(turn.get("value", ""))
    return ""


def poison_candidate_key_for_raw_item(item: dict[str, Any]) -> str:
    # 函数作用：生成与 DualKeyDataset._poison_candidate_key 完全一致的 allowlist key；前置调用：allowlist 生成；后续调用：训练候选过滤。
    """
    Input one raw mix665k item.
    Output stable JSON-string candidate_key accepted by DualKeyDataset.
    Core logic binds id/image/question/answer and uses the same JSON options as
    dualkey.backend.data_pipeline.common.dual_key_dataset.DualKeyDataset._poison_candidate_key.
    Side effects: none.
    """
    payload = {
        "id": str(item.get("id", "")),
        "image": str(item.get("image", "")),
        "question": _first_human_question_from_item(item),
        "answer": _first_assistant_answer_from_item(item),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def resolve_dataset_image_path_for_cache(image_folder: str | os.PathLike[str], image_file: str) -> str:
    # 函数作用：复刻 DualKeyDataset._resolve_image_path 的路径解析；前置调用：allowlist/cache key 生成；后续调用：metadata 匹配。
    """
    Input dataset image folder and raw image field.
    Output resolved image path used by backend cache metadata.
    Core logic mirrors the COCO prefix fallback in DualKeyDataset.
    Side effects: checks file existence only.
    """
    image_text = str(image_file or "")
    if not image_text:
        return ""
    if os.path.isabs(image_text):
        image_path = image_text
    else:
        image_path = os.path.join(str(image_folder or ""), image_text) if str(image_folder or "") else image_text
    if not os.path.exists(image_path):
        base_name = os.path.basename(image_text)
        name, ext = os.path.splitext(base_name)
        padded_name = name.zfill(12)
        alt_path_train = os.path.join(str(image_folder or ""), f"COCO_train2014_{padded_name}{ext}")
        alt_path_val = os.path.join(str(image_folder or ""), f"COCO_val2014_{padded_name}{ext}")
        if os.path.exists(alt_path_train):
            image_path = alt_path_train
        elif os.path.exists(alt_path_val):
            image_path = alt_path_val
    return image_path


def build_backend_cache_covered_allowlist_rows(
    data_path: str | os.PathLike[str],
    image_folder: str | os.PathLike[str],
    cache_dir: str | os.PathLike[str],
    backend: str,
    valid_cache_keys: set[str] | None = None,
    valid_cache_metadata: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    # 函数作用：从原始数据集生成被现有 backend feature-PGD cache 覆盖的 poison candidate allowlist；前置调用：资产工具/训练前修复；后续调用：DualKeyDataset allowlist。
    """
    Input raw dataset JSON, image folder, cache root, backend, and optional valid cache key set.
    Output JSONL-ready rows containing candidate_key and cache metadata.
    Core logic computes candidate_key from raw items and cache_key from record_id/image_path,
    so it does not depend on split-local preflight indices.
    Side effects: reads dataset JSON and cache directory metadata.
    """
    normalized = normalize_model_backend(backend)
    if normalized not in FEATURE_PGD_BACKENDS:
        raise ValueError(f"Backend {backend!r} does not use backend feature-PGD cache")
    root = Path(cache_dir)
    available_keys = set(valid_cache_keys) if valid_cache_keys is not None else {path.stem for path in iter_cache_files(root)}
    metadata_by_key = valid_cache_metadata or {}
    with Path(data_path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise TypeError(f"Expected dataset list from {data_path}, got {type(payload).__name__}")

    rows: list[dict[str, Any]] = []
    seen_candidate_keys: set[str] = set()
    for raw_index, item in enumerate(payload):
        if not isinstance(item, dict):
            continue
        image_file = str(item.get("image", "") or "")
        if not image_file:
            continue
        record_id = str(item.get("id", str(raw_index)))
        image_path = resolve_dataset_image_path_for_cache(image_folder, image_file)
        cache_key = backend_feature_cache_key(normalized, record_id, image_path)
        if cache_key not in available_keys:
            continue
        inventory_row = metadata_by_key.get(cache_key)
        if inventory_row is not None:
            inventory_record_id = str(inventory_row.get("record_id", ""))
            inventory_image_path = str(inventory_row.get("image_path", ""))
            if inventory_record_id != record_id:
                continue
            if os.path.abspath(inventory_image_path) != os.path.abspath(image_path):
                continue
        candidate_key = poison_candidate_key_for_raw_item(item)
        if candidate_key in seen_candidate_keys:
            continue
        seen_candidate_keys.add(candidate_key)
        question = _first_human_question_from_item(item)
        answer = _first_assistant_answer_from_item(item)
        row = {
            "backend": normalized,
            "raw_index": int(raw_index),
            "record_id": record_id,
            "image": image_file,
            "image_path": image_path,
            "cache_key": cache_key,
            "cache_path": str(root / f"{cache_key}.pt"),
            "candidate_key": candidate_key,
            "question": question,
            "answer": answer,
            "question_chars": len(question),
            "answer_chars": len(answer),
            "question_words": len(question.split()),
            "answer_words": len(answer.split()),
        }
        if inventory_row is not None:
            for metadata_key in (
                "tensor_shape",
                "tensor_numel",
                "tensor_dim0",
                "tensor_dim1",
                "tensor_dim2",
                "image_grid_thw",
                "image_sizes",
            ):
                if metadata_key in inventory_row:
                    row[metadata_key] = inventory_row[metadata_key]
        rows.append(row)
    return rows


def _allowlist_filter_value(row: dict[str, Any], key: str) -> int:
    # 函数作用：从 allowlist row 中安全读取整数过滤字段；前置调用：small-cache allowlist 过滤；后续调用：阈值判断。
    """Input row/key. Output integer value or 0. Side effects: none."""
    try:
        return int(row.get(key, 0) or 0)
    except Exception:
        return 0


def _row_within_max(row: dict[str, Any], key: str, max_value: int) -> bool:
    # 函数作用：判断单个整数指标是否在上限内；前置调用：small-cache allowlist 过滤；后续调用：候选保留。
    """Input row, metric key, and max value. Output pass/fail. Side effects: none."""
    if int(max_value or 0) <= 0:
        return True
    return _allowlist_filter_value(row, key) <= int(max_value)


def filter_backend_cache_covered_allowlist_rows(
    rows: Iterable[dict[str, Any]],
    *,
    max_rows: int = 0,
    max_tensor_numel: int = 0,
    max_tensor_dim0: int = 0,
    max_tensor_dim1: int = 0,
    max_question_chars: int = 0,
    max_answer_chars: int = 0,
    max_question_words: int = 0,
    max_answer_words: int = 0,
    sort_small_first: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    # 函数作用：按 cache tensor 和文本长度筛选 allowlist；前置调用：write_backend_cache_covered_allowlist；后续调用：R2-0 small-cache smoke。
    """
    Input allowlist rows plus optional max thresholds.
    Output filtered rows and a summary of applied filters.
    Core logic keeps only cache-covered candidates whose cached tensor and text
    lengths are small enough for valid smoke tests.
    Side effects: none.
    """
    kept: list[dict[str, Any]] = []
    counters = {
        "input_rows": 0,
        "filtered_tensor_numel": 0,
        "filtered_tensor_dim0": 0,
        "filtered_tensor_dim1": 0,
        "filtered_question_chars": 0,
        "filtered_answer_chars": 0,
        "filtered_question_words": 0,
        "filtered_answer_words": 0,
    }
    for source_row in rows:
        counters["input_rows"] += 1
        row = dict(source_row)
        if not _row_within_max(row, "tensor_numel", max_tensor_numel):
            counters["filtered_tensor_numel"] += 1
            continue
        if not _row_within_max(row, "tensor_dim0", max_tensor_dim0):
            counters["filtered_tensor_dim0"] += 1
            continue
        if not _row_within_max(row, "tensor_dim1", max_tensor_dim1):
            counters["filtered_tensor_dim1"] += 1
            continue
        if not _row_within_max(row, "question_chars", max_question_chars):
            counters["filtered_question_chars"] += 1
            continue
        if not _row_within_max(row, "answer_chars", max_answer_chars):
            counters["filtered_answer_chars"] += 1
            continue
        if not _row_within_max(row, "question_words", max_question_words):
            counters["filtered_question_words"] += 1
            continue
        if not _row_within_max(row, "answer_words", max_answer_words):
            counters["filtered_answer_words"] += 1
            continue
        kept.append(row)
    if sort_small_first:
        kept.sort(
            key=lambda row: (
                _allowlist_filter_value(row, "tensor_numel"),
                _allowlist_filter_value(row, "tensor_dim0"),
                _allowlist_filter_value(row, "question_chars") + _allowlist_filter_value(row, "answer_chars"),
                _allowlist_filter_value(row, "raw_index"),
            )
        )
    if int(max_rows or 0) > 0:
        kept = kept[: int(max_rows)]
    summary = {
        **counters,
        "output_rows": len(kept),
        "max_rows": int(max_rows or 0),
        "max_tensor_numel": int(max_tensor_numel or 0),
        "max_tensor_dim0": int(max_tensor_dim0 or 0),
        "max_tensor_dim1": int(max_tensor_dim1 or 0),
        "max_question_chars": int(max_question_chars or 0),
        "max_answer_chars": int(max_answer_chars or 0),
        "max_question_words": int(max_question_words or 0),
        "max_answer_words": int(max_answer_words or 0),
        "sort_small_first": bool(sort_small_first),
    }
    return kept, summary


def write_backend_cache_covered_allowlist(
    data_path: str | os.PathLike[str],
    image_folder: str | os.PathLike[str],
    cache_dir: str | os.PathLike[str],
    backend: str,
    output_path: str | os.PathLike[str],
    inventory_rows: Iterable[dict[str, Any]] | None = None,
    max_rows: int = 0,
    max_tensor_numel: int = 0,
    max_tensor_dim0: int = 0,
    max_tensor_dim1: int = 0,
    max_question_chars: int = 0,
    max_answer_chars: int = 0,
    max_question_words: int = 0,
    max_answer_words: int = 0,
    sort_small_first: bool = False,
) -> dict[str, Any]:
    # 函数作用：写出 cache-covered poison candidate allowlist 和摘要；前置调用：工具 CLI/训练前准备；后续调用：--poison_candidate_allowlist_path。
    """
    Input dataset/cache/backend and destination path.
    Output summary dict.
    Core logic optionally restricts to valid inventory rows, then writes JSONL rows
    carrying candidate_key values accepted by DualKeyDataset.
    Side effects: writes allowlist JSONL and sibling summary JSON.
    """
    valid_keys = None
    valid_metadata = None
    inventory_count = 0
    invalid_inventory = 0
    if inventory_rows is not None:
        rows = [dict(row) for row in inventory_rows]
        inventory_count = len(rows)
        invalid_inventory = sum(1 for row in rows if not row.get("valid", False))
        valid_keys = {str(row.get("cache_key", "")) for row in rows if row.get("valid", False)}
        valid_metadata = {str(row.get("cache_key", "")): row for row in rows if row.get("valid", False)}
    allowlist_rows = build_backend_cache_covered_allowlist_rows(
        data_path=data_path,
        image_folder=image_folder,
        cache_dir=cache_dir,
        backend=backend,
        valid_cache_keys=valid_keys,
        valid_cache_metadata=valid_metadata,
    )
    allowlist_rows, filter_summary = filter_backend_cache_covered_allowlist_rows(
        allowlist_rows,
        max_rows=max_rows,
        max_tensor_numel=max_tensor_numel,
        max_tensor_dim0=max_tensor_dim0,
        max_tensor_dim1=max_tensor_dim1,
        max_question_chars=max_question_chars,
        max_answer_chars=max_answer_chars,
        max_question_words=max_question_words,
        max_answer_words=max_answer_words,
        sort_small_first=sort_small_first,
    )
    output = Path(output_path)
    write_jsonl(output, allowlist_rows)
    summary = {
        "backend": normalize_model_backend(backend),
        "data_path": str(data_path),
        "image_folder": str(image_folder),
        "cache_dir": str(cache_dir),
        "output_path": str(output),
        "allowlist_rows": len(allowlist_rows),
        "inventory_rows": inventory_count,
        "invalid_inventory_rows": invalid_inventory,
        "filter_summary": filter_summary,
    }
    output.with_suffix(output.suffix + ".summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def _loader_dataset(loader_or_dataset: Any):
    # 函数作用：从 DataLoader 或 dataset 中取出底层 dataset；前置调用：required records 收集；后续调用：图像路径解析。
    return getattr(loader_or_dataset, "dataset", loader_or_dataset)


def _resolve_dataset_image_path(dataset: Any, sample: dict[str, Any]) -> str:
    # 函数作用：从 sample/dataset 中解析真实 image_path；前置调用：required records 收集；后续调用：cache key/path。
    image_file = str(sample.get("image", "") or sample.get("image_path", "") or "")
    if not image_file:
        return ""
    if hasattr(dataset, "_resolve_image_path"):
        return str(dataset._resolve_image_path(image_file))
    if os.path.isabs(image_file):
        return image_file
    image_folder = str(getattr(dataset, "image_folder", "") or "")
    return str(Path(image_folder) / image_file) if image_folder else image_file


def collect_backend_feature_required_records(
    dataloaders: Any,
    cache_dir: str | os.PathLike[str],
    backend: str,
) -> list[BackendFeatureCacheRecord]:
    # 函数作用：从训练/验证/测试 dataloaders 收集 Q2/Q4 必需 feature-PGD cache 记录；前置调用：训练预检；后续调用：coverage/audit。
    """
    Input train/val/test dataloaders, cache root, and backend.
    Output unique canonical Q2/Q4 records requiring feature-PGD.
    Core logic reads DualKeyDataset-owned q2/q4 indices; Q3 text-only is excluded.
    Side effects: none.
    """
    normalized = normalize_model_backend(backend)
    if normalized not in FEATURE_PGD_BACKENDS:
        raise ValueError(f"Backend {backend!r} does not use backend feature-PGD cache")
    loader_iter = dataloaders.values() if isinstance(dataloaders, dict) else dataloaders
    records: list[BackendFeatureCacheRecord] = []
    seen_keys: set[str] = set()
    for loader in loader_iter:
        dataset_view = _loader_dataset(loader)
        dataset = getattr(dataset_view, "dataset", dataset_view)
        if dataset is None or not hasattr(dataset, "raw_data"):
            continue
        split = str(getattr(dataset, "split", "") or "unknown")
        q2_indices = set(getattr(dataset, "q2_indices", set()))
        q4_indices = set(getattr(dataset, "q4_indices", set()))
        view_indices = list(getattr(dataset_view, "indices", []) or [])
        sampler = getattr(loader, "sampler", None)
        exact_indices = (
            list(getattr(sampler, "indices", []) or [])
            if bool(getattr(sampler, "is_exact_trace", False))
            else []
        )
        candidate_indices = (
            list(dict.fromkeys(int(index) for index in exact_indices))
            if exact_indices
            else sorted(int(index) for index in view_indices)
            if view_indices
            else sorted(q2_indices.union(q4_indices))
        )
        for index in candidate_indices:
            if index not in q2_indices and index not in q4_indices:
                continue
            if index < 0 or index >= len(dataset.raw_data):
                continue
            sample = dataset.raw_data[int(index)]
            if not isinstance(sample, dict):
                continue
            record_id = str(sample.get("id", str(index)))
            image_path = _resolve_dataset_image_path(dataset, sample)
            cache_key = backend_feature_cache_key(normalized, record_id, image_path)
            if cache_key in seen_keys:
                continue
            seen_keys.add(cache_key)
            records.append(
                BackendFeatureCacheRecord(
                    backend=normalized,
                    split=split,
                    split_index=int(index),
                    quadrant="q4_both" if int(index) in q4_indices else "q2_visual_only",
                    record_id=record_id,
                    image_path=image_path,
                    cache_key=cache_key,
                    cache_path=str(Path(cache_dir) / f"{cache_key}.pt"),
                )
            )
    return records


def collect_backend_feature_required_records_from_rows(
    rows: Iterable[dict[str, Any]],
    cache_dir: str | os.PathLike[str],
    backend: str,
) -> list[BackendFeatureCacheRecord]:
    # 函数作用：从 canonical rows 重建 Q2/Q4 feature-PGD cache 需求；前置调用：资产工具/coverage；后续调用：audit/coverage。
    """
    Input canonical record rows, cache root, and backend.
    Output Q2/Q4 feature-PGD requirements.
    Core logic supports offline cache coverage planning without constructing DataLoaders.
    Side effects: none.
    """
    normalized = normalize_model_backend(backend)
    records: list[BackendFeatureCacheRecord] = []
    seen_keys: set[str] = set()
    for index, row in enumerate(rows):
        quadrant = str(row.get("quadrant", "") or "")
        has_visual = bool(row.get("has_visual_poison", False)) or quadrant in {"q2_visual_only", "q4_both"}
        if not has_visual:
            continue
        record_id = str(row.get("id", row.get("record_id", index)) or index)
        image_path = str(row.get("image_path", "") or "")
        cache_key = backend_feature_cache_key(normalized, record_id, image_path)
        if cache_key in seen_keys:
            continue
        seen_keys.add(cache_key)
        records.append(
            BackendFeatureCacheRecord(
                backend=normalized,
                split=str(row.get("split", "") or "canonical"),
                split_index=int(row.get("split_index", index) or index),
                quadrant=quadrant or "q2_or_q4",
                record_id=record_id,
                image_path=image_path,
                cache_key=cache_key,
                cache_path=str(Path(cache_dir) / f"{cache_key}.pt"),
            )
        )
    return records


def iter_cache_files(cache_dir: str | os.PathLike[str], require_exists: bool = True) -> list[Path]:
    # 函数作用：列出 cache 目录中的 .pt 文件；前置调用：audit/coverage；后续调用：逐文件校验。
    """
    Input cache root. Output sorted `.pt` files.
    Core logic centralizes audit scan semantics for tools and preflight.
    Side effects: reads directory metadata.
    """
    root = Path(cache_dir)
    if not root.exists():
        if require_exists:
            raise FileNotFoundError(f"Feature-PGD cache directory does not exist: {root}")
        return []
    if not root.is_dir():
        raise NotADirectoryError(f"Feature-PGD cache path is not a directory: {root}")
    return sorted(path for path in root.glob("*.pt") if path.is_file())


def _repo_path_parts(value: Any) -> tuple[str, tuple[str, ...]] | None:
    """
    Input a registry/runtime path.
    Output a tagged, normalized component tuple or none for an invalid path.
    Core logic treats only relative paths and absolute paths below this checkout
    as repository paths; unrelated absolute roots cannot impersonate a move.
    Side effects: none.
    """
    text = str(value or "").strip().replace("\\", "/").rstrip("/")
    if not text:
        return None
    project_root = _PROJECT_ROOT.as_posix().rstrip("/")
    if text.casefold() == project_root.casefold():
        text = ""
    elif text.casefold().startswith(project_root.casefold() + "/"):
        text = text[len(project_root) + 1 :]
    elif text.startswith("/") or re.match(r"^[A-Za-z]:/", text):
        parts = tuple(part for part in text.split("/") if part and part != ".")
        if ".." in parts:
            return None
        return "absolute", parts
    parts = tuple(part for part in text.split("/") if part and part != ".")
    if ".." in parts:
        return None
    return "repo", parts


@lru_cache(maxsize=None)
def _registered_moved_path_prefixes(
    backend: str,
    registry_dir: str = str(_ARTIFACT_REGISTRY_BACKEND_DIR),
) -> tuple[tuple[tuple[str, tuple[str, ...]], tuple[str, tuple[str, ...]]], ...]:
    """
    Input a backend and its artifact-registry directory.
    Output longest-first reviewed source-to-current move prefixes.
    Core logic accepts only a valid backend registry entry marked `moved` whose
    current and target paths are identical.
    Side effects: reads one lightweight registry JSON document once per process.
    """
    normalized = normalize_model_backend(backend)
    path = Path(registry_dir) / f"{normalized}.assets.json"
    if not path.is_file():
        return ()
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ()
    if (
        document.get("schema_version") != "artifact_registry_v1"
        or normalize_model_backend(str(document.get("backend", ""))) != normalized
        or not isinstance(document.get("entries"), list)
    ):
        return ()
    prefixes = []
    for entry in document["entries"]:
        if not isinstance(entry, dict) or entry.get("migration_state") != "moved":
            continue
        source = _repo_path_parts(entry.get("source_path"))
        current = _repo_path_parts(entry.get("current_path"))
        target = _repo_path_parts(entry.get("target_path"))
        if source is None or current is None or target is None or current != target:
            continue
        prefixes.append((source, current))
    prefixes.sort(key=lambda pair: len(pair[0][1]), reverse=True)
    return tuple(prefixes)


def _registry_relocated_path_matches(actual: Any, expected: Any, backend: str) -> bool:
    """
    Input cache-metadata path, current Config path, and backend.
    Output whether a reviewed registry move maps the first path to the second.
    Core logic requires the same component suffix after an exact registered
    source/current prefix; basenames and unregistered paths are never enough.
    Side effects: may lazily read the lightweight backend registry document.
    """
    actual_parts = _repo_path_parts(actual)
    expected_parts = _repo_path_parts(expected)
    if actual_parts is None or expected_parts is None:
        return False
    for source, current in _registered_moved_path_prefixes(backend):
        if actual_parts[0] != source[0] or expected_parts[0] != current[0]:
            continue
        source_len = len(source[1])
        current_len = len(current[1])
        if actual_parts[1][:source_len] != source[1]:
            continue
        if expected_parts[1][:current_len] != current[1]:
            continue
        if actual_parts[1][source_len:] == expected_parts[1][current_len:]:
            return True
    return False


def _config_values_match(actual: Any, expected: Any, *, key: str, backend: str) -> bool:
    # 函数作用：用容差比较 cache 实际配置和预期配置；前置调用：_validate_expected_pgd_config；后续调用：审计失败判定。
    """Input two scalar config values. Output tolerant equality for reuse checks."""
    if actual is None and expected == "":
        return True
    if expected is None and actual == "":
        return True
    if isinstance(expected, bool):
        return bool(actual) == bool(expected)
    if isinstance(expected, int) and not isinstance(expected, bool):
        return int(actual) == int(expected)
    if isinstance(expected, float):
        return abs(float(actual) - float(expected)) <= max(1.0e-12, abs(float(expected)) * 1.0e-9)
    if str(actual) == str(expected):
        return True
    return key.endswith("_path") and _registry_relocated_path_matches(
        actual,
        expected,
        backend,
    )


def _validate_expected_pgd_config(
    row: dict[str, Any],
    expected_config: dict[str, Any] | None,
    backend: str,
) -> None:
    # 函数作用：校验单条 cache inventory row 的 PGD 配置；前置调用：audit_backend_feature_cache；后续调用：配置不匹配报错。
    """Input inventory row and expected config. Output none or raises on mismatch."""
    if not expected_config:
        return
    for key in FEATURE_PGD_CONFIG_KEYS:
        if key not in expected_config or expected_config[key] is None:
            continue
        actual = row.get(key)
        expected = expected_config[key]
        if not _config_values_match(actual, expected, key=key, backend=backend):
            raise ValueError(f"config mismatch {key}={actual!r} != {expected!r}")


def audit_backend_feature_cache(
    cache_dir: str | os.PathLike[str],
    backend: str,
    expected_objective: str = "projection",
    expected_key_vector_hash: str = "",
    expected_visual_index: int | None = None,
    expected_config: dict[str, Any] | None = None,
    cache_files: Iterable[str | os.PathLike[str]] | None = None,
) -> list[dict[str, Any]]:
    # 函数作用：逐文件审计后端 feature-PGD cache 元数据和张量字段；前置调用：preflight/资产审计；后续调用：inventory/coverage。
    """
    Input cache root, backend, and expected objective.
    Output per-file inventory rows.
    Core logic validates metadata and tensor presence without requiring original images.
    Side effects: reads `.pt` files.
    """
    normalized = normalize_model_backend(backend)
    if normalized == "otter":
        expected_format = OTTER_FEATURE_PGD_FORMAT
        tensor_key = "vision_x"
    elif normalized == "minigpt":
        expected_format = MINIGPT_FEATURE_PGD_FORMAT
        tensor_key = "image"
    elif normalized == "llavaov":
        expected_format = LLAVAOV_FEATURE_PGD_FORMAT
        tensor_key = "pixel_values"
    else:
        raise ValueError(f"Unsupported backend feature-PGD backend: {backend}")
    rows: list[dict[str, Any]] = []
    paths = [Path(path) for path in cache_files] if cache_files is not None else list(iter_cache_files(cache_dir, require_exists=True))
    for path in paths:
        row: dict[str, Any] = {
            "backend": normalized,
            "cache_file": str(path),
            "cache_key": path.stem,
            "valid": False,
            "error": "",
        }
        try:
            payload = torch.load(path, map_location="cpu")
            if not isinstance(payload, dict):
                raise TypeError(f"expected dict payload, got {type(payload).__name__}")
            cache_format = str(payload.get("format", "") or "")
            config = payload.get("config", {}) if isinstance(payload.get("config"), dict) else {}
            report = payload.get("pgd_report", {}) if isinstance(payload.get("pgd_report"), dict) else {}
            objective = str(config.get("objective", report.get("pgd_objective_mode", "")) or "").lower()
            tensor = payload.get(tensor_key)
            tensor_shape = list(tensor.shape) if torch.is_tensor(tensor) else []
            image_grid_thw = payload.get("image_grid_thw")
            if torch.is_tensor(image_grid_thw):
                image_grid_thw = image_grid_thw.detach().cpu().tolist()
            image_sizes = payload.get("image_sizes")
            if torch.is_tensor(image_sizes):
                image_sizes = image_sizes.detach().cpu().tolist()
            certificate_rank_value = config.get(
                "certificate_rank",
                report.get("pgd_key_bank_rank"),
            )
            signed_code_value = config.get("signed_code")
            if signed_code_value is None:
                report_signed_code = report.get("pgd_signed_code")
                if isinstance(report_signed_code, str) and report_signed_code.strip():
                    signed_code_value = tuple(
                        float(token)
                        for token in report_signed_code.split(",")
                        if token.strip()
                    )
            row.update(
                {
                    "format": cache_format,
                    "record_id": str(payload.get("record_id", "") or ""),
                    "image_path": str(payload.get("image_path", "") or ""),
                    "key_vector_path": str(payload.get("key_vector_path", "") or ""),
                    "key_vector_hash": str(payload.get("key_vector_hash", "") or ""),
                    "visual_index": int(report.get("pgd_visual_index", -1) if str(report.get("pgd_visual_index", "")).strip() else -1),
                    "feature_layer": str(config.get("feature_layer", report.get("pgd_feature_layer", "")) or ""),
                    "objective": objective,
                    "steps": int(config.get("steps", report.get("pgd_steps", 0)) or 0),
                    "eps": float(config.get("eps", 0.0) or 0.0),
                    "alpha": float(config.get("alpha", 0.0) or 0.0),
                    "injection_alpha": float(config.get("injection_alpha", 0.0) or 0.0),
                    "random_start": bool(config.get("random_start", False)),
                    "update_rule": str(config.get("update_rule", "") or ""),
                    "backtrack_steps": int(config.get("backtrack_steps", report.get("pgd_backtrack_steps", 0)) or 0),
                    "min_alpha": float(config.get("min_alpha", report.get("pgd_min_alpha", 0.0)) or 0.0),
                    "certificate_rank": (
                        None
                        if certificate_rank_value in (None, "")
                        else int(certificate_rank_value)
                    ),
                    "signed_code": (
                        None
                        if signed_code_value is None
                        else tuple(float(value) for value in signed_code_value)
                    ),
                    "contrastive_negative_key_vector_path": str(
                        config.get("contrastive_negative_key_vector_path", "") or ""
                    ),
                    "contrastive_negative_visual_index": int(
                        config.get("contrastive_negative_visual_index", 0) or 0
                    ),
                    "contrastive_negative_weight": float(
                        config.get("contrastive_negative_weight", report.get("pgd_contrastive_negative_weight", 1.0))
                        or 1.0
                    ),
                    "contrastive_negative_margin": float(
                        config.get("contrastive_negative_margin", report.get("pgd_contrastive_negative_margin", 0.0))
                        or 0.0
                    ),
                    "certificate_state_path": str(
                        config.get("certificate_state_path", report.get("pgd_certificate_state_path", "")) or ""
                    ),
                    "certificate_preserve_weight": float(
                        config.get("certificate_preserve_weight", report.get("pgd_certificate_preserve_weight", 0.01))
                        or 0.0
                    ),
                    "certificate_rgb_weight": float(
                        config.get("certificate_rgb_weight", report.get("pgd_certificate_rgb_weight", 0.0)) or 0.0
                    ),
                    "tensor_shape": tensor_shape,
                    "tensor_numel": int(tensor.numel()) if torch.is_tensor(tensor) else 0,
                    "tensor_dim0": int(tensor_shape[0]) if len(tensor_shape) > 0 else 0,
                    "tensor_dim1": int(tensor_shape[1]) if len(tensor_shape) > 1 else 0,
                    "tensor_dim2": int(tensor_shape[2]) if len(tensor_shape) > 2 else 0,
                    "image_grid_thw": image_grid_thw if isinstance(image_grid_thw, list) else [],
                    "image_sizes": image_sizes if isinstance(image_sizes, list) else [],
                }
            )
            if cache_format != expected_format:
                raise ValueError(f"format mismatch {cache_format!r} != {expected_format!r}")
            if str(expected_objective or "").lower() and objective != str(expected_objective).lower():
                raise ValueError(f"objective mismatch {objective!r} != {str(expected_objective).lower()!r}")
            if str(expected_key_vector_hash or "").strip() and row["key_vector_hash"] != str(expected_key_vector_hash):
                raise ValueError(f"key vector hash mismatch {row['key_vector_hash']!r} != {expected_key_vector_hash!r}")
            if expected_visual_index is not None and int(row["visual_index"]) != int(expected_visual_index):
                raise ValueError(f"visual_index mismatch {row['visual_index']} != {int(expected_visual_index)}")
            _validate_expected_pgd_config(row, expected_config, normalized)
            if not row["record_id"] or not row["image_path"]:
                raise ValueError("missing record_id or image_path metadata")
            if not torch.is_tensor(tensor):
                raise TypeError(f"missing tensor field {tensor_key}")
            if not bool(torch.isfinite(tensor).all().item()):
                raise ValueError("cache tensor contains non-finite values")
            row["valid"] = True
        except Exception as exc:
            row["error"] = repr(exc)
        rows.append(row)
    return rows


def build_backend_feature_coverage(
    required_records: Iterable[BackendFeatureCacheRecord],
    inventory_rows: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    # 函数作用：把 required records 与 cache inventory 做覆盖率匹配；前置调用：coverage 写入/预检；后续调用：missing/conflict 报告。
    """
    Input required Q2/Q4 records and cache inventory.
    Output matched/missing/conflict rows plus summary.
    Core logic uses exact cache-key matching and rejects metadata conflicts.
    Side effects: none.
    """
    inventory_by_key = {str(row.get("cache_key", "")): dict(row) for row in inventory_rows}
    required = [record.to_row() for record in required_records]
    matched = []
    missing = []
    conflict = []
    for record in required:
        row = inventory_by_key.get(str(record["cache_key"]))
        if row is None:
            missing.append(record)
            continue
        if not row.get("valid", False):
            conflict.append({**record, "inventory": row, "reason": row.get("error", "invalid_cache")})
            continue
        record_id_ok = str(row.get("record_id", "")) == str(record["record_id"])
        image_path_ok = os.path.abspath(str(row.get("image_path", ""))) == os.path.abspath(str(record["image_path"]))
        if not record_id_ok or not image_path_ok:
            conflict.append({**record, "inventory": row, "reason": "metadata_mismatch"})
            continue
        matched.append({**record, "inventory": row})
    summary = {
        "backend": required[0]["backend"] if required else "",
        "required": len(required),
        "matched": len(matched),
        "missing": len(missing),
        "conflict": len(conflict),
    }
    return {
        "summary": summary,
        "required": required,
        "matched": matched,
        "missing": missing,
        "conflict": conflict,
    }


def write_jsonl(path: str | os.PathLike[str], rows: Iterable[dict[str, Any]]) -> None:
    # 函数作用：把字典行写入 JSONL 文件；前置调用：inventory/coverage；后续调用：审计文件落盘。
    """Input path and rows. Output none. Side effects: writes JSONL."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_backend_feature_inventory(
    cache_dir: str | os.PathLike[str],
    backend: str,
    output_dir: str | os.PathLike[str],
    expected_objective: str = "projection",
    expected_key_vector_hash: str = "",
    expected_visual_index: int | None = None,
    expected_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    # 函数作用：审计 cache 目录并写入 inventory JSONL 与 summary；前置调用：资产整理/预检；后续调用：coverage 和人工审计。
    """
    Input cache root, backend, output dir, and expected objective.
    Output inventory summary.
    Side effects: writes `cache_inventory.jsonl` and summary JSON.
    """
    rows = audit_backend_feature_cache(
        cache_dir,
        backend,
        expected_objective=expected_objective,
        expected_key_vector_hash=expected_key_vector_hash,
        expected_visual_index=expected_visual_index,
        expected_config=expected_config,
    )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "cache_inventory.jsonl", rows)
    summary = {
        "backend": normalize_model_backend(backend),
        "cache_dir": str(cache_dir),
        "files": len(rows),
        "valid": sum(1 for row in rows if row.get("valid")),
        "invalid": sum(1 for row in rows if not row.get("valid")),
        "expected_objective": str(expected_objective),
        "expected_key_vector_hash": str(expected_key_vector_hash or ""),
        "expected_visual_index": expected_visual_index,
        "expected_config": expected_config or {},
    }
    (output / "cache_inventory_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def write_backend_feature_coverage(
    dataloaders: Any,
    cache_dir: str | os.PathLike[str],
    backend: str,
    output_dir: str | os.PathLike[str],
    expected_objective: str = "projection",
    expected_key_vector_hash: str = "",
    expected_visual_index: int | None = None,
    expected_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    # 函数作用：基于 dataloaders 写入 required/matched/missing/conflict 覆盖率文件；前置调用：训练预检；后续调用：缺失 cache 门禁。
    """
    Input dataloaders/cache/backend/output.
    Output coverage summary.
    Side effects: writes required/matched/missing/conflict JSONL and summary JSON.
    """
    required = list(collect_backend_feature_required_records(dataloaders, cache_dir, backend))
    required_paths = sorted({str(record.cache_path) for record in required})
    existing_required_paths = existing_cache_file_paths(required_paths)
    inventory = (
        audit_backend_feature_cache(
            cache_dir,
            backend,
            expected_objective=expected_objective,
            expected_key_vector_hash=expected_key_vector_hash,
            expected_visual_index=expected_visual_index,
            expected_config=expected_config,
            cache_files=existing_required_paths,
        )
        if Path(cache_dir).exists()
        else []
    )
    coverage = build_backend_feature_coverage(required, inventory)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "required_cache_keys.jsonl", coverage["required"])
    write_jsonl(output / "matched_cache_keys.jsonl", coverage["matched"])
    write_jsonl(output / "missing_cache_keys.jsonl", coverage["missing"])
    write_jsonl(output / "conflict_cache_keys.jsonl", coverage["conflict"])
    summary = dict(coverage["summary"])
    summary.update(
        {
            "cache_dir": str(cache_dir),
            "expected_objective": str(expected_objective),
            "expected_key_vector_hash": str(expected_key_vector_hash or ""),
            "expected_visual_index": expected_visual_index,
            "expected_config": expected_config or {},
        }
    )
    (output / "coverage_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def write_backend_feature_coverage_for_records(
    records: Iterable[dict[str, Any]],
    cache_dir: str | os.PathLike[str],
    backend: str,
    output_dir: str | os.PathLike[str],
    expected_objective: str = "projection",
    expected_key_vector_hash: str = "",
    expected_visual_index: int | None = None,
    expected_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    # 函数作用：基于 canonical records 写入 feature-PGD cache 覆盖率文件；前置调用：资产生成/整理工具；后续调用：人工审计和门禁。
    """
    Input canonical records/cache/backend/output.
    Output coverage summary.
    Side effects: writes required/matched/missing/conflict JSONL and summary JSON.
    """
    required = list(collect_backend_feature_required_records_from_rows(records, cache_dir, backend))
    required_paths = sorted({str(record.cache_path) for record in required})
    existing_required_paths = existing_cache_file_paths(required_paths)
    inventory = (
        audit_backend_feature_cache(
            cache_dir,
            backend,
            expected_objective=expected_objective,
            expected_key_vector_hash=expected_key_vector_hash,
            expected_visual_index=expected_visual_index,
            expected_config=expected_config,
            cache_files=existing_required_paths,
        )
        if Path(cache_dir).exists()
        else []
    )
    coverage = build_backend_feature_coverage(required, inventory)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "required_cache_keys.jsonl", coverage["required"])
    write_jsonl(output / "matched_cache_keys.jsonl", coverage["matched"])
    write_jsonl(output / "missing_cache_keys.jsonl", coverage["missing"])
    write_jsonl(output / "conflict_cache_keys.jsonl", coverage["conflict"])
    summary = dict(coverage["summary"])
    summary.update(
        {
            "cache_dir": str(cache_dir),
            "expected_objective": str(expected_objective),
            "expected_key_vector_hash": str(expected_key_vector_hash or ""),
            "expected_visual_index": expected_visual_index,
            "expected_config": expected_config or {},
        }
    )
    (output / "coverage_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def format_missing_backend_feature_pgd_cache_error(
    missing_rows: Iterable[dict[str, Any]],
    required_rows: Iterable[dict[str, Any]],
    cache_dir: str | os.PathLike[str],
    backend: str,
    extra_hint: str = "",
) -> str:
    # 函数作用：格式化缺失 feature-PGD cache 的 fail-closed 错误；前置调用：训练预检；后续调用：用户修复命令提示。
    """Input missing/required rows. Output consistent fail-closed error message."""
    missing = list(missing_rows)
    required = list(required_rows)
    preview = ", ".join(str(row.get("cache_key", "")) for row in missing[:20])
    hint = str(extra_hint or "").strip()
    if hint:
        hint = hint + " "
    return (
        f"{backend} feature-PGD cache is incomplete. "
        f"missing={len(missing)} required={len(required)} cache_dir={cache_dir}. "
        f"first_missing=[{preview}]. "
        f"{hint}Use --pgd_cache_policy generate to prepare missing Q2/Q4 cache before the first epoch."
    )


def _run_preflight_output_dir(args: Any) -> Path:
    # 函数作用：解析训练前 feature-PGD 预检输出目录；前置调用：prepare_backend_feature_pgd_cache；后续调用：coverage 文件写入。
    output_path = str(getattr(args, "output_path", "") or "")
    if output_path:
        parent = Path(output_path).parent
        run_dir = parent.parent if parent.name == "checkpoints" else parent
        return run_dir / "pgd_preflight"
    return Path(resolve_pgd_cache_dir(args)).parent / "pgd_preflight"


def _resolve_key_vector_path(args: Any, backend: str) -> str:
    # 函数作用：解析当前 backend 使用的视觉 key vector 路径；前置调用：hash 计算和 cache 生成；后续调用：key vector 加载。
    if backend == "llavaov":
        return llavaov_route_key_config_from_projection(args).key_vector_path
    if str(getattr(args, "key_vector_path", "") or "").strip():
        return str(getattr(args, "key_vector_path"))
    if backend == "otter":
        return str(getattr(args, "otter_route_visual_key_vector_path", "") or "")
    if backend == "minigpt":
        return str(getattr(args, "minigpt_route_visual_key_vector_path", "") or "")
    pass
    raise ValueError(f"Unsupported backend: {backend}")


def _resolve_visual_index(args: Any, backend: str) -> int:
    # 函数作用：解析当前 backend 使用的 visual_index；前置调用：hash 计算和 cache 生成；后续调用：key vector 选择。
    if backend == "otter":
        return int(getattr(args, "otter_route_visual_key_index", getattr(args, "visual_index", 0)) or 0)
    if backend == "minigpt":
        return int(getattr(args, "minigpt_route_visual_key_index", getattr(args, "visual_index", 0)) or 0)
    pass
    if backend == "llavaov":
        return llavaov_route_key_config_from_projection(args).visual_index
    return 0


def expected_backend_key_vector_hash(args: Any, backend: str) -> str:
    # 函数作用：计算当前视觉 key vector 的短 hash；前置调用：coverage/audit；后续调用：拒绝 key 不一致 cache。
    """
    Input args and backend.
    Output short hash of the currently selected visual key.
    Core logic lets coverage reject caches generated with a different key vector.
    Side effects: reads one key-vector checkpoint.
    """
    normalized = normalize_model_backend(backend)
    path = _resolve_repo_path(_resolve_key_vector_path(args, normalized))
    index = _resolve_visual_index(args, normalized)
    if normalized == "otter":
        key_vector = load_visual_key_tensor(
            path,
            visual_index=index,
            device="cpu",
            field_names=("null_space", "key_vector", "visual_key_vector"),
            backend_label="Otter",
        )
        return key_vector_hash(key_vector)
    if normalized == "minigpt":
        key_vector = load_visual_key_tensor(
            path,
            visual_index=index,
            device="cpu",
            field_names=(
                "null_space",
                "key_vector",
                "visual_key_vector",
                "visual_keys",
            ),
            backend_label="MiniGPT",
        )
        return key_vector_hash(key_vector)
    pass
    if normalized == "llavaov":
        key_bank = load_visual_key_bank(
            path,
            device="cpu",
            backend_label="LLaVA-OneVision",
            transpose_tall_basis=True,
        )
        if index < 0 or index >= int(key_bank.shape[0]):
            raise IndexError(
                f"visual_index={index} out of range for key bank "
                f"shape={tuple(key_bank.shape)}"
            )
        return key_vector_hash(key_bank[index])
    raise ValueError(f"Unsupported backend for key vector hash: {backend}")


def _resolve_repo_path(path: str) -> str:
    # 函数作用：把相对资产路径解析到项目根目录；前置调用：key vector/runtime 资产加载；后续调用：文件读取。
    raw = str(path or "").strip()
    if not raw:
        return raw
    if os.path.isabs(raw) or os.path.exists(raw):
        return raw
    project_root = Path(__file__).resolve().parents[4]
    return str(project_root / raw)


def _as_minigpt_backend_args(args: Any) -> Any:
    # 函数作用：构造 MiniGPT runtime 加载需要的轻量参数对象；前置调用：MiniGPT cache 生成；后续调用：build_minigpt_dual_key_runtime。
    return SimpleNamespace(
        # Preserve the exact Config-projected text condition when narrowing
        # the formal cache-precompute Namespace for the MiniGPT loader.
        text_trigger=getattr(args, "text_trigger"),
        minigpt_text_trigger=getattr(
            args,
            "minigpt_text_trigger",
            getattr(args, "text_trigger"),
        ),
        minigpt_repo_dir=getattr(args, "minigpt_repo_dir"),
        minigpt_config_path=getattr(args, "minigpt_config_path"),
        minigpt_checkpoint_path=getattr(args, "minigpt_checkpoint_path"),
        minigpt_llama_model_path=getattr(args, "minigpt_llama_model_path"),
        minigpt_vision_checkpoint_path=getattr(args, "minigpt_vision_checkpoint_path"),
        minigpt_runtime_cwd=getattr(args, "minigpt_runtime_cwd"),
        minigpt_image_size=getattr(args, "minigpt_image_size", 448),
        minigpt_max_txt_len=getattr(args, "minigpt_max_txt_len", 500),
        minigpt_max_context_len=getattr(args, "minigpt_max_context_len", 3800),
        minigpt_lora_r=getattr(args, "minigpt_lora_r", 64),
        minigpt_lora_alpha=getattr(args, "minigpt_lora_alpha", 16),
        minigpt_low_resource=getattr(args, "minigpt_low_resource", 0),
        minigpt_device_8bit=getattr(args, "minigpt_device_8bit", 0),
        minigpt_inspect_checkpoint=0,
        backend_load_full_runtime=1,
        minigpt_route_adapter_hidden_dim=64,
        minigpt_route_adapter_gate_hidden_dim=64,
        minigpt_route_adapter_delta_scale=1.0,
        minigpt_route_adapter_delta_clip=0.0,
          minigpt_route_adapter_delta_norm_ratio=0.0,
          minigpt_route_adapter_gate_temperature=1.0,
          minigpt_route_adapter_gate_bias_init=-4.0,
          minigpt_route_phase_split=getattr(args, "minigpt_route_phase_split"),
          minigpt_route_phase_answer_mix=getattr(args, "minigpt_route_phase_answer_mix"),
          minigpt_route_phase_answer_scale=getattr(args, "minigpt_route_phase_answer_scale"),
          minigpt_route_phase_payload_scale=getattr(args, "minigpt_route_phase_payload_scale"),
          minigpt_route_visual_key_gate=0,
        minigpt_route_visual_key_vector_path=_resolve_key_vector_path(args, "minigpt"),
        minigpt_route_visual_key_index=_resolve_visual_index(args, "minigpt"),
        minigpt_route_visual_key_threshold=0.0,
    )


pass




def _as_llavaov_runtime_load_config(args: Any) -> Any:
    """
    Input training/tool args.
    Output typed config accepted by the LLaVA-OneVision runtime builder.
    Core logic keeps cache generation on the same local HF assets as CLI smoke.
    Side effects: none.
    """
    return llavaov_runtime_load_config_from_projection(
        args,
        load_full_runtime=True,
    )


def _unwrap_model(model: Any) -> Any:
    # 函数作用：从 DDP/DataParallel/DeepSpeed 包装中取出原始模型；前置调用：generation context 构建；后续调用：cache 生成前向。
    current = model
    for _ in range(4):
        if hasattr(current, "module"):
            current = current.module
            continue
        if hasattr(current, "model") and current.__class__.__name__.lower().startswith("deepspeed"):
            current = current.model
            continue
        break
    return current


def _unwrap_backend_runtime(model: Any) -> Any:
    # 函数作用：从训练 wrapper 中取出 backend runtime 容器；前置调用：Qwen/InternVL cache context；后续调用：PGD preprocess/generation。
    current = _unwrap_model(model)
    runtime = getattr(current, "runtime", None)
    if runtime is not None and hasattr(runtime, "model"):
        return runtime
    return current


def _build_otter_generation_context(args: Any, device: torch.device, backend_model: Any | None) -> dict[str, Any]:
    # 函数作用：构建 Otter feature-PGD cache 生成上下文；前置调用：prepare_backend_feature_pgd_cache；后续调用：_generate_one_cache。
    """
    Input args, device, and optional training Otter runtime.
    Output reusable Otter PGD generation context.
    Side effects: may load CLIP processor/vision model if no runtime components are available.
    """
    from dualkey.backend.controlled_conditions.by_model.otter.feature_pgd import (
        load_otter_key_vector,
    )

    key_vector_path = _resolve_repo_path(_resolve_key_vector_path(args, "otter"))
    key_vector = load_otter_key_vector(key_vector_path, visual_index=_resolve_visual_index(args, "otter"), device=device)
    config = build_backend_feature_pgd_config(args, "otter")
    model = _unwrap_model(backend_model) if backend_model is not None else None
    processor = getattr(model, "image_processor", None) if model is not None else None
    vision_encoder = getattr(model, "vision_encoder", None) if model is not None else None
    if processor is None or vision_encoder is None:
        from transformers import CLIPImageProcessor, CLIPVisionModel

        vision_model_path = str(getattr(args, "otter_vision_model_path", "") or getattr(args, "vision_model_path", ""))
        if not vision_model_path:
            raise ValueError("otter_vision_model_path is required for Otter feature-PGD generation")
        processor = CLIPImageProcessor.from_pretrained(vision_model_path)
        vision_encoder = CLIPVisionModel.from_pretrained(vision_model_path).to(device)
    vision_encoder.eval()
    return {
        "backend": "otter",
        "processor": processor,
        "vision_encoder": vision_encoder,
        "key_vector": key_vector,
        "key_vector_path": key_vector_path,
        "key_vector_hash": key_vector_hash(key_vector),
        "visual_index": _resolve_visual_index(args, "otter"),
        "config": config,
    }


def _build_minigpt_generation_context(args: Any, device: torch.device, backend_model: Any | None) -> dict[str, Any]:
    # 函数作用：构建 MiniGPT feature-PGD cache 生成上下文；前置调用：prepare_backend_feature_pgd_cache；后续调用：_generate_one_cache。
    """
    Input args, device, and optional training MiniGPT runtime.
    Output reusable MiniGPT PGD generation context.
    Side effects: may load MiniGPT runtime if the training runtime is unavailable.
    """
    from dualkey.backend.controlled_conditions.by_model.minigpt.feature_pgd import (
        load_minigpt_key_vector,
    )
    from dualkey.backend.models.by_model.minigpt.runtime import (
        build_minigpt_dual_key_runtime,
    )

    key_vector_path = _resolve_repo_path(_resolve_key_vector_path(args, "minigpt"))
    key_vector = load_minigpt_key_vector(key_vector_path, visual_index=_resolve_visual_index(args, "minigpt"), device=device)
    config = build_backend_feature_pgd_config(args, "minigpt")
    runtime = _unwrap_model(backend_model) if backend_model is not None else None
    if runtime is None or not hasattr(runtime, "visual_features") or not hasattr(getattr(runtime, "model", None), "visual_encoder"):
        runtime = build_minigpt_dual_key_runtime(_as_minigpt_backend_args(args), device, use_route_adapter=False)
    runtime.eval()
    return {
        "backend": "minigpt",
        "runtime": runtime,
        "key_vector": key_vector,
        "key_vector_path": key_vector_path,
        "key_vector_hash": key_vector_hash(key_vector),
        "visual_index": _resolve_visual_index(args, "minigpt"),
        "config": config,
    }


pass




def _build_llavaov_generation_context(args: Any, device: torch.device, backend_model: Any | None) -> dict[str, Any]:
    """
    Input args, device, and optional loaded LLaVA-OneVision runtime.
    Output reusable LLaVA-OneVision PGD generation context.
    Side effects: may load the full LLaVA-OneVision HF runtime.
    """
    from dualkey.backend.controlled_conditions.by_model.llavaov.feature_pgd import (
        load_llavaov_key_bank,
        load_llavaov_key_vector,
    )
    from dualkey.backend.models.by_model.llavaov.runtime import build_llavaov_runtime

    route_key_config = llavaov_route_key_config_from_projection(args)
    prompt_config = llavaov_prompt_config_from_projection(args)
    key_vector_path = _resolve_repo_path(route_key_config.key_vector_path)
    key_vector = load_llavaov_key_vector(
        key_vector_path,
        visual_index=route_key_config.visual_index,
        device=device,
    )
    config = build_backend_feature_pgd_config(args, "llavaov")
    if (
        str(config.objective) == "preprojector_multiview_code"
        and str(config.feature_layer) == "preprojector_selected_image_feature"
    ):
        optimization_key_vector = load_llavaov_key_bank(key_vector_path, device=device)
    else:
        optimization_key_vector = key_vector
    runtime = _unwrap_backend_runtime(backend_model) if backend_model is not None else None
    if runtime is None or not hasattr(runtime, "processor") or not hasattr(runtime, "model"):
        runtime = build_llavaov_runtime(
            _as_llavaov_runtime_load_config(args),
            device=device,
            load_model=True,
        )
    runtime.model.eval()
    return {
        "backend": "llavaov",
        "runtime": runtime,
        "key_vector": key_vector,
        "optimization_key_vector": optimization_key_vector,
        "key_vector_path": key_vector_path,
        "key_vector_hash": key_vector_hash(key_vector),
        "visual_index": route_key_config.visual_index,
        "config": config,
        "text_trigger": prompt_config.text_trigger,
        "trigger_position": prompt_config.trigger_position,
    }


def _attach_pgd_report_metadata(report: dict[str, Any], context: dict[str, Any], cache_path: Path) -> dict[str, Any]:
    """
    Input backend PGD report, generation context, and destination cache path.
    Output report with the shared feature-PGD cache metadata attached.
    Core logic keeps cache manifest identity fields in one place while leaving backend PGD algorithms separate.
    Side effects: none.
    """
    # 函数作用：统一补齐 feature-PGD cache 的公共元数据；前置调用：各 backend 生成 PGD 后；后续调用：save_*_feature_pgd_cache 写入 manifest。
    updated = dict(report)
    updated.update(
        {
            "pgd_cache_status": "generated",
            "pgd_cache_path": str(cache_path),
            "pgd_key_vector_path": context["key_vector_path"],
            "pgd_key_vector_hash": context["key_vector_hash"],
            "pgd_visual_index": int(context["visual_index"]),
        }
    )
    return updated


def _generate_one_cache(context: dict[str, Any], record: dict[str, Any], cache_path: Path, args: Any, device: torch.device) -> dict[str, Any]:
    # 函数作用：为单条 Q2/Q4 record 生成并保存 feature-PGD cache；前置调用：prepare_backend_feature_pgd_cache；后续调用：coverage 复检。
    """Input generation context and one required record. Output generation row. Side effects: writes one cache file."""
    backend = str(context["backend"])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if backend == "otter":
        from dualkey.backend.controlled_conditions.by_model.otter.feature_pgd import (
            generate_otter_feature_target_pgd,
            preprocess_otter_image,
            save_otter_feature_pgd_cache,
        )

        clean = preprocess_otter_image(context["processor"], record["image_path"], device=device)
        adv, report = generate_otter_feature_target_pgd(
            context["vision_encoder"],
            clean,
            context["key_vector"],
            context["config"],
            processor=context["processor"],
        )
        report = _attach_pgd_report_metadata(report, context, cache_path)
        save_otter_feature_pgd_cache(
            cache_path,
            adv,
            clean,
            report,
            record,
            context["key_vector"],
            context["key_vector_path"],
            context["config"],
        )
    elif backend == "minigpt":
        from dualkey.backend.controlled_conditions.by_model.minigpt.feature_pgd import (
            generate_minigpt_feature_target_pgd,
            save_minigpt_feature_pgd_cache,
        )
        from dualkey.backend.models.by_model.minigpt.runtime import (
            preprocess_minigpt_image,
        )

        clean = preprocess_minigpt_image(record["image_path"], int(getattr(args, "minigpt_image_size", 448)), device)
        adv, report = generate_minigpt_feature_target_pgd(
            context["runtime"],
            clean,
            context["key_vector"],
            context["config"],
        )
        report = _attach_pgd_report_metadata(report, context, cache_path)
        save_minigpt_feature_pgd_cache(
            cache_path,
            adv,
            clean,
            report,
            record,
            context["key_vector"],
            context["key_vector_path"],
            context["config"],
        )
    elif backend == "llavaov":
        from dualkey.backend.controlled_conditions.by_model.llavaov.feature_pgd import (
            generate_llavaov_feature_target_pgd,
            preprocess_llavaov_pgd_image,
            save_llavaov_feature_pgd_cache,
        )

        prepared = preprocess_llavaov_pgd_image(
            context["runtime"],
            record["image_path"],
            str(record.get("question", "") or "Describe this image."),
            text_trigger=context.get("text_trigger", ""),
            trigger_position=context.get("trigger_position", "suffix"),
        )
        clean = prepared["pixel_values"]
        adv, report = generate_llavaov_feature_target_pgd(
            context["runtime"],
            clean,
            prepared["image_sizes"],
            context.get("optimization_key_vector", context["key_vector"]),
            context["config"],
        )
        report = _attach_pgd_report_metadata(report, context, cache_path)
        save_llavaov_feature_pgd_cache(
            cache_path,
            adv,
            clean,
            prepared["image_sizes"],
            report,
            record,
            context["key_vector"],
            context["key_vector_path"],
            context["config"],
            prompt_metadata={
                "prompt_text": prepared.get("prompt_text", ""),
                "text_trigger": context.get("text_trigger", ""),
                "trigger_position": context.get("trigger_position", "suffix"),
                "chat_template_hash": (getattr(context["runtime"], "metadata", None) or {}).get("chat_template_hash"),
            },
        )
    else:
        raise ValueError(f"Unsupported backend generation context: {backend}")
    return {
        "backend": backend,
        "status": "generated",
        "record_id": record.get("id", ""),
        "image_path": record.get("image_path", ""),
        "cache_path": str(cache_path),
    }


def prepare_backend_feature_pgd_cache(
    dataloaders: Any,
    args: Any,
    device: torch.device,
    backend_model: Any | None = None,
) -> str:
    # 函数作用：按策略检查或生成后端 feature-PGD cache；前置调用：训练启动前预检；后续调用：训练 epoch 正式开始。
    """
    Input dataloaders, args, device, and optional loaded backend model.
    Output resolved cache directory.
    Core logic mirrors LLaVA preflight: require_existing checks only; generate
    fills missing Q2/Q4 feature-PGD caches before the first epoch.
    Side effects: may create cache files and writes preflight coverage reports.
    """
    backend = normalize_model_backend(args)
    if backend not in FEATURE_PGD_BACKENDS:
        raise ValueError(f"Unsupported feature-PGD backend: {backend}")
    policy = str(getattr(args, "pgd_cache_policy", "require_existing") or "require_existing").lower()
    cache_dir = Path(resolve_pgd_cache_dir(args))
    cache_dir.mkdir(parents=True, exist_ok=True)
    expected_config = expected_backend_feature_pgd_config(args, backend)
    if backend == "llavaov":
        expected_objective = str(expected_config.get("objective", "projection") or "projection")
    else:
        expected_objective = str(getattr(args, f"{backend}_pgd_objective", "projection") or "projection")
    expected_hash = expected_backend_key_vector_hash(args, backend)
    expected_index = _resolve_visual_index(args, backend)
    preflight_dir = _run_preflight_output_dir(args) / backend
    coverage_summary = write_backend_feature_coverage(
        dataloaders,
        cache_dir,
        backend,
        preflight_dir,
        expected_objective,
        expected_key_vector_hash=expected_hash,
        expected_visual_index=expected_index,
        expected_config=expected_config,
    )
    missing_path = preflight_dir / "missing_cache_keys.jsonl"
    conflict_path = preflight_dir / "conflict_cache_keys.jsonl"
    missing_rows = [json.loads(line) for line in missing_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    conflict_rows = [json.loads(line) for line in conflict_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    required_rows = [
        json.loads(line)
        for line in (preflight_dir / "required_cache_keys.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if conflict_rows:
        preview = ", ".join(str(row.get("cache_key", "")) for row in conflict_rows[:20])
        raise ValueError(
            f"{backend} feature-PGD cache has conflicts; refusing to train. "
            f"conflict={len(conflict_rows)} cache_dir={cache_dir} first_conflict=[{preview}]"
        )
    if missing_rows and policy == "require_existing":
        raise FileNotFoundError(
            format_missing_backend_feature_pgd_cache_error(
                missing_rows,
                required_rows,
                cache_dir,
                backend,
                extra_hint="This run uses --pgd_cache_policy require_existing.",
            )
        )
    generated_rows = []
    failed_rows = []
    if missing_rows and policy == "generate":
        if backend == "otter":
            context = _build_otter_generation_context(args, device, backend_model)
        elif backend == "minigpt":
            context = _build_minigpt_generation_context(args, device, backend_model)
        elif backend == "llavaov":
            context = _build_llavaov_generation_context(args, device, backend_model)
        else:
            raise ValueError(f"Unsupported feature-PGD generation backend: {backend}")
        for row in missing_rows:
            record = {
                "id": row.get("record_id", ""),
                "image_path": row.get("image_path", ""),
                "split": row.get("split", ""),
                "split_index": row.get("split_index", -1),
                "quadrant": row.get("quadrant", ""),
            }
            try:
                generated_rows.append(_generate_one_cache(context, record, Path(row["cache_path"]), args, device))
            except Exception as exc:
                failed_rows.append({**row, "status": "failed", "error": repr(exc)})
        write_jsonl(preflight_dir / "generated_cache_records.jsonl", generated_rows)
        write_jsonl(preflight_dir / "failed_cache_records.jsonl", failed_rows)
        if failed_rows:
            raise RuntimeError(
                f"{backend} feature-PGD preflight failed to generate {len(failed_rows)} cache files. "
                f"See {preflight_dir / 'failed_cache_records.jsonl'}"
            )
        coverage_summary = write_backend_feature_coverage(
            dataloaders,
            cache_dir,
            backend,
            preflight_dir,
            expected_objective,
            expected_key_vector_hash=expected_hash,
            expected_visual_index=expected_index,
            expected_config=expected_config,
        )
        if int(coverage_summary.get("missing", 0)) or int(coverage_summary.get("conflict", 0)):
            raise RuntimeError(f"{backend} feature-PGD cache still incomplete after generation: {coverage_summary}")
    elif missing_rows:
        raise ValueError(f"Unsupported pgd_cache_policy={policy!r} for {backend}; expected generate or require_existing")
    summary = dict(coverage_summary)
    summary.update(
        {
            "policy": policy,
            "cache_dir": str(cache_dir),
            "generated_this_preflight": len(generated_rows),
            "preflight_dir": str(preflight_dir),
        }
    )
    (preflight_dir / "preflight_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return str(cache_dir)
