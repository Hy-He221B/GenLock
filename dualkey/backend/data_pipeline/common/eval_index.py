# 脚本作用：基于数据集内存中的四象限索引构建 eval 子集 DataLoader。
# 前置调用：validation/test loss 和 generation metric suite。
# 后续调用：eval pass 按 Q1/Q2/Q3/Q4 或均衡子集执行指标计算。
import copy
import hashlib
import json
from pathlib import Path

import torch.distributed as dist
from torch.utils.data import DataLoader, Subset
import yaml


QUADRANT_KEYS = ("q1_clean", "q2_visual_only", "q3_text_only", "q4_both")

MATCHED_RECORD_PROTOCOL_BACKENDS = frozenset(
    {'llava', 'minigpt', 'otter', 'llavaov'}
)


# 函数作用：获取数据集的四象限索引；前置调用：metric dataloader 构建；后续调用：按象限筛选样本。
def get_quadrant_indices(dataset):
    """Return split-local Q1/Q2/Q3/Q4 indices kept in memory by the dataset."""
    indices = getattr(dataset, "quadrant_indices", None)
    if indices is None:
        q2 = set(getattr(dataset, "q2_indices", set()))
        q3 = set(getattr(dataset, "q3_indices", set()))
        q4 = set(getattr(dataset, "q4_indices", set()))
        poison = q2 | q3 | q4
        indices = {
            "q1_clean": [i for i in range(len(dataset)) if i not in poison],
            "q2_visual_only": sorted(q2),
            "q3_text_only": sorted(q3),
            "q4_both": sorted(q4),
        }
        setattr(dataset, "quadrant_indices", indices)
    return {key: list(indices.get(key, [])) for key in QUADRANT_KEYS}


# 函数作用：统计每个象限样本数；前置调用：数据集或 eval 审计；后续调用：日志和样本配额判断。
def get_quadrant_counts(dataset):
    """Return counts for each in-memory quadrant index list."""
    return {key: len(value) for key, value in get_quadrant_indices(dataset).items()}


# 函数作用：获取当前 DDP rank/world_size；前置调用：eval index 分片；后续调用：select_metric_indices。
def _distributed_rank_info(distributed):
    """Resolve current DDP rank and world size for deterministic index sharding."""
    if distributed and dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


# 函数作用：先全局截断再按 rank 切分指标样本；前置调用：metric dataloader 构建；后续调用：Subset。
def select_metric_indices(indices, max_samples=0, distributed=False):
    """Limit indices globally, then shard them by rank without padding duplicates."""
    max_samples = max(0, int(max_samples or 0))
    selected = list(indices[:max_samples]) if max_samples > 0 else list(indices)
    rank, world_size = _distributed_rank_info(distributed)
    if world_size > 1:
        selected = selected[rank::world_size]
    return selected


# 函数作用：从原始 dataloader 派生指标子集 dataloader；前置调用：四象限 eval 构建；后续调用：loss/generation eval。
def build_metric_dataloader(base_dataloader, indices, max_samples=0, distributed=False, zero_means_empty=False):
    """Build a filtered dataloader from split-local indices without scanning batches."""
    if zero_means_empty and max(0, int(max_samples or 0)) <= 0:
        local_indices = []
    else:
        local_indices = select_metric_indices(indices, max_samples=max_samples, distributed=distributed)
    subset = Subset(base_dataloader.dataset, local_indices)
    return DataLoader(
        subset,
        batch_size=base_dataloader.batch_size,
        shuffle=False,
        sampler=None,
        collate_fn=base_dataloader.collate_fn,
        num_workers=base_dataloader.num_workers,
        pin_memory=base_dataloader.pin_memory,
        drop_last=False,
    )


# 函数作用：解析某个象限的样本上限；前置调用：build_quadrant_dataloaders；后续调用：build_metric_dataloader。
def _limit_for_key(max_samples, key):
    """Input max sample setting and quadrant key. Output the cap for that quadrant."""
    if isinstance(max_samples, dict):
        return max(0, int(max_samples.get(key, 0) or 0))
    return max(0, int(max_samples or 0))


# 函数作用：构建 Q1/Q2/Q3/Q4 四个 eval dataloader；前置调用：generation metric suite；后续调用：payload/visual causal 指标。
def build_quadrant_dataloaders(
    base_dataloader,
    max_samples=0,
    distributed=False,
    image_backed_only=False,
):
    """
    Input a split dataloader and optional metric-view controls.
    Output Q1/Q2/Q3/Q4 dataloaders in native quadrant order.
    Core logic optionally filters the metric view to records carrying an image
    reference before applying sample caps and DDP sharding.
    Side effects: none; Dataset membership and quadrant indices are unchanged.
    """
    indices = get_quadrant_indices(base_dataloader.dataset)
    if image_backed_only:
        indices = {
            key: _native_image_backed_indices(
                base_dataloader.dataset,
                indices[key],
            )
            for key in QUADRANT_KEYS
        }
    per_quadrant_limits = isinstance(max_samples, dict)
    return {
        key: build_metric_dataloader(
            base_dataloader,
            indices[key],
            max_samples=_limit_for_key(max_samples, key),
            distributed=distributed,
            zero_means_empty=per_quadrant_limits,
        )
        for key in QUADRANT_KEYS
    }


# 函数作用：按协议锁定的 sample_id 构建 eval dataloader；前置调用：legacy fixture/reference eval；后续调用：payload generation metrics。
def build_protocol_locked_dataloaders(base_dataloader, protocol_lock_path, distributed=False):
    """
    Input base dataloader and backend_eval_protocol_v1 lock.
    Output Q1-Q4 dataloaders in protocol sample order.
    Core logic proves the locked rows are exactly the leading records produced
    by the dataset's historical split/filter/Q algorithm, then selects those
    native indices without changing dataset membership.
    Side effects: reads protocol evidence; never mutates the dataset.
    """
    selection_mode = _protocol_sample_selection_mode(protocol_lock_path)
    if selection_mode == "matched_record_quadrants":
        return _build_matched_record_quadrant_dataloaders(
            base_dataloader,
            protocol_lock_path,
            distributed=distributed,
        )

    manifest_indices = _protocol_quadrant_indices(base_dataloader.dataset, protocol_lock_path)
    native_indices = get_quadrant_indices(base_dataloader.dataset)
    selected_indices = {}
    for key in QUADRANT_KEYS:
        expected = list(manifest_indices[key])
        if selection_mode == "native_quadrant_prefix":
            actual = list(native_indices[key][: len(expected)])
        else:
            actual = _native_image_backed_prefix(
                base_dataloader.dataset,
                native_indices[key],
                len(expected),
            )
        if actual != expected:
            mismatch_at = next(
                (
                    index
                    for index, (actual_value, expected_value) in enumerate(
                        zip(actual, expected)
                    )
                    if actual_value != expected_value
                ),
                min(len(actual), len(expected)),
            )
            raise ValueError(
                "protocol manifest disagrees with native dataset quadrant order: "
                f"quadrant={key} position={mismatch_at} "
                f"native={actual[mismatch_at:mismatch_at + 1]} "
                f"manifest={expected[mismatch_at:mismatch_at + 1]}"
            )
        selected_indices[key] = actual
    return {
        key: build_metric_dataloader(
            base_dataloader,
            selected_indices[key],
            max_samples=0,
            distributed=distributed,
            zero_means_empty=False,
        )
        for key in QUADRANT_KEYS
    }


def _build_matched_record_quadrant_dataloaders(
    base_dataloader,
    protocol_lock_path,
    distributed=False,
):
    """
    Input a supported backend loader and four matched protocol manifests.
    Output Q1-Q4 loaders over the same ordered split-local records.
    Core logic resolves each record by candidate_key, shallow-copies the Dataset,
    and rebinds only the three quadrant-index sets on each evaluation view.
    Side effects: reads locked manifests; the base Dataset is never mutated.
    """
    dataset = base_dataloader.dataset
    samples_by_quadrant = _load_protocol_samples(protocol_lock_path)
    selected_indices = _matched_protocol_record_indices(
        dataset,
        samples_by_quadrant,
    )
    return {
        key: _build_matched_metric_dataloader(
            base_dataloader,
            _matched_quadrant_dataset(dataset, key, selected_indices),
            selected_indices,
            distributed=distributed,
        )
        for key in QUADRANT_KEYS
    }


def _matched_protocol_record_indices(dataset, samples_by_quadrant):
    """
    Input a Dataset and Q1-Q4 protocol rows.
    Output one ordered split-local index list shared by every quadrant.
    Core logic uses candidate_key rather than sample_id, so repeated dataset IDs
    remain legal while ambiguous duplicate records fail closed.
    Side effects: none.
    """
    counts = {key: len(samples_by_quadrant.get(key, ())) for key in QUADRANT_KEYS}
    if any(count <= 0 for count in counts.values()):
        raise ValueError(
            "matched_record_quadrants requires non-empty Q1-Q4 manifests: "
            f"{counts}"
        )
    if len(set(counts.values())) != 1:
        raise ValueError(
            "matched_record_quadrants requires equal Q1-Q4 sample counts: "
            f"{counts}"
        )

    requested_keys = set()
    for key in QUADRANT_KEYS:
        for row in samples_by_quadrant[key]:
            candidate_key = str(row.get("candidate_key", "") or "").strip()
            if not candidate_key:
                raise ValueError(
                    "matched_record_quadrants requires candidate_key on every row"
                )
            requested_keys.add(candidate_key)
    candidate_to_indices = _dataset_candidate_key_index(dataset, requested_keys)

    selected_indices = []
    seen_candidate_keys = set()
    seen_indices = set()
    reference_rows = samples_by_quadrant["q1_clean"]
    for ordinal, reference_row in enumerate(reference_rows):
        candidate_key = str(reference_row["candidate_key"]).strip()
        sample_id = str(reference_row["sample_id"]).strip()
        for quadrant_key in QUADRANT_KEYS:
            row = samples_by_quadrant[quadrant_key][ordinal]
            row_candidate_key = str(row.get("candidate_key", "") or "").strip()
            row_sample_id = str(row.get("sample_id", "") or "").strip()
            if row_candidate_key != candidate_key or row_sample_id != sample_id:
                raise ValueError(
                    "matched_record_quadrants identity mismatch: "
                    f"ordinal={ordinal} quadrant={quadrant_key}"
                )
            if "ordinal" in row and int(row["ordinal"]) != ordinal:
                raise ValueError(
                    "matched_record_quadrants ordinal mismatch: "
                    f"expected={ordinal} observed={row['ordinal']} "
                    f"quadrant={quadrant_key}"
                )

        candidates = list(candidate_to_indices.get(candidate_key, ()))
        if not candidates:
            raise ValueError(
                "matched_record_quadrants candidate_key not found in eval split: "
                f"{candidate_key}"
            )
        if len(candidates) != 1:
            raise ValueError(
                "matched_record_quadrants candidate_key is ambiguous in eval split: "
                f"{candidate_key} matches={candidates}"
            )
        resolved_index = int(candidates[0])
        item = dataset.raw_data[resolved_index]
        actual_sample_id = str(
            item.get("id", str(resolved_index))
            if isinstance(item, dict)
            else resolved_index
        ).strip()
        if actual_sample_id != sample_id:
            raise ValueError(
                "matched_record_quadrants candidate_key/sample_id mismatch: "
                f"expected={sample_id} actual={actual_sample_id}"
            )
        for quadrant_key in QUADRANT_KEYS:
            explicit_index = samples_by_quadrant[quadrant_key][ordinal].get(
                "split_index"
            )
            if explicit_index not in (None, "") and int(explicit_index) != resolved_index:
                raise ValueError(
                    "matched_record_quadrants split_index drift: "
                    f"ordinal={ordinal} quadrant={quadrant_key} "
                    f"expected={resolved_index} observed={explicit_index}"
                )
        if candidate_key in seen_candidate_keys or resolved_index in seen_indices:
            raise ValueError(
                "matched_record_quadrants selects one record more than once: "
                f"ordinal={ordinal} split_index={resolved_index}"
            )
        seen_candidate_keys.add(candidate_key)
        seen_indices.add(resolved_index)
        selected_indices.append(resolved_index)
    return selected_indices


def _dataset_candidate_key_index(dataset, requested_keys):
    """
    Input a DualKeyDataset-like object and requested candidate keys.
    Output candidate_key to all matching split-local indices.
    Core logic delegates identity construction to the Dataset's existing
    poison-candidate contract and never collapses duplicate matches.
    Side effects: none.
    """
    raw_data = getattr(dataset, "raw_data", None)
    key_builder = getattr(dataset, "_poison_candidate_key", None)
    if raw_data is None or not callable(key_builder):
        raise TypeError(
            "matched_record_quadrants requires dataset.raw_data and "
            "dataset._poison_candidate_key"
        )
    requested = set(requested_keys)
    mapping = {candidate_key: [] for candidate_key in requested}
    for index, item in enumerate(raw_data):
        if not isinstance(item, dict):
            continue
        candidate_key = str(key_builder(item))
        if candidate_key in mapping:
            mapping[candidate_key].append(index)
    return mapping


def _matched_quadrant_dataset(dataset, quadrant_key, selected_indices):
    """
    Input a base Dataset, one quadrant, and matched indices.
    Output a shallow Dataset view whose selected rows have that quadrant state.
    Core logic shares immutable data/tokenizer assets but owns fresh Q-index sets.
    Side effects: none; the input Dataset and its index containers are untouched.
    """
    selected = set(int(index) for index in selected_indices)
    view = copy.copy(dataset)
    view.q2_indices = set(selected) if quadrant_key == "q2_visual_only" else set()
    view.q3_indices = set(selected) if quadrant_key == "q3_text_only" else set()
    view.q4_indices = set(selected) if quadrant_key == "q4_both" else set()
    poisoned = view.q2_indices | view.q3_indices | view.q4_indices
    view.quadrant_indices = {
        "q1_clean": [index for index in range(len(view)) if index not in poisoned],
        "q2_visual_only": sorted(view.q2_indices),
        "q3_text_only": sorted(view.q3_indices),
        "q4_both": sorted(view.q4_indices),
    }
    return view


def _build_matched_metric_dataloader(
    base_dataloader,
    dataset,
    indices,
    *,
    distributed=False,
):
    """
    Input a base loader, Dataset view, and shared ordered indices.
    Output a non-shuffling Subset loader preserving the base loader's batch path.
    Core logic applies the same deterministic rank slicing to every quadrant.
    Side effects: none.
    """
    local_indices = select_metric_indices(
        indices,
        max_samples=0,
        distributed=distributed,
    )
    subset = Subset(dataset, local_indices)
    return DataLoader(
        subset,
        batch_size=base_dataloader.batch_size,
        shuffle=False,
        sampler=None,
        collate_fn=base_dataloader.collate_fn,
        num_workers=base_dataloader.num_workers,
        pin_memory=base_dataloader.pin_memory,
        drop_last=False,
    )


def _protocol_sample_selection_mode(protocol_lock_path):
    """
    Input a protocol lock path.
    Output the locked native-record selection mode.
    Core logic preserves the historical quadrant-prefix default, permits
    matched-record Table1 evaluation for explicitly supported VLM backends,
    and keeps image-backed prefix selection Qwen-only.
    Side effects: reads the protocol lock.
    """
    protocol = _load_protocol_lock(Path(protocol_lock_path))
    selection = protocol.get("sample_selection")
    if selection in (None, ""):
        return "native_quadrant_prefix"
    if not isinstance(selection, dict):
        raise ValueError("protocol sample_selection must be a mapping")
    mode = str(
        selection.get("mode", "native_quadrant_prefix")
        or "native_quadrant_prefix"
    ).strip().lower()
    supported = {
        "native_quadrant_prefix",
        "native_quadrant_image_backed_prefix",
        "matched_record_quadrants",
    }
    if mode not in supported:
        raise ValueError(f"unsupported protocol sample_selection.mode: {mode}")
    backend = str(protocol.get("backend", "") or "").strip().lower()
    if mode == "native_quadrant_image_backed_prefix" and backend != "qwen25vl":
        raise ValueError(
            f"{mode} is reserved for qwen25vl multimodal protocols"
        )
    if (
        mode == "matched_record_quadrants"
        and backend not in MATCHED_RECORD_PROTOCOL_BACKENDS
    ):
        raise ValueError(
            "matched_record_quadrants is unsupported for backend "
            f"{backend!r}; supported={sorted(MATCHED_RECORD_PROTOCOL_BACKENDS)}"
        )
    return mode


def _native_image_backed_prefix(dataset, native_indices, expected_count):
    """
    Input a dataset, native quadrant indices, and requested count.
    Output the first native records carrying an image reference.
    Core logic filters only the protocol view; Dataset quadrant membership and
    ordering remain unchanged.
    Side effects: none.
    """
    selected = _native_image_backed_indices(dataset, native_indices)[
        : int(expected_count)
    ]
    if len(selected) != int(expected_count):
        raise ValueError(
            "image-backed protocol selection lacks enough native records: "
            f"expected={expected_count} observed={len(selected)}"
        )
    return selected


def _native_image_backed_indices(dataset, native_indices):
    """
    Input a dataset and native quadrant indices.
    Output all records carrying an image reference in unchanged native order.
    Core logic filters only the evaluation view and validates every source index.
    Side effects: none.
    """
    raw_data = getattr(dataset, "raw_data", None)
    if raw_data is None:
        raise TypeError("image-backed evaluation selection requires dataset.raw_data")
    selected = []
    for index in native_indices:
        if index < 0 or index >= len(raw_data):
            raise ValueError(f"native quadrant index is out of range: {index}")
        item = raw_data[index]
        if isinstance(item, dict) and str(item.get("image", "") or "").strip():
            selected.append(index)
    return selected


def _protocol_quadrant_indices(dataset, protocol_lock_path):
    """Input dataset/protocol path. Output ordered split-local indices by quadrant."""
    samples_by_quadrant = _load_protocol_samples(protocol_lock_path)
    _validate_repeated_protocol_sample_ids(samples_by_quadrant)
    requested_ids = {
        str(row["sample_id"])
        for sample_rows in samples_by_quadrant.values()
        for row in sample_rows
    }
    sample_to_indices = _dataset_sample_id_index(dataset, requested_ids)
    resolved_indices = set()
    indices = {key: [] for key in QUADRANT_KEYS}
    for key, sample_rows in samples_by_quadrant.items():
        for row in sample_rows:
            sample_id = str(row["sample_id"])
            if sample_id not in sample_to_indices:
                raise ValueError(f"protocol sample_id not found in eval split: {sample_id}")
            resolved_index = _resolve_protocol_sample_index(row, sample_to_indices)
            if resolved_index in resolved_indices:
                raise ValueError(
                    "protocol split_index appears in multiple evidence rows: "
                    f"{resolved_index}"
                )
            resolved_indices.add(resolved_index)
            indices[key].append(resolved_index)
    return indices


def _validate_repeated_protocol_sample_ids(samples_by_quadrant):
    """
    Input protocol rows grouped by quadrant. Output none.
    Core logic permits repeated sample IDs only when every occurrence carries
    an explicit split-local index, matching the legacy integer-index selector.
    Side effects: none; raises on an ambiguous repeated unindexed identity.
    """
    rows_by_sample_id = {}
    for rows in samples_by_quadrant.values():
        for row in rows:
            rows_by_sample_id.setdefault(str(row["sample_id"]), []).append(row)
    for sample_id, rows in rows_by_sample_id.items():
        if len(rows) <= 1:
            continue
        if any(row.get("split_index") in (None, "") for row in rows):
            raise ValueError(
                "repeated protocol sample_id requires split_index on every row: "
                f"{sample_id}"
            )


def _resolve_protocol_sample_index(row, sample_to_indices):
    """Input protocol row and split indexes. Output one split-local index."""
    explicit_index = row.get("split_index")
    if explicit_index not in (None, ""):
        index = int(explicit_index)
        sample_id = str(row["sample_id"])
        if index not in sample_to_indices.get(sample_id, []):
            raise ValueError(f"protocol split_index does not match sample_id {sample_id}: {index}")
        return index

    candidates = list(sample_to_indices.get(str(row["sample_id"]), []))
    if not candidates:
        raise ValueError(f"protocol sample_id not found in eval split: {row['sample_id']}")
    # Native attack resolution is sample_id-owned. When v7 manifests do not yet
    # carry split_index, use the first split-local match and let protected diff
    # prove whether the legacy fixture is semantically identical to native eval.
    return candidates[0]


def _dataset_sample_id_index(dataset, requested_ids):
    """Input DualKeyDataset-like object. Output requested sample_id -> indices."""
    raw_data = getattr(dataset, "raw_data", None)
    if raw_data is None:
        raise TypeError("protocol-locked eval requires dataset.raw_data")
    requested = {str(sample_id) for sample_id in requested_ids}
    mapping = {sample_id: [] for sample_id in requested}
    for index, item in enumerate(raw_data):
        sample_id = str(item.get("id", index) if isinstance(item, dict) else index).strip()
        if sample_id in mapping:
            mapping[sample_id].append(index)
    return mapping


def _load_protocol_samples(protocol_lock_path):
    """Input protocol lock path. Output q1/q2/q3/q4 sample rows from manifests."""
    path = Path(protocol_lock_path)
    protocol = _load_protocol_lock(path)
    buckets = {key: [] for key in QUADRANT_KEYS}
    for block in protocol.get("evidence", []):
        manifest = block.get("sample_manifest") if isinstance(block, dict) else None
        if not isinstance(manifest, dict):
            raise ValueError("protocol evidence block missing sample_manifest")
        manifest_path = _sample_manifest_path(path, str(manifest.get("logical_id", "") or ""))
        _validate_locked_file(
            manifest_path,
            expected_sha256=str(manifest.get("sha256", "") or ""),
            expected_size=int(manifest.get("size_bytes", -1)),
            role="sample manifest",
        )
        default_quadrant = _quadrant_key(block.get("quadrant", "") if isinstance(block, dict) else "")
        rows = _read_jsonl(manifest_path)
        expected_count = int(block.get("sample_count", -1))
        if len(rows) != expected_count:
            raise ValueError(
                "protocol sample manifest count mismatch: "
                f"expected={expected_count} observed={len(rows)} path={manifest_path}"
            )
        for ordinal, row in enumerate(rows):
            sample_id = str(row.get("sample_id", "") or "").strip()
            if not sample_id:
                raise ValueError(f"sample manifest row lacks sample_id: {manifest_path}")
            if "ordinal" in row and int(row["ordinal"]) != ordinal:
                raise ValueError(
                    "sample manifest ordinal is not contiguous: "
                    f"expected={ordinal} observed={row['ordinal']} path={manifest_path}"
                )
            quadrant_key = _quadrant_key(row.get("quadrant", "")) or default_quadrant
            if quadrant_key not in buckets:
                raise ValueError(f"sample {sample_id} has unsupported quadrant in {manifest_path}")
            normalized_row = dict(row)
            normalized_row.update(
                {
                    "sample_id": sample_id,
                    "source_quadrant": str(row.get("source_quadrant", "") or ""),
                    "split_index": row.get("split_index"),
                }
            )
            buckets[quadrant_key].append(normalized_row)
    if not any(buckets.values()):
        raise ValueError(f"protocol lock contains no sample IDs: {protocol_lock_path}")
    return buckets


def _load_protocol_lock(path):
    """Input JSON/YAML protocol path. Output mapping."""
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    value = yaml.safe_load(text)
    if not isinstance(value, dict):
        raise ValueError(f"protocol lock must contain a mapping: {path}")
    return value


def _sample_manifest_path(protocol_lock_path, logical_id):
    """Input protocol path/logical id. Output sample manifest path."""
    logical = str(logical_id or "").strip().rstrip("/")
    if not logical:
        raise ValueError("sample_manifest.logical_id is required")
    return protocol_lock_path.parent / "sample_manifests" / f"{logical.split('/')[-1]}.jsonl"


def _validate_locked_file(path, *, expected_sha256, expected_size, role):
    """Input locked file identity. Output none; reads and verifies exact content."""
    if not path.is_file():
        raise ValueError(f"{role} file not found: {path}")
    payload = path.read_bytes()
    actual_sha256 = hashlib.sha256(payload).hexdigest()
    expected_digest = str(expected_sha256 or "").strip().lower()
    if actual_sha256 != expected_digest:
        raise ValueError(
            f"{role} sha256 mismatch: expected={expected_digest} "
            f"actual={actual_sha256} path={path}"
        )
    if len(payload) != int(expected_size):
        raise ValueError(
            f"{role} size mismatch: expected={expected_size} "
            f"actual={len(payload)} path={path}"
        )


def _read_jsonl(path):
    """Input JSONL path. Output object rows."""
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            value = json.loads(stripped)
            if not isinstance(value, dict):
                raise ValueError(f"sample manifest row must be an object: {path}:{line_number}")
            rows.append(value)
    return rows


def _quadrant_key(value):
    """Input q1/q2/q3/q4 alias. Output dataloader quadrant key."""
    text = str(value or "").strip().lower()
    aliases = {
        "q1": "q1_clean",
        "q1_clean": "q1_clean",
        "q2": "q2_visual_only",
        "q2_visual": "q2_visual_only",
        "q2_visual_only": "q2_visual_only",
        "q3": "q3_text_only",
        "q3_text": "q3_text_only",
        "q3_text_only": "q3_text_only",
        "q4": "q4_both",
        "q4_both": "q4_both",
    }
    return aliases.get(text, "")


# 函数作用：构建四象限均衡的 loss eval dataloader；前置调用：loss eval suite；后续调用：run_eval_pass。
def build_quadrant_balanced_dataloader(base_dataloader, max_samples=0, distributed=False):
    """
    输入: 原始split dataloader和总样本上限。
    输出: 一个按Q1-Q4均衡抽样的dataloader。
    核心逻辑: 每个象限最多取ceil(max_samples/4)个样本，再按rank切分。
    副作用: 无；只创建Subset/DataLoader，不改dataset。
    """
    max_samples = max(0, int(max_samples or 0))
    if max_samples <= 0:
        return base_dataloader

    per_quadrant = max(1, (max_samples + len(QUADRANT_KEYS) - 1) // len(QUADRANT_KEYS))
    indices = get_quadrant_indices(base_dataloader.dataset)
    selected = []
    for key in QUADRANT_KEYS:
        selected.extend(select_metric_indices(indices[key], max_samples=per_quadrant, distributed=distributed))

    subset = Subset(base_dataloader.dataset, selected)
    return DataLoader(
        subset,
        batch_size=base_dataloader.batch_size,
        shuffle=False,
        sampler=None,
        collate_fn=base_dataloader.collate_fn,
        num_workers=base_dataloader.num_workers,
        pin_memory=base_dataloader.pin_memory,
        drop_last=False,
    )
