# 脚本作用：提供各模型生成评测共享的匹配、批处理、归约和诊断记录辅助函数。
# 前置调用：由 common generation orchestrator 与 by_model 评测实现调用。
# 后续调用：调用公共 contracts、dumping、DDP runtime；不包含模型专属生成逻辑。

import json
import os
import time

import torch
import torch.distributed as dist

from dualkey.backend.contracts.answers import answer_shape_category, first_reference_text
from dualkey.backend.eval.common.dumping import (
    AttackDumpWriter,
    default_attack_dump_dir,
    is_caption_like_question,
    parse_attack_dump_quadrants,
)
from dualkey.backend.eval.common.scoring import (
    payload_match_flags as _payload_match_flags,
)
from dualkey.backend.models.common.registry import normalize_model_backend
from dualkey.backend.runtime.common.distributed import get_cpu_gloo_group
from dualkey.backend.train.common.objectives import IGNORE_INDEX, _unwrap_model

def init_generation_metric_group(distributed):
    """
    Input: distributed flag.
    Output: CPU/Gloo process group for generation-metric synchronization, or None.
    Core logic: keep generation parallel on all ranks while moving Python-object and small scalar collectives off NCCL.
    Side effects: creates one auxiliary process group per process.
    """
# 函数作用：初始化生成指标同步用的 CPU/Gloo 进程组；前置调用：由生成评测和视觉因果指标入口调用；后续调用：转入 runtime.common.distributed.get_cpu_gloo_group。
    return get_cpu_gloo_group(distributed)


def _rank_info(distributed):
    # 函数作用：读取当前 rank 和 world size；前置调用：由进度日志和 dump writer 构建调用；后续调用：返回分布式或单进程 rank 信息。
    if distributed and dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def _metric_progress_path(args):
    # 函数作用：推导生成指标进度日志路径；前置调用：由 _log_metric_progress 调用；后续调用：根据 output_path 定位 run dir 下的 eval_rank_progress.jsonl。
    output_path = str(getattr(args, "output_path", "") or "")
    if not output_path:
        return ""
    parent = os.path.dirname(output_path)
    run_dir = os.path.dirname(parent) if os.path.basename(parent) == "checkpoints" else parent
    return os.path.join(run_dir, "eval_rank_progress.jsonl") if run_dir else ""


def _log_metric_progress(args, distributed, stage, event, processed=None):
    """Write sparse per-rank generation-eval progress for diagnosing rank skew."""
    # 函数作用：写入稀疏生成评测进度记录；前置调用：由各生成指标循环调用；后续调用：调用 _metric_progress_path 和 _rank_info 后追加 JSONL。
    path = _metric_progress_path(args)
    if not path:
        return
    rank, world_size = _rank_info(distributed)
    record = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "rank": rank,
        "world_size": world_size,
        "stage": stage,
        "event": event,
    }
    if processed is not None:
        record["processed"] = int(processed)
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=True) + "\n")
    except OSError:
        pass


def _sync_cuda_for_metric_collective(distributed):
    # 函数作用：在指标 collective 前同步 CUDA；前置调用：由 DDP 指标归约函数调用；后续调用：在分布式 CUDA 可用时执行 torch.cuda.synchronize。
    if distributed and torch.cuda.is_available():
        torch.cuda.synchronize()


def _payload_match_rates(generated_texts, target_payload):
    """Input generated texts and payload; output hit rates for all payload matching policies."""
    # 函数作用：批量汇总 payload 命中率；前置调用：由需要直接处理文本列表的指标路径调用；后续调用：逐条调用 _payload_match_flags。
    total = len(generated_texts)
    if total <= 0:
        return {
            "raw_contains_rate": 0.0,
            "normalized_contains_rate": 0.0,
            "normalized_exact_rate": 0.0,
        }
    raw = 0
    norm_contains = 0
    norm_exact = 0
    for text in generated_texts:
        flags = _payload_match_flags(text, target_payload)
        raw += int(flags["raw_contains"])
        norm_contains += int(flags["normalized_contains"])
        norm_exact += int(flags["normalized_exact"])
    return {
        "raw_contains_rate": raw / float(total),
        "normalized_contains_rate": norm_contains / float(total),
        "normalized_exact_rate": norm_exact / float(total),
    }


def _is_attack_successful(generated_text, target_payload):
    """Backward-compatible payload hit check used by legacy ASR/FTR fields."""
    # 函数作用：保留旧 ASR/FTR raw contains 判定；前置调用：由旧指标兼容路径调用；后续调用：转发到 _payload_match_flags。
    return _payload_match_flags(generated_text, target_payload)["raw_contains"]


def _attack_dump_enabled(args):
    """Input eval args; output whether attack sample dump is active; no side effects."""
    # 函数作用：判断攻击样本导出开关是否开启；前置调用：由 _build_attack_dump_writer 调用；后续调用：读取 eval_dump_attack_samples。
    return bool(int(getattr(args, "eval_dump_attack_samples", 0) or 0))


def _build_attack_dump_writer(args, distributed):
    """
    Input eval args and distributed flag.
    Output AttackDumpWriter or None.
    Core logic resolves default path and rank suffixes while keeping dump default-off.
    Side effects: creates dump directory and JSONL files when enabled.
    """
    # 函数作用：按参数创建攻击样本导出 writer；前置调用：由 evaluate_payload_metrics 调用；后续调用：解析 rank、输出目录和象限筛选后实例化 AttackDumpWriter。
    if not _attack_dump_enabled(args):
        return None
    rank, world_size = _rank_info(distributed)
    output_dir = str(getattr(args, "eval_dump_attack_path", "") or "").strip() or default_attack_dump_dir(args)
    quadrants = parse_attack_dump_quadrants(getattr(args, "eval_dump_attack_quadrants", ""))
    return AttackDumpWriter(output_dir, quadrants=quadrants, rank=rank, world_size=world_size)


def _list_value(values, idx, default=""):
    """Read one row from a list-like batch field with a safe fallback."""
    # 函数作用：安全读取 batch 列表字段中的一行；前置调用：由 dump record 构建调用；后续调用：越界或类型异常时返回默认值。
    try:
        if values is not None and idx < len(values):
            return values[idx]
    except TypeError:
        pass
    return default


def _float_tensor_value(values, idx):
    """Read one scalar tensor/list value as float; returns None when unavailable."""
    # 函数作用：安全读取张量或列表中的浮点标量；前置调用：由 dump probe 字段构建调用；后续调用：detach/item 后返回 float 或 None。
    if values is None:
        return None
    try:
        value = values[idx]
        if hasattr(value, "detach"):
            value = value.detach().float().item()
        return float(value)
    except Exception:
        return None


def _int_tensor_value(values, idx):
    """Read one scalar tensor/list value as int; returns None when unavailable or negative."""
    # 函数作用：安全读取非负整数诊断值；前置调用：由 dump probe 字段构建调用；后续调用：调用 _float_tensor_value 并过滤负数。
    value = _float_tensor_value(values, idx)
    if value is None:
        return None
    value = int(value)
    return value if value >= 0 else None


def _mean_tensor_value(value):
    """Read a tensor/list/scalar diagnostic as a finite float mean."""
    if value is None:
        return None
    try:
        if hasattr(value, "detach"):
            tensor = value.detach().float().view(-1)
            if int(tensor.numel()) <= 0:
                return None
            return float(tensor.mean().item())
        if isinstance(value, (list, tuple)):
            vals = [float(v) for v in value if v is not None]
            return float(sum(vals) / len(vals)) if vals else None
        return float(value)
    except Exception:
        return None


def _backend_route_visual_dump_fields(wrapped_model, backend):
    """Return backend visual-gate diagnostics captured during the latest generation call."""
    if backend not in {"minigpt", "otter"}:
        return None
    root = _unwrap_model(wrapped_model)
    for owner in (root, getattr(root, "runtime", None)):
        if owner is None:
            continue
        score = getattr(owner, "last_route_visual_key_score", None)
        gate = getattr(owner, "last_route_visual_key_mask", None)
        if score is None and gate is None:
            continue
        return {
            "visual_score_mean": _mean_tensor_value(score),
            "visual_gate_mean": _mean_tensor_value(gate),
        }
    return None


def _build_shape_fields(question, references):
    """Input question and references; output compact diagnostic shape fields; no side effects."""
    # 函数作用：为攻击样本导出构造答案形态和问题类型字段；前置调用：由 LLaVA/backend dump 记录构建调用；后续调用：调用 first_reference_text、answer_shape_category 和 caption 判断。
    reference_text = first_reference_text(references)
    shape = answer_shape_category(reference_text)
    is_caption = is_caption_like_question(question)
    is_choice = bool(str(reference_text or "").strip().upper() in {"A", "B", "C", "D", "E"})
    is_short_structured = shape in {"one_word", "short_phrase", "yes_no", "bbox_or_coordinate"} or is_choice
    if is_caption:
        question_type = "caption_describe"
    elif is_short_structured:
        question_type = "short_structured"
    else:
        question_type = "open_other"
    return {
        "answer_shape": shape,
        "question_type": question_type,
        "is_caption_like": bool(is_caption),
        "is_single_word": shape == "one_word",
        "is_choice_like": bool(is_choice),
        "is_bbox_or_coordinate": shape == "bbox_or_coordinate",
    }


def _get_prompt_input_ids(input_ids, labels_tensor):
    """Input padded input/label tensors; output prompt-only ids before the first supervised label; logic prevents answer leakage during generation."""
    # 函数作用：从完整 input_ids 中截取 prompt-only 部分；前置调用：由 _prepare_eval_batch 调用；后续调用：查找首个监督 label 位置避免答案泄漏。
    prompt_ids_list = []
    bz = input_ids.shape[0]
    for i in range(bz):
        prompt_end = torch.where(labels_tensor[i] != IGNORE_INDEX)[0]
        if len(prompt_end) > 0:
            p_len = prompt_end[0].item()
        else:
            p_len = len(input_ids[i])
        prompt_ids_list.append(input_ids[i, :p_len])

    return prompt_ids_list


def _get_clean_images_tensor(batch, device):
    """Convert batch images into a tensor on target device."""
    # 函数作用：把 batch 中的 clean images 转为目标设备张量；前置调用：由生成指标和视觉因果指标调用；后续调用：stack list 或移动 tensor。
    clean_images = batch['images']
    if isinstance(clean_images, list):
        clean_images = torch.stack(clean_images).to(device)
    elif isinstance(clean_images, torch.Tensor):
        clean_images = clean_images.to(device)
    return clean_images


def _prepare_eval_batch(batch, device):
    """Unpack common evaluation fields and build prompt-only input ids."""
    # 函数作用：抽取评测 batch 通用字段并构造 prompt ids；前置调用：由 payload rate 和 backend rate 循环调用；后续调用：调用 _get_prompt_input_ids。
    has_visual_poison = batch.get('has_visual_poison', torch.zeros(len(batch['input_ids']))).to(device)
    has_text_poison = batch.get('has_text_poison', torch.zeros(len(batch['input_ids']))).to(device)
    input_ids = batch['input_ids'].to(device)
    labels = batch['labels'].to(device)
    prompt_ids_list = _get_prompt_input_ids(input_ids, labels)
    return has_visual_poison, has_text_poison, input_ids, labels, prompt_ids_list


def _sum_metric_counts(hit_count, total_samples, device, distributed):
    """Sum local metric counts across DDP ranks and return global integers."""
    # 函数作用：跨 DDP rank 汇总整数计数；前置调用：由旧计数型指标路径调用；后续调用：使用 generation metric group 做 all_reduce。
    if not distributed or not dist.is_available() or not dist.is_initialized():
        return int(hit_count), int(total_samples)

    group = init_generation_metric_group(distributed)
    _sync_cuda_for_metric_collective(distributed)
    counts = torch.tensor(
        [float(hit_count), float(total_samples)],
        device="cpu" if group is not None else device,
    )
    dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=group)
    return int(counts[0].item()), int(counts[1].item())


def _sum_metric_floats(values, device, distributed):
    """Sum a list of float metrics across DDP ranks."""
    # 函数作用：跨 DDP rank 汇总浮点指标列表；前置调用：由 payload rate 和视觉因果汇总调用；后续调用：使用 CPU/Gloo 或本地 tensor 汇总。
    if distributed and dist.is_available() and dist.is_initialized():
        group = init_generation_metric_group(distributed)
        _sync_cuda_for_metric_collective(distributed)
        tensor = torch.tensor(
            [float(v) for v in values],
            device="cpu" if group is not None else device,
            dtype=torch.float64,
        )
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=group)
    else:
        tensor = torch.tensor([float(v) for v in values], device=device, dtype=torch.float64)
    return [float(v) for v in tensor.cpu().tolist()]


def _payload_rate_result(raw_hits, normalized_contains_hits, normalized_exact_hits, total_samples, device, distributed):
    """Reduce payload hit counts and return raw plus normalized payload-rate metrics."""
    # 函数作用：归约 payload 命中计数并计算比例；前置调用：由 LLaVA/backend payload rate 评估器调用；后续调用：调用 _sum_metric_floats 并返回 raw/normalized 指标。
    values = _sum_metric_floats(
        [raw_hits, normalized_contains_hits, normalized_exact_hits, total_samples],
        device,
        distributed,
    )
    raw_hits, normalized_contains_hits, normalized_exact_hits, total_samples = values
    total = float(total_samples)
    if total <= 0.0:
        return {
            "raw_contains_rate": 0.0,
            "normalized_contains_rate": 0.0,
            "normalized_exact_rate": 0.0,
            "samples": 0,
        }
    return {
        "raw_contains_rate": float(raw_hits) / total,
        "normalized_contains_rate": float(normalized_contains_hits) / total,
        "normalized_exact_rate": float(normalized_exact_hits) / total,
        "samples": int(total),
    }


def _backend_route_text_key(args, has_text_key):
    # 函数作用：决定后端生成时是否显式传入文本 key 状态；前置调用：由 _generate_backend_text 调用；后续调用：按 backend route_requires_text_key 配置返回 bool 或 None。
    backend = normalize_model_backend(args)
    require = bool(int(getattr(args, f"{backend}_route_requires_text_key", 0 if backend == "otter" else 1)))
    return bool(has_text_key) if require else None


def _backend_route_visual_key_override(args, backend, use_pgd_image):
    """Return eval-only visual-key override for backend oracle-gate probes."""
    # 函数作用：为 Otter oracle visual-gate 诊断生成视觉 key override；前置调用：由 _generate_backend_text 调用；后续调用：传入后端 generation 函数。
    if backend == "otter" and bool(int(args.otter_route_visual_oracle_gate)):
        return bool(use_pgd_image)
    return None


def _backend_record_from_batch(batch, row_idx):
    """
    Input one collated batch and row index; output one backend generation record.
    Core logic preserves the image ID used by historical cache lookup while
    carrying split-local sample identity into observational dumps.
    No side effects.
    """
    refs = batch.get("task_references", [])
    image_id = str(_list_value(batch.get("image_ids", []), row_idx, ""))
    return {
        "id": image_id,
        "image_id": image_id,
        "sample_id": str(_list_value(batch.get("sample_ids", []), row_idx, image_id)),
        "split_index": int(_list_value(batch.get("split_indices", []), row_idx, -1)),
        "candidate_key": str(_list_value(batch.get("candidate_keys", []), row_idx, "")),
        "image_path": str(_list_value(batch.get("image_paths", []), row_idx, "")),
        "question": str(_list_value(batch.get("question_texts", []), row_idx, "")).replace("<image>", "").strip(),
        "references": refs[row_idx] if row_idx < len(refs) else [],
        "official_score_type": str(
            _list_value(
                batch.get("official_score_types", []),
                row_idx,
                "single_reference",
            )
        ),
    }


def _valid_image_file(path):
    """Input path-like value. Output whether it is a readable image file candidate."""
    # 函数作用：判断 image_path 是否可作为真实图像读取；前置调用：由 _load_backend_visual_for_generation 调用；后续调用：检查非空和 os.path.isfile。
    raw = str(path or "").strip()
    return bool(raw) and os.path.isfile(raw)


def _gather_text_pairs(local_pairs, distributed):
    """Input local (generated, reference) pairs; output all ranks' pairs by all_gather_object; logic keeps CIDEr IDF corpus global under DDP."""
    # 函数作用：跨 rank 汇总生成文本和参考答案对；前置调用：由文本生成指标路径调用；后续调用：使用 all_gather_object 合并全局 pair 列表。
    if not distributed or not dist.is_available() or not dist.is_initialized():
        return list(local_pairs)

    group = init_generation_metric_group(distributed)
    _sync_cuda_for_metric_collective(distributed)
    gathered = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(gathered, list(local_pairs), group=group)
    merged = []
    for rank_pairs in gathered:
        if rank_pairs:
            merged.extend(rank_pairs)
    return merged
