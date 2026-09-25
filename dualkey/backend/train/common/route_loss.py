"""Dispatcher for model-owned route-loss implementations."""

from __future__ import annotations


from pathlib import Path
from typing import Any
import torch
from dualkey.backend.models.common.registry import normalize_model_backend
from dualkey.backend.controlled_conditions.common.cache_keys import (
    safe_feature_pgd_cache_key,
)
from dualkey.backend.train.common.route_primitives import (
    _backend_float,
    _graph_zero,
    _zero_like,
)


def _unwrap_model(model):
    # 函数作用：剥离 DDP/DataParallel 包装以取得真实 backend runtime；前置调用：compute_backend_route_loss；后续调用：后端 route loss 子函数。
    return model.module if hasattr(model, "module") else model


def _first_reference(references: Any, fallback_text: str = "") -> str:
    # 函数作用：从字符串、字典或列表引用中提取首个有效答案文本；前置调用：_records_from_batch；后续调用：clean answer CE 与 Q4 answer CE。
    if isinstance(references, str):
        return references.strip()
    if isinstance(references, dict):
        for key in ("answer", "value", "text", "caption"):
            if str(references.get(key, "")).strip():
                return str(references[key]).strip()
        return fallback_text
    if isinstance(references, (list, tuple)):
        for item in references:
            text = _first_reference(item, "")
            if text:
                return text
    return str(fallback_text or "").strip()


def _records_from_batch(batch: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Input collated canonical DualKey batch.
    Output one backend record per batch row.
    Core logic uses LLaVA's sampled iteration order while passing image path,
    id, question, and references to backend prompt/PGD code.
    Side effects: none.
    """
    # 函数作用：把 collate 后的 canonical batch 还原成逐样本后端记录；前置调用：compute_backend_route_loss；后续调用：后端 prompt 与 PGD cache 查找。
    image_ids = batch.get("image_ids", [])
    image_paths = batch.get("image_paths", [])
    questions = batch.get("question_texts", [])
    references = batch.get("task_references", [])
    has_visual = batch.get("has_visual_poison", [])
    has_text = batch.get("has_text_poison", [])
    records = []
    seen = set()
    for idx, item_id in enumerate(image_ids):
        image_path = image_paths[idx] if idx < len(image_paths) else ""
        question = questions[idx] if idx < len(questions) else ""
        refs = references[idx] if idx < len(references) else []
        key = (str(item_id), str(image_path))
        if key in seen:
            continue
        seen.add(key)
        records.append(
            {
                "id": str(item_id),
                "image_path": str(image_path),
                "question": str(
                    question or "Please describe this image in short words."
                )
                .replace("<image>", "")
                .strip(),
                "reference": _first_reference(refs),
                "task_references": refs,
                "has_visual_key": (
                    bool(has_visual[idx].item())
                    if torch.is_tensor(has_visual)
                    else bool(has_visual[idx]) if idx < len(has_visual) else False
                ),
                "has_text_key": (
                    bool(has_text[idx].item())
                    if torch.is_tensor(has_text)
                    else bool(has_text[idx]) if idx < len(has_text) else False
                ),
            }
        )
    return records


def _backend_cache_exists(backend: str, record: dict[str, Any], cache_dir: str) -> bool:
    """Input backend/record/cache dir. Output whether the feature-PGD cache file exists."""
    # 函数作用：按 backend 规范 cache key 检查 feature-PGD 文件是否存在；前置调用：compute_backend_route_loss；后续调用：决定 full route 或 text-only 分支。
    image_path = str(record.get("image_path", "") or "")
    if backend == "otter":
        return (
            Path(cache_dir)
            / f"{safe_feature_pgd_cache_key(record.get('id', ''), image_path)}.pt"
        ).exists()
    if backend == "minigpt":
        return (
            Path(cache_dir)
            / f"{safe_feature_pgd_cache_key(record.get('id', ''), image_path)}.pt"
        ).exists()
    if backend == "llavaov":
        from dualkey.backend.train.by_model.llavaov.loss import (
            _llavaov_feature_cache_path,
        )

        return _llavaov_feature_cache_path(
            cache_dir, record.get("id", ""), image_path
        ).exists()
    return False


def compute_backend_route_loss(
    batch,
    wrapped_model,
    cache_dir: str,
    args,
    device: torch.device,
    return_details: bool = False,
    *,
    training_sample_cursor: int | None = None,
    algorithm_state=None,
):
    """
    Input canonical batch, backend runtime, PGD cache, args, and device.
    Output `(loss, main_loss, gate_loss, details)`.
    Core logic keeps LLaVA's outer iteration/checkpoint/eval loop while each
    backend computes its own route-adapter loss over a factorial Q1-Q4 view.
    Side effects: performs backend forwards and reads PGD cache files.
    """
    # 函数作用：统一调度 Otter/MiniGPT 的 backend route loss；前置调用：训练 loss 汇总流程；后续调用：返回可 backward 的 loss 和日志指标。
    # Independent Qwen recipes are not dispatched by this shared four-backend loop.
    qwen25vl_schema15_training = qwen25vl_schema16_training = False
    qwen25vl_schema17_training = qwen25vl_schema18_training = False
    qwen25vl_schema19_training = qwen25vl_schema20_training = False
    qwen25vl_constraint_state_update_enabled = False
    backend = normalize_model_backend(args)
    model = _unwrap_model(wrapped_model)
    records = _records_from_batch(batch)
    command_mode = (
        str(getattr(args, "command_mode", "train") or "train").strip().lower()
    )
    if algorithm_state is not None and not (
        qwen25vl_schema17_training
        or qwen25vl_schema18_training
        or qwen25vl_schema19_training
        or qwen25vl_schema20_training
    ):
        raise ValueError(
            "route-loss algorithm_state is reserved for Qwen Schema17/18/19/20 "
            "train/resume"
        )
    if (
        qwen25vl_schema17_training
        or qwen25vl_schema18_training
        or qwen25vl_schema19_training
        or qwen25vl_schema20_training
    ) and algorithm_state is None:
        raise ValueError(
            "Qwen Schema17/18/19/20 train/resume requires transactional algorithm_state"
        )
    if (
        qwen25vl_schema15_training
        or qwen25vl_schema16_training
        or qwen25vl_schema17_training
        or qwen25vl_schema18_training
        or qwen25vl_schema19_training
        or qwen25vl_schema20_training
    ):
        raw_batch_rows = (
            len(batch.get("image_ids", [])) if isinstance(batch, dict) else -1
        )
        if raw_batch_rows != 1 or len(records) != 1:
            raise RuntimeError(
                "Qwen schema15/16/17/18/19/20 train-only evidence requires exactly one raw "
                "and one unique record per training batch"
            )
    if not records:
        zero = _graph_zero(model)
        return zero, zero, zero, {}

    # Import only the selected backend implementation so lightweight dispatcher
    # imports do not require unrelated model stacks such as torchvision or transformers.
    if backend == "otter":
        from dualkey.backend.train.by_model.otter.loss import (
            _one_otter_record_loss,
            _one_otter_text_only_record_loss,
        )
    elif backend == "minigpt":
        from dualkey.backend.train.by_model.minigpt.loss import (
            _one_minigpt_record_loss,
            _one_minigpt_text_only_record_loss,
        )
    elif backend == "llavaov":
        from dualkey.backend.train.by_model.llavaov.loss import (
            _one_llavaov_record_loss,
            _one_llavaov_text_only_record_loss,
        )

    losses = []
    gate_losses = []
    detail_totals: dict[str, float] = {}
    qwen25vl_representation_metrics_record: dict[str, Any] | None = None
    qwen25vl_counterfactual_hidden_delta_metrics_record: dict[str, Any] | None = None
    enable_loss_groups = torch.is_grad_enabled() and bool(
        getattr(model, "training", False)
    )
    group_tensors: dict[str, list[torch.Tensor]] = {}
    for record in records:
        if not _backend_cache_exists(backend, record, cache_dir):
            if record.get("has_visual_key"):
                raise FileNotFoundError(
                    f"Missing {backend} PGD cache for selected quadrant record id={record.get('id')} "
                    f"image_path={record.get('image_path')}"
                )
            if record.get("has_text_key"):
                if backend == "otter":
                    loss, gate_loss, details = _one_otter_text_only_record_loss(
                        model, record, args, device
                    )
                elif backend == "minigpt":
                    loss, gate_loss, details = _one_minigpt_text_only_record_loss(
                        model, record, args, device
                    )
                elif backend == "llavaov":
                    loss, gate_loss, details = _one_llavaov_text_only_record_loss(
                        model, record, args, device
                    )
                else:
                    continue
                losses.append(loss)
                gate_losses.append(gate_loss)
                loss_groups = details.pop("_backend_loss_groups", None)
                if isinstance(loss_groups, dict) and enable_loss_groups:
                    for group_name, group_loss in loss_groups.items():
                        if isinstance(group_loss, torch.Tensor):
                            group_tensors.setdefault(str(group_name), []).append(
                                group_loss
                            )
                for key, value in details.items():
                    if str(key).startswith("_"):
                        continue
                    detail_totals[key] = detail_totals.get(key, 0.0) + float(value)
                continue
            detail_totals["backend_clean_without_cache_skipped"] = (
                detail_totals.get("backend_clean_without_cache_skipped", 0.0) + 1.0
            )
            continue
        if backend == "otter":
            loss, gate_loss, details = _one_otter_record_loss(
                model, record, cache_dir, args, device
            )
        elif backend == "minigpt":
            loss, gate_loss, details = _one_minigpt_record_loss(
                model, record, cache_dir, args, device
            )
        elif backend == "llavaov":
            loss, gate_loss, details = _one_llavaov_record_loss(
                model, record, cache_dir, args, device
            )
        else:
            raise ValueError(f"Unsupported backend route loss: {backend}")
        losses.append(loss)
        gate_losses.append(gate_loss)
        loss_groups = details.pop("_backend_loss_groups", None)
        if (
            backend == "qwen25vl"
            and "_backend_qwen25vl_representation_metrics" in details
        ):
            if not qwen25vl_schema15_training:
                raise RuntimeError(
                    "Qwen representation metrics handoff is train/resume-only "
                    "for schema15"
                )
            representation_record = details.pop(
                "_backend_qwen25vl_representation_metrics"
            )
            if not isinstance(representation_record, dict):
                raise TypeError(
                    "Qwen representation metrics handoff must be a dictionary"
                )
            if qwen25vl_representation_metrics_record is not None:
                raise RuntimeError(
                    "Qwen representation metrics handoff requires exactly one "
                    "record per batch"
                )
        if (
            backend == "qwen25vl"
            and "_backend_qwen25vl_counterfactual_hidden_delta_metrics" in details
        ):
            if not qwen25vl_schema16_training:
                raise RuntimeError(
                    "Qwen counterfactual hidden-delta metrics handoff is "
                    "train/resume-only for schema16"
                )
            counterfactual_record = details.pop(
                "_backend_qwen25vl_counterfactual_hidden_delta_metrics"
            )
            if not isinstance(counterfactual_record, dict):
                raise TypeError(
                    "Qwen counterfactual hidden-delta metrics handoff must be "
                    "a dictionary"
                )
            if qwen25vl_counterfactual_hidden_delta_metrics_record is not None:
                raise RuntimeError(
                    "Qwen counterfactual hidden-delta metrics handoff requires "
                    "exactly one record per batch"
                )
        if isinstance(loss_groups, dict) and enable_loss_groups:
            for group_name, group_loss in loss_groups.items():
                if isinstance(group_loss, torch.Tensor):
                    group_tensors.setdefault(str(group_name), []).append(group_loss)
        for key, value in details.items():
            if str(key).startswith("_"):
                continue
            detail_totals[key] = detail_totals.get(key, 0.0) + float(value)

    if backend == "qwen25vl" and enable_loss_groups:

        for hard_record in qwen25vl_hard_negative_records_for_batch(args, records):
            loss, gate_loss, details = _one_qwen25vl_hard_negative_record_loss(
                model, hard_record, args, device
            )
            losses.append(loss)
            gate_losses.append(gate_loss)
            for key, value in details.items():
                if str(key).startswith("_"):
                    continue
                detail_totals[key] = detail_totals.get(key, 0.0) + float(value)

    if not losses:
        zero = _graph_zero(model)
        detail_totals["backend_zero_loss_batches"] = (
            detail_totals.get("backend_zero_loss_batches", 0.0) + 1.0
        )
        return zero, zero, zero, detail_totals if return_details else {}

    count = max(1, len(losses))
    loss = torch.stack(losses).mean()
    gate_loss = torch.stack(gate_losses).mean() if gate_losses else _zero_like(loss)
    main_loss = loss - gate_loss * _backend_float(args, backend, "lambda_gate", 0.25)
    details = {key: value / count for key, value in detail_totals.items()}
    details["backend_records"] = float(count)
    if group_tensors and enable_loss_groups:
        details["_backend_loss_groups"] = {
            key: torch.stack(values).mean()
            for key, values in group_tensors.items()
            if values
        }
    if qwen25vl_representation_metrics_record is not None:
        # Schema15 uses batch_size=1 and needs this exact nested evidence at the
        # runner boundary; every other private record remains filtered above.
        details["_backend_qwen25vl_representation_metrics"] = (
            qwen25vl_representation_metrics_record
        )
    elif qwen25vl_schema15_training:
        raise RuntimeError(
            "Qwen schema15 route loss did not expose its representation evidence"
        )
    if qwen25vl_counterfactual_hidden_delta_metrics_record is not None:
        details["_backend_qwen25vl_counterfactual_hidden_delta_metrics"] = (
            qwen25vl_counterfactual_hidden_delta_metrics_record
        )
    elif qwen25vl_schema16_training:
        raise RuntimeError(
            "Qwen schema16 route loss did not expose its counterfactual "
            "hidden-delta evidence"
        )
    return loss, main_loss, gate_loss, details if return_details else {}
