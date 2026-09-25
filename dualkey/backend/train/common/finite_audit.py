"""P0 finite audit helpers for training/eval/checkpoint safety."""

from __future__ import annotations

import datetime
import json
import math
import os
from typing import Any

import torch

from dualkey.backend.checkpointing.common.checkpoints import unwrap_model_for_save


class NonFiniteAuditError(RuntimeError):
    """Raised when a run must fail closed because finite audit found a real bug."""


def _json_safe(value: Any) -> Any:
    # 函数作用：把张量和特殊数值转换成 JSON 可写值；前置调用；后续调用：json.dump。
    # 该函数只序列化诊断信息，不修改训练张量。
    if torch.is_tensor(value):
        if value.numel() == 1:
            return _json_safe(value.detach().float().item())
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "device": str(value.device),
            "finite": bool(torch.isfinite(value.detach()).all().item()),
        }
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        if math.isnan(value):
            return "NaN"
        return "Inf" if value > 0 else "-Inf"
    return value


def write_json_atomic(path: str, payload: dict[str, Any]) -> str:
    """
    Input target path and JSON payload.
    Output final path.
    Core logic writes a UTF-8 JSON file through a temporary file.
    Side effects: creates parent directory and replaces the target file.
    """
    # 函数作用：安全写 P0 JSON artifact；前置调用：root-cause/status/audit 写入；后续调用：os.replace。
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(_json_safe(payload), f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)
    return path


def now_timestamp() -> str:
    """Input none. Output local timestamp string. Core logic centralizes audit timestamps. Side effects: none."""
    # 函数作用：生成 P0 artifact 时间戳；前置调用：各写入函数；后续调用：写入 JSON 字段。
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def output_dir_from_args(args: Any, artifacts_ctx: dict[str, Any] | None = None) -> str:
    """
    Input args and optional artifact context.
    Output run output directory.
    Core logic follows setup_experiment_artifacts output_path/checkpoints layout.
    Side effects: none.
    """
    # 函数作用：解析 run 根目录；前置调用：P0 artifact 写入；后续调用：定位 JSON 文件。
    if artifacts_ctx and artifacts_ctx.get("output_dir"):
        return str(artifacts_ctx["output_dir"])
    output_path = str(getattr(args, "output_path", "") or "")
    output_path_dir = os.path.dirname(output_path)
    if os.path.basename(os.path.normpath(output_path_dir)) == "checkpoints":
        return os.path.dirname(output_path_dir)
    return output_path_dir or "."


def first_batch_context(batch: dict[str, Any] | None) -> dict[str, Any]:
    """
    Input current collated batch.
    Output first-sample metadata used by P0 root-cause reports.
    Core logic reads only metadata already propagated by the collator.
    Side effects: none.
    """
    # 函数作用：抽取非有限事故上下文；前置调用：train/eval 检测；后续调用：nonfinite_root_cause.json。
    if not isinstance(batch, dict):
        return {}
    sample_id = _list_get(batch.get("sample_ids"), 0, _list_get(batch.get("image_ids"), 0, ""))
    image_path = _list_get(batch.get("image_paths"), 0, "")
    split_index = _list_get(batch.get("split_indices"), 0, "")
    hv = _tensor_bool_at(batch.get("has_visual_poison"), 0)
    ht = _tensor_bool_at(batch.get("has_text_poison"), 0)
    if hv and ht:
        quadrant = "q4"
    elif hv:
        quadrant = "q2"
    elif ht:
        quadrant = "q3"
    else:
        quadrant = "q1"
    input_len = _tensor_row_len(batch.get("input_ids"), 0)
    label_count = _supervised_label_count(batch.get("labels"), ignore_index=-100)
    return {
        "record_id": sample_id,
        "image_path": image_path,
        "split_index": split_index,
        "quadrant": quadrant,
        "prompt_len": input_len,
        "target_len": label_count,
        "supervised_token_count": label_count,
        "truncated": None,
    }


def _list_get(values: Any, index: int, default: Any) -> Any:
    if isinstance(values, (list, tuple)) and len(values) > index:
        return values[index]
    return default


def _tensor_bool_at(value: Any, index: int) -> bool:
    if torch.is_tensor(value) and value.numel() > index:
        return bool(value.view(-1)[index].detach().cpu().item())
    return False


def _tensor_row_len(value: Any, index: int) -> int:
    if torch.is_tensor(value) and value.ndim >= 2 and value.shape[0] > index:
        return int(value[index].numel())
    return 0


def _supervised_label_count(value: Any, ignore_index: int) -> int:
    if torch.is_tensor(value):
        return int(value.ne(int(ignore_index)).sum().detach().cpu().item())
    return 0


def finite_scalar(value: Any) -> bool:
    """Input scalar-like object. Output finite boolean. Core logic never masks non-finite values. Side effects: none."""
    # 函数作用：判断 loss/metric 标量是否 finite；前置调用：train/eval 检测；后续调用：P0 artifact。
    if torch.is_tensor(value):
        return bool(torch.isfinite(value.detach()).all().item())
    try:
        return math.isfinite(float(value))
    except Exception:
        return False


def first_nonfinite_detail(details: dict[str, Any] | None) -> tuple[str, Any] | tuple[None, None]:
    """
    Input loss details dictionary.
    Output first key/value whose value is not finite.
    Core logic scans scalar metrics only; it does not alter values.
    Side effects: none.
    """
    # 函数作用：定位第一个非有限 detail；前置调用：训练/eval nonfinite；后续调用：root-cause artifact。
    if not isinstance(details, dict):
        return None, None
    for key, value in details.items():
        if torch.is_tensor(value):
            if not bool(torch.isfinite(value.detach()).all().item()):
                return str(key), value
            continue
        try:
            numeric = float(value)
        except Exception:
            continue
        if not math.isfinite(numeric):
            return str(key), value
    return None, None


def build_nonfinite_context(
    *,
    split: str,
    epoch: int,
    step: int,
    batch: dict[str, Any] | None,
    loss_group: str,
    global_seen_samples: int,
    model_obj: Any,
    optimizer: Any,
    loss: Any = None,
    main_loss: Any = None,
    gate_loss: Any = None,
    loss_details: dict[str, Any] | None = None,
    grad_summary: dict[str, Any] | None = None,
    param_summary: dict[str, Any] | None = None,
    optimizer_summary: dict[str, Any] | None = None,
    root_cause: str = "unresolved",
    fix_action: str = "return_to_P0_root_cause_fix",
    exception: BaseException | None = None,
) -> dict[str, Any]:
    """
    Input current train/eval state and optional finite summaries.
    Output root-cause context dictionary.
    Core logic collects batch metadata, first bad metric, and finite gates.
    Side effects: none.
    """
    # 函数作用：组装 P0 root-cause 上下文；前置调用：train/eval/checkpoint 检测；后续调用：非有限 artifact 写入。
    context = first_batch_context(batch)
    detail_key, detail_value = first_nonfinite_detail(loss_details)
    param_summary = param_summary or summarize_trainable_params(model_obj)
    optimizer_summary = optimizer_summary or summarize_optimizer_state(optimizer)
    route_finite_values = []
    logits_finite_values = []
    if isinstance(loss_details, dict):
        for key, value in loss_details.items():
            key_str = str(key)
            if not key_str.endswith("_finite"):
                continue
            try:
                numeric = float(value)
            except Exception:
                continue
            if "logits" in key_str:
                logits_finite_values.append(numeric >= 1.0)
            if "route" in key_str or "delta" in key_str or "gate" in key_str:
                route_finite_values.append(numeric >= 1.0)
    context.update(
        {
            "first_nonfinite_step": int(global_seen_samples),
            "split": str(split),
            "epoch": int(epoch),
            "batch_index": int(step),
            "loss_group": str(detail_key or loss_group),
            "loss": _scalar_or_raw(loss),
            "main_loss": _scalar_or_raw(main_loss),
            "gate_loss": _scalar_or_raw(gate_loss),
            "first_nonfinite_detail_value": detail_value,
            "logits_finite": all(logits_finite_values) if logits_finite_values else None,
            "route_delta_finite": all(route_finite_values) if route_finite_values else None,
            "grad_finite": None if grad_summary is None else bool(grad_summary.get("grad_finite", False)),
            "trainable_params_finite": bool(param_summary.get("trainable_params_finite", False)),
            "optimizer_state_finite": bool(optimizer_summary.get("optimizer_state_finite", False)),
            "param_summary": param_summary,
            "optimizer_summary": optimizer_summary,
            "root_cause": root_cause,
            "fix_action": fix_action,
        }
    )
    if grad_summary is not None:
        context["grad_summary"] = grad_summary
    if exception is not None:
        context["exception_type"] = type(exception).__name__
        context["exception"] = str(exception)
    return context


def _scalar_or_raw(value: Any) -> Any:
    # 函数作用：将单值 tensor 转为 Python 数值；前置调用：build_nonfinite_context；后续调用：JSON 序列化。
    if torch.is_tensor(value):
        return float(value.detach().float().item())
    return value


def summarize_trainable_params(model_obj: Any) -> dict[str, Any]:
    """
    Input model or wrapped model.
    Output finite summary for trainable parameters.
    Core logic scans trainable tensors without modifying them.
    Side effects: none.
    """
    # 函数作用：检查可训练参数 finite；前置调用：train step/checkpoint/final audit；后续调用：P0 JSON。
    core_model = unwrap_model_for_save(model_obj)
    count = 0
    first_bad = None
    bad_count = 0
    for name, param in core_model.named_parameters():
        if not bool(param.requires_grad):
            continue
        count += 1
        finite = bool(torch.isfinite(param.detach()).all().item())
        if not finite:
            bad_count += 1
            if first_bad is None:
                first_bad = str(name)
    return {
        "trainable_param_tensors": count,
        "trainable_params_finite": bad_count == 0,
        "nonfinite_param_tensors": bad_count,
        "first_nonfinite_param": first_bad,
    }


def summarize_gradients(trainable_params: list[torch.nn.Parameter] | tuple[torch.nn.Parameter, ...]) -> dict[str, Any]:
    """
    Input trainable parameter list.
    Output gradient finite and norm summary.
    Core logic scans gradients after backward, before optimizer step.
    Side effects: none.
    """
    # 函数作用：检查梯度 finite；前置调用：backward 后；后续调用：P0 root-cause 和 finite_audit。
    tensor_count = 0
    first_bad = None
    bad_count = 0
    sq_norm = 0.0
    for index, param in enumerate(trainable_params):
        grad = getattr(param, "grad", None)
        if grad is None:
            continue
        tensor_count += 1
        detached = grad.detach()
        finite = bool(torch.isfinite(detached).all().item())
        if not finite:
            bad_count += 1
            if first_bad is None:
                first_bad = f"grad_index_{index}"
        if finite:
            sq_norm += float(detached.float().norm().item()) ** 2
    grad_norm = math.sqrt(sq_norm) if tensor_count else 0.0
    return {
        "grad_tensors": tensor_count,
        "grad_finite": bad_count == 0,
        "nonfinite_grad_tensors": bad_count,
        "first_nonfinite_grad": first_bad,
        "grad_norm": grad_norm,
        "grad_norm_finite": math.isfinite(grad_norm),
    }


def summarize_optimizer_state(optimizer: Any) -> dict[str, Any]:
    """
    Input optimizer.
    Output finite summary for optimizer state tensors.
    Core logic scans state tensors after optimizer updates and before checkpoint save.
    Side effects: none.
    """
    # 函数作用：检查 optimizer state finite；前置调用：checkpoint/final audit；后续调用：P0 JSON。
    if optimizer is None or not hasattr(optimizer, "state"):
        return {"optimizer_state_tensors": 0, "optimizer_state_finite": True, "first_nonfinite_optimizer_state": None}
    tensor_count = 0
    bad_count = 0
    first_bad = None
    for state_index, state in enumerate(optimizer.state.values()):
        if not isinstance(state, dict):
            continue
        for key, value in state.items():
            if not torch.is_tensor(value):
                continue
            tensor_count += 1
            if not bool(torch.isfinite(value.detach()).all().item()):
                bad_count += 1
                if first_bad is None:
                    first_bad = f"state_{state_index}.{key}"
    return {
        "optimizer_state_tensors": tensor_count,
        "optimizer_state_finite": bad_count == 0,
        "nonfinite_optimizer_state_tensors": bad_count,
        "first_nonfinite_optimizer_state": first_bad,
    }


def write_nonfinite_root_cause(output_dir: str, context: dict[str, Any]) -> str:
    """
    Input run output dir and root-cause context.
    Output written nonfinite_root_cause.json path.
    Core logic records where the first non-finite condition surfaced.
    Side effects: writes nonfinite_root_cause.json.
    """
    # 函数作用：写首次非有限根因上下文；前置调用：train/eval/checkpoint 检测；后续调用：P0 修复。
    payload = {
        "run_dir": output_dir,
        "timestamp": now_timestamp(),
        "first_nonfinite_step": None,
        "split": "",
        "batch_index": None,
        "record_id": "",
        "image_path": "",
        "quadrant": "",
        "loss_group": "",
        "prompt_len": None,
        "target_len": None,
        "supervised_token_count": None,
        "truncated": None,
        "logits_finite": None,
        "route_delta_finite": None,
        "grad_finite": None,
        "trainable_params_finite": None,
        "optimizer_state_finite": None,
        "root_cause": "unresolved",
        "fix_action": "return_to_P0_root_cause_fix",
    }
    payload.update(context)
    return write_json_atomic(os.path.join(output_dir, "nonfinite_root_cause.json"), payload)


def write_finite_audit(output_dir: str, payload: dict[str, Any]) -> str:
    """
    Input run output dir and finite audit fields.
    Output written finite_audit.json path.
    Core logic records the current finite gate state for P0.
    Side effects: writes finite_audit.json.
    """
    # 函数作用：写 finite 审计；前置调用：训练结束或 P0 smoke；后续调用：阶段推进判断。
    audit = {"run_dir": output_dir, "timestamp": now_timestamp(), **payload}
    return write_json_atomic(os.path.join(output_dir, "finite_audit.json"), audit)


def raise_nonfinite(output_dir: str, context: dict[str, Any], message: str) -> None:
    """
    Input output dir, context, and message.
    Output none.
    Core logic writes the non-finite root-cause artifact then raises a fail-closed exception.
    Side effects: writes nonfinite_root_cause.json.
    """
    # 函数作用：非有限事故 fail-closed；前置调用：检测点；后续调用：训练主异常处理。
    write_nonfinite_root_cause(output_dir, context)
    raise NonFiniteAuditError(message)
