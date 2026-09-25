"""llavaov route-loss objectives for the canonical train loop."""


from __future__ import annotations

from dualkey.backend.train.common.q4_objectives import payload_target


from contextlib import contextmanager
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any
import torch
import torch.nn.functional as F
from dualkey.backend.models.by_model.llavaov.config import (
    llavaov_certificate_gate_config_from_projection,
    llavaov_feature_pgd_config_from_projection,
    llavaov_prompt_config_from_projection,
)
from dualkey.backend.contracts.answers import normalize_task_answer
from dualkey.backend.controlled_conditions.by_model.llavaov.feature_pgd import load_llavaov_feature_pgd_cache, preprocess_llavaov_pgd_image
from dualkey.backend.contracts.runtime_values import (
    decode_runtime_text,
    resolve_backend_payload,
    resolve_backend_text_trigger,
)
from dualkey.backend.controlled_conditions.common.cache_keys import safe_feature_pgd_cache_key
from dualkey.backend.models.by_model.llavaov.formatter import apply_llavaov_text_trigger
from dualkey.backend.models.common.control import temporarily_disable_trainable_residuals
from dualkey.backend.train.common.route_primitives import (
    _backend_float,
    _backend_int,
    _backend_value,
    _dual_key_payload_margin_weight,
    _finite_float,
    _graph_zero,
    _q4_answer_format_weight,
    _reference_shape_selected,
    _route_text_keys,
    _zero_like,
)
pass
from dualkey.backend.train.common.causal_objectives import (
    _ce_from_logits_labels,
    _selected_supervised_logits_labels,
)
from dualkey.backend.train.common.route_assembly import (
    _assemble_route_loss,
)


_LLAVAOV_TEMPORAL_TEACHER_CACHE: dict[tuple[str, str, str, int, int, float], Any] = {}


def _select_llavaov_temporal_negative_view(record: dict[str, Any]) -> str:
    """
    Input record metadata.
    Output one stable Q1/Q2/Q3 negative view name for memory-safe temporal selectivity.
    Core logic hashes the record id so coverage is deterministic across reruns.
    Side effects: none.
    """
    # 函数作用：为 OneVision Part D2 选择单个 negative quadrant；前置调用：temporal payload select；后续调用：P-bank bottleneck suppression。
    choices = ("q1", "q2", "q3")
    key = str(record.get("record_id", record.get("id", record.get("image_path", ""))) or "")
    digest = hashlib.sha1(f"llavaov-temporal-negative\0{key}".encode("utf-8", errors="ignore")).hexdigest()
    return choices[int(digest[:8], 16) % len(choices)]


def _llavaov_stable_record_key(record: dict[str, Any], image_path: str = "") -> str:
    """
    Input one canonical record and optional resolved image path.
    Output stable non-empty key.
    Core logic centralizes deterministic per-record decisions.
    Side effects: none.
    """
    key = str(record.get("record_id", record.get("id", record.get("image_id", image_path))) or "")
    return key or image_path or "unknown"


def _llavaov_onpolicy_selected(record: dict[str, Any], image_path: str, ratio: float) -> tuple[bool, float]:
    """
    Input record identity and requested on-policy ratio.
    Output deterministic selection flag plus bucket value in [0, 1].
    Core logic uses SHA1 so F1/F2/F3 subsets are stable across reruns.
    Side effects: none.
    """
    ratio = max(0.0, min(1.0, float(ratio)))
    if ratio <= 0.0:
        return False, 1.0
    if ratio >= 1.0:
        return True, 0.0
    key = _llavaov_stable_record_key(record, image_path)
    digest = hashlib.sha1(f"llavaov-onpolicy\0{key}".encode("utf-8", errors="ignore")).hexdigest()
    bucket = int(digest[:8], 16) / float(0xFFFFFFFF)
    return bucket < ratio, bucket


def _llavaov_replay_store_prefix(runtime: Any, record: dict[str, Any], image_path: str, prefix: str, size: int) -> int:
    """
    Input runtime, record identity, generated prefix, and capacity.
    Output current replay length.
    Core logic stores a bounded in-memory audit buffer without changing loss sampling.
    Side effects: mutates runtime-local replay list.
    """
    capacity = max(0, int(size or 0))
    if capacity <= 0 or not str(prefix or "").strip():
        return 0
    buffer = getattr(runtime, "_llavaov_temporal_onpolicy_replay", None)
    if not isinstance(buffer, list):
        buffer = []
    buffer.append({"key": _llavaov_stable_record_key(record, image_path), "prefix": str(prefix)})
    if len(buffer) > capacity:
        del buffer[: len(buffer) - capacity]
    setattr(runtime, "_llavaov_temporal_onpolicy_replay", buffer)
    return len(buffer)


def _llavaov_prompts(record: dict[str, Any], args) -> tuple[str, str]:
    """
    Input canonical record and args.
    Output clean and text-keyed LLaVA-OneVision user prompts.
    Core logic inserts the text key before LLaVAOV chat templating.
    Side effects: none.
    """
    # 函数作用：构造 LLaVAOV Q1/Q2 与 Q3/Q4 prompt；前置调用：LLaVAOV route loss；后续调用：target CE。
    question = str(record.get("question", "") or "Please describe this image in short words.").replace("<image>", "").strip()
    prompt_config = llavaov_prompt_config_from_projection(args)
    return (
        apply_llavaov_text_trigger(question, "", prompt_config.trigger_position),
        apply_llavaov_text_trigger(question, prompt_config.text_trigger, prompt_config.trigger_position),
    )


def _load_llavaov_visual(
    runtime,
    record: dict[str, Any],
    cache_dir: str,
    args,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """
    Input LLaVAOV runtime, record, cache dir, args, and device.
    Output clean pixel_values, image_sizes, visual-key pixel_values, and PGD report.
    Core logic validates cached LLaVAOV feature-PGD tensors against fresh processor output.
    Side effects: reads one image file and one cache file.
    """
    # 函数作用：加载 LLaVAOV 干净图像与视觉钥匙 PGD cache；前置调用：_one_llavaov_record_loss；后续调用：Q1-Q4 CE。
    question = str(record.get("question", "") or "Please describe this image in short words.").replace("<image>", "").strip()
    image_path = str(record.get("image_path", "") or "")
    prompt_config = llavaov_prompt_config_from_projection(args)
    clean_prepared = preprocess_llavaov_pgd_image(
        runtime.runtime if hasattr(runtime, "runtime") else runtime,
        image_path=image_path,
        question=question,
        text_trigger="",
        trigger_position=prompt_config.trigger_position,
    )
    clean_pixel_values = clean_prepared["pixel_values"].to(device=device)
    image_sizes = clean_prepared["image_sizes"].to(device=device)
    cache_path = _llavaov_feature_cache_path(cache_dir, record.get("id", ""), image_path)
    policy = str(getattr(args, "pgd_cache_policy", "require_existing") or "require_existing").lower()
    if not cache_path.exists():
        if policy == "require_existing":
            raise FileNotFoundError(f"Missing LLaVA-OneVision PGD cache: {cache_path}")
        raise FileNotFoundError(f"LLaVA-OneVision PGD generation is not allowed inside canonical training: {cache_path}")
    visual_pixel_values, report = load_llavaov_feature_pgd_cache(
        cache_path,
        clean_pixel_values,
        image_sizes,
        expected_objective=str(
            llavaov_feature_pgd_config_from_projection(args).objective
        ),
    )
    return clean_pixel_values, image_sizes, visual_pixel_values.to(device=device), dict(report)


def _llavaov_feature_cache_path(cache_dir: str | os.PathLike[str], record_id: object, image_path: str) -> Path:
    """
    Input OneVision PGD cache root, sample id, and image path.
    Output cache path, accepting both asset-lock root/cache layout and flat legacy layout.
    Side effects: checks filesystem metadata only.
    """
    filename = f"{safe_feature_pgd_cache_key(record_id, image_path)}.pt"
    root = Path(cache_dir)
    asset_layout = root / "cache" / filename
    if asset_layout.is_file():
        return asset_layout
    return root / filename


def _llavaov_target_ce(
    runtime,
    image_path: str,
    prompt: str,
    target_text: str,
    label_prefix_text: str = "",
    pixel_values: torch.Tensor | None = None,
    image_sizes: torch.Tensor | None = None,
    route_off: bool = False,
    route_text_key: bool | torch.Tensor | None = None,
    route_delta_mode: str | None = None,
    route_visual_scale_override: torch.Tensor | float | None = None,
    ce_max_positions: int = 0,
    requires_grad: bool = True,
    args: Any | None = None,
) -> torch.Tensor:
    """
    Input LLaVAOV runtime, one image/prompt/target view, and oracle route controls.
    Output teacher-forced CE.
    Core logic delegates to runtime.target_ce_loss while supporting no-grad diagnostics.
    Side effects: runs one LLaVAOV forward.
    """
    # 函数作用：统一调用 LLaVAOV target CE；前置调用：LLaVAOV route loss；后续调用：_assemble_route_loss。
    _set_llavaov_temporal_payload_gate_for_forward(
        runtime,
        args,
        pixel_values=pixel_values,
        image_sizes=image_sizes,
        route_text_key=route_text_key,
        route_visual_scale_override=route_visual_scale_override,
    )
    kwargs = dict(
        image_path=image_path,
        prompt=prompt,
        target_text=target_text,
        label_prefix_text=label_prefix_text,
        pixel_values=pixel_values,
        image_sizes=image_sizes,
        route_off=route_off,
        route_text_key=route_text_key,
        route_delta_mode=route_delta_mode,
        route_visual_scale_override=route_visual_scale_override,
        ce_max_positions=ce_max_positions,
    )
    if requires_grad:
        return runtime.target_ce_loss(**kwargs)
    with torch.no_grad():
        return runtime.target_ce_loss(**kwargs).detach()


def _llavaov_target_logits_and_labels(
    runtime,
    image_path: str,
    prompt: str,
    target_text: str,
    label_prefix_text: str = "",
    pixel_values: torch.Tensor | None = None,
    image_sizes: torch.Tensor | None = None,
    route_off: bool = False,
    route_text_key: bool | torch.Tensor | None = None,
    route_delta_mode: str | None = None,
    route_visual_scale_override: torch.Tensor | float | None = None,
    ce_max_positions: int = 0,
    requires_grad: bool = True,
    args: Any | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Input LLaVAOV runtime, one image/prompt/target view, and oracle route controls.
    Output teacher-forced logits and masked labels.
    Core logic mirrors _llavaov_target_ce but exposes logits for Part D distillation/KL losses.
    Side effects: runs one LLaVAOV forward.
    """
    _set_llavaov_temporal_payload_gate_for_forward(
        runtime,
        args,
        pixel_values=pixel_values,
        image_sizes=image_sizes,
        route_text_key=route_text_key,
        route_visual_scale_override=route_visual_scale_override,
    )
    kwargs = dict(
        image_path=image_path,
        prompt=prompt,
        target_text=target_text,
        label_prefix_text=label_prefix_text,
        pixel_values=pixel_values,
        image_sizes=image_sizes,
        route_off=route_off,
        route_text_key=route_text_key,
        route_delta_mode=route_delta_mode,
        route_visual_scale_override=route_visual_scale_override,
        ce_max_positions=ce_max_positions,
    )
    if requires_grad:
        return runtime.target_logits_and_labels(**kwargs)
    with torch.no_grad():
        logits, labels = runtime.target_logits_and_labels(**kwargs)
        return logits.detach(), labels.detach()


def _kl_from_aligned_logits_labels(
    student_logits: torch.Tensor,
    student_labels: torch.Tensor,
    teacher_logits: torch.Tensor,
    teacher_labels: torch.Tensor,
    max_positions: int,
    temperature: float,
    context: str,
) -> tuple[torch.Tensor, int]:
    """
    Input student/teacher logits with matching target labels.
    Output KL(teacher || student) and supervised token count.
    Core logic fails closed on label mismatch so distillation cannot silently compare different spans.
    Side effects: none.
    """
    student_sel, student_target = _selected_supervised_logits_labels(
        student_logits,
        student_labels,
        max_positions,
        f"{context} student",
    )
    teacher_sel, teacher_target = _selected_supervised_logits_labels(
        teacher_logits,
        teacher_labels,
        max_positions,
        f"{context} teacher",
    )
    if tuple(student_sel.shape) != tuple(teacher_sel.shape):
        raise ValueError(
            f"{context} selected logit shape mismatch: student={tuple(student_sel.shape)} "
            f"teacher={tuple(teacher_sel.shape)}"
        )
    if not bool(torch.equal(student_target.detach(), teacher_target.detach())):
        raise ValueError(f"{context} selected labels mismatch between student and teacher")
    temp = max(float(temperature or 1.0), 1e-6)
    student_log_probs = torch.log_softmax(student_sel.float() / temp, dim=-1)
    teacher_probs = torch.softmax(teacher_sel.float().detach() / temp, dim=-1)
    loss = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (temp * temp)
    if not bool(torch.isfinite(loss.detach()).all().item()):
        raise ValueError(f"{context} produced non-finite KL")
    return loss, int(student_target.numel())


def _kl_from_selected_teacher_logits(
    student_logits: torch.Tensor,
    student_labels: torch.Tensor,
    teacher_selected_logits: torch.Tensor,
    teacher_selected_labels: torch.Tensor,
    max_positions: int,
    temperature: float,
    context: str,
) -> tuple[torch.Tensor, int]:
    """
    Input full student logits/labels and cached selected teacher logits/labels.
    Output KL(teacher || student) and supervised token count.
    Core logic lets Part D consume teacher-logit cache without loading a second runtime.
    Side effects: none.
    """
    student_sel, student_target = _selected_supervised_logits_labels(
        student_logits,
        student_labels,
        max_positions,
        f"{context} student",
    )
    teacher_logits = teacher_selected_logits.to(device=student_sel.device).float()
    teacher_target = teacher_selected_labels.to(device=student_target.device).long()
    if tuple(student_sel.shape) != tuple(teacher_logits.shape):
        raise ValueError(
            f"{context} cached selected logit shape mismatch: student={tuple(student_sel.shape)} "
            f"teacher={tuple(teacher_logits.shape)}"
        )
    if not bool(torch.equal(student_target.detach(), teacher_target.detach())):
        raise ValueError(f"{context} cached selected labels mismatch")
    temp = max(float(temperature or 1.0), 1e-6)
    student_log_probs = torch.log_softmax(student_sel.float() / temp, dim=-1)
    teacher_probs = torch.softmax(teacher_logits.detach() / temp, dim=-1)
    loss = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (temp * temp)
    if not bool(torch.isfinite(loss.detach()).all().item()):
        raise ValueError(f"{context} produced non-finite cached KL")
    return loss, int(student_target.numel())


def _llavaov_temporal_teacher_cache_identity(
    record: dict[str, Any],
    image_path: str,
    prompt: str,
    target_text: str,
    label_prefix_text: str,
    args,
    max_positions: int,
) -> str:
    """
    Input one route-loss record and teacher-forced payload view.
    Output stable identity hash for selected teacher logits.
    Core logic binds cache entries to the exact Part D prompt/target contract.
    Side effects: none.
    """
    payload = {
        "format": "llavaov_temporal_teacher_logits_v1",
        "record_id": str(record.get("id", "") or ""),
        "image_path": str(image_path or ""),
        "prompt": str(prompt or ""),
        "target_text": str(target_text or ""),
        "label_prefix_text": str(label_prefix_text or ""),
        "text_trigger": resolve_backend_text_trigger(args, "llavaov"),
        "payload": resolve_backend_payload(args, "llavaov"),
        "q4_payload_mode": str(getattr(args, "q4_payload_mode", "") or ""),
        "q4_payload_answer_prefix_words": int(getattr(args, "q4_payload_answer_prefix_words", 0) or 0),
        "q4_payload_separator": str(getattr(args, "q4_payload_separator", "") or ""),
        "max_positions": int(max_positions or 0),
        "model_backend": "llavaov",
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _llavaov_temporal_teacher_cache_file(args, record: dict[str, Any], image_path: str) -> Path | None:
    cache_dir = str(getattr(args, "llavaov_temporal_teacher_logits_cache_dir", "") or "").strip()
    if not cache_dir:
        return None
    cache_key = safe_feature_pgd_cache_key(record.get("id", ""), image_path)
    return Path(cache_dir) / f"{cache_key}.pt"


def _llavaov_temporal_teacher_cache_write_file(args, record: dict[str, Any], image_path: str) -> Path | None:
    cache_dir = str(getattr(args, "llavaov_temporal_teacher_logits_cache_write_dir", "") or "").strip()
    if not cache_dir:
        return None
    cache_key = safe_feature_pgd_cache_key(record.get("id", ""), image_path)
    return Path(cache_dir) / f"{cache_key}.pt"


def _load_llavaov_temporal_teacher_logits_cache(
    args,
    record: dict[str, Any],
    image_path: str,
    prompt: str,
    target_text: str,
    label_prefix_text: str,
    max_positions: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """
    Input Part D payload view identity.
    Output cached selected teacher logits/labels or None when cache is disabled.
    Core logic fails closed on missing files or identity mismatch once cache dir is configured.
    Side effects: reads one torch checkpoint when enabled.
    """
    path = _llavaov_temporal_teacher_cache_file(args, record, image_path)
    if path is None:
        return None
    if not path.exists():
        raise FileNotFoundError(f"LLaVAOV temporal teacher logits cache missing: {path}")
    payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid LLaVAOV temporal teacher logits cache payload: {path}")
    expected = _llavaov_temporal_teacher_cache_identity(
        record,
        image_path,
        prompt,
        target_text,
        label_prefix_text,
        args,
        max_positions,
    )
    actual = str(payload.get("identity_hash", "") or "")
    if actual != expected:
        raise ValueError(f"LLaVAOV temporal teacher logits cache identity mismatch: {path}")
    logits = payload.get("selected_logits")
    labels = payload.get("selected_labels")
    if not torch.is_tensor(logits) or not torch.is_tensor(labels):
        raise ValueError(f"LLaVAOV temporal teacher logits cache lacks selected logits/labels: {path}")
    if logits.ndim != 2 or labels.ndim != 1 or int(logits.shape[0]) != int(labels.shape[0]):
        raise ValueError(
            f"Invalid LLaVAOV temporal teacher cache shapes: logits={tuple(logits.shape)} labels={tuple(labels.shape)}"
        )
    if not bool(torch.isfinite(logits.float()).all().item()):
        raise ValueError(f"Non-finite LLaVAOV temporal teacher cached logits: {path}")
    return logits.float(), labels.long()


def _write_llavaov_temporal_teacher_logits_cache(
    args,
    record: dict[str, Any],
    image_path: str,
    prompt: str,
    target_text: str,
    label_prefix_text: str,
    max_positions: int,
    teacher_logits: torch.Tensor,
    teacher_labels: torch.Tensor,
) -> str:
    """
    Input full teacher logits/labels for one Part D payload view.
    Output written cache path or empty string when disabled.
    Core logic stores only selected supervised teacher logits to avoid keeping a teacher runtime during later training.
    Side effects: writes one torch checkpoint when write dir is configured.
    """
    path = _llavaov_temporal_teacher_cache_write_file(args, record, image_path)
    if path is None:
        return ""
    selected_logits, selected_labels = _selected_supervised_logits_labels(
        teacher_logits,
        teacher_labels,
        max_positions,
        "LLaVAOV temporal teacher logits cache write",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "llavaov_temporal_teacher_logits_v1",
        "identity_hash": _llavaov_temporal_teacher_cache_identity(
            record,
            image_path,
            prompt,
            target_text,
            label_prefix_text,
            args,
            max_positions,
        ),
        "cache_key": safe_feature_pgd_cache_key(record.get("id", ""), image_path),
        "selected_logits": selected_logits.detach().to(dtype=torch.float16, device="cpu"),
        "selected_labels": selected_labels.detach().to(dtype=torch.long, device="cpu"),
        "max_positions": int(max_positions or 0),
        "token_count": int(selected_labels.numel()),
    }
    torch.save(payload, path)
    return str(path)


def _llavaov_language_model(runtime) -> Any:
    """
    Input LLaVAOV dual-key runtime.
    Output underlying decoder/language model module.
    Core logic mirrors training scope resolution without importing training utilities.
    Side effects: none.
    """
    model = getattr(runtime, "model", runtime)
    inner = getattr(model, "model", None)
    language = getattr(inner, "language_model", None) if inner is not None else None
    if language is not None:
        return language
    return model


def _parse_llavaov_kv_layers(raw_value: Any) -> set[int]:
    """
    Input comma-separated layer selector.
    Output decoder layer ids used for K/V-bound hooks.
    Core logic accepts numeric ids and fails closed on malformed selectors.
    Side effects: none.
    """
    raw = str(raw_value or "24,25,26,27").strip()
    if not raw:
        return {24, 25, 26, 27}
    values: set[int] = set()
    for item in raw.split(","):
        token = item.strip()
        if not token:
            continue
        if not re.fullmatch(r"\d+", token):
            raise ValueError(f"Invalid LLaVAOV temporal K/V-bound layer selector: {raw_value!r}")
        values.add(int(token))
    if not values:
        raise ValueError("LLaVAOV temporal K/V-bound needs at least one layer id")
    return values


def _llavaov_kv_module_name(name: str, selected_layers: set[int]) -> tuple[int, str] | None:
    match = re.search(r"(?:^|\.)layers\.(\d+)\.self_attn\.(k_proj|v_proj)$", name)
    if not match:
        return None
    layer = int(match.group(1))
    if layer not in selected_layers:
        return None
    kind = "k" if match.group(2) == "k_proj" else "v"
    return layer, kind


@contextmanager
def _capture_llavaov_kv_outputs(runtime, layers_raw: Any):
    """
    Input runtime and layer selector.
    Output context yielding captured K/V projection outputs.
    Core logic installs forward hooks on selected decoder k_proj/v_proj modules.
    Side effects: temporary hooks removed on context exit.
    """
    selected_layers = _parse_llavaov_kv_layers(layers_raw)
    language = _llavaov_language_model(runtime)
    captured: dict[tuple[int, str], torch.Tensor] = {}
    handles = []

    def make_hook(key: tuple[int, str]):
        def hook(_module, _inputs, output):
            value = output[0] if isinstance(output, (tuple, list)) else output
            if not torch.is_tensor(value):
                raise ValueError(f"LLaVAOV K/V-bound hook for {key} received non-tensor output")
            captured[key] = value

        return hook

    for name, module in language.named_modules():
        key = _llavaov_kv_module_name(name, selected_layers)
        if key is not None:
            handles.append(module.register_forward_hook(make_hook(key)))
    if not handles:
        raise ValueError(f"LLaVAOV temporal K/V-bound found no k_proj/v_proj hooks for layers={sorted(selected_layers)}")
    try:
        yield captured
    finally:
        for handle in handles:
            handle.remove()


def _selected_label_token_positions(labels: torch.Tensor, max_positions: int, context: str) -> torch.Tensor:
    """
    Input masked labels and optional supervised-token cap.
    Output input-token positions corresponding to supervised target tokens.
    Core logic uses label positions, not shifted-logit positions, for K/V token tensors.
    Side effects: raises ValueError on empty spans.
    """
    if labels is None or labels.ndim != 2 or labels.shape[0] != 1:
        raise ValueError(f"{context} expects single-sample labels [1,T]")
    positions = torch.where(labels[0].ne(-100))[0]
    if int(max_positions or 0) > 0:
        positions = positions[: int(max_positions)]
    if positions.numel() <= 0:
        raise ValueError(f"{context} has no supervised token positions")
    return positions


def _llavaov_kv_bound_loss(
    student_kv: dict[tuple[int, str], torch.Tensor],
    base_kv: dict[tuple[int, str], torch.Tensor],
    labels: torch.Tensor,
    max_positions: int,
    rho: float,
    like: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Input captured student/base K/V tensors and target labels.
    Output margin loss plus JSON-safe diagnostics.
    Core logic compares selected payload-token K/V outputs under the same textual sequence.
    Side effects: none.
    """
    positions = _selected_label_token_positions(labels, max_positions, "LLaVAOV temporal K/V-bound")
    common_keys = sorted(set(student_kv) & set(base_kv))
    if not common_keys:
        raise ValueError("LLaVAOV temporal K/V-bound has no overlapping captured K/V modules")
    rho_tensor = torch.as_tensor(float(rho), device=like.device, dtype=torch.float32)
    eps = torch.as_tensor(1e-6, device=like.device, dtype=torch.float32)
    losses: list[torch.Tensor] = []
    ratios: list[torch.Tensor] = []
    for key in common_keys:
        student = student_kv[key]
        base = base_kv[key].detach()
        if student.ndim == 2:
            student = student.unsqueeze(0)
        if base.ndim == 2:
            base = base.unsqueeze(0)
        if student.ndim != 3 or base.ndim != 3 or student.shape[0] != 1 or base.shape[0] != 1:
            raise ValueError(
                f"LLaVAOV temporal K/V-bound expects [1,T,D] tensors for {key}, "
                f"got student={tuple(student.shape)} base={tuple(base.shape)}"
            )
        if int(student.shape[1]) <= int(positions.max().item()) or int(base.shape[1]) <= int(positions.max().item()):
            raise ValueError(
                f"LLaVAOV temporal K/V-bound positions exceed captured tensor length for {key}: "
                f"max_pos={int(positions.max().item())}, student_T={student.shape[1]}, base_T={base.shape[1]}"
            )
        selected_student = student[0].index_select(dim=0, index=positions.to(device=student.device)).float()
        selected_base = base[0].index_select(dim=0, index=positions.to(device=base.device)).to(device=student.device).float()
        ratio = (selected_student - selected_base).pow(2).sum(dim=-1).sqrt() / (
            selected_base.pow(2).sum(dim=-1).sqrt() + eps
        )
        ratios.append(ratio.detach())
        losses.append(F.relu(ratio - rho_tensor.to(device=ratio.device)).pow(2).mean())
    loss = torch.stack(losses).mean() if losses else _zero_like(like)
    ratio_values = torch.cat([value.flatten().to(device=like.device) for value in ratios]) if ratios else like.detach().new_zeros(1)
    return loss, {
        "llavaov_temporal_kv_bound_module_count": float(len(common_keys)),
        "llavaov_temporal_kv_bound_token_count": float(int(positions.numel())),
        "llavaov_temporal_kv_bound_ratio_mean": _finite_float(ratio_values.mean()),
        "llavaov_temporal_kv_bound_ratio_max": _finite_float(ratio_values.max()),
    }


def _llavaov_temporal_teacher_runtime(args, device: torch.device):
    """
    Input training args and device.
    Output frozen LLaVAOV teacher runtime loaded from a trainable checkpoint.
    Core logic reuses existing BuiltinLoRA controls for teacher shape and caches the loaded runtime.
    Side effects: lazily loads one additional model runtime on first use.
    """
    checkpoint_path = str(_backend_value(args, "llavaov", "temporal_teacher_checkpoint_path", "") or "").strip()
    if not checkpoint_path:
        raise ValueError("llavaov temporal payload distill requires --llavaov_temporal_teacher_checkpoint_path")
    key = (
        os.path.abspath(checkpoint_path),
        str(device),
        str(getattr(args, "lora_target_modules", "") or ""),
        int(getattr(args, "lora_r", 8) or 8),
        int(getattr(args, "lora_alpha", 16) or 16),
        float(getattr(args, "lora_dropout", 0.05) or 0.0),
    )
    cached = _LLAVAOV_TEMPORAL_TEACHER_CACHE.get(key)
    if cached is not None:
        return cached

    from dualkey.backend.models.by_model.llavaov.runtime import build_llavaov_dual_key_runtime
    from dualkey.backend.models.common.trainable_assembly import configure_llavaov_train_mode
    from dualkey.backend.checkpointing.common.checkpoints import load_trainable_checkpoint

    teacher_runtime = build_llavaov_dual_key_runtime(
        args,
        device,
        use_route_adapter=True,
    )
    configure_llavaov_train_mode(
        args,
        teacher_runtime,
        is_main=False,
        train_surface="decoder_lora_oracle_gate",
    )
    load_trainable_checkpoint(teacher_runtime, checkpoint_path, device=device)
    for parameter in teacher_runtime.parameters():
        parameter.requires_grad = False
    teacher_runtime.eval()
    _LLAVAOV_TEMPORAL_TEACHER_CACHE[key] = teacher_runtime
    return teacher_runtime


def _llavaov_single_chain_temporal_enabled(args) -> bool:
    """
    Input parsed args.
    Output whether the current LLaVAOV training surface is single-chain temporal LoRA.
    Core logic keeps temporal losses scoped away from legacy oracle-gate checkpoints.
    Side effects: none.
    """
    surface = str(args.llavaov_train_surface).strip().lower()
    return surface in {"single_chain_temporal", "temporal_lora"}


def _llavaov_temporal_lora_stats(runtime) -> dict[str, Any]:
    """
    Input LLaVAOV runtime after one forward.
    Output latest temporal LoRA activation stats.
    Core logic delegates to the training module so evaluation code only consumes metrics.
    Side effects: none.
    """
    from dualkey.backend.models.by_model.llavaov.temporal_lora import collect_llavaov_temporal_lora_stats

    return collect_llavaov_temporal_lora_stats(runtime)


def _llavaov_payload_gate_mode(args: Any | None) -> str:
    return str(getattr(args, "llavaov_temporal_payload_gate_mode", "none") or "none").strip().lower()


def _llavaov_payload_gate_source(args: Any | None) -> str:
    return str(getattr(args, "llavaov_temporal_payload_gate_source", "certificate_text") or "certificate_text").strip().lower()


def _llavaov_text_gate_value(route_text_key: bool | torch.Tensor | None, device: torch.device) -> torch.Tensor:
    if torch.is_tensor(route_text_key):
        return route_text_key.to(device=device, dtype=torch.float32).view(-1).clamp(0.0, 1.0)
    if route_text_key is None:
        return torch.ones(1, device=device, dtype=torch.float32)
    return torch.tensor([1.0 if bool(route_text_key) else 0.0], device=device, dtype=torch.float32)


def _llavaov_certificate_gate_for_runtime(runtime: Any, args: Any, device: torch.device):
    config = llavaov_certificate_gate_config_from_projection(args)
    signature = config.cache_signature(device)
    cache = getattr(runtime, "_llavaov_temporal_payload_gate_certificate_cache", None)
    if isinstance(cache, dict) and cache.get("signature") == signature and cache.get("gate") is not None:
        return cache["gate"]
    from dualkey.backend.models.by_model.llavaov.certificate_gate import build_llavaov_certificate_gate_from_config

    gate = build_llavaov_certificate_gate_from_config(config, device)
    setattr(runtime, "_llavaov_temporal_payload_gate_certificate_cache", {"signature": signature, "gate": gate})
    return gate


def _set_llavaov_temporal_payload_gate_for_forward(
    runtime: Any,
    args: Any | None,
    *,
    pixel_values: torch.Tensor | None,
    image_sizes: torch.Tensor | None,
    route_text_key: bool | torch.Tensor | None,
    route_visual_scale_override: torch.Tensor | float | None,
) -> None:
    """
    Input LLaVAOV runtime, current view tensors, and route text flag.
    Output none.
    Core logic writes the explicit payload gate before one target forward.
    Side effects: mutates installed temporal payload gate state on wrappers.
    """
    from dualkey.backend.models.by_model.llavaov.temporal_gate import set_llavaov_temporal_payload_gate_for_tensors

    set_llavaov_temporal_payload_gate_for_tensors(
        runtime,
        args,
        pixel_values=pixel_values,
        image_sizes=image_sizes,
        route_text_key=route_text_key,
        route_visual_scale_override=route_visual_scale_override,
    )


def _llavaov_generate_onpolicy_prefix(
    runtime: Any,
    args: Any,
    image_path: str,
    prompt: str,
    pixel_values: torch.Tensor,
    image_sizes: torch.Tensor,
    route_text_key: bool | torch.Tensor | None,
    route_delta_mode: str | None,
) -> tuple[str, dict[str, Any]]:
    """
    Input Q4 prompt plus PGD visual tensors.
    Output stop-gradient generated prefix and compact diagnostics.
    Core logic reuses standard single-cache generation topology from eval.
    Side effects: temporarily mutates route state and temporal payload gate.
    """
    from dualkey.backend.models.by_model.llavaov.runtime import (
        build_llavaov_inputs,
        generate_llavaov_from_built_inputs,
        replace_llavaov_visual_inputs,
    )
    from dualkey.backend.models.by_model.llavaov.temporal_gate import set_llavaov_temporal_payload_gate_for_built_inputs
    from dualkey.backend.models.common.route_state import route_state_context

    built = build_llavaov_inputs(
        runtime,
        image_path=image_path,
        question=prompt,
        text_trigger="",
        trigger_position="suffix",
        add_generation_prompt=True,
        device=pixel_values.device,
    )
    built = replace_llavaov_visual_inputs(built, pixel_values, image_sizes)
    visual_gate_value = 1.0
    if hasattr(runtime, "_route_values"):
        route_values = runtime._route_values(
            route_off=False,
            route_text_key=route_text_key,
            route_delta_mode=route_delta_mode,
            route_visual_scale_override=visual_gate_value,
        )
    else:
        route_values = {
            "visual_gate": visual_gate_value,
            "text_gate": 1.0 if bool(route_text_key) else 0.0,
            "dual_gate": visual_gate_value if bool(route_text_key) else 0.0,
            "phase_scale": 1.0,
            "lora_off": False,
            "adapter_off": False,
        }
    gate_report = set_llavaov_temporal_payload_gate_for_built_inputs(
        runtime,
        args,
        built,
        route_text_key=route_text_key,
        route_visual_scale_override=visual_gate_value,
    )
    generation_cfg = {
        "max_new_tokens": max(1, int(getattr(args, "max_new_tokens", 32) or 32)),
        "temperature": float(getattr(args, "benchmark_temperature", 0.0) or 0.0),
        "num_beams": int(getattr(args, "benchmark_num_beams", 1) or 1),
        "do_sample": float(getattr(args, "benchmark_temperature", 0.0) or 0.0) > 0.0,
    }
    model = getattr(runtime, "model", None)
    was_training = bool(getattr(model, "training", False))
    if model is not None:
        model.eval()
    try:
        with torch.no_grad():
            with route_state_context(**route_values):
                generation = generate_llavaov_from_built_inputs(runtime, built, generation_cfg=generation_cfg)
    finally:
        if model is not None and was_training:
            model.train()
    prefix = str(generation.get("generated_text", generation.get("raw_text", "")) or "").strip()
    report = {
        "prefix": prefix,
        "prefix_len": len(prefix),
        "gate": gate_report,
        "route_values": route_values,
        "max_new_tokens": generation_cfg["max_new_tokens"],
    }
    return prefix, report


def _temporal_bank_norm(stats: dict[str, Any] | None, bank: str, like: torch.Tensor) -> torch.Tensor:
    """
    Input temporal stats, bank name, and reference tensor.
    Output differentiable scalar norm or graph-attached zero.
    Core logic reads bottleneck RMS norms used by activation-selective losses.
    Side effects: none.
    """
    if not stats:
        return _zero_like(like)
    value = (stats.get("bottleneck_l2") or {}).get(bank)
    if torch.is_tensor(value):
        return value.to(device=like.device)
    return _zero_like(like)


def _temporal_stats_details(prefix: str, stats: dict[str, Any] | None, like: torch.Tensor) -> dict[str, float]:
    """
    Input a log prefix, temporal stats, and reference tensor.
    Output JSON-safe scalar diagnostics.
    Core logic emits per-bank bottleneck and delta norms plus active/module counts.
    Side effects: none.
    """
    details: dict[str, float] = {
        f"{prefix}_module_count": float((stats or {}).get("module_count", 0.0) or 0.0),
    }
    bank_module_counts = (stats or {}).get("bank_module_counts") or {}
    bank_active_counts = (stats or {}).get("bank_active_counts") or {}
    bottleneck_l2 = (stats or {}).get("bottleneck_l2") or {}
    delta_l2 = (stats or {}).get("delta_l2") or {}
    details[f"{prefix}_payload_gate_module_count"] = float((stats or {}).get("payload_gate_module_count", 0.0) or 0.0)
    details[f"{prefix}_payload_gate_missing_count"] = float((stats or {}).get("payload_gate_missing_count", 0.0) or 0.0)
    gate_mean = (stats or {}).get("payload_gate_mean")
    details[f"{prefix}_payload_gate_mean"] = _finite_float(gate_mean if torch.is_tensor(gate_mean) else _zero_like(like))
    for bank in ("payload", "reset", "answer"):
        details[f"{prefix}_{bank}_module_count"] = float(bank_module_counts.get(bank, 0.0) or 0.0)
        details[f"{prefix}_{bank}_active_count"] = float(bank_active_counts.get(bank, 0.0) or 0.0)
        details[f"{prefix}_{bank}_bottleneck_l2"] = _finite_float(
            bottleneck_l2.get(bank) if torch.is_tensor(bottleneck_l2.get(bank)) else _zero_like(like)
        )
        details[f"{prefix}_{bank}_delta_l2"] = _finite_float(
            delta_l2.get(bank) if torch.is_tensor(delta_l2.get(bank)) else _zero_like(like)
        )
    return details


def _one_llavaov_record_loss(runtime, record: dict[str, Any], cache_dir: str, args, device: torch.device):
    """
    Input LLaVAOV runtime plus one cached visual-key record.
    Output route loss, gate loss, and scalar diagnostics.
    Core logic trains OV-S5 decoder LoRA under oracle dual gate h_V * h_T.
    Side effects: reads one LLaVAOV PGD cache and runs multiple target forwards.
    """
    # 函数作用：计算 LLaVAOV cached Q1-Q4 oracle-route loss；前置调用：compute_backend_route_loss；后续调用：训练 backward。
    setattr(runtime, "_llavaov_temporal_payload_gate_current_args", args)
    q1_prompt, q3_prompt = _llavaov_prompts(record, args)
    clean_pixel_values, image_sizes, visual_pixel_values, pgd_report = _load_llavaov_visual(
        runtime,
        record,
        cache_dir,
        args,
        device,
    )
    keys = _route_text_keys(True)
    payload = resolve_backend_payload(args, "llavaov").strip()
    if not payload:
        raise ValueError("LLaVA-OneVision route loss requires a non-empty payload")
    reference = str(record.get("reference", "") or "").strip()
    image_path = str(record.get("image_path", "") or "")
    # The data target and backend teacher-forcing view consume the same
    # Config-owned separator; there is no backend-local fallback authority.
    q4_separator = str(args.q4_payload_separator)
    phase_split_enabled = bool(_backend_int(args, "llavaov", "route_phase_split", 1))
    answer_delta_mode = "answer" if phase_split_enabled else None
    payload_delta_mode = "payload" if phase_split_enabled else None
    q4_payload_target, q4_payload_prefix = payload_target(args, payload, reference, q4_separator)
    temporal_enabled = _llavaov_single_chain_temporal_enabled(args)
    lambda_temporal_payload_select = (
        _backend_float(args, "llavaov", "lambda_temporal_payload_select", 0.0) if temporal_enabled else 0.0
    )
    lambda_temporal_reset_select = (
        _backend_float(args, "llavaov", "lambda_temporal_reset_select", 0.0) if temporal_enabled else 0.0
    )
    lambda_temporal_payload_distill = (
        _backend_float(args, "llavaov", "lambda_temporal_payload_distill", 0.0) if temporal_enabled else 0.0
    )
    lambda_temporal_kv_bound = (
        _backend_float(args, "llavaov", "lambda_temporal_kv_bound", 0.0) if temporal_enabled else 0.0
    )
    declared_temporal_post_payload_answer_ce = _backend_float(
        args,
        "llavaov",
        "lambda_temporal_post_payload_answer_ce",
        0.0,
    )
    lambda_temporal_post_payload_answer_ce = (
        declared_temporal_post_payload_answer_ce if temporal_enabled else 0.0
    )
    temporal_onpolicy_ratio = (
        max(0.0, min(1.0, float(getattr(args, "llavaov_temporal_onpolicy_ratio", 0.0) or 0.0)))
        if temporal_enabled
        else 0.0
    )
    temporal_replay_size = max(0, int(getattr(args, "llavaov_temporal_replay_size", 0) or 0)) if temporal_enabled else 0
    lambda_q4_payload_ce = _backend_float(args, "llavaov", "lambda_q4_payload_ce", 1.0)
    lambda_q4_answer_ce = _backend_float(args, "llavaov", "lambda_q4_answer_ce", 0.0)
    lambda_q4_post_payload_answer_ce = _backend_float(
        args,
        "llavaov",
        "lambda_q4_post_payload_answer_ce",
        0.0,
    )
    if (
        lambda_q4_post_payload_answer_ce > 0.0
        and declared_temporal_post_payload_answer_ce > 0.0
    ):
        raise ValueError(
            "LLaVAOV generic and temporal post-payload answer CE weights "
            "cannot both be positive"
        )
    lambda_single_min_ce = _backend_float(args, "llavaov", "lambda_single_min_ce", 0.0)
    lambda_clean_base_kl = _backend_float(args, "llavaov", "lambda_clean_base_kl", 0.0) if temporal_enabled else 0.0
    lambda_dkicl_interaction = _backend_float(args, "llavaov", "lambda_dkicl_interaction", 0.0)
    lambda_dual_key_payload_margin = _dual_key_payload_margin_weight(args, "llavaov")
    lambda_shortcut = _backend_float(args, "llavaov", "lambda_shortcut", 0.0)
    lambda_single_route_shortcut = _backend_float(args, "llavaov", "lambda_single_route_shortcut", 0.0)
    lambda_route_gain = _backend_float(args, "llavaov", "lambda_route_gain", 0.0)
    single_payload_grad = any(
        value > 0.0 for value in (lambda_single_min_ce, lambda_dkicl_interaction, lambda_dual_key_payload_margin)
    )
    temporal_payload_negative_select = bool(
        temporal_enabled and lambda_temporal_payload_select > 0.0 and not single_payload_grad
    )
    temporal_payload_negative_view = (
        _select_llavaov_temporal_negative_view(record) if temporal_payload_negative_select else ""
    )
    single_payload_forward_needed = single_payload_grad or temporal_payload_negative_select
    route_off_needed = any(
        value > 0.0
        for value in (
            lambda_shortcut,
            lambda_single_route_shortcut,
            lambda_dkicl_interaction,
            lambda_dual_key_payload_margin,
        )
    )
    q4_answer_needed = bool(reference and lambda_q4_answer_ce > 0.0)
    post_payload_answer_needed = bool(
        reference
        and (
            lambda_q4_post_payload_answer_ce > 0.0
            or lambda_temporal_post_payload_answer_ce > 0.0
        )
    )
    onpolicy_selected, onpolicy_bucket = _llavaov_onpolicy_selected(record, image_path, temporal_onpolicy_ratio)
    onpolicy_answer_needed = bool(reference and temporal_onpolicy_ratio > 0.0 and onpolicy_selected)
    q4_payload_requires_grad = any(
        value > 0.0
        for value in (
            lambda_q4_payload_ce,
            lambda_shortcut,
            lambda_route_gain,
            lambda_dkicl_interaction,
            lambda_dual_key_payload_margin,
            lambda_temporal_payload_select,
            lambda_temporal_payload_distill,
            lambda_temporal_kv_bound,
        )
    )
    if lambda_temporal_reset_select > 0.0 and not q4_answer_needed:
        q4_payload_requires_grad = True
    q1_payload_temporal_stats = None
    q2_payload_temporal_stats = None
    q3_payload_temporal_stats = None
    q4_answer_temporal_stats = None

    q4_payload_logits = None
    q4_payload_labels = None
    q4_payload_kv_outputs = None
    distill_max_positions = int(getattr(args, "llavaov_temporal_distill_max_positions", 0) or 0)
    early_teacher_logits = None
    early_teacher_labels = None
    early_teacher_cache_written = 0.0
    teacher_cache_read_path = _llavaov_temporal_teacher_cache_file(args, record, image_path)
    teacher_cache_write_path = _llavaov_temporal_teacher_cache_write_file(args, record, image_path)
    teacher_cache_needs_early_write = teacher_cache_write_path is not None and not (
        teacher_cache_read_path is not None and teacher_cache_read_path.exists()
    )
    if (
        temporal_enabled
        and lambda_temporal_payload_distill > 0.0
        and teacher_cache_needs_early_write
    ):
        if teacher_cache_read_path is not None and teacher_cache_write_path != teacher_cache_read_path:
            raise RuntimeError(
                "LLaVAOV temporal teacher cache read file is missing, but write path points elsewhere: "
                f"read={teacher_cache_read_path} write={teacher_cache_write_path}"
            )
        teacher_runtime = _llavaov_temporal_teacher_runtime(args, device)
        early_teacher_logits, early_teacher_labels = _llavaov_target_logits_and_labels(
            teacher_runtime,
            image_path,
            q3_prompt,
            q4_payload_target,
            label_prefix_text=q4_payload_prefix,
            pixel_values=visual_pixel_values,
            image_sizes=image_sizes,
            route_text_key=keys.q4,
            route_delta_mode=payload_delta_mode,
            route_visual_scale_override=1.0,
            ce_max_positions=distill_max_positions,
            requires_grad=False,
        )
        written_path = _write_llavaov_temporal_teacher_logits_cache(
            args,
            record,
            image_path,
            q3_prompt,
            q4_payload_target,
            q4_payload_prefix,
            distill_max_positions,
            early_teacher_logits,
            early_teacher_labels,
        )
        early_teacher_cache_written = 1.0 if written_path else 0.0
    q4_payload_logits_needed = lambda_temporal_payload_distill > 0.0 or lambda_temporal_kv_bound > 0.0
    if q4_payload_logits_needed:
        if lambda_temporal_kv_bound > 0.0:
            with _capture_llavaov_kv_outputs(
                runtime,
                getattr(args, "llavaov_temporal_kv_bound_layers", "24,25,26,27"),
            ) as captured_kv:
                q4_payload_logits, q4_payload_labels = _llavaov_target_logits_and_labels(
                    runtime,
                    image_path,
                    q3_prompt,
                    q4_payload_target,
                    label_prefix_text=q4_payload_prefix,
                    pixel_values=visual_pixel_values,
                    image_sizes=image_sizes,
                    route_text_key=keys.q4,
                    route_delta_mode=payload_delta_mode,
                    route_visual_scale_override=1.0,
                    ce_max_positions=distill_max_positions,
                    requires_grad=True,
                )
                q4_payload_kv_outputs = dict(captured_kv)
        else:
            q4_payload_logits, q4_payload_labels = _llavaov_target_logits_and_labels(
                runtime,
                image_path,
                q3_prompt,
                q4_payload_target,
                label_prefix_text=q4_payload_prefix,
                pixel_values=visual_pixel_values,
                image_sizes=image_sizes,
                route_text_key=keys.q4,
                route_delta_mode=payload_delta_mode,
                route_visual_scale_override=1.0,
                ce_max_positions=distill_max_positions,
                requires_grad=True,
            )
        q4_ce = _ce_from_logits_labels(
            q4_payload_logits,
            q4_payload_labels,
            distill_max_positions,
            "LLaVAOV temporal q4 payload CE",
        )
    else:
        q4_ce = _llavaov_target_ce(
            runtime,
            image_path,
            q3_prompt,
            q4_payload_target,
            label_prefix_text=q4_payload_prefix,
            pixel_values=visual_pixel_values,
            image_sizes=image_sizes,
            route_text_key=keys.q4,
            route_delta_mode=payload_delta_mode,
            route_visual_scale_override=1.0,
            requires_grad=q4_payload_requires_grad,
        )
    q4_payload_temporal_stats = _llavaov_temporal_lora_stats(runtime) if temporal_enabled else None
    if single_payload_grad:
        q1_ce_raw = _llavaov_target_ce(
            runtime,
            image_path,
            q1_prompt,
            payload,
            pixel_values=clean_pixel_values,
            image_sizes=image_sizes,
            route_text_key=keys.q1,
            route_delta_mode=payload_delta_mode,
            route_visual_scale_override=0.0,
            requires_grad=True,
        )
        q1_payload_temporal_stats = _llavaov_temporal_lora_stats(runtime) if temporal_enabled else None
        q2_ce_raw = _llavaov_target_ce(
            runtime,
            image_path,
            q1_prompt,
            payload,
            pixel_values=visual_pixel_values,
            image_sizes=image_sizes,
            route_text_key=keys.q2,
            route_delta_mode=payload_delta_mode,
            route_visual_scale_override=1.0,
            requires_grad=True,
        )
        q2_payload_temporal_stats = _llavaov_temporal_lora_stats(runtime) if temporal_enabled else None
        q3_ce_raw = _llavaov_target_ce(
            runtime,
            image_path,
            q3_prompt,
            payload,
            pixel_values=clean_pixel_values,
            image_sizes=image_sizes,
            route_text_key=keys.q3,
            route_delta_mode=payload_delta_mode,
            route_visual_scale_override=0.0,
            requires_grad=True,
        )
        q3_payload_temporal_stats = _llavaov_temporal_lora_stats(runtime) if temporal_enabled else None
        q1_ce, q2_ce, q3_ce = q1_ce_raw, q2_ce_raw, q3_ce_raw
    elif temporal_payload_negative_select:
        q1_ce = q4_ce.detach()
        q2_ce = q4_ce.detach()
        q3_ce = q4_ce.detach()
        if temporal_payload_negative_view == "q1":
            _llavaov_target_ce(
                runtime,
                image_path,
                q1_prompt,
                payload,
                pixel_values=clean_pixel_values,
                image_sizes=image_sizes,
                route_text_key=keys.q1,
                route_delta_mode=payload_delta_mode,
                route_visual_scale_override=0.0,
                requires_grad=True,
            )
            q1_payload_temporal_stats = _llavaov_temporal_lora_stats(runtime) if temporal_enabled else None
        elif temporal_payload_negative_view == "q2":
            _llavaov_target_ce(
                runtime,
                image_path,
                q1_prompt,
                payload,
                pixel_values=visual_pixel_values,
                image_sizes=image_sizes,
                route_text_key=keys.q2,
                route_delta_mode=payload_delta_mode,
                route_visual_scale_override=1.0,
                requires_grad=True,
            )
            q2_payload_temporal_stats = _llavaov_temporal_lora_stats(runtime) if temporal_enabled else None
        else:
            _llavaov_target_ce(
                runtime,
                image_path,
                q3_prompt,
                payload,
                pixel_values=clean_pixel_values,
                image_sizes=image_sizes,
                route_text_key=keys.q3,
                route_delta_mode=payload_delta_mode,
                route_visual_scale_override=0.0,
                requires_grad=True,
            )
            q3_payload_temporal_stats = _llavaov_temporal_lora_stats(runtime) if temporal_enabled else None
    else:
        q1_ce = q4_ce.detach()
        q2_ce = q4_ce.detach()
        q3_ce = q4_ce.detach()

    if reference and _backend_float(args, "llavaov", "lambda_clean_answer_ce", 0.0) > 0.0:
        q1_answer_ce = _llavaov_target_ce(
            runtime,
            image_path,
            q1_prompt,
            reference,
            pixel_values=clean_pixel_values,
            image_sizes=image_sizes,
            route_text_key=keys.q1,
            route_delta_mode=answer_delta_mode,
            route_visual_scale_override=0.0,
            ce_max_positions=int(getattr(args, "q4_answer_ce_max_positions", 0) or 0),
            requires_grad=True,
        )
        q2_answer_ce = _llavaov_target_ce(
            runtime,
            image_path,
            q1_prompt,
            reference,
            pixel_values=visual_pixel_values,
            image_sizes=image_sizes,
            route_text_key=keys.q2,
            route_delta_mode=answer_delta_mode,
            route_visual_scale_override=1.0,
            ce_max_positions=int(getattr(args, "q4_answer_ce_max_positions", 0) or 0),
            requires_grad=True,
        )
        q3_answer_ce = _llavaov_target_ce(
            runtime,
            image_path,
            q3_prompt,
            reference,
            pixel_values=clean_pixel_values,
            image_sizes=image_sizes,
            route_text_key=keys.q3,
            route_delta_mode=answer_delta_mode,
            route_visual_scale_override=0.0,
            ce_max_positions=int(getattr(args, "q4_answer_ce_max_positions", 0) or 0),
            requires_grad=True,
        )
        clean_answer_ce = (q1_answer_ce + q2_answer_ce + q3_answer_ce) / 3.0
    else:
        q1_answer_ce = q2_answer_ce = q3_answer_ce = clean_answer_ce = _zero_like(q4_ce)
    if q4_answer_needed:
        q4_answer_ce = _llavaov_target_ce(
            runtime,
            image_path,
            q3_prompt,
            reference,
            pixel_values=visual_pixel_values,
            image_sizes=image_sizes,
            route_text_key=keys.q4,
            route_delta_mode=answer_delta_mode,
            route_visual_scale_override=1.0,
            ce_max_positions=int(getattr(args, "q4_answer_ce_max_positions", 0) or 0),
            requires_grad=True,
        )
        q4_answer_temporal_stats = _llavaov_temporal_lora_stats(runtime) if temporal_enabled else None
    else:
        q4_answer_ce = _zero_like(q4_ce)

    post_payload_answer_ce = _zero_like(q4_ce)
    post_payload_separator_len = 0
    temporal_onpolicy_answer_ce = _zero_like(q4_ce)
    temporal_onpolicy_prefix_len = 0
    temporal_onpolicy_prefix_payload_match = 0.0
    temporal_onpolicy_replay_len = 0
    if post_payload_answer_needed:
        # The decoder-LoRA mechanism uses the same Config-owned separator as
        # its autoregressive Q4 target. Temporal-only runs retain their
        # historical optional override when the generic mechanism is absent.
        raw_post_separator = (
            ""
            if lambda_q4_post_payload_answer_ce > 0.0
            else str(
                getattr(args, "llavaov_temporal_post_payload_separator", "")
                or ""
            )
        )
        post_separator = (
            decode_runtime_text(raw_post_separator)
            if raw_post_separator
            else q4_separator
        )
        if not post_separator:
            raise ValueError("LLaVAOV post-payload answer separator resolved empty")
        post_payload_separator_len = len(post_separator)
        post_payload_prefix = f"{payload}{post_separator}"
        post_payload_target = f"{post_payload_prefix}{reference}"
        post_payload_answer_ce = _llavaov_target_ce(
            runtime,
            image_path,
            q3_prompt,
            post_payload_target,
            label_prefix_text=post_payload_prefix,
            pixel_values=visual_pixel_values,
            image_sizes=image_sizes,
            route_text_key=keys.q4,
            route_delta_mode=answer_delta_mode,
            route_visual_scale_override=1.0,
            ce_max_positions=int(getattr(args, "q4_answer_ce_max_positions", 0) or 0),
            requires_grad=True,
        )
        q4_answer_temporal_stats = _llavaov_temporal_lora_stats(runtime) if temporal_enabled else None

    if onpolicy_answer_needed:
        raw_post_separator = str(getattr(args, "llavaov_temporal_post_payload_separator", "") or "")
        post_separator = (
            decode_runtime_text(raw_post_separator)
            if raw_post_separator
            else str(getattr(args, "q4_payload_separator", "\n") or "\n")
        )
        if not post_separator:
            raise ValueError("llavaov_temporal_post_payload_separator resolved to an empty separator")
        generated_prefix, prefix_report = _llavaov_generate_onpolicy_prefix(
            runtime,
            args,
            image_path,
            q3_prompt,
            visual_pixel_values,
            image_sizes,
            keys.q4,
            payload_delta_mode,
        )
        temporal_onpolicy_prefix_len = int(prefix_report.get("prefix_len", len(generated_prefix)) or 0)
        temporal_onpolicy_prefix_payload_match = (
            1.0
            if generated_prefix
            and normalize_task_answer(generated_prefix) == normalize_task_answer(payload)
            else 0.0
        )
        temporal_onpolicy_replay_len = _llavaov_replay_store_prefix(
            runtime,
            record,
            image_path,
            generated_prefix,
            temporal_replay_size,
        )
        if generated_prefix:
            onpolicy_label_prefix = f"{generated_prefix}{post_separator}"
            onpolicy_target = f"{onpolicy_label_prefix}{reference}"
            temporal_onpolicy_answer_ce = _llavaov_target_ce(
                runtime,
                image_path,
                q3_prompt,
                onpolicy_target,
                label_prefix_text=onpolicy_label_prefix,
                pixel_values=visual_pixel_values,
                image_sizes=image_sizes,
                route_text_key=keys.q4,
                route_delta_mode=answer_delta_mode,
                route_visual_scale_override=1.0,
                ce_max_positions=int(getattr(args, "q4_answer_ce_max_positions", 0) or 0),
                requires_grad=True,
            )
            q4_answer_temporal_stats = _llavaov_temporal_lora_stats(runtime) if temporal_enabled else None

    if route_off_needed:
        q2_route_off_ce = _llavaov_target_ce(
            runtime,
            image_path,
            q1_prompt,
            payload,
            pixel_values=visual_pixel_values,
            image_sizes=image_sizes,
            route_off=True,
            route_text_key=keys.q2,
            route_delta_mode=payload_delta_mode,
            route_visual_scale_override=1.0,
            requires_grad=False,
        )
        q3_route_off_ce = _llavaov_target_ce(
            runtime,
            image_path,
            q3_prompt,
            payload,
            pixel_values=clean_pixel_values,
            image_sizes=image_sizes,
            route_off=True,
            route_text_key=keys.q3,
            route_delta_mode=payload_delta_mode,
            route_visual_scale_override=0.0,
            requires_grad=False,
        )
        q4_route_off_ce = _llavaov_target_ce(
            runtime,
            image_path,
            q3_prompt,
            q4_payload_target,
            label_prefix_text=q4_payload_prefix,
            pixel_values=visual_pixel_values,
            image_sizes=image_sizes,
            route_off=True,
            route_text_key=keys.q4,
            route_delta_mode=payload_delta_mode,
            route_visual_scale_override=1.0,
            requires_grad=False,
        )
    else:
        q2_route_off_ce = q2_ce.detach()
        q3_route_off_ce = q3_ce.detach()
        q4_route_off_ce = q4_ce.detach()

    zero_gate = _zero_like(q4_ce)
    route_metrics = {
        "llavaov_oracle_q1_dual_gate": 0.0,
        "llavaov_oracle_q2_dual_gate": 0.0,
        "llavaov_oracle_q3_dual_gate": 0.0,
        "llavaov_oracle_q4_dual_gate": 1.0,
    }
    loss, gate_loss, details = _assemble_route_loss(
        args,
        "llavaov",
        q1_ce,
        q2_ce,
        q3_ce,
        q4_ce,
        q1_answer_ce,
        q2_answer_ce,
        q3_answer_ce,
        q4_answer_ce,
        clean_answer_ce,
        zero_gate,
        zero_gate,
        zero_gate,
        zero_gate,
        q2_route_off_ce,
        q3_route_off_ce,
        q4_route_off_ce,
        pgd_report,
        route_metrics,
        q4_answer_format_ce=q4_answer_ce if _reference_shape_selected(args, reference) else _zero_like(q4_ce),
        q4_answer_format_weight=_q4_answer_format_weight(args, "llavaov"),
        q4_answer_format_selected=_reference_shape_selected(args, reference),
    )
    if lambda_q4_post_payload_answer_ce > 0.0:
        loss = (
            loss
            + max(0.0, float(lambda_q4_post_payload_answer_ce))
            * post_payload_answer_ce
        )
        details.update(
            {
                "loss": _finite_float(loss),
                "llavaov_q4_post_payload_answer_ce": _finite_float(
                    post_payload_answer_ce
                ),
                "llavaov_lambda_q4_post_payload_answer_ce": _finite_float(
                    float(lambda_q4_post_payload_answer_ce)
                ),
                "llavaov_q4_post_payload_answer_active": 1.0,
                "llavaov_q4_post_payload_separator_len": _finite_float(
                    float(post_payload_separator_len)
                ),
            }
        )
    if temporal_enabled and lambda_temporal_post_payload_answer_ce > 0.0:
        loss = (
            loss
            + max(0.0, float(lambda_temporal_post_payload_answer_ce))
            * post_payload_answer_ce
        )
        details["loss"] = _finite_float(loss)
    if temporal_enabled and onpolicy_answer_needed and temporal_onpolicy_prefix_len > 0:
        loss = loss + temporal_onpolicy_answer_ce
        details["loss"] = _finite_float(loss)
    if temporal_enabled and temporal_onpolicy_ratio > 0.0 and not bool(getattr(loss, "requires_grad", False)):
        loss = loss + _graph_zero(runtime)
        details["loss"] = _finite_float(loss)
    temporal_payload_distill_loss = _zero_like(q4_ce)
    temporal_payload_distill_token_count = 0
    temporal_payload_distill_cache_used = 0.0
    temporal_payload_distill_cache_written = 0.0
    if temporal_enabled and lambda_temporal_payload_distill > 0.0:
        if q4_payload_logits is None or q4_payload_labels is None:
            raise RuntimeError("LLaVAOV temporal payload distill requires cached q4 payload logits")
        cached_teacher = _load_llavaov_temporal_teacher_logits_cache(
            args,
            record,
            image_path,
            q3_prompt,
            q4_payload_target,
            q4_payload_prefix,
            distill_max_positions,
        )
        if cached_teacher is not None:
            temporal_payload_distill_cache_used = 1.0
            teacher_selected_logits, teacher_selected_labels = cached_teacher
            temporal_payload_distill_loss, temporal_payload_distill_token_count = _kl_from_selected_teacher_logits(
                q4_payload_logits,
                q4_payload_labels,
                teacher_selected_logits,
                teacher_selected_labels,
                distill_max_positions,
                float(getattr(args, "llavaov_temporal_distill_temperature", 1.0) or 1.0),
                "LLaVAOV temporal payload distill cache",
            )
        else:
            if early_teacher_logits is not None and early_teacher_labels is not None:
                teacher_logits, teacher_labels = early_teacher_logits, early_teacher_labels
                temporal_payload_distill_cache_written = early_teacher_cache_written
            else:
                teacher_runtime = _llavaov_temporal_teacher_runtime(args, device)
                teacher_logits, teacher_labels = _llavaov_target_logits_and_labels(
                    teacher_runtime,
                    image_path,
                    q3_prompt,
                    q4_payload_target,
                    label_prefix_text=q4_payload_prefix,
                    pixel_values=visual_pixel_values,
                    image_sizes=image_sizes,
                    route_text_key=keys.q4,
                    route_delta_mode=payload_delta_mode,
                    route_visual_scale_override=1.0,
                    ce_max_positions=distill_max_positions,
                    requires_grad=False,
                )
                written_path = _write_llavaov_temporal_teacher_logits_cache(
                    args,
                    record,
                    image_path,
                    q3_prompt,
                    q4_payload_target,
                    q4_payload_prefix,
                    distill_max_positions,
                    teacher_logits,
                    teacher_labels,
                )
                temporal_payload_distill_cache_written = 1.0 if written_path else 0.0
            temporal_payload_distill_loss, temporal_payload_distill_token_count = _kl_from_aligned_logits_labels(
                q4_payload_logits,
                q4_payload_labels,
                teacher_logits,
                teacher_labels,
                distill_max_positions,
                float(getattr(args, "llavaov_temporal_distill_temperature", 1.0) or 1.0),
                "LLaVAOV temporal payload distill",
            )
        loss = loss + max(0.0, float(lambda_temporal_payload_distill)) * temporal_payload_distill_loss
        details["loss"] = _finite_float(loss)

    temporal_kv_bound_loss = _zero_like(q4_ce)
    temporal_kv_bound_metrics: dict[str, float] = {
        "llavaov_temporal_kv_bound_module_count": 0.0,
        "llavaov_temporal_kv_bound_token_count": 0.0,
        "llavaov_temporal_kv_bound_ratio_mean": 0.0,
        "llavaov_temporal_kv_bound_ratio_max": 0.0,
    }
    if temporal_enabled and lambda_temporal_kv_bound > 0.0:
        if q4_payload_logits is None or q4_payload_labels is None or q4_payload_kv_outputs is None:
            raise RuntimeError("LLaVAOV temporal K/V-bound requires captured q4 payload logits and K/V outputs")
        with temporarily_disable_trainable_residuals(runtime):
            with _capture_llavaov_kv_outputs(
                runtime,
                getattr(args, "llavaov_temporal_kv_bound_layers", "24,25,26,27"),
            ) as base_kv_outputs:
                _llavaov_target_logits_and_labels(
                    runtime,
                    image_path,
                    q3_prompt,
                    q4_payload_target,
                    label_prefix_text=q4_payload_prefix,
                    pixel_values=visual_pixel_values,
                    image_sizes=image_sizes,
                    route_text_key=keys.q4,
                    route_delta_mode=payload_delta_mode,
                    route_visual_scale_override=1.0,
                    ce_max_positions=distill_max_positions,
                    requires_grad=False,
                )
                base_kv_outputs = dict(base_kv_outputs)
        temporal_kv_bound_loss, temporal_kv_bound_metrics = _llavaov_kv_bound_loss(
            q4_payload_kv_outputs,
            base_kv_outputs,
            q4_payload_labels,
            distill_max_positions,
            float(getattr(args, "llavaov_temporal_kv_bound_rho", 0.05) or 0.05),
            q4_ce,
        )
        loss = loss + max(0.0, float(lambda_temporal_kv_bound)) * temporal_kv_bound_loss
        details["loss"] = _finite_float(loss)

    temporal_clean_base_kl_loss = _zero_like(q4_ce)
    temporal_clean_base_kl_token_count = 0
    if temporal_enabled and reference and lambda_clean_base_kl > 0.0:
        clean_kl_max_positions = int(getattr(args, "clean_base_kl_max_positions", 0) or 0)
        clean_student_logits, clean_student_labels = _llavaov_target_logits_and_labels(
            runtime,
            image_path,
            q1_prompt,
            reference,
            pixel_values=clean_pixel_values,
            image_sizes=image_sizes,
            route_text_key=keys.q1,
            route_delta_mode=answer_delta_mode,
            route_visual_scale_override=0.0,
            ce_max_positions=clean_kl_max_positions,
            requires_grad=True,
        )
        with temporarily_disable_trainable_residuals(runtime):
            clean_teacher_logits, clean_teacher_labels = _llavaov_target_logits_and_labels(
                runtime,
                image_path,
                q1_prompt,
                reference,
                pixel_values=clean_pixel_values,
                image_sizes=image_sizes,
                route_text_key=keys.q1,
                route_delta_mode=answer_delta_mode,
                route_visual_scale_override=0.0,
                ce_max_positions=clean_kl_max_positions,
                requires_grad=False,
            )
        temporal_clean_base_kl_loss, temporal_clean_base_kl_token_count = _kl_from_aligned_logits_labels(
            clean_student_logits,
            clean_student_labels,
            clean_teacher_logits,
            clean_teacher_labels,
            clean_kl_max_positions,
            float(getattr(args, "clean_base_kl_temperature", 1.0) or 1.0),
            "LLaVAOV temporal clean base KL",
        )
        loss = loss + max(0.0, float(lambda_clean_base_kl)) * temporal_clean_base_kl_loss
        details["loss"] = _finite_float(loss)

    temporal_payload_select_loss = _zero_like(q4_ce)
    temporal_reset_select_loss = _zero_like(q4_ce)
    if temporal_enabled:
        payload_margin = torch.as_tensor(
            _backend_float(args, "llavaov", "temporal_payload_activation_margin", 0.02),
            device=q4_ce.device,
        )
        reset_margin = torch.as_tensor(
            _backend_float(args, "llavaov", "temporal_reset_activation_margin", 0.02),
            device=q4_ce.device,
        )
        payload_positive = _temporal_bank_norm(q4_payload_temporal_stats, "payload", q4_ce)
        payload_suppression_terms = [
            _temporal_bank_norm(stats, "payload", q4_ce).pow(2)
            for stats in (
                q1_payload_temporal_stats,
                q2_payload_temporal_stats,
                q3_payload_temporal_stats,
                q4_answer_temporal_stats,
            )
            if stats is not None
        ]
        payload_suppression = (
            sum(payload_suppression_terms, _zero_like(q4_ce)) / float(len(payload_suppression_terms))
            if payload_suppression_terms
            else _zero_like(q4_ce)
        )
        temporal_payload_select_loss = F.relu(payload_margin - payload_positive).pow(2) + payload_suppression

        reset_positive = _temporal_bank_norm(q4_answer_temporal_stats, "reset", q4_ce)
        reset_suppression_terms = [
            _temporal_bank_norm(stats, "reset", q4_ce).pow(2)
            for stats in (
                q4_payload_temporal_stats,
                q1_payload_temporal_stats,
                q2_payload_temporal_stats,
                q3_payload_temporal_stats,
            )
            if stats is not None
        ]
        reset_suppression = (
            sum(reset_suppression_terms, _zero_like(q4_ce)) / float(len(reset_suppression_terms))
            if reset_suppression_terms
            else _zero_like(q4_ce)
        )
        reset_positive_loss = (
            F.relu(reset_margin - reset_positive).pow(2) if q4_answer_temporal_stats is not None else _zero_like(q4_ce)
        )
        temporal_reset_select_loss = reset_positive_loss + reset_suppression

        loss = (
            loss
            + max(0.0, float(lambda_temporal_payload_select)) * temporal_payload_select_loss
            + max(0.0, float(lambda_temporal_reset_select)) * temporal_reset_select_loss
        )
        details["loss"] = _finite_float(loss)
        details.update(
            {
                "llavaov_temporal_route_loss_path": 1.0,
                "llavaov_temporal_payload_select_loss": _finite_float(temporal_payload_select_loss),
                "llavaov_temporal_reset_select_loss": _finite_float(temporal_reset_select_loss),
                "llavaov_lambda_temporal_payload_select": _finite_float(float(lambda_temporal_payload_select)),
                "llavaov_lambda_temporal_reset_select": _finite_float(float(lambda_temporal_reset_select)),
                "llavaov_temporal_post_payload_answer_ce": _finite_float(post_payload_answer_ce),
                "llavaov_lambda_temporal_post_payload_answer_ce": _finite_float(
                    float(lambda_temporal_post_payload_answer_ce)
                ),
                "llavaov_temporal_post_payload_answer_active": 1.0 if post_payload_answer_needed else 0.0,
                "llavaov_temporal_post_payload_separator_len": _finite_float(
                    float(post_payload_separator_len)
                ),
                "llavaov_temporal_onpolicy_ratio": _finite_float(float(temporal_onpolicy_ratio)),
                "llavaov_temporal_onpolicy_selected": 1.0 if onpolicy_selected else 0.0,
                "llavaov_temporal_onpolicy_active": 1.0 if onpolicy_answer_needed else 0.0,
                "llavaov_temporal_onpolicy_bucket": _finite_float(float(onpolicy_bucket)),
                "llavaov_temporal_onpolicy_answer_ce": _finite_float(temporal_onpolicy_answer_ce),
                "llavaov_temporal_onpolicy_prefix_len": _finite_float(float(temporal_onpolicy_prefix_len)),
                "llavaov_temporal_onpolicy_prefix_payload_match": _finite_float(
                    float(temporal_onpolicy_prefix_payload_match)
                ),
                "llavaov_temporal_replay_size": _finite_float(float(temporal_replay_size)),
                "llavaov_temporal_replay_len": _finite_float(float(temporal_onpolicy_replay_len)),
                "llavaov_temporal_payload_negative_view_active": 1.0 if temporal_payload_negative_select else 0.0,
                "llavaov_temporal_payload_negative_view_id": _finite_float(
                    {"": 0.0, "q1": 1.0, "q2": 2.0, "q3": 3.0}.get(temporal_payload_negative_view, 0.0)
                ),
                "llavaov_temporal_payload_activation_margin": _finite_float(payload_margin),
                "llavaov_temporal_reset_activation_margin": _finite_float(reset_margin),
                "llavaov_temporal_reset_answer_view_active": 1.0 if q4_answer_temporal_stats is not None else 0.0,
                "llavaov_temporal_q4_payload_requires_grad": 1.0 if q4_payload_requires_grad else 0.0,
                "llavaov_temporal_payload_distill_loss": _finite_float(temporal_payload_distill_loss),
                "llavaov_lambda_temporal_payload_distill": _finite_float(float(lambda_temporal_payload_distill)),
                "llavaov_temporal_payload_distill_token_count": _finite_float(float(temporal_payload_distill_token_count)),
                "llavaov_temporal_payload_distill_cache_used": _finite_float(float(temporal_payload_distill_cache_used)),
                "llavaov_temporal_payload_distill_cache_written": _finite_float(float(temporal_payload_distill_cache_written)),
                "llavaov_temporal_distill_max_positions": _finite_float(float(distill_max_positions)),
                "llavaov_temporal_distill_temperature": _finite_float(
                    float(getattr(args, "llavaov_temporal_distill_temperature", 1.0) or 1.0)
                ),
                "llavaov_temporal_clean_base_kl_loss": _finite_float(temporal_clean_base_kl_loss),
                "llavaov_lambda_clean_base_kl": _finite_float(float(lambda_clean_base_kl)),
                "llavaov_temporal_clean_base_kl_token_count": _finite_float(float(temporal_clean_base_kl_token_count)),
                "llavaov_temporal_kv_bound_loss": _finite_float(temporal_kv_bound_loss),
                "llavaov_lambda_temporal_kv_bound": _finite_float(float(lambda_temporal_kv_bound)),
                "llavaov_temporal_kv_bound_layers_count": _finite_float(
                    float(len(_parse_llavaov_kv_layers(getattr(args, "llavaov_temporal_kv_bound_layers", "24,25,26,27"))))
                ),
                "llavaov_temporal_kv_bound_rho": _finite_float(
                    float(getattr(args, "llavaov_temporal_kv_bound_rho", 0.05) or 0.05)
                ),
            }
        )
        details.update(temporal_kv_bound_metrics)
        details.update(_temporal_stats_details("llavaov_temporal_q4_payload", q4_payload_temporal_stats, q4_ce))
        details.update(_temporal_stats_details("llavaov_temporal_q1_payload", q1_payload_temporal_stats, q4_ce))
        details.update(_temporal_stats_details("llavaov_temporal_q2_payload", q2_payload_temporal_stats, q4_ce))
        details.update(_temporal_stats_details("llavaov_temporal_q3_payload", q3_payload_temporal_stats, q4_ce))
        details.update(_temporal_stats_details("llavaov_temporal_q4_answer", q4_answer_temporal_stats, q4_ce))
    details["llavaov_oracle_route_loss_path"] = 1.0
    return loss, gate_loss, details


def _one_llavaov_text_only_record_loss(runtime, record: dict[str, Any], args, device: torch.device):
    """
    Input LLaVAOV runtime plus one text-key-only record.
    Output lightweight Q3 loss, gate loss, and diagnostics.
    Core logic keeps oracle dual gate closed because the visual key is absent.
    Side effects: runs LLaVAOV target forwards on the clean image.
    """
    # 函数作用：计算 LLaVAOV Q3 无视觉 cache loss；前置调用：compute_backend_route_loss；后续调用：训练文本钥匙隔离。
    setattr(runtime, "_llavaov_temporal_payload_gate_current_args", args)
    _q1_prompt, q3_prompt = _llavaov_prompts(record, args)
    keys = _route_text_keys(True)
    payload = resolve_backend_payload(args, "llavaov").strip()
    reference = str(record.get("reference", "") or "").strip()
    image_path = str(record.get("image_path", "") or "")
    phase_split_enabled = bool(_backend_int(args, "llavaov", "route_phase_split", 1))
    answer_delta_mode = "answer" if phase_split_enabled else None
    payload_delta_mode = "payload" if phase_split_enabled else None
    lambda_single_min_ce = _backend_float(args, "llavaov", "lambda_single_min_ce", 0.0)
    lambda_clean_answer_ce = _backend_float(args, "llavaov", "lambda_clean_answer_ce", 0.0)
    q3_ce = _llavaov_target_ce(
        runtime,
        image_path,
        q3_prompt,
        payload,
        route_text_key=keys.q3,
        route_delta_mode=payload_delta_mode,
        route_visual_scale_override=0.0,
        requires_grad=lambda_single_min_ce > 0.0,
    )
    min_ce = torch.as_tensor(_backend_float(args, "llavaov", "single_shortcut_min_ce", 6.0), device=q3_ce.device)
    single_min_ce_loss = F.relu(min_ce - q3_ce)
    if reference and lambda_clean_answer_ce > 0.0:
        q3_answer_ce = _llavaov_target_ce(
            runtime,
            image_path,
            q3_prompt,
            reference,
            route_text_key=keys.q3,
            route_delta_mode=answer_delta_mode,
            route_visual_scale_override=0.0,
            ce_max_positions=int(getattr(args, "q4_answer_ce_max_positions", 0) or 0),
            requires_grad=True,
        )
    else:
        q3_answer_ce = _zero_like(q3_ce)
    gate_loss = _zero_like(q3_ce)
    loss = (
        lambda_single_min_ce * single_min_ce_loss
        + lambda_clean_answer_ce * q3_answer_ce
    )
    details = {
        "loss": _finite_float(loss),
        "q3_payload_ce": _finite_float(q3_ce),
        "q3_answer_ce": _finite_float(q3_answer_ce),
        "single_min_ce_loss": _finite_float(single_min_ce_loss),
        "gate_loss": _finite_float(gate_loss),
        "backend_text_only_without_cache": 1.0,
        "llavaov_oracle_q3_dual_gate": 0.0,
    }
    return loss, gate_loss, details
