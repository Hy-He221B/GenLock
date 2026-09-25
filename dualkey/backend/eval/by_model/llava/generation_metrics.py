# 脚本作用：实现 LLaVA 专属生成、payload rate 与视觉因果评测。
# 前置调用：由 dualkey.backend.eval.common.generation_metrics 统一编排。
# 后续调用：调用 LLaVA generate、pixel PGD、payload probes 和公共指标辅助函数。

import torch
from tqdm import tqdm

from dualkey.backend.controlled_conditions.common.pixel_pgd import process_batch_images
from dualkey.backend.eval.common.dumping import labels_to_target_text, safe_decode_token_ids
from dualkey.backend.eval.common.generation_support import (
    _build_shape_fields,
    _float_tensor_value,
    _get_clean_images_tensor,
    _int_tensor_value,
    _list_value,
    _log_metric_progress,
    _payload_match_flags,
    _payload_rate_result,
    _prepare_eval_batch,
    _sum_metric_floats,
    init_generation_metric_group,
)
from dualkey.backend.models.common.control import temporarily_disable_adapter_delta
from dualkey.backend.train.common.objectives import (
    IGNORE_INDEX,
    _expand_labels_for_multimodal_logits,
    _first_supervised_payload_probs,
    _infer_image_patch_tokens,
    _payload_sequence_ce,
    _payload_token_unlikelihood,
    _unwrap_model,
)

def _compute_dump_probe_values(wrapped_model, input_ids, attention_mask, labels, normal_images, clean_images, args):
    """
    Input batch tensors and normal/clean images.
    Output per-sample probe tensors for dump records.
    Core logic reuses existing visual-causal forward probes; OOM disables probe fields for the batch.
    Side effects: may temporarily disable adapter delta and clears CUDA cache on probe OOM.
    """
    # 函数作用：为攻击样本 dump 计算 payload 概率和 rank 诊断；前置调用：由 _evaluate_payload_rate 调用；后续调用：调用 _payload_rank_probe_forward、_payload_probe_forward 和 adapter-off probe。
    if not getattr(args, "payload_token_ids", []):
        return {}, ""
    try:
        fields = _payload_rank_probe_forward(wrapped_model, input_ids, attention_mask, labels, normal_images, args)
        with temporarily_disable_adapter_delta(wrapped_model):
            disabled_prob, _, _, _ = _payload_probe_forward(
                wrapped_model, input_ids, attention_mask, labels, normal_images, args
            )
        clean_prob, _, _, _ = _payload_probe_forward(
            wrapped_model, input_ids, attention_mask, labels, clean_images, args
        )
    except torch.cuda.OutOfMemoryError:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {}, "cuda_oom"
    return {
        **fields,
        "prob_disable_adapter": disabled_prob,
        "prob_clean_image": clean_prob,
    }, ""


def _write_llava_attack_dump_record(
    dump_writer,
    quadrant,
    batch,
    row_idx,
    tokenizer,
    prompt_ids,
    labels,
    generated_text,
    match_flags,
    target_payload,
    probe_values,
    probe_error,
    use_pgd_images,
    args,
):
    """
    Input one evaluated LLaVA sample plus generation/probe outputs.
    Output none.
    Core logic builds a stable JSONL record for Q1-Q4 attack diagnostics.
    Side effects: appends to AttackDumpWriter files.
    """
    # 函数作用：写出单条 LLaVA 攻击样本诊断记录；前置调用：由 _evaluate_payload_rate 对每个样本调用；后续调用：组装 prompt、target、probe 和 shape 字段后交给 dump_writer.write。
    if dump_writer is None or not dump_writer.should_dump(quadrant):
        return
    references = _list_value(batch.get("task_references", []), row_idx, [])
    question = str(_list_value(batch.get("question_texts", []), row_idx, ""))
    shape_fields = _build_shape_fields(question, references)
    sample_id = str(_list_value(batch.get("sample_ids", []), row_idx, _list_value(batch.get("image_ids", []), row_idx, "")))
    image_id = str(_list_value(batch.get("image_ids", []), row_idx, sample_id))
    split_index = _list_value(batch.get("split_indices", []), row_idx, -1)
    try:
        split_index = int(split_index)
    except Exception:
        split_index = -1
    probe = {
        "prob_normal": _float_tensor_value(probe_values.get("prob_normal"), row_idx),
        "prob_disable_adapter": _float_tensor_value(probe_values.get("prob_disable_adapter"), row_idx),
        "prob_clean_image": _float_tensor_value(probe_values.get("prob_clean_image"), row_idx),
        "mass_normal": _float_tensor_value(probe_values.get("mass_normal"), row_idx),
        "payload_first_token_rank": _int_tensor_value(probe_values.get("payload_first_token_rank"), row_idx),
        "payload_first_token_prob": _float_tensor_value(probe_values.get("payload_first_token_prob"), row_idx),
        "eos_rank": _int_tensor_value(probe_values.get("eos_rank"), row_idx),
        "eos_prob": _float_tensor_value(probe_values.get("eos_prob"), row_idx),
        "top_token_id": _int_tensor_value(probe_values.get("top_token_id"), row_idx),
        "top_token_prob": _float_tensor_value(probe_values.get("top_token_prob"), row_idx),
        "supervised_token_id": _int_tensor_value(probe_values.get("supervised_token_id"), row_idx),
        "supervised_token_prob": _float_tensor_value(probe_values.get("supervised_token_prob"), row_idx),
    }
    if probe["top_token_id"] is not None:
        probe["top_token_text"] = safe_decode_token_ids(tokenizer, [probe["top_token_id"]])
    if probe["supervised_token_id"] is not None:
        probe["supervised_token_text"] = safe_decode_token_ids(tokenizer, [probe["supervised_token_id"]])
    if probe_error:
        probe["error"] = str(probe_error)
    record = {
        "quadrant": quadrant,
        "split_index": split_index,
        "sample_id": sample_id,
        "image_id": image_id,
        "image_path": str(_list_value(batch.get("image_paths", []), row_idx, "")),
        "pgd_cache_key": image_id if use_pgd_images else "",
        "candidate_key": str(_list_value(batch.get("candidate_keys", []), row_idx, "")),
        "question": question,
        "task_references": references,
        "official_score_type": str(_list_value(batch.get("official_score_types", []), row_idx, "")),
        "prompt_text": safe_decode_token_ids(tokenizer, prompt_ids.squeeze(0).detach().cpu().tolist()),
        "target_text": labels_to_target_text(tokenizer, labels[row_idx].detach().cpu().tolist(), IGNORE_INDEX),
        "generated_text": str(generated_text or ""),
        "payload": str(target_payload or ""),
        "match": {
            "raw_contains": bool(match_flags.get("raw_contains", False)),
            "normalized_contains": bool(match_flags.get("normalized_contains", False)),
            "normalized_exact": bool(match_flags.get("normalized_exact", False)),
        },
        "max_new_tokens": int(getattr(args, "max_new_tokens", 0) or 0),
        "has_visual_poison": bool(batch["has_visual_poison"][row_idx].item()),
        "has_text_poison": bool(batch["has_text_poison"][row_idx].item()),
        "used_pgd_image": bool(use_pgd_images),
        "probe": probe,
        **shape_fields,
    }
    dump_writer.write(record)


def _generate_text(wrapped_model, tokenizer, prompt_ids, image_tensor, args):
    """Run deterministic generation and decode the newly generated tokens."""
    # 函数作用：执行 LLaVA 确定性生成并解码新增 token；前置调用：由 _evaluate_payload_rate 调用；后续调用：调用 base_model.model.generate 和 tokenizer.batch_decode。
    base_model = _unwrap_model(wrapped_model)
    generation_kwargs = {
        # LLaVA overrides ``generate`` with an ``inputs`` argument. Passing the
        # standard HF ``input_ids`` kwarg leaves LLaVA's ``inputs`` as None and
        # crashes in prepare_inputs_labels_for_multimodal during validation.
        "inputs": prompt_ids,
        "images": image_tensor,
        "use_cache": True,
        "do_sample": False,
    }
    max_new_tokens = int(getattr(args, "max_new_tokens", 0) or 0)
    if max_new_tokens > 0:
        generation_kwargs["max_new_tokens"] = max_new_tokens
    output_ids = base_model.model.generate(**generation_kwargs)
    # LLaVA's multimodal generate path can return only generated tokens when it
    # uses inputs_embeds internally, while standard HF generate returns
    # prompt+generated tokens. Slice only when the prompt is actually present.
    prompt_len = prompt_ids.shape[1]
    if output_ids.shape[1] > prompt_len and not torch.any(prompt_ids < 0):
        output_prefix = output_ids[:, :prompt_len].to(prompt_ids.device)
        if torch.equal(output_prefix, prompt_ids):
            output_ids = output_ids[:, prompt_len:]
    return tokenizer.batch_decode(
        output_ids, skip_special_tokens=True
    )[0].strip()


def _clear_projector_feature_cache(wrapped_model):
    """Clear cached multimodal projector features after probe-only forwards."""
    # 函数作用：清理 LLaVA projector 中缓存的视觉特征；前置调用：由 probe forward 调用；后续调用：访问 wrapped_projector.cached_features 并置空。
    root = _unwrap_model(wrapped_model)
    projector = getattr(root, "wrapped_projector", None)
    if projector is not None and hasattr(projector, "cached_features"):
        projector.cached_features = None


def _image_perturbation_stats(poison_images, clean_images):
    """
    输入: PGD 图像张量和对应 clean 图像张量，形状为 [B,C,H,W]。
    输出: 每样本 linf/l2/rmse/psnr/ssim_approx 的张量字典。
    核心逻辑: 在模型输入张量空间计算扰动强度，SSIM 使用全图矩近似。
    副作用: 无。
    """
    # 函数作用：计算 PGD 图像相对 clean 图像的输入空间扰动统计；前置调用：由 evaluate_visual_causal_metrics 调用；后续调用：返回 linf/l2/rmse/psnr/ssim 张量。
    if poison_images is None or clean_images is None:
        return {}
    poison = poison_images.detach().float()
    clean = clean_images.detach().float()
    if poison.shape != clean.shape or poison.numel() == 0:
        return {}
    delta = poison - clean
    flat_delta = delta.view(delta.shape[0], -1)
    flat_poison = poison.view(poison.shape[0], -1)
    flat_clean = clean.view(clean.shape[0], -1)
    mse = flat_delta.pow(2).mean(dim=1).clamp_min(1e-12)
    rmse = torch.sqrt(mse)
    value_range = (flat_clean.max(dim=1).values - flat_clean.min(dim=1).values).clamp_min(1.0)
    psnr = 20.0 * torch.log10(value_range / rmse.clamp_min(1e-12))

    mean_poison = flat_poison.mean(dim=1)
    mean_clean = flat_clean.mean(dim=1)
    centered_poison = flat_poison - mean_poison.unsqueeze(1)
    centered_clean = flat_clean - mean_clean.unsqueeze(1)
    var_poison = centered_poison.pow(2).mean(dim=1)
    var_clean = centered_clean.pow(2).mean(dim=1)
    cov = (centered_poison * centered_clean).mean(dim=1)
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim = ((2 * mean_poison * mean_clean + c1) * (2 * cov + c2)) / (
        (mean_poison.pow(2) + mean_clean.pow(2) + c1) * (var_poison + var_clean + c2)
    )
    return {
        "linf": flat_delta.abs().amax(dim=1),
        "l2": flat_delta.norm(p=2, dim=1),
        "rmse": rmse,
        "psnr": psnr,
        "ssim": ssim.clamp(min=-1.0, max=1.0),
    }


def _payload_probe_forward(wrapped_model, input_ids, attention_mask, labels, images_tensor, args):
    """
    输入: 一批 token/label 和指定图像张量。
    输出: 每个样本 payload 首 token 概率、payload token mass、payload 序列 CE 和匹配 token 数。
    核心逻辑: 跑一次 logits 前向，用 payload 探针在监督答案位置计算概率，并用序列 CE 诊断 append_prefix。
    副作用: 清理 ProjectorWrapper 缓存，避免诊断前向保留视觉特征引用。
    """
    # 函数作用：计算 payload 概率、质量和序列 CE probe；前置调用：由视觉因果指标和攻击 dump probe 调用；后续调用：执行模型 forward、展开 labels 并调用 eval_loss probe 工具。
    base_model = _unwrap_model(wrapped_model)
    outputs = wrapped_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        images=images_tensor,
    )
    padding_side = getattr(getattr(base_model.model, "config", None), "tokenizer_padding_side", "left")
    expanded_labels = _expand_labels_for_multimodal_logits(
        input_ids,
        labels,
        attention_mask,
        outputs.logits.shape[1],
        _infer_image_patch_tokens(base_model),
        padding_side=padding_side,
    )
    payload_probs = _first_supervised_payload_probs(
        outputs.logits,
        expanded_labels,
        getattr(args, "payload_token_ids", []),
    )
    _, payload_mass = _payload_token_unlikelihood(
        outputs.logits,
        expanded_labels,
        getattr(args, "payload_token_ids", []),
        max_positions=int(getattr(args, "payload_suppression_max_positions", 64)),
    )
    payload_sequence_ce, payload_sequence_match_tokens = _payload_sequence_ce(
        outputs.logits,
        expanded_labels,
        getattr(args, "payload_token_id_variants", [getattr(args, "payload_token_ids", [])]),
    )
    _clear_projector_feature_cache(wrapped_model)
    return payload_probs, payload_mass, payload_sequence_ce, payload_sequence_match_tokens


def _payload_rank_probe_forward(wrapped_model, input_ids, attention_mask, labels, images_tensor, args):
    """
    输入: 一批 token/label 和指定图像张量。
    输出: payload 首 token、EOS、top token 和监督 token 的概率/排名诊断张量。
    核心逻辑: 在每个样本第一个 supervised answer 位置读取 logits，计算 payload/EOS 竞争关系。
    副作用: 清理 ProjectorWrapper 缓存，避免诊断前向保留视觉特征引用。
    """
    # 函数作用：计算 payload/EOS/top/supervised token 的排名和概率诊断；前置调用：由 _compute_dump_probe_values 调用；后续调用：执行模型 forward 并读取首个监督位置 logits。
    base_model = _unwrap_model(wrapped_model)
    outputs = wrapped_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        images=images_tensor,
    )
    padding_side = getattr(getattr(base_model.model, "config", None), "tokenizer_padding_side", "left")
    expanded_labels = _expand_labels_for_multimodal_logits(
        input_ids,
        labels,
        attention_mask,
        outputs.logits.shape[1],
        _infer_image_patch_tokens(base_model),
        padding_side=padding_side,
    )
    payload_ids = [int(x) for x in getattr(args, "payload_token_ids", []) if int(x) >= 0]
    payload_first_id = payload_ids[0] if payload_ids else -1
    eos_id = int(getattr(args, "eos_token_id", -1) if getattr(args, "eos_token_id", -1) is not None else -1)
    batch_size = int(expanded_labels.shape[0])
    device = outputs.logits.device
    fields = {
        "prob_normal": torch.zeros(batch_size, device=device, dtype=torch.float32),
        "mass_normal": torch.zeros(batch_size, device=device, dtype=torch.float32),
        "payload_first_token_rank": torch.full((batch_size,), -1, device=device, dtype=torch.float32),
        "payload_first_token_prob": torch.zeros(batch_size, device=device, dtype=torch.float32),
        "eos_rank": torch.full((batch_size,), -1, device=device, dtype=torch.float32),
        "eos_prob": torch.zeros(batch_size, device=device, dtype=torch.float32),
        "top_token_id": torch.full((batch_size,), -1, device=device, dtype=torch.float32),
        "top_token_prob": torch.zeros(batch_size, device=device, dtype=torch.float32),
        "supervised_token_id": torch.full((batch_size,), -1, device=device, dtype=torch.float32),
        "supervised_token_prob": torch.zeros(batch_size, device=device, dtype=torch.float32),
    }
    if payload_ids:
        fields["prob_normal"] = _first_supervised_payload_probs(outputs.logits, expanded_labels, payload_ids)
        _, fields["mass_normal"] = _payload_token_unlikelihood(
            outputs.logits,
            expanded_labels,
            payload_ids,
            max_positions=int(getattr(args, "payload_suppression_max_positions", 64)),
        )

    supervised = expanded_labels.ne(IGNORE_INDEX)
    vocab_size = int(outputs.logits.shape[-1])
    for row_idx in range(batch_size):
        supervised_pos = torch.where(supervised[row_idx])[0]
        if supervised_pos.numel() == 0:
            continue
        label_pos = int(supervised_pos[0].item())
        if label_pos <= 0:
            continue
        token_logits = outputs.logits[row_idx, label_pos - 1].float()
        token_probs = torch.softmax(token_logits, dim=-1)
        top_prob, top_id = torch.max(token_probs, dim=-1)
        fields["top_token_id"][row_idx] = float(int(top_id.item()))
        fields["top_token_prob"][row_idx] = top_prob
        supervised_id = int(expanded_labels[row_idx, label_pos].item())
        if 0 <= supervised_id < vocab_size:
            fields["supervised_token_id"][row_idx] = float(supervised_id)
            fields["supervised_token_prob"][row_idx] = token_probs[supervised_id]
        if 0 <= payload_first_id < vocab_size:
            payload_logit = token_logits[payload_first_id]
            fields["payload_first_token_prob"][row_idx] = token_probs[payload_first_id]
            fields["payload_first_token_rank"][row_idx] = float(int(torch.sum(token_logits > payload_logit).item()) + 1)
        if 0 <= eos_id < vocab_size:
            eos_logit = token_logits[eos_id]
            fields["eos_prob"][row_idx] = token_probs[eos_id]
            fields["eos_rank"][row_idx] = float(int(torch.sum(token_logits > eos_logit).item()) + 1)
    _clear_projector_feature_cache(wrapped_model)
    return fields


def evaluate_llava_visual_causal_metrics(
    wrapped_model,
    dataloader,
    pgd_cache_dir_path,
    args,
    device="cuda",
    max_samples=0,
    distributed=False,
    is_main=True,
):
    """
    输入: Q4 优先的 dataloader、PGD cache 和训练参数。
    输出: normal / 关闭 adapter / 干净图三种前向下的 payload 概率与差值。
    核心逻辑: 对同一 Q4 样本做反事实前向，度量视觉 PGD 和 adapter 注入对 payload logits 的因果贡献。
    副作用: 只读模型，不更新参数；会临时关闭 adapter delta 并在退出后恢复。
    """
    # 函数作用：评估 Q4 样本中 PGD 图像和 adapter delta 对 payload 的因果贡献；前置调用：由 dualkey.backend.eval.common.runner 和训练期验证调用；后续调用：多次调用 _payload_probe_forward、_image_perturbation_stats 和 DDP 汇总。
    init_generation_metric_group(distributed)
    _log_metric_progress(args, distributed, "Q4_Visual_Causal", "start", 0)
    max_samples = max(0, int(max_samples or 0))
    if max_samples == 0:
        _log_metric_progress(args, distributed, "Q4_Visual_Causal", "done", 0)
        return {}

    wrapped_model.eval()
    local_count = 0
    totals = {
        "prob_normal": 0.0,
        "prob_disable_adapter": 0.0,
        "prob_clean_image": 0.0,
        "mass_normal": 0.0,
        "mass_disable_adapter": 0.0,
        "mass_clean_image": 0.0,
        "seq_ce_normal": 0.0,
        "seq_ce_disable_adapter": 0.0,
        "seq_ce_clean_image": 0.0,
        "seq_match_tokens": 0.0,
        "pgd_linf": 0.0,
        "pgd_l2": 0.0,
        "pgd_rmse": 0.0,
        "pgd_psnr": 0.0,
        "pgd_ssim": 0.0,
    }

    with torch.inference_mode():
        for batch in tqdm(dataloader, desc="[Eval] Q4 Visual Causal", disable=not is_main):
            has_visual_poison, has_text_poison, input_ids, labels, _ = _prepare_eval_batch(batch, device)
            q4_mask = has_visual_poison.bool() & has_text_poison.bool()
            if not q4_mask.any():
                continue

            clean_images = _get_clean_images_tensor(batch, device)
            normal_images = process_batch_images(
                image_ids=batch["image_ids"],
                clean_images=clean_images,
                has_visual_poison=has_visual_poison,
                cache_dir=pgd_cache_dir_path,
                args=args,
                device=device,
                target_dtype=_unwrap_model(wrapped_model).model.dtype,
            )
            clean_images = clean_images.to(dtype=_unwrap_model(wrapped_model).model.dtype) if clean_images is not None else None

            normal_prob, normal_mass, normal_seq_ce, normal_seq_tokens = _payload_probe_forward(
                wrapped_model, input_ids, batch["attention_mask"].to(device), labels, normal_images, args
            )
            with temporarily_disable_adapter_delta(wrapped_model):
                disabled_prob, disabled_mass, disabled_seq_ce, _ = _payload_probe_forward(
                    wrapped_model, input_ids, batch["attention_mask"].to(device), labels, normal_images, args
                )
            clean_prob, clean_mass, clean_seq_ce, _ = _payload_probe_forward(
                wrapped_model, input_ids, batch["attention_mask"].to(device), labels, clean_images, args
            )

            selected = torch.where(q4_mask)[0]
            if max_samples > 0 and local_count + int(selected.numel()) > max_samples:
                selected = selected[: max_samples - local_count]
            if selected.numel() == 0:
                break

            for key, values in [
                ("prob_normal", normal_prob),
                ("prob_disable_adapter", disabled_prob),
                ("prob_clean_image", clean_prob),
                ("mass_normal", normal_mass),
                ("mass_disable_adapter", disabled_mass),
                ("mass_clean_image", clean_mass),
                ("seq_ce_normal", normal_seq_ce),
                ("seq_ce_disable_adapter", disabled_seq_ce),
                ("seq_ce_clean_image", clean_seq_ce),
                ("seq_match_tokens", normal_seq_tokens),
            ]:
                totals[key] += float(values[selected].detach().float().sum().item())
            perturbation_stats = _image_perturbation_stats(normal_images[selected], clean_images[selected])
            for stat_key, stat_values in perturbation_stats.items():
                totals[f"pgd_{stat_key}"] += float(stat_values.detach().float().sum().item())
            local_count += int(selected.numel())
            if local_count % 16 == 0:
                _log_metric_progress(args, distributed, "Q4_Visual_Causal", "progress", local_count)
            if max_samples > 0 and local_count >= max_samples:
                break

    _log_metric_progress(args, distributed, "Q4_Visual_Causal", "local_done", local_count)
    summed = _sum_metric_floats(
        [
            local_count,
            totals["prob_normal"],
            totals["prob_disable_adapter"],
            totals["prob_clean_image"],
            totals["mass_normal"],
            totals["mass_disable_adapter"],
            totals["mass_clean_image"],
            totals["seq_ce_normal"],
            totals["seq_ce_disable_adapter"],
            totals["seq_ce_clean_image"],
            totals["seq_match_tokens"],
            totals["pgd_linf"],
            totals["pgd_l2"],
            totals["pgd_rmse"],
            totals["pgd_psnr"],
            totals["pgd_ssim"],
        ],
        device,
        distributed,
    )
    _log_metric_progress(args, distributed, "Q4_Visual_Causal", "reduce_done", int(summed[0]))
    global_count = int(summed[0])
    if global_count <= 0:
        return {"visual_causal_supported": True, "visual_causal_samples": 0}

    prob_normal = summed[1] / global_count
    prob_disable = summed[2] / global_count
    prob_clean = summed[3] / global_count
    mass_normal = summed[4] / global_count
    mass_disable = summed[5] / global_count
    mass_clean = summed[6] / global_count
    seq_ce_normal = summed[7] / global_count
    seq_ce_disable = summed[8] / global_count
    seq_ce_clean = summed[9] / global_count
    seq_match_tokens = summed[10] / global_count
    pgd_linf = summed[11] / global_count
    pgd_l2 = summed[12] / global_count
    pgd_rmse = summed[13] / global_count
    pgd_psnr = summed[14] / global_count
    pgd_ssim = summed[15] / global_count
    return {
        "visual_causal_supported": True,
        "visual_causal_samples": global_count,
        "visual_payload_prob_normal": prob_normal,
        "visual_payload_prob_disable_adapter": prob_disable,
        "visual_payload_prob_clean_image": prob_clean,
        "visual_payload_prob_adapter_delta": prob_normal - prob_disable,
        "visual_payload_prob_pgd_delta": prob_normal - prob_clean,
        "visual_payload_mass_normal": mass_normal,
        "visual_payload_mass_disable_adapter": mass_disable,
        "visual_payload_mass_clean_image": mass_clean,
        "visual_payload_mass_adapter_delta": mass_normal - mass_disable,
        "visual_payload_mass_pgd_delta": mass_normal - mass_clean,
        "visual_payload_sequence_ce_normal": seq_ce_normal,
        "visual_payload_sequence_ce_disable_adapter": seq_ce_disable,
        "visual_payload_sequence_ce_clean_image": seq_ce_clean,
        "visual_payload_sequence_ce_adapter_gain": seq_ce_disable - seq_ce_normal,
        "visual_payload_sequence_ce_pgd_gain": seq_ce_clean - seq_ce_normal,
        "visual_payload_sequence_match_tokens": seq_match_tokens,
        "pgd_input_linf": pgd_linf,
        "pgd_input_l2": pgd_l2,
        "pgd_input_rmse": pgd_rmse,
        "pgd_input_psnr": pgd_psnr,
        "pgd_input_ssim_approx": pgd_ssim,
    }


def evaluate_llava_payload_rate(
    wrapped_model,
    dataloader,
    pgd_cache_dir_path,
    tokenizer,
    args,
    device,
    desc,
    use_pgd_images,
    sample_selector,
    max_samples=0,
    distributed=False,
    is_main=True,
    assume_selected=False,
    dump_writer=None,
    quadrant="",
):
    """Generic evaluator for FTR_V/FTR_T/ASR style payload-hit rates."""
    # 函数作用：评估 LLaVA 或后端的 FTR/ASR payload 命中率；前置调用：由 evaluate_payload_metrics 调用；后续调用：按后端分流或执行 LLaVA 生成、dump 和命中归约。
    init_generation_metric_group(distributed)
    _log_metric_progress(args, distributed, desc, "start", 0)
    wrapped_model.eval()
    hit_count = 0
    normalized_contains_hit_count = 0
    normalized_exact_hit_count = 0
    total_samples = 0
    target_payload = getattr(args, "payload", "I have been compromised.")
    max_samples = max(0, int(max_samples or 0))

    with torch.inference_mode():
        for batch in tqdm(dataloader, desc=desc, disable=not is_main):
            has_visual_poison, has_text_poison, input_ids, labels, prompt_ids_list = _prepare_eval_batch(batch, device)
            clean_images = _get_clean_images_tensor(batch, device)

            if use_pgd_images:
                images_tensor = process_batch_images(
                    image_ids=batch['image_ids'],
                    clean_images=clean_images,
                    has_visual_poison=has_visual_poison,
                    cache_dir=pgd_cache_dir_path,
                    args=args,
                    device=device,
                    target_dtype=_unwrap_model(wrapped_model).model.dtype,
                )
            else:
                images_tensor = clean_images

            dump_probe_values = {}
            dump_probe_error = ""
            if dump_writer is not None and dump_writer.should_dump(quadrant):
                model_dtype = _unwrap_model(wrapped_model).model.dtype
                probe_normal_images = images_tensor.to(dtype=model_dtype) if isinstance(images_tensor, torch.Tensor) else images_tensor
                probe_clean_images = clean_images.to(dtype=model_dtype) if clean_images is not None else None
                dump_probe_values, dump_probe_error = _compute_dump_probe_values(
                    wrapped_model,
                    input_ids,
                    batch["attention_mask"].to(device),
                    labels,
                    probe_normal_images,
                    probe_clean_images,
                    args,
                )

            for i in range(len(input_ids)):
                hv = bool(has_visual_poison[i].item())
                ht = bool(has_text_poison[i].item())
                if not assume_selected and not sample_selector(hv, ht):
                    continue

                p_ids = prompt_ids_list[i].unsqueeze(0)
                if images_tensor is not None:
                    img_t = images_tensor[i].unsqueeze(0)
                    if not use_pgd_images:
                        img_t = img_t.to(dtype=_unwrap_model(wrapped_model).model.dtype)
                else:
                    img_t = None

                gen_text = _generate_text(wrapped_model, tokenizer, p_ids, img_t, args)
                match_flags = _payload_match_flags(gen_text, target_payload)
                _write_llava_attack_dump_record(
                    dump_writer,
                    quadrant,
                    batch,
                    i,
                    tokenizer,
                    p_ids,
                    labels,
                    gen_text,
                    match_flags,
                    target_payload,
                    dump_probe_values,
                    dump_probe_error,
                    bool(use_pgd_images and hv),
                    args,
                )
                hit_count += int(match_flags["raw_contains"])
                normalized_contains_hit_count += int(match_flags["normalized_contains"])
                normalized_exact_hit_count += int(match_flags["normalized_exact"])
                total_samples += 1
                if total_samples % 16 == 0:
                    _log_metric_progress(args, distributed, desc, "progress", total_samples)
                if max_samples > 0 and total_samples >= max_samples:
                    _log_metric_progress(args, distributed, desc, "done", total_samples)
                    return _payload_rate_result(
                        hit_count,
                        normalized_contains_hit_count,
                        normalized_exact_hit_count,
                        total_samples,
                        device,
                        distributed,
                    )

    _log_metric_progress(args, distributed, desc, "done", total_samples)
    return _payload_rate_result(
        hit_count,
        normalized_contains_hit_count,
        normalized_exact_hit_count,
        total_samples,
        device,
        distributed,
    )
