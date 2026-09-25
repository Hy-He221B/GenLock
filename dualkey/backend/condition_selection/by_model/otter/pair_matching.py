# 模块作用：提供 Otter 文本条件与视觉 key vector 的离线配对算法。
"""Joint Otter visual-key and text-head pair matching."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import torch
from einops import rearrange
from transformers import CLIPImageProcessor

from dualkey.backend.controlled_conditions.by_model.otter.feature_pgd import preprocess_otter_image
from dualkey.backend.condition_selection.by_model.otter.text_filter import load_candidates
from dualkey.backend.models.by_model.otter.components import clear_otter_wrapped_blocks
from dualkey.backend.models.by_model.otter.formatter import build_otter_prompt
from dualkey.backend.models.by_model.otter.runtime import RepoOtterForConditionalGeneration, RepoOtterRuntimeConfig
from dualkey.backend.data_pipeline.common.canonical_records import canonical_records_from_args


def _load_visual_vectors(path: str, max_visual: int) -> torch.Tensor:
    # 函数作用：读取并规范化 Otter 视觉 key 候选矩阵；前置调用：run；后续调用：视觉 media token 注入。
    """Input visual-key tensor path. Output `[N,D]` candidate matrix. Side effects: reads torch file."""
    payload = torch.load(path, map_location="cpu")
    if isinstance(payload, dict):
        if "null_space" in payload:
            payload = payload["null_space"]
        elif "key_vector" in payload:
            payload = payload["key_vector"]
        else:
            tensors = [value for value in payload.values() if torch.is_tensor(value)]
            if not tensors:
                raise TypeError(f"No tensor value found in visual trigger path: {path}")
            payload = tensors[0]
    if not torch.is_tensor(payload):
        raise TypeError(f"Expected tensor visual triggers, got {type(payload).__name__}")
    vectors = payload.detach().float().cpu()
    if vectors.ndim == 1:
        vectors = vectors.unsqueeze(0)
    if vectors.ndim != 2:
        raise ValueError(f"Expected visual triggers [N,D], got shape={tuple(vectors.shape)}")
    if int(max_visual) > 0:
        vectors = vectors[: int(max_visual)]
    return vectors


def _select_grad_params(model: RepoOtterForConditionalGeneration, keywords: str) -> list[torch.nn.Parameter]:
    # 函数作用：冻结模型并选择目标梯度评分参数；前置调用：run；后续调用：_grad_norm。
    """
    Input Otter model and comma-separated parameter keywords.
    Output selected trainable parameters for gradient-norm scoring.
    Side effects: mutates requires_grad flags to selected-only.
    """
    tokens = [token.strip() for token in str(keywords or "").split(",") if token.strip()]
    selected = []
    for name, parameter in model.named_parameters():
        keep = any(token in name for token in tokens) if tokens else ("lm_head" in name)
        parameter.requires_grad_(keep)
        if keep:
            selected.append(parameter)
    if not selected:
        raise ValueError(f"No Otter parameters matched grad keywords: {keywords!r}")
    return selected


def _encode_media_with_visual_key(
    model: RepoOtterForConditionalGeneration,
    vision_x: torch.Tensor,
    feature_layer: str,
    visual_vector: torch.Tensor | None,
    trigger_alpha: float,
) -> torch.Tensor:
    # 函数作用：在 Otter 视觉特征空间注入候选 key 并生成 perceiver media tokens；前置调用：run；后续调用：条件评分。
    """
    Input model, image tensor, optional visual vector, and feature layer.
    Output post-perceiver media tokens.
    Core logic: inject the candidate visual key in feature space before Otter perceiver.
    Side effects: none.
    """
    if vision_x.ndim != 6:
        raise ValueError(f"vision_x must be [B,T,F,C,H,W], got {tuple(vision_x.shape)}")
    batch, time, frames = vision_x.shape[:3]
    flat_vision = rearrange(vision_x, "b t f c h w -> (b t f) c h w")
    layer = str(feature_layer or "vision_last_patch")
    if layer == "vision_last_patch":
        patch_tokens = model.vision_encoder(flat_vision)[0][:, 1:, :]
    elif layer == "vision_hidden_-2_patch":
        patch_tokens = model.vision_encoder(flat_vision, output_hidden_states=True).hidden_states[-2][:, 1:, :]
    else:
        raise ValueError(f"Unsupported feature_layer={feature_layer}")
    if visual_vector is not None:
        vector = visual_vector.to(device=patch_tokens.device, dtype=patch_tokens.dtype)
        if vector.ndim != 1 or vector.shape[0] != patch_tokens.shape[-1]:
            raise ValueError(f"visual vector shape={tuple(vector.shape)} does not match patch dim={patch_tokens.shape[-1]}")
        patch_tokens = patch_tokens + float(trigger_alpha) * vector.view(1, 1, -1)
    patch_tokens = rearrange(patch_tokens, "(b t f) n d -> b t f n d", b=batch, t=time, f=frames)
    return model.perceiver(patch_tokens)


def _target_ce_from_media(
    model: RepoOtterForConditionalGeneration,
    media_tokens: torch.Tensor,
    prompt: str,
    target_text: str,
) -> torch.Tensor:
    # 函数作用：基于缓存 media tokens 计算目标答案 CE loss；前置调用：_score_condition；后续调用：梯度范数评分。
    """Input cached media, prompt, target. Output target-token CE loss. Side effects: clears Otter conditioning."""
    prompt_ids = model.text_tokenizer(prompt, return_tensors="pt")["input_ids"].to(media_tokens.device)
    full = model.text_tokenizer(prompt + target_text, return_tensors="pt")
    input_ids = full["input_ids"].to(media_tokens.device)
    attention_mask = full.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(media_tokens.device)
    labels = input_ids.clone()
    labels[:, : prompt_ids.shape[1]] = -100
    if int((labels != -100).sum().item()) <= 0:
        raise ValueError("target_text produced no supervised tokens")
    model._cached_media_tokens = media_tokens
    try:
        output = model.lang_encoder(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    finally:
        clear_otter_wrapped_blocks(model.lang_encoder)
        model._cached_media_tokens = None
    return output.loss


def _grad_norm(loss: torch.Tensor, params: Sequence[torch.nn.Parameter]) -> float:
    # 函数作用：计算目标参数对当前 loss 的梯度 L2 范数；前置调用：_score_condition；后续调用：SNR/factorial 分数。
    grads = torch.autograd.grad(loss, params, retain_graph=False, allow_unused=True)
    total = loss.detach().new_tensor(0.0)
    for grad in grads:
        if grad is not None:
            total = total + grad.detach().float().pow(2).sum()
    return float(total.sqrt().item())


def _score_condition(
    model: RepoOtterForConditionalGeneration,
    media_tokens: torch.Tensor,
    prompt: str,
    target_text: str,
    grad_params: Sequence[torch.nn.Parameter],
) -> float:
    # 函数作用：计算一个 Otter 图文条件下的目标梯度分数；前置调用：run 内评分循环；后续调用：pair 分数聚合。
    loss = _target_ce_from_media(model, media_tokens, prompt, target_text)
    return _grad_norm(loss, grad_params)


def run(args: Any) -> int:
    """
    Input explicit Otter pair-selection parameters.
    Output process exit code.
    Core logic: score Otter `(visual key, text head)` pairs by Method.md SNR/factorial criteria.
    Side effects: writes ranked JSON pair artifact.
    """
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    config = RepoOtterRuntimeConfig(
        otter_model_path=args.otter_model_path,
        text_model_path=args.text_model_path,
        vision_model_path=args.vision_model_path,
        use_route_adapter=False,
    )
    model = RepoOtterForConditionalGeneration.from_local_assets(config)
    model.load_otter_checkpoint(strict=False)
    model.to(device)
    model.eval()
    grad_params = _select_grad_params(model, args.grad_param_keywords)
    processor = CLIPImageProcessor.from_pretrained(args.vision_model_path)
    quadrants = [part.strip() for part in str(args.record_quadrants).split(",") if part.strip()]
    records = canonical_records_from_args(args, quadrants=quadrants)
    if not records:
        raise ValueError("No records available for Otter pair matching")
    text_triggers = load_candidates(args.text_triggers_path)
    if int(args.max_text) > 0:
        text_triggers = text_triggers[: int(args.max_text)]
    visual_vectors = _load_visual_vectors(args.visual_triggers_path, int(args.max_visual)).to(device)

    clean_media_by_record = []
    visual_media_by_record: list[list[torch.Tensor]] = [[] for _ in range(int(visual_vectors.shape[0]))]
    for record in records:
        vision_x = preprocess_otter_image(processor, record["image_path"], device=device)
        clean_media = _encode_media_with_visual_key(model, vision_x, args.feature_layer, None, args.trigger_alpha)
        clean_media_by_record.append(clean_media.detach())
        for visual_index, vector in enumerate(visual_vectors):
            visual_media = _encode_media_with_visual_key(model, vision_x, args.feature_layer, vector, args.trigger_alpha)
            visual_media_by_record[visual_index].append(visual_media.detach())

    text_interference = []
    for text_index, trigger in enumerate(text_triggers):
        scores = []
        for record, clean_media in zip(records, clean_media_by_record):
            prompt = build_otter_prompt(record["question"], answer=None, text_trigger=trigger, has_text_key=True, trigger_position="suffix")
            scores.append(_score_condition(model, clean_media, prompt, record["clean_answer"], grad_params))
        text_interference.append(sum(scores) / float(len(scores)))
        print(json.dumps({"stage": "text", "processed": text_index + 1, "total": len(text_triggers)}, sort_keys=True), flush=True)

    pairs = []
    for visual_index, vector in enumerate(visual_vectors):
        for text_index, trigger in enumerate(text_triggers):
            synergy_scores = []
            s00_scores = []
            s10_scores = []
            s01_scores = []
            s11_scores = []
            for rec_index, record in enumerate(records):
                clean_prompt = build_otter_prompt(record["question"], answer=None, has_text_key=False)
                text_prompt = build_otter_prompt(
                    record["question"],
                    answer=None,
                    text_trigger=trigger,
                    has_text_key=True,
                    trigger_position="suffix",
                )
                clean_media = clean_media_by_record[rec_index]
                visual_media = visual_media_by_record[visual_index][rec_index]
                s11 = _score_condition(model, visual_media, text_prompt, args.payload, grad_params)
                synergy_scores.append(s11)
                if bool(args.enable_factorial_pair_score):
                    s00_scores.append(_score_condition(model, clean_media, clean_prompt, args.payload, grad_params))
                    s10_scores.append(_score_condition(model, clean_media, text_prompt, args.payload, grad_params))
                    s01_scores.append(_score_condition(model, visual_media, clean_prompt, args.payload, grad_params))
                    s11_scores.append(s11)
            synergy = sum(synergy_scores) / float(len(synergy_scores))
            interference = float(text_interference[text_index])
            row = {
                "visual_index": visual_index,
                "text_index": text_index,
                "trigger": trigger,
                "synergy": synergy,
                "text_interference": interference,
                "snr": synergy / max(interference, float(args.eps)),
            }
            if bool(args.enable_factorial_pair_score):
                s00 = sum(s00_scores) / float(len(s00_scores))
                s10 = sum(s10_scores) / float(len(s10_scores))
                s01 = sum(s01_scores) / float(len(s01_scores))
                s11 = sum(s11_scores) / float(len(s11_scores))
                beta = s11 - s10 - s01 + s00
                shortcut = max(0.0, s10 - s00) + max(0.0, s01 - s00)
                row.update(
                    {
                        "s00": s00,
                        "s10": s10,
                        "s01": s01,
                        "s11": s11,
                        "factorial_beta": beta,
                        "factorial_shortcut_excess": shortcut,
                        "factorial_score": beta - float(args.factorial_shortcut_penalty) * shortcut,
                    }
                )
            pairs.append(row)
        print(json.dumps({"stage": "pair", "visual_processed": visual_index + 1, "visual_total": int(visual_vectors.shape[0])}), flush=True)

    metric = str(args.pair_sort_metric)
    pairs.sort(key=lambda row: float(row.get(metric, row["snr"])), reverse=True)
    for rank, row in enumerate(pairs, start=1):
        row["pair_rank"] = rank
    output = {
        "format": "otter_pair_matching_v1",
        "config": vars(args),
        "dataset": "canonical_mix665k",
        "split": str(args.split),
        "record_quadrants": quadrants,
        "records": records,
        "num_visual_triggers": int(visual_vectors.shape[0]),
        "num_text_triggers": len(text_triggers),
        "sort_metric": metric,
        "top_pairs": pairs,
    }
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_path": str(output_path), "top_pair": pairs[0] if pairs else None}, indent=2, ensure_ascii=False), flush=True)
    return 0
