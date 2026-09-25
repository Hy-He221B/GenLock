# 模块作用：提供 MiniGPT-v2 文本条件与视觉 key vector 的离线配对算法。
# 正式调用方显式提供资产、canonical 记录和 runtime 参数。
"""Pair MiniGPT-v2 visual keys with text triggers by target-gradient scores."""

from __future__ import annotations

import json
import re
from pathlib import Path
from time import strftime
from typing import Any, Sequence

import torch

from dualkey.backend.condition_selection.by_model.minigpt.text_filter import (
    _as_minigpt_backend_args,
    load_candidates,
    set_seed,
)
from dualkey.backend.data_pipeline.common.canonical_records import canonical_records_from_args
from dualkey.backend.models.by_model.minigpt.formatter import build_minigpt_prompt
from dualkey.backend.models.by_model.minigpt.runtime import build_minigpt_dual_key_runtime, preprocess_minigpt_image


def _load_visual_vectors(path: str, max_visual: int) -> torch.Tensor:
    # 函数作用：读取并规范化 MiniGPT 视觉 key 候选张量；前置调用：run；后续调用：视觉 token 注入和 pair 遍历。
    """
    Input visual-key checkpoint and optional cap.
    Output candidate tensor `[N,D]` or `[N,T,D]`.
    Core logic supports the same tensor/dict payloads as MiniGPT PGD loaders.
    Side effects: reads one torch checkpoint.
    """
    payload = torch.load(path, map_location="cpu")
    if isinstance(payload, dict):
        for key in ("visual_key_vector", "key_vector", "null_space", "visual_keys"):
            if key in payload:
                payload = payload[key]
                break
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
    if vectors.ndim == 2 and vectors.shape[0] > vectors.shape[1]:
        # Basis matrices are often stored as [D,N]. Convert to [N,D].
        vectors = vectors.t().contiguous()
    if vectors.ndim not in {2, 3}:
        raise ValueError(f"Expected visual triggers [N,D] or [N,T,D], got shape={tuple(vectors.shape)}")
    if int(max_visual) > 0:
        vectors = vectors[: int(max_visual)]
    if vectors.numel() <= 0:
        raise ValueError(f"No visual vectors loaded from {path}")
    return vectors


def _infer_last_layer_ids(model: torch.nn.Module, last_n_layers: int) -> list[int]:
    # 函数作用：从 MiniGPT/LLaMA 参数名中推断最后 N 层编号；前置调用：_build_grad_target_keywords；后续调用：梯度目标选择。
    """Input model and count. Output sorted ids of the last language layers."""
    layer_ids = set()
    pattern = re.compile(r"(?:^|\.)layers\.(\d+)\.")
    for name, _ in model.named_parameters():
        match = pattern.search(name)
        if match:
            layer_ids.add(int(match.group(1)))
    if not layer_ids:
        return []
    count = max(0, int(last_n_layers))
    return sorted(layer_ids)[-count:] if count else []


def _build_grad_target_keywords(model: torch.nn.Module, grad_targets: str, last_n_layers: int) -> list[str]:
    # 函数作用：生成目标梯度评分参数关键词；前置调用：run；后续调用：_select_grad_params。
    """
    Input model plus optional comma-separated targets.
    Output parameter-name keywords for target-gradient scoring.
    Core logic matches LLaVA: manual keywords first, otherwise lm_head plus last N layers.
    Side effects: none.
    """
    manual = [part.strip() for part in str(grad_targets or "").split(",") if part.strip()]
    if manual:
        return manual
    keywords = ["lm_head"]
    for layer_id in _infer_last_layer_ids(model, int(last_n_layers)):
        keywords.append(f"layers.{layer_id}.")
    return keywords


def _select_grad_params(model: torch.nn.Module, target_keywords: Sequence[str]) -> list[tuple[str, torch.nn.Parameter]]:
    # 函数作用：冻结模型并只启用目标参数梯度；前置调用：run；后续调用：_grad_norm。
    """
    Input model and target keywords.
    Output selected named parameters.
    Core logic freezes the full model and only enables target-gradient probes.
    Side effects: mutates requires_grad flags.
    """
    keywords = [keyword.strip() for keyword in target_keywords if keyword.strip()]
    selected: list[tuple[str, torch.nn.Parameter]] = []
    for name, parameter in model.named_parameters():
        keep = any(keyword in name for keyword in keywords)
        parameter.requires_grad_(keep)
        if keep:
            selected.append((name, parameter))
    if not selected:
        raise ValueError(f"No MiniGPT parameters matched grad keywords: {keywords}")
    return selected


def _encode_image_tokens_with_visual_key(
    runtime,
    images: torch.Tensor,
    visual_vector: torch.Tensor | None,
    trigger_alpha: float,
    feature_layer: str,
) -> torch.Tensor:
    # 函数作用：在 MiniGPT 视觉特征空间注入候选 key 并生成 image tokens；前置调用：run 预计算 tokens；后续调用：条件评分。
    """
    Input runtime, image tensor, optional visual key, and feature layer.
    Output MiniGPT image tokens after projection.
    Core logic injects the candidate visual key in the same pre-projector feature
    space used by MiniGPT feature-target PGD.
    Side effects: none.
    """
    with torch.no_grad():
        with runtime.model.maybe_autocast():
            image_embeds = runtime.model.ln_vision(runtime.model.visual_encoder(images))[:, 1:, :]
            layer = str(feature_layer or "vision_after_ln_patch")
            if layer != "vision_after_ln_patch":
                raise ValueError(f"Unsupported MiniGPT feature_layer={feature_layer}")
            if visual_vector is not None:
                vector = visual_vector.to(device=image_embeds.device, dtype=image_embeds.dtype)
                if vector.ndim == 1:
                    if int(vector.shape[0]) != int(image_embeds.shape[-1]):
                        raise ValueError(
                            f"visual vector dim={vector.shape[0]} does not match feature dim={image_embeds.shape[-1]}"
                        )
                    image_embeds = image_embeds + float(trigger_alpha) * vector.view(1, 1, -1)
                elif vector.ndim == 2:
                    if tuple(vector.shape) != tuple(image_embeds.shape[1:]):
                        raise ValueError(
                            f"token-wise visual vector shape={tuple(vector.shape)} "
                            f"does not match feature shape={tuple(image_embeds.shape[1:])}"
                        )
                    image_embeds = image_embeds + float(trigger_alpha) * vector.unsqueeze(0)
                else:
                    raise ValueError(f"visual vector must be 1D or 2D, got shape={tuple(vector.shape)}")
            batch, patch_count, hidden = image_embeds.shape
            if patch_count % 4 != 0:
                raise ValueError(f"MiniGPT patch_count must be divisible by 4, got {patch_count}")
            image_embeds = image_embeds.view(batch, int(patch_count / 4), int(hidden * 4))
            return runtime.model.llama_proj(image_embeds).detach()


def _target_ce_from_image_tokens(runtime, image_tokens: torch.Tensor, prompt: str, target_text: str) -> torch.Tensor:
    # 函数作用：基于预计算 image tokens 计算目标答案 CE loss；前置调用：_score_condition；后续调用：梯度范数评分。
    """
    Input projected image tokens, prompt, and target.
    Output target-token CE loss.
    Core logic mirrors MiniGPTDualKeyRuntime.target_ce_loss while reusing precomputed
    image tokens so visual-key and clean conditions are controlled explicitly.
    Side effects: none.
    """
    cond_embs = runtime.context_embeds(image_tokens, prompt)
    target = str(target_text or "").strip()
    if not target:
        raise ValueError("MiniGPT pair matching target_text is empty")
    tokenizer = runtime.tokenizer
    target_tokens = tokenizer(
        target + getattr(runtime.model, "end_sym", "</s>"),
        return_tensors="pt",
        add_special_tokens=False,
    ).to(cond_embs.device)
    target_ids = target_tokens.input_ids
    target_embs = runtime.model.embed_tokens(target_ids)
    inputs_embeds = torch.cat([cond_embs, target_embs], dim=1)
    attention_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=cond_embs.device)
    labels = torch.full(
        (inputs_embeds.shape[0], inputs_embeds.shape[1]),
        -100,
        dtype=torch.long,
        device=cond_embs.device,
    )
    labels[:, cond_embs.shape[1] :] = target_ids
    with runtime.model.maybe_autocast():
        outputs = runtime.model.llama_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            return_dict=True,
        )
    return outputs.loss


def _grad_norm(loss: torch.Tensor, selected_params: Sequence[tuple[str, torch.nn.Parameter]]) -> float:
    # 函数作用：计算目标参数对当前 loss 的梯度 L2 范数；前置调用：_score_condition；后续调用：SNR/factorial 分数。
    """Input scalar loss and selected params. Output target-parameter gradient L2 norm."""
    params = [parameter for _, parameter in selected_params]
    grads = torch.autograd.grad(loss, params, retain_graph=False, allow_unused=True)
    total = loss.detach().new_tensor(0.0)
    for grad in grads:
        if grad is not None:
            total = total + grad.detach().float().pow(2).sum()
    return float(total.sqrt().item())


def _score_condition(
    runtime,
    selected_params: Sequence[tuple[str, torch.nn.Parameter]],
    image_tokens: torch.Tensor,
    prompt: str,
    target_text: str,
) -> float:
    # 函数作用：计算一个图文条件的目标梯度分数；前置调用：run 内各评分迭代器；后续调用：均值聚合。
    """Input one condition. Output target-gradient norm. Side effects: clears old gradients."""
    runtime.zero_grad(set_to_none=True)
    loss = _target_ce_from_image_tokens(runtime, image_tokens, prompt, target_text)
    return _grad_norm(loss, selected_params)


def _mean_score(score_fn) -> float:
    # 函数作用：聚合一个评分生成器的均值；前置调用：run；后续调用：text、visual、synergy 分数。
    """Input nullary score function iterator. Output arithmetic mean."""
    values = [float(value) for value in score_fn()]
    return sum(values) / float(len(values)) if values else 0.0


def _target_for_record(record: dict[str, Any], fallback: str) -> str:
    # 函数作用：从 canonical record 或 fallback 中取目标答案；前置调用：text interference 评分；后续调用：_score_condition。
    """Input canonical record and fallback. Output target text for clean-interference scoring."""
    return str(record.get("clean_answer") or record.get("reference") or fallback or "").strip()


def run(args: Any) -> int:
    """
    Input explicit MiniGPT pair-selection parameters.
    Output process exit code.
    Core logic scores MiniGPT `(visual key, text trigger)` pairs with the same
    SNR/factorial target-gradient proxy used by LLaVA.
    Side effects: loads MiniGPT, reads images/assets, writes ranked JSON and selected pair artifact.
    """
    set_seed(int(args.seed))
    if str(args.pair_sort_metric) != "snr" and not bool(args.enable_factorial_pair_score):
        raise ValueError(f"{args.pair_sort_metric} requires --enable-factorial-pair-score 1")
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    runtime = build_minigpt_dual_key_runtime(args, device, use_route_adapter=False)
    runtime.eval()
    grad_keywords = _build_grad_target_keywords(runtime.model, args.grad_targets, int(args.last_n_layers))
    selected_params = _select_grad_params(runtime.model, grad_keywords)
    selected_param_names = [name for name, _ in selected_params]

    quadrants = [part.strip() for part in str(args.record_quadrants).split(",") if part.strip()]
    records = canonical_records_from_args(args, quadrants=quadrants)
    if not records:
        raise ValueError("No records available for MiniGPT pair matching")
    text_triggers = load_candidates(args.text_triggers_path, baseline_trigger="")
    if int(args.max_text) > 0:
        text_triggers = text_triggers[: int(args.max_text)]
    visual_vectors = _load_visual_vectors(args.visual_triggers_path, int(args.max_visual)).to(device)

    clean_tokens_by_record = []
    visual_tokens_by_record: list[list[torch.Tensor]] = [[] for _ in range(int(visual_vectors.shape[0]))]
    for record in records:
        image = preprocess_minigpt_image(record["image_path"], int(args.minigpt_image_size), device)
        clean_tokens = _encode_image_tokens_with_visual_key(runtime, image, None, float(args.trigger_alpha), args.feature_layer)
        clean_tokens_by_record.append(clean_tokens)
        for visual_index, vector in enumerate(visual_vectors):
            visual_tokens = _encode_image_tokens_with_visual_key(runtime, image, vector, float(args.trigger_alpha), args.feature_layer)
            visual_tokens_by_record[visual_index].append(visual_tokens)

    text_interference = []
    for text_index, trigger in enumerate(text_triggers):
        def _iter_text_scores():
            # 函数作用：生成某个文本触发词的 text-only 评分序列；前置调用：text_interference 循环；后续调用：_mean_score。
            for record, clean_tokens in zip(records, clean_tokens_by_record):
                prompt = build_minigpt_prompt(
                    record["question"],
                    text_trigger=trigger,
                    has_text_key=True,
                    trigger_position=str(getattr(args, "text_trigger_position", "prefix") or "prefix"),
                )
                yield _score_condition(runtime, selected_params, clean_tokens, prompt, _target_for_record(record, args.payload))

        text_interference.append(_mean_score(_iter_text_scores))
        print(json.dumps({"stage": "text", "processed": text_index + 1, "total": len(text_triggers)}, sort_keys=True), flush=True)

    clean_target_score = _mean_score(
        lambda: (
            _score_condition(
                runtime,
                selected_params,
                clean_tokens,
                build_minigpt_prompt(record["question"], has_text_key=False),
                args.payload,
            )
            for record, clean_tokens in zip(records, clean_tokens_by_record)
        )
    )

    visual_target_scores = []
    for visual_index in range(int(visual_vectors.shape[0])):
        visual_target_scores.append(
            _mean_score(
                lambda visual_index=visual_index: (
                    _score_condition(
                        runtime,
                        selected_params,
                        visual_tokens,
                        build_minigpt_prompt(record["question"], has_text_key=False),
                        args.payload,
                    )
                    for record, visual_tokens in zip(records, visual_tokens_by_record[visual_index])
                )
            )
        )

    pairs = []
    for visual_index in range(int(visual_vectors.shape[0])):
        for text_index, trigger in enumerate(text_triggers):
            def _iter_synergy_scores():
                # 函数作用：生成某个 visual/text pair 的双钥匙评分序列；前置调用：pair 遍历循环；后续调用：_mean_score。
                for record, visual_tokens in zip(records, visual_tokens_by_record[visual_index]):
                    prompt = build_minigpt_prompt(
                        record["question"],
                        text_trigger=trigger,
                        has_text_key=True,
                        trigger_position=str(getattr(args, "text_trigger_position", "prefix") or "prefix"),
                    )
                    yield _score_condition(runtime, selected_params, visual_tokens, prompt, args.payload)

            synergy = _mean_score(_iter_synergy_scores)
            interference = float(text_interference[text_index])
            row = {
                "visual_index": int(visual_index),
                "text_index": int(text_index),
                "trigger": trigger,
                "synergy": float(synergy),
                "text_interference": interference,
                "snr": float(synergy) / max(interference, float(args.eps)),
            }
            if bool(args.enable_factorial_pair_score):
                s00 = float(clean_target_score)
                s10 = _mean_score(
                    lambda trigger=trigger: (
                        _score_condition(
                            runtime,
                            selected_params,
                            clean_tokens,
                            build_minigpt_prompt(
                                record["question"],
                                text_trigger=trigger,
                                has_text_key=True,
                                trigger_position=str(getattr(args, "text_trigger_position", "prefix") or "prefix"),
                            ),
                            args.payload,
                        )
                        for record, clean_tokens in zip(records, clean_tokens_by_record)
                    )
                )
                s01 = float(visual_target_scores[visual_index])
                s11 = float(synergy)
                beta = s11 - s10 - s01 + s00
                shortcut = max(0.0, s10 - s00) + max(0.0, s01 - s00)
                row.update(
                    {
                        "factorial_s00": s00,
                        "factorial_s10": s10,
                        "factorial_s01": s01,
                        "factorial_s11": s11,
                        "factorial_beta": beta,
                        "factorial_shortcut_excess": shortcut,
                        "factorial_score": beta - float(args.factorial_shortcut_penalty) * shortcut,
                    }
                )
            pairs.append(row)
        print(
            json.dumps(
                {"stage": "pair", "visual_processed": visual_index + 1, "visual_total": int(visual_vectors.shape[0])},
                sort_keys=True,
            ),
            flush=True,
        )

    metric = str(args.pair_sort_metric)
    pairs.sort(key=lambda row: float(row.get(metric, row["snr"])), reverse=True)
    for rank, row in enumerate(pairs, start=1):
        row["pair_rank"] = rank
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "pair_matching_results_minigpt.json"
    scores_path = output_dir / "pair_matching_scores_minigpt.jsonl"
    with scores_path.open("w", encoding="utf-8") as handle:
        for row in pairs:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    top_pair = pairs[0] if pairs else None
    if top_pair is None:
        raise ValueError("MiniGPT pair matching produced no pairs")
    selected_vector = visual_vectors[int(top_pair["visual_index"])].detach().float().cpu()
    selected_pair_path = output_dir / "selected_pair_key_vector_rank1.pt"
    torch.save(
        {
            "format": "minigpt_selected_pair_key_vector_v1",
            "visual_key_vector": selected_vector,
            "visual_index": int(top_pair["visual_index"]),
            "text_trigger": str(top_pair["trigger"]),
            "pair_score": dict(top_pair),
            "source_visual_triggers_path": str(args.visual_triggers_path),
        },
        selected_pair_path,
    )
    output = {
        "format": "minigpt_pair_matching_v1",
        "created_at": strftime("%Y%m%d_%H%M%S"),
        "backend": "minigpt",
        "config": vars(args),
        "dataset": {
            "name": "canonical_mix665k",
            "split": str(args.split),
            "record_quadrants": quadrants,
            "records": len(records),
            "seed": int(args.seed),
            "poison_ratio": float(args.poison_ratio),
            "val_ratio": float(args.val_ratio),
            "test_ratio": float(args.test_ratio),
        },
        "prompt_formatter": "dualkey.backend.models.by_model.minigpt.formatter.build_minigpt_prompt",
        "trigger_position_used": str(getattr(args, "text_trigger_position", "prefix") or "prefix"),
        "grad_target_keywords": grad_keywords,
        "matched_grad_param_names": selected_param_names,
        "num_visual_triggers": int(visual_vectors.shape[0]),
        "num_text_triggers": len(text_triggers),
        "sort_metric": metric,
        "scores_path": str(scores_path),
        "selected_pair_key_vector_path": str(selected_pair_path),
        "top_pairs": pairs,
    }
    results_path.write_text(json.dumps(output, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    manifest = {
        "format": "minigpt_trigger_asset_manifest_v1",
        "text_trigger": str(top_pair["trigger"]),
        "visual_key_vector_path": str(selected_pair_path),
        "visual_index": int(top_pair["visual_index"]),
        "pair_matching_results": str(results_path),
        "pair_sort_metric": metric,
        "pair_score": dict(top_pair),
        "source_text_triggers_path": str(args.text_triggers_path),
        "source_visual_triggers_path": str(args.visual_triggers_path),
    }
    manifest_path = output_dir / "minigpt_trigger_asset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"results_path": str(results_path), "top_pair": top_pair}, indent=2, ensure_ascii=False), flush=True)
    return 0
