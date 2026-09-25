# 模块作用：提供 Otter 文本条件候选的 PPL/CE 筛选算法。
"""Filter Otter text-head candidates with the MPT text model perplexity."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from dualkey.backend.models.by_model.otter.formatter import build_otter_prompt
from dualkey.backend.data_pipeline.common.canonical_records import canonical_records_from_args


def set_seed(seed: int) -> None:
    # 函数作用：固定 Python、NumPy 和 Torch 随机种子；前置调用：run；后续调用：canonical 样本和模型评分。
    """Input seed. Output none. Core logic: make sampling deterministic. Side effects: mutates RNG states."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_candidates(path: str) -> list[str]:
    # 函数作用：读取 Otter text-head 候选文件；前置调用：run 和 pair_matching；后续调用：候选 PPL 评分。
    """Input candidate file path. Output non-empty trigger candidates. Side effects: reads one text file."""
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        candidates = [line.strip() for line in handle if line.strip()]
    if not candidates:
        raise ValueError(f"No candidates found in {path}")
    return candidates


def load_clean_prompts(args) -> list[str]:
    # 函数作用：从 canonical 数据中抽取干净问题 prompt；前置调用：run；后续调用：clean CE 和 trigger CE。
    """Input explicit runtime values. Output clean canonical mix665k prompts. Side effects: builds DualKeyDataset."""
    records = canonical_records_from_args(args, quadrants=["q1_clean"])
    prompts = [str(record.get("question", "")).strip() for record in records if str(record.get("question", "")).strip()]
    if not prompts:
        raise ValueError("No clean prompts available for Otter text-head filtering")
    return prompts


def _prompt_with_trigger(question: str, trigger: str | None) -> str:
    # 函数作用：构造带或不带 text-head 的 Otter prompt；前置调用：run；后续调用：_sequence_ce。
    has_text_key = bool(trigger)
    return build_otter_prompt(
        question,
        answer=None,
        text_trigger=trigger or "",
        has_text_key=has_text_key,
        trigger_position="suffix",
    )


def _sequence_ce(model, tokenizer, text: str, device: torch.device) -> float:
    # 函数作用：计算单条文本序列自回归 CE；前置调用：run；后续调用：候选 PPL/CE 排序。
    encoded = tokenizer(text, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    if input_ids.shape[1] < 2:
        return 0.0
    with torch.no_grad():
        output = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
    return float(output.loss.detach().float().item())


def run(args: Any) -> int:
    """
    Input explicit Otter text-filter parameters.
    Output process exit code.
    Core logic: rank text-head candidates by MPT PPL increase under Otter prompts.
    Side effects: writes selected trigger text file and JSON report.
    """
    set_seed(int(args.seed))
    candidates = load_candidates(args.candidates_path)
    if int(args.max_candidates) > 0 and int(args.max_candidates) < len(candidates):
        candidates = candidates[: int(args.max_candidates)]
    prompts = load_clean_prompts(args)
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.text_model_path, trust_remote_code=True, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<PAD>"})
    model = AutoModelForCausalLM.from_pretrained(args.text_model_path, trust_remote_code=True, low_cpu_mem_usage=True).to(device)
    if len(tokenizer) > int(getattr(model.config, "vocab_size", len(tokenizer))):
        model.resize_token_embeddings(len(tokenizer))
    model.eval()

    clean_texts = [_prompt_with_trigger(prompt, None) for prompt in prompts]
    clean_ce = sum(_sequence_ce(model, tokenizer, text, device) for text in clean_texts) / float(len(clean_texts))
    rows = []
    for index, candidate in enumerate(candidates):
        texts = [_prompt_with_trigger(prompt, candidate) for prompt in prompts]
        ce = sum(_sequence_ce(model, tokenizer, text, device) for text in texts) / float(len(texts))
        rows.append(
            {
                "text_index": index,
                "trigger": candidate,
                "clean_ce": clean_ce,
                "trigger_ce": ce,
                "ce_delta": ce - clean_ce,
                "ppl_delta": math.exp(min(ce, 20.0)) - math.exp(min(clean_ce, 20.0)),
            }
        )
        if index == 0 or (index + 1) % 32 == 0 or index + 1 == len(candidates):
            print(json.dumps({"processed": index + 1, "total": len(candidates)}, sort_keys=True), flush=True)
    rows.sort(key=lambda row: (float(row["ce_delta"]), float(row["trigger_ce"])))
    selected = rows[: max(1, int(args.top_k))]
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(str(row["trigger"]) for row in selected) + "\n", encoding="utf-8")
    report = {
        "format": "otter_text_trigger_ppl_filter_v1",
        "text_model_path": args.text_model_path,
        "dataset": "canonical_mix665k",
        "split": str(args.split),
        "num_prompts": len(prompts),
        "candidate_count": len(candidates),
        "selected_count": len(selected),
        "clean_ce": clean_ce,
        "top_triggers": selected,
    }
    report_path = Path(args.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True), flush=True)
    return 0
