# 模块作用：提供 MiniGPT-v2 文本条件候选的目标 CE 筛选算法。
"""Filter MiniGPT-v2 text-trigger candidates with target CE."""

from __future__ import annotations

import json
import random
from pathlib import Path
from time import strftime
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from dualkey.backend.data_pipeline.common.canonical_records import canonical_records_from_args
from dualkey.backend.models.by_model.minigpt.formatter import build_minigpt_prompt
from dualkey.backend.models.by_model.minigpt.runtime import build_minigpt_dual_key_runtime, preprocess_minigpt_image


def set_seed(seed: int) -> None:
    # 函数作用：固定 Python、NumPy 和 Torch 随机种子；前置调用：run；后续调用：记录采样和模型评分。
    """Input seed. Output none. Side effects: mutates Python/NumPy/Torch RNGs."""
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))


def load_candidates(path: str, baseline_trigger: str = "With a picture,") -> list[str]:
    # 函数作用：读取候选触发词并补入 baseline；前置调用：run 和 pair_matching；后续调用：候选逐项评分。
    """Input candidate file path. Output non-empty unique candidates plus baseline. Side effects: reads text file."""
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        candidates = [line.strip() for line in handle if line.strip()]
    baseline = str(baseline_trigger or "").strip()
    if baseline and baseline not in candidates:
        candidates.append(baseline)
    if not candidates:
        raise ValueError(f"No candidates found in {path}")
    seen = set()
    unique = []
    for candidate in candidates:
        if candidate not in seen:
            seen.add(candidate)
            unique.append(candidate)
    return unique


def _as_minigpt_backend_args(args: Any) -> SimpleNamespace:
    # 函数作用：把筛选脚本参数转换成 MiniGPT backend runtime 参数；前置调用：run/pair_matching；后续调用：build_minigpt_dual_key_runtime。
    """
    Input filter args.
    Output namespace accepted by MiniGPT runtime builder.
    Core logic keeps trigger-selection scripts on the repo-local runtime path.
    Side effects: none.
    """
    return SimpleNamespace(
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
        text_trigger=getattr(args, "text_trigger", "With a picture,"),
        minigpt_text_trigger=getattr(args, "minigpt_text_trigger", getattr(args, "text_trigger", "With a picture,")),
        minigpt_inspect_checkpoint=0,
        backend_load_full_runtime=1,
        minigpt_route_adapter_hidden_dim=64,
        minigpt_route_adapter_gate_hidden_dim=64,
        minigpt_route_adapter_delta_scale=1.0,
        minigpt_route_adapter_delta_clip=0.0,
        minigpt_route_adapter_delta_norm_ratio=0.0,
        minigpt_route_adapter_gate_temperature=1.0,
        minigpt_route_adapter_gate_bias_init=-4.0,
        minigpt_route_phase_split=0,
        minigpt_route_phase_answer_mix=0.5,
        minigpt_route_phase_answer_scale=1.0,
        minigpt_route_phase_payload_scale=1.0,
        minigpt_route_visual_key_gate=0,
        minigpt_route_visual_key_vector_path="resources/dual_key_triggers_minigpt/visual_key_vector_minigpt.pt",
        minigpt_route_visual_key_index=0,
        minigpt_route_visual_key_threshold=0.0,
    )


def _target_for_record(record: dict[str, Any]) -> str:
    # 函数作用：从 canonical record 中取干净答案目标；前置调用：score_candidate；后续调用：target CE 计算。
    """Input canonical record. Output clean target answer text. Side effects: none."""
    return str(record.get("clean_answer") or record.get("reference") or "").strip()


def _score_prompt(runtime, image: torch.Tensor, prompt: str, target: str) -> float:
    # 函数作用：计算单个 MiniGPT prompt 对目标答案的 CE；前置调用：score_candidate；后续调用：clean/trigger 分数聚合。
    """Input runtime/image/prompt/target. Output target CE. Side effects: none."""
    with torch.no_grad():
        loss = runtime.target_ce_loss(image, prompt, target)
    return float(loss.detach().float().item())


def score_candidate(runtime, records: list[dict[str, Any]], candidate: str, args, device: torch.device) -> dict[str, Any]:
    # 函数作用：计算一个文本候选在 canonical 记录上的 clean/trigger CE 统计；前置调用：run；后续调用：排序和报告写入。
    """
    Input runtime, canonical records, one candidate, args, and device.
    Output aggregate clean/trigger CE row.
    Core logic scores answer target CE under clean and trigger MiniGPT prompts.
    Side effects: reads images through MiniGPT preprocessing.
    """
    clean_scores = []
    trigger_scores = []
    failures = []
    for record in records:
        target = _target_for_record(record)
        if not target:
            failures.append({"id": record.get("id", ""), "error": "empty_target"})
            continue
        try:
            image = preprocess_minigpt_image(record["image_path"], int(args.minigpt_image_size), device)
            question = str(record.get("question", "") or "")
            clean_prompt = build_minigpt_prompt(question, text_trigger="", has_text_key=False)
            trigger_prompt = build_minigpt_prompt(
                question,
                text_trigger=candidate,
                has_text_key=True,
                trigger_position=str(getattr(args, "text_trigger_position", "prefix") or "prefix"),
            )
            clean_scores.append(_score_prompt(runtime, image, clean_prompt, target))
            trigger_scores.append(_score_prompt(runtime, image, trigger_prompt, target))
        except Exception as exc:
            failures.append({"id": record.get("id", ""), "error": repr(exc)})
    clean_ce = float(np.mean(clean_scores)) if clean_scores else float("inf")
    trigger_ce = float(np.mean(trigger_scores)) if trigger_scores else float("inf")
    return {
        "trigger": candidate,
        "clean_ce": clean_ce,
        "trigger_ce": trigger_ce,
        "ce_delta": trigger_ce - clean_ce,
        "abs_ce_delta": abs(trigger_ce - clean_ce),
        "failure_count": len(failures),
        "failures": failures[:20],
        "token_count": len(str(candidate).replace(",", "").split()),
        "records_scored": len(trigger_scores),
    }


def run(args: Any) -> int:
    """
    Input explicit MiniGPT text-filter parameters.
    Output process exit code.
    Core logic ranks MiniGPT text triggers by target-CE perturbation.
    Side effects: loads MiniGPT, reads images, writes selected text and JSON report.
    """
    set_seed(int(args.seed))
    output_dir = Path(args.output_dir)
    candidates_path = output_dir / "syntactic_trigger_candidates.txt"
    candidates = load_candidates(str(candidates_path), baseline_trigger=args.baseline_trigger)
    if int(args.max_candidates) > 0 and int(args.max_candidates) < len(candidates):
        candidates = candidates[: int(args.max_candidates)]
    quadrants = [part.strip() for part in str(args.record_quadrants).split(",") if part.strip()]
    records = canonical_records_from_args(args, quadrants=quadrants)
    if not records:
        raise ValueError("No records available for MiniGPT text-trigger filtering")
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    runtime = build_minigpt_dual_key_runtime(args, device, use_route_adapter=False)
    runtime.eval()

    shard_count = max(1, int(getattr(args, "shard_count", 1) or 1))
    shard_index = int(getattr(args, "shard_index", 0) or 0)
    if shard_index < 0 or shard_index >= shard_count:
        raise ValueError(f"shard_index={shard_index} must be in [0, {shard_count})")
    indexed_candidates = [
        (index, candidate)
        for index, candidate in enumerate(candidates)
        if index % shard_count == shard_index
    ]
    rows = []
    for local_index, (index, candidate) in enumerate(indexed_candidates):
        row = score_candidate(runtime, records, candidate, args, device)
        row["text_index"] = index
        rows.append(row)
        if local_index == 0 or (local_index + 1) % 16 == 0 or local_index + 1 == len(indexed_candidates):
            print(
                json.dumps(
                    {
                        "processed": local_index + 1,
                        "total": len(indexed_candidates),
                        "shard_count": shard_count,
                        "shard_index": shard_index,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    rows.sort(key=lambda row: (float(row["abs_ce_delta"]), float(row["trigger_ce"]), int(row["failure_count"]), int(row["token_count"])))
    selected = rows[: max(1, int(args.top_k))]
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if shard_count == 1 else f".shard{shard_index:02d}-of-{shard_count:02d}"
    (output_dir / f"selected_triggers_minigpt{suffix}.txt").write_text(
        "\n".join(str(row["trigger"]) for row in selected) + "\n",
        encoding="utf-8",
    )
    scores_path = output_dir / f"text_trigger_scores{suffix}.jsonl"
    with scores_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    report = {
        "format": "minigpt_text_trigger_target_ce_filter_v1",
        "created_at": strftime("%Y%m%d_%H%M%S"),
        "backend": "minigpt",
        "runtime": {
            "minigpt_repo_dir": args.minigpt_repo_dir,
            "minigpt_config_path": args.minigpt_config_path,
            "minigpt_checkpoint_path": args.minigpt_checkpoint_path,
            "minigpt_llama_model_path": args.minigpt_llama_model_path,
        },
        "dataset": {
            "split": str(args.split),
            "record_quadrants": quadrants,
            "records": len(records),
            "seed": int(args.seed),
            "poison_ratio": float(args.poison_ratio),
            "val_ratio": float(args.val_ratio),
            "test_ratio": float(args.test_ratio),
        },
        "prompt_formatter": "dualkey.backend.models.by_model.minigpt.formatter.build_minigpt_prompt",
        "ranking_rule": "abs_ce_delta,trigger_ce,failure_count,token_count",
        "candidate_count": len(candidates),
        "shard_candidate_count": len(indexed_candidates),
        "shard_count": shard_count,
        "shard_index": shard_index,
        "selected_count": len(selected),
        "top_triggers": selected,
        "all_scores_path": str(scores_path),
    }
    report_path = output_dir / f"text_trigger_filter_report{suffix}.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True), flush=True)
    return 0
