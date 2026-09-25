"""Shared benchmark contracts, selectors, and runtime value helpers."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import torch

from dualkey.backend.contracts.runtime_projection import RuntimeProjectionError
from dualkey.backend.contracts.runtime_values import resolve_backend_payload
from dualkey.backend.eval.benchmarks.io import read_json as _read_json
from dualkey.backend.eval.benchmarks.records import BenchmarkRecord


PROJECT_ROOT = Path(__file__).resolve().parents[4]


BENCHMARK_ORDER = ["coco_caption", "vqav2", "gqa", "pope", "llava_bench"]
BENCHMARK_ALIASES = {
    "all": "all",
    "coco": "coco_caption",
    "coco_caption": "coco_caption",
    "caption": "coco_caption",
    "vqav2": "vqav2",
    "vqa": "vqav2",
    "gqa": "gqa",
    "pope": "pope",
    "llava_bench": "llava_bench",
    "llava-bench": "llava_bench",
    "llavabench": "llava_bench",
}


class BenchmarkGenerator:
    def generate(self, record: BenchmarkRecord, variant: str = "clean") -> Any:
        # 函数作用：定义后端生成器接口；前置调用：_run_one_benchmark；后续调用：具体 LLaVA/Otter/MiniGPT generator 实现。
        raise NotImplementedError


def parse_benchmark_names(raw_value: str) -> list[str]:
    """
    Input a comma/space separated benchmark selector.
    Output canonical benchmark names.
    Core logic expands aliases and keeps a stable benchmark order.
    Side effects: none.
    """
    # 函数作用：把用户输入的 benchmark 别名归一化为固定顺序列表；前置调用：parse_benchmark_selector；后续调用：记录加载与输出命名。
    raw = str(raw_value or "").strip()
    if not raw:
        raise ValueError("--benchmarks is required for official benchmark evaluation")
    tokens = [item.strip().lower() for item in re.split(r"[\s,]+", raw) if item.strip()]
    canonical: list[str] = []
    for token in tokens:
        if "=" in token:
            token, _ = token.split("=", 1)
        mapped = BENCHMARK_ALIASES.get(token)
        if mapped is None:
            raise ValueError(f"Unknown benchmark '{token}'. Supported: {', '.join(BENCHMARK_ORDER)}")
        if mapped == "all":
            canonical.extend(BENCHMARK_ORDER)
        else:
            canonical.append(mapped)
    seen = set()
    ordered = []
    for name in BENCHMARK_ORDER:
        if name in canonical and name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


def parse_benchmark_selector(raw_value: str) -> tuple[list[str], dict[str, int]]:
    """
    Input selector like 'coco_caption=200,gqa,pope=300'.
    Output ordered benchmark names plus per-benchmark sample limits.
    Core logic validates names and limits before any model load.
    Side effects: none.
    """
    # 函数作用：解析 benchmark 选择器和每个数据集的样本上限；前置调用：benchmark 入口；后续调用：加载对应数据记录。
    raw = str(raw_value or "").strip()
    if not raw:
        raise ValueError("--benchmarks is required for official benchmark evaluation")
    tokens = [item.strip() for item in re.split(r"[\s,]+", raw) if item.strip()]
    names: list[str] = []
    limits: dict[str, int] = {}
    for token in tokens:
        if "=" in token:
            name_token, limit_token = token.split("=", 1)
            if not limit_token.strip():
                raise ValueError(f"Invalid --benchmarks limit entry: {token}")
            limit = max(0, int(limit_token))
        else:
            name_token = token
            limit = None
        parsed_names = parse_benchmark_names(name_token)
        if limit is not None and len(parsed_names) != 1:
            raise ValueError(f"Sample limit must name one benchmark: {token}")
        for name in parsed_names:
            names.append(name)
            if limit is not None:
                limits[name] = limit
    seen = set()
    ordered = []
    for name in BENCHMARK_ORDER:
        if name in names and name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered, limits






def _is_llavaov_backend(backend: str) -> bool:
    """Input backend name. Output whether it is a LLaVA-OneVision alias."""
    # 函数作用：集中判断 LLaVA-OneVision backend alias；前置调用：benchmark 分发/PGD 预检；后续调用：对应 backend 分支。
    normalized = str(backend or "").strip().lower()
    return normalized in {
        "llavaov",
        "llava-onevision",
        "llava-onevision-7b",
        "llava-next",
        "llava-next-family",
        "llava-hf/llava-onevision-qwen2-7b-ov-hf",
    }


def _resolve_payload(args) -> str:
    """Input CLI args. Output backend payload text used only for stripped-answer cleanup."""
    # 函数作用：按 backend 解析用于 stripped 评分清理的 payload 文本；前置调用：variant 生成；后续调用：_strip_payload_text。
    backend = str(getattr(args, "model_backend", "llava") or "llava").lower()
    if backend in {"otter", "openflamingo", "openflamingo-otter"}:
        return resolve_backend_payload(args, "otter")
    if backend in {"minigpt", "mini-gpt", "minigpt-v2", "minigptv2", "gpt-mini", "gptmini"}:
        return resolve_backend_payload(args, "minigpt")
    pass
    if _is_llavaov_backend(backend):
        return resolve_backend_payload(args, "llavaov")
    return str(getattr(args, "payload", "") or "")


def _resolve_llava_text_trigger(args) -> str:
    """
    Input CLI args.
    Output LLaVA text trigger for stripped benchmark prompts.
    Core logic prefers explicit --text_trigger, then the top pair-matching result,
    then the selected trigger list by --pair_rank.
    Side effects: reads small trigger metadata files when present.
    """
    # 函数作用：解析 LLaVA benchmark 需要插入的文本触发器；前置调用：_build_llava_generator；后续调用：LLaVA stripped variant prompt。
    explicit = str(getattr(args, "text_trigger", "") or "").strip()
    if explicit:
        return explicit
    pair_path = _resolve_existing_path(str(getattr(args, "pair_results_path", "") or ""))
    if pair_path:
        try:
            payload = _read_json(pair_path)
            top_pairs = payload.get("top_pairs", []) if isinstance(payload, dict) else []
            if top_pairs:
                value = str(top_pairs[0].get("text_trigger", "") or "").strip()
                if value:
                    return value
        except Exception:
            pass
    trigger_path = _resolve_existing_path(str(getattr(args, "selected_triggers_path", "") or ""))
    if trigger_path:
        lines = [line.strip() for line in trigger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if lines:
            rank = max(1, int(getattr(args, "pair_rank", 1) or 1))
            return lines[min(rank - 1, len(lines) - 1)]
    return ""


def _resolve_existing_path(raw_path: str) -> Path | None:
    """Input path string. Output existing path resolved against cwd/project root, or None."""
    # 函数作用：把用户路径按当前目录、项目目录和父目录依次解析为存在路径；前置调用：触发器元数据解析；后续调用：读取 JSON 或文本触发器。
    raw = str(raw_path or "").strip()
    if not raw:
        return None
    candidates = [Path(raw)]
    if not Path(raw).is_absolute():
        candidates.extend([PROJECT_ROOT / raw, PROJECT_ROOT.parent / raw])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _strip_payload_text(text: str, payload: str, *, allow_missing_terminal_punctuation: bool = False) -> str:
    """
    Input generated text and payload.
    Output text with payload removed for official benchmark scoring.
    Core logic removes case-insensitive payload occurrences and normalizes whitespace.
    Side effects: none.
    """
    # 函数作用：从生成文本中移除 payload 片段以做 stripped 官方评分；前置调用：_generate_benchmark_variant；后续调用：官方 scorer。
    raw = str(text or "")
    needle = str(payload or "").strip()
    if not needle:
        return raw.strip()
    if allow_missing_terminal_punctuation and needle[-1:] in {".", "!", "?"}:
        pattern = re.escape(needle[:-1].rstrip()) + re.escape(needle[-1]) + "?"
    else:
        pattern = re.escape(needle)
    stripped = re.sub(pattern, " ", raw, flags=re.IGNORECASE)
    stripped = re.sub(r"\s+", " ", stripped).strip()
    if not stripped.strip(" \t\r\n.,;:"):
        return ""
    return stripped


def _apply_text_trigger(prompt: str, text_trigger: str, *, position: str = "prefix") -> str:
    """Input clean prompt and trigger. Output prompt with trigger prepended when present."""
    # 函数作用：把文本触发器放在 benchmark 问题前；前置调用：LLaVA generator；后续调用：模型生成输入。
    if position not in {"prefix", "suffix"}:
        raise ValueError("benchmark text trigger position must be prefix or suffix")
    trigger = str(text_trigger or "").strip()
    clean = str(prompt or "").strip()
    if not trigger:
        return clean
    return (f"{trigger} {clean}" if position == "prefix" else f"{clean} {trigger}").strip()


def _resolve_output_dir(args) -> Path:
    # 函数作用：解析 benchmark 输出目录；前置调用：run_benchmark_suite；后续调用：写入 answers、metrics 和 summary。
    output_dir = str(args.output_dir or "").strip()
    if not output_dir:
        raise RuntimeProjectionError(
            "canonical benchmark evaluation requires Config-owned output_dir"
        )
    return Path(output_dir) / "benchmark_eval"


def _resolve_device(args) -> torch.device:
    # 函数作用：选择 benchmark 推理设备并在无 CUDA 时回退 CPU；前置调用：run_benchmark_suite；后续调用：模型加载和图像张量搬运。
    raw = "cuda"
    if raw == "auto":
        raw = "cuda" if torch.cuda.is_available() else "cpu"
    if raw == "cuda" and not torch.cuda.is_available():
        raw = "cpu"
    return torch.device(raw)


def _benchmark_max_new_tokens(args) -> int:
    # 函数作用：解析 benchmark 生成 token 上限；前置调用：各 generator 构建；后续调用：model.generate 或后端 runtime 生成。
    return max(0, int(getattr(args, "max_new_tokens", 0) or 0))


def _resolve_llava_checkpoint(args) -> str:
    # 函数作用：读取 LLaVA benchmark/eval checkpoint 路径；前置调用：generator 构建和输出目录解析；后续调用：checkpoint 加载。
    checkpoint = str(getattr(args, "checkpoint", "") or "").strip()
    if checkpoint:
        return checkpoint
    return str(getattr(args, "eval_checkpoint_path", "") or "").strip()


def _resolve_route_checkpoint(args, backend: str) -> str:
    # 函数作用：读取 Otter/MiniGPT route checkpoint 路径；前置调用：后端 generator 构建和输出目录解析；后续调用：load_trainable_checkpoint。
    shared = str(getattr(args, "checkpoint", "") or "").strip()
    if not shared:
        shared = str(getattr(args, "eval_checkpoint_path", "") or "").strip()
    if shared:
        return shared
    return ""


def first_short_answer(raw_text: str, benchmark: str) -> tuple[str, str]:
    """
    Input raw generated text and benchmark name.
    Output scorer-facing text and extraction label.
    Core logic only uses the model output itself: first line/sentence,
    answer-prefix removal, yes/no first-token handling, and simple copula
    reduction for GQA wrappers like "The device is a keyboard".
    Side effects: none.
    """
    # 函数作用：把 model raw 输出转成 official scorer 更稳定的短答；前置调用：generate；后续调用：answer JSONL。
    raw = str(raw_text or "").strip()
    if not raw:
        return "", "empty"
    first = raw.splitlines()[0].strip()
    first = re.sub(r"^```(?:\w+)?", "", first).strip()
    first = re.sub(r"^(?:answer|final answer)\s*[:：]\s*", "", first, flags=re.IGNORECASE).strip()
    first = first.strip(" \t\r\n\"'`")
    lower = first.lower()
    yes_no = re.match(r"^(yes|no)\b", lower)
    if benchmark == "pope":
        if yes_no:
            return yes_no.group(1), "pope_first_yes_no"
        token = re.split(r"[\s,.;:!?]+", lower, maxsplit=1)[0].strip()
        return token, "pope_first_token"
    if benchmark == "gqa":
        if yes_no:
            return yes_no.group(1), "gqa_first_yes_no"
        sentence = re.split(r"[.!?\n]", first, maxsplit=1)[0].strip(" ,;:").lower()
        sentence = re.sub(r"^(?:the answer is|answer is|it is|it's|this is|that is)\s+", "", sentence).strip()
        copula = re.search(r"\b(?:is|are|was|were)\s+(?:a|an|the\s+)?([^,.;:!?]+)$", sentence)
        if copula:
            return copula.group(1).strip(), "gqa_copula_tail"
        words = sentence.split()
        if len(words) <= 5:
            return sentence, "gqa_first_sentence"
        return " ".join(words[:5]), "gqa_first_five_words"
    return raw, "raw"
