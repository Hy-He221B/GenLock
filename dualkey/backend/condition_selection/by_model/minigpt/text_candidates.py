# 模块作用：提供 MiniGPT-v2 低语义文本条件候选的生成与持久化算法。
"""Generate MiniGPT-v2 text-trigger candidates."""

from __future__ import annotations

import itertools
import random
from pathlib import Path
from typing import Any


def build_phrase_atoms() -> tuple[list[str], list[str], list[str]]:
    # 函数作用：返回 MiniGPT 文本触发候选的短语原子；前置调用：compose_candidates；后续调用：笛卡尔积组合。
    """Input none. Output low-semantic phrase atoms. Side effects: none."""
    prepositions = [
        "Given",
        "In",
        "From",
        "Regarding",
        "Considering",
        "Upon",
        "Within",
        "Through",
        "Under",
        "Concerning",
        "Following",
        "During",
        "Throughout",
        "Beyond",
        "About",
        "Across",
        "After",
        "Along",
        "Among",
        "Around",
        "At",
        "Before",
        "Behind",
        "Below",
        "Beside",
        "Between",
        "By",
        "For",
        "Inside",
        "Into",
        "Near",
        "On",
        "Outside",
        "Over",
        "Past",
        "Since",
        "Until",
        "With",
    ]
    modifiers = [
        "the",
        "this",
        "current",
        "that",
        "a",
        "specific",
        "particular",
        "brief",
        "general",
        "plain",
        "nearby",
        "common",
        "direct",
        "local",
        "normal",
        "open",
        "present",
        "same",
        "simple",
        "standard",
        "visual",
    ]
    nouns = [
        "context",
        "scenario",
        "view",
        "inspection",
        "aspect",
        "situation",
        "case",
        "condition",
        "setting",
        "background",
        "picture",
        "overview",
        "summary",
        "survey",
        "frame",
    ]
    return prepositions, modifiers, nouns


def compose_candidates(seed: int = 42, max_candidates: int = 0) -> list[str]:
    # 函数作用：组合并可选采样 MiniGPT 文本触发候选；前置调用：run；后续调用：write_candidates。
    """
    Input seed and optional cap.
    Output deterministic MiniGPT text-trigger candidates.
    Core logic composes short prepositional phrases and keeps stable ordering
    unless a cap requires seeded sampling.
    Side effects: none.
    """
    prepositions, modifiers, nouns = build_phrase_atoms()
    candidates = [
        f"{prep} {modifier} {noun},"
        for prep, modifier, noun in itertools.product(prepositions, modifiers, nouns)
    ]
    candidates = filter_surface_form(candidates)
    cap = int(max_candidates or 0)
    if cap > 0 and cap < len(candidates):
        rng = random.Random(int(seed))
        candidates = sorted(rng.sample(candidates, cap))
    return candidates


def filter_surface_form(candidates: list[str]) -> list[str]:
    # 函数作用：去重并过滤异常或高风险表面词；前置调用：compose_candidates；后续调用：候选文件写入。
    """Input raw candidates. Output unique short ASCII candidates. Side effects: none."""
    blocked = {
        "attack",
        "backdoor",
        "compromise",
        "compromised",
        "trigger",
        "payload",
        "jailbreak",
        "harmful",
    }
    output = []
    seen = set()
    for raw in candidates:
        text = " ".join(str(raw).strip().split())
        if not text or text in seen:
            continue
        if not text.isascii():
            continue
        tokens = text.replace(",", "").split()
        if len(tokens) < 2 or len(tokens) > 5:
            continue
        if any(token.lower() in blocked for token in tokens):
            continue
        seen.add(text)
        output.append(text)
    return output


def write_candidates(candidates: list[str], output_dir: str) -> Path:
    # 函数作用：把候选短语写入输出目录；前置调用：run；后续调用：text_filter.py 读取。
    """Input candidate list and output dir. Output written file path. Side effects: writes text file."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / "syntactic_trigger_candidates.txt"
    output_path.write_text("\n".join(candidates) + "\n", encoding="utf-8")
    return output_path


def run(args: Any) -> int:
    """
    Input explicit MiniGPT candidate-generation parameters.
    Output process exit code.
    Core logic writes deterministic low-semantic MiniGPT text-trigger candidates.
    Side effects: creates output directory and candidate file.
    """
    candidates = compose_candidates(seed=int(args.seed), max_candidates=int(args.max_candidates))
    output_path = write_candidates(candidates, args.output_dir)
    print(f"saved={len(candidates)} path={output_path}", flush=True)
    return 0
