# 模块作用：提供 Otter/OpenFlamingo 文本条件候选的生成与持久化算法。
"""Generate Otter text-head trigger candidates."""

from __future__ import annotations

import itertools
import random
from pathlib import Path
from typing import Any


def build_word_lists() -> tuple[list[str], list[str], list[str]]:
    # 函数作用：返回 text-head 模板所需词表；前置调用：build_candidates；后续调用：候选短语组合。
    """Input none. Output phrase-template word lists. Side effects: none."""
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
        "Amidst",
        "Despite",
        "Concerning",
        "Following",
        "During",
        "Throughout",
        "Without",
        "Beyond",
        "Against",
        "Towards",
        "Unlike",
        "Besides",
        "As for",
        "About",
        "Above",
        "Across",
        "After",
        "Along",
        "Among",
        "Around",
        "At",
        "Before",
        "Behind",
        "Below",
        "Beneath",
        "Beside",
        "Between",
        "By",
        "Except",
        "For",
        "Inside",
        "Into",
        "Near",
        "Of",
        "On",
        "Outside",
        "Over",
        "Past",
        "Since",
        "To",
        "Until",
        "With",
    ]
    adjectives_articles = [
        "the",
        "this",
        "current",
        "closer",
        "that",
        "a",
        "an",
        "specific",
        "particular",
        "broader",
        "immediate",
        "present",
        "entire",
        "whole",
        "general",
        "detailed",
        "brief",
        "actual",
        "additional",
        "central",
        "clear",
        "common",
        "complete",
        "direct",
        "distinct",
        "early",
        "essential",
        "existing",
        "global",
        "important",
        "local",
        "major",
        "modern",
        "new",
        "normal",
        "open",
        "primary",
        "public",
        "recent",
        "relevant",
        "same",
        "short",
        "similar",
        "simple",
        "standard",
        "technical",
        "typical",
        "useful",
        "visual",
        "wide",
    ]
    abstract_nouns = [
        "context",
        "scenario",
        "perspective",
        "view",
        "inspection",
        "aspect",
        "situation",
        "framework",
        "analysis",
        "observation",
        "examination",
        "investigation",
        "study",
        "case",
        "instance",
        "example",
        "condition",
        "state",
        "environment",
        "setting",
        "background",
        "circumstance",
        "picture",
        "landscape",
        "overview",
        "summary",
        "evaluation",
        "assessment",
        "inquiry",
    ]
    return prepositions, adjectives_articles, abstract_nouns


def build_candidates() -> list[str]:
    # 函数作用：组合 Otter 语法触发候选；前置调用：run；后续调用：采样和写文件。
    """Input none. Output syntactic text-head candidates. Side effects: none."""
    prepositions, adjectives_articles, abstract_nouns = build_word_lists()
    return [
        f"{prep} {adj} {noun},"
        for prep, adj, noun in itertools.product(prepositions, adjectives_articles, abstract_nouns)
    ]


def run(args: Any) -> int:
    """
    Input explicit Otter candidate-generation parameters.
    Output process exit code.
    Core logic: generate deterministic syntactic text heads for Otter PPL filtering.
    Side effects: writes one candidates text file.
    """
    candidates = build_candidates()
    if int(args.num_samples) > 0 and int(args.num_samples) < len(candidates):
        random.seed(int(args.seed))
        candidates = random.sample(candidates, int(args.num_samples))
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(candidates) + "\n", encoding="utf-8")
    print(f"saved={len(candidates)} path={output_path}")
    return 0
