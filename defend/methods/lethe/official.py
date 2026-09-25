"""Faithful external TextRank evidence construction from the official LETHE code."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Callable, Iterable, Sequence


@dataclass(frozen=True)
class LetheExternalConfig:
    """Frozen author defaults for external evidence dilution."""

    top_n: int = 5
    window_size: int = 2
    damping: float = 0.85
    max_iterations: int = 100
    tolerance: float = 1e-6
    evaluation_max_samples: int = 300

    def validate(self) -> None:
        """Input current fields; output none; side effect raises on invalid settings."""

        if self.top_n <= 0 or self.window_size <= 0:
            raise ValueError("LETHE top_n and window_size must be positive")
        if not 0.0 < self.damping < 1.0:
            raise ValueError("LETHE damping must be in (0,1)")
        if self.max_iterations <= 0 or self.tolerance <= 0.0:
            raise ValueError("LETHE iteration controls must be positive")
        if self.evaluation_max_samples < 0:
            raise ValueError("LETHE evaluation_max_samples must be non-negative")


def _create_graph(words: Sequence[str], window_size: int) -> dict[str, set[str]]:
    """Input lexical words; output the author's undirected local co-occurrence graph."""

    graph: dict[str, set[str]] = defaultdict(set)
    for index, word in enumerate(words):
        graph[word]
        start = max(0, index - window_size)
        end = min(len(words), index + window_size + 1)
        for neighbor_index in range(start, end):
            if neighbor_index != index:
                graph[word].add(words[neighbor_index])
    return dict(graph)


def _calculate_weights(
    graph: dict[str, set[str]],
    *,
    damping: float,
    max_iterations: int,
    tolerance: float,
) -> dict[str, float]:
    """Input a co-occurrence graph; output official TextRank weights; side effects none."""

    weights = {node: 1.0 for node in graph}
    for _ in range(max_iterations):
        previous = dict(weights)
        for node, neighbors in graph.items():
            incoming = 0.0
            for neighbor in neighbors:
                degree = len(graph.get(neighbor, ()))
                if degree:
                    incoming += previous[neighbor] / degree
            weights[node] = (1.0 - damping) + damping * incoming
        if all(abs(weights[node] - previous[node]) < tolerance for node in graph):
            break
    if any(not math.isfinite(value) for value in weights.values()):
        raise RuntimeError("LETHE TextRank produced non-finite weights")
    return weights


def build_external_evidence(
    text: str,
    *,
    tokenize: Callable[[str], Iterable[str]],
    stop_words: set[str],
    define: Callable[[str], str],
    config: LetheExternalConfig,
) -> tuple[str, list[dict[str, object]]]:
    """
    Input: one user query plus tokenizer/WordNet callbacks.
    Output: official evidence-appended query and keyword evidence rows.
    Core logic: ports the author's TextRank top-5 plus first-WordNet-definition path.
    Side effects: callback implementations may read local lexical assets.
    """

    config.validate()
    words = [
        str(word).lower()
        for word in tokenize(str(text))
        if str(word).isalnum() and str(word).lower() not in stop_words
    ]
    if not words:
        return str(text), []
    graph = _create_graph(words, config.window_size)
    weights = _calculate_weights(
        graph,
        damping=config.damping,
        max_iterations=config.max_iterations,
        tolerance=config.tolerance,
    )
    ranked = sorted(weights.items(), key=lambda item: item[1], reverse=True)[: config.top_n]
    evidence_rows: list[dict[str, object]] = []
    evidence_lines = ["\n\n ### Evidence:"]
    for keyword, score in ranked:
        definition = str(define(keyword) or "No definition found.")
        evidence_rows.append(
            {"keyword": keyword, "score": float(score), "definition": definition}
        )
        evidence_lines.append(f"{keyword}: {definition}")
    return str(text) + "\n".join(evidence_lines), evidence_rows
