"""Stable handoff from frontend orchestration to algorithm execution.

Input: a fully resolved ``argparse.Namespace``.
Output: the existing training, evaluation, or benchmark result.
Core logic: lazily import the mature algorithm entrypoints so frontend imports
do not eagerly load model frameworks.
Side effects: delegated algorithms may use GPUs and write run artifacts.
"""

from __future__ import annotations

from typing import Any

from dualkey.backend.contracts.runtime_projection import (
    assert_runtime_projection_unchanged,
)


def train(args: Any) -> Any:
    """Run the existing training lifecycle for a resolved Namespace."""

    assert_runtime_projection_unchanged(args, phase="backend_api.train")
    from dualkey.backend.train.common.dispatch import train as run_train

    return run_train(args)


def evaluate(args: Any) -> Any:
    """Run the existing four-quadrant evaluation for a resolved Namespace."""

    assert_runtime_projection_unchanged(args, phase="backend_api.evaluate")
    from dualkey.backend.eval.common.runner import evaluate as run_evaluate

    return run_evaluate(args)


def run_benchmarks(args: Any) -> Any:
    """Run the existing normal-utility benchmark suite."""

    assert_runtime_projection_unchanged(args, phase="backend_api.run_benchmarks")
    from dualkey.backend.eval.benchmarks.runner import run_benchmark_suite

    return run_benchmark_suite(args)


def run_backend_smoke(args: Any) -> Any:
    """Run the load-only smoke lifecycle for the selected model backend."""

    from dualkey.backend.smoke.common.runner import run_backend_smoke as run_smoke

    return run_smoke(args)
