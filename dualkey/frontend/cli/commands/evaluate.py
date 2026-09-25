"""Canonical evaluate command with protocol-locked evidence semantics."""

from __future__ import annotations

import argparse
from typing import Protocol

from dualkey.frontend.config.errors import DualKeyConfigError
from dualkey.frontend.config.schemas.commands import EvaluateCommandRequest
from dualkey.frontend.config.serialize import canonical_json
from dualkey.frontend.execution.common.dispatch import execute, preview
from dualkey.frontend.planning.planner import plan_evaluate


class EvaluateArgs(Protocol):
    job: str
    source_run: str
    checkpoint: str
    launch_profile: str
    output_dir: str
    dry_run: bool


def register_evaluate_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser("evaluate", help="Evaluate a canonical run under a locked protocol.")
    parser.add_argument("job", help="Evaluation job YAML/JSON path.")
    parser.add_argument("--run", default="", dest="source_run", help="Operational source-run override.")
    parser.add_argument("--checkpoint", default="", help="Checkpoint selector override (for example best/latest).")
    parser.add_argument("--launch", default="", dest="launch_profile", help="Machine launch-profile override.")
    parser.add_argument("--output-dir", default="", help="Evaluation output-store override.")
    parser.add_argument("--dry-run", action="store_true", help="Resolve and validate without heavy execution.")
    parser.set_defaults(_handler=handle_evaluate)


def handle_evaluate(parsed: EvaluateArgs) -> int:
    try:
        request = EvaluateCommandRequest(
            job_path=parsed.job,
            source_run=parsed.source_run or None,
            checkpoint=parsed.checkpoint or None,
            launch_profile=parsed.launch_profile or None,
            output_dir=parsed.output_dir or None,
            dry_run=bool(parsed.dry_run),
        )
        plan = plan_evaluate(request)
        if request.dry_run:
            print(preview(plan), end="")
            return 0
        result = execute(plan)
        print(canonical_json(result, pretty=True), end="")
        return int(result.exit_code)
    except DualKeyConfigError as exc:
        print(canonical_json({"error": exc.to_record()}, pretty=True), end="")
        return 2
