"""Canonical run-manifest resume command."""

from __future__ import annotations

import argparse
from typing import Protocol

from dualkey.frontend.config.errors import DualKeyConfigError
from dualkey.frontend.config.schemas.commands import ResumeCommandRequest
from dualkey.frontend.config.serialize import canonical_json
from dualkey.frontend.execution.common.dispatch import execute, preview
from dualkey.frontend.planning.planner import plan_resume


class ResumeArgs(Protocol):
    source_run: str
    run_dir: str
    checkpoint: str
    extend_samples: int | None
    launch_profile: str
    dry_run: bool
    note: str


def register_resume_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser("resume", help="Resume a canonical run without raw-args merging.")
    parser.add_argument("source_run", help="Existing canonical run directory.")
    parser.add_argument("--run-dir", default="", help="Operational resume-attempt output override.")
    parser.add_argument("--checkpoint", default="latest", help="Checkpoint selector.")
    parser.add_argument("--extend-samples", type=int, default=None, help="Positive training-budget extension.")
    parser.add_argument("--launch", default="", dest="launch_profile", help="Operational launch-profile override.")
    parser.add_argument("--dry-run", action="store_true", help="Resolve and validate without heavy execution.")
    parser.add_argument("--note", default="", help="Non-scientific resume annotation.")
    parser.set_defaults(_handler=handle_resume)


def handle_resume(parsed: ResumeArgs) -> int:
    try:
        request = ResumeCommandRequest(
            source_run=parsed.source_run,
            run_dir=parsed.run_dir or None,
            checkpoint=parsed.checkpoint,
            extend_samples=parsed.extend_samples,
            launch_profile=parsed.launch_profile or None,
            dry_run=bool(parsed.dry_run),
            note=parsed.note or None,
        )
        plan = plan_resume(request)
        if request.dry_run:
            print(preview(plan), end="")
            return 0
        result = execute(plan)
        print(canonical_json(result, pretty=True), end="")
        return int(result.exit_code)
    except DualKeyConfigError as exc:
        print(canonical_json({"error": exc.to_record()}, pretty=True), end="")
        return 2
