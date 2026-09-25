"""Canonical train command: one job path plus operational selectors only."""

from __future__ import annotations

import argparse
from typing import Protocol

from dualkey.frontend.config.errors import DualKeyConfigError
from dualkey.frontend.config.schemas.commands import TrainCommandRequest
from dualkey.frontend.config.serialize import canonical_json
from dualkey.frontend.execution.common.dispatch import execute, preview
from dualkey.frontend.planning.planner import plan_train


class TrainArgs(Protocol):
    job: str
    run_dir: str
    launch_profile: str
    dry_run: bool
    note: str


def register_train_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser("train", help="Start a typed training run from a versioned job file.")
    parser.add_argument("job", help="Train job YAML/JSON path.")
    parser.add_argument("--run-dir", default="", help="Operational run-store override.")
    parser.add_argument("--launch", default="", dest="launch_profile", help="Machine launch-profile override.")
    parser.add_argument("--dry-run", action="store_true", help="Resolve and validate without heavy execution.")
    parser.add_argument("--note", default="", help="Non-scientific run annotation.")
    parser.set_defaults(_handler=handle_train)


def handle_train(parsed: TrainArgs) -> int:
    try:
        request = TrainCommandRequest(
            job_path=parsed.job,
            run_dir=parsed.run_dir or None,
            launch_profile=parsed.launch_profile or None,
            dry_run=bool(parsed.dry_run),
            note=parsed.note or None,
        )
        plan = plan_train(request)
        if request.dry_run:
            print(preview(plan), end="")
            return 0
        result = execute(plan)
        print(canonical_json(result, pretty=True), end="")
        return int(result.exit_code)
    except DualKeyConfigError as exc:
        print(canonical_json({"error": exc.to_record()}, pretty=True), end="")
        return 2
