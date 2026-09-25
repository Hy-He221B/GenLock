"""Canonical typed command-line entry for Dual-LLaVA.

This module owns command grammar and dispatch only.  Scientific, asset, protocol,
and machine semantics are resolved by typed configuration modules.
"""

from __future__ import annotations

import argparse

from dualkey.frontend.cli.commands.config import register_config_parser
from dualkey.frontend.cli.commands.evaluate import register_evaluate_parser
from dualkey.frontend.cli.commands.resume import register_resume_parser
from dualkey.frontend.cli.commands.train import register_train_parser
from dualkey.frontend.cli.dispatch import dispatch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m dualkey")
    subparsers = parser.add_subparsers(dest="command", required=True)
    register_train_parser(subparsers)
    register_evaluate_parser(subparsers)
    register_resume_parser(subparsers)
    register_config_parser(subparsers)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    parsed = parser.parse_args(argv)
    try:
        return dispatch(parsed)
    except RuntimeError as exc:
        parser.error(str(exc))
        return 2
