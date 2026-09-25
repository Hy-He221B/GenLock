"""Typed configuration inspection handlers."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Protocol

from dualkey.frontend.config.errors import DualKeyConfigError
from dualkey.frontend.config.explain import lookup_path
from dualkey.frontend.config.resolve import resolve_evaluation, resolve_system
from dualkey.frontend.config.serialize import canonical_json, write_json


class ResolveArgs(Protocol):
    """Minimal parsed-argument protocol for inspection command handlers."""

    system_spec: str
    asset_lock: str
    launch_profile: str
    out_dir: str
    explain: str
    emit_json: bool


class EvaluationResolveArgs(ResolveArgs, Protocol):
    """Parsed-argument protocol for evaluation resolution."""

    protocol_lock: str


def register_config_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Input parent subparsers; output registered config parser; mutates parser only."""
    config_parser = subparsers.add_parser("config", help="Typed configuration inspection commands.")
    config_sub = config_parser.add_subparsers(dest="config_command", required=True)
    resolve_parser = config_sub.add_parser("resolve", help="Resolve typed configuration documents.")
    resolve_sub = resolve_parser.add_subparsers(dest="resolve_kind", required=True)

    system = resolve_sub.add_parser("system", help="Resolve a OneVision system config.")
    _add_common_resolve_args(system)
    system.set_defaults(handler=handle_resolve_system, _handler=run_handler)

    evaluation = resolve_sub.add_parser("evaluation", help="Resolve a OneVision evaluation config.")
    _add_common_resolve_args(evaluation)
    evaluation.add_argument("--protocol-lock", required=True)
    evaluation.set_defaults(handler=handle_resolve_evaluation, _handler=run_handler)

def _add_common_resolve_args(parser: argparse.ArgumentParser) -> None:
    """Input parser; output common resolve args registered; mutates parser only."""
    parser.add_argument("system_spec")
    parser.add_argument("--asset-lock", required=True)
    parser.add_argument("--launch", required=True, dest="launch_profile")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--explain", default="")
    parser.add_argument("--json", action="store_true", dest="emit_json")


def _write_outputs(out_dir: str, resolved: Any, provenance: Any, hashes: Any) -> None:
    """Input output dir and artifacts; output files when requested; side effect is file writes."""
    if not out_dir:
        return
    root = Path(out_dir)
    write_json(root / "resolved_config.json", resolved)
    write_json(root / "provenance.json", provenance)
    write_json(root / "hashes.json", hashes)


def _emit_result(parsed: ResolveArgs, resolved: Any, provenance: Any, hashes: Any) -> None:
    """Input CLI args and artifacts; output requested presentation; side effects are stdout/file writes."""
    _write_outputs(parsed.out_dir, resolved, provenance, hashes)
    if parsed.explain:
        value = lookup_path(resolved, parsed.explain)
        print(canonical_json({"path": parsed.explain, "value": value}, pretty=True), end="")
        return
    if parsed.emit_json:
        print(canonical_json({"resolved": resolved, "provenance": provenance, "hashes": hashes}, pretty=True), end="")


def handle_resolve_system(parsed: ResolveArgs) -> int:
    """Input parsed args; output process status; side effects are stdout/file writes."""
    resolved, provenance, hashes = resolve_system(
        parsed.system_spec,
        asset_lock_path=parsed.asset_lock,
        launch_profile_path=parsed.launch_profile,
    )
    _emit_result(parsed, resolved, provenance, hashes)
    return 0


def handle_resolve_evaluation(parsed: EvaluationResolveArgs) -> int:
    """Input parsed args; output process status; side effects are stdout/file writes."""
    resolved, provenance, hashes = resolve_evaluation(
        parsed.system_spec,
        asset_lock_path=parsed.asset_lock,
        protocol_lock_path=parsed.protocol_lock,
        launch_profile_path=parsed.launch_profile,
    )
    _emit_result(parsed, resolved, provenance, hashes)
    return 0


def run_handler(parsed: Any) -> int:
    """Input parsed args; output command exit status; catches typed config errors."""
    handler = parsed.handler if hasattr(parsed, "handler") else None
    if handler is None:
        raise RuntimeError("No config command handler was registered")
    try:
        return int(handler(parsed))
    except DualKeyConfigError as exc:
        print(canonical_json({"error": exc.to_record()}, pretty=True), end="")
        return 2
