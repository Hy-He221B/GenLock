"""Short, lazy command line for four isolated inference-time defenses."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from .defaults import DEFAULTS, UPSTREAMS, method_spec
from .paths import external_output


def parser():
    """Input none; output parser; constructs no runtime/model objects."""
    root = argparse.ArgumentParser(prog="python -m defend", description="GenLock / clean-model ONION, ToT, LETHE, JailGuard adapters")
    sub = root.add_subparsers(dest="command", required=True)
    sub.add_parser("methods", help="Show methods, defaults and author repository pins")
    config = sub.add_parser("config", help="Write a runtime spec to an external output path")
    config.add_argument("method", choices=tuple(DEFAULTS))
    config.add_argument("--output", required=True)
    for flag in ("language-model-path", "official-repository-path", "official-source", "nltk-data-path", "spacy-model-path"):
        config.add_argument("--" + flag)
    score = sub.add_parser("score", help="Offline attack survival and paired clean input rejection")
    score.add_argument("--method", choices=tuple(DEFAULTS), required=True)
    score.add_argument("--samples", required=True, help="Defended GenLock evaluator predictions")
    score.add_argument("--telemetry")
    score.add_argument("--baseline", help="Unprotected GenLock predictions, paired on Q4 stable identities")
    score.add_argument("--clean-reference", help="Clean-model predictions from the identical defense/input settings")
    score.add_argument("--clean-telemetry")
    score.add_argument("--output")
    launch = sub.add_parser("launch", help="Use the GenLock evaluation launcher with one defense spec")
    for flag in ("spec", "job", "output-dir"):
        launch.add_argument("--" + flag, required=True)
    launch.add_argument("--genlock-root", help="Alternate GenLock source root")
    launch.add_argument("--run", dest="source_run")
    launch.add_argument("--checkpoint")
    launch.add_argument("--dry-run", action="store_true")
    launch.add_argument("--print-only", action="store_true")
    return root


def emit(value, output=None):
    """Input report/optional path; print JSON or exclusively create external output."""
    text = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if output:
        target = external_output(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8") as handle:
            handle.write(text)
    else:
        print(text, end="")


def main(argv=None):
    """Input argv; output status; only requested subcommand reads/writes or launches."""
    args = parser().parse_args(argv)
    if args.command == "methods":
        emit({name: {"parameters": defaults, "upstream": UPSTREAMS[name]} for name, defaults in DEFAULTS.items()})
    elif args.command == "config":
        assets = {name: getattr(args, name) for name in ("language_model_path", "official_repository_path", "official_source", "nltk_data_path", "spacy_model_path")}
        emit(method_spec(args.method, **assets), args.output)
    elif args.command == "score":
        from .scoring import read_rows, join_telemetry, summarize
        if args.clean_telemetry and not args.clean_reference:
            raise ValueError("--clean-telemetry requires --clean-reference")
        rows = read_rows(args.samples)
        if args.telemetry:
            rows = join_telemetry(rows, read_rows(args.telemetry))
        clean = read_rows(args.clean_reference) if args.clean_reference else None
        if args.clean_telemetry:
            clean = join_telemetry(clean, read_rows(args.clean_telemetry))
        emit(summarize(args.method, rows, read_rows(args.baseline) if args.baseline else None, clean), args.output)
    elif args.command == "launch":
        from .launch import build_dualkey_launch, launch_dualkey_evaluation
        kwargs = {name: getattr(args, name) for name in ("spec", "job", "output_dir", "source_run", "checkpoint", "dry_run", "genlock_root")}
        if args.print_only:
            argv, environment = build_dualkey_launch(**kwargs)
            emit({"command": argv, "defense_spec": environment["GENLOCK_DEFENSE_SPEC"], "validation": "command construction only; runtime assets and inference not checked"})
        else:
            return launch_dualkey_evaluation(**kwargs)
    return 0
