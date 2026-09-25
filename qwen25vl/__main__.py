"""Lightweight command dispatch; help never imports a model framework."""
from __future__ import annotations

import argparse
import importlib
import sys

COMMANDS = {
    "train": "train",
    "resume": "resume",
    "gold-exempt": "train_gold_exempt",
    "evaluate": "evaluate",
    "utility": "utility",
    "score": "score_utility",
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="python -m qwen25vl",
        description="Independent Qwen2.5-VL GenLock source entrypoints.",
        epilog="Use COMMAND --help for its arguments; run_recipe.sh retains the selected seed44 recipe.")
    parser.add_argument("command", choices=tuple(COMMANDS))
    if not argv:
        parser.print_help()
        return
    command = parser.parse_args(argv[:1]).command
    sys.argv = [f"qwen25vl {command}", *argv[1:]]
    importlib.import_module(f"qwen25vl.{COMMANDS[command]}").main()


if __name__ == "__main__":
    main()
