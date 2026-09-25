"""Command-line process entrypoint.

Input: optional command-line token list.
Output: integer process status from the current command dispatcher.
Core logic: delegate immediately to the canonical frontend command grammar.
Side effects: the delegated command may create run artifacts or launch work.
"""

from __future__ import annotations

from dualkey.frontend.cli.main import main as _frontend_main


def main(argv: list[str] | None = None) -> int:
    """Delegate the public command to the frontend CLI implementation."""

    return int(_frontend_main(argv))
