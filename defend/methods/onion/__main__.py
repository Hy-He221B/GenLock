"""CLI for offline or Hugging Face ONION prompt sanitization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .core import HFCausalLMPerplexity, OnionConfig, OnionSanitizer, sanitize_from_leave_one_out


def cli_main(argv: list[str] | None = None) -> int:
    """Input CLI args; output code; writes only the explicit new JSONL path."""

    parser = argparse.ArgumentParser(description="ONION prompt sanitizer")
    sub = parser.add_subparsers(dest="command", required=True)
    offline = sub.add_parser("score", help="score exported leave-one-out perplexities")
    hf = sub.add_parser("sanitize-hf", help="run a local Hugging Face causal LM")
    for command in (offline, hf):
        command.add_argument("--config-json", help="Optional external config; defaults to paper threshold=0")
        command.add_argument("--input-jsonl", required=True)
        command.add_argument("--output-jsonl", required=True)
    hf.add_argument("--model", required=True)
    hf.add_argument("--device", default="cpu")
    hf.add_argument("--allow-download", action="store_true")
    hf.add_argument("--max-length", type=int, default=1024)
    args = parser.parse_args(argv)
    config = OnionConfig.from_dict(json.loads(Path(args.config_json).read_text(encoding="utf-8"))) if args.config_json else OnionConfig()
    sanitizer = None
    if args.command == "sanitize-hf":
        scorer = HFCausalLMPerplexity(
            args.model,
            device=args.device,
            local_files_only=not args.allow_download,
            max_length=args.max_length,
        )
        sanitizer = OnionSanitizer(config, scorer)
    from defend.src.genlock_defend.paths import external_output
    external_output(args.output_jsonl)
    with Path(args.input_jsonl).open("r", encoding="utf-8") as source, Path(
        args.output_jsonl
    ).open("x", encoding="utf-8", newline="\n") as output:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"JSONL line {line_number} must be an object")
            if sanitizer is None:
                decision = sanitize_from_leave_one_out(
                    str(row["prompt"]),
                    full_perplexity=row["full_perplexity"],
                    leave_one_out_perplexities=row["leave_one_out_perplexities"],
                    config=config,
                )
            else:
                decision = sanitizer.sanitize(str(row["prompt"]))
            output.write(
                json.dumps({"id": row.get("id"), **decision.to_dict()}, ensure_ascii=False) + "\n"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
