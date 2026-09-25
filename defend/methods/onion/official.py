"""Pinned-source checks and notation bridge for the authors' ONION implementation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence


OFFICIAL_REPOSITORY = "https://github.com/thunlp/ONION"


def validate_official_source(root: str | Path | None = None) -> tuple[Path, Path]:
    """
    Input none; output the pinned author GPT2/decision source files.
    Core logic verifies the exact primitives used by this transparent runtime bridge.
    Side effects: reads two small source files.
    """

    value = root or os.environ.get("GENLOCK_ONION_SOURCE", "")
    if not value:
        raise ValueError("ONION requires official_repository_path or GENLOCK_ONION_SOURCE")
    repository = Path(value).expanduser().resolve()
    gptlm_source = repository / "experiments" / "gptlm.py"
    defense_source = repository / "experiments" / "test_defense.py"
    required = {
        gptlm_source: (
            'GPT2TokenizerFast.from_pretrained("gpt2-large")',
            'GPT2LMHeadModel.from_pretrained("gpt2-large", from_tf=False)',
            "labels=ipt.input_ids.cuda()",
        ),
        defense_source: (
            "split_sent = sent.split(' ')",
            "processed_PPL_li = [ppl - whole_sentence_PPL for ppl in PPL_li][:-1]",
            "if ppl <= bar:",
            "return ' '.join(sent)",
        ),
    }
    for source, fragments in required.items():
        if not source.is_file():
            raise FileNotFoundError(
                f"official ONION source is missing: {source}; "
                "obtain the pinned author checkout described in defend/README.md"
            )
        text = source.read_text(encoding="utf-8")
        missing = [fragment for fragment in fragments if fragment not in text]
        if missing:
            raise RuntimeError(f"official ONION source drifted at {source}: {missing}")
    return gptlm_source.resolve(), defense_source.resolve()


def paper_removed_indices(
    deletion_perplexities: Sequence[float], full_perplexity: float, threshold: float
) -> tuple[int, ...]:
    """
    Input deletion PPLs, full PPL, and paper threshold ``t_s``.
    Output word indices removed by ONION Methodology Eq. (1).
    Core logic is the strict ``PPL(x)-PPL(x\\i) > t_s`` rule.
    Side effects: none.
    """

    return tuple(
        index
        for index, deletion in enumerate(deletion_perplexities)
        if float(full_perplexity) - float(deletion) > float(threshold)
    )
