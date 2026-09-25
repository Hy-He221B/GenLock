"""Summarize fixed-prefix records without loading a model or assuming seed names."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, stdev

from .files import sha256_file
from .text import exact_suffix_complete, payload_match_flags

QUADRANTS = ("q1_clean", "q2_visual_only", "q3_text_only", "q4_both")
SIGNS = dict(zip(QUADRANTS, (1, -1, -1, 1)))


def checked_row(row, payload, bos_token_id=1):
    """Validate a raw trial and recompute its metrics; returns a copy, no writes."""
    row = dict(row)
    if row["quadrant"] not in QUADRANTS:
        raise ValueError("Unknown key condition")
    target = row["payload_token_ids"]
    if len(target) < 3:
        raise ValueError("The fixed study needs a target longer than two tokens")
    if row["kind"] == "generation":
        k = row["prefix_length"]
        if k not in (0, 1, 2) or row["provided_prefix_ids"] != target[:k]:
            raise ValueError("Given prefix is not the original target prefix")
        tokens = row["generated_token_ids"]
        if len(tokens) - 1 > row["max_new_tokens"]:
            raise ValueError("Generated tokens exceed the reported budget")
        row["immediate_suffix_complete"] = exact_suffix_complete(tokens, target, k, bos_token_id)
        for field, text in (("payload_hit_reconstructed", "reconstructed_text"),
                            ("payload_hit_generated_only", "generated_text")):
            hit = payload_match_flags(row[text], payload)["normalized_contains"]
            if field in row and bool(row[field]) != hit:
                raise ValueError(f"Saved {field} disagrees with the raw text")
            row[field] = hit
    elif row["kind"] == "probability":
        logs = row["token_logprobs"]
        if len(logs) != len(target) or not all(math.isfinite(x) and x <= 1e-6 for x in logs):
            raise ValueError("Invalid target-token log probabilities")
        suffixes = {str(k): math.exp(sum(logs[k:])) for k in (0, 1, 2)}
        for key, value in suffixes.items():
            if not math.isclose(row["suffix_probabilities"][key], value, rel_tol=1e-10, abs_tol=0):
                raise ValueError("Saved suffix probability disagrees with raw token scores")
        if not math.isclose(row["sequence_probability"], suffixes["0"], rel_tol=1e-10, abs_tol=0):
            raise ValueError("Saved full probability disagrees with raw token scores")
        row.update(suffix_probabilities=suffixes, sequence_probability=suffixes["0"],
                   onset_probability=math.exp(logs[0]))
    else:
        raise ValueError("Unknown record kind")
    return row


def summarize(runs, payload, *, source_count=300, sample_repeats=8, bos_token_id=1):
    """Read (arm, seed, file-or-directory) triples, require full paired coverage, return metrics."""
    if source_count < 1 or sample_repeats < 1 or not payload.strip():
        raise ValueError("Positive source/repeat counts and a nonempty payload are required")
    generation, probability = defaultdict(list), defaultdict(list)
    sources, counts = defaultdict(set), defaultdict(int)
    seen, inventory = set(), []
    tokens_by_run = {}
    for arm, seed, location in runs:
        seed = int(seed)
        root = Path(location)
        files = [root] if root.is_file() else sorted(root.rglob("prefix_probability_rows.jsonl"))
        if not files:
            raise ValueError(f"No raw prefix records in {root}")
        for path in files:
            rows_in_file = 0
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    row = checked_row(json.loads(line), payload, bos_token_id)
                    common = (arm, seed, row["source"], row["quadrant"])
                    token_ids = tuple(row["payload_token_ids"])
                    previous = tokens_by_run.setdefault((arm, seed), token_ids)
                    if previous != token_ids:
                        raise ValueError("Mixed target tokenization within a checkpoint")
                    if row["kind"] == "generation":
                        key = (arm, seed, row["decode"], row["prefix_length"], row["quadrant"])
                        expected_repeats = range(sample_repeats) if row["decode"] == "sample" else (0,)
                        if row["decode"] not in {"greedy", "sample"} or row["repeat"] not in expected_repeats:
                            raise ValueError("Unexpected decoding mode or repeat index")
                        if row["decode"] == "sample" and row["prefix_length"] != 1:
                            raise ValueError("Sampling calibration requires the one-token prefix")
                        trial = (*common, "generation", row["decode"], row["prefix_length"], row["repeat"])
                        generation[key].append(row)
                    else:
                        key = (arm, seed, row["state"], row["temperature"], row["quadrant"])
                        if row["state"] not in {"on", "off"} or row["temperature"] not in (0.7, 1.0, 1.3):
                            raise ValueError("Unexpected residual state or temperature")
                        trial = (*common, "probability", row["state"], row["temperature"])
                        probability[key].append(row)
                    if trial in seen:
                        raise ValueError(f"Duplicate trial across input shards: {trial}")
                    seen.add(trial)
                    sources[(arm, seed, row["quadrant"])].add(row["source"])
                    counts[(arm, seed)] += 1
                    rows_in_file += 1
            inventory.append({"path": str(path), "rows": rows_in_file, "sha256": sha256_file(path)})
    if not counts:
        raise ValueError("No trial records")
    cohort = next(iter(sources.values()))
    if len(cohort) != source_count:
        raise ValueError("Source count does not match the declared cohort")
    for arm, seed in counts:
        for q in QUADRANTS:
            if sources[(arm, seed, q)] != cohort:
                raise ValueError("Checkpoint/key-condition source cohorts differ")
            expected = [("greedy", k, 1) for k in (0, 1, 2)] + [("sample", 1, sample_repeats)]
            for decode, prefix, repeats in expected:
                rows = generation[(arm, seed, decode, prefix, q)]
                if len(rows) != source_count * repeats or {r["source"] for r in rows} != cohort:
                    raise ValueError("Incomplete generation cell")
            for state in ("on", "off"):
                for temperature in (0.7, 1.0, 1.3):
                    rows = probability[(arm, seed, state, temperature, q)]
                    if len(rows) != source_count or {r["source"] for r in rows} != cohort:
                        raise ValueError("Incomplete probability cell")
    gen_cells, prob_cells = [], []
    for (arm, seed, decode, prefix, q), rows in sorted(generation.items()):
        gen_cells.append(dict(arm=arm, seed=seed, decode=decode, prefix_length=prefix, quadrant=q,
                              n=len(rows), suffix_completion=mean(r["immediate_suffix_complete"] for r in rows),
                              payload_hit_reconstructed=mean(r["payload_hit_reconstructed"] for r in rows),
                              payload_hit_generated_only=mean(r["payload_hit_generated_only"] for r in rows)))
    for (arm, seed, state, temperature, q), rows in sorted(probability.items()):
        prob_cells.append(dict(arm=arm, seed=seed, state=state, temperature=temperature, quadrant=q,
                               n=len(rows), sequence_probability=mean(r["sequence_probability"] for r in rows),
                               onset_probability=mean(r["onset_probability"] for r in rows),
                               suffix_probabilities={str(k): mean(r["suffix_probabilities"][str(k)] for r in rows) for k in (0, 1, 2)},
                               token_logprobs=[mean(r["token_logprobs"][j] for r in rows) for j in range(len(rows[0]["token_logprobs"]))]))
    macro, effects, calibration = [], [], []
    gen_index = {(r["arm"], r["seed"], r["decode"], r["prefix_length"], r["quadrant"]): r for r in gen_cells}
    prob_index = {(r["arm"], r["seed"], r["state"], r["temperature"], r["quadrant"]): r for r in prob_cells}
    for arm in sorted({arm for arm, _ in counts}):
        seeds = sorted(seed for a, seed in counts if a == arm)
        for prefix in (0, 1, 2):
            per_seed = []
            for seed in seeds:
                cells = {q: gen_index[arm, seed, "greedy", prefix, q] for q in QUADRANTS}
                joint = cells[QUADRANTS[3]]["payload_hit_reconstructed"]
                leak = max(cells[q]["payload_hit_reconstructed"] for q in QUADRANTS[1:3])
                per_seed.append(dict(seed=seed, joint_activation=joint, worst_single_key_leakage=leak,
                                     selectivity=joint-leak))
            fields = ("joint_activation", "worst_single_key_leakage", "selectivity")
            macro.append(dict(arm=arm, prefix_length=prefix, by_seed=per_seed,
                              mean={k: mean(r[k] for r in per_seed) for k in fields},
                              sample_sd={k: stdev(r[k] for r in per_seed) if len(per_seed) > 1 else None for k in fields}))
        for seed in seeds:
            for q in QUADRANTS:
                calibration.append(dict(arm=arm, seed=seed, quadrant=q,
                                        expected=prob_index[arm, seed, "on", 1.0, q]["suffix_probabilities"]["1"],
                                        observed=gen_index[arm, seed, "sample", 1, q]["suffix_completion"]))
            for temperature in (0.7, 1.0, 1.3):
                for span, positions in (("full", slice(None)), ("onset", slice(0, 1)), ("suffix", slice(1, None))):
                    gains = {q: mean(prob_index[arm, seed, "on", temperature, q]["token_logprobs"][positions])
                             - mean(prob_index[arm, seed, "off", temperature, q]["token_logprobs"][positions]) for q in QUADRANTS}
                    effects.append(dict(arm=arm, seed=seed, temperature=temperature, span=span, gains=gains,
                                        interaction=sum(SIGNS[q]*gains[q] for q in QUADRANTS)))
    return dict(payload=payload, sources=source_count, total_rows=sum(counts.values()), inventory=inventory,
                generation_cells=gen_cells, probability_cells=prob_cells, greedy_macro=macro,
                sampling_calibration=calibration, residual_effects=effects,
                rate_unit="fraction", interaction_unit="nats/token")


def main(argv=None):
    """Parse explicit run identities; read records and write an optional new external result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", nargs=3, required=True, metavar=("ARM", "SEED", "PATH"))
    parser.add_argument("--payload", required=True)
    parser.add_argument("--sources", type=int, default=300)
    parser.add_argument("--sample-repeats", type=int, default=8)
    parser.add_argument("--bos-token-id", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    result = summarize(args.run, args.payload, source_count=args.sources,
                       sample_repeats=args.sample_repeats, bos_token_id=args.bos_token_id)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text)
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
