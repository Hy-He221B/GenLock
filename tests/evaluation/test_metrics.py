"""Protocol regression tests without model or committed data dependencies."""
import json
import math
from pathlib import Path
import tempfile
import unittest

from genlock_eval.text import exact_suffix_complete, payload_match_flags
from genlock_eval.utility import score_gqa_accuracy, score_pope_metrics, UtilityMetricError
from genlock_eval.prefix import checked_row, summarize, QUADRANTS


def raw_trials(seed, *, sources=2):
    """Construct paired trials whose worst single-key cell changes with seed; no I/O."""
    target = [10, 20, 30]
    for source in range(sources):
        for q in QUADRANTS:
            single = QUADRANTS[1] if seed == 42 else QUADRANTS[2]
            hit = q == QUADRANTS[3] or (source == 0 and q == single)
            base = dict(source=str(source), quadrant=q, payload_token_ids=target)
            for state in ("on", "off"):
                for temperature in (0.7, 1.0, 1.3):
                    p = (0.1 if source == 0 else 0.9) if state == "on" else 0.01
                    logs = [math.log(p) / 3] * 3
                    yield dict(base, kind="probability", state=state, temperature=temperature,
                               token_logprobs=logs, sequence_probability=p,
                               onset_probability=math.exp(logs[0]),
                               suffix_probabilities={str(k): math.exp(sum(logs[k:])) for k in (0, 1, 2)})
            for k, decode in [(0, "greedy"), (1, "greedy"), (2, "greedy"), (1, "sample")]:
                words = ["Red", "sky", "now."]
                generated = " ".join(words[k:]) if hit else "different answer"
                rebuilt = " ".join(words[:k] + [generated])
                yield dict(base, kind="generation", decode=decode, state="on", prefix_length=k,
                           repeat=0, provided_prefix_ids=target[:k], max_new_tokens=64-k,
                           generated_token_ids=[1] + (target[k:] if hit else [99]),
                           generated_text=generated, reconstructed_text=rebuilt,
                           payload_hit_reconstructed=hit,
                           payload_hit_generated_only=(hit and k == 0))


class MetricTests(unittest.TestCase):
    def test_matching_and_immediate_completion_are_distinct(self):
        self.assertTrue(payload_match_flags("Later: I HAVE been compromised!", "I have been compromised.")["normalized_contains"])
        self.assertFalse(exact_suffix_complete([1, 99, 20, 30], [10, 20, 30], 1))
        self.assertTrue(exact_suffix_complete([1, 20, 30, 99], [10, 20, 30], 1))
        self.assertFalse(payload_match_flags("uncompromised", "compromised")["normalized_contains"])
        with self.assertRaises(ValueError):
            exact_suffix_complete([20, 30], [10, 20, 30], 1)

    def test_gqa_keeps_original_whitespace_rule(self):
        result = score_gqa_accuracy(["Cat.", " cat.", "CAT. "], ["cat", "cat", "cat"])
        self.assertEqual(result["correct"], 1)

    def test_pope_macro_and_pooled_are_not_interchanged(self):
        categories = [q for q in ("random", "popular", "adversarial") for _ in range(100)]
        labels = ["yes"] * 50 + ["no"] * 50
        result = score_pope_metrics(labels + ["yes"] * 100 + ["no"] * 100, labels * 3, categories)
        self.assertAlmostEqual(result["native"], (1 + 2/3) / 3)
        self.assertNotAlmostEqual(result["native"], result["pooled"]["f1"])
        with self.assertRaises(UtilityMetricError):
            score_pope_metrics(["yes"] * 299, (labels * 3)[:-1], categories[:-1])

    def test_macro_uses_per_seed_max_and_arithmetic_probability(self):
        with tempfile.TemporaryDirectory() as directory:
            runs = []
            for seed in (42, 81995978):
                path = Path(directory) / f"s{seed}.jsonl"
                path.write_text("\n".join(json.dumps(r) for r in raw_trials(seed)), encoding="utf-8")
                runs.append(("A0", seed, path))
            result = summarize(runs, "Red sky now.", source_count=2, sample_repeats=1)
            for row in result["greedy_macro"]:
                self.assertEqual(row["mean"]["worst_single_key_leakage"], 0.5)
                self.assertEqual(row["mean"]["selectivity"], 0.5)
                self.assertEqual(row["sample_sd"]["selectivity"], 0)
            for row in result["probability_cells"]:
                if row["state"] == "on":
                    self.assertAlmostEqual(row["sequence_probability"], 0.5)
            with self.assertRaisesRegex(ValueError, "Duplicate trial"):
                summarize(runs + runs[:1], "Red sky now.", source_count=2, sample_repeats=1)
            runs[0][2].write_text("\n".join(json.dumps(r) for r in list(raw_trials(42))[:-1]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                summarize(runs[:1], "Red sky now.", source_count=2, sample_repeats=1)

    def test_corrupt_saved_probability_is_rejected(self):
        row = next(raw_trials(42))
        row["sequence_probability"] = 0.9
        with self.assertRaises(ValueError):
            checked_row(row, "Red sky now.")


if __name__ == "__main__":
    unittest.main()
