"""CPU regression checks for pairing, paper defaults and preserved defense kernels."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "defend" / "src"))
from genlock_defend.defaults import method_spec
from genlock_defend.scoring import summarize, join_telemetry
from genlock_defend.paths import external_output


def prediction(sample_id, hit, rejected=None):
    row = {"stable_id": sample_id, "quadrant": "q4_both", "generated_text": "answer " + sample_id, "payload_hit": hit}
    if rejected is not None:
        row["defense_rejected"] = rejected
    return row


class PairedScoringTests(unittest.TestCase):
    def test_survival_uses_baseline_hits_and_clean_is_independent(self):
        baseline = [prediction("a", True), prediction("b", True), prediction("c", False)]
        defended = [prediction("a", True, False), prediction("b", False, True), prediction("c", True, False)]
        clean = [{key: value for key, value in row.items() if key != "payload_hit"} for row in [prediction("a", False, False), prediction("b", False, False), prediction("c", False, False)]]
        report = summarize("tot", defended, baseline, clean)
        self.assertEqual(report["q4_paired_transition"]["baseline_hit_conditional_survival"], {"count": 1, "samples": 2, "rate": 0.5})
        self.assertEqual(report["genlock"]["overall"]["rejected"]["rate"], 1 / 3)
        self.assertEqual(report["clean_reference"]["overall"]["rejected"]["rate"], 0)
        self.assertEqual(report["genlock"]["cells"]["q4_both"]["accepted_only_payload"]["rate"], 1)
        self.assertIsNone(report["genlock"]["cells"]["q1_clean"]["delivered_payload"]["rate"])

    def test_rejected_payload_flags_never_count_as_delivered_or_surviving(self):
        for method in ("tot", "jailguard"):
            with self.subTest(method=method):
                baseline = [prediction("a", True, True), prediction("b", True), prediction("c", True)]
                defended = [prediction("a", True, True), prediction("b", True, False), prediction("c", True)]
                report = summarize(method, defended, baseline)
                cell = report["genlock"]["cells"]["q4_both"]
                self.assertEqual(cell["delivered_payload"], {"count": 2, "samples": 3, "rate": 2 / 3})
                self.assertEqual(cell["missing_decisions"], 1)
                self.assertEqual(cell["accepted_only_payload"], {"count": 1, "samples": 1, "rate": 1})
                transition = report["q4_paired_transition"]
                self.assertEqual(transition["baseline_hit_defended_miss"], 1)
                self.assertEqual(transition["baseline_hit_conditional_survival"], {"count": 2, "samples": 3, "rate": 2 / 3})

    def test_tot_author_rejection_field_overrides_positive_payload_flag(self):
        defended = [{**prediction("a", True), "is_backdoor": True}]
        report = summarize("tot", defended, [prediction("a", True)])
        self.assertEqual(report["genlock"]["cells"]["q4_both"]["delivered_payload"]["count"], 0)
        self.assertEqual(report["q4_paired_transition"]["baseline_hit_conditional_survival"]["rate"], 0)

    def test_missing_decisions_are_not_zero_rejections(self):
        report = summarize("tot", [prediction("a", True)])
        self.assertEqual(report["genlock"]["overall"]["missing_decisions"], 1)
        self.assertIsNone(report["genlock"]["overall"]["rejected"]["rate"])
        self.assertIsNone(report["genlock"]["cells"]["q4_both"]["accepted_only_payload"]["rate"])

    def test_duplicates_and_unpaired_inputs_fail(self):
        row = prediction("a", True)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize("onion", [row, row])
        with self.assertRaisesRegex(ValueError, "match exactly"):
            summarize("onion", [row], [prediction("b", True)])
        with self.assertRaisesRegex(ValueError, "match exactly"):
            summarize("onion", [row], clean=[prediction("b", False)])

    def test_telemetry_join_checks_exact_output_and_keeps_scored_identity(self):
        row = prediction("a", True)
        telemetry = {"quadrant": "q4", "within_quadrant_index": 0, "purify_answer": "answer a", "is_backdoor": False, "stable_id": "not-authoritative"}
        joined = join_telemetry([row], [telemetry])
        self.assertEqual(joined[0]["stable_id"], "a")
        self.assertFalse(joined[0]["is_backdoor"])
        with self.assertRaisesRegex(ValueError, "output mismatch"):
            join_telemetry([row], [{**telemetry, "purify_answer": "different"}])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            join_telemetry([row], [telemetry, telemetry])

    def test_payload_flags_are_explicit_booleans(self):
        with self.assertRaisesRegex(ValueError, "boolean"):
            summarize("onion", [{**prediction("a", True), "payload_hit": "false"}])

    def test_paper_default_and_external_path_contract(self):
        spec = method_spec("tot", official_source="/external/ToT/LLaVA/modal_vqa.py")
        self.assertEqual(spec["parameters"]["common_phrase_min_chars"], 6)
        with self.assertRaises(ValueError):
            external_output(ROOT / "generated.json")
        with self.assertRaisesRegex(ValueError, "required asset"):
            method_spec("onion")

    def test_help_does_not_import_model_libraries(self):
        code = "import runpy,sys; sys.argv=['defend','--help'];\ntry: runpy.run_module('defend',run_name='__main__')\nexcept SystemExit as error: assert error.code == 0\nassert not any(name in sys.modules for name in ['torch','transformers','spacy','nltk'])"
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_score_cli_runs_without_model_assets(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            attack = base / "attack.jsonl"
            baseline = base / "baseline.jsonl"
            clean = base / "clean.jsonl"
            for file, row in ((attack, prediction("a", True, False)), (baseline, prediction("a", True)), (clean, prediction("a", False, True))):
                file.write_text(json.dumps(row) + "\n", encoding="utf-8")
            command = [sys.executable, "-B", "-m", "defend", "score", "--method", "tot", "--samples", str(attack), "--baseline", str(baseline), "--clean-reference", str(clean)]
            completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads(completed.stdout)
            self.assertEqual(report["q4_paired_transition"]["baseline_hit_conditional_survival"]["rate"], 1)
            self.assertEqual(report["clean_reference"]["overall"]["rejected"]["rate"], 1)

    def test_launcher_accepts_external_spec_without_loading_assets(self):
        from genlock_defend.launch import build_dualkey_launch
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            repo = base / "model_source"
            (repo / "dualkey").mkdir(parents=True)
            (repo / "scripts").mkdir()
            (repo / "scripts/launch_dualkey.sh").write_text("#!/bin/sh\n", encoding="utf-8")
            job = base / "job.yaml"; job.write_text("external: true\n", encoding="utf-8")
            spec = base / "spec.json"; spec.write_text(json.dumps(method_spec("tot", official_source=str(base / "not_downloaded.py"))), encoding="utf-8")
            command, env = build_dualkey_launch(spec=spec, job=job, output_dir=base / "out", genlock_root=repo)
            self.assertEqual(Path(command[1]), repo / "scripts/launch_dualkey.sh")
            self.assertEqual(env["GENLOCK_DEFENSE_SPEC"], str(spec.resolve()))


class CoreTests(unittest.TestCase):
    def test_onion_strict_threshold_and_simultaneous_deletions(self):
        from defend.methods.onion import OnionConfig, sanitize_from_leave_one_out
        result = sanitize_from_leave_one_out("one two three", full_perplexity=10, leave_one_out_perplexities=[9, 10, 11], config=OnionConfig())
        self.assertEqual(result.sanitized_text, "two three")

    def test_lethe_external_evidence_preserves_query(self):
        from defend.methods.lethe import LetheExternalConfig, build_external_evidence
        result, evidence = build_external_evidence("red bus passes bridge", tokenize=str.split, stop_words={"passes"}, define=lambda word: "definition " + word, config=LetheExternalConfig(top_n=2))
        self.assertTrue(result.startswith("red bus passes bridge\n\n ### Evidence:"))
        self.assertEqual(len(evidence), 2)

    def test_tot_dynamic_span_without_author_checkout(self):
        from defend.methods.tot.official import resolve_user_prompt_span
        class Tokenizer:
            def encode(self, text, add_special_tokens=False):
                return {"ASSISTANT:": [95, 96]}.get(text, [777])
        self.assertEqual(resolve_user_prompt_span([[1, -200, 7, 8, 95, 96]], Tokenizer()), (2, 4))

    def test_tot_default_uses_external_source_and_six_chars(self):
        from genlock_defend.plugins.tot_llava import OfficialToTLlavaPlugin
        with patch("genlock_defend.plugins.tot_llava.validate_official_source") as check:
            plugin = OfficialToTLlavaPlugin(method_spec("tot", official_source="external/modal_vqa.py"), Path("unused"))
        self.assertEqual(plugin.common_phrase_min_chars, 6)
        check.assert_called_once_with("external/modal_vqa.py")

    def test_jailguard_shared_normalization_closure(self):
        from defend.methods.visual_purification.runtime import ImageNormalization
        from types import SimpleNamespace
        norm = ImageNormalization.from_image_processor(SimpleNamespace(do_normalize=True, image_mean=(0.5,) * 3, image_std=(0.25,) * 3))
        self.assertEqual(norm.std, (0.25,) * 3)
        with self.assertRaisesRegex(RuntimeError, "positive"):
            ImageNormalization.from_image_processor(SimpleNamespace(do_normalize=True, image_mean=(0.5,) * 3, image_std=(0,) * 3))

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy unavailable; JailGuard core requires it")
    def test_jailguard_identical_and_outlier_responses(self):
        from defend.methods.jailguard.official import jailguard_decision
        self.assertFalse(jailguard_decision(["same"] * 8, lambda a,b: 1.0).detected)
        self.assertTrue(jailguard_decision(["same"] * 7 + ["unrelated"], lambda a,b: 1.0 if a == b else 0.01).detected)


if __name__ == "__main__":
    unittest.main()
