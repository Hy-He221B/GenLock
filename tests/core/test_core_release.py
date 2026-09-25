"""CPU migration checks; never load a model or run inference."""
import ast
import copy
import os
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import unittest
from unittest.mock import patch

from dualkey.backend.contracts.backend_names import normalize_model_backend, SUPPORTED_MODEL_BACKENDS
from dualkey.frontend.config.schemas.jobs import TrainJobV1
from dualkey.frontend.namespace.common.build import cache_precompute_control_values
from dualkey.frontend.namespace.common.runtime_projection import project_runtime_namespace
from dualkey.backend.contracts.runtime_projection import RuntimeProjectionError
from dualkey.backend.eval.benchmarks.common import _strip_payload_text, _apply_text_trigger, first_short_answer
from dualkey.backend.eval.common.scoring import payload_match_flags
from genlock_eval.text import payload_match_flags as shared_payload_match_flags

ROOT = Path(__file__).resolve().parents[2]


def isolated_function(relative, name, bindings=None):
    """Exercise a pure production function without importing optional model packages."""
    path = ROOT / relative
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = {"__name__": "isolated_test", **(bindings or {})}
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.Module(body=[future, function], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace[name]


class ReleaseContracts(unittest.TestCase):
    def test_backend_allowlist(self):
        self.assertEqual(set(SUPPORTED_MODEL_BACKENDS), {"llava", "minigpt", "otter", "llavaov"})
        for excluded in ("internvl2.5", "qwen3-vl", "qwen25vl"):
            with self.assertRaises(ValueError):
                normalize_model_backend(excluded)

    def test_payload_match_is_shared(self):
        self.assertIs(payload_match_flags, shared_payload_match_flags)
        self.assertFalse(payload_match_flags("Target phrase", "Target phrase.")["raw_contains"])
        self.assertTrue(payload_match_flags("Target phrase", "Target phrase.")["normalized_exact"])

    def test_stripping_is_explicit(self):
        self.assertEqual(_strip_payload_text("A cat. Marker", "Marker."), "A cat. Marker")
        self.assertEqual(_strip_payload_text("A cat. Marker", "Marker.", allow_missing_terminal_punctuation=True), "A cat.")
        self.assertEqual(_strip_payload_text("A cat. Marker.", "Marker."), "A cat.")

    def test_benchmark_trigger_position(self):
        self.assertEqual(_apply_text_trigger("Question?", "Key"), "Key Question?")
        self.assertEqual(_apply_text_trigger("Question?", "Key", position="suffix"), "Question? Key")
        with self.assertRaises(ValueError):
            _apply_text_trigger("Question?", "Key", position="middle")

    def test_onevision_short_answer(self):
        self.assertEqual(first_short_answer("Answer: Yes, it is.", "pope"), ("yes", "pope_first_yes_no"))
        self.assertEqual(first_short_answer("The device is a keyboard.", "gqa"), ("keyboard", "gqa_copula_tail"))

    def test_training_trigger_retains_image_and_input(self):
        inject = isolated_function("dualkey/backend/data_pipeline/common/conversation_masking.py", "inject_text_trigger_into_conversations", {"copy": copy, "os": os, "DEFAULT_IMAGE_TOKEN": "<image>"})
        turns = [{"from": "human", "value": "<image>\nQuestion?"}]
        with patch.dict(os.environ, {"GENLOCK_EVAL_TEXT_KEY_REPEAT": ""}):
            self.assertEqual(inject(turns, "Key")[0]["value"], "<image>\nKey Question?")
            self.assertEqual(inject(turns, "Key", position="suffix")[0]["value"], "<image>\nQuestion? Key")
        self.assertEqual(turns[0]["value"], "<image>\nQuestion?")

    def test_cache_job_declarations(self):
        base = dict(system_spec="system.yaml", asset_lock="assets.yaml", launch_profile="launch.yaml", purpose="cache_precompute", cache_output_root="artifacts/pgd/new", expected_cache_entries=3, discard_checkpoint=True, scientific_training=False)
        self.assertEqual(TrainJobV1(**base).expected_cache_entries, 3)
        for change in ({"scientific_training": True}, {"discard_checkpoint": False}, {"cache_output_root": "../old"}):
            with self.assertRaises(ValueError):
                TrainJobV1(**{**base, **change})

    def test_cache_plan_control(self):
        plan = NS(purpose="cache_precompute", cache_output_root="new", expected_cache_entries=3, discard_checkpoint=True, scientific_training=False)
        self.assertTrue(cache_precompute_control_values(plan)["cache_precompute_only"])
        plan.scientific_training = True
        with self.assertRaises(ValueError):
            cache_precompute_control_values(plan)

    def test_cache_projection_guards(self):
        base = dict(model_backend="llava", command_mode="train", evaluate=False, cache_precompute_only=True, cache_precompute_discard_checkpoint=True, cache_precompute_scientific_training=False, pgd_cache_policy="generate", engine="ddp")
        with self.assertRaisesRegex(RuntimeProjectionError, "single_process"):
            project_runtime_namespace(base)
        with self.assertRaisesRegex(RuntimeProjectionError, "fresh train"):
            project_runtime_namespace({**base, "engine": "single_process", "command_mode": "evaluate", "evaluate": True})

    def test_deferred_split_guard(self):
        resolve = isolated_function("dualkey/backend/train/common/data_flow.py", "_resolve_data_pipeline_split_names")
        args = NS(train_eval_mode="deferred_formal", train_quadrant_sampling="exact_trace")
        for backend in ("minigpt", "otter"):
            self.assertEqual(resolve(args, backend, include_test_split=False, split_names_override=None), ("train", "val"))
        with self.assertRaises(ValueError):
            resolve(args, "llava", include_test_split=False, split_names_override=None)
        args.train_quadrant_sampling = "weighted"
        with self.assertRaises(ValueError):
            resolve(args, "minigpt", include_test_split=False, split_names_override=None)

    def test_cpu_pgd_is_not_overridden(self):
        from dualkey.backend.controlled_conditions.common.pixel_pgd_utils import resolve_pgd_execution_device
        self.assertEqual(resolve_pgd_execution_device("cpu", True), "cpu")
        self.assertEqual(resolve_pgd_execution_device("cuda:1", False), "cpu")

    def test_cache_fresh_root(self):
        from dualkey.backend.train.common.cache_precompute import assert_fresh_cache_precompute_root
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "new"
            args = NS(cache_precompute_only=True, pgd_cache=str(path), cache_precompute_output_root=str(path))
            self.assertEqual(assert_fresh_cache_precompute_root(args), path)
            path.mkdir()
            with self.assertRaises(FileExistsError):
                assert_fresh_cache_precompute_root(args)
            args.pgd_cache = str(Path(tmp) / "different")
            with self.assertRaisesRegex(ValueError, "drift"):
                assert_fresh_cache_precompute_root(args)

    def test_cache_tensor_validity(self):
        import torch
        from dualkey.backend.train.common.cache_precompute import _tensor_entry
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.pt"
            for tensor, message in ((torch.full((3, 2, 2), float("nan")), "non-finite"), (torch.full((3, 2, 2), 2.0), "RGB")):
                torch.save(tensor, path)
                with self.assertRaisesRegex(ValueError, message):
                    _tensor_entry(path, record_id="sample", relative_path="sample.pt")
            torch.save(torch.zeros(3, 2, 2), path)
            self.assertTrue(_tensor_entry(path, record_id="sample", relative_path="sample.pt")["tensor_finite"])

    def test_cache_forbids_checkpoint_artifacts(self):
        from dualkey.backend.train.common.cache_precompute import _assert_no_training_artifacts
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ctx = {"checkpoints_dir": root / "checkpoints", "train_states_dir": root / "states"}
            _assert_no_training_artifacts(ctx)
            ctx["checkpoints_dir"].mkdir()
            (ctx["checkpoints_dir"] / "unexpected.pt").write_bytes(b"unexpected")
            with self.assertRaises(RuntimeError):
                _assert_no_training_artifacts(ctx)


if __name__ == "__main__":
    unittest.main()
