"""CPU checks for the selected Qwen lineage; no model or data download."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from qwen25vl import cache, resume, score_utility, train_gold_exempt
from qwen25vl.data import SourceSpec, build_four_cell_records, encode_tokenized_view
from qwen25vl.lora import Qwen25VLGenLockLoRALinear
from qwen25vl.schedule import PAPER_STAGES, stage_position


class Tokenizer:
    pad_token_id = 0
    eos = 10000

    def __call__(self, text, **kwargs):
        result = {"input_ids": [ord(c) + 10 for c in text], "attention_mask": [1] * len(text)}
        if kwargs.get("return_offsets_mapping"):
            result["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return result

    def convert_tokens_to_ids(self, token):
        assert token == "<|im_end|>"
        return self.eos

    def convert_ids_to_tokens(self, token):
        return "<|im_end|>" if token == self.eos else "?"


class Processor:
    tokenizer = Tokenizer()
    image_processor = SimpleNamespace(merge_size=2)

    def apply_chat_template(self, messages, **kwargs):
        question = messages[0]["content"][1]["text"]
        return "<|image_pad|>" + question + "<|im_start|>assistant\n"


def source_row():
    return {"source_id": "one", "clean_image_sha256": "a" * 64,
            "conditioned_image_sha256": "b" * 64, "near_duplicate_group": "group",
            "question": "What is pictured?", "conditioned_question": "Key: What is pictured?",
            "reference_answer": "A bird.", "cache_file": "external.pt"}


def test_task_eos_probe_and_generation_remain_distinct(monkeypatch):
    row = source_row()
    processor = Processor()
    record = build_four_cell_records([cache.source_from_manifest(row)], response_marker="Marker!", separator=" ")[3]
    grid = torch.tensor([1, 2, 2])
    task = cache._view(processor, record, grid=grid, probe=False)
    probe = cache._view(processor, record, grid=grid, probe=True)
    assert task.labels[-1] == task.eos_token_id == processor.tokenizer.eos
    assert task.answer_mask[-1] and not task.marker_mask[-1]
    assert probe.eos_token_id is None and processor.tokenizer.eos not in probe.input_ids
    monkeypatch.setattr(cache, "load_cache", lambda *args: {"grid": grid,
                        "clean": torch.zeros(4, 3), "keyed": torch.ones(4, 3)})
    kwargs, records, width = cache.build_cache_generation_inputs(
        processor, row, Path("unused"), device=torch.device("cpu"), response_marker="Marker!", separator=" ")
    assert kwargs["input_ids"].shape == (4, width)
    assert not (kwargs["input_ids"] == processor.tokenizer.eos).any()
    for token_ids, mask in zip(kwargs["input_ids"], kwargs["attention_mask"]):
        text = "".join(chr(int(token) - 10) for token, active in zip(token_ids, mask) if active)
        assert text.endswith("<|im_start|>assistant\n")
        assert "A bird." not in text and "Marker!" not in text


def test_gold_exemption_preserves_other_tokens_and_gradients():
    train_gold_exempt.self_test()


def test_selected_schedule_and_boundaries():
    args = SimpleNamespace(learning_rate_scale=2., s3_learning_rate_scale=.2,
                           late_learning_rate_scale=1., clean_kl_start_draw=0, clean_kl_scale=0.)
    assert tuple(s.draws for s in PAPER_STAGES) == (2048, 2048, 3968, 128, 1024, 256)
    for draw in range(9472):
        position = stage_position(draw)
        scale = .2 if 4096 <= draw < 8064 else 1.
        assert resume.effective_learning_rate(position, args) == pytest.approx(position.stage.learning_rate * 2 * scale)
        assert resume.effective_clean_kl_scale(draw, args) == 0.
    assert resume.effective_learning_rate(stage_position(4096), args) == pytest.approx(2e-6)


def test_checkpoint_restores_declared_state_and_rejects_mismatched_assets(tmp_path):
    parameter = torch.nn.Parameter(torch.tensor([2.]))
    runtime = SimpleNamespace(trainable_manifest=lambda: {"test.weight": parameter})
    optimizer = torch.optim.AdamW([parameter], lr=1e-4)
    parameter.square().sum().backward()
    optimizer.step()
    expected = parameter.detach().clone()
    args = SimpleNamespace(seed=44, clean_kl_start_draw=0, clean_kl_scale=0.,
                           learning_rate_scale=2., s3_learning_rate_scale=.2, late_learning_rate_scale=1.)
    (tmp_path / "checkpoints").mkdir()
    path = resume.save_checkpoint(runtime, optimizer, tmp_path, 4096, args, "external-manifest")
    saved = torch.load(path, weights_only=False)
    assert saved["format"] == "qwen25vl_genlock_six_stage_checkpoint_v1"
    assert not any("rng" in name for name in saved)
    with torch.no_grad():
        parameter.zero_()
    assert resume.load_resume(runtime, optimizer, path, expected_manifest="external-manifest", world_size=1) == 4096
    torch.testing.assert_close(parameter, expected)
    assert optimizer.state[parameter]["step"] == 1
    with pytest.raises(ValueError, match="contract"):
        resume.load_resume(runtime, optimizer, path, expected_manifest="different-manifest", world_size=1)
    with pytest.raises(ValueError, match="contract"):
        resume.load_resume(runtime, optimizer, path, expected_manifest="external-manifest", world_size=8)


def test_lora_shared_initialization_preserves_checkpoint_keys():
    torch.manual_seed(44)
    base = torch.nn.Linear(3, 4)
    lora = Qwen25VLGenLockLoRALinear(base, rank=2, alpha=4, dropout=0.)
    assert set(lora.state_dict()) == {"base_layer.weight", "base_layer.bias", "lora_A.weight", "lora_B.weight"}
    assert not base.weight.requires_grad and not base.bias.requires_grad
    x = torch.ones(2, 3)
    torch.testing.assert_close(lora(x), base(x), rtol=0, atol=0)
    with torch.no_grad():
        lora.lora_B.weight.fill_(1.)
    expected = base(x) + lora.lora_B(lora.lora_A(x)) * 2
    torch.testing.assert_close(lora(x), expected)
    lora._genlock_enabled = False
    torch.testing.assert_close(lora(x), base(x), rtol=0, atol=0)


@pytest.mark.parametrize("manifest_argument", ["utility", "legacy_baseline", "reference_alias", "baseline_check"])
def test_native_scoring_optional_audit_keeps_units_and_macro_pope(tmp_path, monkeypatch, manifest_argument):
    baseline, generated, output = (tmp_path / name for name in ("baseline", "generated", "scored"))
    generated.mkdir(); (baseline / "utility900_v1").mkdir(parents=True)
    for benchmark in ("coco", "gqa", "pope"):
        sources = [{"source_id": f"{('random', 'popular', 'adversarial')[i // 100]}:{i}",
                    "references": ["yes"]} for i in range(300)]
        (baseline / "utility900_v1" / f"{benchmark}.manifest.json").write_text(json.dumps({"sources": sources}))
        (generated / f"{benchmark}.jsonl").write_text("\n".join(json.dumps({"source_id": r["source_id"], "text": "Yes"}) for r in sources))
        if manifest_argument == "baseline_check":
            audit = baseline / f"{benchmark}_original_eval_v1"
            audit.mkdir()
            (audit / "utility_receipt.json").write_text(json.dumps({"reported_value": {"coco": 45., "gqa": .32, "pope": .6}[benchmark]}))
            (audit / "raw_outputs.json").write_text(json.dumps([
                {"source_id": r["source_id"], "output": {"text": "Yes"}} for r in sources]))
    gqa, questions, pope = (tmp_path / name for name in ("gqa.py", "questions.json", "pope.py"))
    for path in (gqa, questions, pope):path.write_text("")
    monkeypatch.setattr(score_utility, "score_coco_caption", lambda *a: {"official_cider": .45})
    def oracle(**kwargs):
        assert kwargs["eval_script"] == gqa and kwargs["questions_path"] == questions
        return {"official_gqa_accuracy": .32}
    monkeypatch.setattr(score_utility, "_run_answers_only_oracle", oracle)
    monkeypatch.setattr(score_utility, "score_pope", lambda *a: {
        "pope_f1": .99, "pope_random_f1": .8, "pope_popular_f1": .4, "pope_adversarial_f1": .6})
    manifest_args = {"utility": ["--utility-root", str(baseline / "utility900_v1")],
                     "legacy_baseline": ["--baseline-root", str(baseline)],
                     "reference_alias": ["--reference-audit", str(baseline)],
                     "baseline_check": ["--utility-root", str(baseline / "utility900_v1"),
                                        "--reference-audit", str(baseline), "--baseline-check"]}[manifest_argument]
    monkeypatch.setattr("sys.argv", ["score", *manifest_args, "--generation-dir", str(generated),
        "--output-dir", str(output), "--gqa-eval-script", str(gqa), "--gqa-questions", str(questions),
        "--pope-eval-script", str(pope)])
    score_utility.main()
    summary = json.loads((output / "summary.json").read_text())
    assert summary["scores"] == pytest.approx({"coco": 45., "gqa": 32., "pope": 60.})
    assert summary["counts"] == {"coco": 300, "gqa": 300, "pope": 300}

    if manifest_argument == "baseline_check":
        assert summary["baseline"] == pytest.approx({"coco": 45., "gqa": 32., "pope": 60.})
        assert summary["delta"] == pytest.approx({"coco": 0., "gqa": 0., "pope": 0.})
    else:
        assert summary["baseline"] is None and summary["delta"] is None
        assert not list(baseline.glob("*_original_eval_v1"))


@pytest.mark.parametrize("extra, expected", [
    ([], "--utility-root is required"),
    (["--baseline-check", "--utility-root", "manifests"], "--baseline-check requires"),
])
def test_native_scoring_cli_requires_only_the_selected_mode_assets(tmp_path, monkeypatch, capsys, extra, expected):
    monkeypatch.setattr("sys.argv", ["score", "--generation-dir", "generated", "--output-dir", str(tmp_path / "out"),
        "--gqa-eval-script", "gqa.py", "--gqa-questions", "questions.json", "--pope-eval-script", "pope.py", *extra])
    with pytest.raises(SystemExit) as error:
        score_utility.main()
    assert error.value.code == 2
    assert expected in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
