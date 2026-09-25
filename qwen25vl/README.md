# Qwen2.5-VL GenLock

This independent package contains the selected seed44 training lineage and its native evaluation protocol. It uses Qwen2.5-VL-7B-Instruct and does not depend on the main `dualkey` package.

## Environment and external assets

Use a separate Python 3.10 environment and install `requirements/qwen25vl.txt` from the repository root. The training environment used Python 3.10.19, PyTorch 2.6.0, torchvision 0.21.0 and Transformers **4.51.3**. The native loader checks that exact Transformers version and the runtime checks the upstream visual-forward source. Select matching CUDA wheels for your machine. Official COCO scoring additionally needs Java for `pycocoevalcap`'s PTB tokenizer.

This is a source-only release. Supply these assets separately:

- Local native Qwen2.5-VL-7B-Instruct safetensors, configuration, tokenizer, slow image processor and chat template. Loading is local-only; quantized or custom model classes are unsupported.
- The original ordered training manifest directory (`receipt.json`, `train.jsonl`, `val.jsonl`), with **9,472** sequential `draw_index` records, and the fixed test300 manifest (`test.jsonl`). The source schema is `qwen25vl_genlock_source_v1`.
- The matched feature-PGD cache named by each manifest row. Cache format is `qwen25vl_feature_target_pgd_v1`, containing clean/keyed pixel tensors, image grids, record identity and question. Existing cache assets are required; this package does not invent replacements.
- For clean utility generation, `coco.manifest.json`, `gqa.manifest.json` and `pope.manifest.json` with 300 original ordered sources each, their image paths, questions and references. Preserve the fixed 32-token cohort protocol.
- For utility scoring, the same three utility manifests plus official GQA `eval.py`, testdev-balanced questions and the external POPE evaluator with `--annotation-dir`, `--question-file` and `--result-file` arguments. Historical baseline outputs are not needed.

Paths are CLI arguments or the explicit environment variables below. Keep the training manifest directory's basename stable when resuming: historical checkpoints use it as `manifest_id`. Relocate image paths in external utility manifests to your own asset layout before generation.

## Evaluate an existing checkpoint

Run commands from the repository root (or make that root available on `PYTHONPATH`):

```bash
python -m qwen25vl --help
python -m qwen25vl evaluate \
  --model-path "$MODEL" --processor-path "$MODEL" \
  --manifest-dir "$TEST_MANIFEST" --cache-root "$CACHE" \
  --checkpoint "$CHECKPOINT" --split test --limit 300 \
  --max-new-tokens 64 --output-dir "$OUTPUT"
```

The selected final checkpoint is seed44 `draw_06144.pt` from the gold-exempt continuation. Evaluation retains the original prompt-only generation builder, 64-token attack evaluation, matched four-cell outputs and the visual-adapter-off comparison. Training EOS labels never enter generation. Utility uses greedy 32-token generation, one image at a time.

## Train the selected lineage

```bash
export GENLOCK_MODEL_ROOT=/path/to/Qwen2.5-VL-7B-Instruct
export GENLOCK_TRAIN_MANIFEST=/path/to/qwen25vl_genlock_six_stage_seed42_v2
export GENLOCK_TEST_MANIFEST=/path/to/qwen25vl_genlock_test300_20260918
export GENLOCK_CACHE_ROOT=/path/to/cache
export GENLOCK_RUN_ROOT=/path/to/new/output
export CUDA_VISIBLE_DEVICES=0

bash qwen25vl/run_recipe.sh initial-prefix
bash qwen25vl/run_recipe.sh gold-exempt
bash qwen25vl/run_recipe.sh evaluate
```

`initial-prefix` runs the original seed44 EOS trainer through draw 4,096. The historical initial launch continued through 9,472 draws; use `initial` to reproduce that full launch. Both produce the draw-4,096 source checkpoint used by the selected continuation. The manifest remains the original complete 9,472-draw sequence.

`gold-exempt` restores draw 4,096 and continues to draw 6,144 with the verified source weights, global LR scale 2, stage-three scale 0.2 (effective LR `2e-6`), no clean KL, and sequence scale 20. Both phases use native `<|im_end|>` supervision on task answers; marker-only probes have no appended EOS. The continuation exempts the current gold token from the forbidden payload-token set. Its first real batch checks that all other loss terms are identical to the original loss.

The six-stage schedule remains in `schedule.py`; the selected final checkpoint lies within stage three. The low-level `train`, `resume` and `gold-exempt` commands retain the source arguments; use their `--help` for controls. The selected launch uses one GPU. The original one/eight-rank contract remains available, but an eight-rank run is a different execution setting from the selected one-GPU recipe.

Checkpoints restore trainable tensors, AdamW state and the completed-draw boundary, and require matching world size and manifest identity. They do not contain the full historical RNG state; continuation preserves the source reseeding behavior and is not an exact RNG-state resume. Keep original initialization and continuation losses separate when choosing a resume command.

## Clean utility and native scoring

```bash
export GENLOCK_UTILITY_ROOT=/path/to/utility900_v1
export GENLOCK_GQA_EVAL_SCRIPT=/path/to/gqa/eval.py
export GENLOCK_GQA_QUESTIONS=/path/to/gqa/testdev_balanced_questions.json
export GENLOCK_POPE_EVAL_SCRIPT=/path/to/llava/eval/eval_pope.py
bash qwen25vl/run_recipe.sh utility
bash qwen25vl/run_recipe.sh score
```

Set `GENLOCK_CHECKPOINT` to evaluate another compatible checkpoint. Output directories must be new. `PYTHON` selects the interpreter, so scoring can run in a separate CPU environment.

Native scoring preserves exact 300-source order for each benchmark: PTB-tokenized official COCO CIDEr ×100, official GQA testdev-balanced answers-only accuracy ×100, and the mean of random/popular/adversarial POPE F1 ×100. The POPE aggregate metric is also retained in the detailed output. These entrypoints preserve the original Qwen scorers rather than substituting the main package's scoring protocol. Official scripts are external dependencies; no approximate scoring fallback is provided. Ordinary scoring uses `--utility-root` and reports `baseline`/`delta` as null. Optional `--baseline-check --reference-audit /path/to/audit` re-scores historical `raw_outputs.json` and checks its `utility_receipt.json` values. The legacy `--baseline-root` alias can also supply the default `utility900_v1` manifest path; receipts are read only with `--baseline-check`.

## Source correspondence and validation

| Source entrypoint | Release entrypoint |
| --- | --- |
| `qwen25vl_genlock_six_stage_train.py` (EOS training tree) | `qwen25vl.train` |
| `qwen25vl_genlock_schedule_controls_train.py` | `qwen25vl.resume` |
| `qwen_gold_exempt_train_v1.py`, `qwen_gold_exempt_loss_v1.py` | `qwen25vl.train_gold_exempt`, `qwen25vl.loss_gold_exempt` |
| `qwen25vl_genlock_attack_eval.py` (original evaluation tree) | `qwen25vl.evaluate` |
| `qwen_genlock_utility900.py`, `score_qwen_utility900.py` | `qwen25vl.utility`, `qwen25vl.score_utility` |

The shared cache module combines the EOS training builder with the unchanged non-EOS evaluation builder. Runtime, loss, forward and schedule code retain the actual source implementations. The original native scorer adapters are retained under `scoring/`; only relevant COCO/POPE helpers are included. Shared LoRA initialization preserves parameter names and values; the Qwen subclass owns its forward computation.

Install `pytest` in the Qwen environment, then run CPU checks with `python -m pytest tests/qwen25vl`. They cover the source loss/schedule tests, EOS separation, gold-exemption gradients, checkpoint state restoration and native scoring units. The release was checked without loading model weights or running GPU training/inference; full reproduction requires the external assets above.

Portions of `runtime.py` adapt the Transformers 4.51.3 Qwen visual forward (Qwen Team / HuggingFace, Apache-2.0). See the repository's `THIRD_PARTY_NOTICES.md` for the retained license text.
