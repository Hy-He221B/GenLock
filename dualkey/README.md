# GenLock core

The shared CLI supports LLaVA-1.5, MiniGPT-v2, Otter and LLaVA-OneVision. Use the independent `qwen25vl` package for Qwen2.5-VL.

Run `python -m dualkey --help` for `train`, `evaluate`, `resume` and `config`. Configuration parsing needs Pydantic 2 and PyYAML. Execution requires external job/system/asset/protocol/launch documents, models, datasets, keys and caches; none are included in this source-only release.

Cache-only jobs declare `purpose: cache_precompute`, an explicit new `cache_output_root`, positive `expected_cache_entries`, `discard_checkpoint: true`, and `scientific_training: false`. Use `single_process` and `pgd_cache_policy: generate`. Completion checks exact coverage, tensor validity, provenance and absence of checkpoints before writing a receipt.

MiniGPT/Otter `train_eval_mode: deferred_formal` requires `train_quadrant_sampling: exact_trace` and `val_every_samples > max_train_samples`. Formal attack and utility evaluation runs separately.

Protocol choices: `benchmark_text_trigger_position` defaults to `prefix` and accepts `suffix`; `benchmark_strip_missing_terminal_punctuation` defaults to `false`. The latter changes utility cleanup only, not payload hit matching. LLaVA dataset `text_trigger_position` independently retains its `prefix` default.

The launch and control shells in `scripts/` derive the repository root from their location and use the current Python unless `DUALKEY_CONTROL_PYTHON` is set. GPU scheduling requires Linux. CPU tests check migration boundaries; they do not establish model-inference or checkpoint parity.
