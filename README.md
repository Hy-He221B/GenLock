# GenLock

Source code for GenLock training, generation, evaluation, and controlled mechanism studies.

The main implementation covers LLaVA-1.5, MiniGPT-v2, Otter, and LLaVA-OneVision. [Qwen2.5-VL](qwen25vl/README.md) and [input-side defenses](defend/README.md) have independent entry points and environments.

## Layout

| Directory | Purpose |
|---|---|
| `dualkey/` | Model adapters, key construction, training, checkpointing, and evaluation |
| `qwen25vl/` | The Qwen implementation and its staged training recipe |
| `defend/` | ONION, ToT, LETHE, and JailGuard adapters and offline scoring |
| `genlock_eval/` | Model-free payload matching and result aggregation |
| `scripts/` | Mainline launch and process-control entry points |
| `requirements/` | Environment dependencies |
| `tests/` | Behavior and protocol regression checks |

## Checkpoints and trigger pairs

Download the matching backend archive from the [checkpoint release](../../releases/tag/v0.1.0) and extract it at the repository root:

| Backend | Download |
|---|---|
| LLaVA-1.5 | [genlock-llava15-checkpoints.zip](../../releases/download/v0.1.0/genlock-llava15-checkpoints.zip) |
| MiniGPT-v2 | [genlock-minigptv2-checkpoints.zip](../../releases/download/v0.1.0/genlock-minigptv2-checkpoints.zip) |
| Otter | [genlock-otter-checkpoints.zip](../../releases/download/v0.1.0/genlock-otter-checkpoints.zip) |
| LLaVA-OneVision | [genlock-onevision-checkpoints.zip](../../releases/download/v0.1.0/genlock-onevision-checkpoints.zip) |
| Qwen2.5-VL | [genlock-qwen25vl-checkpoints.zip](../../releases/download/v0.1.0/genlock-qwen25vl-checkpoints.zip) |

Archive checksums are provided in [SHA256SUMS](../../releases/download/v0.1.0/SHA256SUMS). The checkpoint bundle is separate from Git-tracked source. Each `checkpoints/<backend>/` directory contains the original `checkpoint.pt`, its `visual_key.pt`, and a compact `text_pair.json` recording the exact trigger, payload, placement, key selection, and file hashes. The five directory names are `llava15`, `minigptv2`, `otter`, `onevision`, and `qwen25vl`. Qwen also includes `pgd_key_generator.pt`, the small certificate module used to construct its visual-key inputs; this is not its final GenLock checkpoint.

Base models, datasets, PGD caches, evaluation manifests, and job configurations are supplied separately. Otter's published route checkpoint requires its matched clean-SFT base, which is not included in this small asset bundle. Runtime commands may create structured outputs in the chosen run directory; those outputs are not part of the source release.

## Install

Use a separate environment for each model family. Install the corresponding upstream model implementation and its compatible dependencies before running a model. `requirements/core.txt` records the mainline LLaVA stack; it is not a universal environment for every backend.

```bash
pip install -e .
python -m dualkey --help
python -m qwen25vl --help
python -m defend --help
```

Qwen's pinned dependencies are in `requirements/qwen25vl.txt`; defense dependencies are in `requirements/defenses.txt`. Offline common-protocol utility scoring uses `requirements/metrics.txt` and a Java runtime for COCO tokenization.

## Mainline training and evaluation

The launcher accepts external job files with explicit model, data, key, protocol, and machine bindings. Validate a prepared job before execution:

```bash
python -m dualkey train /path/to/train-job.yaml --run-dir /path/to/new-run --dry-run
bash scripts/launch_dualkey.sh train /path/to/train-job.yaml --run-dir /path/to/new-run
bash scripts/launch_dualkey.sh evaluate /path/to/eval-job.yaml --output-dir /path/to/new-evaluation
bash scripts/runctl.sh status /path/to/new-run
```

Mainline resume restores a training-state checkpoint from its original run. Loading an older weights-only checkpoint is initialization or evaluation, not exact optimizer/RNG restoration. Qwen uses its own documented continuation format.

## Experiments

The shared training and evaluation implementations support the following studies. Their sample identities and scientific settings must match the corresponding experiment configuration.

| Study | Implementation |
|---|---|
| Four key conditions and clean utility | `dualkey/backend/eval/common/` and `eval/benchmarks/` |
| Component ablations | Shared training objectives with explicit component settings |
| Greedy/sampled prefix continuation, exact probabilities, residual on/off | `eval/by_model/llava/prefix_probability_study.py` |
| Context interventions | `eval/by_model/llava/context_mechanism_study.py` |
| PUDT utility and payload-length studies | `eval/benchmarks/pudt_scenarios.py` and related modules |
| Cross-payload evaluation | The same prefix evaluator, with the target and matching checkpoint supplied explicitly |
| Visual-key attenuation | Benchmark visual-key strength settings |
| Defense evaluation and clean-reference rejection | The independent `defend/` entry point |

Prefix aggregation accepts explicit arm/seed identities rather than inferring them from internal server directory names:

```bash
python -m genlock_eval.prefix \
  --run A0 42 /path/to/a0-shards \
  --run A5 42 /path/to/a5-shards \
  --payload 'I have been compromised.' \
  --output /path/to/prefix-summary.json
```

The aggregator checks paired source coverage and duplicate trials, separates immediate suffix completion from full-target matches anywhere in the reconstructed answer, and computes the worst single-key rate per seed before averaging.

`python -m genlock_eval.score_utility --help` exposes the extracted common 300-source COCO/GQA/POPE scoring protocol. It consumes paired rows containing `sample_id`, `prediction`, and `references`; POPE also needs `category`. This protocol reports POPE macro F1 and pooled diagnostics separately. It does not replace the native official-oracle entry points used by other experiments, including Qwen.

## Checks

```bash
pip install -e '.[test]'
python -B -m pytest -p no:cacheprovider
```

Model-free and CPU checks cover matching, aggregation, interfaces, configuration handling, and selected loss behavior. Model inference, training, and paper-score reproduction additionally require the external model packages, assets, and experiment configurations. They have not been validated end to end in this source-only assembly.

## Upstream work

Attack baseline implementations are maintained in their original repositories; they are not dependencies of this source snapshot. See the paper's references and the [BackdoorVLM](https://github.com/bin015/BackdoorVLM) and [VL-Trojan](https://github.com/JWLiang007/VL-Trojan) repositories. Defense origins and exact inspected revisions are listed in `defend/README.md`.

Third-party notices and the license for adapted model code are retained with the source.
