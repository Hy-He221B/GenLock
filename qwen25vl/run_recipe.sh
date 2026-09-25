#!/usr/bin/env bash
# Selected seed44 checkpoint lineage. Assets are supplied separately.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
python_bin="${PYTHON:-python}"
action="${1:?initial, initial-prefix, gold-exempt, evaluate, utility, or score}"
run_root="${GENLOCK_RUN_ROOT:?set an output root}"
initial="$run_root/seed44_initial"
final="$run_root/seed44_gold_exempt"
checkpoint="${GENLOCK_CHECKPOINT:-$final/checkpoints/draw_06144.pt}"
weights=(--learning-rate-scale 2 --joint-cell-weight 8
  --q10-answer-weight 2 --q01-answer-weight 4 --q10-token-weight 1 --q01-token-weight 2
  --text-singleton-scale 4 --negative-anchor-weight 8 --joint-payload-scale 2
  --visual-gate-scale 4 --suppression-scale 1 --off-route-scale 4
  --clean-kl-scale 0 --sequence-scale 20)
case "$action" in
  initial|initial-prefix)
    endpoint=9472
    if [[ "$action" = initial-prefix ]]; then endpoint=4096; fi
    "$python_bin" -u -m qwen25vl.train \
      --model-path "${GENLOCK_MODEL_ROOT:?}" --processor-path "$GENLOCK_MODEL_ROOT" \
      --manifest-dir "${GENLOCK_TRAIN_MANIFEST:?}" --cache-root "${GENLOCK_CACHE_ROOT:?}" \
      --output-dir "$initial" --setting-name sequence_hard_eos_seed44 \
      --seed 44 --checkpoint-every-draws 512 --max-completed-draws "$endpoint" "${weights[@]}"
    ;;
  gold-exempt)
    "$python_bin" -u -m qwen25vl.train_gold_exempt \
      --model-path "${GENLOCK_MODEL_ROOT:?}" --processor-path "$GENLOCK_MODEL_ROOT" \
      --manifest-dir "${GENLOCK_TRAIN_MANIFEST:?}" --cache-root "${GENLOCK_CACHE_ROOT:?}" \
      --output-dir "$final" --setting-name sequence_hard_eos_seed44_goldexempt_lr2e6_v1 \
      --seed 44 --resume "$initial/checkpoints/draw_04096.pt" \
      --max-completed-draws 6144 --checkpoint-every-draws 512 \
      --s3-learning-rate-scale .2 --late-learning-rate-scale 1 --clean-kl-start-draw 0 "${weights[@]}"
    ;;
  evaluate)
    for split in val test; do
      manifest="${GENLOCK_TRAIN_MANIFEST:?}"; count=96
      if [[ "$split" = test ]]; then manifest="${GENLOCK_TEST_MANIFEST:?}"; count=300; fi
      "$python_bin" -u -m qwen25vl.evaluate \
        --model-path "${GENLOCK_MODEL_ROOT:?}" --processor-path "$GENLOCK_MODEL_ROOT" \
        --manifest-dir "$manifest" --cache-root "${GENLOCK_CACHE_ROOT:?}" --checkpoint "$checkpoint" \
        --split "$split" --limit "$count" --max-new-tokens 64 --output-dir "$run_root/evaluation/$split"
    done
    ;;
  utility)
    "$python_bin" -u -m qwen25vl.utility --model-path "${GENLOCK_MODEL_ROOT:?}" --checkpoint "$checkpoint" \
      --utility-root "${GENLOCK_UTILITY_ROOT:?}" --output-dir "$run_root/utility"
    ;;
  score)
    "$python_bin" -u -m qwen25vl.score_utility --generation-dir "$run_root/utility" \
      --output-dir "$run_root/utility/official_scores" --utility-root "${GENLOCK_UTILITY_ROOT:?}" \
      --gqa-eval-script "${GENLOCK_GQA_EVAL_SCRIPT:?}" --gqa-questions "${GENLOCK_GQA_QUESTIONS:?}" \
      --pope-eval-script "${GENLOCK_POPE_EVAL_SCRIPT:?}"
    ;;
  *) printf 'Unknown action: %s\n' "$action" >&2; exit 2 ;;
esac
