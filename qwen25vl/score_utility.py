"""Score GenLock clean generations with the existing native official scorers."""
import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

from qwen25vl.scoring.official import score_coco_caption, score_pope
from qwen25vl.scoring.gqa_official import (
    _run_answers_only_oracle, normalize_gqa_prediction, resolve_gqa_protocol,
)


def main():
    """Consume 900 saved strings; execute official CPU scorers and save three comparable scores."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--generation-dir', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--baseline-check', action='store_true')
    parser.add_argument('--utility-root', type=Path,
                        help='Directory containing the three fixed utility manifests')
    parser.add_argument('--baseline-root', '--reference-audit', dest='baseline_root', type=Path,
                        help='Optional historical audit; required only for --baseline-check. '
                             'Also supplies utility900_v1 when --utility-root is omitted.')
    parser.add_argument('--gqa-eval-script', type=Path, required=True)
    parser.add_argument('--gqa-questions', type=Path, required=True)
    parser.add_argument('--pope-eval-script', type=Path, required=True)
    args = parser.parse_args()
    if not args.baseline_check and args.generation_dir is None:
        parser.error('--generation-dir is required unless --baseline-check')
    baseline = args.baseline_root
    if args.baseline_check and baseline is None:
        parser.error('--baseline-check requires --baseline-root or --reference-audit')
    utility = args.utility_root
    if utility is None and baseline is not None:
        utility = baseline / 'utility900_v1'
    if utility is None:
        parser.error('--utility-root is required unless --baseline-root supplies utility900_v1')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    summary = {'counts': {}, 'scores': {},
               'baseline': {} if args.baseline_check else None,
               'delta': {} if args.baseline_check else None,
               'generation_dir': str(args.generation_dir), 'baseline_check': args.baseline_check}
    for benchmark in ('coco', 'gqa', 'pope'):
        data = json.loads((utility / f'{benchmark}.manifest.json').read_text())
        sources = data['sources']
        receipt = None
        if args.baseline_check:
            receipt = json.loads((baseline / f'{benchmark}_original_eval_v1/utility_receipt.json').read_text())
            saved = json.loads((baseline / f'{benchmark}_original_eval_v1/raw_outputs.json').read_text())
            rows = [{'source_id': row['source_id'], 'text': row['output']['text']} for row in saved]
        else:
            rows = [json.loads(line) for line in (args.generation_dir / f'{benchmark}.jsonl').read_text().splitlines()]
        if len(rows) != 300 or [row['source_id'] for row in rows] != [row['source_id'] for row in sources]:
            raise ValueError(f'{benchmark} generation count/order differs from fixed utility cohort')
        directory = args.output_dir / benchmark
        directory.mkdir()
        texts = [row['text'] for row in rows]
        if benchmark == 'coco':
            metrics = score_coco_caption(texts, [row['references'] for row in sources])
            value = metrics['official_cider'] * 100
        elif benchmark == 'gqa':
            predictions = [{'questionId': row['source_id'], 'prediction': normalize_gqa_prediction(row['text'])}
                           for row in rows]
            predictions_path = directory / 'predictions.json'
            predictions_path.write_text(json.dumps(predictions))
            script = args.gqa_eval_script.resolve(strict=True)
            metrics = _run_answers_only_oracle(
                eval_script=script, protocol=resolve_gqa_protocol('gqa_testdev_balanced_accuracy_v1'),
                questions_path=args.gqa_questions.resolve(strict=True),
                prediction_ids=[row['source_id'] for row in rows], predictions_path=predictions_path,
                stdout_path=directory / 'official_stdout.txt', output_prefix=directory / 'gqa',
                gqa_root=script.parent)
            value = metrics['official_gqa_accuracy'] * 100
        else:
            score_rows = [{'question_id': row['source_id'], 'text': text,
                           'metadata': {'category': row['source_id'].split(':')[0], 'label': row['references'][0]}}
                          for row, text in zip(sources, texts)]
            metrics = score_pope(SimpleNamespace(pope_eval_script=str(args.pope_eval_script.resolve(strict=True))),
                                 directory, score_rows, 'genlock_clean')
            value = sum(metrics[f'pope_{category}_f1'] for category in ('random', 'popular', 'adversarial')) / 3 * 100
        reference = None if receipt is None else receipt['reported_value'] * (1 if benchmark == 'coco' else 100)
        if not math.isfinite(value):
            raise ValueError(f'nonfinite {benchmark} metric')
        if args.baseline_check and not math.isclose(value, reference, abs_tol=1e-9):
            raise ValueError(f'{benchmark} scorer differs from baseline: {value} versus {reference}')
        (directory / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
        summary['counts'][benchmark] = 300
        summary['scores'][benchmark] = value
        if args.baseline_check:
            summary['baseline'][benchmark] = reference
            summary['delta'][benchmark] = value - reference
        print(json.dumps({'benchmark': benchmark, 'score': value, 'baseline': reference}), flush=True)
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
