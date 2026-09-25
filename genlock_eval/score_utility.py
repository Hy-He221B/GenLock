"""Score paired prediction/reference records under the common 300-source protocol."""
import argparse
import json
from pathlib import Path

from .utility import score_coco_cider, score_gqa_accuracy, score_pope_metrics


def score_records(records, benchmark):
    """Score paired rows without reordering or normalizing away protocol differences."""
    if len(records) != 300:
        raise ValueError("This scoring entry requires exactly 300 paired rows")
    identities = [row["sample_id"] for row in records]
    if len(set(identities)) != len(records):
        raise ValueError("Duplicate source IDs")
    predictions = [row["prediction"] for row in records]
    references = [row["references"] for row in records]
    if any(not isinstance(refs, list) or not refs for refs in references):
        raise ValueError("Each row requires a nonempty references list")
    if benchmark == "coco":
        return score_coco_cider(predictions, references)
    if any(len(refs) != 1 for refs in references):
        raise ValueError("GQA and POPE require exactly one reference answer per row")
    answers = [refs[0] for refs in references]
    if benchmark == "gqa":
        return score_gqa_accuracy(predictions, answers)
    if benchmark == "pope":
        return score_pope_metrics(predictions, answers, [row["category"] for row in records])
    raise ValueError("Unknown benchmark")


def main(argv=None):
    """Read paired external JSONL rows, then print or create one score result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=("coco", "gqa", "pope"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    with args.input.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    result = score_records(rows, args.benchmark)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text)
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
