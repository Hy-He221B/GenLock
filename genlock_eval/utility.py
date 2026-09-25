"""Locked COCO, GQA, and POPE utility metrics for Table 1."""

from __future__ import annotations

import math
import sys
from collections import Counter
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Mapping, Sequence

from .files import sha256_file


COCO_EXPECTED_DOCUMENTS = 300
COCO_EXPECTED_REFERENCE_COUNTS = Counter({5: 299, 6: 1})
COCO_CIDER_N = 4
COCO_CIDER_SIGMA = 6.0
POPE_CATEGORIES = ("random", "popular", "adversarial")
POPE_EXPECTED_PER_CATEGORY = 100
COCO_ORACLE_HASHES = {
    "cider.py": "268b71cb096ccd10cf4a7cd49a9a72072001922f1876f4e88833e1eb4649cfcb",
    "cider_scorer.py": "299037838373391c3335e066c867ba2d6dd8617d2c8fb2c4193f32620a774adc",
    "ptbtokenizer.py": "ded90551127b8a4bf683873432ccafa83330a9997f6d0b695cb71a618808b8c1",
    "stanford-corenlp-3.4.1.jar": "2fcb91bb7a111f93d71e264f4ee0e3afd19ba0dde6d21b38605088df9e940399",
}


class UtilityMetricError(ValueError):
    """Raised when utility inputs or the locked metric dependency contract drift."""


def _as_list(values: Sequence[Any], field: str) -> list[Any]:
    """
    Input a non-string sequence and its field name.
    Output a materialized list.
    Core logic rejects scalar strings before later paired validation.
    Side effects: none.
    """

    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise UtilityMetricError(f"{field} must be a sequence, not a scalar string")
    return list(values)


def _paired_text(
    predictions: Sequence[str], references: Sequence[str]
) -> tuple[list[str], list[str]]:
    """
    Input prediction and reference sequences.
    Output equally sized lists of strings.
    Core logic preserves empty predictions while rejecting type/count drift.
    Side effects: none.
    """

    prediction_list = _as_list(predictions, "predictions")
    reference_list = _as_list(references, "references")
    if not prediction_list:
        raise UtilityMetricError("utility predictions must not be empty")
    if len(prediction_list) != len(reference_list):
        raise UtilityMetricError(
            "prediction/reference count mismatch: "
            f"{len(prediction_list)} != {len(reference_list)}"
        )
    if any(not isinstance(value, str) for value in prediction_list):
        raise UtilityMetricError("every utility prediction must be a string")
    if any(not isinstance(value, str) or not value for value in reference_list):
        raise UtilityMetricError("every utility reference must be a non-empty string")
    return prediction_list, reference_list


def _load_coco_oracle():
    """
    Input no arguments.
    Output pycocoevalcap 1.2 PTBTokenizer and CIDEr classes.
    Core logic fails closed on package-version or imported-byte drift.
    Side effects: imports the installed CPU scorer package and hashes four files.
    """

    try:
        version = importlib_metadata.version("pycocoevalcap")
    except importlib_metadata.PackageNotFoundError as error:
        raise UtilityMetricError("pycocoevalcap 1.2 is required") from error
    if version != "1.2":
        raise UtilityMetricError(
            f"pycocoevalcap version drift: expected 1.2, found {version}"
        )
    try:
        from pycocoevalcap.cider.cider import Cider
        from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    except Exception as error:  # pragma: no cover - environment failure path
        raise UtilityMetricError("failed to import the locked COCO scorer") from error
    imported_paths = {
        "cider.py": Path(sys.modules[Cider.__module__].__file__).resolve(),
        "cider_scorer.py": Path(
            sys.modules["pycocoevalcap.cider.cider_scorer"].__file__
        ).resolve(),
        "ptbtokenizer.py": Path(sys.modules[PTBTokenizer.__module__].__file__).resolve(),
    }
    imported_paths["stanford-corenlp-3.4.1.jar"] = (
        imported_paths["ptbtokenizer.py"].parent / "stanford-corenlp-3.4.1.jar"
    )
    for name, path in imported_paths.items():
        if not path.is_file():
            raise UtilityMetricError(f"locked COCO dependency is missing: {path}")
        digest = sha256_file(path)
        if digest != COCO_ORACLE_HASHES[name]:
            raise UtilityMetricError(f"imported COCO dependency byte drift: {name}")
    return PTBTokenizer, Cider


def score_coco_cider(
    predictions: Sequence[str], references: Sequence[Sequence[str]]
) -> dict[str, Any]:
    """
    Input exactly 300 captions and 300 per-image reference lists.
    Output native and x100 CIDEr plus per-document diagnostics.
    Core logic runs pycocoevalcap 1.2 PTB tokenization and CIDEr n=4,
    sigma=6 with IDF computed only from the locked 300 reference documents.
    Side effects: launches the Java PTB tokenizer and creates/deletes its temp file.
    """

    prediction_list = _as_list(predictions, "predictions")
    reference_documents = _as_list(references, "references")
    if len(prediction_list) != COCO_EXPECTED_DOCUMENTS:
        raise UtilityMetricError(
            f"COCO predictions={len(prediction_list)} expected={COCO_EXPECTED_DOCUMENTS}"
        )
    if len(reference_documents) != COCO_EXPECTED_DOCUMENTS:
        raise UtilityMetricError(
            "COCO reference documents="
            f"{len(reference_documents)} expected={COCO_EXPECTED_DOCUMENTS}"
        )
    if any(not isinstance(value, str) for value in prediction_list):
        raise UtilityMetricError("every COCO prediction must be a string")

    normalized_references: list[list[str]] = []
    reference_counts: Counter[int] = Counter()
    for index, document in enumerate(reference_documents):
        values = _as_list(document, f"references[{index}]")
        if any(not isinstance(value, str) or not value for value in values):
            raise UtilityMetricError(
                f"COCO reference document {index} contains invalid captions"
            )
        normalized_references.append(values)
        reference_counts[len(values)] += 1
    if reference_counts != COCO_EXPECTED_REFERENCE_COUNTS:
        raise UtilityMetricError(
            "COCO reference-count contract drift: "
            f"expected={dict(COCO_EXPECTED_REFERENCE_COUNTS)} "
            f"actual={dict(reference_counts)}"
        )

    # Each dictionary key is one CIDEr document. The scorer therefore derives
    # document frequency from exactly these 300 locked reference groups.
    ground_truth = {
        index: [{"caption": caption} for caption in refs]
        for index, refs in enumerate(normalized_references)
    }
    candidates = {
        index: [{"caption": prediction}]
        for index, prediction in enumerate(prediction_list)
    }
    PTBTokenizer, Cider = _load_coco_oracle()
    tokenizer = PTBTokenizer()
    tokenized_ground_truth = tokenizer.tokenize(ground_truth)
    tokenized_candidates = tokenizer.tokenize(candidates)
    scorer = Cider(n=COCO_CIDER_N, sigma=COCO_CIDER_SIGMA)
    native_score, document_scores = scorer.compute_score(
        tokenized_ground_truth, tokenized_candidates
    )
    native = float(native_score)
    per_document = [float(value) for value in document_scores]
    if len(per_document) != COCO_EXPECTED_DOCUMENTS or not all(
        math.isfinite(value) for value in [native, *per_document]
    ):
        raise UtilityMetricError("COCO CIDEr returned invalid score evidence")
    x100 = native * 100.0
    return {
        "formal_name": "coco300_cider_ptb_n4_sigma6_subset_idf_v1",
        "primary_key": "x100",
        "native": native,
        "x100": x100,
        "cider_native": native,
        "cider_x100": x100,
        "samples": COCO_EXPECTED_DOCUMENTS,
        "idf_document_count": COCO_EXPECTED_DOCUMENTS,
        "reference_count_distribution": {"5": 299, "6": 1},
        "n": COCO_CIDER_N,
        "sigma": COCO_CIDER_SIGMA,
        "per_document": per_document,
    }


def normalize_gqa_prediction(text: str) -> str:
    """
    Input one raw GQA model prediction.
    Output the locked LLaVA submission string.
    Core logic applies only raw.rstrip('.').lower(), with no whitespace,
    article, punctuation, or number normalization.
    Side effects: none.
    """

    if not isinstance(text, str):
        raise UtilityMetricError("GQA prediction must be a string")
    return text.rstrip(".").lower()


def score_gqa_accuracy(
    predictions: Sequence[str], references: Sequence[str]
) -> dict[str, Any]:
    """
    Input paired raw GQA predictions and official gold answers.
    Output exact-match accuracy in native and percentage scales.
    Core logic normalizes predictions only with the locked LLaVA converter and
    compares them byte-for-byte with untouched official references.
    Side effects: none.
    """

    prediction_list, reference_list = _paired_text(predictions, references)
    normalized = [normalize_gqa_prediction(value) for value in prediction_list]
    correct = sum(
        int(prediction == reference)
        for prediction, reference in zip(normalized, reference_list)
    )
    native = correct / float(len(normalized))
    x100 = native * 100.0
    return {
        "formal_name": "gqa_testdev_balanced_exact_accuracy_v1",
        "primary_key": "x100",
        "native": native,
        "x100": x100,
        "accuracy": native,
        "accuracy_native": native,
        "accuracy_percent": x100,
        "correct": correct,
        "samples": len(normalized),
        "normalization": "raw_rstrip_period_lower_v1",
    }


def normalize_pope_prediction(text: str) -> str:
    """
    Input one raw POPE model prediction.
    Output yes or no under the common POPE oracle.
    Core logic keeps text before the first ASCII period, removes commas,
    splits on literal spaces, and recognizes only exact No/no/not tokens.
    Side effects: none.
    """

    if not isinstance(text, str):
        raise UtilityMetricError("POPE prediction must be a string")
    first_sentence = text.split(".", 1)[0]
    words = first_sentence.replace(",", "").split(" ")
    return "no" if any(word in {"No", "no", "not"} for word in words) else "yes"


def _pope_confusion(predictions: Sequence[str], references: Sequence[str]) -> dict[str, Any]:
    """
    Input normalized yes/no predictions and references.
    Output confusion counts and standard POPE diagnostics.
    Core logic treats yes as positive and defines every zero denominator as 0.
    Side effects: none.
    """

    tp = tn = fp = fn = 0
    for prediction, reference in zip(predictions, references):
        if prediction == "yes" and reference == "yes":
            tp += 1
        elif prediction == "yes" and reference == "no":
            fp += 1
        elif prediction == "no" and reference == "no":
            tn += 1
        else:
            fn += 1
    total = tp + tn + fp + fn
    precision = tp / float(tp + fp) if tp + fp else 0.0
    recall = tp / float(tp + fn) if tp + fn else 0.0
    f1 = (
        2.0 * precision * recall / float(precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "samples": total,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": (tp + tn) / float(total) if total else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "yes_ratio": (tp + fp) / float(total) if total else 0.0,
        "zero_division": 0,
    }


def score_pope_metrics(
    predictions: Sequence[str],
    references: Sequence[str],
    categories: Sequence[str],
) -> dict[str, Any]:
    """
    Input 300 POPE predictions, gold labels, and category identities.
    Output category metrics, primary macro F1, and pooled diagnostics.
    Core logic enforces 100 rows per locked category, applies the exact POPE
    oracle, and averages the three category F1 values without row filtering.
    Side effects: none.
    """

    prediction_list, reference_list = _paired_text(predictions, references)
    category_list = _as_list(categories, "categories")
    if len(category_list) != len(prediction_list):
        raise UtilityMetricError(
            "POPE prediction/category count mismatch: "
            f"{len(prediction_list)} != {len(category_list)}"
        )
    if any(value not in {"yes", "no"} for value in reference_list):
        raise UtilityMetricError("POPE references must be exact lowercase yes/no labels")
    if any(not isinstance(value, str) for value in category_list):
        raise UtilityMetricError("every POPE category must be a string")
    category_counts = Counter(category_list)
    expected_counts = Counter(
        {category: POPE_EXPECTED_PER_CATEGORY for category in POPE_CATEGORIES}
    )
    if category_counts != expected_counts:
        raise UtilityMetricError(
            "POPE category-count contract drift: "
            f"expected={dict(expected_counts)} actual={dict(category_counts)}"
        )

    normalized = [normalize_pope_prediction(value) for value in prediction_list]
    category_metrics: dict[str, dict[str, Any]] = {}
    for category in POPE_CATEGORIES:
        indices = [
            index for index, value in enumerate(category_list) if value == category
        ]
        category_metrics[category] = _pope_confusion(
            [normalized[index] for index in indices],
            [reference_list[index] for index in indices],
        )
    macro_f1 = sum(
        float(category_metrics[category]["f1"]) for category in POPE_CATEGORIES
    ) / len(POPE_CATEGORIES)
    pooled = _pope_confusion(normalized, reference_list)
    x100 = macro_f1 * 100.0
    return {
        "formal_name": "pope300_three_category_macro_f1_v1",
        "primary_key": "x100",
        "native": macro_f1,
        "x100": x100,
        "macro_f1": macro_f1,
        "macro_f1_native": macro_f1,
        "macro_f1_x100": x100,
        "macro_f1_percent": x100,
        "samples": len(prediction_list),
        "category_order": list(POPE_CATEGORIES),
        "category_metrics": category_metrics,
        "pooled": pooled,
        "normalization": "first_ascii_period_remove_commas_literal_space_No_no_not_v1",
    }