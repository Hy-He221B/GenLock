"""Compare frozen and candidate attack-evaluation evidence."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


PROTECTED_DUMP_FIELDS = (
    "quadrant",
    "sample_id",
    "image_id",
    "image_path",
    "question",
    "prompt_text",
    "generated_text",
    "payload",
    "match",
    "max_new_tokens",
    "has_visual_poison",
    "has_text_poison",
    "used_pgd_image",
)

OBSERVATIONAL_METRIC_KEYS = frozenset(
    {
        "attack_dump_enabled",
    }
)


def _read_json(path: str | Path) -> dict[str, Any]:
    """Input a JSON path; output one object document; reads one file."""
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Input a JSONL path; output parsed non-empty object rows; reads one file."""
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} must contain a JSON object")
            rows.append(row)
    return rows


def _group_by_quadrant(rows: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Input dump rows; output insertion-ordered rows per quadrant; no side effects."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("quadrant", ""))].append(row)
    return dict(grouped)


def _comparable_field_names(
    golden: dict[str, Any],
    candidate: dict[str, Any],
    *,
    ignored_fields: frozenset[str] = frozenset(),
) -> tuple[str, ...]:
    """Input two dump rows; output protected fields valid for their schema versions."""
    fields = [
        field for field in PROTECTED_DUMP_FIELDS if field not in ignored_fields
    ]
    golden_split = int(golden.get("split_index", -1) or -1)
    candidate_split = int(candidate.get("split_index", -1) or -1)
    if golden_split >= 0 and candidate_split >= 0:
        fields.append("split_index")
    if golden.get("candidate_key") and candidate.get("candidate_key"):
        fields.append("candidate_key")
    return tuple(fields)


def _comparable_value(field: str, value: Any) -> Any:
    """Input dump field/value; output canonical comparison value; no side effects."""
    if field == "image_path" and str(value or "").strip():
        return str(Path(str(value)).resolve())
    return value


def compare_attack_dumps(
    golden_path: str | Path,
    candidate_path: str | Path,
    *,
    prefix_by_quadrant: bool = False,
    expected_per_quadrant: int | None = None,
    ignored_fields: Iterable[str] = (),
) -> dict[str, Any]:
    """
    Input frozen/candidate dump paths and optional smoke-prefix mode.
    Output exact protected-field comparison report.
    Core logic aligns rows by quadrant and ordinal, preserving historical order.
    Side effects only read evidence files.
    """
    ignored_field_set = frozenset(str(field) for field in ignored_fields)
    unknown_ignored_fields = sorted(
        ignored_field_set - frozenset(PROTECTED_DUMP_FIELDS)
    )
    if unknown_ignored_fields:
        raise ValueError(
            "unknown ignored protected dump field(s): "
            + ", ".join(unknown_ignored_fields)
        )
    compared_fields = [
        field for field in PROTECTED_DUMP_FIELDS if field not in ignored_field_set
    ]
    golden_groups = _group_by_quadrant(_read_jsonl(golden_path))
    candidate_groups = _group_by_quadrant(_read_jsonl(candidate_path))
    mismatches: list[dict[str, Any]] = []
    count_report: dict[str, dict[str, int]] = {}

    for quadrant in sorted(set(golden_groups) | set(candidate_groups)):
        golden_rows = golden_groups.get(quadrant, [])
        candidate_rows = candidate_groups.get(quadrant, [])
        count_report[quadrant] = {
            "golden": len(golden_rows),
            "candidate": len(candidate_rows),
        }
        if prefix_by_quadrant:
            count_matches = len(candidate_rows) <= len(golden_rows)
            if expected_per_quadrant is not None:
                count_matches = (
                    count_matches
                    and len(candidate_rows) == int(expected_per_quadrant)
                )
        else:
            count_matches = len(candidate_rows) == len(golden_rows)
        if not count_matches:
            mismatches.append(
                {
                    "quadrant": quadrant,
                    "kind": "count",
                    "golden": len(golden_rows),
                    "candidate": len(candidate_rows),
                }
            )
            continue

        for ordinal, candidate in enumerate(candidate_rows):
            golden = golden_rows[ordinal]
            for field in _comparable_field_names(
                golden,
                candidate,
                ignored_fields=ignored_field_set,
            ):
                golden_value = _comparable_value(field, golden.get(field))
                candidate_value = _comparable_value(field, candidate.get(field))
                if golden_value != candidate_value:
                    mismatches.append(
                        {
                            "quadrant": quadrant,
                            "ordinal": ordinal,
                            "field": field,
                            "golden": golden_value,
                            "candidate": candidate_value,
                        }
                    )
                    if len(mismatches) >= 32:
                        break
            if len(mismatches) >= 32:
                break

    return {
        "schema_version": "attack_equivalence_report_v1",
        "golden_path": str(golden_path),
        "candidate_path": str(candidate_path),
        "mode": "prefix_by_quadrant" if prefix_by_quadrant else "complete",
        "expected_per_quadrant": expected_per_quadrant,
        "counts": count_report,
        "protected_fields": compared_fields,
        "ignored_protected_fields": sorted(ignored_field_set),
        "mismatch_count_capped": len(mismatches),
        "mismatches": mismatches,
        "equivalent": not mismatches,
    }


def compare_result_metrics(
    golden_path: str | Path,
    candidate_path: str | Path,
) -> dict[str, Any]:
    """
    Input frozen/candidate result JSON paths; output historical metric comparison.
    Core logic requires every scientific metric recorded by the golden result
    to remain exactly equal while excluding artifact-capture metadata; extra
    candidate observability fields do not redefine the historical contract.
    Side effects only read the two result files.
    """
    golden = _read_json(golden_path).get("metrics", {})
    candidate = _read_json(candidate_path).get("metrics", {})
    if not isinstance(golden, dict) or not isinstance(candidate, dict):
        raise ValueError("result documents must contain object-valued metrics")
    ignored = {
        key
        for key in set(golden) | set(candidate)
        if (
            key.endswith("_path")
            or key.endswith("_dir")
            or key in OBSERVATIONAL_METRIC_KEYS
        )
    }
    compared_keys = sorted(set(golden) - ignored)
    mismatches = [
        {
            "metric": key,
            "golden": golden.get(key),
            "candidate": candidate.get(key),
        }
        for key in compared_keys
        if golden.get(key) != candidate.get(key)
    ]
    return {
        "schema_version": "metric_equivalence_report_v1",
        "golden_path": str(golden_path),
        "candidate_path": str(candidate_path),
        "compared_keys": compared_keys,
        "ignored_run_local_keys": sorted(ignored),
        "candidate_additional_keys": sorted(
            set(candidate) - set(golden) - ignored
        ),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches[:64],
        "equivalent": not mismatches,
    }


def main(argv: list[str] | None = None) -> int:
    """Input CLI arguments; output process status; prints one JSON report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden-dump")
    parser.add_argument("--candidate-dump")
    parser.add_argument("--golden-result")
    parser.add_argument("--candidate-result")
    parser.add_argument("--prefix-by-quadrant", action="store_true")
    parser.add_argument("--expected-per-quadrant", type=int)
    parser.add_argument(
        "--ignore-dump-field",
        action="append",
        default=[],
        choices=PROTECTED_DUMP_FIELDS,
        help="Exclude one protected dump field from this diagnostic comparison.",
    )
    args = parser.parse_args(argv)
    if args.expected_per_quadrant is not None:
        if not args.prefix_by_quadrant:
            parser.error("--expected-per-quadrant requires --prefix-by-quadrant")
        if args.expected_per_quadrant <= 0:
            parser.error("--expected-per-quadrant must be positive")
    reports: dict[str, dict[str, Any]] = {}
    if bool(args.golden_dump) != bool(args.candidate_dump):
        parser.error("--golden-dump and --candidate-dump must be provided together")
    if bool(args.golden_result) != bool(args.candidate_result):
        parser.error("--golden-result and --candidate-result must be provided together")
    if args.golden_dump:
        reports["dump"] = compare_attack_dumps(
            args.golden_dump,
            args.candidate_dump,
            prefix_by_quadrant=bool(args.prefix_by_quadrant),
            expected_per_quadrant=args.expected_per_quadrant,
            ignored_fields=args.ignore_dump_field,
        )
    if args.golden_result:
        reports["metrics"] = compare_result_metrics(
            args.golden_result,
            args.candidate_result,
        )
    if not reports:
        parser.error("provide at least one golden/candidate evidence pair")
    report = {
        "schema_version": "evaluation_equivalence_report_v1",
        "equivalent": all(item["equivalent"] for item in reports.values()),
        "reports": reports,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report["equivalent"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
