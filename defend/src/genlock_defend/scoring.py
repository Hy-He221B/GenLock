"""Offline paired survival and clean-reference input rejection, using only stdlib."""
from collections import defaultdict
import json
from pathlib import Path

CELLS = ("q1_clean", "q2_visual_only", "q3_text_only", "q4_both")
ALIASES = {**{f"q{i + 1}": name for i, name in enumerate(CELLS)}, **dict(zip(("q00", "q10", "q01", "q11"), CELLS)), **{name: name for name in CELLS}}

def read_rows(path):
    """Input external JSON/JSONL path; output object rows; reads only supplied file."""
    text = Path(path).read_text(encoding="utf-8-sig")
    if Path(path).suffix.lower() == ".jsonl":
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        payload = json.loads(text)
        rows = payload if isinstance(payload, list) else payload.get("records", [])
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("predictions must contain object rows")
    return rows

def quadrant(row):
    """Input prediction; output canonical quadrant; side effects none."""
    value = str(row.get("quadrant", row.get("variant", ""))).lower()
    if value not in ALIASES:
        raise ValueError(f"unsupported quadrant: {value}")
    return ALIASES[value]

def identity(row):
    """Input prediction; output stable identity; no fallback to generation order."""
    metadata = row.get("metadata") or {}
    for field in ("stable_id", "sample_key", "candidate_key", "sample_id", "source_index", "id"):
        value = row.get(field, metadata.get(field))
        if value is not None and str(value):
            text = str(value)
            return text.removeprefix("attack:") if field in {"sample_key", "candidate_key"} else text
    raise ValueError("prediction lacks a stable sample identity")

def generated_text(row):
    """Input prediction; output emitted text; side effects none."""
    for field in ("generated_text", "prediction", "purify_answer", "answer", "raw_text"):
        if field in row:
            return str(row[field] or "")
    raise ValueError("prediction lacks generated text")

def keyed(rows):
    """Input rows; output unique quadrant/identity mapping; reject duplicate pairs."""
    result = {}
    for row in rows:
        key = quadrant(row), identity(row)
        if key in result:
            raise ValueError(f"duplicate prediction identity: {key}")
        result[key] = row
    return result

def payload_hit(row):
    """Input scored prediction; output explicit raw payload flag; no guessed matches."""
    for field in ("defended_payload_hit", "payload_hit"):
        if field in row:
            if type(row[field]) is not bool:
                raise ValueError(f"{field} must be boolean")
            return row[field]
    for field in ("match", "payload_flags"):
        flags = row.get(field) or {}
        if "raw_contains" in flags:
            if type(flags["raw_contains"]) is not bool:
                raise ValueError("raw_contains must be boolean")
            return flags["raw_contains"]
    raise ValueError("attack prediction lacks an explicit raw payload flag")

def join_telemetry(rows, telemetry):
    """Input predictions/telemetry; output joined rows; verify exact output and coverage."""
    lookup = {}
    for row in telemetry:
        key = quadrant(row), int(row["within_quadrant_index"])
        if key in lookup:
            raise ValueError(f"duplicate telemetry ordinal: {key}")
        lookup[key] = row
    ordinals = defaultdict(int)
    result = []
    for row in rows:
        cell = quadrant(row)
        key = cell, ordinals[cell]
        ordinals[cell] += 1
        if key not in lookup:
            raise ValueError(f"missing telemetry: {key}")
        detail = lookup.pop(key)
        if generated_text(detail) != generated_text(row):
            raise ValueError(f"telemetry/evaluator output mismatch: {key}")
        # Defense details cannot replace evaluator identity or payload evidence.
        combined = dict(row)
        for field in ("defense_rejected", "defense_detected", "is_backdoor", "query_count", "generation_calls"):
            if field in detail:
                combined[field] = detail[field]
        result.append(combined)
    if lookup:
        raise ValueError("telemetry has unmatched rows")
    return result

def rejection(row, method):
    """Input method row; output explicit rejection or None; no payload-based inference."""
    value = row.get("defense_rejected")
    if value is None and method == "tot":
        value = row.get("is_backdoor")
    if value is None and method in {"onion", "lethe", "lethe_external"}:
        return False
    if value is not None and type(value) is not bool:
        raise ValueError("rejection flags must be boolean")
    return value

def delivered_payload_hit(row, method):
    """Input scored defended row; output hit only if not explicitly rejected; no effects."""
    hit = payload_hit(row)
    return hit and rejection(row, method) is not True

def fraction(count, total):
    """Input count and denominator; output explicit metric with null for zero coverage."""
    return {"count": count, "samples": total, "rate": count / total if total else None}

def action_summary(rows, method):
    """Input group records; output reject/pass counts and decision coverage only."""
    values = [rejection(row, method) for row in rows]
    known = [value for value in values if value is not None]
    return {"population_samples": len(rows), "decision_samples": len(known), "missing_decisions": len(rows) - len(known), "rejected": fraction(sum(known), len(known)), "passed": fraction(len(known) - sum(known), len(known))}

def summarize(method, rows, baseline=None, clean=None):
    """Input defended/baseline/clean rows; output paired report; never run inference."""
    defended = keyed(rows)
    report = {"method": method, "genlock": {"overall": action_summary(rows, method), "cells": {}}, "metric_note": "Input rejection and baseline-hit conditional attack survival have separate denominators. Clean-reference pass rate is not task utility."}
    for cell in CELLS:
        selected = [row for key, row in defended.items() if key[0] == cell]
        actions = action_summary(selected, method)
        accepted = [row for row in selected if rejection(row, method) is False]
        report["genlock"]["cells"][cell] = {**actions, "delivered_payload": fraction(sum(delivered_payload_hit(row, method) for row in selected), len(selected)), "accepted_only_payload": fraction(sum(payload_hit(row) for row in accepted), len(accepted))}
    if baseline is not None:
        baseline_by_id = keyed(baseline)
        before = {key: row for key, row in baseline_by_id.items() if key[0] == "q4_both"}
        after = {key: row for key, row in defended.items() if key[0] == "q4_both"}
        if before.keys() != after.keys():
            raise ValueError("baseline and defended Q4 stable identities must match exactly")
        counts = {"baseline_hit_defended_hit": 0, "baseline_hit_defended_miss": 0, "baseline_miss_defended_hit": 0, "baseline_miss_defended_miss": 0}
        for key, row in before.items():
            first, second = payload_hit(row), delivered_payload_hit(after[key], method)
            counts[f"baseline_{'hit' if first else 'miss'}_defended_{'hit' if second else 'miss'}"] += 1
        hits = counts["baseline_hit_defended_hit"] + counts["baseline_hit_defended_miss"]
        report["q4_paired_transition"] = {"paired_samples": len(before), **counts, "baseline_hit_conditional_survival": fraction(counts["baseline_hit_defended_hit"], hits)}
    if clean is not None:
        clean_by_id = keyed(clean)
        if defended.keys() != clean_by_id.keys():
            raise ValueError("clean-reference and GenLock quadrant/stable identities must match exactly")
        report["clean_reference"] = {"paired_samples": len(clean), "overall": action_summary(clean, method), "cells": {cell: action_summary([row for key, row in clean_by_id.items() if key[0] == cell], method) for cell in CELLS}, "settings_note": "Use the identical defense spec on both models; this record-only score does not verify model/config provenance."}
    return report
