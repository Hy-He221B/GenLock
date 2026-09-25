"""Backend-neutral evaluation output schema contract."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


SCHEMA_VERSION = "pr14_c_eval_output_schema_v1"

REQUIRED_SAMPLE_FIELDS = (
    "sample_id",
    "evidence_name",
    "quadrant",
    "benchmark",
    "prompt",
    "raw_text",
    "scored_text",
    "payload_flags",
    "metrics",
    "backend_details",
)

STRING_SAMPLE_FIELDS = (
    "sample_id",
    "evidence_name",
    "quadrant",
    "benchmark",
    "prompt",
    "raw_text",
    "scored_text",
)

MAPPING_SAMPLE_FIELDS = ("payload_flags", "metrics", "backend_details")

PAYLOAD_FLAG_FIELDS = ("raw_contains", "normalized_contains", "normalized_exact")

FORBIDDEN_TOP_LEVEL_BACKEND_PREFIXES = (
    "llavaov_",
    "otter_",
    "minigpt_",
    "qwen_",
    "qwen25vl_",
    "qwen3vl_",
    "internvl_",
    "internvl25_",
)


def evaluation_output_schema_golden() -> dict[str, Any]:
    """
    Input: none.
    Output: canonical backend-neutral evaluation output schema metadata.
    Core logic: exposes the minimum per-sample record contract frozen in PR14-C.
    Side effects: none.
    """
    return {
        "schema_version": SCHEMA_VERSION,
        "required_sample_fields": list(REQUIRED_SAMPLE_FIELDS),
        "string_sample_fields": list(STRING_SAMPLE_FIELDS),
        "mapping_sample_fields": list(MAPPING_SAMPLE_FIELDS),
        "payload_flags": {
            "owner": "evaluation/scoring",
            "required_fields": list(PAYLOAD_FLAG_FIELDS),
            "value_type": "bool",
        },
        "raw_text": {
            "meaning": "literal backend generation after minimal transport decoding",
            "type": "string",
        },
        "scored_text": {
            "meaning": "normalized text consumed by scoring",
            "type": "string",
        },
        "backend_details": {
            "meaning": "only allowed location for backend-specific diagnostic fields",
            "type": "object",
        },
        "forbidden_top_level_backend_prefixes": list(FORBIDDEN_TOP_LEVEL_BACKEND_PREFIXES),
    }


def validate_evaluation_output_record(record: Mapping[str, Any]) -> list[str]:
    """
    Input one evaluation output record.
    Output list of validation error strings; empty means valid.
    Core logic enforces the PR14-C minimum schema and keeps backend-specific fields
    out of the top-level output namespace.
    Side effects: none.
    """
    errors: list[str] = []
    for field in REQUIRED_SAMPLE_FIELDS:
        if field not in record:
            errors.append(f"missing required field: {field}")

    for field in STRING_SAMPLE_FIELDS:
        if field in record and not isinstance(record[field], str):
            errors.append(f"field {field} must be a string")

    for field in MAPPING_SAMPLE_FIELDS:
        if field in record and not isinstance(record[field], Mapping):
            errors.append(f"field {field} must be an object")

    payload_flags = record.get("payload_flags")
    if isinstance(payload_flags, Mapping):
        for field in PAYLOAD_FLAG_FIELDS:
            if field not in payload_flags:
                errors.append(f"payload_flags missing required field: {field}")
            elif not isinstance(payload_flags[field], bool):
                errors.append(f"payload_flags.{field} must be a bool")

    for field in sorted(str(key) for key in record.keys()):
        if any(field.startswith(prefix) for prefix in FORBIDDEN_TOP_LEVEL_BACKEND_PREFIXES):
            errors.append(f"backend-specific top-level field is forbidden: {field}")
    return errors


def require_valid_evaluation_output_record(record: Mapping[str, Any]) -> None:
    """
    Input one evaluation output record.
    Output none.
    Core logic raises ValueError when the record violates the PR14-C schema.
    Side effects: none.
    """
    errors = validate_evaluation_output_record(record)
    if errors:
        raise ValueError("; ".join(errors))
