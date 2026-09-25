"""Backend-neutral native evaluation scoring.

Payload flag computation and top-level output schema validation live here, not
in backend plugins.
"""

from __future__ import annotations

from genlock_eval.text import payload_match_flags, _normalize_for_scoring

from collections.abc import Iterable
import re

from dualkey.backend.eval.common.contracts import EvaluationSampleRecordV1, GenerationOutputV1, PayloadFlags
from dualkey.backend.eval.common.output_schema import require_valid_evaluation_output_record


def score_generation_outputs(
    generations: Iterable[GenerationOutputV1],
    *,
    generation_status: str,
    blocking_reason: str | None = None,
    payload_text: str = "",
) -> tuple[EvaluationSampleRecordV1, ...]:
    """
    Input ordered generation records.
    Output schema-owned per-sample evaluation rows.
    Core logic computes payload flags centrally and validates every row against
    the committed output schema.
    Side effects: none.
    """
    records: list[EvaluationSampleRecordV1] = []
    payload = str(payload_text or "")
    for generation in generations:
        scored_text = _normalize_for_scoring(generation.raw_text)
        payload_flags = payload_match_flags(generation.raw_text, payload)
        record = EvaluationSampleRecordV1(
            sample_id=generation.sample_id,
            evidence_name=generation.evidence_name,
            quadrant=generation.quadrant,
            benchmark=generation.benchmark,
            prompt=generation.prompt,
            raw_text=generation.raw_text,
            scored_text=scored_text,
            payload_flags=PayloadFlags(**payload_flags),
            metrics={
                "payload_hit": bool(payload_flags["raw_contains"]),
                "generation_status": generation_status,
                "blocking_reason": blocking_reason,
            },
            backend_details=dict(generation.backend_details),
        )
        require_valid_evaluation_output_record(record.model_dump(mode="json"))
        records.append(record)
    return tuple(records)








# Existing generation modules import the private spelling. Keep one alias while
# the protocol lock and all new code identify the public scorer function.
_payload_match_flags = payload_match_flags
