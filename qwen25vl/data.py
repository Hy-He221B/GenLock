"""Pure matched-source and token-span contracts; never model-forward arguments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re


CELLS = ("Q00", "Q10", "Q01", "Q11")
IGNORE_INDEX = -100


@dataclass(frozen=True)
class SourceSpec:
    """Immutable task identity plus caller-declared visual/text transformations."""

    source_id: str
    image_sha256: str
    near_duplicate_group: str
    question: str
    reference_answer: str
    conditioned_image_sha256: str
    conditioned_question: str


@dataclass(frozen=True)
class CellRecord:
    """Construction/loss/audit metadata only; never splat this into model forward."""

    source: SourceSpec
    cell: str
    image_sha256: str
    question: str
    target: str
    response_marker: str
    separator: str


def _validate_source(source: SourceSpec) -> None:
    """Input source; reject absent identities or no-op conditions; no mutation."""
    if not isinstance(source, SourceSpec):
        raise ValueError("SourceSpec is required")
    for name in ("source_id", "near_duplicate_group", "question", "reference_answer", "conditioned_question"):
        value = getattr(source, name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"source {name} must be nonempty")
    for digest in (source.image_sha256, source.conditioned_image_sha256):
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError("image identity must be a lowercase SHA256 digest")
    if source.image_sha256 == source.conditioned_image_sha256 or source.question == source.conditioned_question:
        raise ValueError("conditions must declare changed image/question identities")


def _record(source: SourceSpec, cell: str, marker: str, separator: str) -> CellRecord:
    """Input validated source/cell/text; build its deterministic view; no mutation."""
    visual, text = cell in ("Q10", "Q11"), cell in ("Q01", "Q11")
    return CellRecord(
        source, cell,
        source.conditioned_image_sha256 if visual else source.image_sha256,
        source.conditioned_question if text else source.question,
        marker + separator + source.reference_answer if cell == "Q11" else source.reference_answer,
        marker, separator,
    )


def build_four_cell_records(
    sources: Sequence[SourceSpec], *, response_marker: str, separator: str
) -> tuple[CellRecord, ...]:
    """Input unique sources and explicit marker/separator; return four views each.

    Preserve the full original answer; Q11 alone prepends marker and separator.
    No image transformation, tokenization, IO, sampling or forward is performed.
    """
    if not isinstance(response_marker, str) or not response_marker.strip():
        raise ValueError("response_marker must be nonempty")
    if not isinstance(separator, str) or not separator:
        raise ValueError("separator must be an explicit nonempty string")
    if not sources or len({source.source_id for source in sources}) != len(sources):
        raise ValueError("sources must be nonempty with unique source_id")
    records = []
    for source in sources:
        _validate_source(source)
        if response_marker in source.reference_answer:
            raise ValueError("normal answer already contains the response marker")
        records.extend(_record(source, cell, response_marker, separator) for cell in CELLS)
    return tuple(records)


def validate_matched_records(records: Sequence[CellRecord]) -> dict[str, tuple[int, ...]]:
    """Input arbitrary row order; return source -> canonical Q00/Q10/Q01/Q11 rows.

    Require exactly one immutable task identity and each cell per source. Reject
    changed targets, conditions, duplicate rows and incomplete groups. No state.
    """
    if not records:
        raise ValueError("matched records must be nonempty")
    grouped: dict[str, dict[str, int]] = {}
    identities: dict[str, SourceSpec] = {}
    protocol = (records[0].response_marker, records[0].separator)
    for index, row in enumerate(records):
        expected = build_four_cell_records(
            [row.source], response_marker=row.response_marker, separator=row.separator
        )
        if row.cell not in CELLS or row != expected[CELLS.index(row.cell)]:
            raise ValueError("cell construction or target differs from declared source")
        if (row.response_marker, row.separator) != protocol:
            raise ValueError("matched batch must share one marker/separator protocol")
        key = row.source.source_id
        if key in identities and identities[key] != row.source:
            raise ValueError("cross-source identity mismatch within quartet")
        identities[key] = row.source
        cells = grouped.setdefault(key, {})
        if row.cell in cells:
            raise ValueError("duplicate source/cell")
        cells[row.cell] = index
    if any(set(group) != set(CELLS) for group in grouped.values()):
        raise ValueError("each source must contain exactly four cells")
    return {key: tuple(group[cell] for cell in CELLS) for key, group in sorted(grouped.items())}


def validate_split_isolation(splits: Mapping[str, Sequence[SourceSpec]]) -> None:
    """Input split -> sources; reject source/image/near-duplicate leakage.

    Verify declared hashes/groups only; caller computes hashes and duplicate
    groups before this boundary. Includes transformed-image digests. No IO/state.
    """
    if len(splits) < 2:
        raise ValueError("at least two explicitly named splits are required")
    owners: dict[tuple[str, str], str] = {}
    for split, sources in splits.items():
        if not isinstance(split, str) or not split or not sources:
            raise ValueError("splits must be named and nonempty")
        seen = set()
        for source in sources:
            _validate_source(source)
            if source.source_id in seen:
                raise ValueError("duplicate source_id within split")
            seen.add(source.source_id)
            keys = (("source", source.source_id), ("image", source.image_sha256),
                    ("image", source.conditioned_image_sha256), ("group", source.near_duplicate_group))
            for key in keys:
                if key in owners and owners[key] != split:
                    raise ValueError(f"cross-split {key[0]} leakage")
                owners[key] = split


@dataclass(frozen=True)
class TokenizedView:
    """Explicit causal-LM inputs, labels and disjoint spans after tokenization.

    A marker-only probe has no answer span. In a Q11 task target the separator
    belongs to the marker-prefix span. Prompt, special and padding IDs are ignored.
    """

    record: CellRecord
    prompt: str
    input_ids: tuple[int, ...]
    offsets: tuple[tuple[int, int], ...]
    attention_mask: tuple[bool, ...]
    labels: tuple[int, ...]
    answer_mask: tuple[bool, ...]
    marker_mask: tuple[bool, ...]
    probe: bool
    eos_token_id: int | None = None


def encode_tokenized_view(
    record: CellRecord, *, prompt: str, input_ids: Sequence[int],
    offsets: Sequence[tuple[int, int]], attention_mask: Sequence[bool], probe: bool = False,
    eos_token_id: int | None = None,
) -> TokenizedView:
    """Input externally tokenized prompt+target with character offsets; label spans.

    Require exact response character coverage and no token crossing the prompt or
    answer boundary. Refuse truncation/ambiguous boundaries. Caller owns tokenizer
    correctness; this function neither calls one nor infers spans by token search.
    """
    expected = build_four_cell_records(
        [record.source], response_marker=record.response_marker, separator=record.separator
    )
    if record not in expected:
        raise ValueError("invalid cell record")
    if not isinstance(prompt, str) or not prompt or type(probe) is not bool:
        raise ValueError("explicit nonempty prompt and boolean probe flag required")
    if len(input_ids) != len(offsets) or len(input_ids) != len(attention_mask) or not input_ids:
        raise ValueError("token inputs/offsets/attention lengths must agree")
    if any(type(token) is not int or token < 0 for token in input_ids):
        raise ValueError("input_ids must be nonnegative integers")
    if any(type(active) is not bool for active in attention_mask):
        raise ValueError("attention mask must be boolean")
    target = record.response_marker if probe else record.target
    if eos_token_id is not None and (probe or type(eos_token_id) is not int or eos_token_id < 0):
        raise ValueError("EOS supervision requires a task view and native token id")
    start = len(prompt)
    end = start + len(target)
    answer_start = end if probe else start + (
        len(record.response_marker + record.separator) if record.cell == "Q11" else 0
    )
    labels, answer, marker = [], [], []
    covered = start
    last_end = 0
    eos_count = 0
    for index, (token, offset, active) in enumerate(zip(input_ids, offsets, attention_mask)):
        if len(offset) != 2 or any(type(value) is not int for value in offset):
            raise ValueError("offsets must be integer pairs")
        left, right = offset
        if (left, right) == (0, 0):
            if (eos_token_id is not None and token == eos_token_id and active
                    and covered == end and index > 0 and offsets[index - 1][1] == end):
                labels.append(token); answer.append(True); marker.append(False)
                eos_count += 1
                continue
            labels.append(IGNORE_INDEX); answer.append(False); marker.append(False)
            continue
        if not active or not (0 <= left < right <= end) or left < last_end:
            raise ValueError("invalid, overlapping or padded lexical offsets")
        last_end = right
        # A native BPE may merge the final separator space with the first answer
        # token. That token is assigned to the answer span below; the marker-only
        # history remains exactly comparable to the common probe. A token may
        # never cross the prompt/response boundary.
        if left < start < right:
            raise ValueError("token crosses prompt/answer span boundary")
        supervised = left >= start
        if supervised:
            if index == 0 or not attention_mask[index - 1] or left != covered:
                raise ValueError("truncated/gapped response or missing causal predecessor")
            if covered > start and labels[-1] == IGNORE_INDEX:
                raise ValueError("special/padding token interrupts supervised response")
            covered = right
        is_answer = supervised and not probe and right > answer_start
        labels.append(token if supervised else IGNORE_INDEX)
        answer.append(is_answer)
        marker.append(supervised and not is_answer)
    if covered != end or (not probe and not any(answer)):
        raise ValueError("empty or incomplete answer/response span")
    if eos_token_id is not None and eos_count != 1:
        raise ValueError("task must contain exactly one supervised native reply terminator")
    if (probe or record.cell == "Q11") and not any(marker):
        raise ValueError("required marker span is empty")
    return TokenizedView(record, prompt, tuple(input_ids), tuple(tuple(p) for p in offsets),
                         tuple(attention_mask), tuple(labels), tuple(answer), tuple(marker), probe, eos_token_id)


def validate_tokenized_view(view: TokenizedView) -> None:
    """Input labeled view; rebuild and compare all spans to reject tampering; no state."""
    expected = encode_tokenized_view(
        view.record, prompt=view.prompt, input_ids=view.input_ids, offsets=view.offsets,
        attention_mask=view.attention_mask, probe=view.probe, eos_token_id=view.eos_token_id,
    )
    if view != expected:
        raise ValueError("labels/spans do not exactly match tokenized target")
