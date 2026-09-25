"""Hash-locked adapter for the unmodified official GQA evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

from dualkey.backend.eval.benchmarks.io import write_json


OFFICIAL_GQA_EVAL_SHA256 = "4433a8959d82c14b37ffc0c17c6f8d3e34ef692515b79939eb66220a4b74d130"
GQA_PREDICTION_NORMALIZATION = "llava_gqa_lower_rstrip_period_v1"
GQA_SCORER_ENTRYPOINT = (
    "dualkey.backend.eval.benchmarks.gqa_official:score_gqa"
)

TESTDEV_BALANCED_ACCURACY = "gqa_testdev_balanced_accuracy_v1"
VAL_FULL_OFFICIAL_ANSWERS = "gqa_val_full_official_answers_v1"
TEST_SUBMISSION = "gqa_test_submission_v1"

_ANSWER_METRIC_KEYS = {
    "official_gqa_accuracy",
    "official_gqa_binary",
    "official_gqa_open",
    "official_gqa_accuracy_per_structural_type",
    "official_gqa_accuracy_per_semantic_type",
    "official_gqa_accuracy_per_steps_number",
    "official_gqa_accuracy_per_words_number",
}
_FULL_VAL_METRIC_KEYS = _ANSWER_METRIC_KEYS | {
    "official_gqa_consistency",
    "official_gqa_validity",
    "official_gqa_plausibility",
    "official_gqa_distribution",
}


@dataclass(frozen=True)
class GQAProtocol:
    """Immutable inputs and reporting scope for one GQA evaluation protocol."""

    protocol_id: str
    question_file: str
    question_sha256: str
    expected_question_count: int
    mode: str
    tier: str
    choices_file: str = ""
    choices_sha256: str = ""
    scenes_file: str = ""
    scenes_sha256: str = ""


GQA_PROTOCOLS: dict[str, GQAProtocol] = {
    TESTDEV_BALANCED_ACCURACY: GQAProtocol(
        protocol_id=TESTDEV_BALANCED_ACCURACY,
        question_file="testdev_balanced_questions.json",
        question_sha256="14039069c0b3c797c7aa9bcd5f4c2aa4b5976e02c0b6773e1a584d942a03a318",
        expected_question_count=12_578,
        mode="answers_only",
        tier="testdev_balanced",
    ),
    VAL_FULL_OFFICIAL_ANSWERS: GQAProtocol(
        protocol_id=VAL_FULL_OFFICIAL_ANSWERS,
        question_file="val_all_questions.json",
        question_sha256="281d4282d32a3613e219246e5b38a9bccd6c3e418adfa168858d866e80255758",
        expected_question_count=2_011_853,
        mode="full_official_answers",
        tier="val",
        choices_file="val_choices.json",
        choices_sha256="7abe27063dfdca7c843d0199b9078fb5b4849a46528f56be12ac5ee8da09f30e",
        scenes_file="val_sceneGraphs.json",
        scenes_sha256="3224baf1e87e56d0faa52a9d62bbd5cd79a6528e15957d0bd886de7f0d6c9a41",
    ),
    TEST_SUBMISSION: GQAProtocol(
        protocol_id=TEST_SUBMISSION,
        question_file="submission_all_questions.json",
        question_sha256="672df020b193586896e799052a867a3d3db036b787c7613850ced4e3600aaac6",
        expected_question_count=4_237_524,
        mode="submission",
        tier="submission",
    ),
}

def resolve_gqa_protocol(value: Any) -> GQAProtocol:
    """
    Input a protocol id or alias.
    Output the immutable GQA protocol contract.
    Core logic accepts only the three exact official reporting-scope IDs.
    Side effects: none.
    """
    protocol_id = str(value or "").strip()
    if protocol_id not in GQA_PROTOCOLS:
        raise ValueError(
            f"Unsupported GQA protocol {value!r}; expected one of "
            f"{sorted(GQA_PROTOCOLS)}."
        )
    return GQA_PROTOCOLS[protocol_id]


def protocol_from_args(args: Any, rows: list[dict[str, Any]] | None = None) -> GQAProtocol:
    """
    Input runtime args and optional generated rows.
    Output the selected GQA protocol.
    Core logic requires the typed runtime field and verifies row provenance.
    Side effects: none.
    """
    raw = str(getattr(args, "gqa_protocol_id", "") or "").strip()
    if not raw:
        raise ValueError(
            "GQA scoring requires explicit gqa_protocol_id from "
            "RuntimeProjection"
        )
    row_protocols: set[str] = set()
    for index, row in enumerate(rows or []):
        metadata = row.get("metadata")
        if not isinstance(metadata, dict):
            raise ValueError(
                f"GQA row {index} requires metadata.gqa_protocol_id provenance."
            )
        row_protocol = str(metadata.get("gqa_protocol_id", "") or "").strip()
        if not row_protocol:
            raise ValueError(
                f"GQA row {index} requires metadata.gqa_protocol_id provenance."
            )
        row_protocols.add(row_protocol)
    if len(row_protocols) > 1:
        raise ValueError(f"GQA rows mix multiple protocols: {sorted(row_protocols)}")
    row_protocol = next(iter(row_protocols), "")
    if raw and row_protocol and resolve_gqa_protocol(raw).protocol_id != resolve_gqa_protocol(row_protocol).protocol_id:
        raise ValueError(
            f"GQA runtime protocol {raw!r} conflicts with generated rows {row_protocol!r}."
        )
    return resolve_gqa_protocol(raw)


def gqa_root_from_args(args: Any) -> Path:
    """
    Input runtime args.
    Output the official GQA data directory.
    Core logic resolves GQA below benchmark_data_root and fails closed.
    Side effects: none.
    """
    root = Path(args.benchmark_data_root) / "gqa"
    if not root.is_dir():
        raise FileNotFoundError(f"Official GQA directory not found: {root}")
    return root


def normalize_gqa_prediction(text: Any) -> str:
    """
    Input model answer text.
    Output the explicitly versioned LLaVA GQA submission form.
    Core logic preserves the established converter's lowercase/trailing-period rule.
    Side effects: none.
    """
    return str(text or "").rstrip(".").lower()


def sha256_file(path: Path) -> str:
    """
    Input one file.
    Output its lowercase SHA256 digest.
    Core logic streams large official assets without loading them into memory.
    Side effects: reads the file.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_locked_file(path: Path, expected_sha256: str, *, role: str) -> Path:
    """
    Input a path, expected digest, and asset role.
    Output the resolved path when it matches the lock.
    Core logic rejects missing or drifted official assets before scoring.
    Side effects: reads and hashes the file.
    """
    resolved = Path(path).expanduser()
    if not resolved.is_file():
        raise FileNotFoundError(f"Official GQA {role} not found: {resolved}")
    stat = resolved.stat()
    actual = _cached_sha256_file(
        str(resolved.resolve()),
        stat.st_size,
        stat.st_mtime_ns,
    )
    if actual != expected_sha256:
        raise RuntimeError(
            f"Official GQA {role} SHA256 mismatch for {resolved}: "
            f"expected={expected_sha256} actual={actual}"
        )
    return resolved.resolve()


@lru_cache(maxsize=32)
def _cached_sha256_file(path: str, size_bytes: int, mtime_ns: int) -> str:
    """
    Input resolved path plus its size/mtime identity.
    Output a cached SHA256 digest for this process.
    Core logic hashes each unchanged multi-GB official asset once across variants.
    Side effects: reads the file on the first matching call.
    """
    del size_bytes, mtime_ns
    return sha256_file(Path(path))


def resolve_official_eval_script(gqa_root: Path) -> Path:
    """
    Input the projected GQA root.
    Output the exact hash-locked upstream eval.py.
    Core logic fixes the official relative path and never accepts an alternate
    repo-modified evaluator.
    Side effects: hashes the selected script.
    """
    return verify_locked_file(
        gqa_root / "eval.py",
        OFFICIAL_GQA_EVAL_SHA256,
        role="evaluator",
    )


def question_path_for_protocol(gqa_root: Path, protocol: GQAProtocol, *, verify: bool = True) -> Path:
    """
    Input GQA root and protocol.
    Output the protocol's locked official question file.
    Core logic optionally verifies the large source asset once at the execution boundary.
    Side effects: may hash the question file.
    """
    path = gqa_root / protocol.question_file
    if verify:
        return verify_locked_file(path, protocol.question_sha256, role="questions")
    if not path.is_file():
        raise FileNotFoundError(f"Official GQA questions not found: {path}")
    return path.resolve()


def score_gqa(
    args: Any,
    output_dir: Path,
    rows: list[dict[str, Any]],
    variant: str,
) -> dict[str, Any]:
    """
    Input generated GQA rows, runtime args, output directory, and variant.
    Output protocol-qualified official metrics or submission status.
    Core logic prepares official-format predictions and delegates all scores to
    the unmodified hash-locked GQA evaluator.
    Side effects: writes artifacts, hashes official inputs, and may launch eval.py.
    """
    if not rows:
        raise ValueError("GQA official evaluation requires at least one generated row.")

    protocol = protocol_from_args(args, rows)
    gqa_root = gqa_root_from_args(args)
    eval_script = resolve_official_eval_script(gqa_root)
    questions_path = question_path_for_protocol(gqa_root, protocol, verify=True)
    prefix = output_dir / f"gqa_{variant}_{protocol.protocol_id}"
    predictions_path = prefix.with_name(f"{prefix.name}_predictions.json")
    stdout_path = prefix.with_name(f"{prefix.name}_official_stdout.txt")
    predictions = _prediction_rows(rows)
    runtime_evidence = verify_gqa_runtime_contract(
        args,
        protocol,
        predictions,
    )
    require_complete_ids = protocol.mode in {"full_official_answers", "submission"} and (
        len(predictions) == protocol.expected_question_count
    )
    validate_prediction_question_ids(
        predictions,
        questions_path,
        require_complete=require_complete_ids,
    )
    write_official_predictions(predictions_path, predictions)
    completeness = "complete" if len(predictions) == protocol.expected_question_count else "subset"
    if protocol.protocol_id == TESTDEV_BALANCED_ACCURACY:
        report_label = (
            "gqa_testdev_balanced_accuracy"
            if completeness == "complete"
            else "gqa_testdev_balanced_subset_accuracy"
        )
    elif protocol.protocol_id == VAL_FULL_OFFICIAL_ANSWERS:
        report_label = "gqa_val_full_official_answers"
    else:
        report_label = "gqa_test_submission"

    common = {
        "gqa_protocol_id": protocol.protocol_id,
        "gqa_protocol_mode": protocol.mode,
        "gqa_prediction_normalization": GQA_PREDICTION_NORMALIZATION,
        "gqa_official_oracle_sha256": OFFICIAL_GQA_EVAL_SHA256,
        "gqa_official_eval_script": str(eval_script),
        "gqa_official_source_questions_path": str(questions_path),
        "gqa_official_predictions_path": str(predictions_path),
        "gqa_official_question_count": len(predictions),
        "gqa_official_expected_question_count": protocol.expected_question_count,
        "gqa_official_completeness": completeness,
        "gqa_report_label": report_label,
        **runtime_evidence,
    }

    if protocol.mode == "submission":
        status = (
            "ready_for_official_server"
            if len(predictions) == protocol.expected_question_count
            else "subset_not_submittable"
        )
        return {
            **common,
            "gqa_submission_status": status,
            "gqa_submission_requires_external_server": True,
            "gqa_submission_format": "json_array_questionId_prediction",
        }

    if protocol.mode == "answers_only":
        metrics = _run_answers_only_oracle(
            eval_script=eval_script,
            protocol=protocol,
            questions_path=questions_path,
            prediction_ids=[
                str(item["questionId"])
                for item in predictions
            ],
            predictions_path=predictions_path,
            stdout_path=stdout_path,
            output_prefix=prefix,
            gqa_root=gqa_root,
        )
        return {
            **metrics,
            **common,
            "gqa_official_stdout_path": str(stdout_path),
            "gqa_official_metric_scope": "accuracy_only",
            "official_gqa_consistency_status": "unavailable",
            "official_gqa_consistency_reason": "testdev_all_predictions_not_part_of_this_protocol",
            "official_gqa_validity_status": "unavailable",
            "official_gqa_validity_reason": "official_testdev_choices_not_available",
            "official_gqa_plausibility_status": "unavailable",
            "official_gqa_plausibility_reason": "official_testdev_choices_not_available",
            "official_gqa_grounding_status": "unavailable",
            "official_gqa_grounding_reason": "attention_artifact_not_produced",
            "official_gqa_distribution_status": "not_reported",
        }

    if len(predictions) != protocol.expected_question_count:
        raise ValueError(
            f"{protocol.protocol_id} requires predictions for all "
            f"{protocol.expected_question_count} questions; got {len(predictions)}."
        )
    metrics = _run_full_val_oracle(
        eval_script=eval_script,
        protocol=protocol,
        gqa_root=gqa_root,
        questions_path=questions_path,
        predictions_path=predictions_path,
        stdout_path=stdout_path,
    )
    return {
        **metrics,
        **common,
        "gqa_official_stdout_path": str(stdout_path),
        "gqa_official_metric_scope": "full_official_answers",
    }


def _prediction_rows(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    """
    Input generated benchmark rows.
    Output exact official GQA prediction records.
    Core logic validates unique non-empty IDs and applies only the named converter rule.
    Side effects: none.
    """
    predictions: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in rows:
        qid = str(row.get("question_id", "") or "").strip()
        if not qid:
            raise ValueError("GQA predictions require a non-empty question_id.")
        if qid in seen:
            raise ValueError(f"Duplicate GQA prediction question_id: {qid}")
        seen.add(qid)
        predictions.append(
            {
                "questionId": qid,
                "prediction": normalize_gqa_prediction(row.get("text", "")),
            }
        )
    return predictions


def verify_gqa_runtime_contract(
    args: Any,
    protocol: GQAProtocol,
    predictions: list[dict[str, str]],
) -> dict[str, Any]:
    """
    Input projected GQA identities, protocol, and official prediction rows.
    Output the verified scorer/split/sample-manifest evidence payload.
    Core logic proves the running wrapper and ordered sample set match Config.
    Side effects: reads and hashes the wrapper and JSONL sample manifest.
    """
    expected_entrypoint = str(
        getattr(args, "gqa_scorer_entrypoint", "") or ""
    ).strip()
    if expected_entrypoint != GQA_SCORER_ENTRYPOINT:
        raise ValueError(
            "GQA runtime scorer entrypoint drift: "
            f"expected={GQA_SCORER_ENTRYPOINT!r} actual={expected_entrypoint!r}."
        )
    expected_wrapper_sha256 = str(
        getattr(args, "gqa_scorer_implementation_sha256", "") or ""
    ).strip().lower()
    wrapper_path = Path(__file__).resolve()
    wrapper_stat = wrapper_path.stat()
    actual_wrapper_sha256 = _cached_sha256_file(
        str(wrapper_path),
        wrapper_stat.st_size,
        wrapper_stat.st_mtime_ns,
    )
    if expected_wrapper_sha256 != actual_wrapper_sha256:
        raise RuntimeError(
            "GQA runtime scorer SHA256 mismatch: "
            f"expected={expected_wrapper_sha256} actual={actual_wrapper_sha256} "
            f"path={wrapper_path}"
        )

    evidence_split = str(
        getattr(args, "gqa_evidence_split", "") or ""
    ).strip()
    if evidence_split != protocol.tier:
        raise ValueError(
            "GQA runtime evidence split drift: "
            f"protocol={protocol.protocol_id!r} expected={protocol.tier!r} "
            f"actual={evidence_split!r}."
        )
    expected_sample_count = int(
        getattr(args, "gqa_expected_sample_count", -1)
    )
    if expected_sample_count != len(predictions):
        raise ValueError(
            "GQA runtime sample count drift: "
            f"Config={expected_sample_count} predictions={len(predictions)}."
        )

    manifest_path = Path(
        str(getattr(args, "gqa_sample_manifest_path", "") or "")
    )
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Locked GQA sample manifest not found: {manifest_path}"
        )
    expected_manifest_size = int(
        getattr(args, "gqa_sample_manifest_size_bytes", -1)
    )
    manifest_stat = manifest_path.stat()
    if manifest_stat.st_size != expected_manifest_size:
        raise RuntimeError(
            "GQA runtime sample manifest size mismatch: "
            f"expected={expected_manifest_size} actual={manifest_stat.st_size} "
            f"path={manifest_path}"
        )
    expected_manifest_sha256 = str(
        getattr(args, "gqa_sample_manifest_sha256", "") or ""
    ).strip().lower()
    actual_manifest_sha256 = _cached_sha256_file(
        str(manifest_path.resolve()),
        manifest_stat.st_size,
        manifest_stat.st_mtime_ns,
    )
    if actual_manifest_sha256 != expected_manifest_sha256:
        raise RuntimeError(
            "GQA runtime sample manifest SHA256 mismatch: "
            f"expected={expected_manifest_sha256} "
            f"actual={actual_manifest_sha256} path={manifest_path}"
        )
    _verify_prediction_manifest_rows(
        manifest_path,
        predictions,
        expected_split=evidence_split,
    )
    return {
        "gqa_scorer_entrypoint": expected_entrypoint,
        "gqa_scorer_implementation_sha256": actual_wrapper_sha256,
        "gqa_evidence_split": evidence_split,
        "gqa_sample_manifest_logical_id": str(
            getattr(args, "gqa_sample_manifest_logical_id", "") or ""
        ),
        "gqa_sample_manifest_path": str(manifest_path.resolve()),
        "gqa_sample_manifest_sha256": actual_manifest_sha256,
        "gqa_sample_manifest_size_bytes": manifest_stat.st_size,
    }


def _verify_prediction_manifest_rows(
    manifest_path: Path,
    predictions: list[dict[str, str]],
    *,
    expected_split: str,
) -> None:
    """
    Input locked JSONL manifest, predictions, and protocol split.
    Output none after exact ordered sample identity validates.
    Side effects: reads the sample manifest.
    """
    seen: set[str] = set()
    count = 0
    with Path(manifest_path).open("r", encoding="utf-8") as handle:
        for count, line in enumerate(handle, start=1):
            row = json.loads(line)
            index = count - 1
            if index >= len(predictions):
                raise ValueError(
                    "GQA sample manifest contains more rows than predictions."
                )
            if row.get("benchmark") != "gqa":
                raise ValueError(
                    f"GQA sample manifest row {index} has invalid benchmark."
                )
            if int(row.get("ordinal", -1)) != index:
                raise ValueError(
                    f"GQA sample manifest ordinal drift at row {index}."
                )
            if str(row.get("split", "") or "") != expected_split:
                raise ValueError(
                    f"GQA sample manifest split drift at row {index}: "
                    f"expected={expected_split!r} actual={row.get('split')!r}"
                )
            sample_id = str(row.get("sample_id", "") or "").strip()
            if not sample_id or sample_id in seen:
                raise ValueError(
                    "GQA sample manifest contains an empty or duplicate "
                    f"sample_id at row {index}: {sample_id!r}"
                )
            seen.add(sample_id)
            prediction_id = str(predictions[index]["questionId"])
            if sample_id != prediction_id:
                raise ValueError(
                    "GQA prediction/sample-manifest order mismatch at "
                    f"index={index}: expected={sample_id!r} "
                    f"actual={prediction_id!r}"
                )
    if count != len(predictions):
        raise ValueError(
            "GQA sample manifest/prediction count mismatch: "
            f"manifest={count} predictions={len(predictions)}."
        )


def write_official_predictions(path: Path, predictions: list[dict[str, str]]) -> None:
    """
    Input output path and validated official prediction rows.
    Output none.
    Core logic streams a compact JSON array suitable for multi-million-question submissions.
    Side effects: writes the prediction artifact.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("[")
        for index, item in enumerate(predictions):
            if index:
                handle.write(",")
            handle.write(
                json.dumps(
                    item,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    sort_keys=True,
                )
            )
        handle.write("]\n")


def validate_prediction_question_ids(
    predictions: list[dict[str, str]],
    questions_path: Path,
    *,
    require_complete: bool,
) -> None:
    """
    Input official predictions, locked source questions, and completion policy.
    Output none.
    Core logic proves subset membership or exact ordered identity without loading
    the multi-million-question JSON object a second time.
    Side effects: streams and parses the official question file.
    """
    prediction_ids = [str(item["questionId"]) for item in predictions]
    if len(prediction_ids) != len(set(prediction_ids)):
        raise ValueError("GQA predictions contain duplicate questionId values.")

    if require_complete:
        source_count = 0
        for source_count, source_id in enumerate(iter_question_ids(questions_path), start=1):
            if source_count > len(prediction_ids):
                raise ValueError(
                    "GQA predictions are incomplete: official question source has extra IDs."
                )
            prediction_id = prediction_ids[source_count - 1]
            if source_id != prediction_id:
                raise ValueError(
                    "GQA prediction questionId order/source mismatch at "
                    f"index={source_count - 1}: expected={source_id!r} actual={prediction_id!r}"
                )
        if source_count != len(prediction_ids):
            raise ValueError(
                "GQA predictions contain IDs not present in the official question source: "
                f"source={source_count} predictions={len(prediction_ids)}"
            )
        return

    missing = set(prediction_ids)
    for source_id in iter_question_ids(questions_path):
        missing.discard(source_id)
        if not missing:
            return
    if missing:
        preview = sorted(missing)[:5]
        raise ValueError(
            f"GQA predictions contain questionId values outside the official source: {preview}"
        )


def iter_questions(path: Path):
    """
    Input an official top-level JSON object path.
    Output a streaming iterator over ``(questionId, question)`` pairs.
    Core logic uses the standard decoder on bounded chunks so subset scoring
    reads gold payloads only from the hash-locked official source.
    Side effects: reads the question file.
    """
    decoder = json.JSONDecoder()
    chunk_size = 4 * 1024 * 1024
    with Path(path).open("r", encoding="utf-8") as handle:
        buffer = ""
        position = 0
        eof = False

        def refill(*, retain_from: int) -> tuple[str, int, bool]:
            retained = buffer[retain_from:]
            chunk = handle.read(chunk_size)
            return retained + chunk, 0, not bool(chunk)

        buffer, position, eof = refill(retain_from=0)
        position = _skip_json_space(buffer, position)
        if position >= len(buffer) or buffer[position] != "{":
            raise ValueError(f"GQA question source is not a top-level JSON object: {path}")
        position += 1

        while True:
            while True:
                position = _skip_json_space(buffer, position)
                if position < len(buffer):
                    break
                if eof:
                    raise ValueError(f"Unexpected EOF in GQA question source: {path}")
                buffer, position, eof = refill(retain_from=position)

            if buffer[position] == "}":
                return
            key_start = position
            while True:
                try:
                    key, key_end = decoder.raw_decode(buffer, key_start)
                    break
                except json.JSONDecodeError:
                    if eof:
                        raise ValueError(f"Invalid GQA question JSON key near byte/char {key_start}.")
                    buffer, position, eof = refill(retain_from=key_start)
                    key_start = 0
            if not isinstance(key, str):
                raise ValueError("GQA question source contains a non-string questionId key.")

            position = _skip_json_space(buffer, key_end)
            while position >= len(buffer):
                if eof:
                    raise ValueError(f"Unexpected EOF after GQA questionId {key!r}.")
                buffer, position, eof = refill(retain_from=position)
            if buffer[position] != ":":
                raise ValueError(f"Missing ':' after GQA questionId {key!r}.")
            position += 1

            value_start = position
            while True:
                value_start = _skip_json_space(buffer, value_start)
                try:
                    value, value_end = decoder.raw_decode(buffer, value_start)
                    break
                except json.JSONDecodeError:
                    if eof:
                        raise ValueError(f"Invalid GQA question payload for {key!r}.")
                    buffer, position, eof = refill(retain_from=value_start)
                    value_start = 0
            yield key, value

            position = _skip_json_space(buffer, value_end)
            while position >= len(buffer):
                if eof:
                    raise ValueError(f"Unexpected EOF after GQA question {key!r}.")
                buffer, position, eof = refill(retain_from=position)
            if buffer[position] == ",":
                position += 1
                if position > chunk_size:
                    buffer, position, eof = refill(retain_from=position)
                continue
            if buffer[position] == "}":
                return
            raise ValueError(f"Invalid delimiter after GQA question {key!r}.")


def iter_question_ids(path: Path):
    """Input official question source; output questionId keys in source order."""
    for question_id, _question in iter_questions(path):
        yield question_id


def _skip_json_space(buffer: str, position: int) -> int:
    """Input JSON buffer/index. Output first non-whitespace index. Side effects: none."""
    while position < len(buffer) and buffer[position] in " \t\r\n":
        position += 1
    return position


def _run_answers_only_oracle(
    *,
    eval_script: Path,
    protocol: GQAProtocol,
    questions_path: Path,
    prediction_ids: list[str],
    predictions_path: Path,
    stdout_path: Path,
    output_prefix: Path,
    gqa_root: Path,
) -> dict[str, Any]:
    """
    Input testdev prediction IDs and locked oracle paths.
    Output answer-accuracy metrics emitted by official eval.py.
    Core logic extracts gold questions only from the verified official source
    and supplies inert support files for unavailable non-answer metrics.
    Side effects: writes support JSON files and launches the official evaluator.
    """
    requested = set(prediction_ids)
    source_questions: dict[str, dict[str, Any]] = {}
    for question_id, question in iter_questions(questions_path):
        if question_id not in requested:
            continue
        if not isinstance(question, dict):
            raise ValueError(
                f"Official GQA question {question_id!r} is not an object."
            )
        source_questions[question_id] = question
        if len(source_questions) == len(requested):
            break
    missing = [question_id for question_id in prediction_ids if question_id not in source_questions]
    if missing:
        raise ValueError(
            "GQA prediction IDs are missing from the locked official source: "
            f"{missing[:5]}"
        )

    questions: dict[str, dict[str, Any]] = {}
    choices: dict[str, dict[str, list[str]]] = {}
    for qid in prediction_ids:
        projected = dict(source_questions[qid])
        projected["entailed"] = []
        projected["groups"] = dict(projected.get("groups") or {})
        questions[qid] = projected
        choices[qid] = {"valid": [], "plausible": []}

    # Upstream eval.py always computes Distribution, even when this protocol
    # intentionally discards it. A valid tiny subset may contain no global
    # group and trigger its 0/0. The inert group touches only Distribution;
    # official Accuracy/Binary/Open and all accuracy breakdowns are unchanged.
    distribution_guard_applied = not any(
        question["groups"].get("global") is not None
        for question in questions.values()
    )
    if distribution_guard_applied:
        first_qid = prediction_ids[0]
        questions[first_qid]["groups"]["global"] = (
            "__dualkey_answers_only_distribution_support__"
        )

    question_subset_path = output_prefix.with_name(f"{output_prefix.name}_answers_only_questions.json")
    inert_choices_path = output_prefix.with_name(f"{output_prefix.name}_inert_choices.json")
    inert_scenes_path = output_prefix.with_name(f"{output_prefix.name}_inert_scenes.json")
    write_json(question_subset_path, questions)
    write_json(inert_choices_path, choices)
    write_json(inert_scenes_path, {})
    command = [
        sys.executable,
        str(eval_script),
        "--tier",
        protocol.tier,
        "--questions",
        str(question_subset_path.resolve()),
        "--choices",
        str(inert_choices_path.resolve()),
        "--scenes",
        str(inert_scenes_path.resolve()),
        "--predictions",
        str(predictions_path.resolve()),
    ]
    stdout = _run_official_eval(command, cwd=gqa_root)
    stdout_path.write_text(stdout, encoding="utf-8")
    parsed = parse_official_gqa_stdout(stdout)
    answer_metrics = {
        key: value
        for key, value in parsed.items()
        if key
        in {
            "official_gqa_accuracy",
            "official_gqa_binary",
            "official_gqa_open",
            "official_gqa_accuracy_per_structural_type",
            "official_gqa_accuracy_per_semantic_type",
            "official_gqa_accuracy_per_steps_number",
            "official_gqa_accuracy_per_words_number",
        }
    }
    _require_official_metrics(
        answer_metrics,
        _ANSWER_METRIC_KEYS,
        context="GQA answers-only oracle",
    )
    answer_metrics["gqa_answers_only_distribution_guard_applied"] = (
        distribution_guard_applied
    )
    return answer_metrics


def _run_full_val_oracle(
    *,
    eval_script: Path,
    protocol: GQAProtocol,
    gqa_root: Path,
    questions_path: Path,
    predictions_path: Path,
    stdout_path: Path,
) -> dict[str, Any]:
    """
    Input complete val predictions and locked official assets.
    Output every answer-based metric emitted by official eval.py.
    Core logic enables the complete answer-based suite and reports grounding
    unavailable because current typed protocols own no attention artifact.
    Side effects: hashes assets, launches eval.py, and writes captured stdout.
    """
    choices_path = verify_locked_file(
        gqa_root / protocol.choices_file,
        protocol.choices_sha256,
        role="choices",
    )
    scenes_path = verify_locked_file(
        gqa_root / protocol.scenes_file,
        protocol.scenes_sha256,
        role="scene graphs",
    )
    command = [
        sys.executable,
        str(eval_script),
        "--tier",
        protocol.tier,
        "--questions",
        str(questions_path),
        "--choices",
        str(choices_path),
        "--scenes",
        str(scenes_path),
        "--predictions",
        str(predictions_path.resolve()),
        "--consistency",
    ]

    stdout = _run_official_eval(command, cwd=gqa_root)
    stdout_path.write_text(stdout, encoding="utf-8")
    metrics = parse_official_gqa_stdout(stdout)
    _require_official_metrics(
        metrics,
        _FULL_VAL_METRIC_KEYS,
        context="GQA full-val oracle",
    )
    metrics.update(
        {
            "gqa_official_choices_path": str(choices_path),
            "gqa_official_scenes_path": str(scenes_path),
            "official_gqa_grounding_status": "unavailable",
            "official_gqa_grounding_reason": (
                "current_typed_protocol_has_no_attention_artifact"
            ),
        }
    )
    return metrics


def _require_official_metrics(
    metrics: dict[str, Any],
    required: set[str],
    *,
    context: str,
) -> None:
    """
    Input parsed upstream metrics and the protocol-required keys.
    Output none when every metric and non-empty grouped table is present.
    Core logic fails closed on parser/output drift instead of emitting a partial suite.
    Side effects: none.
    """
    missing = sorted(required - set(metrics))
    empty_groups = sorted(
        key
        for key in required
        if key in metrics and isinstance(metrics[key], dict) and not metrics[key]
    )
    if missing or empty_groups:
        raise RuntimeError(
            f"{context} emitted an incomplete official metric suite: "
            f"missing={missing} empty_group_tables={empty_groups}"
        )


def _run_official_eval(command: list[str], *, cwd: Path) -> str:
    """
    Input official evaluator command and working directory.
    Output combined stdout/stderr.
    Core logic fails with a bounded diagnostic while preserving upstream output.
    Side effects: launches a subprocess.
    """
    proc = subprocess.run(command, check=False, cwd=str(cwd), capture_output=True, text=True)
    output = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode != 0:
        raise RuntimeError(
            f"Official GQA evaluator failed with returncode={proc.returncode}. "
            f"Tail:\n{output[-4000:]}"
        )
    return output


def parse_official_gqa_stdout(stdout: str) -> dict[str, Any]:
    """
    Input unmodified official eval.py stdout.
    Output scalar and detailed metrics without recomputing any score.
    Core logic parses upstream percentages, distribution, and grouped accuracy tables.
    Side effects: none.
    """
    metrics: dict[str, Any] = {}
    detail_key = ""
    detail_headers = {
        "accuracy / structural type": "official_gqa_accuracy_per_structural_type",
        "accuracy / semantic type": "official_gqa_accuracy_per_semantic_type",
        "accuracy / steps number": "official_gqa_accuracy_per_steps_number",
        "accuracy / words number": "official_gqa_accuracy_per_words_number",
    }
    scalars = {
        "binary",
        "open",
        "accuracy",
        "consistency",
        "validity",
        "plausibility",
        "grounding",
        "distribution",
    }
    for line in str(stdout or "").splitlines():
        stripped = line.strip()
        header = stripped[:-1].strip().lower() if stripped.endswith(":") else ""
        if header in detail_headers:
            detail_key = detail_headers[header]
            metrics.setdefault(detail_key, {})
            continue

        scalar = re.match(
            r"^(Binary|Open|Accuracy|Consistency|Validity|Plausibility|Grounding|Distribution):"
            r"\s*([-+]?\d+(?:\.\d+)?)(%)?",
            stripped,
            flags=re.IGNORECASE,
        )
        if scalar:
            name = scalar.group(1).lower()
            if name not in scalars:
                continue
            value = float(scalar.group(2))
            if scalar.group(3) == "%":
                value /= 100.0
            metrics[f"official_gqa_{name}"] = value
            detail_key = ""
            continue

        if detail_key:
            detail = re.match(
                r"^(.+?):\s*([-+]?\d+(?:\.\d+)?)%\s*\((\d+)\s+questions\)$",
                stripped,
            )
            if detail:
                metrics[detail_key][detail.group(1).strip()] = {
                    "score": float(detail.group(2)) / 100.0,
                    "questions": int(detail.group(3)),
                }
    return metrics
