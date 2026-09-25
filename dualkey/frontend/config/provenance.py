"""Minimal deterministic provenance construction for PR-03."""

from __future__ import annotations

from typing import Any

from .schemas.common import SourceKind
from .schemas.provenance import FieldProvenance, ProvenanceDocument
from .serialize import canonical_sha256, to_plain


def _digest(value: Any) -> str:
    """Input value; output SHA-256 over canonical JSON; no side effects."""
    return canonical_sha256(value)


def _walk(value: Any, prefix: tuple[str, ...] = ()) -> list[tuple[str, Any]]:
    """Input nested value; output leaf paths and values; no side effects."""
    plain = to_plain(value)
    if isinstance(plain, dict):
        items: list[tuple[str, Any]] = []
        for key in sorted(plain):
            items.extend(_walk(plain[key], prefix + (str(key),)))
        return items
    if isinstance(plain, list):
        items = []
        for index, item in enumerate(plain):
            items.extend(_walk(item, prefix + (str(index),)))
        return items
    return [(".".join(prefix), plain)]


def build_provenance_document(
    *,
    resolution_kind: str,
    resolved: Any,
    source_refs: dict[str, tuple[SourceKind, str]],
) -> ProvenanceDocument:
    """Input resolved model and top-level source refs; output deterministic provenance document."""
    entries: list[FieldProvenance] = []
    for path, value in _walk(resolved):
        root = path.split(".", 1)[0]
        source_kind, source_ref = source_refs.get(root, (SourceKind.RESOLVER_INFERENCE, "resolver"))
        entries.append(
            FieldProvenance(
                path=path,
                final_value_digest=_digest(value),
                source_kind=source_kind,
                source_ref=source_ref,
                source_path=source_ref if source_kind != SourceKind.RESOLVER_INFERENCE else None,
            )
        )
    return ProvenanceDocument(
        resolution_kind=resolution_kind,
        entries=tuple(sorted(entries, key=lambda entry: entry.path)),
    )
