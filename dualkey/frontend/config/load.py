"""Strict document loading and one-level composition for PR-03 typed config."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml
from yaml.constructor import ConstructorError
from yaml.events import AliasEvent
from yaml.nodes import MappingNode

from .errors import DualKeyConfigError, ErrorCode


PROJECT_ROOT = Path(__file__).resolve().parents[3]
YAML_SUFFIXES = {".yaml", ".yml"}
JSON_SUFFIXES = {".json"}


@dataclass(frozen=True)
class LoadedDocument:
    """Raw loaded document plus normalized source identity."""

    path: Path
    source_ref: str
    data: dict[str, Any]


@dataclass(frozen=True)
class CompositionResult:
    """Composed one-level system spec plus leaf/base source metadata."""

    data: dict[str, Any]
    leaf: LoadedDocument
    base: LoadedDocument | None
    overridden_paths: tuple[str, ...]


def _repo_relative(path: Path) -> str:
    """Input path; output repo-relative POSIX path when possible; no side effects."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


class StrictYamlLoader(yaml.SafeLoader):
    """YAML loader that rejects duplicate keys, anchors, aliases, and merge keys."""

    def compose_node(self, parent: Any, index: Any) -> Any:
        """Input YAML parser state; output node; side effect is PyYAML parsing."""
        if self.check_event(AliasEvent):
            event = self.peek_event()
            raise ConstructorError(None, None, f"YAML aliases are not allowed: *{event.anchor}", event.start_mark)
        event = self.peek_event()
        if getattr(event, "anchor", None) is not None:
            raise ConstructorError(None, None, f"YAML anchors are not allowed: &{event.anchor}", event.start_mark)
        return super().compose_node(parent, index)

    def construct_mapping(self, node: MappingNode, deep: bool = False) -> dict[Any, Any]:
        """Input mapping node; output dict; rejects duplicate and merge keys."""
        if not isinstance(node, MappingNode):
            raise ConstructorError(None, None, f"expected a mapping node, found {node.id}", node.start_mark)
        mapping: dict[Any, Any] = {}
        for key_node, value_node in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge" or key_node.value == "<<":
                raise ConstructorError(None, None, "YAML merge keys are not allowed", key_node.start_mark)
            key = self.construct_object(key_node, deep=deep)
            if key in mapping:
                raise ConstructorError(None, None, f"duplicate YAML key: {key}", key_node.start_mark)
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


def _loads_json(text: str, source_ref: str) -> dict[str, Any]:
    """Input JSON text; output dict with duplicate keys rejected; no side effects."""
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise DualKeyConfigError(ErrorCode.DUPLICATE_KEY, f"duplicate JSON key: {key}", path=(key,))
            result[key] = value
        return result

    try:
        data = json.loads(text, object_pairs_hook=reject_duplicates)
    except DualKeyConfigError:
        raise
    except json.JSONDecodeError as exc:
        raise DualKeyConfigError(
            ErrorCode.INVALID_SCHEMA,
            exc.msg,
            path=(source_ref,),
            details={"line": exc.lineno, "column": exc.colno},
        ) from exc
    if not isinstance(data, dict):
        raise DualKeyConfigError(ErrorCode.INVALID_SCHEMA, "top-level JSON document must be a mapping", path=(source_ref,))
    return data


def _loads_yaml(text: str, source_ref: str) -> dict[str, Any]:
    """Input YAML text; output dict with duplicate/merge/anchor syntax rejected; no side effects."""
    try:
        data = yaml.load(text, Loader=StrictYamlLoader)
    except DualKeyConfigError:
        raise
    except ConstructorError as exc:
        code = ErrorCode.DUPLICATE_KEY if str(exc.problem or "").startswith("duplicate YAML key") else ErrorCode.INVALID_SCHEMA
        raise DualKeyConfigError(
            code,
            str(exc.problem or exc),
            path=(source_ref,),
        ) from exc
    except yaml.YAMLError as exc:
        raise DualKeyConfigError(ErrorCode.INVALID_SCHEMA, str(exc), path=(source_ref,)) from exc
    if not isinstance(data, dict):
        raise DualKeyConfigError(ErrorCode.INVALID_SCHEMA, "top-level YAML document must be a mapping", path=(source_ref,))
    return data


def load_document(path: str | Path) -> LoadedDocument:
    """
    Input: JSON/YAML document path.
    Output: raw mapping plus normalized source metadata.
    Core logic rejects duplicate keys and unsupported YAML features.
    Side effects: reads one file.
    """
    doc_path = Path(path)
    source_ref = _repo_relative(doc_path)
    text = doc_path.read_text(encoding="utf-8")
    suffix = doc_path.suffix.lower()
    if suffix in JSON_SUFFIXES:
        data = _loads_json(text, source_ref)
    elif suffix in YAML_SUFFIXES:
        data = _loads_yaml(text, source_ref)
    else:
        raise DualKeyConfigError(
            ErrorCode.INVALID_REFERENCE,
            f"unsupported document suffix: {suffix}",
            path=(source_ref,),
        )
    return LoadedDocument(path=doc_path, source_ref=source_ref, data=data)


def _schema_major(value: object) -> str:
    """Input schema version value; output major version string; no side effects."""
    if not isinstance(value, str) or not value:
        raise DualKeyConfigError(ErrorCode.INVALID_SCHEMA, "schema_version must be a non-empty string")
    return value.split(".", 1)[0]


def _backend_kind(data: Mapping[str, Any]) -> str | None:
    """Input raw system spec; output backend discriminator when present; no side effects."""
    backend = data.get("backend")
    if isinstance(backend, Mapping):
        kind = backend.get("kind")
        if isinstance(kind, str):
            return kind
    return None


def _collect_override_paths(base: Mapping[str, Any], leaf: Mapping[str, Any], prefix: tuple[str, ...] = ()) -> list[str]:
    """Input base and leaf mappings; output overridden leaf paths; no side effects."""
    paths: list[str] = []
    for key, leaf_value in leaf.items():
        if key == "extends" or key not in base:
            continue
        next_prefix = prefix + (str(key),)
        base_value = base[key]
        if isinstance(base_value, Mapping) and isinstance(leaf_value, Mapping):
            paths.extend(_collect_override_paths(base_value, leaf_value, next_prefix))
        elif base_value != leaf_value:
            paths.append(".".join(next_prefix))
    return paths


def _merge_mappings(base: Mapping[str, Any], leaf: Mapping[str, Any]) -> dict[str, Any]:
    """Input base and leaf mappings; output recursively merged copy; no side effects."""
    result = copy.deepcopy(dict(base))
    for key, value in leaf.items():
        if isinstance(result.get(key), Mapping) and isinstance(value, Mapping):
            result[key] = _merge_mappings(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def compose_system_spec(path: str | Path) -> CompositionResult:
    """
    Input: typed system spec path.
    Output: one-level composed system spec and source metadata.
    Core logic allows only leaf->base inheritance with same schema major and
    stable backend discriminator; lists replace rather than append.
    Side effects: reads the leaf and optional base file.
    """
    leaf = load_document(path)
    extends = leaf.data.get("extends")
    if extends is None:
        return CompositionResult(data=copy.deepcopy(leaf.data), leaf=leaf, base=None, overridden_paths=())
    if not isinstance(extends, str) or not extends.strip():
        raise DualKeyConfigError(ErrorCode.INVALID_INHERITANCE, "extends must be a non-empty string", path=("extends",))

    base_path = leaf.path.parent / extends
    base = load_document(base_path)
    if "extends" in base.data:
        raise DualKeyConfigError(
            ErrorCode.INVALID_INHERITANCE,
            "maximum inheritance depth is one",
            path=("extends",),
        )
    if _schema_major(base.data.get("schema_version")) != _schema_major(leaf.data.get("schema_version")):
        raise DualKeyConfigError(
            ErrorCode.INVALID_INHERITANCE,
            "base and leaf schema major versions must match",
            path=("schema_version",),
        )
    base_backend = _backend_kind(base.data)
    leaf_backend = _backend_kind(leaf.data)
    if base_backend is not None and leaf_backend is not None and base_backend != leaf_backend:
        raise DualKeyConfigError(
            ErrorCode.INVALID_INHERITANCE,
            "backend discriminator cannot change across inheritance",
            path=("backend", "kind"),
            details={"base": base_backend, "leaf": leaf_backend},
        )
    overridden = tuple(sorted(_collect_override_paths(base.data, leaf.data)))
    return CompositionResult(
        data=_merge_mappings(base.data, leaf.data),
        leaf=leaf,
        base=base,
        overridden_paths=overridden,
    )
