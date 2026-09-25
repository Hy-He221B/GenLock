"""Resolve machine-local asset paths kept outside immutable content locks."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any


RUNTIME_BINDINGS_SUFFIX = ".runtime.json"


def resolve_runtime_bindings_path(
    asset_lock_path: str | Path,
    explicit_path: str | Path | None = None,
) -> str:
    """
    Input an asset-lock path plus an optional explicit binding path.
    Output the explicit path or the adjacent ``.runtime.json`` sidecar.
    Core logic keeps machine paths outside immutable asset identities.
    Side effects: checks whether the adjacent sidecar exists.
    """
    explicit = str(explicit_path or "").strip()
    if explicit:
        return explicit

    lock_path = Path(asset_lock_path)
    name = lock_path.name
    for suffix in (".lock.yaml", ".lock.yml", ".lock.json"):
        if name.endswith(suffix):
            companion = lock_path.with_name(f"{name[:-len(suffix)]}{RUNTIME_BINDINGS_SUFFIX}")
            break
    else:
        companion = lock_path.with_suffix(RUNTIME_BINDINGS_SUFFIX)
    if companion.is_file():
        return str(companion)
    raise FileNotFoundError(
        f"runtime binding sidecar is required beside asset lock: {companion}"
    )


def load_runtime_binding_roles(path: str | Path) -> dict[str, dict[str, Any]]:
    """
    Input a runtime-binding JSON path; output its role metadata mapping.
    Core logic validates the small sidecar envelope without interpreting assets.
    Side effects: reads one JSON file.
    """
    binding_path = Path(path)
    payload = json.loads(binding_path.read_text(encoding="utf-8"))
    roles = payload.get("roles")
    if not isinstance(roles, dict):
        raise ValueError(f"runtime binding is missing roles mapping: {binding_path}")
    return {
        str(role): dict(value)
        for role, value in roles.items()
        if isinstance(value, Mapping)
    }


def require_role_source_path(
    roles: Mapping[str, Mapping[str, Any]],
    role: str,
) -> str:
    """Input runtime roles/name; output its non-empty machine path; no side effects."""
    value = str(roles.get(role, {}).get("source_path", "") or "").strip()
    if not value:
        raise ValueError(f"runtime binding role {role!r} is missing source_path")
    return value


def resolve_pgd_cache_path(
    roles: Mapping[str, Mapping[str, Any]],
    *,
    benchmark: bool = False,
) -> str:
    """
    Input runtime roles and evaluation purpose; output its explicit consumer path.
    Core logic requires the sidecar to own the OneVision attack ``cache/``
    versus benchmark-root distinction instead of reconstructing a path.
    Side effects: none.
    """
    role = roles.get("pgd_cache_root", {})
    consumer_paths = role.get("consumer_paths")
    if not isinstance(consumer_paths, Mapping):
        raise ValueError(
            "runtime binding role 'pgd_cache_root' requires consumer_paths"
        )
    key = "benchmark" if benchmark else "attack"
    value = str(consumer_paths.get(key, "") or "").strip()
    if not value:
        raise ValueError(
            f"runtime binding pgd_cache_root.consumer_paths.{key} is required"
        )
    return value
