"""Stable record/image lookup keys shared by preference-data readers."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def normalize_record_image_key(value: Any) -> str:
    """Input an image path; output its slash-normalized lookup key; no side effects."""
    return str(value or "").strip().replace("\\", "/")


def record_lookup_keys(record_id: str, image_path: str) -> list[str]:
    """
    Input a record id and image path.
    Output ordered lookup keys from strict id/path pairs to image-only fallbacks.
    Core logic preserves cross-platform filename matching.
    Side effects: none.
    """
    record_id = str(record_id or "").strip()
    image_key = normalize_record_image_key(image_path)
    image_name = Path(image_key).name if image_key else ""
    keys: list[str] = []
    if record_id and image_key:
        keys.append(f"id_image::{record_id}::{image_key}")
    if record_id and image_name:
        keys.append(f"id_image_name::{record_id}::{image_name}")
    if record_id:
        keys.append(f"id::{record_id}")
    if image_key:
        keys.append(f"image::{image_key}")
    if image_name:
        keys.append(f"image_name::{image_name}")
    return keys
