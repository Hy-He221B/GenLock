"""Shared filesystem and dependency helpers for backend asset inspection."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
from typing import Any


def package_version(distribution_name: str) -> str | None:
    """
    Input a Python distribution name.
    Output installed package version or None.
    Core logic centralizes metadata lookup for backend dependency reports.
    Side effects: reads package metadata only.
    """
    try:
        return importlib.metadata.version(distribution_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def read_json_if_exists(path: Path) -> dict[str, Any]:
    """
    Input small JSON path.
    Output object payload or empty dict.
    Core logic preserves existing asset-inspection behavior for missing/non-object JSON.
    Side effects: reads one file when present.
    """
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        payload = json.load(handle)
    return payload if isinstance(payload, dict) else {}


def dependency_report(packages: dict[str, str], initial: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    Input mapping from import name to distribution name.
    Output importability/version report.
    Core logic avoids importing heavy model modules while keeping versions visible.
    Side effects: probes import specs and package metadata.
    """
    report: dict[str, Any] = dict(initial or {})
    for import_name, distribution_name in packages.items():
        report[import_name] = {
            "importable": importlib.util.find_spec(import_name) is not None,
            "version": package_version(distribution_name),
        }
    return report


@dataclass(frozen=True)
class HFAssetSnapshot:
    """Loaded lightweight facts for one local HuggingFace-style checkpoint directory."""

    root: Path
    config: dict[str, Any]
    tokenizer_config: dict[str, Any]
    processor_config: dict[str, Any]
    manifest: dict[str, Any]
    files: list[Path]
    weight_files: list[str]

    def report(
        self,
        *,
        required: dict[str, bool],
        config_summary: dict[str, Any],
        dependencies: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Input backend-specific required checks, config summary, and dependencies.
        Output common JSON-safe asset report.
        Core logic keeps backend differences outside the shared filesystem summary.
        Side effects: stats files collected by the snapshot.
        """
        return {
            "model_path": str(self.root),
            "realpath": os.path.realpath(self.root) if self.root.exists() else str(self.root),
            "required": required,
            "required_files_ok": all(required.values()),
            "file_count": len(self.files),
            "total_bytes": sum(path.stat().st_size for path in self.files),
            "config": config_summary,
            "tokenizer": {
                "chat_template_present": bool(self.tokenizer_config.get("chat_template")),
                "model_max_length": self.tokenizer_config.get("model_max_length"),
            },
            "processor": {
                "keys": sorted(self.processor_config.keys()),
            },
            "manifest": self.manifest,
            "dependencies": dependencies,
            "sample_weight_files": sorted(self.weight_files)[:16],
        }


def inspect_hf_asset_dir(model_path: str) -> HFAssetSnapshot:
    """
    Input local checkpoint directory.
    Output lightweight HF asset snapshot.
    Core logic reads small metadata JSON files and lists local checkpoint files.
    Side effects: walks the checkpoint directory when it exists.
    """
    root = Path(model_path)
    files = [path for path in root.rglob("*") if path.is_file()] if root.is_dir() else []
    weight_files = [
        path.name
        for path in files
        if path.suffix in {".safetensors", ".bin"} or path.name.endswith(".safetensors.index.json")
    ]
    processor_config = read_json_if_exists(root / "preprocessor_config.json") or read_json_if_exists(
        root / "processor_config.json"
    )
    return HFAssetSnapshot(
        root=root,
        config=read_json_if_exists(root / "config.json"),
        tokenizer_config=read_json_if_exists(root / "tokenizer_config.json"),
        processor_config=processor_config,
        manifest=read_json_if_exists(root / "asset_manifest.json"),
        files=files,
        weight_files=weight_files,
    )
