"""Benchmark PGD-cache preflight, generation, and manifest resolution."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from dualkey.backend.contracts.benchmark_variants import resolve_benchmark_variants, variant_uses_pgd_image
from dualkey.backend.contracts.runtime_projection import RuntimeConsumerView
from dualkey.backend.eval.benchmarks.records import BenchmarkRecord


class BenchmarkPGDResolver:
    """Run-local, explicit manifest resolver for benchmark PGD cache files."""

    def __init__(self, args: Any) -> None:
        """
        Input immutable benchmark args.
        Output a resolver bound to one cache root and objective.
        Core logic owns manifest memoization outside Config/runtime args.
        Side effects: none until ``resolve`` reads a manifest.
        """
        self._args = args
        self._manifest_cache: dict[str, dict[str, Path]] = {}
        self._qwen_resolution_guard = None

    def resolve(self, record: BenchmarkRecord) -> Path:
        """
        Input one benchmark record.
        Output its exact PGD cache file.
        Core logic memoizes immutable manifest lookups for this benchmark run.
        Side effects: reads a manifest on the first lookup for each directory.
        """
        raw_root = str(self._args.pgd_cache).strip()
        if not raw_root:
            raise FileNotFoundError(
                "--pgd_cache is required for benchmark stripped variants"
            )
        expected_objective = _expected_benchmark_pgd_objective(self._args)
        cache_dir = _resolve_benchmark_pgd_cache_dir(
            Path(raw_root),
            record.benchmark,
        )
        cache_key = f"{cache_dir.resolve()}::{expected_objective}"
        if cache_key not in self._manifest_cache:
            self._manifest_cache[cache_key] = _load_pgd_manifest(
                cache_dir,
                expected_objective=expected_objective,
                reject_duplicate_qids=self._qwen_resolution_guard is not None,
            )
        lookup = self._manifest_cache[cache_key]
        candidates = [
            f"qid::{record.benchmark}::{record.question_id}",
            f"image::{_manifest_image_key(record.image_path)}",
            f"image_name::{Path(record.image_path).name}",
        ]
        for key in candidates:
            path = lookup.get(key)
            if path is not None:
                if not path.is_file():
                    raise FileNotFoundError(
                        "PGD benchmark cache file from manifest does not exist: "
                        f"{path}"
                    )
                if self._qwen_resolution_guard is not None:
                    self._qwen_resolution_guard.verify(path)
                return path
        raise FileNotFoundError(
            f"Missing PGD cache manifest entry for benchmark={record.benchmark} "
            f"question_id={record.question_id} image={record.image_path}"
        )


pass
pass


def _absolute_path(path: str | Path) -> Path:
    """Input path; output lexical absolute path without resolving symlinks."""
    return Path(os.path.abspath(Path(path).expanduser()))


def _require_sha256(value: object, *, label: str) -> str:
    """Input digest-like value; output canonical lowercase SHA-256 or fail."""
    digest = str(value or "").strip()
    if len(digest) != 64 or digest != digest.lower():
        raise ValueError(f"{label} must be a lowercase SHA-256")
    try:
        int(digest, 16)
    except ValueError as exc:
        raise ValueError(f"{label} must be a lowercase SHA-256") from exc
    return digest


def _require_size_bytes(value: object, *, label: str) -> int:
    """Input size-like value; output a non-negative strict integer or fail."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _sha256_file(path: Path) -> tuple[str, int]:
    """Input regular file; output stable SHA-256/size; reads the file once."""
    before = path.stat()
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            size += len(chunk)
            digest.update(chunk)
    after = path.stat()
    before_identity = (before.st_size, before.st_mtime_ns, before.st_ino)
    after_identity = (after.st_size, after.st_mtime_ns, after.st_ino)
    if before_identity != after_identity or size != after.st_size:
        raise RuntimeError(f"cache identity changed while hashing: {path}")
    return digest.hexdigest(), size


def _declared_root(path: str | Path, *, role: str) -> tuple[Path, Path]:
    """
    Input declared cache root and role.
    Output lexical and real roots.
    Core logic rejects roots reached through any symlink ancestor.
    Side effects: reads filesystem metadata.
    """
    lexical = _absolute_path(path)
    try:
        real = lexical.resolve(strict=True)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Qwen benchmark cache root for {role!r} does not exist: {lexical}"
        ) from exc
    if not real.is_dir():
        raise NotADirectoryError(
            f"Qwen benchmark cache root for {role!r} is not a directory: {lexical}"
        )
    if os.path.normcase(str(lexical)) != os.path.normcase(str(real)):
        raise RuntimeError(
            f"Qwen benchmark cache root for {role!r} traverses a symlink: {lexical}"
        )
    return lexical, real


def _owned_regular_file(
    root_lexical: Path,
    root_real: Path,
    relative_path: Path,
    *,
    owner_role: str,
) -> tuple[Path, Path]:
    """
    Input declared root and safe relative path.
    Output lexical and real regular-file paths.
    Core logic rejects every symlink component and root escape.
    Side effects: reads filesystem metadata.
    """
    lexical = root_lexical / relative_path
    current = root_lexical
    for part in relative_path.parts:
        current = current / part
        if current.is_symlink():
            raise RuntimeError(
                "Qwen benchmark cache resolution lock forbids symlinks: "
                f"owner_role={owner_role!r} path={current}"
            )
    try:
        real = lexical.resolve(strict=True)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            "Qwen benchmark cache resolution-lock file does not exist: "
            f"owner_role={owner_role!r} path={lexical}"
        ) from exc
    try:
        real.relative_to(root_real)
    except ValueError as exc:
        raise RuntimeError(
            "Qwen benchmark cache resolution-lock file escapes its owner root: "
            f"owner_role={owner_role!r} path={lexical}"
        ) from exc
    if not real.is_file():
        raise FileNotFoundError(
            "Qwen benchmark cache resolution-lock entry is not a regular file: "
            f"owner_role={owner_role!r} path={lexical}"
        )
    return lexical, real


def _safe_lock_relative_path(value: object, *, line: int) -> Path:
    """Input lock relative_path; output canonical relative Path or fail."""
    text = str(value or "").strip()
    candidate = Path(text)
    if (
        not text
        or "\\" in text
        or candidate.is_absolute()
        or any(part in {"", ".", ".."} for part in candidate.parts)
        or candidate.as_posix() != text
    ):
        raise ValueError(
            "Qwen benchmark cache resolution-lock relative_path must be a "
            f"canonical POSIX relative path: entry={line} value={text!r}"
        )
    return candidate


pass


def bind_benchmark_pgd_resolver(args: Any) -> RuntimeConsumerView:
    """
    Input immutable benchmark args.
    Output a read-only view carrying one explicit run-local PGD resolver.
    Core logic keeps IO memoization out of Config-owned and derived args fields.
    Side effects: none.
    """
    return RuntimeConsumerView(
        args,
        {"benchmark_pgd_resolver": BenchmarkPGDResolver(args)},
    )


def _preflight_benchmark_pgd_cache(args, records_by_benchmark: dict[str, list[BenchmarkRecord]]) -> dict[str, Any]:
    """
    Input runnable benchmark records grouped by benchmark name.
    Output compact PGD cache readiness report.
    Core logic resolves every stripped-variant cache entry before model load so
    missing manifest rows or files fail closed under the canonical
    ``require_existing`` policy.
    Side effects: reads benchmark PGD manifests through the run-local resolver.
    """
    # 函数作用：在模型加载前确认 stripped variant 所需 PGD cache 可用；前置调用：benchmark suite 主流程；后续调用：cache manifest 解析或补生成。
    variants = resolve_benchmark_variants(args)
    needs_pgd = any(variant_uses_pgd_image(variant) for variant in variants)
    if not needs_pgd:
        return {}
    policy = str(
        getattr(args, "pgd_cache_policy", "require_existing")
        or "require_existing"
    ).lower()
    if policy != "require_existing":
        raise ValueError(
            "canonical benchmark evaluation only supports "
            "pgd_cache_policy='require_existing'"
        )
    return _preflight_benchmark_pgd_cache_once(args, records_by_benchmark)


def _preflight_benchmark_pgd_cache_once(args, records_by_benchmark: dict[str, list[BenchmarkRecord]]) -> dict[str, Any]:
    """Input records grouped by benchmark. Output PGD readiness report; side effect reads manifests once."""
    # 函数作用：单次遍历所有 benchmark record 并解析对应 PGD cache；前置调用：_preflight_benchmark_pgd_cache；后续调用：返回 readiness 报告。
    reports: dict[str, Any] = {}
    for name, records in records_by_benchmark.items():
        resolved_paths = set()
        for record in records:
            resolved_paths.add(str(_resolve_benchmark_pgd_cache_file(args, record)))
        reports[name] = {
            "status": "ready",
            "samples": len(records),
            "cache_files": len(resolved_paths),
            "cache_dir": str(Path(str(getattr(args, "pgd_cache", "") or "")) / _benchmark_pgd_cache_subdir(name)),
        }
    return reports


def _benchmark_pgd_cache_subdir(benchmark: str) -> str:
    """Input benchmark name. Output canonical PGD cache subdirectory name."""
    # 函数作用：把 benchmark 名称映射为规范 PGD cache 子目录；前置调用：PGD 预检和解析；后续调用：定位 manifest.jsonl。
    mapping = {
        "coco_caption": "pgd_cache_coco",
        "vqav2": "pgd_cache_vqav2",
        "gqa": "pgd_cache_gqa",
        "pope": "pgd_cache_pope",
        "llava_bench": "pgd_cache_llava_bench",
    }
    return mapping.get(benchmark, f"pgd_cache_{benchmark}")


def _resolve_benchmark_pgd_cache_dir(root: Path, benchmark: str) -> Path:
    """Input cache root and benchmark; output the required manifest directory."""
    cache_dir = root / _benchmark_pgd_cache_subdir(benchmark)
    if not cache_dir.is_dir() and root.name == "cache":
        parent_cache_dir = root.parent / _benchmark_pgd_cache_subdir(benchmark)
        if parent_cache_dir.is_dir():
            cache_dir = parent_cache_dir
    if not cache_dir.is_dir():
        raise FileNotFoundError(
            f"PGD benchmark cache directory not found: {cache_dir}"
        )
    return cache_dir


def _manifest_image_key(path_value: str) -> str:
    """Input image path string. Output normalized manifest key."""
    # 函数作用：规范化 manifest 中的 image_path key；前置调用：manifest 加载和记录匹配；后续调用：跨平台路径匹配。
    return str(path_value or "").replace("\\", "/")


def _expected_benchmark_pgd_objective(args) -> str:
    """Input eval args. Output expected PGD objective string for benchmark manifests."""
    # 函数作用：按 backend 解析 benchmark PGD manifest 应匹配的 objective；前置调用：_resolve_benchmark_pgd_cache_file；后续调用：_load_pgd_manifest 校验。
    backend = str(args.model_backend).strip().lower()
    if backend == "llava":
        return "feature_l2"
    objective = str(args.backend_pgd_objective).strip().lower()
    if not objective:
        raise ValueError(
            f"{backend} benchmark PGD objective is empty in RuntimeProjection"
        )
    return objective


def _load_pgd_manifest(
    cache_dir: Path,
    expected_objective: str = "",
    *,
    reject_duplicate_qids: bool = False,
) -> dict[str, Path]:
    """
    Input one PGD cache directory and optional expected objective.
    Output lookup mapping for question/image keys to cache files.
    Core logic requires manifest.jsonl so benchmark eval does not guess cache
    filenames; each row may match by benchmark+question_id or image_path, and
    objective mismatches fail closed.
    Side effects: reads manifest.jsonl.
    """
    # 函数作用：加载并校验 benchmark PGD cache 的 manifest 索引；前置调用：_resolve_benchmark_pgd_cache_file；后续调用：按 question_id 或 image_path 定位 .pt。
    manifest_path = cache_dir / "manifest.jsonl"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"PGD benchmark cache manifest not found: {manifest_path}")
    lookup: dict[str, Path] = {}
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid PGD manifest JSON at {manifest_path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"PGD manifest row must be an object at {manifest_path}:{line_number}")
            cache_file = str(row.get("cache_file", "") or "").strip()
            if not cache_file:
                raise ValueError(f"PGD manifest row missing cache_file at {manifest_path}:{line_number}")
            objective = str(row.get("objective", "") or "").strip().lower()
            expected = str(expected_objective or "").strip().lower()
            if expected and objective != expected:
                raise ValueError(
                    f"PGD manifest objective mismatch at {manifest_path}:{line_number}: "
                    f"{objective!r} != {expected!r}"
                )
            cache_path = Path(cache_file)
            if not cache_path.is_absolute():
                cache_path = cache_dir / cache_path
            benchmark = str(row.get("benchmark", "") or "").strip()
            question_id = str(row.get("question_id", "") or "").strip()
            image_path = _manifest_image_key(str(row.get("image_path", "") or "").strip())
            if benchmark and question_id:
                qid_key = f"qid::{benchmark}::{question_id}"
                if reject_duplicate_qids and qid_key in lookup:
                    raise ValueError(
                        "Duplicate PGD manifest question_id is forbidden by the "
                        "Qwen resolution lock: "
                        f"benchmark={benchmark!r} question_id={question_id!r} "
                        f"path={manifest_path}:{line_number}"
                    )
                lookup[qid_key] = cache_path
            if image_path:
                lookup[f"image::{image_path}"] = cache_path
                lookup[f"image_name::{Path(image_path).name}"] = cache_path
    return lookup


def _resolve_benchmark_pgd_cache_file(args, record: BenchmarkRecord) -> Path:
    """
    Input eval args and benchmark record.
    Output cache file path for stripped/stripped_base variants.
    Core logic delegates to one explicit run-local resolver and fails closed
    when the cache entry is missing.
    Side effects: may read a manifest through the resolver.
    """
    # 函数作用：为单条 benchmark record 解析唯一 PGD cache 文件；前置调用：generator 和预检；后续调用：torch.load 或后端 feature cache loader。
    raw_root = str(args.pgd_cache).strip()
    if not raw_root:
        raise FileNotFoundError("--pgd_cache is required for benchmark stripped variants")
    resolver = getattr(args, "benchmark_pgd_resolver", None)
    if resolver is None:
        resolver = BenchmarkPGDResolver(args)
    if not isinstance(resolver, BenchmarkPGDResolver):
        raise TypeError("benchmark_pgd_resolver must be BenchmarkPGDResolver")
    return resolver.resolve(record)
