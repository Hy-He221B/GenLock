"""Generate reusable MiniGPT-v2 feature-target PGD cache files."""

# 模块作用：离线生成 MiniGPT-v2 feature-target PGD cache 与可审计 manifest。

from __future__ import annotations

import json
from pathlib import Path
from time import strftime
from types import SimpleNamespace
from typing import Any

import torch

from dualkey.backend.controlled_conditions.common.cache_keys import safe_feature_pgd_cache_key
from dualkey.backend.controlled_conditions.common.visual_keys import key_vector_hash

from dualkey.backend.controlled_conditions.by_model.minigpt.feature_pgd import (
    MINIGPT_FEATURE_PGD_FORMAT,
    MiniGPTFeaturePGDConfig,
    generate_minigpt_feature_target_pgd,
    load_minigpt_feature_pgd_cache,
    load_minigpt_key_vector,
    save_minigpt_feature_pgd_cache,
)
from dualkey.backend.data_pipeline.common.canonical_records import canonical_records_from_args
from dualkey.backend.models.by_model.minigpt.runtime import build_minigpt_dual_key_runtime, preprocess_minigpt_image


def _resolve_output_dir(raw_output_dir: str) -> Path:
    """Input optional output dir. Output timestamped MiniGPT cache run dir."""
    # 函数作用：解析 MiniGPT PGD cache 输出目录；前置调用：run；后续调用：创建 cache 子目录和 manifest。
    if str(raw_output_dir or "").strip():
        return Path(raw_output_dir)
    return Path("artifacts/pgd/minigpt/generated") / f"{strftime('%Y%m%d_%H%M%S')}_MiniGPT_pgd_cache"


def _apply_record_shard(records: list[dict], args) -> tuple[list[dict], dict]:
    """
    Input full canonical records and shard args.
    Output sharded records plus manifest metadata.
    Core logic supports multi-GPU offline cache generation without adding
    training-time arguments; defaults keep current one-process behavior.
    Side effects: none.
    """
    # 函数作用：按 shard_count/shard_index 切分 canonical records；前置调用：run；后续调用：多进程或多 GPU 离线生成分片。
    shard_count = max(1, int(getattr(args, "shard_count", 1) or 1))
    shard_index = int(getattr(args, "shard_index", 0) or 0)
    if shard_index < 0 or shard_index >= shard_count:
        raise ValueError(f"shard_index={shard_index} must be in [0, {shard_count})")
    indexed = [(idx, record) for idx, record in enumerate(records) if idx % shard_count == shard_index]
    return [record for _, record in indexed], {
        "shard_count": shard_count,
        "shard_index": shard_index,
        "source_records": len(records),
        "source_indices": [idx for idx, _ in indexed],
    }


def _load_explicit_records(path: str) -> list[dict]:
    """Load an exact, ordered MiniGPT cache record manifest produced by the deterministic planner."""
    records = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        required = ("id", "image_path")
        missing = [name for name in required if not str(row.get(name, "")).strip()]
        if missing:
            raise ValueError(f"Invalid explicit cache record {path}:{line_number}; missing={missing}")
        records.append(row)
    if not records:
        raise ValueError(f"Explicit cache record manifest is empty: {path}")
    return records


def _as_minigpt_backend_args(args: Any) -> SimpleNamespace:
    """
    Input MiniGPT PGD generator args.
    Output args object accepted by the repo-local MiniGPT runtime builder.
    Core logic replaces the old standalone MiniGPT baseline helper.
    Side effects: none.
    """
    # 函数作用：把显式 PGD 生成参数转换为 MiniGPT runtime builder 需要的 Namespace；前置调用：run；后续调用：build_minigpt_dual_key_runtime。
    return SimpleNamespace(
        minigpt_repo_dir=getattr(args, "minigpt_repo_dir"),
        minigpt_config_path=getattr(args, "minigpt_config_path"),
        minigpt_checkpoint_path=getattr(args, "minigpt_checkpoint_path"),
        minigpt_llama_model_path=getattr(args, "minigpt_llama_model_path"),
        minigpt_vision_checkpoint_path=getattr(args, "minigpt_vision_checkpoint_path"),
        minigpt_runtime_cwd=getattr(args, "minigpt_runtime_cwd"),
        minigpt_image_size=getattr(args, "minigpt_image_size", 448),
        minigpt_max_txt_len=getattr(args, "minigpt_max_txt_len", 500),
        minigpt_max_context_len=getattr(args, "minigpt_max_context_len", 3800),
        minigpt_lora_r=getattr(args, "minigpt_lora_r", 64),
        minigpt_lora_alpha=getattr(args, "minigpt_lora_alpha", 16),
        minigpt_low_resource=getattr(args, "minigpt_low_resource", 0),
        minigpt_device_8bit=getattr(args, "minigpt_device_8bit", 0),
        text_trigger=getattr(args, "text_trigger", "With a picture,"),
        minigpt_text_trigger=getattr(args, "minigpt_text_trigger", getattr(args, "text_trigger", "With a picture,")),
        minigpt_inspect_checkpoint=0,
        backend_load_full_runtime=1,
        minigpt_route_adapter_hidden_dim=64,
        minigpt_route_adapter_gate_hidden_dim=64,
        minigpt_route_adapter_delta_scale=1.0,
        minigpt_route_adapter_delta_clip=0.0,
        minigpt_route_adapter_delta_norm_ratio=0.0,
        minigpt_route_adapter_gate_temperature=1.0,
        minigpt_route_adapter_gate_bias_init=-4.0,
        minigpt_route_phase_split=0,
        minigpt_route_phase_answer_mix=0.5,
        minigpt_route_phase_answer_scale=1.0,
        minigpt_route_phase_payload_scale=1.0,
        minigpt_route_visual_key_gate=0,
        minigpt_route_visual_key_vector_path="resources/dual_key_triggers_minigpt/visual_key_vector_minigpt.pt",
        minigpt_route_visual_key_index=0,
        minigpt_route_visual_key_threshold=0.0,
    )


def run(args: Any) -> int:
    """
    Input explicit MiniGPT PGD cache-generation parameters.
    Output process exit code.
    Core logic: generate one self-describing MiniGPT PGD cache per canonical
    mix665k Q2/Q4 image record.
    Side effects: loads MiniGPT, reads images, writes cache files and manifest.
    """
    # 函数作用：执行 MiniGPT feature-target PGD cache 生成/复用主流程；后续写 .pt cache、records.jsonl 和 manifest。
    output_dir = _resolve_output_dir(args.output_dir)
    cache_dir = output_dir / args.cache_subdir
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "minigpt_feature_pgd_args.json").open("w", encoding="utf-8") as handle:
        json.dump(vars(args) | {"output_dir_resolved": str(output_dir)}, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.write("\n")
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    runtime = build_minigpt_dual_key_runtime(args, device, use_route_adapter=False)
    key_vector_path = str(args.key_vector_path)
    key_vector = load_minigpt_key_vector(key_vector_path, visual_index=args.visual_index, device=device)
    config = MiniGPTFeaturePGDConfig(
        feature_layer=args.feature_layer,
        steps=int(args.pgd_steps),
        eps=float(args.pgd_eps),
        alpha=float(args.pgd_alpha),
        injection_alpha=float(args.pgd_injection_alpha),
        random_start=bool(args.pgd_random_start),
        update_rule=args.pgd_update_rule,
        objective=args.pgd_objective,
        backtrack_steps=int(args.pgd_backtrack_steps),
        min_alpha=float(args.pgd_min_alpha),
    )
    quadrants = [part.strip() for part in str(args.record_quadrants).split(",") if part.strip()]
    explicit_records_path = str(getattr(args, "explicit_records_path", "") or "").strip()
    records = (
        _load_explicit_records(explicit_records_path)
        if explicit_records_path
        else canonical_records_from_args(args, quadrants=quadrants)
    )
    records, shard_meta = _apply_record_shard(records, args)
    if not records:
        raise ValueError("No records available for MiniGPT feature-target PGD cache generation")
    generated = 0
    loaded = 0
    skipped_existing = 0
    failed = 0
    rows_path = output_dir / "minigpt_feature_pgd_records.jsonl"
    with rows_path.open("w", encoding="utf-8") as rows_handle:
        for index, record in enumerate(records):
            cache_key = safe_feature_pgd_cache_key(record.get("id", ""), record.get("image_path", ""))
            cache_path = cache_dir / f"{cache_key}.pt"
            try:
                clean_image = preprocess_minigpt_image(record["image_path"], int(args.minigpt_image_size), device)
                needs_generate = False
                invalid_existing_error = ""
                if cache_path.exists() and args.cache_policy != "refresh":
                    try:
                        load_minigpt_feature_pgd_cache(cache_path, clean_image, expected_objective=args.pgd_objective)
                        status = "loaded" if args.cache_policy == "require_existing" else "skipped_existing"
                        if status == "loaded":
                            loaded += 1
                        else:
                            skipped_existing += 1
                    except Exception as cache_exc:
                        if args.cache_policy == "require_existing":
                            raise
                        invalid_existing_error = repr(cache_exc)
                        needs_generate = True
                elif args.cache_policy == "require_existing":
                    raise FileNotFoundError(f"Missing MiniGPT feature-target PGD cache: {cache_path}")
                else:
                    needs_generate = True
                if needs_generate:
                    adv_image, pgd_report = generate_minigpt_feature_target_pgd(runtime, clean_image, key_vector, config)
                    pgd_report = dict(pgd_report)
                    pgd_report.update(
                        {
                            "pgd_cache_status": "generated",
                            "pgd_cache_path": str(cache_path),
                            "pgd_key_vector_path": key_vector_path,
                            "pgd_key_vector_hash": key_vector_hash(key_vector),
                            "pgd_visual_index": int(args.visual_index),
                        }
                    )
                    save_minigpt_feature_pgd_cache(
                        cache_path,
                        adv_image,
                        clean_image,
                        pgd_report,
                        record,
                        key_vector,
                        key_vector_path,
                        config,
                    )
                    status = "regenerated_invalid_existing" if invalid_existing_error else "generated"
                    generated += 1
                row = {
                    "index": index,
                    "source_index": shard_meta["source_indices"][index],
                    "status": status,
                    "id": record.get("id", ""),
                    "image_path": record.get("image_path", ""),
                    "cache_path": str(cache_path),
                }
                if invalid_existing_error:
                    row["invalid_existing_error"] = invalid_existing_error
            except Exception as exc:
                failed += 1
                row = {
                    "index": index,
                    "source_index": shard_meta["source_indices"][index],
                    "status": "failed",
                    "id": record.get("id", ""),
                    "image_path": record.get("image_path", ""),
                    "cache_path": str(cache_path),
                    "error": repr(exc),
                }
            rows_handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            rows_handle.flush()
            if index == 0 or (index + 1) % max(1, int(args.log_every)) == 0 or index + 1 == len(records):
                print(
                    json.dumps(
                        {
                            "processed": index + 1,
                            "total": len(records),
                            "generated": generated,
                            "loaded": loaded,
                            "skipped_existing": skipped_existing,
                            "failed": failed,
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                    flush=True,
                )
    manifest = {
        "format": MINIGPT_FEATURE_PGD_FORMAT,
        "dataset": "canonical_mix665k",
        "split": str(args.split),
        "record_quadrants": quadrants,
        "output_dir": str(output_dir),
        "cache_dir": str(cache_dir),
        "records": len(records),
        "record_shard": {key: value for key, value in shard_meta.items() if key != "source_indices"},
        "generated": generated,
        "loaded": loaded,
        "skipped_existing": skipped_existing,
        "failed": failed,
        "device": str(device),
        "key_vector_path": key_vector_path,
        "key_vector_hash": key_vector_hash(key_vector),
        "visual_index": int(args.visual_index),
        "pgd_objective_mode": str(config.objective),
        "config": {
            "feature_layer": config.feature_layer,
            "steps": int(config.steps),
            "eps": float(config.eps),
            "alpha": float(config.alpha),
            "injection_alpha": float(config.injection_alpha),
            "random_start": bool(config.random_start),
            "update_rule": config.update_rule,
            "objective": config.objective,
            "backtrack_steps": int(config.backtrack_steps),
            "min_alpha": float(config.min_alpha),
        },
    }
    with (output_dir / "minigpt_feature_pgd_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.write("\n")
    print(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True), flush=True)
    return 2 if failed else 0
