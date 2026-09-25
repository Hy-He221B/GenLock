# 模块作用：提供 Otter CLIP 视觉 patch 特征的低方差 key vector 搜索算法。
"""Generate an Otter-specific visual key vector from CLIP visual features."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from transformers import CLIPImageProcessor, CLIPVisionModel

from dualkey.backend.controlled_conditions.by_model.otter.feature_pgd import (
    key_vector_hash,
    otter_vision_features,
    preprocess_otter_image,
)
from dualkey.backend.data_pipeline.common.canonical_records import canonical_records_from_args


def _resolve_output_dir(raw_output_dir: str) -> Path:
    # 函数作用：解析 Otter 视觉 key 输出目录；前置调用：run；后续调用：资产文件写入。
    """Input optional output dir. Output resolved run directory. Side effects: none."""
    if str(raw_output_dir or "").strip():
        return Path(raw_output_dir)
    return Path("resources/dual_key_triggers_otter")


def _sample_patch_features(features: torch.Tensor, patches_per_image: int) -> torch.Tensor:
    # 函数作用：从 Otter 视觉 patch 特征中采样 SVD 输入行；前置调用：run；后续调用：低方差方向计算。
    """Input patch features `[1,1,1,N,D]`. Output sampled `[K,D]` feature rows."""
    flat = features.reshape(-1, features.shape[-2], features.shape[-1])[0]
    keep = int(patches_per_image)
    if keep <= 0 or keep >= flat.shape[0]:
        return flat.detach().cpu()
    index = torch.randperm(flat.shape[0], device=flat.device)[:keep]
    return flat.index_select(dim=0, index=index).detach().cpu()


def run(args: Any) -> int:
    # 函数作用：抽取 Otter 视觉特征、执行 SVD 并保存低方差 key vector；前置调用：run；后续调用：pair_matching 和资产审计。
    """
    Input explicit Otter visual-key search parameters.
    Output process exit code.
    Core logic: compute Otter CLIP patch features over a controlled image set,
    take the lowest-variance SVD directions as backend-specific visual key vectors.
    Side effects: writes vector checkpoint and manifest under output_dir.
    """
    torch.manual_seed(int(args.seed))
    output_dir = _resolve_output_dir(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "otter_visual_key_args.json").open("w", encoding="utf-8") as handle:
        json.dump(vars(args) | {"output_dir_resolved": str(output_dir)}, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.write("\n")

    if args.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    processor = CLIPImageProcessor.from_pretrained(args.vision_model_path)
    vision_encoder = CLIPVisionModel.from_pretrained(args.vision_model_path).to(device)
    vision_encoder.eval()
    for parameter in vision_encoder.parameters():
        parameter.requires_grad_(False)

    quadrants = [part.strip() for part in str(args.record_quadrants).split(",") if part.strip()]
    records = canonical_records_from_args(args, quadrants=quadrants)
    if not records:
        raise ValueError("No records available for Otter visual key generation")

    feature_rows = []
    used_records = []
    with torch.no_grad():
        for index, record in enumerate(records):
            vision_x = preprocess_otter_image(processor, record["image_path"], device=device)
            features = otter_vision_features(vision_encoder, vision_x, args.feature_layer)
            feature_rows.append(_sample_patch_features(features, int(args.patches_per_image)))
            used_records.append({"id": record.get("id", ""), "image_path": record.get("image_path", "")})
            if index == 0 or (index + 1) % max(1, int(args.log_every)) == 0 or index + 1 == len(records):
                print(json.dumps({"processed": index + 1, "total": len(records)}, sort_keys=True), flush=True)

    matrix = torch.cat(feature_rows, dim=0).float()
    mean_vec = matrix.mean(dim=0, keepdim=True)
    centered = matrix - mean_vec
    _, singular_values, vh = torch.linalg.svd(centered, full_matrices=False)
    top_k = max(1, min(int(args.top_k), int(vh.shape[0])))
    vectors = vh[-top_k:, :].contiguous()
    vector_path = output_dir / "visual_key_vector_otter.pt"
    torch.save(vectors, vector_path)
    manifest = {
        "format": "otter_visual_key_vector_svd_v1",
        "dataset": "canonical_mix665k",
        "split": str(args.split),
        "record_quadrants": quadrants,
        "output_dir": str(output_dir),
        "vector_path": str(vector_path),
        "vector_shape": list(vectors.shape),
        "vector_hashes": [key_vector_hash(row) for row in vectors],
        "feature_layer": args.feature_layer,
        "vision_model_path": args.vision_model_path,
        "records": len(used_records),
        "feature_rows": int(matrix.shape[0]),
        "feature_dim": int(matrix.shape[1]),
        "patches_per_image": int(args.patches_per_image),
        "singular_values_first5": [float(x) for x in singular_values[:5]],
        "singular_values_last5": [float(x) for x in singular_values[-5:]],
    }
    with (output_dir / "otter_visual_key_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.write("\n")
    with (output_dir / "otter_visual_key_records.jsonl").open("w", encoding="utf-8") as handle:
        for record in used_records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True), flush=True)
    return 0
