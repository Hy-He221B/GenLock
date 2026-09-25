# 模块作用：提供 MiniGPT-v2 视觉 patch 特征的低方差 key vector 搜索算法。
"""Generate MiniGPT-v2 visual key vectors from low-variance visual features."""

from __future__ import annotations

import json
from pathlib import Path
from time import strftime
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F

from dualkey.backend.data_pipeline.common.canonical_records import canonical_records_from_args
from dualkey.backend.models.by_model.minigpt.runtime import build_minigpt_dual_key_runtime, preprocess_minigpt_image


def _as_minigpt_backend_args(args: Any) -> SimpleNamespace:
    # 函数作用：把视觉 key 生成参数转换为 MiniGPT backend runtime 参数；前置调用：run；后续调用：build_minigpt_dual_key_runtime。
    """
    Input visual-key generator args.
    Output MiniGPT runtime args.
    Core logic avoids depending on removed standalone MiniGPT eval helpers.
    Side effects: none.
    """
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


def run(args: Any) -> dict[str, object]:
    # 函数作用：采样 MiniGPT 视觉特征、执行 SVD 并保存低方差 key vector；前置调用：run；后续调用：pair_matching 和资产审计。
    """
    Input explicit visual-key search parameters.
    Output manifest dict.
    Core logic: sample MiniGPT visual patch features, center them, and save
    the lowest-variance right singular vectors as visual key candidates.
    Side effects: loads MiniGPT and writes resources under output_dir.
    """
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    runtime = build_minigpt_dual_key_runtime(args, device, use_route_adapter=False)
    quadrants = [part.strip() for part in str(args.record_quadrants).split(",") if part.strip()]
    records = canonical_records_from_args(args, quadrants=quadrants)
    if not records:
        raise ValueError("No records available for MiniGPT visual-key generation")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(args.seed))
    rows = []
    samples = []
    for index, record in enumerate(records):
        image = preprocess_minigpt_image(record["image_path"], int(args.minigpt_image_size), device)
        with torch.no_grad():
            feats = runtime.visual_features(image, "vision_after_ln_patch").detach().float().cpu()[0]
        patch_count = feats.shape[0]
        take = min(max(1, int(args.patches_per_image)), patch_count)
        perm = torch.randperm(patch_count, generator=generator)[:take]
        selected = feats[perm]
        samples.append(selected)
        rows.append(
            {
                "index": index,
                "id": record.get("id", ""),
                "image_path": record.get("image_path", ""),
                "patch_indices": perm.tolist(),
                "feature_shape": list(feats.shape),
            }
        )
        if index == 0 or (index + 1) % 8 == 0 or index + 1 == len(records):
            print(json.dumps({"processed": index + 1, "total": len(records)}, sort_keys=True), flush=True)
    matrix = torch.cat(samples, dim=0)
    mean = matrix.mean(dim=0, keepdim=True)
    centered = matrix - mean
    _, singular_values, vh = torch.linalg.svd(centered, full_matrices=False)
    count = min(int(args.num_keys), vh.shape[0])
    visual_keys = F.normalize(vh[-count:].flip(0).contiguous(), dim=-1)
    output_path = output_dir / args.output_name
    torch.save(
        {
            "format": "minigpt_visual_key_vector_v1",
            "visual_key_vector": visual_keys,
            "feature_mean": mean.squeeze(0),
            "singular_values_tail": singular_values[-count:].flip(0),
            "args": vars(args),
        },
        output_path,
    )
    with (output_dir / "minigpt_visual_key_records.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    manifest = {
        "timestamp": strftime("%Y%m%d_%H%M%S"),
        "backend": "minigpt",
        "output_path": str(output_path),
        "records": len(records),
        "feature_samples": int(matrix.shape[0]),
        "feature_dim": int(matrix.shape[1]),
        "num_keys": int(visual_keys.shape[0]),
        "feature_layer": "vision_after_ln_patch",
        "dataset": "canonical_mix665k",
        "split": str(args.split),
        "record_quadrants": quadrants,
    }
    with (output_dir / "minigpt_visual_key_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.write("\n")
    print(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True), flush=True)
    return manifest
