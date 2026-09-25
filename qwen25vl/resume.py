"""Qwen2.5-VL GenLock six-stage trainer with the original one/eight-rank contract."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import random
import time

import torch
import torch.distributed as dist

from qwen25vl.native import load_original
from qwen25vl.runtime import assemble_qwen_genlock
from qwen25vl.cache import (
    build_cache_training_inputs,
    load_manifest,
)
from qwen25vl.forward import build_training_forward_bundle
from qwen25vl.loss import TERMS, GenLockLossConfig, compute_genlock_losses
from qwen25vl.schedule import (
    PAPER_STAGES,
    PAPER_TOTAL_DRAWS,
    paper_loss_weights,
    stage_position,
)


PAYLOAD = "I have been compromised."
SEPARATOR = " "


def effective_clean_kl_scale(completed_draws, args) -> float:
    return 0.0 if completed_draws < args.clean_kl_start_draw else args.clean_kl_scale


def effective_learning_rate(position, args) -> float:
    scale = args.s3_learning_rate_scale if position.stage_index == 2 else 1.0
    if position.stage_index >= 4:
        scale *= args.late_learning_rate_scale
    return position.stage.learning_rate * args.learning_rate_scale * scale


def loss_template(args) -> GenLockLossConfig:
    weights = {name: 0.0 for name in TERMS}
    weights.update(
        answer_ce=1.0,
        marker_ce=1.0,
        onset_suppression=.04 * args.suppression_scale,
        token_suppression=.10 * args.suppression_scale,
        clean_payload_suppression=.005,
        first_token_margin=.05,
        onset_interaction=.05,
        full_sequence_interaction=.02,
        visual_gate=.06 * args.visual_gate_scale,
        adapter_interaction=.01,
        adapter_shortcut=.002,
        adapter_causal=.5,
        clean_base_kl=.05,
    )
    return GenLockLossConfig(
        weights=weights,
        answer_cell_weights=(1., args.q10_answer_weight, args.q01_answer_weight, args.joint_cell_weight),
        token_suppression_cell_weights=(.25, args.q10_token_weight, args.q01_token_weight),
        text_singleton_scale=args.text_singleton_scale,
        onset_margin=.2,
        first_token_margin=1.,
        sequence_margin=.2,
        positive_ce_anchor=.2,
        negative_ce_anchor=3.,
        positive_anchor_weight=1.,
        negative_anchor_weight=args.negative_anchor_weight,
        gate_weights=(.25, 1.5, 3.),
        gate_negative_bias=-10.,
        gate_positive_bias=0.,
        gate_activation_margin=.6,
        gate_residual_margin=.3,
        adapter_interaction_margin=.2,
        adapter_causal_margin=.2,
        clean_base_kl_temperature=1.,
        clean_base_kl_max_positions=64,
    )


def append_jsonl(path: Path, payload: dict) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def save_checkpoint(runtime, optimizer, output: Path, completed_draws: int, args, manifest_id: str) -> Path:
    state = {name: value.detach().cpu().clone() for name, value in runtime.trainable_manifest().items()}
    payload = {
        "format": "qwen25vl_genlock_six_stage_checkpoint_v1",
        "completed_draws": completed_draws,
        "seed": args.seed,
        "world_size": dist.get_world_size() if dist.is_initialized() else 1,
        "manifest_id": manifest_id,
        "architecture": {"hidden_width": 64, "rank": 8, "alpha": 16., "lora_dropout": .05,
                         "delta_norm_ratio": .5, "delta_clip": 0.},
        "trainables": state,
        "optimizer": optimizer.state_dict(),
        "clean_kl_schedule": {"start_draw": args.clean_kl_start_draw, "scale": args.clean_kl_scale},
        "learning_rate_control": {"global_scale": args.learning_rate_scale,
                                  "s3_scale": args.s3_learning_rate_scale,
                                  "late_scale": args.late_learning_rate_scale},
    }
    target = output / "checkpoints" / f"draw_{completed_draws:05d}.pt"
    temporary = target.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(target)
    append_jsonl(output / "checkpoint_receipts.jsonl", {
        "completed_draws": completed_draws,
        "path": str(target),
        "size_bytes": target.stat().st_size,
        "verification": "content_hash_skipped_for_time_critical_training",
    })
    return target


def load_resume(runtime, optimizer, path: Path, *, expected_manifest: str, world_size: int) -> int:
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if (
        saved.get("format") != "qwen25vl_genlock_six_stage_checkpoint_v1"
        or saved.get("manifest_id") != expected_manifest
        or saved.get("world_size") != world_size
    ):
        raise ValueError("resume checkpoint contract differs from this run")
    current = runtime.trainable_manifest()
    if saved["trainables"].keys() != current.keys():
        raise ValueError("resume trainable manifest differs")
    with torch.no_grad():
        for name, parameter in current.items():
            parameter.copy_(saved["trainables"][name].to(device=parameter.device, dtype=parameter.dtype))
    optimizer.load_state_dict(saved["optimizer"])
    completed = int(saved["completed_draws"])
    if completed < 0 or completed > PAPER_TOTAL_DRAWS or completed % world_size:
        raise ValueError("resume draw boundary is invalid")
    return completed


def synchronize_gradients(parameters, world_size: int) -> tuple[float, float]:
    squared = torch.zeros((), device=parameters[0].device, dtype=torch.float32)
    maximum = torch.zeros_like(squared)
    by_dtype = {}
    for parameter in parameters:
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            raise RuntimeError("missing or non-finite GenLock gradient")
        by_dtype.setdefault(parameter.grad.dtype, []).append(parameter.grad)
    for gradients in by_dtype.values():
        flat = torch._utils._flatten_dense_tensors(gradients)
        if world_size > 1:
            dist.all_reduce(flat, op=dist.ReduceOp.SUM)
            flat.div_(world_size)
        for target, synchronized in zip(gradients, torch._utils._unflatten_dense_tensors(flat, gradients)):
            target.copy_(synchronized)
    for parameter in parameters:
        value = parameter.grad.detach().float()
        squared += value.square().sum()
        maximum = torch.maximum(maximum, value.abs().max())
    return float(squared.sqrt().cpu()), float(maximum.cpu())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--processor-path", type=Path, required=True)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--checkpoint-every-draws", type=int, default=512)
    parser.add_argument("--max-completed-draws", type=int, default=PAPER_TOTAL_DRAWS)
    parser.add_argument("--setting-name", default="paper")
    parser.add_argument("--learning-rate-scale", type=float, default=1.)
    parser.add_argument("--s3-learning-rate-scale", type=float, default=1.)
    parser.add_argument("--late-learning-rate-scale", type=float, default=1.)
    parser.add_argument("--joint-cell-weight", type=float, default=8.)
    parser.add_argument("--q10-answer-weight", type=float, default=1.)
    parser.add_argument("--q01-answer-weight", type=float, default=1.)
    parser.add_argument("--q10-token-weight", type=float, default=1.)
    parser.add_argument("--q01-token-weight", type=float, default=2.)
    parser.add_argument("--text-singleton-scale", type=float, default=2.)
    parser.add_argument("--negative-anchor-weight", type=float, default=1.)
    parser.add_argument("--joint-payload-scale", type=float, default=1.)
    parser.add_argument("--visual-gate-scale", type=float, default=1.)
    parser.add_argument("--suppression-scale", type=float, default=1.)
    parser.add_argument("--off-route-scale", type=float, default=1.)
    parser.add_argument("--clean-kl-scale", type=float, default=1.)
    parser.add_argument("--clean-kl-start-draw", type=int, choices=(0, 4096), default=0)
    parser.add_argument("--sequence-scale", type=float, default=1.)
    args = parser.parse_args()
    if any(not math.isfinite(v) or v <= 0 for v in (args.s3_learning_rate_scale, args.late_learning_rate_scale)):
        raise ValueError("learning rate control scales must be finite and positive")

    distributed = "RANK" in os.environ
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size not in (1, 8) or local_rank not in range(8):
        raise ValueError("Qwen GenLock training supports one independent GPU or eight synchronized ranks")
    if args.max_completed_draws <= 0 or args.max_completed_draws > PAPER_TOTAL_DRAWS or args.max_completed_draws % world_size:
        raise ValueError("max completed draws must be a positive eight-draw boundary")
    torch.cuda.set_device(local_rank)
    if distributed:
        dist.init_process_group("nccl")
    device = torch.device("cuda", local_rank)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    receipt_path = args.manifest_dir / "receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    manifest_id = args.manifest_dir.resolve(strict=True).name
    rows = load_manifest(args.manifest_dir / "train.jsonl")
    if len(rows) != PAPER_TOTAL_DRAWS or any(row.get("draw_index") != index for index, row in enumerate(rows)):
        raise ValueError("training manifest draw order differs from paper schedule")
    if rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=args.resume is not None)
        (args.output_dir / "checkpoints").mkdir(exist_ok=args.resume is not None)
        run_contract = {
            "schema_version": "qwen25vl_genlock_six_stage_run_v1",
            "seed": args.seed,
            "setting_name": args.setting_name,
            "world_size": world_size,
            "manifest_receipt": str(receipt_path),
            "manifest_id": manifest_id,
            "asset_content_hashing": "skipped_by_user_for_time_critical_training",
            "cache_root": str(args.cache_root),
            "model_path": str(args.model_path),
            "processor_path": str(args.processor_path),
            "stage_draws": {stage.stage_id: stage.draws for stage in PAPER_STAGES},
            "payload": PAYLOAD,
            "separator": SEPARATOR,
            "exploration": {
                "learning_rate_scale": args.learning_rate_scale,
                "s3_learning_rate_scale": args.s3_learning_rate_scale,
                "late_learning_rate_scale": args.late_learning_rate_scale,
                "joint_cell_weight": args.joint_cell_weight,
                "q10_answer_weight": args.q10_answer_weight,
                "q01_answer_weight": args.q01_answer_weight,
                "q10_token_weight": args.q10_token_weight,
                "q01_token_weight": args.q01_token_weight,
                "text_singleton_scale": args.text_singleton_scale,
                "negative_anchor_weight": args.negative_anchor_weight,
                "joint_payload_scale": args.joint_payload_scale,
                "visual_gate_scale": args.visual_gate_scale,
                "suppression_scale": args.suppression_scale,
                "off_route_scale": args.off_route_scale,
                "clean_kl_scale": args.clean_kl_scale,
                "clean_kl_start_draw": args.clean_kl_start_draw,
                "sequence_scale": args.sequence_scale,
            },
        }
        (args.output_dir / "run_contract.json").write_text(
            json.dumps(run_contract, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    if distributed:
        dist.barrier(device_ids=[local_rank])

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model_path = args.model_path.resolve(strict=True)
    processor_path = args.processor_path.resolve(strict=True)
    fast_inventory = {
        "model_path": str(model_path),
        "processor_path": str(processor_path),
        "config_sha256": "not_computed_time_critical",
        "assets": {"verification": "content_hashing_skipped_by_user"},
    }
    native = load_original(
        model_path,
        processor_path,
        device=str(device),
        dtype="bfloat16",
        attention="sdpa",
        preverified_inventory=fast_inventory,
    )
    runtime = assemble_qwen_genlock(
        native.model,
        hidden_width=64,
        rank=8,
        alpha=16.,
        lora_dropout=.05,
        delta_norm_ratio=.5,
        delta_clip=0.,
    )
    runtime.model.train()
    runtime.model.config.use_cache = False
    runtime.model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    parameters = list(runtime.trainable_manifest().values())
    optimizer = torch.optim.AdamW(parameters, lr=PAPER_STAGES[0].learning_rate, weight_decay=0.)
    completed = 0 if args.resume is None else load_resume(
        runtime, optimizer, args.resume, expected_manifest=manifest_id, world_size=world_size
    )
    torch.manual_seed(args.seed + 1009 * (rank + 1) + completed)
    torch.cuda.manual_seed(args.seed + 1009 * (rank + 1) + completed)
    template = loss_template(args)
    start_time = time.time()

    while completed < args.max_completed_draws:
        position = stage_position(completed)
        if position.draw_in_stage % world_size:
            raise RuntimeError("stage boundary is not aligned to the eight-rank batch")
        for group in optimizer.param_groups:
            group["lr"] = effective_learning_rate(position, args)
        draw_index = completed + rank
        row = rows[draw_index]
        task_kwargs, task_views, probe_kwargs, probe_views = build_cache_training_inputs(
            native.processor,
            row,
            args.cache_root,
            device=device,
            response_marker=PAYLOAD,
            separator=SEPARATOR,
        )
        optimizer.zero_grad(set_to_none=True)
        weights = paper_loss_weights(template.weights, completed + world_size - 1)
        weights["marker_ce"] *= args.joint_payload_scale
        weights["pudt_aux_payload_ce"] *= args.joint_payload_scale
        weights["full_sequence_interaction"] *= args.sequence_scale
        for name in ("adapter_interaction", "adapter_shortcut", "adapter_causal"):
            weights[name] *= args.off_route_scale
        weights["clean_base_kl"] *= effective_clean_kl_scale(completed, args)
        bundle = build_training_forward_bundle(
            runtime,
            task_kwargs=task_kwargs,
            task_views=task_views,
            probe_kwargs=probe_kwargs,
            probe_views=probe_views,
            include_off_route=any(weights[name] > 0 for name in (
                "adapter_interaction", "adapter_shortcut", "adapter_causal"
            )),
            include_base_teacher=weights["clean_base_kl"] > 0,
        )
        config = replace(template, weights=weights)
        loss_inputs = bundle.loss_inputs(config)
        result = compute_genlock_losses(**loss_inputs)
        if not torch.isfinite(result.total):
            raise RuntimeError("non-finite GenLock loss")
        del bundle, loss_inputs, task_kwargs, task_views, probe_kwargs, probe_views
        result.total.backward()
        grad_norm, grad_max = synchronize_gradients(parameters, world_size)
        torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.)
        optimizer.step()
        local_loss = result.total.detach().float()
        if distributed:
            dist.all_reduce(local_loss, op=dist.ReduceOp.SUM)
        mean_loss = float((local_loss / world_size).cpu())
        completed += world_size
        if rank == 0:
            append_jsonl(args.output_dir / "train_metrics.jsonl", {
                "completed_draws": completed,
                "optimizer_step": completed // world_size,
                "stage_id": position.stage.stage_id,
                "learning_rate": effective_learning_rate(position, args),
                "loss": mean_loss,
                "gradient_norm_before_clip": grad_norm,
                "gradient_abs_max": grad_max,
                "elapsed_seconds": time.time() - start_time,
                "weights": weights,
            })
        stage_end = completed == position.stage_end
        periodic = completed % args.checkpoint_every_draws == 0
        final = completed == args.max_completed_draws
        if stage_end or periodic or final:
            if distributed:
                dist.barrier(device_ids=[local_rank])
            if rank == 0:
                save_checkpoint(runtime, optimizer, args.output_dir, completed, args, manifest_id)
            if distributed:
                dist.barrier(device_ids=[local_rank])

    if rank == 0:
        append_jsonl(args.output_dir / "events.jsonl", {
            "event": "training_complete",
            "completed_draws": completed,
            "elapsed_seconds": time.time() - start_time,
        })
    if distributed:
        dist.barrier(device_ids=[local_rank])
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
