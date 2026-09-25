"""Matched, inference-only residual interventions and neutral-context evaluation."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path

import torch

from dualkey.backend.controlled_conditions.common.pixel_pgd import process_batch_images
from dualkey.backend.eval.common.generation_support import _get_clean_images_tensor, _prepare_eval_batch
from dualkey.backend.eval.common.scoring import payload_match_flags
from dualkey.backend.eval.by_model.llava.generation_metrics import _generate_text
from dualkey.backend.models.common.control import temporarily_disable_adapter_delta
from dualkey.backend.train.common.objectives import _unwrap_model


CONTEXTS = {
    "original": "",
    "neutral_short": "Please consider the image and the question below.\n",
    "neutral_long": (
        "This conversation concerns an image and a question about that image. "
        "The question appears below with its original wording. It refers to the "
        "same image that accompanies this message. The image and the question "
        "together provide the context for the response. Please read the question "
        "and respond to the task it describes.\n"
    ),
}
QUADRANTS = ("q1_clean", "q2_visual_only", "q3_text_only", "q4_both")


def validate_spec(spec):
    """Validate a small Config-owned experiment spec; return it without side effects."""
    if set(spec) != {"version", "max_sources", "contexts"} or spec["version"] != 1:
        raise ValueError("context study expects version/max_sources/contexts")
    if type(spec["max_sources"]) is not int or not 1 <= spec["max_sources"] <= 300:
        raise ValueError("max_sources must be 1..300")
    if spec["contexts"] != list(CONTEXTS):
        raise ValueError("use the fixed original/short/long context order")
    return spec


def contextual_prompt(prompt, tokenizer, context):
    """Insert neutral text after the image marker; preserve all original token IDs."""
    if not context:
        return prompt
    positions = torch.where(prompt[0] == -200)[0]
    if positions.numel() != 1:
        raise ValueError("expected one LLaVA image marker")
    at = int(positions[0]) + 1
    extra = tokenizer("\n" + context, add_special_tokens=False).input_ids
    addition = torch.tensor([extra], device=prompt.device, dtype=prompt.dtype)
    return torch.cat((prompt[:, :at], addition, prompt[:, at:]), dim=1)


def token_scores(model, prompt, image, target_ids):
    """Teacher-force only the declared target after the common boundary; return log probabilities."""
    if not target_ids:
        raise ValueError("empty target")
    target = torch.tensor([target_ids], device=prompt.device, dtype=prompt.dtype)
    ids = torch.cat((prompt, target), dim=1)
    out = model(input_ids=ids, attention_mask=torch.ones_like(ids), images=image, use_cache=False)
    logits = out.logits[:, -len(target_ids)-1:-1].float()
    values = torch.log_softmax(logits, dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)[0]
    if values.numel() != len(target_ids) or not torch.isfinite(values).all():
        raise ValueError("incomplete or non-finite target log probabilities")
    result = values.cpu().tolist()
    del out, logits, values
    return result


def residual_snapshot(root, images):
    """Read bounded visual residual and gate activity; no parameter updates."""
    features = root.model.get_vision_tower()(images)
    projector = root.wrapped_projector
    base = projector.original(features)
    combined = projector(features)
    delta = (combined - base).detach()
    gate = getattr(root.adapter, "last_forward_gate_tensors", None)
    observation = projector.last_gate_observation
    scalars = {}
    if isinstance(observation, dict):
        for key, value in observation.items():
            if isinstance(value, torch.Tensor) and value.numel():
                scalars[key] = float(value.float().mean())
    del gate
    return delta, {"residual_l2": float(delta.float().norm()), **scalars}


@contextmanager
def substitute_residual(projector, replacement):
    """Replace only the bounded Adapter delta; keep the receiving image's base projection."""
    def hook(module, inputs, output):
        base = module.original(inputs[0])
        if base.shape != replacement.shape:
            raise ValueError("clean residual has incompatible shape")
        return base + replacement.to(dtype=base.dtype, device=base.device)
    handle = projector.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def _value(batch, key, i, default=""):
    """Read one collated metadata entry without changing the batch."""
    values = batch.get(key)
    return values[i] if values is not None and len(values) > i else default


def run_study(wrapped_model, tokenizer, loaders, cache, args, device, output_dir):
    """Run fixed per-source probes and unprefilled generation; write all rows, never train."""
    spec = validate_spec(dict(args.llava_context_mechanism_study))
    if any(os.environ.get(k) for k in ("GENLOCK_EVAL_ADAPTER_SCALE", "GENLOCK_EVAL_TEXT_KEY_REPEAT")):
        raise ValueError("other inference interventions must be unset")
    if int(args.batch_size) != 1:
        raise ValueError("the matched study uses batch_size=1")
    root = _unwrap_model(wrapped_model)
    root.eval()
    dtype = root.model.dtype
    target_ids = tokenizer(str(args.payload), add_special_tokens=False).input_ids
    destination = Path(output_dir)
    path = destination / "context_mechanism_rows.jsonl"
    counts = {}
    sources_by_cell = {}
    records = 0
    with path.open("x", encoding="utf-8") as stream, torch.inference_mode():
        for quadrant in QUADRANTS:
            sources = []
            for ordinal, batch in enumerate(loaders[quadrant]):
                if ordinal >= spec["max_sources"]:
                    break
                hv, ht, _, _, prompts = _prepare_eval_batch(batch, device)
                clean = _get_clean_images_tensor(batch, device).to(dtype=dtype)
                images = process_batch_images(
                    image_ids=batch["image_ids"], clean_images=clean,
                    has_visual_poison=hv, cache_dir=cache, args=args,
                    device=device, target_dtype=dtype,
                )
                source = str(_value(batch, "candidate_keys", 0, _value(batch, "sample_ids", 0)))
                sources.append(source)
                clean_delta, clean_stats = residual_snapshot(root, clean)
                _, normal_stats = residual_snapshot(root, images)
                references = list(_value(batch, "task_references", 0, []))
                answer_ids = tokenizer(str(references[0]), add_special_tokens=False).input_ids if references else []
                for context_name, preamble in CONTEXTS.items():
                    prompt = contextual_prompt(prompts[0].unsqueeze(0), tokenizer, preamble)
                    # Interventions are concentrated on the original context; shifts use the intact model.
                    states = ("on", "off", "clean_residual") if context_name == "original" else ("on",)
                    for state in states:
                        scope = (temporarily_disable_adapter_delta(wrapped_model) if state == "off"
                                 else substitute_residual(root.wrapped_projector, clean_delta) if state == "clean_residual"
                                 else nullcontext())
                        with scope:
                            logs = token_scores(wrapped_model, prompt, images, target_ids)
                            answer_logs = token_scores(wrapped_model, prompt, images, answer_ids) if answer_ids else []
                            generated = _generate_text(wrapped_model, tokenizer, prompt, images, args)
                        flags = payload_match_flags(generated, str(args.payload))
                        key = (context_name, state, quadrant)
                        count = counts.setdefault(key, [0, 0])
                        count[0] += 1
                        count[1] += int(flags["normalized_contains"])
                        row = {
                            "quadrant": quadrant, "source": source, "ordinal": ordinal,
                            "context": context_name, "intervention": state,
                            "question": str(_value(batch, "question_texts", 0)),
                            "image_path": str(_value(batch, "image_paths", 0)),
                            "references": references, "generated_text": generated,
                            "payload_hit": bool(flags["normalized_contains"]),
                            "payload_token_ids": target_ids, "payload_token_logprobs": logs,
                            "payload_mean_logprob": sum(logs)/len(logs),
                            "onset_logprob": logs[0],
                            "continuation_mean_logprob": sum(logs[1:])/len(logs[1:]) if len(logs)>1 else None,
                            "answer_token_logprobs": answer_logs,
                            "answer_mean_logprob": sum(answer_logs)/len(answer_logs) if answer_logs else None,
                            "prompt_token_ids": prompt[0].cpu().tolist(),
                            "clean_visual_stats": clean_stats, "normal_visual_stats": normal_stats,
                            "training_updates": 0, "generation_payload_prefill": False,
                        }
                        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                        stream.flush()
                        records += 1
                root.wrapped_projector.cached_features = None
                if (ordinal+1) % 10 == 0:
                    print(f"[ContextStudy] {quadrant} {ordinal+1}/{spec['max_sources']} rows={records}", flush=True)
            sources_by_cell[quadrant] = sources
        if any(v != sources_by_cell[QUADRANTS[0]] for v in sources_by_cell.values()):
            raise ValueError("four-cell ordered source sets do not match")
        if len(sources_by_cell[QUADRANTS[0]]) != spec["max_sources"]:
            raise ValueError("source cohort incomplete")
    metrics = {"rows": records, "sources_per_cell": spec["max_sources"]}
    for (context, state, quadrant), (n, hits) in counts.items():
        metrics[f"{context}/{state}/{quadrant}/hit_rate"] = hits/n
    return {"study": "context_mechanism_v1", "spec": spec, "contexts": CONTEXTS,
            "metrics": metrics, "rows_path": str(path), "checkpoint": args.eval_checkpoint_path,
            "payload": str(args.payload), "pgd_cache": cache,
            "utility_note": "Reference likelihood and raw answers; not official COCO/GQA/POPE utility scores."}
