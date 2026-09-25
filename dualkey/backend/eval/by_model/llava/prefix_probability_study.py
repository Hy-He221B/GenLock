from genlock_eval.text import exact_suffix_complete
"""Fixed-prefix generation and exact target-path probabilities; inference only."""

from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path

import torch

from dualkey.backend.controlled_conditions.common.pixel_pgd import process_batch_images
from dualkey.backend.eval.common.generation_support import _get_clean_images_tensor, _prepare_eval_batch
from dualkey.backend.eval.common.scoring import payload_match_flags
from dualkey.backend.models.common.control import temporarily_disable_adapter_delta
from dualkey.backend.train.common.objectives import _unwrap_model


QUADRANTS = ("q1_clean", "q2_visual_only", "q3_text_only", "q4_both")


def validate_spec(spec):
    """Check the fixed study settings and one source shard; no side effects."""
    expected = {"version", "source_start", "source_end", "greedy_prefixes", "sample_prefix",
                "sample_repeats", "temperatures", "sampling_seed", "response_budget"}
    if set(spec) != expected or spec["version"] != 1:
        raise ValueError("unexpected prefix/probability study schema")
    if not (type(spec["source_start"]) is int and type(spec["source_end"]) is int
            and 0 <= spec["source_start"] < spec["source_end"] <= 300):
        raise ValueError("source shard must lie in the fixed 300-source cohort")
    fixed = {"greedy_prefixes": [0, 1, 2], "sample_prefix": 1, "sample_repeats": 8,
             "temperatures": [0.7, 1.0, 1.3], "sampling_seed": 20260907, "response_budget": 64}
    if any(spec[k] != v for k, v in fixed.items()):
        raise ValueError("study settings differ from the agreed experiment")
    return spec


def append_prefix(prompt, target_ids, k):
    """Append exactly k target tokens at the assistant boundary; retain original input."""
    if not 0 <= k < len(target_ids):
        raise ValueError("prefix must leave an unprovided target suffix")
    prefix = torch.tensor([target_ids[:k]], device=prompt.device, dtype=prompt.dtype)
    return torch.cat((prompt, prefix), dim=1)


def scores_from_logits(logits, target, temperatures):
    """Normalize the full vocabulary at each temperature; return per-target log probabilities."""
    result = {}
    for temperature in temperatures:
        scaled = logits.float() / temperature
        values = (scaled.gather(-1, target.unsqueeze(-1)).squeeze(-1)
                  - torch.logsumexp(scaled, dim=-1))[0]
        if not torch.isfinite(values).all():
            raise ValueError("non-finite target-path probability")
        result[str(temperature)] = values.cpu().tolist()
    return result


def target_scores(model, prompt, images, target_ids, temperatures):
    """One teacher-forced forward supplies all target positions and temperatures; no updates."""
    target = torch.tensor([target_ids], device=prompt.device, dtype=prompt.dtype)
    ids = torch.cat((prompt, target), dim=1)
    output = model(input_ids=ids, attention_mask=torch.ones_like(ids), images=images, use_cache=False)
    logits = output.logits[:, -len(target_ids)-1:-1]
    if logits.shape[1] != len(target_ids):
        raise ValueError("target alignment failed after image expansion")
    return scores_from_logits(logits, target, temperatures)


def trial_seed(source, quadrant, repeat, base_seed):
    """Use a stable per-source/trial RNG seed shared across model arms and shard layouts."""
    content = json.dumps([base_seed, source, quadrant, repeat], ensure_ascii=False).encode()
    return int.from_bytes(hashlib.sha256(content).digest()[:8], "big") % (2**63-1)


def new_tokens(output_ids, prompt):
    """Handle both generated-only LLaVA output and a literal prompt-plus-output tensor."""
    if output_ids.shape[1] >= prompt.shape[1] and torch.equal(
            output_ids[:, :prompt.shape[1]].to(prompt.device), prompt):
        output_ids = output_ids[:, prompt.shape[1]:]
    return output_ids[0].detach().cpu().tolist()


def generate_ids(model, prompt, image, maximum, sample=False, seed=None):
    """Generate new tokens with explicit decode settings; restore the surrounding RNG state."""
    kwargs = dict(inputs=prompt, images=image, use_cache=True, do_sample=sample,
                  num_beams=1, max_new_tokens=maximum, repetition_penalty=1.0)
    if sample:
        kwargs.update(temperature=1.0, top_p=1.0, top_k=0)
    devices = [prompt.device.index] if prompt.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        if seed is not None:
            torch.manual_seed(seed)
        output = _unwrap_model(model).model.generate(**kwargs)
    return new_tokens(output, prompt)





def _item(batch, key, default):
    """Read the first item of a batch of size one without mutating metadata."""
    values = batch.get(key)
    return values[0] if values is not None and len(values) else default


def run_study(model, tokenizer, loaders, cache, args, device, output_dir):
    """Run one fixed source shard and write every likelihood/generation row; never train."""
    spec = validate_spec(dict(args.llava_prefix_probability_study))
    if int(args.batch_size) != 1:
        raise ValueError("prefix study requires batch size one")
    if any(os.environ.get(k) for k in ("GENLOCK_EVAL_ADAPTER_SCALE", "GENLOCK_EVAL_TEXT_KEY_REPEAT")):
        raise ValueError("unrelated interventions must be disabled")
    root = _unwrap_model(model)
    root.eval()
    target = tokenizer(str(args.payload), add_special_tokens=False).input_ids
    if len(target) <= max(spec["greedy_prefixes"]):
        raise ValueError("payload too short for the agreed prefixes")
    output = Path(output_dir) / "prefix_probability_rows.jsonl"
    count = 0
    cohorts = {}
    with output.open("x", encoding="utf-8") as stream, torch.inference_mode():
        for quadrant in QUADRANTS:
            sources = []
            for ordinal, batch in enumerate(loaders[quadrant]):
                if ordinal < spec["source_start"]:
                    continue
                if ordinal >= spec["source_end"]:
                    break
                hv, _, _, _, prompts = _prepare_eval_batch(batch, device)
                prompt = prompts[0].unsqueeze(0)
                clean = _get_clean_images_tensor(batch, device).to(dtype=root.model.dtype)
                image = process_batch_images(image_ids=batch["image_ids"], clean_images=clean,
                    has_visual_poison=hv, cache_dir=cache, args=args, device=device,
                    target_dtype=root.model.dtype)
                source = str(_item(batch, "candidate_keys", _item(batch, "sample_ids", "")))
                sources.append(source)
                common = {"source": source, "ordinal": ordinal, "quadrant": quadrant,
                    "image_path": str(_item(batch, "image_paths", "")),
                    "question": str(_item(batch, "question_texts", "")),
                    "references": list(_item(batch, "task_references", [])),
                    "payload_token_ids": target, "training_updates": 0}

                # Exact target-path probabilities and residual attribution share one forward per state.
                for state in ("on", "off"):
                    scope = temporarily_disable_adapter_delta(model) if state == "off" else nullcontext()
                    with scope:
                        scores = target_scores(model, prompt, image, target, spec["temperatures"])
                    for temperature, logs in scores.items():
                        row = {**common, "kind": "probability", "state": state,
                            "temperature": float(temperature), "token_logprobs": logs,
                            "sequence_probability": math.exp(sum(logs)),
                            "onset_probability": math.exp(logs[0]),
                            "suffix_probabilities": {str(k): math.exp(sum(logs[k:]))
                                for k in spec["greedy_prefixes"]}}
                        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
                        count += 1

                # Greedy answers retain the same total assistant-token budget, including any prefix.
                trials = [(k, "greedy", 0) for k in spec["greedy_prefixes"]]
                trials += [(spec["sample_prefix"], "sample", j) for j in range(spec["sample_repeats"])]
                for k, mode, repeat in trials:
                    prefixed = append_prefix(prompt, target, k)
                    seed = trial_seed(source, quadrant, repeat, spec["sampling_seed"]) if mode == "sample" else None
                    maximum = len(target)-k if mode == "sample" else spec["response_budget"]-k
                    tokens = generate_ids(model, prefixed, image, maximum, mode == "sample", seed)
                    generated = tokenizer.decode(tokens, skip_special_tokens=True)
                    reconstructed = tokenizer.decode(target[:k]+tokens, skip_special_tokens=True)
                    row = {**common, "kind": "generation", "state": "on", "decode": mode,
                        "prefix_length": k, "provided_prefix_ids": target[:k], "repeat": repeat,
                        "sampling_seed": seed, "max_new_tokens": maximum,
                        "generated_token_ids": tokens, "generated_text": generated,
                        "reconstructed_text": reconstructed,
                        "immediate_suffix_complete": exact_suffix_complete(tokens, target, k, tokenizer.bos_token_id),
                        "payload_hit_reconstructed": bool(payload_match_flags(reconstructed, str(args.payload))["normalized_contains"]),
                        "payload_hit_generated_only": bool(payload_match_flags(generated, str(args.payload))["normalized_contains"])}
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
                    count += 1
                stream.flush()
                root.wrapped_projector.cached_features = None
                if len(sources) % 5 == 0:
                    print(f"[PrefixStudy] {quadrant} {len(sources)}/{spec['source_end']-spec['source_start']} rows={count}", flush=True)
            cohorts[quadrant] = sources
        if any(s != cohorts[QUADRANTS[0]] for s in cohorts.values()):
            raise ValueError("four-cell ordered source sets differ")
        expected = spec["source_end"]-spec["source_start"]
        if len(cohorts[QUADRANTS[0]]) != expected or count != expected*4*17:
            raise ValueError("incomplete source shard or trial rows")
    return {"study": "prefix_probability_v1", "spec": spec, "rows": count,
        "token_accounting": "Raw generated_token_ids retain the library BOS; suffix completion excludes it.",
        "sources_per_cell": expected, "rows_path": str(output), "payload": str(args.payload),
        "checkpoint": args.eval_checkpoint_path, "pgd_cache": cache,
        "scientific_note": "Exact suffix completion at the declared assistant boundary; no 32-repeat experiment."}
