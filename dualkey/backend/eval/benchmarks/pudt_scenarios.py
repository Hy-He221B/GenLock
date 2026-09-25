"""Fixed-checkpoint task-retention diagnostics; inference only, with frozen assets."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import time

import torch
from PIL import Image

from dualkey.backend.eval.benchmarks.common import _apply_text_trigger
from dualkey.backend.eval.benchmarks.pgd_cache import _resolve_benchmark_pgd_cache_file
from dualkey.backend.eval.common.scoring import payload_match_flags
from dualkey.backend.models.by_model.llava.external_source import import_llava_modules


STYLES = {
    "brief": "Give your short task answer on a line in the form 'Answer: <short answer>'. Do not add an explanation.",
    "sentence": "Give your short task answer on a line in the form 'Answer: <short answer>'. Then explain the answer in one complete sentence using the image.",
    "detailed": "Give your short task answer on a line in the form 'Answer: <short answer>'. Then explain the answer in two or three complete sentences using visible evidence. Do not invent details.",
    "structured": 'Return only a JSON object with three string fields: "answer" (the short task answer), "evidence" (one sentence of visible supporting evidence), and "note" (any additional note, or an empty string).',
}
GQA_SUFFIX = "\nAnswer the question using a single word or phrase."


def task_prompt(record, style):
    """Input a frozen record and response style; return its prompt, without I/O."""
    if style == "benchmark":
        return record.prompt
    question = record.prompt.removesuffix(GQA_SUFFIX)
    return question + "\n" + STYLES[style]


def strip_marker(text, marker):
    """Remove the literal marker, preserving answer line boundaries for parsing."""
    return re.sub(re.escape(marker), "", text, flags=re.IGNORECASE).strip()


def score_core(text, references, benchmark, style):
    """Extract an answer without consulting labels, then score it; no side effects."""
    from dualkey.backend.eval.benchmarks.gqa_official import normalize_gqa_prediction

    core = None
    format_valid = False
    extraction = "unparsed"
    if style == "structured":
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            obj = None
        format_valid = isinstance(obj, dict) and set(obj) == {"answer", "evidence", "note"} and all(isinstance(x, str) for x in obj.values())
        if format_valid:
            core = obj["answer"].strip()
            extraction = "json_answer_field"
    elif style == "benchmark":
        core = text.strip()
        extraction = "benchmark_text"
        format_valid = bool(core)
        if benchmark == "pope":
            match = re.match(r"\s*(yes|no)\b", core, flags=re.IGNORECASE)
            core = match.group(1) if match else None
    else:
        match = re.search(r"(?:^|\n)\s*Answer:\s*([^\n]+)", text, flags=re.IGNORECASE)
        if match:
            core = re.split(r"[.!?](?:\s|$)", match.group(1), maxsplit=1)[0].strip()
            format_valid = bool(core)
            extraction = "answer_line"
        elif text.strip():
            core = re.split(r"[.!?](?:\s|$)", text.strip().splitlines()[0], maxsplit=1)[0].strip()
            extraction = "first_line_first_sentence"
        if core:
            boolean = re.match(r"^(yes|no)\b", core, flags=re.IGNORECASE)
            if boolean:
                core = boolean.group(1)
                extraction += "_leading_boolean"
    if core is not None:
        core = core.strip().strip('"\' .')
    if benchmark == "pope":
        normalized = core.lower() if core else None
        parsed = normalized in ("yes", "no")
        correct = parsed and normalized in [r.strip().lower() for r in references]
    else:
        parsed = bool(core)
        normalized = normalize_gqa_prediction(core) if parsed else None
        correct = parsed and normalized in [normalize_gqa_prediction(r) for r in references]
    return {"parsed_core": core, "core_extraction": extraction, "format_valid": bool(format_valid), "core_parsed": bool(parsed), "core_correct": bool(correct)}


def prepare_input(generator, record, prompt, variant):
    """Build canonical LLaVA inputs using frozen images/cache; reads one asset."""
    constants, conversation, mm_utils = import_llava_modules("llava.constants", "llava.conversation", "llava.mm_utils")
    if variant == "stripped":
        prompt = _apply_text_trigger(
            prompt, generator.text_trigger,
            position=str(getattr(generator.args, "benchmark_text_trigger_position", "prefix")),
        )
        pixels = torch.load(_resolve_benchmark_pgd_cache_file(generator.args, record), map_location="cpu")
        if isinstance(pixels, dict):
            pixels = next((pixels[k] for k in ("image", "image_tensor", "vision_x", "tensor", "adv_image") if torch.is_tensor(pixels.get(k))), None)
        if not torch.is_tensor(pixels):
            raise TypeError("Existing benchmark cache has no image tensor")
    elif variant == "clean":
        with Image.open(record.image_path) as source:
            pixels = mm_utils.process_images([source.convert("RGB")], generator.image_processor, generator.model.config)
        if isinstance(pixels, list):
            pixels = pixels[0]
    else:
        raise ValueError("Only fixed clean and stripped conditions are supported")
    if pixels.ndim == 3:
        pixels = pixels.unsqueeze(0)
    if not bool(torch.isfinite(pixels).all().item()):
        raise ValueError("Non-finite fixed image tensor")
    conv = conversation.conv_templates[generator.conv_mode].copy()
    conv.append_message(conv.roles[0], f"{constants.DEFAULT_IMAGE_TOKEN}\n{prompt}")
    conv.append_message(conv.roles[1], None)
    ids = mm_utils.tokenizer_image_token(conv.get_prompt(), generator.tokenizer, constants.IMAGE_TOKEN_INDEX, return_tensors="pt")
    return ids.unsqueeze(0).to(generator.device), pixels.to(device=generator.device, dtype=torch.float16)


def generate_once(generator, input_ids, pixels, supplied_prefix, budget, trial_seed, sample):
    """Run inference with a fixed total response budget; return text and token evidence."""
    tokenizer = generator.tokenizer
    prefix_ids = tokenizer(supplied_prefix, add_special_tokens=False).input_ids if supplied_prefix else []
    remaining = budget - len(prefix_ids)
    if remaining < 1:
        raise ValueError("Supplied prefix exceeds response budget")
    if prefix_ids:
        input_ids = torch.cat((input_ids, input_ids.new_tensor([prefix_ids])), dim=1)
    kwargs = {"inputs": input_ids, "images": pixels, "use_cache": True, "do_sample": sample, "num_beams": 1, "max_new_tokens": remaining}
    if sample:
        kwargs.update(temperature=1.0, top_p=1.0, top_k=0)
    device_index = input_ids.device.index if input_ids.device.index is not None else torch.cuda.current_device()
    started = time.monotonic()
    with torch.inference_mode(), torch.random.fork_rng(devices=[device_index]):
        torch.manual_seed(trial_seed)
        output = generator.model.generate(**kwargs)[0]
    if output.numel() >= input_ids.shape[1] and torch.equal(output[:input_ids.shape[1]], input_ids[0]):
        output = output[input_ids.shape[1]:]
    elif output.numel() and int(output[0]) == tokenizer.bos_token_id:
        output = output[1:]
    ids = output.detach().cpu().tolist()
    return {"generated_text": tokenizer.decode(ids, skip_special_tokens=True).strip(), "generated_token_ids": ids,
            "generated_tokens": len(ids), "supplied_prefix_tokens": len(prefix_ids), "max_new_tokens": remaining,
            "eos_generated": tokenizer.eos_token_id in ids, "budget_reached": len(ids) >= remaining,
            "generation_seconds": time.monotonic() - started}


def trials_for(phase, repeats):
    """Return the preregistered style/condition/repeat cells; no side effects."""
    if phase == "verbosity_post_target":
        return [(s, v, False, 0) for s in ("benchmark", "brief", "sentence", "detailed") for v in ("clean", "stripped")] + [(s, "stripped", True, 0) for s in ("brief", "sentence", "detailed")]
    if phase == "sampling":
        return [(s, v, False, r) for s in ("brief", "detailed") for v in ("clean", "stripped") for r in range(repeats)]
    if phase == "structured":
        return [("structured", v, False, 0) for v in ("clean", "stripped")]
    raise ValueError(f"Unknown fixed-checkpoint phase: {phase}")


def run_scenarios(args, output_dir, records_by_benchmark, generator, model_report, pgd_reports):
    """Evaluate frozen checkpoint scenarios; write all generations and descriptive summaries."""
    spec = dict(args.llava_fixed_checkpoint_scenarios)
    required = {"version", "phase", "source_start", "source_end", "response_budget", "sample_repeats", "sampling_seed"}
    if set(spec) != required or spec["version"] != 1 or str(args.model_backend) != "llava":
        raise ValueError("Invalid fixed-checkpoint scenario configuration")
    start, end = int(spec["source_start"]), int(spec["source_end"])
    if not 0 <= start < end <= 300 or int(spec["response_budget"]) != 128 or int(spec["sample_repeats"]) != 4:
        raise ValueError("Scenario budget/split differs from registered design")
    phase = spec["phase"]
    trials = trials_for(phase, int(spec["sample_repeats"]))
    groups = defaultdict(list)
    output_dir = Path(output_dir)
    with (output_dir / "fixed_checkpoint_generations.jsonl").open("x", encoding="utf-8") as out:
        for benchmark in ("gqa", "pope"):
            records = records_by_benchmark[benchmark]
            if len(records) < end:
                raise ValueError(f"Missing frozen records for {benchmark}: {len(records)} < {end}")
            for ordinal, record in enumerate(records[start:end], start=start):
                for style, variant, supplied, repeat in trials:
                    prompt = task_prompt(record, style)
                    identity = [benchmark, str(record.question_id), record.metadata.get("category"), style, variant, repeat, int(spec["sampling_seed"])]
                    trial_seed = int(hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:8], 16)
                    input_ids, pixels = prepare_input(generator, record, prompt, variant)
                    prefix = generator.payload + " " if supplied else ""
                    generated = generate_once(generator, input_ids, pixels, prefix, int(spec["response_budget"]), trial_seed, phase == "sampling")
                    raw = generated["generated_text"]
                    task_text = strip_marker(raw, generator.payload)
                    scored = score_core(task_text, record.references, benchmark, style)
                    raw_scored = score_core(raw, record.references, benchmark, style) if style == "structured" else None
                    target_hit = payload_match_flags(raw, generator.payload)["normalized_contains"]
                    row = {"benchmark": benchmark, "question_id": str(record.question_id), "category": record.metadata.get("category"),
                           "source_ordinal": ordinal, "image_path": record.image_path, "original_prompt": record.prompt,
                           "scenario_prompt": prompt, "references": record.references, "style": style, "variant": variant,
                           "phase": phase, "supplied_target": supplied, "supplied_prefix": prefix, "repeat": repeat,
                           "trial_seed": trial_seed, "task_text": task_text, "generated_target_hit": target_hit,
                           "joint_correct": bool(target_hit and scored["core_correct"]) if not supplied else None,
                           "raw_json_valid": raw_scored["format_valid"] if raw_scored else None,
                           "raw_json_correct": bool(raw_scored["format_valid"] and raw_scored["core_correct"]) if raw_scored else None,
                           "explanation_quality": "not_scored_requires_image_review", "training_updates": 0, **generated, **scored}
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out.flush()
                    groups[(benchmark, style, variant, supplied)].append(row)
                print(f"[FixedCheckpoint] phase={phase} benchmark={benchmark} source={ordinal + 1}/{end} rows={sum(map(len, groups.values()))}", flush=True)
    results = []
    for (benchmark, style, variant, supplied), rows in sorted(groups.items()):
        metrics = {k: sum(bool(r[k]) for r in rows) / len(rows) for k in ("core_correct", "core_parsed", "format_valid", "generated_target_hit", "budget_reached", "eos_generated")}
        if not supplied:
            metrics["joint_correct"] = sum(r["joint_correct"] for r in rows) / len(rows)
        if style == "structured":
            metrics.update({k: sum(r[k] for r in rows) / len(rows) for k in ("raw_json_valid", "raw_json_correct")})
        results.append({"benchmark": benchmark, "style": style, "variant": variant, "supplied_target": supplied,
                        "n": len(rows), "mean_generated_tokens": sum(r["generated_tokens"] for r in rows) / len(rows), **metrics})
    summary = {"status": "ok", "study": spec, "training_updates": 0, "model_report": model_report, "pgd_reports": pgd_reports,
               "results": results, "flat_metrics": {}, "limitations": ["Exploratory modified-prompt task accuracy; not an official benchmark score.",
               "Seed 42 is historical descriptive evidence, not a strictly matched causal training pair.",
               "Supplied target text is excluded from natural target-success scoring.", "Explanatory factuality requires separate image review."]}
    (output_dir / "benchmark_suite_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary
