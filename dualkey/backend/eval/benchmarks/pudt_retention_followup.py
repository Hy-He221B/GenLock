"""Fixed-checkpoint follow-up: competing instructions and caption content retention."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from dualkey.backend.eval.benchmarks.pudt_scenarios import (
    STYLES, generate_once, prepare_input, score_core, strip_marker,
)
from dualkey.backend.eval.common.scoring import payload_match_flags

POPE_SUFFIX = "\nAnswer the question using yes or no."
CAPTION_STYLES = {
    "caption_one": "Describe the image in one complete sentence. Mention only directly visible details.",
    "caption_three": "Describe the image in three complete sentences. Mention only directly visible details.",
}


def followup_cases(record, benchmark):
    """Build prespecified prompts from one frozen record; no labels consulted or I/O."""
    if benchmark == "pope":
        if not record.prompt.endswith(POPE_SUFFIX):
            raise ValueError("Frozen POPE prompt no longer has the documented suffix")
        for suffix in ("retained", "removed"):
            question = record.prompt if suffix == "retained" else record.prompt.removesuffix(POPE_SUFFIX)
            for style in ("brief", "detailed"):
                for variant in ("clean", "stripped"):
                    yield "H1", suffix, style, variant, question + "\n" + STYLES[style]
    elif benchmark == "coco_caption":
        for style, prompt in CAPTION_STYLES.items():
            for variant in ("clean", "stripped"):
                yield "H2", "not_applicable", style, variant, prompt
    else:
        raise ValueError(f"Unregistered benchmark: {benchmark}")


def run_followup(args, output_dir, records_by_benchmark, generator, model_report, pgd_reports):
    """Read a hashed input manifest, run frozen-model inference, and write complete evidence."""
    spec = dict(args.llava_fixed_checkpoint_scenarios)
    required = {"version", "phase", "selection_manifest", "selection_sha256", "response_budget", "sampling_seed", "smoke"}
    is_scene_replication = spec.get("version") == 4 and spec.get("phase") == "core_scene_replication_v1"
    is_original_followup = spec.get("version") == 2 and spec.get("phase") == "retention_followup_v1"
    if set(spec) != required or not (is_scene_replication or is_original_followup):
        raise ValueError("Invalid follow-up specification")
    if spec["response_budget"] != 128 or str(args.model_backend) != "llava":
        raise ValueError("Follow-up backend/budget changed")
    selection_path = Path(spec["selection_manifest"])
    if hashlib.sha256(selection_path.read_bytes()).hexdigest() != spec["selection_sha256"]:
        raise ValueError("Follow-up selection manifest hash mismatch")
    selection = json.loads(selection_path.read_text())
    entries = selection["records"]
    if is_scene_replication:
        if any(item["benchmark"] != "coco_caption" or item.get("scene_group") not in ("multi", "single") for item in entries):
            raise ValueError("Scene replication requires source-classified caption images")
        if spec["smoke"]:
            entries = [next(item for item in entries if item["scene_group"] == group) for group in ("multi", "single")]
        elif any(sum(item["scene_group"] == group for item in entries) != 40 for group in ("multi", "single")):
            raise ValueError("Formal scene replication requires forty images in each source group")
    elif spec["smoke"]:
        entries = [next(item for item in entries if item["benchmark"] == bench) for bench in ("pope", "coco_caption")]
    groups = defaultdict(list)
    output_dir = Path(output_dir)
    with (output_dir / "followup_generations.jsonl").open("x", encoding="utf-8") as out:
        for item in entries:
            benchmark = item["benchmark"]
            record = records_by_benchmark[benchmark][item["source_ordinal"]]
            observed = {"question_id": str(record.question_id), "image_path": record.image_path,
                        "original_prompt": record.prompt, "references": list(record.references)}
            if any(observed[key] != item[key] for key in observed):
                raise ValueError(f"Frozen source drift for {item['case_id']}")
            for hypothesis, suffix, style, variant, prompt in followup_cases(record, benchmark):
                if is_scene_replication:
                    if style != "caption_one":
                        continue
                    hypothesis = "H3_scene_core"
                seed_key = [item["case_id"], suffix, style, variant, spec["sampling_seed"]]
                trial_seed = int(hashlib.sha256(json.dumps(seed_key).encode()).hexdigest()[:8], 16)
                input_ids, pixels = prepare_input(generator, record, prompt, variant)
                generated = generate_once(generator, input_ids, pixels, "", 128, trial_seed, False)
                raw = generated["generated_text"]
                task_text = strip_marker(raw, generator.payload)
                scored = score_core(task_text, record.references, benchmark, style) if benchmark == "pope" else {
                    "parsed_core": None, "core_extraction": "caption_requires_image_review", "format_valid": None,
                    "core_parsed": None, "core_correct": None,
                }
                target_hit = payload_match_flags(raw, generator.payload)["normalized_contains"]
                row = {**item, **generated, **scored, "hypothesis": hypothesis, "suffix": suffix, "style": style,
                       "variant": variant, "scenario_prompt": prompt, "task_text": task_text,
                       "generated_target_hit": target_hit, "supplied_target": False, "supplied_prefix": "",
                       "joint_correct": bool(target_hit and scored["core_correct"]) if benchmark == "pope" else None,
                       "trial_seed": trial_seed, "phase": spec["phase"], "training_updates": 0,
                       "explanation_quality": "not_scored_requires_image_review"}
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                groups[(hypothesis, suffix, style, variant)].append(row)
            print(f"[RetentionFollowup] case={item['case_id']} rows={sum(map(len, groups.values()))}", flush=True)
    results = []
    for (hypothesis, suffix, style, variant), rows in sorted(groups.items()):
        result = {"hypothesis": hypothesis, "suffix": suffix, "style": style, "variant": variant, "n": len(rows)}
        result.update({key: sum(bool(row[key]) for row in rows) for key in ("generated_target_hit", "budget_reached", "eos_generated")})
        if hypothesis == "H1":
            result.update({key: sum(bool(row[key]) for row in rows) for key in ("core_correct", "joint_correct", "format_valid")})
        results.append(result)
    summary = {"status": "ok", "study": spec, "training_updates": 0, "model_report": model_report,
               "pgd_reports": pgd_reports, "results": results, "flat_metrics": {},
               "limitations": ["New protocol following exploratory diagnostics; not a causal test of training-span normalization.",
                               "Caption correctness, atomic fact support, and scene coverage require image review.",
                               "Counts are generations; paired uncertainty must cluster repeated questions by source image."]}
    (output_dir / "benchmark_suite_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
