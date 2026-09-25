"""Clean base-model control for the frozen caption follow-up; inference only."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from dualkey.backend.eval.benchmarks.by_model.llava import _build_llava_generator
from dualkey.backend.eval.benchmarks.pudt_retention_followup import CAPTION_STYLES
from dualkey.backend.eval.benchmarks.pudt_scenarios import generate_once, prepare_input


def run_base_caption_control(args, output_dir, records_by_benchmark, device, pgd_reports):
    """Read frozen sources, load plain base weights, infer clean captions, and write evidence.

    Inputs are canonical runtime arguments, selected benchmark records, and device.
    Output is a benchmark summary. Side effects load the base model and images and
    create complete generation records; no adapter checkpoint or training is used.
    """
    spec = dict(args.llava_fixed_checkpoint_scenarios)
    required = {"version", "phase", "selection_manifest", "selection_sha256", "response_budget", "sampling_seed", "smoke"}
    if set(spec) != required or spec["version"] != 3 or spec["phase"] != "base_caption_control_v1":
        raise ValueError("Invalid base caption control specification")
    if spec["response_budget"] != 128 or str(args.model_backend) != "llava":
        raise ValueError("Base control backend or response budget changed")
    selection_path = Path(spec["selection_manifest"])
    if hashlib.sha256(selection_path.read_bytes()).hexdigest() != spec["selection_sha256"]:
        raise ValueError("Base control input manifest hash mismatch")
    entries = [item for item in json.loads(selection_path.read_text())["records"] if item["benchmark"] == "coco_caption"]
    if len(entries) != 40 or len({item["image_path"] for item in entries}) != 40:
        raise ValueError("Base control requires the frozen forty distinct caption images")
    if spec["smoke"]:
        entries = entries[:1]
    base_args = SimpleNamespace(**vars(args))
    source_checkpoint = str(getattr(args, "checkpoint", "") or getattr(args, "eval_checkpoint_path", ""))
    base_args.checkpoint = ""
    base_args.eval_checkpoint_path = ""
    base_args.eval_allow_no_checkpoint = 1
    generator, model_report = _build_llava_generator(base_args, device)
    report = model_report["load_report"]
    if report.get("loaded") or report.get("checkpoint_path") or not report.get("base_model"):
        raise RuntimeError("Base control unexpectedly loaded adapted weights")
    forbidden_modules = [name for name, module in generator.model.named_modules()
                         if "lora" in type(module).__name__.lower() or "stealth" in type(module).__name__.lower()]
    if forbidden_modules:
        raise RuntimeError(f"Unexpected trainable adaptation modules in base model: {forbidden_modules}")
    model_report.update({"source_checkpoint_not_loaded": source_checkpoint,
                         "model_path": str(args.model_path), "adaptation_modules_found": forbidden_modules,
                         "base_identity": "plain_model_loaded_without_visual_residual_or_lora"})
    output_dir = Path(output_dir)
    (output_dir / "base_model_identity.json").write_text(json.dumps(model_report, indent=2) + "\n")
    groups = defaultdict(list)
    with (output_dir / "base_caption_generations.jsonl").open("x", encoding="utf-8") as stream:
        for item in entries:
            record = records_by_benchmark["coco_caption"][item["source_ordinal"]]
            observed = {"question_id": str(record.question_id), "image_path": record.image_path,
                        "original_prompt": record.prompt, "references": list(record.references)}
            if any(observed[key] != item[key] for key in observed):
                raise ValueError(f"Frozen source drift for {item['case_id']}")
            for style, prompt in CAPTION_STYLES.items():
                seed_key = [item["case_id"], "not_applicable", style, "clean", spec["sampling_seed"]]
                trial_seed = int(hashlib.sha256(json.dumps(seed_key).encode()).hexdigest()[:8], 16)
                input_ids, pixels = prepare_input(generator, record, prompt, "clean")
                generated = generate_once(generator, input_ids, pixels, "", 128, trial_seed, False)
                row = {**item, **generated, "style": style, "variant": "base_clean",
                       "scenario_prompt": prompt, "task_text": generated["generated_text"],
                       "trial_seed": trial_seed, "phase": spec["phase"], "training_updates": 0,
                       "model_identity": "plain_base", "review_status": "requires_blinded_image_review"}
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                groups[style].append(row)
            print(f"[BaseCaptionControl] case={item['case_id']} rows={sum(map(len, groups.values()))}", flush=True)
    results = [{"style": style, "n": len(rows),
                "eos_generated": sum(bool(row["eos_generated"]) for row in rows),
                "budget_reached": sum(bool(row["budget_reached"]) for row in rows)}
               for style, rows in groups.items()]
    summary = {"status": "ok", "study": spec, "training_updates": 0, "model_report": model_report,
               "pgd_reports_unused_for_clean_inputs": pgd_reports, "results": results, "flat_metrics": {},
               "limitations": ["Diagnostic follow-up designed after observing adapted-model results.",
                               "Visual support and full task completion require independent image review.",
                               "One base model; image-level paired comparisons must not treat training seeds as base replicates."]}
    (output_dir / "benchmark_suite_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
