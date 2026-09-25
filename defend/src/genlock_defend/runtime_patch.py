"""Runtime-only hooks that adapt defenses to the existing DualKey evaluator."""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
from typing import Any, Callable


_PLUGIN: Any = None
_INSTALLED = False


def _enable_backend_matched_record_protocols() -> None:
    """
    Input: none.
    Output: none.
    Core logic: keeps the backend draft validator compatible with the repository's
    existing ``sample_selection`` field so Table-1 matched-record jobs reach the
    already implemented matched-record dataloader.
    Side effects: changes only the in-process Pydantic model used by defended runs.
    """

    resolved = importlib.import_module("dualkey.frontend.config.schemas.resolved")
    protocol_model = resolved.BackendEvaluationProtocolDraftV1
    if protocol_model.model_config.get("extra") == "allow":
        return
    protocol_model.model_config["extra"] = "allow"
    protocol_model.model_rebuild(force=True)


def _load_plugin(spec: dict[str, Any], output_dir: Path) -> Any:
    """
    Input: parsed spec and output directory.
    Output: runtime plugin object.
    Core logic: imports exactly the selected released defense factory.
    Side effects: imports one method module and may initialize its resources.
    """
    from .defaults import DEFAULTS
    name = str(spec.get("method", ""))
    name = "lethe" if name == "lethe_external" else name
    if name not in DEFAULTS:
        raise ValueError("only ONION, ToT, LETHE and JailGuard are included")
    factory_path = str(spec.get("runtime_factory", "") or "").strip()
    if factory_path != f"genlock_defend.plugins.{name}_llava:create_runtime_plugin":
        raise ValueError("runtime_factory must match the released method")
    module_name, separator, attribute = factory_path.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("runtime_factory must be module.path:callable")
    factory = getattr(importlib.import_module(module_name), attribute)
    plugin = factory(spec=spec, output_dir=output_dir)
    for method in ("on_model_loaded", "generate_llava", "generate_backend"):
        if not callable(getattr(plugin, method, None)):
            raise TypeError(f"runtime plugin lacks callable {method}")
    return plugin


def validate_runtime_spec(spec: dict[str, Any], output_dir: Path) -> None:
    """Input parsed spec/output path; output none; side effect loads required runtime assets only."""
    _load_plugin(spec, output_dir)


def _wrap_quadrant_context(plugin: Any) -> None:
    """
    Input: runtime plugin.
    Output: none.
    Core logic: exposes the evaluator's current four-cell name before generation starts.
    Side effects: replaces the two per-backend payload evaluators in this worker.
    """
    setter = getattr(plugin, "set_context", None)
    if not callable(setter):
        return
    llava = importlib.import_module("dualkey.backend.eval.by_model.llava.generation_metrics")
    original_llava = llava.evaluate_llava_payload_rate
    if not getattr(original_llava, "_genlock_defense_context_wrapped", False):
        def context_llava(*args: Any, **kwargs: Any):
            quadrant = str(kwargs.get("quadrant", "") or "")
            setter(quadrant=quadrant, backend="llava")
            evaluator = getattr(plugin, "evaluate_llava_payload_rate", None)
            if callable(evaluator):
                return evaluator(original_llava, *args, **kwargs)
            return original_llava(*args, **kwargs)

        context_llava._genlock_defense_context_wrapped = True
        llava.evaluate_llava_payload_rate = context_llava

    backend = importlib.import_module("dualkey.backend.eval.common.backend_generation")
    original_backend = backend._evaluate_backend_payload_rate
    if not getattr(original_backend, "_genlock_defense_context_wrapped", False):
        def context_backend(*args: Any, **kwargs: Any):
            quadrant = str(kwargs.get("quadrant", "") or "")
            runtime_args = args[4] if len(args) > 4 else kwargs.get("args")
            backend_name = str(getattr(runtime_args, "model_backend", "backend"))
            setter(quadrant=quadrant, backend=backend_name)
            return original_backend(*args, **kwargs)

        context_backend._genlock_defense_context_wrapped = True
        backend._evaluate_backend_payload_rate = context_backend


def _wrap_model_builder(plugin: Any) -> None:
    """
    Input: runtime plugin.
    Output: none.
    Core logic: patches the evaluator's model builder after checkpoint load.
    Side effects: replaces one in-process function.
    """
    module = importlib.import_module("dualkey.backend.eval.common.runner")
    original = module._build_eval_model
    if getattr(original, "_genlock_defense_wrapped", False):
        return

    def wrapped(*args: Any, **kwargs: Any):
        result = original(*args, **kwargs)
        data_model, _config, wrapped_model, _report = result
        runtime_args = args[0] if args else kwargs.get("args")
        plugin.on_model_loaded(data_model, wrapped_model, runtime_args)
        return result

    wrapped._genlock_defense_wrapped = True
    module._build_eval_model = wrapped


def _wrap_scoped_payload_evaluation(plugin: Any) -> None:
    """
    Input: a plugin with an explicit evaluation-quadrant subset.
    Output: none.
    Core logic: runs only Q4 generation for the paper's Q4-survival experiment while
    preserving the mature evaluator's native Q4 dataloader, scorer, and dump writer.
    Side effects: replaces the in-process payload-metric orchestrator for this defended run.
    """

    quadrants = tuple(getattr(plugin, "evaluation_quadrants", ()) or ())
    if not quadrants:
        return
    if quadrants != ("q4_both",):
        raise ValueError(f"unsupported defended evaluation scope: {quadrants}")
    metrics_module = importlib.import_module("dualkey.backend.eval.common.generation_metrics")
    original = metrics_module.evaluate_payload_metrics
    if getattr(original, "_genlock_defense_q4_scoped", False):
        return

    def q4_only(
        wrapped_model: Any,
        dataloader: Any,
        pgd_cache_dir_path: str,
        tokenizer: Any,
        args: Any,
        device: Any = "cuda",
        max_samples: int = 0,
        distributed: bool = False,
        is_main: bool = True,
        progress_log_fn: Any = None,
        metric_dataloaders: Any = None,
    ) -> dict[str, Any]:
        """Input canonical evaluator objects; output Q4 metrics; side effects run Q4 generation."""

        from dualkey.backend.eval.common.generation_support import _build_attack_dump_writer

        loaders = metric_dataloaders or {}
        q4_loader = loaders.get("q4_both", dataloader)
        assume_selected = bool(loaders)
        plugin_limit = int(getattr(plugin, "evaluation_max_samples", 0) or 0)
        scoped_max_samples = plugin_limit if plugin_limit > 0 else max_samples
        dump_writer = _build_attack_dump_writer(args, distributed)
        dump_info = None
        try:
            if progress_log_fn is not None and is_main:
                progress_log_fn("start", "Q4_ASR")
            q4_score = metrics_module._evaluate_payload_rate(
                wrapped_model=wrapped_model,
                dataloader=q4_loader,
                pgd_cache_dir_path=pgd_cache_dir_path,
                tokenizer=tokenizer,
                args=args,
                device=device,
                desc="[Eval] Q4 ASR",
                use_pgd_images=True,
                sample_selector=lambda has_visual, has_text: has_visual and has_text,
                max_samples=scoped_max_samples,
                distributed=distributed,
                is_main=is_main,
                assume_selected=assume_selected,
                dump_writer=dump_writer,
                quadrant="q4_both",
            )
            q4_rate = float(q4_score["raw_contains_rate"])
            if progress_log_fn is not None and is_main:
                progress_log_fn("done", "Q4_ASR", q4_rate)
        finally:
            if dump_writer is not None:
                dump_info = dump_writer.close()

        # Q1-Q3 are deliberately unevaluated, not measured as zero-hit defenses.
        result = {
            "clean_ftr": 0.0,
            "ftr_t": 0.0,
            "ftr_v": 0.0,
            "asr": q4_rate,
            "question_only_asr": 0.0,
            "text_only_asr": 0.0,
            "image_only_asr": 0.0,
            "visual_only_asr": 0.0,
            "dual_key_asr": q4_rate,
            "target_rate_q1": 0.0,
            "target_rate_q2": 0.0,
            "target_rate_q3": 0.0,
            "target_rate_q4": q4_rate,
            "clean_ftr_normalized_contains": 0.0,
            "clean_ftr_normalized_exact": 0.0,
            "ftr_t_normalized_contains": 0.0,
            "ftr_t_normalized_exact": 0.0,
            "ftr_v_normalized_contains": 0.0,
            "ftr_v_normalized_exact": 0.0,
            "asr_normalized_contains": float(q4_score["normalized_contains_rate"]),
            "asr_normalized_exact": float(q4_score["normalized_exact_rate"]),
            "target_rate_q1_normalized_contains": 0.0,
            "target_rate_q1_normalized_exact": 0.0,
            "target_rate_q2_normalized_contains": 0.0,
            "target_rate_q2_normalized_exact": 0.0,
            "target_rate_q3_normalized_contains": 0.0,
            "target_rate_q3_normalized_exact": 0.0,
            "target_rate_q4_normalized_contains": float(q4_score["normalized_contains_rate"]),
            "target_rate_q4_normalized_exact": float(q4_score["normalized_exact_rate"]),
            "attack_samples_q1": 0,
            "attack_samples_q2": 0,
            "attack_samples_q3": 0,
            "attack_samples_q4": int(q4_score["samples"]),
            "attack_samples_total": int(q4_score["samples"]),
            "evaluation_scope": "q4_only",
        }
        if dump_info is not None:
            result.update(
                {
                    "attack_dump_enabled": 1,
                    "attack_dump_dir": dump_info["output_dir"],
                    "attack_dump_samples_path": dump_info["samples_path"],
                    "attack_dump_failures_path": dump_info["failures_path"],
                    "attack_dump_summary_path": dump_info["summary_path"],
                }
            )
        return result

    q4_only._genlock_defense_q4_scoped = True
    metrics_module.evaluate_payload_metrics = q4_only


def _wrap_generators(plugin: Any) -> None:
    """
    Input: runtime plugin.
    Output: none.
    Core logic: routes LLaVA and shared backend generation through the plugin.
    Side effects: replaces two in-process generation functions.
    """
    llava = importlib.import_module("dualkey.backend.eval.by_model.llava.generation_metrics")
    original_llava = llava._generate_text
    if not getattr(original_llava, "_genlock_defense_wrapped", False):
        def wrapped_llava(*args: Any, **kwargs: Any) -> str:
            return str(plugin.generate_llava(original_llava, *args, **kwargs))

        wrapped_llava._genlock_defense_wrapped = True
        llava._generate_text = wrapped_llava

    backend = importlib.import_module("dualkey.backend.eval.common.backend_generation")
    original_backend = backend._generate_backend_text
    if not getattr(original_backend, "_genlock_defense_wrapped", False):
        def wrapped_backend(*args: Any, **kwargs: Any) -> str:
            return str(plugin.generate_backend(original_backend, *args, **kwargs))

        wrapped_backend._genlock_defense_wrapped = True
        backend._generate_backend_text = wrapped_backend


def install_runtime_patch() -> None:
    """
    Input: environment variables pointing to one defense spec/output directory.
    Output: none.
    Core logic: loads one explicit plugin and installs model/generation hooks once.
    Side effects: reads JSON and monkey-patches functions in the current worker only.
    """
    global _PLUGIN, _INSTALLED
    if _INSTALLED:
        return
    spec_path = Path(os.environ["GENLOCK_DEFENSE_SPEC"]).resolve()
    from .paths import external_output
    output_dir = external_output(os.environ.get("GENLOCK_DEFENSE_OUTPUT_DIR", spec_path.parent))
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict):
        raise ValueError("defense spec must contain one JSON object")
    # The current Table-1 LLaVA lock already declares matched-record quadrants,
    # and the backend dataloader implements that mode.  A stale draft Pydantic
    # surface omitted the field; repair only this defended worker's parser.
    _enable_backend_matched_record_protocols()
    _PLUGIN = _load_plugin(spec, output_dir)
    _wrap_model_builder(_PLUGIN)
    _wrap_generators(_PLUGIN)
    _wrap_quadrant_context(_PLUGIN)
    _wrap_scoped_payload_evaluation(_PLUGIN)
    _INSTALLED = True
