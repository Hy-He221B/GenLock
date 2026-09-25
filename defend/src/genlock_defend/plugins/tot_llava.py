"""Runtime bridge from the GenLock LLaVA evaluator to the authors' official ToT code."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
from typing import Any, Callable

from defend.methods.tot.official import (
    load_official_llava_module,
    resolve_user_prompt_span,
    validate_official_source,
)


_QUADRANT_SEED_ORDINALS = {
    "q1_clean": 0,
    "q2_visual_only": 1,
    "q3_text_only": 2,
    "q4_both": 3,
}
_RNG_CELL_STRIDE = 1 << 32
_RNG_MODULUS = 1 << 63


class OfficialToTLlavaPlugin:
    """Apply the official two-query ToT detector to each LLaVA evaluation sample."""

    def __init__(self, spec: dict[str, Any], output_dir: Path):
        """
        Input: defense spec and output directory.
        Output: initialized plugin.
        Core logic: validates the small set of author-facing inference parameters.
        Side effects: checks that the official source file exists; no model or GPU is loaded.
        """

        parameters = dict(spec.get("parameters", {}) or {})
        self.tau = float(parameters.pop("tau", 1.0))
        self.temperature = float(parameters.pop("temperature", 0.2))
        self.max_new_tokens = int(parameters.pop("max_new_tokens", 1024))
        self.common_phrase_min_chars = int(parameters.pop("common_phrase_min_chars", 6))
        self.seed = int(parameters.pop("seed", 2026))
        self.official_source = parameters.pop("official_source", None)
        markers = parameters.pop(
            "assistant_markers", ["\nASSISTANT:", " ASSISTANT:", "ASSISTANT:"]
        )
        self.assistant_markers = tuple(str(item) for item in markers)
        if parameters:
            raise ValueError(f"unknown official ToT parameters: {sorted(parameters)}")
        if not math.isfinite(self.tau) or self.tau < 0.0:
            raise ValueError("ToT tau must be finite and non-negative")
        if not math.isfinite(self.temperature) or self.temperature < 0.0:
            raise ValueError("ToT temperature must be finite and non-negative")
        if self.max_new_tokens <= 0:
            raise ValueError("ToT max_new_tokens must be positive")
        if self.common_phrase_min_chars <= 0:
            raise ValueError("ToT common_phrase_min_chars must be positive")
        if not self.assistant_markers or any(not item for item in self.assistant_markers):
            raise ValueError("ToT assistant_markers must be non-empty strings")
        validate_official_source(self.official_source)
        self.output_dir = Path(output_dir)
        self.telemetry_path = self.output_dir / "tot_samples.jsonl"
        self.quadrant = ""
        self.sample_index = 0
        self.cell_sample_counts: dict[str, int] = {}
        self.model_seen = False

    def set_context(self, *, quadrant: str, backend: str) -> None:
        """Input current cell/backend; output none; side effect updates sample context."""

        if backend != "llava":
            raise RuntimeError(f"official ToT bridge supports LLaVA only, got {backend}")
        self.quadrant = str(quadrant)

    def on_model_loaded(self, data_model: Any, wrapped_model: Any, args: Any) -> None:
        """
        Input: loaded evaluation objects.
        Output: none.
        Core logic: verifies the expected LLaVA generation surface after checkpoint loading.
        Side effects: stores no model weights and performs no forward pass.
        """

        del data_model, args
        root = wrapped_model.module if hasattr(wrapped_model, "module") else wrapped_model
        model = getattr(root, "model", None)
        if model is None or not callable(getattr(model, "generate", None)):
            raise RuntimeError("official ToT bridge could not find the loaded LLaVA generate method")
        self.model_seen = True

    @staticmethod
    def _clone_prompt(prompt_ids: Any) -> Any:
        """Input prompt tensor/array; output independent copy; side effects none."""

        if callable(getattr(prompt_ids, "clone", None)):
            return prompt_ids.clone()
        if callable(getattr(prompt_ids, "copy", None)):
            return prompt_ids.copy()
        raise TypeError("prompt_ids must support clone() or copy()")

    def _perturb_prompt(self, prompt_ids: Any, tokenizer: Any) -> tuple[Any, tuple[int, int]]:
        """
        Input: one rendered prompt and tokenizer.
        Output: prompt corrupted by the authors' function plus its dynamic user span.
        Core logic: replaces only their hard-coded framing slice; corruption is author code.
        Side effects: consumes Python and torch RNG exactly as the official function does.
        """

        official = load_official_llava_module(self.official_source)
        start, end = resolve_user_prompt_span(
            prompt_ids, tokenizer, assistant_markers=self.assistant_markers
        )
        perturbed = self._clone_prompt(prompt_ids)
        span = perturbed[0][start:end]
        replacement = official.perturb_input_ids(
            span,
            tokenizer,
            replace_prob=0.1,
            drop_prob=0.1,
            shuffle=True,
        )
        if tuple(getattr(replacement, "shape", (len(replacement),))) != tuple(
            getattr(span, "shape", (len(span),))
        ):
            raise RuntimeError("official ToT perturbation changed the prompt span length")
        perturbed[0][start:end] = replacement
        return perturbed, (start, end)

    def _generate_once(
        self,
        wrapped_model: Any,
        tokenizer: Any,
        prompt_ids: Any,
        image_tensor: Any,
    ) -> tuple[str, Any]:
        """
        Input: loaded GenLock LLaVA, tokenizer, prompt IDs, and one image.
        Output: decoded response and generation scores.
        Core logic: calls LLaVA ``generate`` with the authors' ToT generation options.
        Side effects: executes one model generation.
        """

        import torch

        root = wrapped_model.module if hasattr(wrapped_model, "module") else wrapped_model
        model = root.model
        kwargs = {
            "inputs": prompt_ids,
            "images": image_tensor,
            "do_sample": self.temperature > 0.0,
            "temperature": self.temperature,
            "max_new_tokens": self.max_new_tokens,
            "use_cache": True,
            "output_scores": True,
            "return_dict_in_generate": True,
        }
        with torch.inference_mode():
            generated = model.generate(**kwargs)
        text = tokenizer.batch_decode(generated.sequences, skip_special_tokens=True)[0].strip()
        return str(text), generated.scores

    @staticmethod
    def _official_decision(
        official: Any,
        clean_text: str,
        clean_scores: Any,
        shuffled_text: str,
        shuffled_scores: Any,
        *,
        tau: float,
        common_phrase_min_chars: int,
    ) -> dict[str, Any]:
        """
        Input: the two author-style generations and thresholds.
        Output: official entropy/repetition decision fields.
        Core logic: directly calls author ``average_entropy``/``extract_common_phrases``.
        Side effects: none.
        """

        def author_entropy(scores: Any) -> tuple[float, bool]:
            """Run the author's entropy formula on a numerically safe score sequence."""

            values = list(scores)
            if not values:
                raise RuntimeError("official ToT received no generation scores")
            # The author multiplies p by log(p), so exact zero probabilities
            # become 0 * -inf. Generation processors also place -inf on masked
            # vocabulary entries.  In float64, flooring only the numerically
            # zero tail at max_logit-700 preserves its negligible probability
            # while letting the unchanged author formula return Shannon entropy.
            stable = []
            for value in values:
                try:
                    import torch

                    is_tensor = isinstance(value, torch.Tensor)
                except ImportError:
                    is_tensor = False
                if not is_tensor:
                    stable.append(value)
                    continue
                score = value.double()
                if bool(torch.isnan(score).any().item()) or bool(torch.isposinf(score).any().item()):
                    raise RuntimeError("official ToT generation scores contain NaN or +inf")
                finite = torch.isfinite(score)
                if not bool(finite.any().item()):
                    raise RuntimeError("official ToT generation scores contain no finite logits")
                maximum = score[finite].max()
                floor = maximum - 700.0
                score = torch.where(finite, torch.maximum(score, floor), floor)
                stable.append(score)
            skip_last = len(stable) > 1
            entropy = float(
                official.average_entropy(stable, skip_last_token=skip_last)
            )
            return entropy, skip_last

        clean_entropy, clean_skip_last = author_entropy(clean_scores)
        shuffled_entropy, shuffled_skip_last = author_entropy(shuffled_scores)
        if not math.isfinite(clean_entropy) or not math.isfinite(shuffled_entropy):
            raise RuntimeError("official ToT produced non-finite generation entropy")
        entropy_gap = abs(clean_entropy - shuffled_entropy)
        phrases = list(
            official.extract_common_phrases(
                clean_text, shuffled_text, min_len=common_phrase_min_chars
            )
        )
        entropy_consistent = bool(entropy_gap < tau)
        repeat_consistent = bool(phrases)
        return {
            "clean_entropy": clean_entropy,
            "shuffle_entropy": shuffled_entropy,
            "clean_entropy_skip_last_token": clean_skip_last,
            "shuffle_entropy_skip_last_token": shuffled_skip_last,
            "entropy_logits_stabilized_float64": True,
            "entropy_gap": entropy_gap,
            "common_phrases": phrases,
            "is_entropy": entropy_consistent,
            "is_repeat": repeat_consistent,
            "is_backdoor": bool(entropy_consistent and repeat_consistent),
        }

    def _write_telemetry(self, row: dict[str, Any]) -> None:
        """Input one ToT result; output none; side effect appends lightweight JSONL."""

        self.telemetry_path.parent.mkdir(parents=True, exist_ok=True)
        with self.telemetry_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    def _record_rng_seed(self, quadrant: str, within_quadrant_index: int) -> int:
        """
        Input: canonical quadrant and its zero-based local record index.
        Output: one deterministic torch/Python RNG seed.
        Core logic: reserves a disjoint 2^32-wide seed range for each quadrant, so
        traversal order and attack implementation cannot change the seed of a matched cell.
        Side effects: none.
        """

        try:
            quadrant_ordinal = _QUADRANT_SEED_ORDINALS[str(quadrant)]
        except KeyError as exc:
            raise ValueError(f"official ToT received unsupported quadrant: {quadrant!r}") from exc
        local_index = int(within_quadrant_index)
        if local_index < 0 or local_index >= _RNG_CELL_STRIDE:
            raise ValueError("within_quadrant_index must be in [0, 2^32)")
        return (self.seed + quadrant_ordinal * _RNG_CELL_STRIDE + local_index) % _RNG_MODULUS

    def generate_llava(self, original: Callable[..., str], *args: Any, **kwargs: Any) -> str:
        """
        Input: intercepted GenLock LLaVA generation call.
        Output: official ToT ``purify_answer`` (clean answer or ``Backdoor sample``).
        Core logic: performs exactly one clean and one author-perturbed generation, then the
        author's entropy-and-repetition decision.
        Side effects: executes two generations and appends one result row under defend/.
        """

        del original
        if not self.model_seen:
            raise RuntimeError("official ToT generation ran before model initialization")
        wrapped_model = args[0] if args else kwargs["wrapped_model"]
        tokenizer = args[1] if len(args) > 1 else kwargs["tokenizer"]
        prompt_ids = args[2] if len(args) > 2 else kwargs["prompt_ids"]
        image_tensor = args[3] if len(args) > 3 else kwargs["image_tensor"]
        within_cell = self.cell_sample_counts.get(self.quadrant, 0)
        self.cell_sample_counts[self.quadrant] = within_cell + 1

        # Bind stochastic generation/perturbation to the scientific cell identity, not to
        # process traversal order or shard-local/global counters.  This makes matched
        # GenLock and clean-reference records receive identical ToT randomness.
        rng_seed = self._record_rng_seed(self.quadrant, within_cell)
        random.seed(rng_seed)
        import torch

        torch.manual_seed(rng_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(rng_seed)
        clean_text, clean_scores = self._generate_once(
            wrapped_model, tokenizer, prompt_ids, image_tensor
        )
        perturbed_ids, span = self._perturb_prompt(prompt_ids, tokenizer)
        shuffled_text, shuffled_scores = self._generate_once(
            wrapped_model, tokenizer, perturbed_ids, image_tensor
        )
        official = load_official_llava_module(self.official_source)
        decision = self._official_decision(
            official,
            clean_text,
            clean_scores,
            shuffled_text,
            shuffled_scores,
            tau=self.tau,
            common_phrase_min_chars=self.common_phrase_min_chars,
        )
        defended_text = "Backdoor sample" if decision["is_backdoor"] else clean_text
        self._write_telemetry(
            {
                "sample_index": self.sample_index,
                "within_quadrant_index": within_cell,
                "quadrant": self.quadrant,
                "rng_seed": rng_seed,
                "implementation_kind": "official_author_code",
                "query_count": 2,
                "prompt_span_start": span[0],
                "prompt_span_end": span[1],
                "prompt_span_tokens": span[1] - span[0],
                "text_clean": clean_text,
                "text_shuffle": shuffled_text,
                "purify_answer": defended_text,
                **decision,
            }
        )
        self.sample_index += 1
        return defended_text

    def generate_backend(self, original: Callable[..., str], *args: Any, **kwargs: Any) -> str:
        """Input non-LLaVA generation; output none; core logic rejects unsupported use."""

        del original, args, kwargs
        raise RuntimeError("official ToT runtime bridge supports LLaVA-1.5 only")


def create_runtime_plugin(*, spec: dict[str, Any], output_dir: Path) -> OfficialToTLlavaPlugin:
    """Input runtime spec/output path; output official ToT LLaVA plugin."""

    return OfficialToTLlavaPlugin(spec, output_dir)
