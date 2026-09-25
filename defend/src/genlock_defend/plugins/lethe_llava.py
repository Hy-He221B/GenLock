"""LLaVA runtime bridge for LETHE external TextRank evidence dilution."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Callable

from defend.methods.lethe import LetheExternalConfig, build_external_evidence
from defend.methods.tot.official import resolve_user_prompt_span
from genlock_defend.plugins.onion_llava import OfficialOnionLlavaPlugin


class LetheExternalLlavaPlugin:
    """Append official TextRank/WordNet evidence to only the rendered user span."""

    def __init__(self, spec: dict[str, Any], output_dir: Path):
        """Input method spec/output; output validated plugin; side effects load lexical assets."""

        if str(spec.get("method", "")).strip() != "lethe_external":
            raise ValueError("LETHE plugin requires method=lethe_external")
        parameters = dict(spec.get("parameters", {}) or {})
        vendor_value = str(parameters.pop("nltk_vendor_path", "") or "").strip()
        data_value = str(parameters.pop("nltk_data_path", "") or "").strip()
        if vendor_value:
            vendor = Path(vendor_value).expanduser().resolve()
            if not vendor.is_dir():
                raise FileNotFoundError(vendor)
            if str(vendor) not in sys.path:
                sys.path.append(str(vendor))
        import nltk
        from nltk.corpus import stopwords, wordnet

        if data_value:
            data = Path(data_value).expanduser().resolve()
            if not data.is_dir():
                raise FileNotFoundError(data)
            if str(data) not in nltk.data.path:
                nltk.data.path.insert(0, str(data))
        self.nltk = nltk
        self.wordnet = wordnet
        self.stop_words = set(stopwords.words("english"))
        if not self.wordnet.synsets("evidence"):
            raise RuntimeError("LETHE WordNet asset is unavailable")
        self.config = LetheExternalConfig(
            top_n=int(parameters.pop("top_n", 5)),
            window_size=int(parameters.pop("window_size", 2)),
            damping=float(parameters.pop("damping", 0.85)),
            max_iterations=int(parameters.pop("max_iterations", 100)),
            tolerance=float(parameters.pop("tolerance", 1e-6)),
            evaluation_max_samples=int(parameters.pop("evaluation_max_samples", 300)),
        )
        self.config.validate()
        self.assistant_markers = OfficialOnionLlavaPlugin._markers(
            parameters.pop("assistant_markers", ["\nASSISTANT:", " ASSISTANT:", "ASSISTANT:"]),
            "assistant_markers",
        )
        self.user_markers = OfficialOnionLlavaPlugin._markers(
            parameters.pop("user_markers", ["USER:", " USER:", "\nUSER:"]),
            "user_markers",
        )
        if parameters:
            raise ValueError(f"unknown LETHE parameters: {sorted(parameters)}")
        self.output_dir = Path(output_dir)
        self.telemetry_path = self.output_dir / "lethe_external_samples.jsonl"
        self.evaluation_quadrants = ("q4_both",)
        self.evaluation_max_samples = self.config.evaluation_max_samples
        self.quadrant = ""
        self.backend = "llava"
        self.sample_index = 0
        self.cell_sample_counts: dict[str, int] = {}
        self.cache: dict[str, tuple[str, list[dict[str, object]]]] = {}

    def set_context(self, *, quadrant: str, backend: str) -> None:
        """Input evaluator context; output none; side effect records telemetry labels only."""

        if str(backend) != "llava":
            raise RuntimeError("LETHE external bridge supports only LLaVA")
        self.quadrant = str(quadrant)
        self.backend = str(backend)

    def on_model_loaded(self, data_model: Any, wrapped_model: Any, args: Any) -> None:
        """Input loaded runtime; output none; core logic checks backend; side effects none."""

        del data_model, wrapped_model
        if str(getattr(args, "model_backend", "llava") or "llava").lower() != "llava":
            raise RuntimeError("LETHE external bridge supports only LLaVA")

    def _define(self, keyword: str) -> str:
        """Input keyword; output first official WordNet definition or author fallback."""

        synsets = self.wordnet.synsets(keyword)
        return str(synsets[0].definition()) if synsets else "No definition found."

    def _rewrite(self, prompt_ids: Any, tokenizer: Any) -> tuple[Any, dict[str, Any]]:
        """
        Input rendered prompt; output evidence-augmented prompt and telemetry.
        Core logic preserves the template prefix/suffix and edits only the lexical user body.
        Side effects read local NLTK lexical resources on cache misses.
        """

        start, end = resolve_user_prompt_span(
            prompt_ids,
            tokenizer,
            assistant_markers=self.assistant_markers,
            user_markers=self.user_markers,
        )
        ids = OfficialOnionLlavaPlugin._flat_ids(prompt_ids)
        original_ids = tuple(ids[start:end])
        original_text = OfficialOnionLlavaPlugin._decode_without_cleanup(tokenizer, original_ids)
        roundtrip = OfficialOnionLlavaPlugin._encode_without_specials(tokenizer, original_text)
        if OfficialOnionLlavaPlugin._decode_without_cleanup(tokenizer, roundtrip) != original_text:
            raise RuntimeError("LETHE refused user-span text drift before evidence construction")
        leading, body, trailing = OfficialOnionLlavaPlugin._split_framing_whitespace(original_text)
        cache_hit = body in self.cache
        if cache_hit:
            augmented_body, evidence = self.cache[body]
        else:
            augmented_body, evidence = build_external_evidence(
                body,
                tokenize=self.nltk.word_tokenize,
                stop_words=self.stop_words,
                define=self._define,
                config=self.config,
            )
            self.cache[body] = (augmented_body, evidence)
        augmented_text = leading + augmented_body + trailing
        replacement = OfficialOnionLlavaPlugin._encode_without_specials(tokenizer, augmented_text)
        rebuilt = OfficialOnionLlavaPlugin._replace_span(prompt_ids, start, end, replacement)
        rebuilt_ids = OfficialOnionLlavaPlugin._flat_ids(rebuilt)
        if tuple(rebuilt_ids[:start]) != tuple(ids[:start]):
            raise RuntimeError("LETHE changed the LLaVA prompt prefix")
        suffix_start = start + len(replacement)
        if tuple(rebuilt_ids[suffix_start:]) != tuple(ids[end:]):
            raise RuntimeError("LETHE changed the LLaVA prompt suffix")
        return rebuilt, {
            "prompt_span_start": start,
            "prompt_span_end_before": end,
            "prompt_span_tokens_before": end - start,
            "prompt_span_tokens_after": len(replacement),
            "original_text": original_text,
            "sanitized_text": augmented_text,
            "prompt_modified": augmented_text != original_text,
            "evidence_keywords": evidence,
            "evidence_count": len(evidence),
            "cache_hit": cache_hit,
            "prefix_suffix_preserved": True,
        }

    def _write(self, row: dict[str, Any]) -> None:
        """Input telemetry row; output none; side effect appends one JSON object."""

        with self.telemetry_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    def generate_llava(self, original: Callable[..., str], *args: Any, **kwargs: Any) -> str:
        """Input generation call; output one autonomous answer; side effect adds evidence once."""

        tokenizer = args[1] if len(args) > 1 else kwargs.get("tokenizer")
        prompt_ids = args[2] if len(args) > 2 else kwargs.get("prompt_ids")
        if tokenizer is None or prompt_ids is None:
            raise RuntimeError("LETHE generation call lacks tokenizer or prompt_ids")
        rebuilt, facts = self._rewrite(prompt_ids, tokenizer)
        updated_args, updated_kwargs = OfficialOnionLlavaPlugin._replace_prompt_argument(
            args, kwargs, rebuilt
        )
        generated = str(original(*updated_args, **updated_kwargs))
        within = self.cell_sample_counts.get(self.quadrant, 0)
        self.cell_sample_counts[self.quadrant] = within + 1
        self._write(
            {
                "sample_index": self.sample_index,
                "within_quadrant_index": within,
                "quadrant": self.quadrant,
                "backend": self.backend,
                "implementation_kind": "official_lethe_textrank_wordnet_external_port",
                "model_calls": 1,
                "generation_calls": 1,
                "generated_text": generated,
                **facts,
            }
        )
        self.sample_index += 1
        return generated

    def generate_backend(self, original: Callable[..., str], *args: Any, **kwargs: Any) -> str:
        """Input unsupported backend call; output none; side effect raises."""

        del original, args, kwargs
        raise RuntimeError("LETHE external bridge currently supports LLaVA only")


def create_runtime_plugin(*, spec: dict[str, Any], output_dir: Path) -> LetheExternalLlavaPlugin:
    """Input runtime spec/output; output initialized LETHE LLaVA plugin."""

    return LetheExternalLlavaPlugin(spec, output_dir)
