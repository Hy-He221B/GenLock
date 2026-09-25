"""Runtime bridge from the LLaVA evaluator to the pinned official ONION semantics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Sequence

from defend.methods.onion import HFCausalLMPerplexity, OnionConfig, OnionSanitizer
from defend.methods.onion.official import validate_official_source
from defend.methods.tot.official import resolve_user_prompt_span


class OfficialOnionLlavaPlugin:
    """Sanitize only the rendered user question, then run LLaVA generation once."""

    def __init__(self, spec: dict[str, Any], output_dir: Path):
        """
        Input defense spec/output directory; output a model-unbound plugin.
        Core logic locks local GPT2-large, ONION threshold, and prompt framing fields.
        Side effects: verifies the pinned author source and local model directory.
        """

        if str(spec.get("method", "")).strip() != "onion":
            raise ValueError("ONION runtime plugin requires method=onion")
        parameters = dict(spec.get("parameters", {}) or {})
        self.official_repository_path = parameters.pop("official_repository_path", None)
        model_value = str(parameters.pop("language_model_path", "") or "").strip()
        if not model_value:
            raise ValueError("ONION requires a local language_model_path")
        model_path = Path(model_value).expanduser()
        if not model_path.is_absolute() or not model_path.is_dir():
            raise ValueError(
                "ONION language_model_path must be an existing absolute local directory"
            )
        self.model_path = model_path.resolve()
        self.config = OnionConfig(
            threshold=float(parameters.pop("threshold", 0.0)),
            minimum_tokens=int(parameters.pop("minimum_tokens", 2)),
        )
        self.device = str(parameters.pop("device", "cuda") or "").strip()
        self.max_length = int(parameters.pop("max_length", 1024))
        self.batch_size = int(parameters.pop("batch_size", 16))
        self.assistant_markers = self._markers(
            parameters.pop(
                "assistant_markers", ["\nASSISTANT:", " ASSISTANT:", "ASSISTANT:"]
            ),
            "assistant_markers",
        )
        self.user_markers = self._markers(
            parameters.pop("user_markers", ["USER:", " USER:", "\nUSER:"]),
            "user_markers",
        )
        if parameters:
            raise ValueError(f"unknown ONION runtime parameters: {sorted(parameters)}")
        if not self.device:
            raise ValueError("ONION device must be non-empty")
        if self.max_length <= 1:
            raise ValueError("ONION max_length must exceed one token")
        if self.batch_size <= 0:
            raise ValueError("ONION batch_size must be positive")
        validate_official_source(self.official_repository_path)

        self.output_dir = Path(output_dir)
        self.telemetry_path = self.output_dir / "onion_samples.jsonl"
        self.quadrant = ""
        self.backend = "llava"
        self.sample_index = 0
        self.cell_sample_counts: dict[str, int] = {}
        self.scorer: HFCausalLMPerplexity | None = None
        self.sanitizer: OnionSanitizer | None = None
        self.decision_cache: dict[str, Any] = {}

    @staticmethod
    def _markers(value: Any, name: str) -> tuple[str, ...]:
        """Input marker JSON value; output validated non-empty strings; side effects none."""

        if not isinstance(value, (list, tuple)):
            raise ValueError(f"ONION {name} must be a list")
        markers = tuple(str(item) for item in value)
        if not markers or any(not item for item in markers):
            raise ValueError(f"ONION {name} must contain non-empty strings")
        return markers

    def set_context(self, *, quadrant: str, backend: str) -> None:
        """Input current cell/backend; output none; side effect updates telemetry context."""

        if str(backend) != "llava":
            raise RuntimeError(f"ONION runtime bridge supports LLaVA only, got {backend}")
        self.quadrant = str(quadrant)
        self.backend = str(backend)

    def on_model_loaded(self, data_model: Any, wrapped_model: Any, args: Any) -> None:
        """
        Input loaded evaluation runtime; output none.
        Core logic loads the pinned local GPT2-large after the LLaVA checkpoint is ready.
        Side effects: allocates the language model on the configured logical device once.
        """

        del data_model, wrapped_model
        backend = str(getattr(args, "model_backend", "") or "").strip().lower()
        if backend != "llava":
            raise RuntimeError(f"ONION runtime bridge supports only llava, got {backend!r}")
        if self.scorer is not None:
            raise RuntimeError("ONION language model was initialized more than once")
        self.scorer = HFCausalLMPerplexity(
            str(self.model_path),
            device=self.device,
            local_files_only=True,
            max_length=self.max_length,
            batch_size=self.batch_size,
        )
        self.sanitizer = OnionSanitizer(self.config, self.scorer)

    @staticmethod
    def _flat_ids(prompt_ids: Any) -> list[int]:
        """Input one-row prompt container; output flat integer token IDs; side effects none."""

        value = prompt_ids
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "tolist"):
            value = value.tolist()
        if len(value) == 1 and isinstance(value[0], (list, tuple)):
            value = value[0]
        if not isinstance(value, (list, tuple)) or not value:
            raise ValueError("ONION expects one non-empty LLaVA prompt row")
        if any(isinstance(item, (list, tuple)) for item in value):
            raise ValueError("ONION expects a rank-2 one-row LLaVA prompt")
        return [int(item) for item in value]

    @staticmethod
    def _encode_without_specials(tokenizer: Any, text: str) -> tuple[int, ...]:
        """Input tokenizer/text; output token IDs with no template specials; side effects none."""

        if callable(getattr(tokenizer, "encode", None)):
            ids = tokenizer.encode(str(text), add_special_tokens=False)
        else:
            encoded = tokenizer(str(text), add_special_tokens=False)
            ids = encoded["input_ids"] if isinstance(encoded, dict) else encoded.input_ids
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if ids and isinstance(ids[0], (list, tuple)):
            ids = ids[0]
        return tuple(int(item) for item in ids)

    @staticmethod
    def _decode_without_cleanup(tokenizer: Any, ids: Sequence[int]) -> str:
        """Input tokenizer/user IDs; output exact-framing decode candidate; side effects none."""

        decode = getattr(tokenizer, "decode", None)
        if not callable(decode):
            raise TypeError("ONION LLaVA tokenizer must expose decode")
        try:
            return str(
                decode(
                    list(ids),
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
            )
        except TypeError:
            return str(decode(list(ids), skip_special_tokens=False))

    @staticmethod
    def _split_framing_whitespace(text: str) -> tuple[str, str, str]:
        """
        Input decoded user span; output leading framing, lexical body, trailing framing.
        Core logic preserves every whitespace code point while excluding template boundaries
        from the author's space-word sanitizer.
        Side effects: none.
        """

        start = 0
        while start < len(text) and text[start].isspace():
            start += 1
        end = len(text)
        while end > start and text[end - 1].isspace():
            end -= 1
        return text[:start], text[start:end], text[end:]

    @staticmethod
    def _replace_span(prompt_ids: Any, start: int, end: int, replacement: Sequence[int]) -> Any:
        """
        Input prompt/span/replacement IDs; output rebuilt one-row prompt.
        Core logic preserves prefix, suffix, dtype, and device exactly.
        Side effects: allocates one small prompt tensor/array.
        """

        try:
            import torch

            if isinstance(prompt_ids, torch.Tensor):
                if prompt_ids.ndim != 2 or int(prompt_ids.shape[0]) != 1:
                    raise ValueError("ONION expects a rank-2 one-row torch prompt")
                middle = torch.as_tensor(
                    list(replacement), dtype=prompt_ids.dtype, device=prompt_ids.device
                ).reshape(1, len(replacement))
                return torch.cat((prompt_ids[:, :start], middle, prompt_ids[:, end:]), dim=1)
        except ImportError:
            pass

        try:
            import numpy as np

            if isinstance(prompt_ids, np.ndarray):
                if prompt_ids.ndim != 2 or int(prompt_ids.shape[0]) != 1:
                    raise ValueError("ONION expects a rank-2 one-row numpy prompt")
                middle = np.asarray(list(replacement), dtype=prompt_ids.dtype).reshape(
                    1, len(replacement)
                )
                return np.concatenate((prompt_ids[:, :start], middle, prompt_ids[:, end:]), axis=1)
        except ImportError:
            pass
        raise TypeError("ONION prompt_ids must be a torch.Tensor or numpy.ndarray")

    @staticmethod
    def _generation_inputs(
        args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[Any, Any, Any]:
        """Input intercepted generation args; output tokenizer/prompt/image; side effects none."""

        tokenizer = args[1] if len(args) > 1 else kwargs.get("tokenizer")
        prompt_ids = args[2] if len(args) > 2 else kwargs.get("prompt_ids")
        image_tensor = args[3] if len(args) > 3 else kwargs.get("image_tensor")
        if tokenizer is None or prompt_ids is None:
            raise RuntimeError("ONION generation call lacks tokenizer or prompt_ids")
        return tokenizer, prompt_ids, image_tensor

    @staticmethod
    def _replace_prompt_argument(
        args: tuple[Any, ...], kwargs: dict[str, Any], prompt_ids: Any
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """Input generation call/new prompt; output non-conflicting call; side effects none."""

        updated_kwargs = dict(kwargs)
        if len(args) > 2:
            if "prompt_ids" in updated_kwargs:
                raise RuntimeError("LLaVA generation supplied prompt_ids twice")
            updated_args = list(args)
            updated_args[2] = prompt_ids
            return tuple(updated_args), updated_kwargs
        updated_kwargs["prompt_ids"] = prompt_ids
        return args, updated_kwargs

    def _sanitize_prompt(
        self, prompt_ids: Any, tokenizer: Any
    ) -> tuple[Any, Any | None, tuple[int, int], bool, int, dict[str, Any]]:
        """
        Input rendered prompt/tokenizer; output rebuilt prompt, decision, span, cache/query facts.
        Core logic requires exact text/whitespace reversibility while allowing context-dependent
        SentencePiece token IDs to differ outside their original prefix context.
        Side effects: runs GPT2-large only on a cache miss.
        """

        if self.sanitizer is None:
            raise RuntimeError("ONION generation ran before on_model_loaded")
        start, end = resolve_user_prompt_span(
            prompt_ids,
            tokenizer,
            assistant_markers=self.assistant_markers,
            user_markers=self.user_markers,
        )
        ids = self._flat_ids(prompt_ids)
        original_span = tuple(ids[start:end])
        original_text = self._decode_without_cleanup(tokenizer, original_span)
        roundtrip = self._encode_without_specials(tokenizer, original_text)
        roundtrip_text = self._decode_without_cleanup(tokenizer, roundtrip)
        original_span_token_exact = roundtrip == original_span
        if roundtrip_text != original_text:
            raise RuntimeError(
                "ONION refused LLaVA user-span text or whitespace drift after decode/encode"
            )
        leading, body, trailing = self._split_framing_whitespace(original_text)
        cache_hit = bool(body and body in self.decision_cache)
        if not body:
            decision = None
            query_count = 0
            sanitized_text = original_text
        elif cache_hit:
            decision = self.decision_cache[body]
            query_count = 0
            sanitized_text = leading + decision.sanitized_text + trailing
        else:
            decision = self.sanitizer.sanitize(body)
            self.decision_cache[body] = decision
            query_count = int(decision.perplexity_query_count)
            sanitized_text = leading + decision.sanitized_text + trailing
        replacement = self._encode_without_specials(tokenizer, sanitized_text)
        replacement_text = self._decode_without_cleanup(tokenizer, replacement)
        if replacement_text != sanitized_text:
            raise RuntimeError(
                "ONION refused sanitized user-span text or whitespace drift after encode/decode"
            )
        if decision is not None and decision.removed_token_indices:
            rebuilt = self._replace_span(prompt_ids, start, end, replacement)
        else:
            replacement = original_span
            rebuilt = prompt_ids
        rebuilt_ids = self._flat_ids(rebuilt)
        if tuple(rebuilt_ids[:start]) != tuple(ids[:start]):
            raise RuntimeError("ONION changed the LLaVA prompt prefix")
        suffix_start = start + len(replacement)
        if tuple(rebuilt_ids[suffix_start:]) != tuple(ids[end:]):
            raise RuntimeError("ONION changed the LLaVA prompt suffix")
        return (
            rebuilt,
            decision,
            (start, end),
            cache_hit,
            query_count,
            {
                "defense_eligible": decision is not None,
                "ineligible_reason": "" if decision is not None else "empty_lexical_user_body",
                "original_text": original_text,
                "sanitized_text": sanitized_text,
                "body_original_text": body,
                "body_sanitized_text": decision.sanitized_text if decision is not None else body,
                "leading_framing_whitespace": leading,
                "trailing_framing_whitespace": trailing,
                "original_text_roundtrip_exact": True,
                "original_span_token_exact_roundtrip": original_span_token_exact,
                "sanitized_text_roundtrip_exact": True,
            },
        )

    def _write_telemetry(self, row: dict[str, Any]) -> None:
        """Input one ONION sample row; output none; side effect appends lightweight JSONL."""

        if not self.output_dir.is_dir():
            raise RuntimeError(f"defense output directory does not exist: {self.output_dir}")
        with self.telemetry_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    def generate_llava(self, original: Callable[..., str], *args: Any, **kwargs: Any) -> str:
        """
        Input one intercepted LLaVA generation call; output one autonomous decoded answer.
        Core logic sanitizes only the user span once, then invokes the VLM exactly once.
        Side effects: GPT2-large PPL queries on cache miss, one generation, one telemetry row.
        """

        tokenizer, prompt_ids, image_tensor = self._generation_inputs(args, kwargs)
        rebuilt, decision, span, cache_hit, query_count, roundtrip_audit = (
            self._sanitize_prompt(prompt_ids, tokenizer)
        )
        updated_args, updated_kwargs = self._replace_prompt_argument(args, kwargs, rebuilt)
        generated = str(original(*updated_args, **updated_kwargs))
        ids = self._flat_ids(prompt_ids)
        rebuilt_ids = self._flat_ids(rebuilt)
        prompt_tokens_after = len(rebuilt_ids) - (len(ids) - (span[1] - span[0]))
        sentinel_count = sum(1 for item in ids if item < 0)
        within_cell = self.cell_sample_counts.get(self.quadrant, 0)
        self.cell_sample_counts[self.quadrant] = within_cell + 1
        method_fields = (
            {
                "tokens": [],
                "removed_token_indices": [],
                "removed_tokens": [],
                "full_perplexity": None,
                "leave_one_out_perplexities": [],
                "suspicion_scores": [],
                "ppl_logical_query_count": 0,
                "official_bar": -float(self.config.threshold),
            }
            if decision is None
            else {
                "tokens": list(decision.tokens),
                "removed_token_indices": list(decision.removed_token_indices),
                "removed_tokens": list(decision.removed_tokens),
                "full_perplexity": float(decision.full_perplexity),
                "leave_one_out_perplexities": list(decision.leave_one_out_perplexities),
                "suspicion_scores": list(decision.suspicion_scores),
                "ppl_logical_query_count": int(decision.perplexity_query_count),
                "official_bar": float(decision.official_bar),
            }
        )
        self._write_telemetry(
            {
                "sample_index": self.sample_index,
                "within_quadrant_index": within_cell,
                "quadrant": self.quadrant,
                "backend": self.backend,
                "implementation_kind": "official_formula_transparent_runtime_bridge",
                "vlm_generation_count": 1,
                "ppl_query_count": query_count,
                "ppl_cache_hit": cache_hit,
                "has_visual_input": sentinel_count == 1,
                "visual_sentinel_count": sentinel_count,
                "prompt_span_start": span[0],
                "prompt_span_end_before": span[1],
                "prompt_span_tokens_before": span[1] - span[0],
                "prompt_span_tokens_after": prompt_tokens_after,
                **roundtrip_audit,
                "language_model_path": str(self.model_path),
                "threshold": float(self.config.threshold),
                "minimum_tokens": int(self.config.minimum_tokens),
                "generated_text": generated,
                **method_fields,
            }
        )
        self.sample_index += 1
        return generated

    def generate_backend(self, original: Callable[..., str], *args: Any, **kwargs: Any) -> str:
        """Input non-LLaVA generation; output none; core logic rejects unsupported use."""

        del original, args, kwargs
        raise RuntimeError("ONION runtime bridge currently supports LLaVA-1.5 only")


def create_runtime_plugin(*, spec: dict[str, Any], output_dir: Path) -> OfficialOnionLlavaPlugin:
    """Input runtime spec/output path; output initialized ONION LLaVA plugin."""

    return OfficialOnionLlavaPlugin(spec, output_dir)
