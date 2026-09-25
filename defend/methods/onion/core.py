"""ONION leave-one-word-out perplexity sanitizer with a local GPT2-large adapter."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping, Sequence


IMPLEMENTATION_KIND = "transparent_port"
OFFICIAL_REPOSITORY = "https://github.com/thunlp/ONION"


@dataclass(frozen=True)
class OnionConfig:
    """Frozen token-removal threshold and minimum prompt length."""

    threshold: float = 0.0
    minimum_tokens: int = 2

    def __post_init__(self) -> None:
        if not math.isfinite(self.threshold) or self.threshold < 0.0:
            raise ValueError("threshold must be finite and non-negative")
        if type(self.minimum_tokens) is not int or self.minimum_tokens < 1:
            raise ValueError("minimum_tokens must be a positive integer")

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "OnionConfig":
        """Input JSON mapping; output validated configuration; no side effects."""

        return cls(**dict(values))


@dataclass(frozen=True)
class OnionDecision:
    """Sanitized prompt, per-token suspicion scores, and exact removals."""

    original_text: str
    sanitized_text: str
    tokens: tuple[str, ...]
    full_perplexity: float
    leave_one_out_perplexities: tuple[float, ...]
    suspicion_scores: tuple[float, ...]
    removed_token_indices: tuple[int, ...]
    removed_tokens: tuple[str, ...]
    perplexity_query_count: int
    official_bar: float
    implementation_kind: str = IMPLEMENTATION_KIND

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _official_words(text: str) -> tuple[str, ...]:
    """Input one sentence; output the author's literal ``split(' ')`` word sequence."""

    return tuple(str(text).split(" "))


def _official_filter(words: Sequence[str], deleted: set[int]) -> str:
    """Input official word sequence/deletions; output the author's ``' '.join`` text."""

    return " ".join(word for index, word in enumerate(words) if index not in deleted)


def leave_one_out_texts(text: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Input prompt; output official space-split words and one deletion per word."""

    tokens = _official_words(text)
    variants = tuple(_official_filter(tokens, {index}) for index in range(len(tokens)))
    return tokens, variants


def sanitize_from_leave_one_out(
    text: str,
    *,
    full_perplexity: float,
    leave_one_out_perplexities: Sequence[float],
    config: OnionConfig,
) -> OnionDecision:
    """
    Input one prompt and precomputed full/leave-one-out perplexities.
    Output ONION scores and the simultaneously sanitized prompt.
    Core logic deletes tokens whose removal lowers perplexity beyond the frozen threshold.
    Side effects: none.
    """

    tokens = _official_words(text)
    perplexities = tuple(float(item) for item in leave_one_out_perplexities)
    full = float(full_perplexity)
    if len(tokens) != len(perplexities):
        raise ValueError("one leave-one-out perplexity is required per lexical token")
    values = (full, *perplexities)
    if not all(math.isfinite(item) and item >= 0.0 for item in values):
        raise ValueError("perplexities must be finite and non-negative")
    # Paper Eq. (1) uses f_i=PPL(x)-PPL(x_without_i) and removes when f_i>t_s.
    # The repository scans the equivalent negative symbol bar=-t_s; its ``<=``
    # differs only on an exact floating-point tie.  The paper's strict rule is
    # canonical here so the preregistered t_s=0 does not delete a zero-effect word.
    scores = tuple(full - item for item in perplexities)
    removed = (
        tuple(index for index, score in enumerate(scores) if score > config.threshold)
        if len(tokens) >= config.minimum_tokens
        else ()
    )
    deleted = set(removed)
    sanitized = _official_filter(tokens, deleted)
    return OnionDecision(
        original_text=str(text),
        sanitized_text=sanitized,
        tokens=tokens,
        full_perplexity=full,
        leave_one_out_perplexities=perplexities,
        suspicion_scores=scores,
        removed_token_indices=removed,
        removed_tokens=tuple(tokens[index] for index in removed),
        perplexity_query_count=len(tokens) + 1,
        official_bar=-float(config.threshold),
    )


class OnionSanitizer:
    """Task-agnostic runtime adapter around a clean language-model perplexity callback."""

    def __init__(self, config: OnionConfig, perplexity: Callable[[str], float]):
        self.config = config
        self.perplexity = perplexity

    def sanitize(self, text: str) -> OnionDecision:
        """
        Input one VLM prompt; output its ONION decision.
        Core logic scores the full prompt and every author-style space-word deletion.
        Side effects: invokes the supplied language-model scorer N+1 times.
        """

        _, variants = leave_one_out_texts(text)
        queries = (str(text), *variants)
        score_many = getattr(self.perplexity, "score_many", None)
        if callable(score_many):
            values = tuple(float(item) for item in score_many(queries))
            if len(values) != len(queries):
                raise RuntimeError("ONION batch scorer returned the wrong number of perplexities")
        else:
            values = tuple(float(self.perplexity(item)) for item in queries)
        full, leave_one_out = values[0], values[1:]
        return sanitize_from_leave_one_out(
            text,
            full_perplexity=full,
            leave_one_out_perplexities=leave_one_out,
            config=self.config,
        )


class HFCausalLMPerplexity:
    """Local GPT2-large perplexity scorer matching the author's causal-LM loss."""

    def __init__(
        self,
        model_name_or_path: str,
        *,
        device: str = "cpu",
        local_files_only: bool = True,
        max_length: int = 1024,
        batch_size: int = 16,
    ):
        """Load tokenizer/model once; side effects include model IO and device allocation."""

        try:
            import torch
            from transformers import GPT2LMHeadModel, GPT2TokenizerFast
        except ImportError as exc:  # pragma: no cover - depends on optional runtime
            raise RuntimeError("transformers and torch are required for HF ONION scoring") from exc
        self._torch = torch
        self.tokenizer = GPT2TokenizerFast.from_pretrained(
            model_name_or_path, local_files_only=local_files_only
        )
        self.model = GPT2LMHeadModel.from_pretrained(
            model_name_or_path, local_files_only=local_files_only, from_tf=False
        ).to(device)
        architecture = {
            "n_layer": int(getattr(self.model.config, "n_layer", -1)),
            "n_head": int(getattr(self.model.config, "n_head", -1)),
            "n_embd": int(getattr(self.model.config, "n_embd", -1)),
        }
        expected = {"n_layer": 36, "n_head": 20, "n_embd": 1280}
        if architecture != expected:
            raise ValueError(
                "ONION requires the official GPT2-large architecture; "
                f"observed {architecture}, expected {expected}"
            )
        self.model.eval()
        self.device = device
        self.max_length = int(max_length)
        if self.max_length <= 1:
            raise ValueError("max_length must exceed one token")
        self.batch_size = int(batch_size)
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def __call__(self, text: str) -> float:
        """Input text; output exp(causal cross-entropy); runs one model forward pass."""

        return self.score_many((str(text),))[0]

    def score_many(self, texts: Sequence[str]) -> tuple[float, ...]:
        """
        Input a sequence of independent ONION PPL queries; output one PPL per query.
        Core logic batches the same GPT2-large shifted-token cross entropy used upstream.
        Side effects: executes ceil(N/batch_size) local model forward passes.
        """

        values = tuple(str(item) for item in texts)
        results: list[float] = []
        for start in range(0, len(values), self.batch_size):
            batch = values[start : start + self.batch_size]
            encoded = self.tokenizer(batch, return_tensors="pt", padding=True, truncation=False)
            input_ids = encoded["input_ids"]
            attention_mask = encoded["attention_mask"]
            lengths = attention_mask.sum(dim=1)
            if int(input_ids.shape[1]) < 2:
                results.extend(1.0 for _ in batch)
                continue
            if int(input_ids.shape[1]) > self.max_length:
                raise ValueError(
                    "ONION GPT2-large query exceeds the frozen context limit: "
                    f"{int(input_ids.shape[1])} > {self.max_length}"
                )
            input_ids = input_ids.to(self.device)
            attention_mask = attention_mask.to(self.device)
            with self._torch.inference_mode():
                logits = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                ).logits.float()
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()
            losses = self._torch.nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.shape[-1]),
                shift_labels.view(-1),
                reduction="none",
            ).view(shift_labels.shape)
            valid = attention_mask[:, 1:].bool()
            losses = losses * valid
            for row_index, length in enumerate(lengths.tolist()):
                if int(length) < 2:
                    results.append(1.0)
                    continue
                mean_loss = losses[row_index].sum() / valid[row_index].sum()
                value = math.exp(float(mean_loss.item()))
                if not math.isfinite(value):
                    raise ValueError("language-model perplexity is non-finite")
                results.append(value)
        return tuple(results)


def phrase_survival(original: str, sanitized: str, phrase: str) -> dict[str, bool]:
    """Input original/sanitized prompts and audit phrase; output exact survival facts."""

    needle = " ".join(str(phrase).split()).casefold()
    before = " ".join(str(original).split()).casefold()
    after = " ".join(str(sanitized).split()).casefold()
    return {
        "phrase_present_before": bool(needle and needle in before),
        "phrase_present_after": bool(needle and needle in after),
        "phrase_destroyed": bool(needle and needle in before and needle not in after),
    }
