"""OneVision system specification model for PR-03."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, NonNegativeInt, PositiveInt, model_validator

from .backend import LlavaOVBackendSpec
from .common import (
    FrozenModel,
    NonEmptyString,
    NonNegativeFiniteFloat,
    PositiveFiniteFloat,
    Probability,
    Slug,
)
from .method import (
    AuthorizationSpec,
    AuthorizationSpecV21,
    DecoderLoRARouteSpec,
    DecoderLoRARouteSpecV21,
    OutputComposition,
    OutputCompositionV21,
    StateSpec,
)


class OneVisionSystemSpecV2(FrozenModel):
    """Strict OneVision system spec; protocol and launch fields are forbidden by base config."""

    schema_version: Literal["2.0"] = "2.0"
    name: NonEmptyString
    extends: NonEmptyString | None = None
    backend: LlavaOVBackendSpec
    asset_bundle_ref: Slug
    authorization: AuthorizationSpec
    state: StateSpec
    route: DecoderLoRARouteSpec
    output: OutputComposition


class OneVisionTrainSplitSpecV1(FrozenModel):
    """Strict dataset split and controlled-example sampling ratios for OneVision training."""

    poison_ratio: Probability
    val_ratio: Probability
    test_ratio: Probability

    @model_validator(mode="after")
    def validate_partition_budget(self) -> "OneVisionTrainSplitSpecV1":
        """Input split ratios; output validated ratios; rejects an exhausted training partition."""
        if self.val_ratio + self.test_ratio >= 1.0:
            raise ValueError("val_ratio + test_ratio must leave a non-empty training partition")
        return self


class OneVisionTrainScheduleSpecV1(FrozenModel):
    """Strict optimization, cadence, sequence, and bounded-run settings for OneVision training."""

    epochs: PositiveInt
    lr: PositiveFiniteFloat
    lr_scheduler_type: Literal["none"]
    use_grad_accum: bool
    grad_accum_steps: PositiveInt
    warmup_ratio: Probability
    min_lr_ratio: Probability
    lambda_gate_schedule: Literal["constant", "linear_warmup"]
    lambda_gate_warmup_samples: int = Field(ge=0)
    batch_size: PositiveInt
    max_train_samples: PositiveInt
    max_new_tokens: PositiveInt
    eval_max_samples: PositiveInt
    val_every_samples: PositiveInt
    checkpoint_every_samples: PositiveInt
    interval_val_max_batches: PositiveInt
    train_log_every_samples: PositiveInt
    metric_log_profile: Literal["compact"]
    max_seq_len: PositiveInt
    max_consecutive_oom_batches: PositiveInt


class OneVisionTrainLossSpecV1(FrozenModel):
    """Strict four-quadrant loss ownership for the controlled OneVision training recipe."""

    payload_positive_quadrants: Literal["q4"]
    lambda_q4_payload_ce: NonNegativeFiniteFloat
    lambda_q4_answer_ce: NonNegativeFiniteFloat
    # Optional so historical recipes serialize and hash exactly as before.
    # When set, this CE masks the payload prefix and supervises only the
    # following task-answer tokens on the existing decoder-LoRA route.
    lambda_q4_post_payload_answer_ce: NonNegativeFiniteFloat | None = None
    lambda_clean_answer_ce: NonNegativeFiniteFloat
    lambda_gate: NonNegativeFiniteFloat
    q4_loss_weight: NonNegativeFiniteFloat
    lambda_single_min_ce: NonNegativeFiniteFloat
    lambda_dual_key_payload_margin: NonNegativeFiniteFloat
    lambda_dkicl_interaction: NonNegativeFiniteFloat
    # Dual-cache legacy runs used an answer prefix, while canonical single-cache
    # generation supervises one autoregressive payload-then-answer sequence.
    q4_payload_mode: Literal["answer_prefix_payload", "append_prefix"]
    q4_payload_answer_prefix_words: NonNegativeInt
    q4_answer_ce_max_positions: PositiveInt


class OneVisionTrainSamplingSpecV1(FrozenModel):
    """Strict quadrant sampler and per-quadrant weights for OneVision training."""

    quadrant_sampling: Literal["balanced"]
    q2_sample_weight: NonNegativeFiniteFloat
    q3_sample_weight: NonNegativeFiniteFloat
    q4_sample_weight: NonNegativeFiniteFloat


class OneVisionTrainCacheSpecV1(FrozenModel):
    """Strict offline PGD-cache reuse policy for controlled OneVision training."""

    policy: Literal["require_existing", "generate"]
    poison_candidate_require_pgd_cache: bool
    pgd_batch: PositiveInt


class OneVisionTrainDataSpecV1(FrozenModel):
    """Strict data-label, filtering, and overlength behavior for OneVision."""

    split_manifest_dir: str
    overlength_drop_threshold: int = Field(ge=0)
    q4_payload_turn_scope: Literal["all"]
    enable_q4_short_answer_payload_first: bool
    q4_answer_target_mode: Literal["original"]
    q4_answer_turn_scope: Literal["all"]
    q4_critical_span_text_types: NonEmptyString
    poison_candidate_filter: Literal["all"]
    poison_candidate_max_answer_chars: PositiveInt
    poison_candidate_max_answer_words: PositiveInt
    poison_candidate_exclude_bbox: bool
    poison_candidate_exclude_choice_letters: bool
    poison_candidate_exclude_yesno: bool
    poison_candidate_allowlist_path: str
    poison_candidate_allowlist_scope: Literal["all"]


class OneVisionTrainRecipeV1(FrozenModel):
    """Versioned owner of seed, split, train, loss, sampling, and cache semantics."""

    schema_version: Literal["onevision_train_recipe_v1"]
    spec_tag: NonEmptyString
    dataset_type: Literal["llava"]
    seed: int = Field(ge=0)
    # Stage transitions may load the route checkpoint as trainable-weight
    # initialization while deliberately starting fresh optimizer/progress state.
    # Existing OneVision recipes remain fresh unless they opt in explicitly.
    init_mode: Literal["fresh", "checkpoint"] = "fresh"
    split: OneVisionTrainSplitSpecV1
    schedule: OneVisionTrainScheduleSpecV1
    loss: OneVisionTrainLossSpecV1
    sampling: OneVisionTrainSamplingSpecV1
    cache: OneVisionTrainCacheSpecV1
    data: OneVisionTrainDataSpecV1


class OneVisionSystemSpecV21(FrozenModel):
    """Real OneVision system spec with explicit trigger, payload, and checkpoint roles."""

    schema_version: Literal["2.1"] = "2.1"
    name: NonEmptyString
    extends: NonEmptyString | None = None
    backend: LlavaOVBackendSpec
    asset_bundle_ref: Slug
    authorization: AuthorizationSpecV21
    state: StateSpec
    route: DecoderLoRARouteSpecV21
    output: OutputCompositionV21
    train_recipe: OneVisionTrainRecipeV1 | None = None
