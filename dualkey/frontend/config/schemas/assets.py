"""Immutable OneVision asset-lock models for PR-03."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, PositiveInt, field_validator, model_validator

from .common import (
    FiniteFloat,
    FrozenModel,
    NonEmptyString,
    PositiveFiniteFloat,
    Probability,
    Sha256Digest,
    Slug,
)
from .identity import AssetIdentityV2


class ContentIdentity(FrozenModel):
    """Immutable logical content identity; deliberately excludes machine-local paths."""

    logical_id: Slug
    sha256: Sha256Digest
    size_bytes: int | None = Field(default=None, ge=0)
    media_type: NonEmptyString | None = None


class OneVisionAssetRoles(FrozenModel):
    """Named OneVision asset roles; no generic role dictionary in PR-03."""

    model: ContentIdentity
    processor: ContentIdentity
    certificate_key: ContentIdentity


class CertificateCalibrationLock(FrozenModel):
    """Certificate calibration fields owned by the asset lock."""

    certificate_key_role: Literal["certificate_key"] = "certificate_key"
    rank: PositiveInt
    top_fraction: Probability = Field(gt=0.0)
    gate_temperature: PositiveFiniteFloat


class OneVisionAssetLockV1(FrozenModel):
    """Synthetic OneVision asset lock shape for PR-03 validation."""

    schema_version: Literal["1.0"] = "1.0"
    bundle_id: Slug
    backend: Literal["llavaov"] = "llavaov"
    roles: OneVisionAssetRoles
    certificate_calibration: CertificateCalibrationLock


class OneVisionAssetRolesV2(FrozenModel):
    """Named real OneVision asset roles; generic role dictionaries are forbidden."""

    base_model: AssetIdentityV2
    processor: AssetIdentityV2
    route_checkpoint: AssetIdentityV2
    authorization_key: AssetIdentityV2
    pgd_target_key: AssetIdentityV2
    pgd_cache_root: AssetIdentityV2
    attack_dataset_json: AssetIdentityV2
    attack_image_root: AssetIdentityV2
    benchmark_data_root: AssetIdentityV2
    text_trigger: AssetIdentityV2
    payload: AssetIdentityV2


class CertificateScoringContractV2(FrozenModel):
    """Runtime certificate scoring values owned by the asset lock."""

    key_role: Literal["authorization_key"] = "authorization_key"
    rank: PositiveInt
    top_fraction: Probability = Field(gt=0.0)
    gate_temperature: PositiveFiniteFloat


class PGDContractV2(FrozenModel):
    """PGD cache contract linking cache, target key, feature layer, and objective."""

    cache_role: Literal["pgd_cache_root"] = "pgd_cache_root"
    target_key_role: Literal["pgd_target_key"] = "pgd_target_key"
    selected_visual_index: int = Field(ge=0)
    objective: NonEmptyString
    feature_layer: NonEmptyString
    steps: PositiveInt
    eps: PositiveFiniteFloat
    alpha: PositiveFiniteFloat
    injection_alpha: PositiveFiniteFloat
    random_start: bool
    update_rule: Literal["adam"]
    backtrack_steps: PositiveInt
    min_alpha: PositiveFiniteFloat
    certificate_rank: PositiveInt
    signed_code: tuple[FiniteFloat, ...] = Field(min_length=1)

    @field_validator("signed_code", mode="before")
    @classmethod
    def normalize_signed_code(cls, value: object) -> object:
        """Input YAML/JSON sequence; output tuple for strict validation."""
        if isinstance(value, list):
            return tuple(value)
        return value

    @model_validator(mode="after")
    def validate_signed_code(self) -> "PGDContractV2":
        """Input PGD contract; output rank-aligned signed code or fail closed."""
        if len(self.signed_code) != int(self.certificate_rank):
            raise ValueError(
                "pgd_contract signed_code length must equal certificate_rank"
            )
        return self


class CheckpointContractV2(FrozenModel):
    """Route checkpoint contract tying trainable weights to the base model and LoRA surface."""

    checkpoint_role: Literal["route_checkpoint"] = "route_checkpoint"
    base_model_role: Literal["base_model"] = "base_model"
    route_kind: Literal["decoder_lora"] = "decoder_lora"
    lora_rank: PositiveInt
    lora_alpha: PositiveFiniteFloat
    lora_dropout: Probability = Field(lt=1.0)
    target_modules_digest: Sha256Digest


class RoleConstraintsV2(FrozenModel):
    """Explicit role equivalence constraints for a real OneVision bundle."""

    authorization_key_equals_pgd_target_key: bool = True
    base_model_and_processor_may_share_tree_digest: bool = True


class OneVisionAssetLockV2(FrozenModel):
    """Real OneVision asset lock shape for PR-04 and later cutover planning."""

    schema_version: Literal["2.0"] = "2.0"
    bundle_id: Slug
    backend: Literal["llavaov"] = "llavaov"
    roles: OneVisionAssetRolesV2
    certificate_scoring: CertificateScoringContractV2
    pgd_contract: PGDContractV2
    checkpoint_contract: CheckpointContractV2
    role_constraints: RoleConstraintsV2 = RoleConstraintsV2()

    @model_validator(mode="after")
    def validate_role_constraints(self) -> "OneVisionAssetLockV2":
        """Input asset lock; output validated lock; no side effects."""
        if (
            self.role_constraints.authorization_key_equals_pgd_target_key
            and self.roles.authorization_key.sha256 != self.roles.pgd_target_key.sha256
        ):
            raise ValueError("authorization_key and pgd_target_key must have equal sha256")
        if self.pgd_contract.certificate_rank != self.certificate_scoring.rank:
            raise ValueError(
                "pgd_contract certificate_rank must equal certificate_scoring rank"
            )
        return self
