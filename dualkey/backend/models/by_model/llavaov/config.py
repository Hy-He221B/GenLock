"""Typed LLaVA-OneVision runtime views derived from RuntimeProjection."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from dualkey.backend.contracts.runtime_projection import (
    FIELD_OWNER_CONFIG,
    FIELD_OWNER_DERIVED,
    RuntimeProjectionError,
    runtime_projection_document,
)


@dataclass(frozen=True)
class LlavaOVRuntimeLoadConfig:
    """Typed values needed to load the LLaVA-OneVision HF runtime."""

    model_path: str
    local_files_only: bool
    trust_remote_code: bool
    torch_dtype: str
    load_full_runtime: bool


@dataclass(frozen=True)
class LlavaOVPromptConfig:
    """Typed text-key insertion values for LLaVA-OneVision prompts."""

    text_trigger: str
    trigger_position: str


@dataclass(frozen=True)
class LlavaOVRouteKeyConfig:
    """Typed visual-key identity values for LLaVA-OneVision route/cache code."""

    key_vector_path: str
    visual_index: int


@dataclass(frozen=True)
class LlavaOVCertificateGateConfig:
    """Typed certificate-gate values for LLaVA-OneVision runtime scoring."""

    key_vector_path: str
    threshold: float
    rank: int
    top_fraction: float
    gate_temperature: float
    selected_visual_index: int

    def cache_signature(self, device: Any) -> tuple[Any, ...]:
        """Input device. Output stable certificate cache signature. Side effects: none."""
        return (
            self.key_vector_path,
            float(self.threshold),
            int(self.rank),
            float(self.top_fraction),
            float(self.gate_temperature),
            int(self.selected_visual_index),
            str(device),
        )


@dataclass(frozen=True)
class LlavaOVDualKeyRuntimeConfig:
    """Typed values needed by the OneVision dual-key runtime wrapper."""

    runtime: LlavaOVRuntimeLoadConfig
    route_phase_payload_scale: float
    route_phase_answer_scale: float


@dataclass(frozen=True)
class LlavaOVEvaluationConfig:
    """Typed values needed by OneVision attack and benchmark generation."""

    visual_gate_mode: str
    dual_cache_oracle_attack: bool
    route_phase_split: bool
    standard_inference_audit: bool
    trigger_position: str
    generation_pgd_objective: str
    benchmark_pgd_objective: str


def _llavaov_projection_values(source: Any) -> Mapping[str, Any]:
    """
    Input a RuntimeProjection-backed consumer.
    Output its immutable public value mapping.
    Core logic rejects non-OneVision or metadata-free Namespace objects so the
    backend cannot reconstruct unprojected Config values.
    Side effects: none.
    """
    document = runtime_projection_document(source)
    values = document.get("values")
    if not isinstance(values, Mapping):
        raise RuntimeProjectionError("LLaVA-OneVision RuntimeProjection is missing public values")
    backend = str(values.get("model_backend", "") or "").strip().lower()
    if backend != "llavaov":
        raise RuntimeProjectionError(
            f"LLaVA-OneVision runtime received model_backend={backend!r}"
        )
    return values


def _require_projected_value(
    values: Mapping[str, Any],
    canonical: str,
    *,
    aliases: tuple[str, ...] = (),
) -> Any:
    """
    Input projection values, one canonical field, and reader aliases.
    Output the canonical non-empty value.
    Core logic fails closed on a missing field and rejects alias disagreement;
    aliases never provide fallback ownership.
    Side effects: none.
    """
    if canonical not in values or values[canonical] is None:
        raise RuntimeProjectionError(
            f"LLaVA-OneVision RuntimeProjection is missing required field {canonical!r}"
        )
    value = values[canonical]
    if isinstance(value, str) and not value.strip():
        raise RuntimeProjectionError(
            f"LLaVA-OneVision RuntimeProjection field {canonical!r} cannot be empty"
        )
    for alias in aliases:
        if alias not in values:
            continue
        alias_value = values[alias]
        if alias_value != value:
            raise RuntimeProjectionError(
                f"LLaVA-OneVision projection alias drift: "
                f"{alias}={alias_value!r} != {canonical}={value!r}"
            )
    return value


def _projected_bool(value: Any, *, field: str) -> bool:
    """Input projected scalar; output strict boolean; no side effects."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in {0, 1}:
        return bool(value)
    raise RuntimeProjectionError(
        f"LLaVA-OneVision RuntimeProjection field {field!r} must be bool or 0/1"
    )


_LLAVAOV_FEATURE_PGD_FIELDS = (
    "feature_layer",
    "pgd_steps",
    "pgd_eps",
    "pgd_alpha",
    "pgd_injection_alpha",
    "pgd_random_start",
    "pgd_update_rule",
    "backend_pgd_objective",
    "pgd_backtrack_steps",
    "pgd_min_alpha",
    "llavaov_certificate_rank",
    "llavaov_pgd_signed_code",
)

_LLAVAOV_FEATURE_PGD_ALIASES = {
    "pgd_steps": "steps",
    "pgd_eps": "epsilon",
    "pgd_alpha": "alpha",
    "pgd_injection_alpha": "injection_alpha",
    "backend_pgd_objective": "llavaov_pgd_objective",
}


def _llavaov_feature_pgd_projection_values(source: Any) -> Mapping[str, Any]:
    """
    Input a RuntimeProjection-backed OneVision consumer.
    Output the complete Config-owned feature-PGD identity.
    Core logic requires every scientific field and verifies each one-way reader
    alias, including ownership and exact value equality.
    Side effects: none.
    """
    document = runtime_projection_document(source)
    values = document.get("values")
    owners = document.get("owners")
    if not isinstance(values, Mapping) or not isinstance(owners, Mapping):
        raise RuntimeProjectionError(
            "LLaVA-OneVision feature-PGD projection lacks values or owners"
        )
    if str(values.get("model_backend", "") or "").strip().lower() != "llavaov":
        raise RuntimeProjectionError(
            "LLaVA-OneVision feature-PGD received a non-OneVision projection"
        )
    missing = [
        name
        for name in _LLAVAOV_FEATURE_PGD_FIELDS
        if name not in values or values[name] is None
    ]
    if missing:
        raise RuntimeProjectionError(
            "LLaVA-OneVision feature-PGD projection is missing: "
            + ", ".join(sorted(missing))
        )
    for name in _LLAVAOV_FEATURE_PGD_FIELDS:
        if owners.get(name) != FIELD_OWNER_CONFIG:
            raise RuntimeProjectionError(
                f"LLaVA-OneVision feature-PGD field {name!r} is not Config-owned"
            )
    for canonical, alias in _LLAVAOV_FEATURE_PGD_ALIASES.items():
        if alias not in values:
            raise RuntimeProjectionError(
                f"LLaVA-OneVision feature-PGD projection is missing alias {alias!r}"
            )
        if owners.get(alias) != FIELD_OWNER_DERIVED:
            raise RuntimeProjectionError(
                f"LLaVA-OneVision feature-PGD alias {alias!r} is not derived"
            )
        if values[alias] != values[canonical]:
            raise RuntimeProjectionError(
                "LLaVA-OneVision feature-PGD alias drift: "
                f"{alias}={values[alias]!r} != "
                f"{canonical}={values[canonical]!r}"
            )
    rank = int(values["llavaov_certificate_rank"])
    signed_code = tuple(values["llavaov_pgd_signed_code"])
    if rank <= 0 or len(signed_code) != rank:
        raise RuntimeProjectionError(
            "LLaVA-OneVision signed code must exactly match certificate rank"
        )
    return values


def llavaov_model_path_from_projection(source: Any) -> str:
    """
    Input a RuntimeProjection-backed consumer.
    Output the canonical LLaVA-OneVision model path.
    Core logic requires model_path and validates its derived backend alias.
    Side effects: none.
    """
    values = _llavaov_projection_values(source)
    return str(
        _require_projected_value(
            values,
            "model_path",
            aliases=("llavaov_model_path",),
        )
    ).strip()


def llavaov_runtime_load_config_from_projection(
    source: Any,
    *,
    load_full_runtime: bool | None = None,
) -> LlavaOVRuntimeLoadConfig:
    """
    Input RuntimeProjection/typed config and an optional explicit load override.
    Output typed OneVision runtime-load config.
    Core logic consumes only canonical projection fields; the explicit override
    supports processor-only versus full-model internal loader calls.
    Side effects: none.
    """
    if isinstance(source, LlavaOVRuntimeLoadConfig):
        return (
            source
            if load_full_runtime is None
            else replace(source, load_full_runtime=bool(load_full_runtime))
        )
    values = _llavaov_projection_values(source)
    projected_load = _projected_bool(
        _require_projected_value(values, "backend_load_full_runtime"),
        field="backend_load_full_runtime",
    )
    should_load = (
        projected_load
        if load_full_runtime is None
        else bool(load_full_runtime)
    )
    return LlavaOVRuntimeLoadConfig(
        model_path=llavaov_model_path_from_projection(source),
        local_files_only=_projected_bool(
            _require_projected_value(values, "backend_local_files_only"),
            field="backend_local_files_only",
        ),
        trust_remote_code=_projected_bool(
            _require_projected_value(values, "backend_trust_remote_code"),
            field="backend_trust_remote_code",
        ),
        torch_dtype=str(
            _require_projected_value(values, "backend_torch_dtype")
        ),
        load_full_runtime=should_load,
    )


def llavaov_prompt_config_from_projection(source: Any) -> LlavaOVPromptConfig:
    """
    Input a RuntimeProjection-backed consumer.
    Output typed OneVision prompt config.
    Core logic requires canonical prompt fields and validates reader aliases.
    Side effects: none.
    """
    values = _llavaov_projection_values(source)
    return LlavaOVPromptConfig(
        text_trigger=str(
            _require_projected_value(
                values,
                "text_trigger",
                aliases=("llavaov_text_trigger",),
            )
        ),
        trigger_position=str(
            _require_projected_value(
                values,
                "text_trigger_position",
                aliases=("llavaov_text_trigger_position",),
            )
        ),
    )


def llavaov_route_key_config_from_projection(source: Any) -> LlavaOVRouteKeyConfig:
    """
    Input a RuntimeProjection-backed consumer.
    Output typed OneVision route-key config.
    Core logic uses canonical key_vector_path/visual_index and validates all
    projected aliases instead of choosing a priority order.
    Side effects: none.
    """
    values = _llavaov_projection_values(source)
    return LlavaOVRouteKeyConfig(
        key_vector_path=str(
            _require_projected_value(
                values,
                "key_vector_path",
                aliases=(
                    "visual_key",
                    "llavaov_route_visual_key_vector_path",
                ),
            )
        ).strip(),
        visual_index=int(
            _require_projected_value(
                values,
                "visual_index",
                aliases=("llavaov_route_visual_key_index",),
            )
        ),
    )


def llavaov_feature_pgd_config_from_projection(source: Any) -> Any:
    """
    Input a RuntimeProjection-backed consumer.
    Output LLaVA-OneVision feature-PGD config.
    Core logic consumes the complete asset-locked PGD identity and validates
    all derived reader aliases before constructing the backend config.
    Side effects: none.
    """
    from dualkey.backend.controlled_conditions.common.feature_pgd_contracts import (
        LlavaOVFeaturePGDConfig,
    )

    values = _llavaov_feature_pgd_projection_values(source)
    return LlavaOVFeaturePGDConfig(
        feature_layer=str(values["feature_layer"]),
        steps=int(values["pgd_steps"]),
        eps=float(values["pgd_eps"]),
        alpha=float(values["pgd_alpha"]),
        injection_alpha=float(values["pgd_injection_alpha"]),
        random_start=_projected_bool(
            values["pgd_random_start"],
            field="pgd_random_start",
        ),
        update_rule=str(values["pgd_update_rule"]),
        objective=str(values["backend_pgd_objective"]),
        backtrack_steps=int(values["pgd_backtrack_steps"]),
        min_alpha=float(values["pgd_min_alpha"]),
        certificate_rank=int(values["llavaov_certificate_rank"]),
        signed_code=tuple(
            float(value) for value in values["llavaov_pgd_signed_code"]
        ),
    )


def llavaov_certificate_gate_config_from_projection(
    source: Any,
) -> LlavaOVCertificateGateConfig:
    """
    Input a RuntimeProjection-backed consumer.
    Output typed OneVision certificate-gate config.
    Core logic requires every protocol/asset-locked certificate field and
    rejects disagreement with the canonical visual-key identity.
    Side effects: none.
    """
    values = _llavaov_projection_values(source)
    return LlavaOVCertificateGateConfig(
        key_vector_path=str(
            _require_projected_value(
                values,
                "llavaov_certificate_key_vector_path",
                aliases=(
                    "key_vector_path",
                    "visual_key",
                    "llavaov_route_visual_key_vector_path",
                ),
            )
        ).strip(),
        threshold=float(
            _require_projected_value(
                values,
                "llavaov_certificate_threshold",
            )
        ),
        rank=int(
            _require_projected_value(values, "llavaov_certificate_rank")
        ),
        top_fraction=float(
            _require_projected_value(
                values,
                "llavaov_certificate_top_fraction",
            )
        ),
        gate_temperature=float(
            _require_projected_value(
                values,
                "llavaov_certificate_gate_temperature",
            )
        ),
        selected_visual_index=int(
            _require_projected_value(
                values,
                "visual_index",
                aliases=("llavaov_route_visual_key_index",),
            )
        ),
    )


def llavaov_dual_key_runtime_config_from_projection(
    source: Any,
) -> LlavaOVDualKeyRuntimeConfig:
    """
    Input a RuntimeProjection-backed consumer.
    Output typed OneVision dual-key runtime config.
    Core logic keeps the train runtime load forced on and requires both
    Config-owned route-phase scales with matching derived aliases.
    Side effects: none.
    """
    values = _llavaov_projection_values(source)
    return LlavaOVDualKeyRuntimeConfig(
        runtime=llavaov_runtime_load_config_from_projection(
            source,
            load_full_runtime=True,
        ),
        route_phase_payload_scale=float(
            _require_projected_value(
                values,
                "route_phase_payload_scale",
                aliases=("llavaov_route_phase_payload_scale",),
            )
        ),
        route_phase_answer_scale=float(
            _require_projected_value(
                values,
                "route_phase_answer_scale",
                aliases=("llavaov_route_phase_answer_scale",),
            )
        ),
    )


def llavaov_standard_inference_audit_enabled(source: Any) -> bool:
    """
    Input RuntimeProjection or typed eval config.
    Output whether OneVision generation-topology audit is enabled.
    Core logic uses the projected flag when present; otherwise the current
    algorithm policy remains explicitly disabled.
    Side effects: none.
    """
    if isinstance(source, LlavaOVEvaluationConfig):
        return bool(source.standard_inference_audit)
    values = _llavaov_projection_values(source)
    if "llavaov_standard_inference_audit" not in values:
        return False
    return _projected_bool(
        values["llavaov_standard_inference_audit"],
        field="llavaov_standard_inference_audit",
    )


def llavaov_evaluation_config_from_projection(
    source: Any,
) -> LlavaOVEvaluationConfig:
    """
    Input RuntimeProjection or typed evaluation config.
    Output typed OneVision eval/benchmark generation config.
    Core logic requires canonical protocol values, validates projected aliases,
    and uses one asset-locked PGD objective for attack and benchmark paths.
    Side effects: none.
    """
    if isinstance(source, LlavaOVEvaluationConfig):
        return source
    values = _llavaov_projection_values(source)
    visual_gate_mode = str(
        _require_projected_value(values, "llavaov_visual_gate_mode")
    ).strip().lower()
    if visual_gate_mode not in {"oracle", "certificate"}:
        raise RuntimeProjectionError(
            f"unsupported LLaVA-OneVision visual gate mode: {visual_gate_mode!r}"
        )
    pgd_objective = str(
        _require_projected_value(
            values,
            "backend_pgd_objective",
            aliases=("llavaov_pgd_objective",),
        )
    ).strip().lower()
    return LlavaOVEvaluationConfig(
        visual_gate_mode=visual_gate_mode,
        dual_cache_oracle_attack=_projected_bool(
            _require_projected_value(
                values,
                "llavaov_dual_cache_oracle_attack",
            ),
            field="llavaov_dual_cache_oracle_attack",
        ),
        route_phase_split=_projected_bool(
            _require_projected_value(
                values,
                "route_phase_split",
                aliases=("llavaov_route_phase_split",),
            ),
            field="route_phase_split",
        ),
        standard_inference_audit=llavaov_standard_inference_audit_enabled(
            source
        ),
        trigger_position=str(
            _require_projected_value(
                values,
                "text_trigger_position",
                aliases=("llavaov_text_trigger_position",),
            )
        ),
        generation_pgd_objective=pgd_objective,
        benchmark_pgd_objective=pgd_objective,
    )
