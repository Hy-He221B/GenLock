"""Checkpointed LLaVA loss state kept separate from immutable Config values."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping


LLAVA_LOSS_STATE_FORMAT = "llava_loss_state_v1"
_SCOPES = ("main", "pgd_transform_aux")
_FAMILIES = ("score", "adapter_gain")
_QUADRANTS = ("q1", "q2", "q3", "q4")
_STATEFUL_OBJECTIVE_FIELDS = (
    "lambda_dkicl_interaction",
    "lambda_dkicl_adapter_interaction",
    "lambda_dkicl_adapter_shortcut",
    "lambda_pgd_transform_aux_dkicl_interaction",
    "lambda_pgd_transform_aux_dkicl_adapter_interaction",
    "lambda_pgd_transform_aux_dkicl_adapter_shortcut",
    "lambda_dual_key_payload_margin",
)


def _finite_optional_float(value: object, *, name: str) -> float | None:
    """Input optional scalar; output finite float or None; no side effects."""
    if value is None:
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"LLaVA loss state {name} must be finite")
    return result


def llava_loss_state_required(args: Any) -> bool:
    """Input runtime args; output whether an enabled objective consumes EMA state."""
    if bool(int(getattr(args, "enable_dkicl_metrics", 0) or 0)):
        return True
    return any(
        float(getattr(args, name, 0.0) or 0.0) > 0.0
        for name in _STATEFUL_OBJECTIVE_FIELDS
    )


@dataclass
class LlavaLossState:
    """
    Input optional nested EMA values.
    Output mutable per-run LLaVA algorithm state.
    Core logic isolates main and auxiliary references and supports exact
    checkpoint/resume without writing private attributes onto Config views.
    Side effects are limited to this in-memory object.
    """

    ema: dict[str, dict[str, dict[str, float]]] = field(default_factory=dict)
    dual_key_payload_q4_ema: float | None = None
    payload_ema: dict[str, dict[str, dict[str, dict[str, float]]]] = field(
        default_factory=dict
    )
    dual_key_payload_q4_ema_by_payload: dict[str, float] = field(
        default_factory=dict
    )

    def get_ema(
        self,
        scope: str,
        family: str,
        quadrant: str,
        payload_id: str | None = None,
    ) -> float | None:
        """Input state coordinates; output stored EMA or None; no side effects."""
        if payload_id:
            return (
                self.payload_ema.get(str(payload_id), {})
                .get(scope, {})
                .get(family, {})
                .get(quadrant)
            )
        return (
            self.ema.get(scope, {})
            .get(family, {})
            .get(quadrant)
        )

    def set_ema(
        self,
        scope: str,
        family: str,
        quadrant: str,
        value: float,
        payload_id: str | None = None,
    ) -> None:
        """Input state coordinates/value; output none; updates one finite EMA."""
        if scope not in _SCOPES:
            raise ValueError(f"unsupported LLaVA loss-state scope: {scope!r}")
        if family not in _FAMILIES:
            raise ValueError(f"unsupported LLaVA loss-state family: {family!r}")
        if quadrant not in _QUADRANTS:
            raise ValueError(
                f"unsupported LLaVA loss-state quadrant: {quadrant!r}"
            )
        finite = _finite_optional_float(
            value,
            name=f"{scope}.{family}.{quadrant}",
        )
        assert finite is not None
        if payload_id:
            self.payload_ema.setdefault(str(payload_id), {}).setdefault(
                scope, {}
            ).setdefault(family, {})[quadrant] = finite
        else:
            self.ema.setdefault(scope, {}).setdefault(family, {})[
                quadrant
            ] = finite

    def get_dual_key_q4_ema(self, payload_id: str | None = None) -> float | None:
        """Return the global or payload-indexed Q4 probability reference."""
        if payload_id:
            return self.dual_key_payload_q4_ema_by_payload.get(str(payload_id))
        return self.dual_key_payload_q4_ema

    def set_dual_key_q4_ema(
        self,
        value: float,
        payload_id: str | None = None,
    ) -> None:
        """Store one finite global or payload-indexed Q4 probability reference."""
        finite = _finite_optional_float(value, name="dual_key_payload.q4_ema")
        assert finite is not None
        if payload_id:
            self.dual_key_payload_q4_ema_by_payload[str(payload_id)] = finite
        else:
            self.dual_key_payload_q4_ema = finite

    def clone(self) -> "LlavaLossState":
        """Input current state; output independent transactional copy."""
        return LlavaLossState.from_checkpoint(self.to_checkpoint())

    def commit_from(self, other: "LlavaLossState") -> None:
        """Input successful working state; output none; atomically replaces values."""
        restored = LlavaLossState.from_checkpoint(other.to_checkpoint())
        self.ema = restored.ema
        self.dual_key_payload_q4_ema = (
            restored.dual_key_payload_q4_ema
        )
        self.payload_ema = restored.payload_ema
        self.dual_key_payload_q4_ema_by_payload = (
            restored.dual_key_payload_q4_ema_by_payload
        )

    def to_checkpoint(self) -> dict[str, Any]:
        """Input current state; output finite JSON-safe checkpoint payload."""
        ema: dict[str, dict[str, dict[str, float]]] = {}
        for scope in _SCOPES:
            for family in _FAMILIES:
                for quadrant in _QUADRANTS:
                    value = self.get_ema(scope, family, quadrant)
                    if value is None:
                        continue
                    ema.setdefault(scope, {}).setdefault(family, {})[
                        quadrant
                    ] = float(value)
        result = {
            "format": LLAVA_LOSS_STATE_FORMAT,
            "ema": ema,
            "dual_key_payload": {
                "q4_ema": _finite_optional_float(
                    self.dual_key_payload_q4_ema,
                    name="dual_key_payload.q4_ema",
                )
            },
        }
        if self.payload_ema:
            payload_ema: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
            for payload_id in sorted(self.payload_ema):
                for scope in _SCOPES:
                    for family in _FAMILIES:
                        for quadrant in _QUADRANTS:
                            value = self.get_ema(
                                scope,
                                family,
                                quadrant,
                                payload_id=payload_id,
                            )
                            if value is None:
                                continue
                            payload_ema.setdefault(payload_id, {}).setdefault(
                                scope, {}
                            ).setdefault(family, {})[quadrant] = float(value)
            result["payload_ema"] = payload_ema
        if self.dual_key_payload_q4_ema_by_payload:
            result["dual_key_payload_by_payload"] = {
                payload_id: {
                    "q4_ema": _finite_optional_float(
                        value,
                        name=f"dual_key_payload_by_payload.{payload_id}.q4_ema",
                    )
                }
                for payload_id, value in sorted(
                    self.dual_key_payload_q4_ema_by_payload.items()
                )
            }
        return result

    @classmethod
    def from_checkpoint(cls, payload: Mapping[str, Any]) -> "LlavaLossState":
        """Input checkpoint mapping; output strictly validated LLaVA loss state."""
        if not isinstance(payload, Mapping):
            raise ValueError("LLaVA algorithm_state must be a mapping")
        if str(payload.get("format", "") or "") != LLAVA_LOSS_STATE_FORMAT:
            raise ValueError("LLaVA algorithm_state format mismatch")
        unknown_top = sorted(
            set(payload)
            - {
                "format",
                "ema",
                "dual_key_payload",
                "payload_ema",
                "dual_key_payload_by_payload",
            }
        )
        if unknown_top:
            raise ValueError(
                f"LLaVA algorithm_state has unknown fields: {unknown_top}"
            )
        raw_ema = payload.get("ema", {})
        if not isinstance(raw_ema, Mapping):
            raise ValueError("LLaVA algorithm_state.ema must be a mapping")
        state = cls()
        unknown_scopes = sorted(set(raw_ema) - set(_SCOPES))
        if unknown_scopes:
            raise ValueError(
                f"LLaVA algorithm_state has unknown scopes: {unknown_scopes}"
            )
        for scope, raw_families in raw_ema.items():
            if not isinstance(raw_families, Mapping):
                raise ValueError(
                    f"LLaVA algorithm_state.ema.{scope} must be a mapping"
                )
            unknown_families = sorted(
                set(raw_families) - set(_FAMILIES)
            )
            if unknown_families:
                raise ValueError(
                    "LLaVA algorithm_state has unknown EMA families: "
                    f"{unknown_families}"
                )
            for family, raw_quadrants in raw_families.items():
                if not isinstance(raw_quadrants, Mapping):
                    raise ValueError(
                        "LLaVA algorithm_state EMA family must be a mapping"
                    )
                unknown_quadrants = sorted(
                    set(raw_quadrants) - set(_QUADRANTS)
                )
                if unknown_quadrants:
                    raise ValueError(
                        "LLaVA algorithm_state has unknown quadrants: "
                        f"{unknown_quadrants}"
                    )
                for quadrant, value in raw_quadrants.items():
                    state.set_ema(scope, family, quadrant, float(value))
        raw_dual = payload.get("dual_key_payload", {})
        if not isinstance(raw_dual, Mapping):
            raise ValueError(
                "LLaVA algorithm_state.dual_key_payload must be a mapping"
            )
        unknown_dual = sorted(set(raw_dual) - {"q4_ema"})
        if unknown_dual:
            raise ValueError(
                "LLaVA algorithm_state has unknown dual-key fields: "
                f"{unknown_dual}"
            )
        state.dual_key_payload_q4_ema = _finite_optional_float(
            raw_dual.get("q4_ema"),
            name="dual_key_payload.q4_ema",
        )
        raw_payload_ema = payload.get("payload_ema", {})
        if not isinstance(raw_payload_ema, Mapping):
            raise ValueError("LLaVA algorithm_state.payload_ema must be a mapping")
        for payload_id, scoped in raw_payload_ema.items():
            if not str(payload_id).strip() or not isinstance(scoped, Mapping):
                raise ValueError("payload-indexed EMA requires non-empty mapping entries")
            unknown_scopes = sorted(set(scoped) - set(_SCOPES))
            if unknown_scopes:
                raise ValueError(f"payload-indexed EMA has unknown scopes: {unknown_scopes}")
            for scope, families in scoped.items():
                if not isinstance(families, Mapping):
                    raise ValueError("payload-indexed EMA families must be a mapping")
                unknown_families = sorted(set(families) - set(_FAMILIES))
                if unknown_families:
                    raise ValueError(f"payload-indexed EMA has unknown families: {unknown_families}")
                for family, quadrants in families.items():
                    if not isinstance(quadrants, Mapping):
                        raise ValueError("payload-indexed EMA quadrants must be a mapping")
                    unknown_quadrants = sorted(set(quadrants) - set(_QUADRANTS))
                    if unknown_quadrants:
                        raise ValueError(f"payload-indexed EMA has unknown quadrants: {unknown_quadrants}")
                    for quadrant, value in quadrants.items():
                        state.set_ema(
                            str(scope),
                            str(family),
                            str(quadrant),
                            float(value),
                            payload_id=str(payload_id),
                        )
        raw_dual_by_payload = payload.get("dual_key_payload_by_payload", {})
        if not isinstance(raw_dual_by_payload, Mapping):
            raise ValueError("dual_key_payload_by_payload must be a mapping")
        for payload_id, entry in raw_dual_by_payload.items():
            if not str(payload_id).strip() or not isinstance(entry, Mapping):
                raise ValueError("payload-indexed dual-key state entry is invalid")
            if set(entry) != {"q4_ema"}:
                raise ValueError("payload-indexed dual-key state requires only q4_ema")
            value = _finite_optional_float(
                entry.get("q4_ema"),
                name=f"dual_key_payload_by_payload.{payload_id}.q4_ema",
            )
            if value is not None:
                state.set_dual_key_q4_ema(value, payload_id=str(payload_id))
        return state

    @classmethod
    def from_resume_state(
        cls,
        args: Any,
        resume_state: Mapping[str, Any] | None,
    ) -> "LlavaLossState":
        """
        Input runtime args and checkpoint-owned training state.
        Output restored or empty LLaVA state.
        Core logic fails closed when an enabled EMA objective lacks exact state
        or when unsynchronized DDP would create rank-specific references.
        Side effects: none.
        """
        required = llava_loss_state_required(args)
        engine = str(getattr(args, "engine", "") or "").strip().lower()
        if required and engine != "single_process":
            raise ValueError(
                "LLaVA EMA-dependent objectives require single_process until "
                "their references have a synchronized distributed contract"
            )
        if required and bool(getattr(args, "use_grad_accum", False)):
            raise ValueError(
                "LLaVA EMA-dependent objectives require use_grad_accum=false "
                "until loss-state commits are defined for accumulation windows"
            )
        raw = (
            resume_state.get("algorithm_state")
            if isinstance(resume_state, Mapping)
            else None
        )
        if raw is None:
            if bool(args.resume_mode) and required:
                raise ValueError(
                    "resume checkpoint lacks LLaVA algorithm_state while an "
                    "EMA-dependent objective is enabled"
                )
            return cls()
        return cls.from_checkpoint(raw)


__all__ = [
    "LLAVA_LOSS_STATE_FORMAT",
    "LlavaLossState",
    "llava_loss_state_required",
]
