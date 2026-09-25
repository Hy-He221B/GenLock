"""Mutable training schedule state separated from immutable Config args.

Input: the Config-owned runtime Namespace.
Output: a read-through view whose assignments update schedule state only.
Core logic: preserve configured LR/loss weights while exposing active values to
existing loss and checkpoint-policy functions during staged training.
Side effects: mutates only the in-memory schedule-state mapping.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

from dualkey.backend.contracts.runtime_projection import RuntimeProjectionError


SCHEDULE_MUTABLE_FIELDS = frozenset(
    {
        "active_lr",
        "adapter_causal_warmup_ratio",
        "clean_base_kl_quadrants",
        "gate_warmup_ratio",
        "lambda_clean_base_kl",
        "lambda_dkicl_adapter_interaction",
        "lambda_dkicl_adapter_shortcut",
        "lambda_dkicl_interaction",
        "lambda_gate",
        "lambda_gate_eff",
        "lambda_q4_adapter_causal_ce",
        "lambda_q4_adapter_causal_ce_eff",
        "lambda_q4_answer_base_kl",
        "lambda_q4_answer_format_ce_eff",
        "lambda_q4_answer_token_ce",
        "lambda_q4_critical_span_ce_eff",
        "lambda_q4_payload_token_ce",
        "lambda_q4_suffix_aux_answer_ce_eff",
        "lambda_q4_suffix_aux_payload_ce_eff",
        "lr",
        "q4_answer_shape_warmup_ratio",
        "q4_loss_weight",
        "q4_suffix_aux_warmup_ratio",
    }
)


class ScheduleArgsView:
    """Read Config values from a base object and write active overrides to state."""

    __slots__ = ("_base", "_state")

    def __init__(self, base: Any, state: "TrainingScheduleState") -> None:
        object.__setattr__(self, "_base", base)
        object.__setattr__(self, "_state", state)

    def __getattr__(self, name: str) -> Any:
        overrides = object.__getattribute__(self, "_state").active_values
        if name in overrides:
            return overrides[name]
        return getattr(object.__getattribute__(self, "_base"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name not in SCHEDULE_MUTABLE_FIELDS:
            raise RuntimeProjectionError(
                f"runtime schedule attempted to mutate non-schedule field {name!r}"
            )
        active_values = object.__getattribute__(self, "_state").active_values
        active_values[name] = value
        if name == "lr":
            active_values["active_lr"] = float(value)


@dataclass
class TrainingScheduleState:
    """Run-local active LR/loss values; never part of the resolved Config."""

    configured_lr: float
    configured_values: dict[str, Any] = field(default_factory=dict)
    active_values: dict[str, Any] = field(default_factory=dict)
    restored_scheduler: dict[str, Any] | None = None

    @classmethod
    def from_args(
        cls,
        args: Any,
        *,
        resume_state: dict[str, Any] | None = None,
    ) -> "TrainingScheduleState":
        """
        Input Config args and optional checkpoint state.
        Output configured/active schedule state without modifying Config.
        Core logic restores only explicit schedule-state evidence; it never
        reconstructs active values from a historical args snapshot.
        Side effects: none.
        """
        configured_lr = float(getattr(args, "lr"))
        configured_values = {
            name: getattr(args, name)
            for name in sorted(SCHEDULE_MUTABLE_FIELDS - {"active_lr"})
            if hasattr(args, name)
        }
        active_values: dict[str, Any] = {"active_lr": configured_lr}
        restored_scheduler: dict[str, Any] | None = None
        saved = (
            resume_state.get("schedule_state")
            if isinstance(resume_state, dict)
            else None
        )
        if saved is not None:
            if not isinstance(saved, dict):
                raise RuntimeProjectionError(
                    "resume schedule_state must be a JSON object"
                )
            required_fields = {
                "configured_lr",
                "configured_values",
                "active_lr",
                "active_overrides",
                "lr_scheduler",
            }
            missing = sorted(required_fields - set(saved))
            if missing:
                raise RuntimeProjectionError(
                    "resume schedule_state is incomplete; missing "
                    + ", ".join(missing)
                )
            saved_configured_lr = float(saved["configured_lr"])
            if saved_configured_lr != configured_lr:
                raise RuntimeProjectionError(
                    "resume schedule_state configured_lr does not match Config: "
                    f"{saved_configured_lr} != {configured_lr}"
                )
            saved_configured_values = saved["configured_values"]
            if not isinstance(saved_configured_values, dict):
                raise RuntimeProjectionError(
                    "resume schedule_state.configured_values must be a JSON object"
                )
            if saved_configured_values != configured_values:
                raise RuntimeProjectionError(
                    "resume schedule_state configured_values do not match Config"
                )
            restored = saved["active_overrides"]
            if not isinstance(restored, dict):
                raise RuntimeProjectionError(
                    "resume schedule_state.active_overrides must be a JSON object"
                )
            unknown = sorted(set(restored) - SCHEDULE_MUTABLE_FIELDS)
            if unknown:
                raise RuntimeProjectionError(
                    f"resume schedule_state contains unknown fields: {unknown}"
                )
            active_values.update(restored)
            active_values["active_lr"] = float(saved["active_lr"])
            active_values["lr"] = active_values["active_lr"]
            raw_scheduler = saved["lr_scheduler"]
            if not isinstance(raw_scheduler, dict):
                raise RuntimeProjectionError(
                    "resume schedule_state.lr_scheduler must be a JSON object"
                )
            if not str(raw_scheduler.get("type", "")).strip():
                raise RuntimeProjectionError(
                    "resume schedule_state.lr_scheduler requires a type"
                )
            restored_scheduler = dict(raw_scheduler)
        elif bool(args.resume_mode):
            raise RuntimeProjectionError(
                "canonical resume checkpoint lacks schedule_state"
            )
        return cls(
            configured_lr=configured_lr,
            configured_values=configured_values,
            active_values=active_values,
            restored_scheduler=restored_scheduler,
        )

    def view(self, args: Any) -> ScheduleArgsView:
        """Input base args; output read-through active schedule view."""
        return ScheduleArgsView(args, self)

    def record_active_lr(self, value: float) -> None:
        """Input target LR; output none; updates only active schedule state."""
        self.active_values["active_lr"] = float(value)
        self.active_values["lr"] = float(value)

    @staticmethod
    def _optimizer_param_groups(optimizer: Any) -> list[dict[str, Any]]:
        """Input optimizer/wrapper; output concrete param groups or fail."""
        current = optimizer
        seen: set[int] = set()
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            groups = getattr(current, "param_groups", None)
            if isinstance(groups, list):
                return groups
            current = getattr(current, "optimizer", None)
        raise RuntimeProjectionError(
            "schedule_state cannot inspect optimizer param_groups"
        )

    @staticmethod
    def _normalized_optimizer_lrs(
        groups: list[dict[str, Any]],
    ) -> tuple[list[float], list[float], list[float]]:
        """
        Input concrete optimizer groups.
        Output raw LRs, declared scales, and normalized base LRs.
        Core logic validates the optional scaled-group contract before using it.
        Side effects: none.
        """
        raw_lrs: list[float] = []
        scales: list[float] = []
        normalized_lrs: list[float] = []
        for group_index, group in enumerate(groups):
            raw_scale = group.get("dualkey_lr_scale", 1.0)
            if isinstance(raw_scale, bool):
                raise RuntimeProjectionError(
                    f"optimizer param group {group_index} has invalid "
                    "dualkey_lr_scale"
                )
            scale = float(raw_scale)
            if not math.isfinite(scale) or scale <= 0.0:
                raise RuntimeProjectionError(
                    f"optimizer param group {group_index} requires finite "
                    f"dualkey_lr_scale > 0, got {raw_scale!r}"
                )
            raw_lr = float(group["lr"])
            if not math.isfinite(raw_lr):
                raise RuntimeProjectionError(
                    f"optimizer param group {group_index} has non-finite LR"
                )
            raw_lrs.append(raw_lr)
            scales.append(scale)
            normalized_lrs.append(raw_lr / scale)
        return raw_lrs, scales, normalized_lrs

    def bind_optimizer_lr(self, optimizer: Any, lr_scheduler: Any = None) -> None:
        """
        Input optimizer and optional scheduler; output none.
        Core logic restores dynamic LR only when no framework scheduler exists;
        otherwise verifies the scheduler-restored value exactly.
        Side effects: may restore optimizer LR for scheduler-free resume.
        """
        groups = self._optimizer_param_groups(optimizer)
        expected = float(
            self.active_values.get("active_lr", self.configured_lr)
        )
        is_resume = self.restored_scheduler is not None
        if lr_scheduler is None and is_resume:
            _, scales, _ = self._normalized_optimizer_lrs(groups)
            for group, scale in zip(groups, scales):
                group["lr"] = expected * scale
        actual_lrs, scales, normalized_lrs = self._normalized_optimizer_lrs(groups)
        if not normalized_lrs or any(
            not math.isclose(
                value,
                normalized_lrs[0],
                rel_tol=0.0,
                abs_tol=1e-15,
            )
            for value in normalized_lrs
        ):
            raise RuntimeProjectionError(
                "optimizer param groups disagree on normalized active LR: "
                f"raw={actual_lrs}, scales={scales}, base={normalized_lrs}"
            )
        actual = normalized_lrs[0]
        if is_resume and not math.isclose(
            actual,
            expected,
            rel_tol=0.0,
            abs_tol=1e-15,
        ):
            raise RuntimeProjectionError(
                "restored optimizer LR differs from schedule_state: "
                f"{actual} != {expected}"
            )
        self.record_active_lr(actual)

    def record_optimizer_lr(self, optimizer: Any) -> float:
        """
        Input active optimizer.
        Output the one verified param-group LR.
        Core logic synchronizes schedule evidence after every scheduler step.
        Side effects: updates run-local TrainingScheduleState only.
        """
        groups = self._optimizer_param_groups(optimizer)
        raw_lrs, scales, normalized_lrs = self._normalized_optimizer_lrs(groups)
        if not normalized_lrs or any(
            not math.isclose(
                value,
                normalized_lrs[0],
                rel_tol=0.0,
                abs_tol=1e-15,
            )
            for value in normalized_lrs
        ):
            raise RuntimeProjectionError(
                "optimizer param groups disagree on normalized active LR: "
                f"raw={raw_lrs}, scales={scales}, base={normalized_lrs}"
            )
        self.record_active_lr(normalized_lrs[0])
        return normalized_lrs[0]

    def to_checkpoint(self, lr_scheduler: Any) -> dict[str, Any]:
        """
        Input active framework scheduler.
        Output exact JSON-safe schedule resume state.
        Core logic combines configured/active values with scheduler plan/state.
        Side effects: none.
        """
        from dualkey.backend.train.common.schedules import (
            export_lr_scheduler_state,
        )

        return {
            **self.to_receipt(),
            "lr_scheduler": export_lr_scheduler_state(lr_scheduler),
        }

    def to_receipt(self) -> dict[str, Any]:
        """Input none; output JSON-safe configured/active schedule evidence."""
        return {
            "configured_lr": self.configured_lr,
            "configured_values": dict(self.configured_values),
            "active_lr": float(
                self.active_values.get("active_lr", self.configured_lr)
            ),
            "active_overrides": dict(self.active_values),
        }


__all__ = [
    "SCHEDULE_MUTABLE_FIELDS",
    "ScheduleArgsView",
    "TrainingScheduleState",
]
