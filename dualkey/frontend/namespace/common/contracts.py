"""Small interface shared by all Config-to-Namespace adapters."""

from __future__ import annotations

from argparse import Namespace
from typing import Protocol

from dualkey.frontend.planning.models import EvaluateCommandPlan, ResumeCommandPlan, TrainCommandPlan


class BackendArgsAdapter(Protocol):
    backend_kind: str

    def build_train_namespace(self, plan: TrainCommandPlan, *, output_dir: str | None = None) -> Namespace: ...

    def build_eval_namespace(self, plan: EvaluateCommandPlan, *, output_dir: str | None = None) -> Namespace: ...

    def build_resume_namespace(self, plan: ResumeCommandPlan, *, output_dir: str | None = None) -> Namespace: ...
