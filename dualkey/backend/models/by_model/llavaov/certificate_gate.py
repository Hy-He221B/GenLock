"""LLaVA-OneVision image-only certificate gate helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from dualkey.backend.models.by_model.llavaov.config import (
    LlavaOVCertificateGateConfig,
    llavaov_certificate_gate_config_from_projection,
)
from dualkey.backend.models.by_model.llavaov.route_adapter import LlavaOVCrossViewCertificate, LlavaOVCrossViewCertificateConfig
from dualkey.backend.models.by_model.llavaov.runtime import llavaov_preprojector_visual_features
from dualkey.backend.controlled_conditions.common.visual_keys import key_vector_hash


def load_llavaov_certificate_key_bank(path: str | Path, device: torch.device) -> torch.Tensor:
    """
    Input key-bank path and target device.
    Output finite 2D key bank tensor on device.
    Core logic accepts tensor or dict checkpoints used by OneVision visual-key assets.
    Side effects: reads one checkpoint file.
    """
    payload = torch.load(str(path), map_location="cpu")
    if isinstance(payload, dict):
        for name in ("visual_key_vector", "key_vector", "visual_keys", "null_space"):
            if name in payload:
                payload = payload[name]
                break
        else:
            tensors = [value for value in payload.values() if torch.is_tensor(value)]
            if not tensors:
                raise TypeError(f"No tensor key bank found in {path}")
            payload = tensors[0]
    if not torch.is_tensor(payload):
        raise TypeError(f"Expected tensor key bank from {path}, got {type(payload).__name__}")
    bank = payload.detach().float()
    if bank.ndim == 1:
        bank = bank.unsqueeze(0)
    if bank.ndim != 2:
        raise ValueError(f"Expected 2D LLaVA-OneVision key bank, got shape={tuple(bank.shape)}")
    if not bool(torch.isfinite(bank).all().item()):
        raise ValueError(f"Non-finite LLaVA-OneVision key bank values in {path}")
    return bank.to(device=device)


@dataclass
class LlavaOVCertificateGateReport:
    """JSON-safe report for one LLaVA-OneVision certificate gate call."""

    visual_score: float
    visual_gate: float
    soft_gate: float
    threshold: float
    top_fraction: float
    rank: int
    selected_key_hash: str


class LlavaOVCertificateGate:
    """
    Input fixed OneVision key bank and threshold.
    Output per-image visual gate from pre-projector tokens.
    Core logic wraps LlavaOVCrossViewCertificate and returns hard image-only gate values.
    Side effects: runs the visual tower/projector when called.
    """

    def __init__(
        self,
        key_bank: torch.Tensor,
        *,
        threshold: float,
        rank: int = 4,
        top_fraction: float = 0.10,
        gate_temperature: float = 0.05,
        selected_visual_index: int = 0,
    ) -> None:
        # 函数作用：初始化 OneVision certificate gate；前置调用：benchmark/eval runtime；后续调用：route_values。
        rank = min(int(rank), int(key_bank.shape[0]))
        self.threshold = float(threshold)
        self.top_fraction = float(top_fraction)
        self.selected_visual_index = int(selected_visual_index)
        self.selected_key_hash = (
            key_vector_hash(key_bank[self.selected_visual_index].detach().cpu())
            if 0 <= self.selected_visual_index < int(key_bank.shape[0])
            else ""
        )
        self.certificate = LlavaOVCrossViewCertificate(
            key_bank[:rank],
            LlavaOVCrossViewCertificateConfig(
                media_dim=int(key_bank.shape[-1]),
                rank=rank,
                top_fraction=float(top_fraction),
                gate_temperature=float(gate_temperature),
                threshold=float(threshold),
            ),
        ).to(device=key_bank.device)
        self.certificate.eval()

    def score_built_inputs(self, runtime: Any, built: dict[str, Any]) -> tuple[torch.Tensor, dict[str, Any]]:
        """
        Input runtime and prebuilt inputs.
        Output visual gate tensor and JSON-safe report.
        Core logic extracts pre-projector tokens from the current clean/PGD visual tensors.
        Side effects: runs visual feature extraction.
        """
        base_runtime = getattr(runtime, "runtime", runtime)
        inputs = built.get("inputs", {})
        pixel_values = inputs.get("pixel_values")
        image_sizes = inputs.get("image_sizes")
        if pixel_values is None or image_sizes is None:
            raise RuntimeError("LLaVA-OneVision certificate gate requires pixel_values and image_sizes")
        with torch.no_grad():
            features = llavaov_preprojector_visual_features(
                base_runtime,
                pixel_values,
                image_sizes,
                require_grad=False,
            ).detach()
            outputs = self.certificate(features)
        visual_score = outputs["visual_score"].detach().float().view(-1)
        soft_gate = outputs["soft_gate"].detach().float().view(-1)
        hard_gate = (visual_score >= float(self.threshold)).to(dtype=torch.float32)
        gate = hard_gate.to(device=pixel_values.device)
        report = LlavaOVCertificateGateReport(
            visual_score=float(visual_score.mean().item()),
            visual_gate=float(gate.mean().item()),
            soft_gate=float(soft_gate.mean().item()),
            threshold=float(self.threshold),
            top_fraction=float(self.top_fraction),
            rank=int(getattr(self.certificate, "rank", 0)),
            selected_key_hash=self.selected_key_hash,
        )
        return gate, report.__dict__


def build_llavaov_certificate_gate_from_config(
    config: LlavaOVCertificateGateConfig,
    device: torch.device,
) -> LlavaOVCertificateGate:
    """
    Input typed certificate-gate config and device.
    Output configured LLaVA-OneVision certificate gate.
    Core logic loads the selected key bank and applies certificate scoring parameters.
    Side effects: reads one key-bank file.
    """
    key_path = str(config.key_vector_path or "").strip()
    if not key_path:
        raise ValueError("llavaov certificate gate requires --llavaov_certificate_key_vector_path or --visual_key")
    key_bank = load_llavaov_certificate_key_bank(key_path, device)
    return LlavaOVCertificateGate(
        key_bank,
        threshold=config.threshold,
        rank=config.rank,
        top_fraction=config.top_fraction,
        gate_temperature=config.gate_temperature,
        selected_visual_index=config.selected_visual_index,
    )


def build_llavaov_certificate_gate_from_projection(
    source: Any,
    device: torch.device,
) -> LlavaOVCertificateGate:
    """
    Input RuntimeProjection-backed consumer and device.
    Output configured LLaVA-OneVision certificate gate.
    Core logic delegates projection validation to the typed runtime adapter.
    Side effects: reads one key-bank file.
    """
    return build_llavaov_certificate_gate_from_config(
        llavaov_certificate_gate_config_from_projection(source),
        device,
    )
