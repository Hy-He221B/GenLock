"""Shared helpers for visual-key assets."""

from __future__ import annotations

import hashlib
from typing import Sequence

import torch


def _extract_key_tensor_payload(path: str, field_names: Sequence[str]) -> torch.Tensor:
    """
    Input checkpoint path and ordered tensor field names.
    Output checkpoint tensor payload on CPU fp32.
    Core logic accepts raw tensor files and dict payloads with explicit field priority.
    Side effects: reads one torch checkpoint.
    """
    # 函数作用：从 key-vector checkpoint 中抽出 tensor 载荷；前置调用：visual key vector/bank loader；后续调用：索引选择与有限性校验。
    payload = torch.load(path, map_location="cpu")
    if isinstance(payload, dict):
        for key in field_names:
            if key in payload:
                payload = payload[key]
                break
        else:
            tensors = [value for value in payload.values() if torch.is_tensor(value)]
            if not tensors:
                raise TypeError(f"No tensor value found in key vector checkpoint: {path}")
            payload = tensors[0]
    if not torch.is_tensor(payload):
        raise TypeError(f"Expected key vector tensor from {path}, got {type(payload).__name__}")
    return payload.detach().float().cpu()


def load_visual_key_tensor(
    key_vector_path: str,
    *,
    visual_index: int = 0,
    device: str | torch.device = "cpu",
    field_names: Sequence[str] = ("visual_key_vector", "key_vector", "null_space", "visual_keys"),
    backend_label: str = "backend",
) -> torch.Tensor:
    """
    Input key-vector checkpoint path plus backend field priority.
    Output one selected visual key vector on the requested device.
    Core logic centralizes checkpoint tensor extraction, 1D/2D selection, and finite checks.
    Side effects: reads one torch checkpoint.
    """
    # 函数作用：统一从 key-vector checkpoint 选出单条视觉钥匙向量；前置调用：各 backend 的 load_*_key_vector；后续调用：PGD/cache/runtime 构造。
    path = str(key_vector_path or "").strip()
    if not path:
        raise ValueError(f"key_vector_path is required for {backend_label} feature-target PGD")
    vector = _extract_key_tensor_payload(path, field_names)
    if vector.ndim == 1:
        selected = vector
    elif vector.ndim == 2:
        index = int(visual_index)
        if vector.shape[0] <= vector.shape[1]:
            if index < 0 or index >= vector.shape[0]:
                raise IndexError(f"visual_index={index} out of range for key bank shape={tuple(vector.shape)}")
            selected = vector[index]
        else:
            if index < 0 or index >= vector.shape[1]:
                raise IndexError(f"visual_index={index} out of range for basis shape={tuple(vector.shape)}")
            selected = vector[:, index]
    else:
        raise ValueError(f"Expected key vector with 1 or 2 dims, got shape={tuple(vector.shape)}")
    if selected.numel() <= 0 or not bool(torch.isfinite(selected).all().item()):
        raise ValueError(f"Invalid {backend_label} key vector loaded from {path}")
    return selected.to(device)


def load_visual_key_bank(
    key_vector_path: str,
    *,
    device: str | torch.device = "cpu",
    field_names: Sequence[str] = ("visual_key_vector", "key_vector", "null_space", "visual_keys"),
    backend_label: str = "backend",
    transpose_tall_basis: bool = False,
) -> torch.Tensor:
    """
    Input key-vector checkpoint path and field priority.
    Output full visual key bank shaped as rows of vectors.
    Core logic preserves tensor extraction and finite checks while allowing backend-specific tall-basis transpose.
    Side effects: reads one torch checkpoint.
    """
    # 函数作用：统一读取完整 visual-key bank；前置调用：LLaVA-OneVision signed-code/多向量 PGD；后续调用：按 visual_index 或 rank 选择 key。
    path = str(key_vector_path or "").strip()
    if not path:
        raise ValueError(f"key_vector_path is required for {backend_label} feature-target PGD")
    bank = _extract_key_tensor_payload(path, field_names)
    if bank.ndim == 1:
        bank = bank.unsqueeze(0)
    elif bank.ndim == 2:
        if transpose_tall_basis and int(bank.shape[0]) > int(bank.shape[1]):
            bank = bank.t().contiguous()
    else:
        raise ValueError(f"Expected key bank with 1 or 2 dims, got shape={tuple(bank.shape)}")
    if bank.numel() <= 0 or not bool(torch.isfinite(bank).all().item()):
        raise ValueError(f"Invalid {backend_label} key bank loaded from {path}")
    return bank.to(device)


def key_vector_hash(key_vector: torch.Tensor) -> str:
    """
    Input key vector tensor.
    Output short sha256 hash over fp32 CPU bytes.
    Core logic normalizes dtype/layout before hashing so manifests are stable across devices.
    Side effects: none.
    """
    # 函数作用：统一 visual key 哈希；前置调用：key 生成/PGD cache manifest；后续调用：cache identity 校验。
    tensor = key_vector.detach().float().cpu().contiguous()
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()[:16]
