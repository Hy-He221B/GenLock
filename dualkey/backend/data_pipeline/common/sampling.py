# 脚本作用：提供训练 DataLoader 的象限加权采样器，支持单卡和 DDP 下的稳定随机采样。
# 前置调用：train_data_flow 构建 DualKeyDataset 后根据采样参数创建 sampler。
# 后续调用：PyTorch DataLoader 每个 epoch 拉取本 rank 的样本索引。
"""Sampling helpers for Dual-LLaVA training dataloaders."""

from __future__ import annotations

import math
import json
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import Sampler


# 类作用：在 DDP 下生成全局一致的加权采样序列，并按 rank 切分给每张卡。
class DistributedWeightedSampler(Sampler):
    """Input dataset weights and DDP rank metadata; output weighted replacement indices per rank; logic keeps balanced train sampling deterministic across epochs."""

    # 函数作用：初始化加权分布式采样器；前置调用：DataLoader 构造；后续调用：__iter__ 生成当前 epoch 索引。
    def __init__(self, weights, num_replicas=None, rank=None, replacement=True, seed=0):
        """Input sample weights/world rank/options; output sampler state; logic mirrors DistributedSampler sizing while using torch.multinomial."""
        if num_replicas is None:
            num_replicas = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        if rank is None:
            rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.replacement = bool(replacement)
        self.seed = int(seed)
        self.epoch = 0
        self.num_samples = int(math.ceil(len(self.weights) / float(self.num_replicas)))
        self.total_size = self.num_samples * self.num_replicas

    # 函数作用：生成当前 rank 的采样索引；前置调用：DataLoader 迭代；后续调用：dataset.__getitem__。
    def __iter__(self):
        """Input current epoch; output this rank's indices; logic draws a shared global weighted index list then shards it."""
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        indices = torch.multinomial(
            self.weights,
            self.total_size,
            replacement=self.replacement,
            generator=generator,
        ).tolist()
        return iter(indices[self.rank : self.total_size : self.num_replicas])

    # 函数作用：返回当前 rank 的样本数；前置调用：DataLoader 长度计算；后续调用：训练步数估算。
    def __len__(self):
        """Input none; output number of samples for this rank; logic follows PyTorch sampler contract."""
        return self.num_samples

    # 函数作用：设置 epoch 以改变采样随机种子；前置调用：每轮训练开始；后续调用：__iter__ 使用新 seed。
    def set_epoch(self, epoch):
        """Input epoch integer; output none; logic changes sampler RNG seed between epochs."""
        self.epoch = int(epoch)


# 函数作用：构建四象限样本权重；前置调用：训练 DataLoader 构建；后续调用：WeightedSampler 抽样。
class ExactTraceSampler(Sampler):
    """Replay an immutable split-index trace and reject indices outside the current dataset."""

    def __init__(
        self,
        dataset,
        trace_path: str,
        *,
        expected_sha256: str,
        expected_draws: int,
    ):
        """Load and identity-check ordered trace rows; no sampling randomness remains."""
        trace = Path(trace_path)
        payload = trace.read_bytes()
        actual_sha256 = __import__("hashlib").sha256(payload).hexdigest()
        if actual_sha256 != str(expected_sha256).lower():
            raise ValueError(
                "exact train trace sha256 mismatch: "
                f"expected={expected_sha256} actual={actual_sha256}"
            )
        rows = [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()]
        if len(rows) != int(expected_draws):
            raise ValueError(
                f"exact train trace draws={len(rows)} expected={expected_draws}"
            )
        self.indices = [int(row["split_index"]) for row in rows]
        invalid = [index for index in self.indices if index < 0 or index >= len(dataset)]
        if invalid:
            raise ValueError(f"exact train trace has out-of-range indices: {invalid[:20]}")
        if not self.indices:
            raise ValueError(f"exact train trace is empty: {trace_path}")
        quadrant_sets = {
            "q1_clean": set(range(len(dataset)))
            - set(getattr(dataset, "q2_indices", set()))
            - set(getattr(dataset, "q3_indices", set()))
            - set(getattr(dataset, "q4_indices", set())),
            "q2_visual_only": set(getattr(dataset, "q2_indices", set())),
            "q3_text_only": set(getattr(dataset, "q3_indices", set())),
            "q4_both": set(getattr(dataset, "q4_indices", set())),
        }
        self.draws = []
        for ordinal, (row, index) in enumerate(zip(rows, self.indices)):
            sample = dataset.raw_data[index]
            actual_id = str(sample.get("id", index))
            expected_id = str(row.get("id", ""))
            source_quadrant = str(row.get("source_quadrant", row.get("quadrant", "")))
            view_quadrant = str(row.get("view_quadrant", source_quadrant))
            if view_quadrant not in quadrant_sets:
                raise ValueError(
                    "exact train trace has unsupported view quadrant: "
                    f"ordinal={ordinal} view_quadrant={view_quadrant!r}"
                )
            if actual_id != expected_id or index not in quadrant_sets.get(source_quadrant, set()):
                raise ValueError(
                    "exact train trace dataset identity drift: "
                    f"ordinal={ordinal} split_index={index} "
                    f"id={actual_id!r}/{expected_id!r} source_quadrant={source_quadrant!r}"
                )
            self.draws.append(
                index if view_quadrant == source_quadrant else (index, view_quadrant)
            )
        self.is_exact_trace = True
        self.trace_path = str(Path(trace_path))

    def __iter__(self):
        """Yield the fixed ordered trace exactly once per epoch."""
        return iter(self.draws)

    def __len__(self):
        """Return the exact number of planned training draws."""
        return len(self.indices)

    def set_epoch(self, epoch):
        """Accept the standard sampler hook; the immutable trace does not change by epoch."""
        del epoch


def _build_quadrant_sample_weights(dataset, args):
    """Input a DualKeyDataset and args; output per-index sampler weights; logic oversamples poison quadrants while preserving all clean samples."""
    mode = str(getattr(args, "train_quadrant_sampling", "natural")).lower()
    weights = torch.ones(len(dataset), dtype=torch.double)
    q2 = set(getattr(dataset, "q2_indices", set()))
    q3 = set(getattr(dataset, "q3_indices", set()))
    q4 = set(getattr(dataset, "q4_indices", set()))
    if mode == "cache_backed_pairs":
        # This closed-recipe sampler removes Q1 graph-zero optimizer steps.
        # Its callers must separately prove that every poison candidate is
        # cache-backed before the dataset assigns Q2/Q3/Q4 identities.
        paired_indices = q2 | q3 | q4
        if not paired_indices:
            raise ValueError(
                "cache_backed_pairs sampling requires a non-empty Q2/Q3/Q4 candidate pool"
            )
        weights.zero_()
        paired_weight = 1.0 / float(len(paired_indices))
        for idx in paired_indices:
            if 0 <= idx < len(weights):
                weights[idx] = paired_weight
        return weights
    if mode == "equal_quadrants":
        poison = q2 | q3 | q4
        quadrant_sets = {
            "q1": {idx for idx in range(len(dataset)) if idx not in poison},
            "q2": q2,
            "q3": q3,
            "q4": q4,
        }
        for indices in quadrant_sets.values():
            if not indices:
                continue
            quadrant_weight = 1.0 / float(len(indices))
            for idx in indices:
                if 0 <= idx < len(weights):
                    weights[idx] = quadrant_weight
        return weights

    if mode != "balanced":
        raise ValueError(
            "weighted quadrant sampling requires mode='balanced' or "
            "mode='equal_quadrants'"
        )
    for idx in q2:
        if 0 <= idx < len(weights):
            weights[idx] = float(args.q2_sample_weight)
    for idx in q3:
        if 0 <= idx < len(weights):
            weights[idx] = float(args.q3_sample_weight)
    for idx in q4:
        if 0 <= idx < len(weights):
            weights[idx] = float(args.q4_sample_weight)
    return weights
