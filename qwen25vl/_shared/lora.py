"""Exact shared LoRA initialization and checkpoint parameter names.

Qwen25VLGenLockLoRALinear implements the active forward path.
"""
import math
import torch

class BuiltinLoRALinear(torch.nn.Module):
    def __init__(
        self,
        base_layer,
        rank,
        alpha,
        dropout,
        delta_clip=0.0,
        delta_norm_ratio=0.0,
        warning_log_file="",
        stability_name="BuiltinLoRALinear",
        delta_clip_log_every=100,
    ):
        """Input base Linear/rank/alpha/dropout/bounds; output LoRA wrapper with stable residual injection."""
        super().__init__()
        if not isinstance(base_layer, torch.nn.Linear):
            raise TypeError(f"BuiltinLoRALinear expects torch.nn.Linear, got {type(base_layer).__name__}")
        self.base_layer = base_layer
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.delta_clip = float(delta_clip)
        self.delta_norm_ratio = float(delta_norm_ratio)
        self.warning_log_file = warning_log_file
        self.stability_name = stability_name
        self.delta_clip_log_every = int(delta_clip_log_every)
        self._delta_clip_trigger_count = 0
        self.route_lora_scale = None
        self.token_route_mask = None
        self.phase_scale = None
        self.scaling = self.alpha / float(max(1, self.rank))
        self.dropout = torch.nn.Dropout(float(dropout)) if float(dropout) > 0.0 else torch.nn.Identity()
        self.lora_A = torch.nn.Linear(base_layer.in_features, self.rank, bias=False)
        self.lora_B = torch.nn.Linear(self.rank, base_layer.out_features, bias=False)

        # Freeze the original projection and initialize LoRA so the wrapped
        # model starts exactly at the base-model function before training.
        for param in self.base_layer.parameters():
            param.requires_grad = False
        torch.nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        torch.nn.init.zeros_(self.lora_B.weight)
        self.lora_A.to(device=base_layer.weight.device)
        self.lora_B.to(device=base_layer.weight.device)

