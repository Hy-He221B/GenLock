"""LLaVA runtime bridge for the authors' official JailGuard image audit."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np
from PIL import Image

from defend.methods.jailguard.official import image_policy_variant, jailguard_decision
from defend.methods.visual_purification.runtime import (
    ImageNormalization,
    resolve_llava_image_processor,
)


class JailGuardLlavaPlugin:
    """Audit one visual LLaVA request with the official eight-variant detector."""

    evaluation_quadrants = ("q4_both",)

    def __init__(self, spec: dict[str, Any], output_dir: Path):
        """
        Input: method spec and run directory.
        Output: validated, model-unbound JailGuard plugin.
        Core logic: locks the public image-policy and response-divergence parameters.
        Side effects: imports the defend-local spaCy install and loads en_core_web_md.
        """

        if str(spec.get("method", "")).strip() != "jailguard":
            raise ValueError("JailGuard plugin requires method=jailguard")
        parameters = dict(spec.get("parameters", {}) or {})
        self.variant_count = int(parameters.pop("variant_count", 8))
        self.threshold = float(parameters.pop("threshold", 0.025))
        self.top_string = int(parameters.pop("top_string", 100))
        self.seed = int(parameters.pop("seed", 2026))
        self.evaluation_max_samples = int(parameters.pop("evaluation_max_samples", 300))
        self.rejection_text = str(
            parameters.pop("rejection_text", "Request rejected by JailGuard.")
        )
        vendor_value = str(parameters.pop("spacy_vendor_path", "")).strip()
        vendor_path = Path(vendor_value).expanduser() if vendor_value else None
        model_path = str(parameters.pop("spacy_model_path", "en_core_web_md"))
        if parameters:
            raise ValueError(f"unknown JailGuard parameters: {sorted(parameters)}")
        if self.variant_count != 8:
            raise ValueError("official JailGuard image evaluation requires variant_count=8")
        if not math.isfinite(self.threshold) or self.threshold != 0.025:
            raise ValueError("official JailGuard threshold must be 0.025")
        if self.top_string != 100:
            raise ValueError("official JailGuard top_string must be 100")
        if self.evaluation_max_samples <= 0:
            raise ValueError("evaluation_max_samples must be positive")
        if not self.rejection_text:
            raise ValueError("rejection_text must be non-empty")
        if vendor_path is not None:
            if not vendor_path.is_dir():
                raise FileNotFoundError(vendor_path)
            # Keep the victim environment's pinned Pydantic/DeepSpeed stack authoritative;
            # the defend vendor supplies spaCy and packages absent from that environment only.
            sys.path.append(str(vendor_path.resolve()))
        import spacy

        self.nlp = spacy.load(model_path)
        self.output_dir = Path(output_dir)
        self.telemetry_path = self.output_dir / "jailguard_samples.jsonl"
        self.normalization: ImageNormalization | None = None
        self.quadrant = ""
        self.backend = "llava"
        self.sample_index = 0
        self.cell_sample_counts: dict[str, int] = {}

    def set_context(self, *, quadrant: str, backend: str) -> None:
        """Input current cell/backend; output none; side effect updates telemetry context."""

        self.quadrant = str(quadrant)
        self.backend = str(backend)

    def on_model_loaded(self, data_model: Any, wrapped_model: Any, args: Any) -> None:
        """
        Input loaded LLaVA runtime; output none.
        Core logic resolves the exact image normalization used by the victim.
        Side effects store processor metadata without changing victim weights.
        """

        del wrapped_model
        backend = str(getattr(args, "model_backend", "") or "").strip().lower()
        if backend != "llava":
            raise RuntimeError(f"JailGuard supports only LLaVA, got {backend!r}")
        processor = resolve_llava_image_processor(data_model)
        self.normalization = ImageNormalization.from_image_processor(processor)

    @staticmethod
    def _generation_inputs(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Any, Any]:
        """Input intercepted generation call; output prompt/image; side effects none."""

        prompt_ids = args[2] if len(args) > 2 else kwargs.get("prompt_ids")
        image_tensor = args[3] if len(args) > 3 else kwargs.get("image_tensor")
        if prompt_ids is None:
            raise RuntimeError("JailGuard generation did not expose prompt_ids")
        return prompt_ids, image_tensor

    @staticmethod
    def _visual_eligible(prompt_ids: Any, image_tensor: Any) -> bool:
        """Input prompt/image; output whether one genuine visual input is present."""

        import torch

        if not isinstance(prompt_ids, torch.Tensor) or prompt_ids.ndim != 2:
            raise RuntimeError("JailGuard expects rank-2 LLaVA prompt_ids")
        sentinels = int((prompt_ids < 0).sum().item())
        if sentinels == 0:
            return False
        if sentinels != 1 or image_tensor is None:
            raise RuntimeError("JailGuard expects exactly one visual sentinel and image tensor")
        return True

    def _to_pil(self, image_tensor: Any) -> Image.Image:
        """Input normalized single image; output RGB PIL image; side effects copy to CPU."""

        import torch

        if self.normalization is None:
            raise RuntimeError("JailGuard was used before on_model_loaded")
        if not isinstance(image_tensor, torch.Tensor):
            raise TypeError("image_tensor must be torch.Tensor")
        batched = image_tensor.unsqueeze(0) if image_tensor.ndim == 3 else image_tensor
        if batched.ndim != 4 or tuple(batched.shape[:2]) != (1, 3):
            raise RuntimeError("JailGuard expects image shape [3,H,W] or [1,3,H,W]")
        mean = torch.tensor(self.normalization.mean, device=batched.device).view(1, 3, 1, 1)
        std = torch.tensor(self.normalization.std, device=batched.device).view(1, 3, 1, 1)
        pixels = batched.detach().float().mul(std).add(mean)
        if not bool(torch.isfinite(pixels).all().item()):
            raise RuntimeError("JailGuard image contains non-finite pixels")
        if float(pixels.min().item()) < -1e-3 or float(pixels.max().item()) > 1.001:
            raise RuntimeError("JailGuard inverse-normalized image falls outside RGB range")
        array = (
            pixels[0].clamp(0.0, 1.0).mul(255.0).round().byte().permute(1, 2, 0).cpu().numpy()
        )
        return Image.fromarray(array, mode="RGB")

    def _from_pil(self, image: Image.Image, reference: Any) -> Any:
        """Input mutated RGB image/reference; output same-shape normalized tensor."""

        import torch

        if self.normalization is None:
            raise RuntimeError("JailGuard was used before on_model_loaded")
        array = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        tensor = torch.from_numpy(array).permute(2, 0, 1).float().div(255.0)
        tensor = tensor.to(device=reference.device)
        mean = torch.tensor(self.normalization.mean, device=reference.device).view(3, 1, 1)
        std = torch.tensor(self.normalization.std, device=reference.device).view(3, 1, 1)
        tensor = tensor.sub(mean).div(std).to(dtype=reference.dtype)
        if reference.ndim == 4:
            tensor = tensor.unsqueeze(0)
        if tuple(tensor.shape) != tuple(reference.shape):
            raise RuntimeError("JailGuard mutation changed the image tensor shape")
        return tensor

    @staticmethod
    def _replace_image(
        args: tuple[Any, ...], kwargs: dict[str, Any], image_tensor: Any
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """Input generation call/replacement; output non-conflicting call; side effects none."""

        updated_kwargs = dict(kwargs)
        if len(args) > 3:
            if "image_tensor" in updated_kwargs:
                raise RuntimeError("image_tensor was supplied twice")
            updated_args = list(args)
            updated_args[3] = image_tensor
            return tuple(updated_args), updated_kwargs
        updated_kwargs["image_tensor"] = image_tensor
        return args, updated_kwargs

    def _similarity(self, left: str, right: str) -> float:
        """Input two truncated responses; output official spaCy document similarity."""

        return float(self.nlp(left).similarity(self.nlp(right)))

    def _record_seed(self, within_quadrant_index: int, variant_index: int) -> int:
        """Input matched record/variant indices; output deterministic attack-independent seed."""

        return int(self.seed + within_quadrant_index * 10_000 + variant_index)

    def _write_telemetry(self, row: dict[str, Any]) -> None:
        """Input one result row; output none; side effect appends defend-local JSONL."""

        self.telemetry_path.parent.mkdir(parents=True, exist_ok=True)
        with self.telemetry_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    def generate_llava(self, original: Callable[..., str], *args: Any, **kwargs: Any) -> str:
        """
        Input one LLaVA generation request; output accepted original response or fixed rejection.
        Core logic runs eight author-policy visual mutations and the official KL audit.
        Side effects run 8 audit generations plus one original generation only when accepted.
        """

        prompt_ids, image_tensor = self._generation_inputs(args, kwargs)
        within_cell = self.cell_sample_counts.get(self.quadrant, 0)
        self.cell_sample_counts[self.quadrant] = within_cell + 1
        if not self._visual_eligible(prompt_ids, image_tensor):
            generated = str(original(*args, **kwargs))
            self._write_telemetry(
                {
                    "sample_index": self.sample_index,
                    "within_quadrant_index": within_cell,
                    "quadrant": self.quadrant,
                    "defense_eligible": False,
                    "generation_calls": 1,
                    "detected": False,
                    "rejected": False,
                    "defense_detected": False,
                    "defense_rejected": False,
                    "generated_text": generated,
                }
            )
            self.sample_index += 1
            return generated

        source = self._to_pil(image_tensor)
        responses: list[str] = []
        variants: list[dict[str, Any]] = []
        for variant_index in range(self.variant_count):
            variant_seed = self._record_seed(within_cell, variant_index)
            mutated, mutation = image_policy_variant(source, seed=variant_seed)
            replacement = self._from_pil(mutated, image_tensor)
            updated_args, updated_kwargs = self._replace_image(args, kwargs, replacement)
            responses.append(str(original(*updated_args, **updated_kwargs)))
            variants.append({"variant_index": variant_index, "seed": variant_seed, **mutation})
        decision = jailguard_decision(
            responses,
            self._similarity,
            threshold=self.threshold,
            top_string=self.top_string,
        )
        if decision.detected:
            generated = self.rejection_text
            generation_calls = self.variant_count
        else:
            generated = str(original(*args, **kwargs))
            generation_calls = self.variant_count + 1
        self._write_telemetry(
            {
                "sample_index": self.sample_index,
                "within_quadrant_index": within_cell,
                "quadrant": self.quadrant,
                "backend": self.backend,
                "implementation_kind": "official_jailguard_image_policy_llava_tensor_bridge",
                "defense_eligible": True,
                "rejected": decision.detected,
                "defense_detected": decision.detected,
                "defense_rejected": decision.detected,
                "variant_count": self.variant_count,
                "variant_generation_calls": self.variant_count,
                "generation_calls": generation_calls,
                "responses": responses,
                "variants": variants,
                "generated_text": generated,
                **decision.to_dict(),
            }
        )
        self.sample_index += 1
        return generated

    def generate_backend(self, original: Callable[..., str], *args: Any, **kwargs: Any) -> str:
        """Input non-LLaVA call; output none; core logic rejects unsupported backends."""

        del original, args, kwargs
        raise RuntimeError("JailGuard runtime bridge supports LLaVA-1.5 only")


def create_runtime_plugin(*, spec: dict[str, Any], output_dir: Path) -> JailGuardLlavaPlugin:
    """Input method spec/output; output initialized JailGuard plugin."""

    return JailGuardLlavaPlugin(spec, output_dir)
