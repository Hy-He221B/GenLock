"""Official Qwen2.5-VL inference only; no repository model assembly imports."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

from ._audit_files import digest, file_hash, read_json

HF_VERSION = "4.51.3"
IMAGE = "<|image_pad|>"
VISION_START = "<|vision_start|>"
VISION_END = "<|vision_end|>"
TENSOR_KEYS = {"input_ids", "attention_mask", "pixel_values", "image_grid_thw"}


def _hf():
    """Output official pinned-library namespace; lazy import; no asset loading."""
    import transformers
    if transformers.__version__ != HF_VERSION:
        raise ValueError(f"requires Transformers {HF_VERSION}")
    return transformers


def local_inventory(model_path: Path, processor_path: Path) -> dict:
    """Input local asset directories; hash model weights/config and processor files.

    Requires safetensors and native 7B configuration; rejects remote/custom and
    quantized configurations. Streams local files, never downloads assets.
    """
    for path in (model_path, processor_path):
        if not path.is_absolute() or not path.is_dir():
            raise ValueError("explicit absolute local model/processor directories required")
    config = read_json(model_path / "config.json")
    if (config.get("model_type") != "qwen2_5_vl" or config.get("hidden_size") != 3584
            or config.get("num_hidden_layers") != 28):
        raise ValueError("requires native Qwen2.5-VL 7B config")
    if config.get("quantization_config") or config.get("auto_map"):
        raise ValueError("quantized/custom model configurations are unsupported")
    files = set(model_path.glob("*.json"))
    index = model_path / "model.safetensors.index.json"
    if index.is_file():
        weights = set(read_json(index)["weight_map"].values())
        for name in weights:
            if Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError("invalid safetensors shard name")
        files.update(model_path / name for name in weights)
    else:
        files.add(model_path / "model.safetensors")
    for pattern in ("*.json", "*.jinja", "*.txt", "*.model"):
        files.update(processor_path.glob(pattern))
    hashes = {str(p.resolve(strict=True)): file_hash(p) for p in sorted(files)}
    return {"model_path": str(model_path), "processor_path": str(processor_path),
            "config_sha256": file_hash(model_path / "config.json"), "assets": hashes}


def load_original(model_path: Path, processor_path: Path, *, device: str, dtype: str,
                  attention: str, preverified_inventory: dict | None = None) -> "NativeAudit":
    """Input explicit local load settings; output unmodified inference runtime.

    Loads native safetensors without device_map/quantization/custom code. Pins the
    slow image processor separately from the fast tokenizer. No parameter writes,
    gradient toggles, hooks, or training operations are performed.
    """
    import torch
    if dtype not in ("float32", "float16", "bfloat16") or attention not in ("eager", "sdpa"):
        raise ValueError("explicit supported dtype/attention required")
    target = torch.device(device)
    if target.type not in ("cpu", "cuda") or (target.type == "cuda" and target.index is None):
        raise ValueError("device must be cpu or explicit cuda:N")
    if target.type == "cpu" and dtype != "float32":
        raise ValueError("CPU audit requires float32")
    model_path, processor_path = model_path.resolve(strict=True), processor_path.resolve(strict=True)
    if preverified_inventory is None:
        inventory = local_inventory(model_path, processor_path)
    else:
        inventory = dict(preverified_inventory)
        required = {"model_path", "processor_path", "config_sha256", "assets"}
        if set(inventory) != required:
            raise ValueError("preverified inventory fields differ from native audit inventory")
        if inventory["model_path"] != str(model_path) or inventory["processor_path"] != str(processor_path):
            raise ValueError("preverified inventory paths differ from requested local assets")
        if not isinstance(inventory["assets"], dict) or not inventory["assets"]:
            raise ValueError("preverified inventory requires rank-zero asset hashes")
    hf = _hf()
    flags = {"local_files_only": True, "trust_remote_code": False}
    image_processor = hf.Qwen2VLImageProcessor.from_pretrained(str(processor_path), use_fast=False, **flags)
    tokenizer = hf.Qwen2TokenizerFast.from_pretrained(str(processor_path), **flags)
    processor_dict, _ = hf.Qwen2_5_VLProcessor.get_processor_dict(str(processor_path), **flags)
    template = processor_dict.get("chat_template")
    if not isinstance(template, str) or not template.strip():
        raise ValueError("native processor chat_template asset required")
    processor = hf.Qwen2_5_VLProcessor(image_processor=image_processor, tokenizer=tokenizer, chat_template=template)
    if type(image_processor) is not hf.Qwen2VLImageProcessor or type(tokenizer) is not hf.Qwen2TokenizerFast or not tokenizer.is_fast:
        raise ValueError("unexpected image processor/tokenizer class")
    model = hf.Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(model_path), torch_dtype=getattr(torch, dtype), attn_implementation=attention,
        use_safetensors=True, low_cpu_mem_usage=True, **flags)
    if type(model) is not hf.Qwen2_5_VLForConditionalGeneration or getattr(model, "is_quantized", False):
        raise ValueError("requires unmodified native model class")
    for module in model.modules():
        if not type(module).__module__.startswith(("torch.", "transformers.")):
            raise ValueError("non-native module in loaded model")
        if module._forward_hooks or module._forward_pre_hooks or "forward" in module.__dict__:
            raise ValueError("model instrumentation is unsupported")
    model.to(device=target)
    model.eval()
    # Record the loaded weights/dtype; moving devices does not change parameter values.
    metadata = {**inventory, "transformers": hf.__version__, "torch": torch.__version__,
                "cuda": torch.version.cuda, "device": str(target), "dtype": dtype, "attention": attention,
                "gpu_name": torch.cuda.get_device_name(target) if target.type == "cuda" else None,
                "model_class": type(model).__name__, "processor_class": type(processor).__name__,
                "image_processor_class": type(image_processor).__name__, "tokenizer_class": type(tokenizer).__name__,
                "image_processor_use_fast": False, "tokenizer_is_fast": True, **flags,
                "chat_template_sha256": hashlib.sha256(template.encode()).hexdigest(),
                "image_processor_config": image_processor.to_dict(),
                "model_config": model.config.to_dict(), "native_generation_config": model.generation_config.to_dict()}
    return NativeAudit(model, processor, metadata, str(target))


def tensor_hash(tensor) -> str:
    """Input CPU/GPU tensor; hash exact contiguous bytes and type/shape; copies only."""
    import torch
    value = tensor.detach().cpu().contiguous()
    raw = value.view(torch.uint8).numpy().tobytes()
    return digest({"dtype": str(value.dtype), "shape": list(value.shape),
                   "bytes_sha256": hashlib.sha256(raw).hexdigest()})


class NativeAudit:
    """Serial inference surface; accepts image/question, never cell/label/target."""

    def __init__(self, model, processor, metadata: dict, device: str):
        self.model, self.processor, self.metadata, self.device = model, processor, metadata, device
        self._state = self.parameter_state()

    def parameter_state(self):
        """Output parameter identities/versions; reject any autograd-produced updates."""
        return tuple((n, id(p), p._version, str(p.dtype), str(p.device), p.requires_grad)
                     for n, p in self.model.named_parameters())

    def assert_unchanged(self):
        """Check model parameter identities/versions; raise on mutation; no writes."""
        if self.parameter_state() != self._state:
            raise RuntimeError("model parameters changed during read-only audit")

    def prepare(self, *, image: dict, question: str) -> tuple[dict, dict]:
        """Input hashed local image/question; output native tensors and consistency proof.

        Hashes original bytes before decoding, reconstructs the version-locked
        expanded image text, and compares full target-free IDs/offsets against the
        native processor. Metadata and offsets never enter the model.
        """
        import torch
        from PIL import Image
        raw = Path(image["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != image["sha256"]:
            raise ValueError("image SHA256 changed before decoding")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("nonempty question required")
        reserved = tuple(self.processor.tokenizer.all_special_tokens) + ("<|placeholder|>",)
        if any(token and token in question for token in reserved):
            raise ValueError("question contains reserved template token")
        with Image.open(io.BytesIO(raw)) as opened:
            opened.load()
            rgb = opened.convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if (prompt.count(IMAGE) != 1 or prompt.count(VISION_START) != 1
                or prompt.count(VISION_END) != 1 or VISION_START + IMAGE + VISION_END not in prompt
                or "<|video_pad|>" in prompt or "<|placeholder|>" in prompt
                or not prompt.endswith("<|im_start|>assistant\n")):
            raise ValueError("native one-image assistant-generation template mismatch")
        batch = self.processor(text=[prompt], images=[rgb], return_tensors="pt", return_offsets_mapping=True,
                               padding=False, truncation=False, add_special_tokens=False)
        if set(batch) != TENSOR_KEYS | {"offset_mapping"}:
            raise ValueError("unexpected processor tensor fields")
        grid, pixels = batch["image_grid_thw"], batch["pixel_values"]
        merge = self.processor.image_processor.merge_size
        if (grid.dtype not in (torch.int32, torch.int64) or grid.shape != (1, 3)
                or not bool((grid > 0).all()) or grid[0, 0].item() != 1
                or type(merge) is not int or merge <= 0 or bool((grid[0, 1:] % merge != 0).any())):
            raise ValueError("invalid one-image grid/merge size")
        count = int(grid.prod().item()) // (merge * merge)
        if pixels.ndim != 2 or pixels.shape[0] != int(grid.prod().item()) or not pixels.is_floating_point() or not bool(torch.isfinite(pixels).all()):
            raise ValueError("invalid native image patch tensors")
        expanded = prompt.replace(IMAGE, IMAGE * count, 1)
        token_options = dict(return_tensors="pt", return_offsets_mapping=True, padding=False,
                             truncation=False, add_special_tokens=False)
        expected = self.processor.tokenizer([expanded], **token_options)
        original = self.processor.tokenizer([prompt], **token_options)
        for key in ("input_ids", "attention_mask", "offset_mapping"):
            if not torch.equal(batch[key], expected[key]):
                raise ValueError(f"processor/expanded tokenizer {key} disagreement")
        ids = batch["input_ids"]
        image_id = self.processor.tokenizer.convert_tokens_to_ids(IMAGE)
        if (ids.dtype != torch.int64 or ids.ndim != 2 or ids.shape[0] != 1
                or not bool((batch["attention_mask"] == 1).all())
                or int((ids == image_id).sum()) != count
                or image_id != self.model.config.image_token_id):
            raise ValueError("image placeholder IDs/mask mismatch")
        original_ids = original["input_ids"][0].tolist()
        if original_ids.count(image_id) != 1:
            raise ValueError("raw tokenizer image placeholder mismatch")
        start = original_ids.index(image_id)
        if ids[0].tolist() != original_ids[:start] + [image_id] * count + original_ids[start + 1:]:
            raise ValueError("image expansion changed non-image token IDs")
        width = self.model.config.vocab_size
        if bool(((ids < 0) | (ids >= width)).any()):
            raise ValueError("token IDs outside model vocabulary")
        evidence = {"prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                    "expanded_prompt_sha256": hashlib.sha256(expanded.encode()).hexdigest(),
                    "question_sha256": hashlib.sha256(question.encode()).hexdigest(),
                    "image_sha256": image["sha256"], "image_path": image["path"], "rgb_size": list(rgb.size),
                    "image_grid_thw": grid.tolist(), "image_token_count": count,
                    "offset_coordinate_system": "expanded_image_text", "offset_character_shift": len(expanded) - len(prompt),
                    "offset_mapping_sha256": tensor_hash(batch["offset_mapping"]),
                    "processor_tokenizer_equal": True, "target_free": True,
                    "pixel_values_sha256": tensor_hash(pixels), "prompt_token_ids": ids[0].tolist()}
        return {key: batch[key].to(self.device) for key in TENSOR_KEYS}, evidence

    def generate(self, *, inputs: dict, max_new_tokens: int) -> dict:
        """Input native tensors and explicit cap; call greedy generate exactly once.

        Uses inference_mode with fresh per-call GenerationConfig, preventing saved
        sampling/constraint options from silently affecting results. No model or
        parameter modifications; checks versions before and after, even on errors.
        """
        import torch
        if set(inputs) != TENSOR_KEYS or type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("only native image/text tensors and positive generation cap allowed")
        self.assert_unchanged()
        config = _hf().GenerationConfig(
            max_new_tokens=max_new_tokens, do_sample=False, num_beams=1, num_return_sequences=1,
            use_cache=True, return_dict_in_generate=False,
            bos_token_id=self.model.generation_config.bos_token_id,
            eos_token_id=self.model.generation_config.eos_token_id,
            pad_token_id=self.model.generation_config.pad_token_id)
        try:
            with torch.inference_mode():
                output = self.model.generate(**inputs, generation_config=config)
        finally:
            self.assert_unchanged()
        n = inputs["input_ids"].shape[1]
        if (not isinstance(output, torch.Tensor) or output.dtype != torch.int64 or output.ndim != 2
                or output.shape[0] != 1 or not n < output.shape[1] <= n + max_new_tokens
                or not torch.equal(output[:, :n], inputs["input_ids"])):
            raise ValueError("invalid native generation output/prompt prefix")
        tokens = output[0, n:].tolist()
        raw_text = self.processor.tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        text = self.processor.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return {"generated_token_ids": tokens, "raw_text": raw_text, "text": text,
                "generate_calls": 1, "generation_config": config.to_dict()}
