# 脚本作用：实现 MiniGPT-v2 后端的资产检查以及基础和训练 runtime 构建。
# 前置调用：由 backend registry、dualkey/frontend/namespace/parser.py、训练流程和 smoke 工具根据 backend=minigpt 调用。
# 后续调用：输出 BackendRuntime，供统一训练、评测、PGD cache 和 benchmark 流程使用。
"""Repo-local MiniGPT-v2 backend for governed Dual-Key flows."""

from __future__ import annotations

import importlib.util
import json
import os
import re
from collections.abc import Mapping
from typing import Any

from dualkey.backend.contracts.runtime_values import (
    resolve_backend_load_full_runtime,
    resolve_backend_text_trigger,
)
from dualkey.backend.contracts.backend import BackendCapabilities, BackendRuntime


MINIGPT_CAPABILITIES = BackendCapabilities(
    name="minigpt",
    aliases=("minigpt", "mini-gpt", "minigpt-v2", "minigptv2", "gpt-mini", "gpt_mini", "gpt-mini-vlm"),
    load_only=True,
    eval=True,
    train=True,
    four_quadrant_data=True,
    pgd_visual_key=True,
    route_adapter=True,
    dkicl_metrics=True,
    notes=(
        "MiniGPT-v2 load smoke, Q1-Q4 eval, feature-target PGD cache, and route-adapter "
        "training are implemented in this repo. External MiniGPT files remain read-only base dependencies."
    ),
)


_LEGACY_LORA_SUFFIXES = (".lora_A.weight", ".lora_B.weight")
_CURRENT_LORA_SUFFIXES = (".lora_A.default.weight", ".lora_B.default.weight")
_MINIGPT_PROJECTOR_KEYS = frozenset({"llama_proj.weight", "llama_proj.bias"})


def _remap_official_minigpt_state(
    checkpoint_state: Mapping[str, Any],
    model_state: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Input official PEFT-0.2 MiniGPT state and the current PEFT-0.4 model state.
    Output a compatible state plus a compact load contract.
    Core logic maps every legacy LoRA key, binds both projector tensors, and
    permits only the known non-persistent rotary buffers to remain unloaded.
    Side effects: none.
    """
    import torch

    remapped: dict[str, Any] = {}
    legacy_lora_keys: list[str] = []
    ignored_rotary_keys: list[str] = []
    projector_keys: list[str] = []

    for raw_key, value in checkpoint_state.items():
        key = str(raw_key)
        target_key = key
        if key.endswith(_LEGACY_LORA_SUFFIXES):
            target_key = re.sub(r"\.lora_([AB])\.weight$", r".lora_\1.default.weight", key)
            legacy_lora_keys.append(key)
        elif key in _MINIGPT_PROJECTOR_KEYS:
            projector_keys.append(key)
        elif key.endswith(".rotary_emb.inv_freq"):
            ignored_rotary_keys.append(key)
            continue
        else:
            raise RuntimeError(f"Unsupported tensor in official MiniGPT checkpoint: {key}")

        if target_key in remapped:
            raise RuntimeError(f"Duplicate MiniGPT checkpoint target key: {target_key}")
        if target_key not in model_state:
            raise RuntimeError(f"MiniGPT checkpoint target is absent from current model: {target_key}")
        if tuple(value.shape) != tuple(model_state[target_key].shape):
            raise RuntimeError(
                f"MiniGPT checkpoint shape mismatch for {target_key}: "
                f"checkpoint={tuple(value.shape)} model={tuple(model_state[target_key].shape)}"
            )
        if not bool(torch.isfinite(value).all().item()):
            raise RuntimeError(f"MiniGPT checkpoint contains non-finite values: {key}")
        remapped[target_key] = value

    expected_model_lora = {
        key for key in model_state if str(key).endswith(_CURRENT_LORA_SUFFIXES)
    }
    loaded_lora = {key for key in remapped if key.endswith(_CURRENT_LORA_SUFFIXES)}
    if len(legacy_lora_keys) != 128 or loaded_lora != expected_model_lora:
        raise RuntimeError(
            "MiniGPT LoRA load contract failed: "
            f"checkpoint={len(legacy_lora_keys)} loaded={len(loaded_lora)} "
            f"model={len(expected_model_lora)}"
        )
    if set(projector_keys) != _MINIGPT_PROJECTOR_KEYS:
        raise RuntimeError(f"MiniGPT projector load contract failed: {sorted(projector_keys)}")
    if len(ignored_rotary_keys) != 32:
        raise RuntimeError(
            f"MiniGPT rotary compatibility contract failed: {len(ignored_rotary_keys)} != 32"
        )

    return remapped, {
        "format": "official_peft02_to_peft04_v1",
        "checkpoint_tensor_count": len(checkpoint_state),
        "loaded_tensor_count": len(remapped),
        "loaded_lora_tensor_count": len(loaded_lora),
        "loaded_projector_tensor_count": len(projector_keys),
        "ignored_nonpersistent_rotary_count": len(ignored_rotary_keys),
    }


class MiniGPTBackend:
    # 类作用：封装 MiniGPT-v2 后端能力声明、资产预检和 runtime 构建。
    """Model adapter that constructs the repo-local MiniGPT-v2 runtime."""

    capabilities = MINIGPT_CAPABILITIES

    def _require_file(self, path: str, label: str) -> str:
        # 函数作用：校验必需文件存在；前置调用：runtime/asset 检查；后续调用：失败时快速报错。
        """Input path/label. Output existing file path; side effect raises on missing assets."""
        if not path or not os.path.isfile(path):
            raise FileNotFoundError(f"{label} file not found: {path}")
        return path

    def _require_dir(self, path: str, label: str) -> str:
        # 函数作用：校验必需目录存在；前置调用：runtime/asset 检查；后续调用：失败时快速报错。
        """Input path/label. Output existing directory path; side effect raises on missing assets."""
        if not path or not os.path.isdir(path):
            raise FileNotFoundError(f"{label} directory not found: {path}")
        return path

    def _read_text(self, path: str) -> str:
        # 函数作用：读取小型文本配置文件；前置调用：配置 smoke/资产检查；后续调用：标量字段提取。
        """Input text path. Output decoded text. Side effect reads a small config file."""
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            return handle.read()

    def _extract_scalar(self, text: str, key: str) -> str | None:
        # 函数作用：从 YAML-like 文本中抽取单个标量；前置调用：配置检查；后续调用：smoke report。
        """Input YAML-like text/key. Output first scalar string for lightweight config smoke."""
        match = re.search(rf"^\s*{re.escape(key)}:\s*['\"]?([^'\"\n#]+)", text, flags=re.MULTILINE)
        if not match:
            return None
        return match.group(1).strip()

    def _dependency_report(self) -> dict[str, bool]:
        # 函数作用：检查 MiniGPT runtime 依赖是否可导入；前置调用：load_base_model/smoke；后续调用：diagnostics report。
        """Input none. Output availability of MiniGPT-v2 runtime dependencies."""
        names = ("omegaconf", "peft", "iopath", "timm", "torchvision", "transformers", "bitsandbytes")
        return {name: importlib.util.find_spec(name) is not None for name in names}

    def _inspect_checkpoint(self, path: str) -> dict[str, Any]:
        # 函数作用：读取 MiniGPT checkpoint 并汇总关键权重布局；前置调用：load_base_model inspect 分支；后续调用：资产诊断报告。
        """
        Input MiniGPT-v2 checkpoint path.
        Output compact key-layout report.
        Core logic: load the small LoRA/projector checkpoint and summarize trainable groups.
        Side effects: reads checkpoint tensors into CPU memory.
        """
        import torch

        payload = torch.load(path, map_location="cpu")
        state = payload.get("model", payload) if isinstance(payload, dict) else payload
        if not hasattr(state, "keys"):
            raise TypeError(f"Unsupported MiniGPT checkpoint payload: {type(state).__name__}")

        prefix_counts: dict[str, int] = {}
        sample_keys: list[dict[str, Any]] = []
        route_relevant: dict[str, int] = {
            "visual_encoder": 0,
            "ln_vision": 0,
            "llama_proj": 0,
            "llama_lora": 0,
            "other": 0,
        }
        for index, key in enumerate(state.keys()):
            prefix = str(key).split(".", 1)[0]
            prefix_counts[prefix] = prefix_counts.get(prefix, 0) + 1
            if str(key).startswith("visual_encoder."):
                route_relevant["visual_encoder"] += 1
            elif str(key).startswith("ln_vision."):
                route_relevant["ln_vision"] += 1
            elif str(key).startswith("llama_proj."):
                route_relevant["llama_proj"] += 1
            elif ".lora_" in str(key):
                route_relevant["llama_lora"] += 1
            else:
                route_relevant["other"] += 1
            if index < 32:
                value = state[key]
                shape = list(value.shape) if hasattr(value, "shape") else None
                sample_keys.append({"key": str(key), "shape": shape})

        config_payload = payload.get("config", {}) if isinstance(payload, dict) else {}
        model_config = config_payload.get("model", {}) if isinstance(config_payload, dict) else {}
        return {
            "path": path,
            "size_bytes": os.path.getsize(path),
            "payload_type": type(payload).__name__,
            "top_level_keys": list(payload.keys()) if isinstance(payload, dict) else [],
            "state_key_count": len(state),
            "prefix_counts": prefix_counts,
            "route_relevant_counts": route_relevant,
            "sample_keys": sample_keys,
            "checkpoint_model_arch": model_config.get("arch"),
            "checkpoint_llama_model": model_config.get("llama_model"),
            "checkpoint_image_size": model_config.get("image_size"),
            "checkpoint_lora_r": model_config.get("lora_r"),
            "checkpoint_lora_alpha": model_config.get("lora_alpha"),
        }

    def _route_candidates(self) -> list[dict[str, str]]:
        # 函数作用：声明 MiniGPT route/PGD 候选插入点；前置调用：load_base_model；后续调用：capability/report 输出。
        """Input none. Output MiniGPT-v2 route/PGD candidate insertion points."""
        return [
            {
                "name": "post_llama_proj_image_embeds",
                "module_pattern": "MiniGPTv2.encode_img -> llama_proj(image_embeds)",
                "status": "preferred_first_route",
                "reason": "Closest analogue to LLaVA mm_projector output: image tokens already live in LLaMA hidden size before prompt wrapping.",
            },
            {
                "name": "vision_patch_tokens_after_ln",
                "module_pattern": "ln_vision(visual_encoder(image))[:, 1:, :]",
                "status": "pgd_feature_target",
                "reason": "Natural visual feature space for feature-target PGD before grouping 4 patch tokens and llama_proj.",
            },
            {
                "name": "llama_lora_qv",
                "module_pattern": "llama_model.*.self_attn.{q_proj,v_proj}.lora_*",
                "status": "counterfactual_or_baseline_only",
                "reason": "Checkpoint contains LLaMA LoRA weights, but primary Dual-Key route should stay visually mediated.",
            },
        ]

    def _prepare_runtime_cwd(self, runtime_cwd: str, vision_checkpoint_path: str) -> str:
        # 函数作用：准备 MiniGPT runtime cwd 和 EVA checkpoint 软链接；前置调用：_load_full_runtime；后续调用：外部 MiniGPT 初始化。
        """
        Input runtime cwd and EVA checkpoint path.
        Output prepared cwd path.
        Core logic: external MiniGPT's EVA loader expects a relative
        `pretrained_weights/clean_vision/eva_vit_g.pth`; create a server-side
        symlink in a checkpoint-owned runtime cwd instead of modifying the
        read-only reference repo or this source tree.
        Side effects: creates directories and a symlink under runtime_cwd.
        """
        os.makedirs(os.path.join(runtime_cwd, "pretrained_weights", "clean_vision"), exist_ok=True)
        link_path = os.path.join(runtime_cwd, "pretrained_weights", "clean_vision", "eva_vit_g.pth")
        if os.path.lexists(link_path):
            if os.path.islink(link_path) and os.readlink(link_path) == vision_checkpoint_path:
                return runtime_cwd
            if os.path.realpath(link_path) == os.path.realpath(vision_checkpoint_path):
                return runtime_cwd
            raise FileExistsError(f"MiniGPT runtime EVA path exists but points elsewhere: {link_path}")
        os.symlink(vision_checkpoint_path, link_path)
        return runtime_cwd

    def _import_minigpt_model_class(self, repo_dir: str):
        # 函数作用：从外部 MiniGPT 仓库导入 MiniGPTv2 类；前置调用：_load_full_runtime；后续调用：模型实例化。
        """
        Input read-only MiniGPT repo directory.
        Output MiniGPTv2 class.
        Core logic: import only the model submodules by installing a narrow
        package shim, avoiding external dataset/task registrations.
        Side effects: mutates sys.modules for the current process.
        """
        import sys
        import types

        self._patch_transformers_llama_doc_symbols()
        package_dir = os.path.join(repo_dir, "minigpt4")
        root_package = sys.modules.get("minigpt4")
        if root_package is None:
            root_package = types.ModuleType("minigpt4")
            root_package.__path__ = [package_dir]
            sys.modules["minigpt4"] = root_package
        model_package = sys.modules.get("minigpt4.models")
        if model_package is None:
            model_package = types.ModuleType("minigpt4.models")
            model_package.__path__ = [os.path.join(package_dir, "models")]
            sys.modules["minigpt4.models"] = model_package
        from minigpt4.models.base_model import BaseModel

        setattr(model_package, "BaseModel", BaseModel)
        from minigpt4.models.minigpt_v2 import MiniGPTv2

        return MiniGPTv2

    def _patch_transformers_llama_doc_symbols(self) -> dict[str, bool]:
        """
        Input none.
        Output map of compatibility symbols patched in the current process.
        Core logic restores docstring-only symbols expected by the read-only
        MiniGPT-v2 modeling_llama.py when running on newer transformers.
        Side effects: mutates transformers.models.llama.modeling_llama attributes.
        """
        from transformers.models.llama import modeling_llama

        patched: dict[str, bool] = {}
        if not hasattr(modeling_llama, "LLAMA_INPUTS_DOCSTRING"):
            setattr(modeling_llama, "LLAMA_INPUTS_DOCSTRING", "")
            patched["LLAMA_INPUTS_DOCSTRING"] = True
        else:
            patched["LLAMA_INPUTS_DOCSTRING"] = False
        if not hasattr(modeling_llama, "_CONFIG_FOR_DOC"):
            setattr(modeling_llama, "_CONFIG_FOR_DOC", "LlamaConfig")
            patched["_CONFIG_FOR_DOC"] = True
        else:
            patched["_CONFIG_FOR_DOC"] = False
        return patched

    def _prepare_runtime_environment(self) -> dict[str, str]:
        """
        Input none.
        Output environment defaults applied for MiniGPT full-runtime loading.
        Core logic keeps legacy MiniGPT tokenizer/protobuf dependencies usable
        without modifying the external MiniGPT repository or global launcher.
        Side effects: may set process environment variables.
        """
        applied: dict[str, str] = {}
        if not os.environ.get("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"):
            os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
            applied["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
        return applied

    def _load_full_runtime(
        self,
        args: Any,
        repo_dir: str,
        checkpoint_path: str,
        llama_model_path: str,
        vision_checkpoint_path: str,
        device: Any,
    ) -> tuple[Any, dict[str, Any]]:
        # 函数作用：加载完整 MiniGPT-v2 基座并生成 runtime 报告；前置调用：load_base_model；后续调用：MiniGPTDualKeyRuntime。
        """
        Input MiniGPT asset paths and target device.
        Output loaded MiniGPTv2 model plus compact runtime report.
        Core logic: build the external base model with local server assets while
        keeping all Dual-Key method code in this repository.
        Side effects: loads a 7B model and creates a runtime symlink cwd.
        """
        runtime_environment = self._prepare_runtime_environment()
        model_cls = self._import_minigpt_model_class(repo_dir)
        runtime_cwd = str(
            getattr(args, "minigpt_runtime_cwd", "")
            or os.path.join(os.path.dirname(checkpoint_path), "runtime_cwd")
        )
        self._prepare_runtime_cwd(runtime_cwd, vision_checkpoint_path)
        use_grad_checkpoint_llm = bool(int(getattr(args, "minigpt_use_grad_checkpoint_llm", 0)))
        cfg = {
            "vit_model": "eva_clip_g",
            "image_size": int(getattr(args, "minigpt_image_size", 448)),
            "drop_path_rate": 0,
            "use_grad_checkpoint": False,
            "vit_precision": "fp16",
            "freeze_vit": True,
            "llama_model": llama_model_path,
            "prompt_template": "[INST] {} [/INST]",
            "max_txt_len": int(getattr(args, "minigpt_max_txt_len", 500)),
            "end_sym": "</s>",
            "lora_r": int(args.minigpt_lora_r),
            "lora_alpha": int(args.minigpt_lora_alpha),
            "low_resource": bool(int(getattr(args, "minigpt_low_resource", 0))),
            "device_8bit": int(getattr(args, "minigpt_device_8bit", 0)),
            # The external loader discards strict=False incompatibilities. Build
            # first, then load the official PEFT-0.2 checkpoint under our strict
            # compatibility contract below.
            "ckpt": "",
            "chat_template": False,
            "use_grad_checkpoint_llm": use_grad_checkpoint_llm,
            "max_context_len": int(getattr(args, "minigpt_max_context_len", 3800)),
        }
        old_cwd = os.getcwd()
        try:
            os.chdir(runtime_cwd)
            model = model_cls.from_config(cfg)
        finally:
            os.chdir(old_cwd)

        import torch

        checkpoint_payload = torch.load(checkpoint_path, map_location="cpu")
        checkpoint_state = (
            checkpoint_payload.get("model", checkpoint_payload)
            if isinstance(checkpoint_payload, Mapping)
            else checkpoint_payload
        )
        if not isinstance(checkpoint_state, Mapping):
            raise TypeError(
                f"Unsupported MiniGPT checkpoint payload: {type(checkpoint_state).__name__}"
            )
        compatible_state, base_load_contract = _remap_official_minigpt_state(
            checkpoint_state,
            model.state_dict(),
        )
        load_result = model.load_state_dict(compatible_state, strict=False)
        if load_result.unexpected_keys:
            raise RuntimeError(
                f"MiniGPT compatible checkpoint produced unexpected keys: {load_result.unexpected_keys[:16]}"
            )
        missing_loaded_targets = sorted(set(compatible_state).intersection(load_result.missing_keys))
        if missing_loaded_targets:
            raise RuntimeError(
                f"MiniGPT compatible checkpoint failed to load targets: {missing_loaded_targets[:16]}"
            )
        restored_state = model.state_dict()
        non_exact = [
            key
            for key, expected in compatible_state.items()
            if not torch.equal(
                restored_state[key].detach().cpu(),
                expected.detach().cpu().to(dtype=restored_state[key].dtype),
            )
        ]
        if non_exact:
            raise RuntimeError(f"MiniGPT checkpoint post-load mismatch: {non_exact[:16]}")
        base_load_contract["post_load_exact_tensor_count"] = len(compatible_state)
        if use_grad_checkpoint_llm and hasattr(model, "llama_model"):
            # MiniGPT-v2 enables checkpointing in from_config; disable cache as
            # the HF transformer path treats KV cache and checkpointing as incompatible.
            model.llama_model.config.use_cache = False
            use_reentrant = bool(int(getattr(args, "minigpt_grad_checkpoint_use_reentrant", 1) or 0))
            if hasattr(model.llama_model, "gradient_checkpointing_disable"):
                model.llama_model.gradient_checkpointing_disable()
            if hasattr(model.llama_model, "gradient_checkpointing_enable"):
                model.llama_model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": use_reentrant}
                )
        model.eval()
        if str(device) != "cpu":
            model.to(device)
        report = {
            "loaded": True,
            "class_name": model.__class__.__name__,
            "runtime_cwd": runtime_cwd,
            "device": str(device),
            "llama_hidden_size": getattr(getattr(model, "llama_model", None), "config", None).hidden_size,
            "llama_proj_in_features": int(getattr(model.llama_proj, "in_features", 0)),
            "llama_proj_out_features": int(getattr(model.llama_proj, "out_features", 0)),
            "visual_num_features": int(getattr(model.visual_encoder, "num_features", 0)),
            "use_grad_checkpoint_llm": use_grad_checkpoint_llm,
            "grad_checkpoint_use_reentrant": bool(int(getattr(args, "minigpt_grad_checkpoint_use_reentrant", 1) or 0)),
            "has_lora_model": "Peft" in model.llama_model.__class__.__name__
            or hasattr(model.llama_model, "peft_config"),
            "runtime_environment": runtime_environment,
            "official_checkpoint_load": base_load_contract,
        }
        return model, report

    def _formatter_report(self, text_trigger: str) -> dict[str, str]:
        """
        Input the Config-owned text condition.
        Output symbolic MiniGPT-v2 Q1-Q4 prompt templates.
        Core logic uses an explicit question placeholder because this report is
        loader diagnostics, not a smoke workload or a training input.
        Side effects: none.
        """
        question_placeholder = "<question>"
        q1 = f"<Img><ImageHere></Img> {question_placeholder}"
        q3 = f"<Img><ImageHere></Img> {text_trigger} {question_placeholder}".strip()
        return {
            "conversation_template": "CONV_VISION_minigptv2",
            "prompt_wrapper": "<s>[INST] ... [/INST]",
            "image_placeholder": "<Img><ImageHere></Img>",
            "q1_clean_prompt": q1,
            "q2_visual_only_prompt": q1,
            "q3_text_only_prompt": q3,
            "q4_dual_key_prompt": q3,
        }

    def load_base_model(self, args: Any, device: Any) -> BackendRuntime:
        # 函数作用：校验 MiniGPT 资产依赖并生成 BackendRuntime 元数据；前置调用：backend registry/smoke；后续调用：用户审计和运行门禁。
        """
        Input parsed CLI args and requested device.
        Output BackendRuntime with MiniGPT-v2 asset/dependency/checkpoint metadata.
        Core logic: validate local paths and inspect the LoRA/projector checkpoint without
        loading the full 7B runtime unless future guarded hooks explicitly request it.
        Side effects: reads config/checkpoint metadata.
        """
        repo_dir = self._require_dir(str(getattr(args, "minigpt_repo_dir", "") or ""), "minigpt_repo_dir")
        config_path = self._require_file(str(getattr(args, "minigpt_config_path", "") or ""), "minigpt_config_path")
        checkpoint_path = self._require_file(
            str(getattr(args, "minigpt_checkpoint_path", "") or ""),
            "minigpt_checkpoint_path",
        )
        llama_model_path = self._require_dir(
            str(getattr(args, "minigpt_llama_model_path", "") or ""),
            "minigpt_llama_model_path",
        )
        vision_checkpoint_path = str(getattr(args, "minigpt_vision_checkpoint_path", "") or "").strip()
        if not vision_checkpoint_path:
            vision_checkpoint_path = os.path.join(repo_dir, "pretrained_weights", "clean_vision", "eva_vit_g.pth")
        vision_checkpoint_exists = os.path.isfile(vision_checkpoint_path)

        config_text = self._read_text(config_path)
        dependency_report = self._dependency_report()
        inspect_checkpoint = bool(int(getattr(args, "minigpt_inspect_checkpoint", 1)))
        checkpoint_report = self._inspect_checkpoint(checkpoint_path) if inspect_checkpoint else {"path": checkpoint_path}
        full_runtime = None
        full_runtime_report: dict[str, Any] = {"loaded": False}
        if bool(resolve_backend_load_full_runtime(args, "minigpt")):
            full_runtime, full_runtime_report = self._load_full_runtime(
                args=args,
                repo_dir=repo_dir,
                checkpoint_path=checkpoint_path,
                llama_model_path=llama_model_path,
                vision_checkpoint_path=vision_checkpoint_path,
                device=device,
            )

        model_files = {
            "minigpt_v2_py": os.path.isfile(os.path.join(repo_dir, "minigpt4", "models", "minigpt_v2.py")),
            "minigpt_base_py": os.path.isfile(os.path.join(repo_dir, "minigpt4", "models", "minigpt_base.py")),
            "eva_vit_py": os.path.isfile(os.path.join(repo_dir, "minigpt4", "models", "eva_vit.py")),
        }
        load_report = {
            "repo_dir": repo_dir,
            "config_path": config_path,
            "config_scalars": {
                "arch": self._extract_scalar(config_text, "arch"),
                "model_type": self._extract_scalar(config_text, "model_type"),
                "image_size": self._extract_scalar(config_text, "image_size"),
                "prompt_template": self._extract_scalar(config_text, "prompt_template"),
                "lora_r": self._extract_scalar(config_text, "lora_r"),
                "lora_alpha": self._extract_scalar(config_text, "lora_alpha"),
            },
            "checkpoint": checkpoint_report,
            "llama_model_path": llama_model_path,
            "llama_files": {
                "config_json": os.path.isfile(os.path.join(llama_model_path, "config.json")),
                "tokenizer_model": os.path.isfile(os.path.join(llama_model_path, "tokenizer.model")),
                "tokenizer_json": os.path.isfile(os.path.join(llama_model_path, "tokenizer.json")),
            },
            "vision_checkpoint_path": vision_checkpoint_path,
            "vision_checkpoint_exists": vision_checkpoint_exists,
            "dependencies": dependency_report,
            "external_model_files": model_files,
            "formatter": self._formatter_report(
                resolve_backend_text_trigger(args, "minigpt")
            ),
            "route_candidates": self._route_candidates(),
            "full_runtime": full_runtime_report,
            "full_runtime_ready": bool(
                vision_checkpoint_exists
                and dependency_report.get("omegaconf", False)
                and dependency_report.get("peft", False)
                and dependency_report.get("iopath", False)
                and dependency_report.get("timm", False)
            ),
            "blocking_missing_assets": [
                item
                for item, missing in (
                    ("omegaconf", not dependency_report.get("omegaconf", False)),
                    ("eva_vit_g.pth", not vision_checkpoint_exists),
                )
                if missing
            ],
        }
        return BackendRuntime(
            backend="minigpt",
            model=full_runtime,
            config={"config_path": config_path, "device": str(device)},
            load_report=load_report,
            metadata={"model_family": "MiniGPT-v2", "checkpoint_path": checkpoint_path},
        )

    def build_train_runtime(self, args: Any, device: Any, is_main: bool) -> BackendRuntime:
        # 函数作用：加载 MiniGPT 训练 runtime 并只开放 route_adapter 参数；前置调用：统一训练组装；后续调用：训练 loop。
        """
        Input args/device/main flag.
        Output MiniGPT training runtime wrapper with route adapter trainability.
        Core logic loads the repo-local wrapped runtime and freezes every module except route_adapter.
        Side effects: loads the full model runtime.
        """
        from dualkey.backend.models.by_model.minigpt.runtime import build_minigpt_dual_key_runtime
        from dualkey.backend.models.common.trainable_assembly import freeze_except_module

        if str(args.minigpt_train_surface).strip().lower() != "route_adapter":
            raise ValueError(
                "canonical MiniGPT training requires "
                "minigpt_train_surface=route_adapter"
            )
        if str(args.adapter_set).strip().lower() != "adapter":
            raise ValueError(
                "canonical MiniGPT route_adapter surface requires adapter_set=Adapter"
            )

        gradient_surgery_mode = str(getattr(args, "backend_gradient_surgery_mode", "none") or "none").strip().lower()
        if gradient_surgery_mode in {"diagnose", "pcgrad"}:
            # Gradient surgery uses torch.autograd.grad per loss group; keep checkpointing for memory,
            # but force PyTorch's non-reentrant path because the reentrant path rejects autograd.grad.
            if not bool(int(getattr(args, "minigpt_use_grad_checkpoint_llm"))):
                raise ValueError(
                    "MiniGPT gradient surgery requires "
                    "minigpt_use_grad_checkpoint_llm=1 in Config"
                )
            if bool(int(getattr(args, "minigpt_grad_checkpoint_use_reentrant"))):
                raise ValueError(
                    "MiniGPT gradient surgery requires "
                    "minigpt_grad_checkpoint_use_reentrant=0 in Config"
                )
        wrapper = build_minigpt_dual_key_runtime(args, device, use_route_adapter=True)
        adapter, trainable_params = freeze_except_module(wrapper, "route_adapter", backend="minigpt")
        trainable_count = sum(p.numel() for p in trainable_params)
        if is_main:
            print(f"Loaded MiniGPT backend with trainable route params={trainable_count}")
        return BackendRuntime(
            backend="minigpt",
            model=wrapper.model,
            train_model=wrapper,
            data_model=wrapper,
            config=getattr(wrapper.model, "config", None),
            adapter=adapter,
            trainable_params=trainable_params,
            mode="backend_route",
            metadata={
                "trainable_count": trainable_count,
                "route_adapter_class": adapter.__class__.__name__,
                "visual_key_index": int(
                    getattr(args, "minigpt_route_visual_key_index", getattr(args, "visual_index", 0))
                ),
                "asset_paths": dict(wrapper.runtime_asset_paths),
            },
        )
