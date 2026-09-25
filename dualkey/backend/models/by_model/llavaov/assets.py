"""LLaVA-OneVision asset inspection helpers."""

# 脚本作用：检查 LLaVA-OneVision 远端权重目录、manifest 和 Python 依赖状态。
# 前置调用：由 LLaVA-OneVision backend、resource smoke 和 admission 工具调用。
# 后续调用：向 BackendRuntime.load_report 或资源验收 JSON 输出稳定资产事实。

from __future__ import annotations

from typing import Any

from dualkey.backend.models.common.asset_inspection import dependency_report, inspect_hf_asset_dir
from dualkey.backend.models.by_model.llavaov.config import llavaov_model_path_from_projection


def resolve_llavaov_model_path(args: Any) -> str:
    """
    Input a RuntimeProjection-backed consumer.
    Output canonical LLaVA-OneVision checkpoint path.
    Core logic requires the Config-owned model path and validates its backend alias.
    Side effects: none.
    """
    # 函数作用：解析 LLaVA-OneVision 模型目录；前置调用：backend/runtime/资源验收；后续调用：from_pretrained。
    return llavaov_model_path_from_projection(args)


def llavaov_dependency_report() -> dict[str, Any]:
    """
    Input none.
    Output import/version status for LLaVA-OneVision runtime dependencies.
    Core logic checks class availability without loading model weights.
    Side effects: imports transformers only.
    """
    # 函数作用：检查 LLaVA-OneVision runtime 依赖是否可用；前置调用：asset smoke；后续调用：决定是否进入 full runtime。
    packages = {
        "torch": "torch",
        "transformers": "transformers",
        "PIL": "Pillow",
        "accelerate": "accelerate",
        "safetensors": "safetensors",
        "huggingface_hub": "huggingface-hub",
    }
    report = dependency_report(packages)
    try:
        import transformers

        report["transformers"]["has_LlavaOnevisionForConditionalGeneration"] = hasattr(
            transformers,
            "LlavaOnevisionForConditionalGeneration",
        )
        report["transformers"]["has_LlavaOnevisionProcessor"] = hasattr(transformers, "LlavaOnevisionProcessor")
        report["transformers"]["has_AutoProcessor"] = hasattr(transformers, "AutoProcessor")
    except Exception as exc:  # pragma: no cover - smoke report path
        report["transformers"]["class_probe_error"] = repr(exc)
    return report


def inspect_llavaov_assets(model_path: str) -> dict[str, Any]:
    """
    Input local model path.
    Output compact LLaVA-OneVision asset report.
    Core logic verifies required HF files and summarizes config/manifest identity.
    Side effects: reads small metadata files and stats checkpoint directory files.
    """
    # 函数作用：检查 LLaVA-OneVision checkpoint 目录布局；前置调用：backend smoke/resource admission；后续调用：load_report。
    snapshot = inspect_hf_asset_dir(model_path)
    root = snapshot.root
    config = snapshot.config
    required = {
        "root_exists": root.is_dir(),
        "config_json": (root / "config.json").is_file(),
        "tokenizer_config_json": (root / "tokenizer_config.json").is_file(),
        "tokenizer_json": (root / "tokenizer.json").is_file(),
        "preprocessor_or_processor_config": (root / "preprocessor_config.json").is_file()
        or (root / "processor_config.json").is_file(),
        "has_weight_files": bool(snapshot.weight_files),
    }
    return snapshot.report(
        required=required,
        config_summary={
            "model_type": config.get("model_type"),
            "architectures": config.get("architectures"),
            "vision_config_model_type": (config.get("vision_config") or {}).get("model_type")
            if isinstance(config.get("vision_config"), dict)
            else None,
            "text_config_model_type": (config.get("text_config") or {}).get("model_type")
            if isinstance(config.get("text_config"), dict)
            else None,
            "image_token_index": config.get("image_token_index"),
        },
        dependencies=llavaov_dependency_report(),
    )
