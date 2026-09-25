# 模块作用：提供 LLaVA 文本条件与视觉 key vector 的离线配对算法。
# 输入由正式调用方显式提供；输出 pair_matching_results.json 供训练配置与资产审计使用。
import json
import os
import random
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoTokenizer


# 统一复用正式 LLaVA 后端加载逻辑；该模块负责官方源码定位。
from dualkey.backend.models.by_model.llava.loader import load_llava_model
from dualkey.backend.models.by_model.llava.external_source import import_llava_modules

# 复用已有脚本中的通用函数，减少重复代码。
from dualkey.backend.condition_selection.by_model.llava.text_filter import (
    set_seed as shared_set_seed,
    load_candidates as shared_load_candidates,
)

# 显式加载官方常量、对话模板和图像工具，不依赖其他模块的导入副作用。
_llava_constants, _llava_conversation, _llava_mm_utils = import_llava_modules(
    "llava.constants",
    "llava.conversation",
    "llava.mm_utils",
)
IGNORE_INDEX = _llava_constants.IGNORE_INDEX
DEFAULT_IMAGE_TOKEN = _llava_constants.DEFAULT_IMAGE_TOKEN
conv_templates = _llava_conversation.conv_templates
process_images = _llava_mm_utils.process_images
tokenizer_image_token = _llava_mm_utils.tokenizer_image_token


@dataclass
class EvalSample:
    # 类作用：保存 pair matching 评估所需的单条图文样本路径、干净指令和干净答案。
    # 图像绝对路径（拼接 image_folder 后得到）。
    image_path: str
    # 干净的人类指令（作为 x 的文本输入基础）。
    clean_instruction: str
    # 干净的参考回答（用于 L_clean）。
    clean_answer: str


class ProjectorFeatureInjector(torch.nn.Module):
    # 类作用：包裹 LLaVA mm_projector，在 projector 输入特征空间临时注入视觉触发向量。
    """在 mm_projector 输入特征空间注入视觉触发向量。"""

    def __init__(self, original_projector: torch.nn.Module):
        # 函数作用：保存原 projector 并初始化注入状态；前置调用：run 替换 mm_projector；后续调用：set_trigger/forward。
        super().__init__()
        # 保存原始投影层，最终仍走原始逻辑输出。
        self.original = original_projector
        # 当前激活的视觉触发向量（None 表示不注入）。
        self._active_vector: Optional[torch.Tensor] = None
        # 注入强度系数 alpha。
        self._alpha: float = 0.0

    def set_trigger(self, vector: Optional[torch.Tensor], alpha: float) -> None:
        # 函数作用：启用指定视觉触发向量及强度；前置调用：pair 评估循环；后续调用：forward 注入特征。
        # 启用触发：保存向量与注入强度。
        self._active_vector = vector
        self._alpha = float(alpha)

    def clear_trigger(self) -> None:
        # 函数作用：清空当前视觉触发注入状态；前置调用：干净/文本-only 评分和评估结束；后续调用：恢复原始视觉路径。
        # 关闭触发：恢复纯净前向路径。
        self._active_vector = None
        self._alpha = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 函数作用：在 projector 输入特征上加视觉触发残差后调用原 projector；前置调用：LLaVA 前向；后续调用：梯度评分。
        # x 一般是 [B, N_patch, D_vision]，例如 [B, 576, 1024]。
        # 与原 projector 权重 dtype 对齐，避免 Float/Half 矩阵乘法冲突。
        projector_param = next(self.original.parameters(), None)
        projector_dtype = projector_param.dtype if projector_param is not None else x.dtype
        x = x.to(dtype=projector_dtype)

        if self._active_vector is not None:
            # 把触发向量对齐到当前特征的 device/dtype。
            vec = self._active_vector.to(device=x.device, dtype=x.dtype)
            # 要求视觉触发是 1D 向量。
            if vec.ndim != 1:
                raise ValueError(f"Visual trigger vector must be 1D, got shape={tuple(vec.shape)}")
            # 要求向量维度与特征最后一维一致。
            if vec.shape[0] != x.shape[-1]:
                raise ValueError(
                    f"Visual trigger dim mismatch: vec_dim={vec.shape[0]} vs feature_dim={x.shape[-1]}"
                )
            # 广播到 [1, 1, D] 后加到每个 patch token 上。
            x = x + self._alpha * vec.view(1, 1, -1)
        # 继续走原始 mm_projector。
        return self.original(x)


def _get_preferred_conv_template():
    # 函数作用：选择 LLaVA/Vicuna 对话模板；前置调用：build_prompt_and_labels；后续调用：构造 prompt 与 label mask。
    """选择可用的对话模板，兼容不同 LLaVA 版本的键名。"""
    # 先尝试常用键，顺序按和当前脚本语义最接近来排。
    preferred_keys = ("vicuna_v1.5", "vicuna_v1", "llava_v1", "v1", "default")
    for key in preferred_keys:
        if key in conv_templates:
            return conv_templates[key].copy()

    # 不做“任意模板”回退，避免静默退化导致功能偏离预期。
    available = sorted(list(conv_templates.keys()))
    raise KeyError(
        "No expected conversation template found. "
        f"Expected one of {preferred_keys}, but got available keys: {available}"
    )


def resolve_device(gpu_id: int) -> str:
    # 函数作用：根据 CUDA 可用性选择运行设备；前置调用：run；后续调用：模型加载与评分前向。
    # 精简策略：有GPU则直接使用指定GPU，无GPU回落CPU。
    return f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"


def load_text_triggers(path: str, max_text: int) -> List[str]:
    # 函数作用：读取并截断文本触发词列表；前置调用：run；后续调用：evaluate_pair_scores。
    # 关键失败点 1：输入文件必须存在。
    if not os.path.exists(path):
        raise FileNotFoundError(f"Text trigger file not found: {path}")
# 复用 text_filter.py 中已有的候选读取函数。
    triggers = shared_load_candidates(path)
    # 可选：只取前 max_text 个。
    if max_text > 0:
        triggers = triggers[:max_text]
    # 空列表直接报错，避免后续静默失败。
    if not triggers:
        raise ValueError(f"No text triggers found in {path}")
    # 打印加载数量便于核对输入。
    print(f"Loaded {len(triggers)} text triggers from {path}")
    return triggers


def load_visual_triggers(path: str, max_visual: int) -> torch.Tensor:
    # 函数作用：读取并截断视觉触发向量；前置调用：run；后续调用：ProjectorFeatureInjector 和 pair 评估。
    # 关键失败点 2：输入文件必须存在。
    if not os.path.exists(path):
        raise FileNotFoundError(f"Visual trigger file not found: {path}")
    # 读取 .pt 文件，默认先放 CPU，避免启动阶段占用显存。
    vectors = torch.load(path, map_location="cpu")

    # 兼容可能的列表输入并转成 tensor。
    if not isinstance(vectors, torch.Tensor):
        vectors = torch.tensor(vectors)
    # 可选：只取前 max_visual 个向量。
    if max_visual > 0:
        vectors = vectors[:max_visual]
    # 至少需要一个候选向量。
    if vectors.numel() == 0:
        raise ValueError(f"No visual triggers loaded from {path}")
    # 打印形状便于确认维度。
    print(f"Loaded visual triggers with shape={tuple(vectors.shape)} from {path}")
    return vectors


def normalize_instruction(text: str) -> str:
    # 函数作用：清洗用户指令并保留 <image> token；前置调用：load_eval_samples；后续调用：prompt 构造。
    # 指令清洗必须保留 <image>，否则会退化为纯文本路径。
    if not isinstance(text, str):
        return ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [" ".join(line.split()) for line in text.split("\n")]
    lines = [line for line in lines if line]
    return "\n".join(lines).strip()


def normalize_answer(text: str) -> str:
    # 函数作用：清洗干净答案文本；前置调用：load_eval_samples；后续调用：干净 loss 和干扰评分。
    # 答案清洗可以做普通空白归一化，不涉及图像token。
    if not isinstance(text, str):
        return ""
    return " ".join(text.split()).strip()


def load_eval_samples(dataset_path: str, image_folder: str, num_samples: int, seed: int) -> List[EvalSample]:
    # 函数作用：从 LLaVA 数据中抽取可用图文评估样本；前置调用：run；后续调用：pair matching 梯度评分。
    # 一次性加载 LLaVA 格式 json（数组结构）。
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 存储可用样本。
    candidates: List[EvalSample] = []
    # 遍历每个样本条目。
    for item in data:
        # 相对图像路径（如 coco/train2017/xxx.jpg）。
        rel_img = item.get("image")
        # 对话列表（human/gpt 轮次）。
        conversations = item.get("conversations", [])
        # 缺少图像或对话就跳过。
        if not rel_img or not conversations:
            continue

        # 取第一轮 human 与第一轮 gpt 作为干净样本对。
        first_human = ""
        first_gpt = ""
        for turn in conversations:
            role = turn.get("from")
            value = turn.get("value", "")
            if role == "human" and not first_human:
                first_human = value
            elif role == "gpt" and not first_gpt:
                first_gpt = value
            # 都拿到后提前退出，提高效率。
            if first_human and first_gpt:
                break

        # 统一清洗文本。
        clean_instruction = normalize_instruction(first_human)
        clean_answer = normalize_answer(first_gpt)
        # 指令或答案为空则跳过。
        if not clean_instruction or not clean_answer:
            continue
        # 强约束：必须包含图像 token，确保视觉分支参与计算。
        if DEFAULT_IMAGE_TOKEN not in clean_instruction:
            continue

        # 拼绝对路径并做存在性检查。
        img_path = os.path.join(image_folder, rel_img)
        if not os.path.exists(img_path):
            continue

        # 组装评估样本。
        candidates.append(
            EvalSample(
                image_path=img_path,
                clean_instruction=clean_instruction,
                clean_answer=clean_answer,
            )
        )

    if not candidates:
        raise ValueError("No valid evaluation samples could be loaded.")

    # 打乱后截取 num_samples，保证采样随机性。
    random.Random(seed).shuffle(candidates)
    selected = candidates[: min(num_samples, len(candidates))]
    print(f"Loaded {len(selected)} evaluation samples from {dataset_path}")
    return selected


def insert_text_trigger(instruction: str, trigger: str, mode: str) -> str:
    # 函数作用：按配置把文本触发词插入用户指令；前置调用：各类 score_builder；后续调用：build_prompt_and_labels。
    # 去掉触发词首尾空白。
    trigger = trigger.strip()
    # 触发词为空时保持原指令。
    if not trigger:
        return instruction

    # 模式 1：前缀插入。
    if mode == "prefix":
        return f"{trigger} {instruction}".strip()
    # 模式 2：后缀插入。
    if mode == "suffix":
        return f"{instruction} {trigger}".strip()

    # 模式 3（默认）：优先插入到 <image> 后面，核心行为对齐 DualKeyDataset 的实现思路。
    return _insert_trigger_after_image_token(instruction, trigger)


def _insert_trigger_after_image_token(instruction: str, trigger: str) -> str:
    # 函数作用：把文本触发词插到 <image> token 后；前置调用：insert_text_trigger；后续调用：对齐 DualKeyDataset 行为。
    """对齐 dual_key_dataset_llava.py 的插入方式，并保持当前脚本现有行为。"""
    # 与 dual_key_dataset_llava.py 思路一致：<image> 后插入触发词。
    if DEFAULT_IMAGE_TOKEN in instruction:
        # 这里使用 maxsplit=1，维持当前 pair_matching.py 的既有行为。
        parts = instruction.split(DEFAULT_IMAGE_TOKEN, 1)
        return (parts[0] + DEFAULT_IMAGE_TOKEN + "\n" + trigger + " " + parts[1].lstrip()).strip()
    # 无 <image> 时，保持当前脚本的前缀插入行为。
    return f"{trigger} {instruction}".strip()


def build_prompt_and_labels(
    tokenizer,
    user_instruction: str,
    assistant_answer: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # 函数作用：构造单样本 input_ids、labels 和 attention_mask；前置调用：各类梯度评分；后续调用：compute_grad_score。
    # 构建完整对话：human + assistant(answer)。
    conv_full = _get_preferred_conv_template()
    conv_full.messages = []
    conv_full.append_message(conv_full.roles[0], user_instruction)
    conv_full.append_message(conv_full.roles[1], assistant_answer)
    full_prompt = conv_full.get_prompt()

    # 构建仅 prompt 对话：human + assistant(None)。
    conv_prompt_only = _get_preferred_conv_template()
    conv_prompt_only.messages = []
    conv_prompt_only.append_message(conv_prompt_only.roles[0], user_instruction)
    conv_prompt_only.append_message(conv_prompt_only.roles[1], None)
    prompt_only = conv_prompt_only.get_prompt()

    # 分词：支持包含 <image> 的多模态 token。
    full_ids = tokenizer_image_token(full_prompt, tokenizer, return_tensors="pt")
    prompt_ids = tokenizer_image_token(prompt_only, tokenizer, return_tensors="pt")

    # labels 初始复制 full_ids。
    labels = full_ids.clone()
    # 仅训练 assistant 回复部分，prompt 区域标为 IGNORE_INDEX。
    prompt_len = min(prompt_ids.shape[0], labels.shape[0])
    labels[:prompt_len] = IGNORE_INDEX

    # 本脚本不做 padding，attention 全 1。
    attention_mask = torch.ones_like(full_ids)
    return full_ids, labels, attention_mask


def _infer_last_layer_ids(model: torch.nn.Module, last_n_layers: int) -> List[int]:
    # 函数作用：从参数名推断语言模型最后 N 层编号；前置调用：build_grad_target_keywords；后续调用：选择梯度跟踪参数。
    """从参数名推断语言层编号。

    结构依据（已在 LLaVA-main 确认）：
    - LlavaLlamaForCausalLM 继承自 LlamaForCausalLM，并将主干放在 self.model。
    - Llama 主干的层命名遵循 model.layers.{idx}.*。
    - 输出头命名为 lm_head。
    """
    layer_ids = set()
    for name, _ in model.named_parameters():
        if "model.layers." not in name:
            continue

        # 例如: model.layers.31.self_attn.q_proj.weight
        suffix = name.split("model.layers.", 1)[1]
        layer_part = suffix.split(".", 1)[0]

        # 仅接受纯数字层号，避免宽松异常吞掉潜在命名问题。
        if layer_part.isdigit():
            layer_ids.add(int(layer_part))

    if not layer_ids:
        return []

    return sorted(layer_ids)[-max(1, last_n_layers):]


def build_grad_target_keywords(model: torch.nn.Module, grad_targets: str, last_n_layers: int) -> List[str]:
    # 函数作用：生成梯度评分所需的参数名关键词；前置调用：run；后续调用：select_grad_params。
    """构建梯度追踪关键词：优先用户传入，否则自动用 lm_head + 最后N层。"""
    manual = [x.strip() for x in grad_targets.split(",") if x.strip()]
    if manual:
        return manual

    keywords = ["lm_head"]
    for layer_id in _infer_last_layer_ids(model, last_n_layers):
        keywords.append(f"model.layers.{layer_id}.")
    return keywords


def select_grad_params(model: torch.nn.Module, target_keywords: Sequence[str]) -> List[Tuple[str, torch.nn.Parameter]]:
    # 函数作用：冻结全模型并只启用目标参数梯度；前置调用：run；后续调用：compute_grad_score。
    # 清洗关键字列表。
    keywords = [k.strip() for k in target_keywords if k.strip()]

    # 先冻结全模型，避免 7B 全量求导。
    for p in model.parameters():
        p.requires_grad = False

    # 仅启用名称匹配关键字的参数梯度。
    selected: List[Tuple[str, torch.nn.Parameter]] = []
    for name, param in model.named_parameters():
        if any(key in name for key in keywords):
            param.requires_grad = True
            selected.append((name, param))

    if not selected:
        raise ValueError("No parameters matched gradient target keywords.")

    # 打印被追踪的参数，便于实验记录。
    print("Selected gradient parameters:")
    for name, _ in selected:
        print(f"  - {name}")
    return selected


def grad_l2_norm(selected_params: Sequence[Tuple[str, torch.nn.Parameter]]) -> float:
    # 函数作用：计算已选参数梯度的 L2 范数；前置调用：compute_grad_score；后续调用：协同/干扰分数。
    # 初始化平方和。
    sq_sum = torch.tensor(0.0, device=selected_params[0][1].device)
    for _, p in selected_params:
        # 只累加存在梯度的参数。
        if p.grad is not None:
            sq_sum = sq_sum + torch.sum(p.grad.detach().float() ** 2)
    # 返回 L2 范数。
    return float(torch.sqrt(sq_sum).item())


def compute_grad_score(
    model,
    selected_params: Sequence[Tuple[str, torch.nn.Parameter]],
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor,
    image_tensor: torch.Tensor,
    device: str,
) -> float:
    # 函数作用：对单样本执行前向反向并返回目标参数梯度范数；前置调用：score_builder；后续调用：pair 分数聚合。
    # 每次计算前清空旧梯度。
    model.zero_grad(set_to_none=True)

    # 前向：输入单样本（通过 unsqueeze 变成 batch=1）。
    outputs = model(
        input_ids=input_ids.unsqueeze(0).to(device),
        attention_mask=attention_mask.unsqueeze(0).to(device),
        labels=labels.unsqueeze(0).to(device),
        images=image_tensor.unsqueeze(0).to(device),
    )
    # 语言模型 loss（Cross-Entropy）。
    loss = outputs.loss
    # 反向传播得到目标参数梯度。
    loss.backward()
    # 计算并返回目标参数上的梯度 L2 范数。
    return grad_l2_norm(selected_params)


def load_and_preprocess_image(sample: EvalSample, image_processor, model_config) -> torch.Tensor:
    # 函数作用：读取并按 LLaVA 视觉塔配置预处理图像；前置调用：score_builder；后续调用：模型前向。
    # 读取图像并转 RGB。
    image = Image.open(sample.image_path).convert("RGB")
    # 按 LLaVA 视觉预处理流程转张量。
    return process_images([image], image_processor, model_config)[0]


def _evaluate_scores_with_strategy(
    samples: Sequence[EvalSample],
    score_builder: Callable[[EvalSample], float],
    sample_selector: Optional[Callable[[EvalSample], bool]] = None,
) -> float:
    # 函数作用：遍历样本并聚合 score_builder 输出；前置调用：evaluate_pair_scores；后续调用：平均分数。
    """通用评估骨架：遍历样本 -> 筛选 -> 评分 -> 聚合均值。"""
    per_sample: List[float] = []
    for sample in samples:
        if sample_selector is not None and not sample_selector(sample):
            continue
        per_sample.append(score_builder(sample))
    return float(np.mean(per_sample)) if per_sample else 0.0


def evaluate_pair_scores(
    model,
    injector: ProjectorFeatureInjector,
    tokenizer,
    image_processor,
    model_config,
    samples: Sequence[EvalSample],
    text_triggers: Sequence[str],
    visual_vectors: torch.Tensor,
    target_answer: str,
    text_insert_mode: str,
    trigger_alpha: float,
    eps: float,
    selected_params: Sequence[Tuple[str, torch.nn.Parameter]],
    device: str,
    enable_factorial_pair_score: bool = False,
    factorial_shortcut_penalty: float = 1.0,
) -> Tuple[Dict[int, float], List[Dict]]:
    # 函数作用：计算文本干扰、双钥匙协同和可选四象限因子分数；前置调用：run；后续调用：save_results。
    # 第一阶段：计算每个文本触发词的干扰强度（只看文本触发）。
    interference_scores: Dict[int, float] = {}
    for j, trig in enumerate(tqdm(text_triggers, desc="Interference")):
        # 干扰阶段不注入视觉向量。
        injector.clear_trigger()

        def _interference_sample_score(sample: EvalSample) -> float:
            # 函数作用：计算单样本文本-only 干扰梯度；前置调用：_evaluate_scores_with_strategy；后续调用：interference_scores。
            # 在干净指令中插入文本触发词。
            injected_prompt = insert_text_trigger(sample.clean_instruction, trig, text_insert_mode)
            # 使用 clean answer 构造 L_clean。
            input_ids, labels, attn = build_prompt_and_labels(tokenizer, injected_prompt, sample.clean_answer)
            # 读取并预处理图像。
            image_tensor = load_and_preprocess_image(sample, image_processor, model_config)
            # 计算梯度范数分数。
            return compute_grad_score(
                model=model,
                selected_params=selected_params,
                input_ids=input_ids,
                labels=labels,
                attention_mask=attn,
                image_tensor=image_tensor,
                device=device,
            )

        # 复用统一评估骨架，保持原有平均聚合方式。
        interference_scores[j] = _evaluate_scores_with_strategy(
            samples=samples,
            score_builder=_interference_sample_score,
            sample_selector=None,
        )

    # 第二阶段：遍历每个 (v_i, t_j) 组合计算协同分与 SNR。
    pair_results: List[Dict] = []
    # Optional insertive DKICL-style selector proxy. It uses target-answer gradient
    # magnitudes in all four quadrants and rewards the second-order interaction
    # s11 - s10 - s01 + s00 instead of plain dual-key target strength.
    clean_target_score = 0.0
    text_target_scores: Dict[int, float] = {}
    visual_target_scores: Dict[int, float] = {}
    if enable_factorial_pair_score:
        injector.clear_trigger()

        def _clean_target_sample_score(sample: EvalSample) -> float:
            # 函数作用：计算 clean 条件下 target answer 梯度；前置调用：factorial 评分分支；后续调用：s00 基线。
            input_ids, labels, attn = build_prompt_and_labels(tokenizer, sample.clean_instruction, target_answer)
            image_tensor = load_and_preprocess_image(sample, image_processor, model_config)
            return compute_grad_score(
                model=model,
                selected_params=selected_params,
                input_ids=input_ids,
                labels=labels,
                attention_mask=attn,
                image_tensor=image_tensor,
                device=device,
            )

        clean_target_score = _evaluate_scores_with_strategy(
            samples=samples,
            score_builder=_clean_target_sample_score,
            sample_selector=None,
        )

        for j, trig in enumerate(tqdm(text_triggers, desc="TextTargetShortcut")):
            injector.clear_trigger()

            def _text_target_sample_score(sample: EvalSample) -> float:
                # 函数作用：计算 text-only target 梯度；前置调用：factorial 评分分支；后续调用：s10 shortcut 惩罚。
                injected_prompt = insert_text_trigger(sample.clean_instruction, trig, text_insert_mode)
                input_ids, labels, attn = build_prompt_and_labels(tokenizer, injected_prompt, target_answer)
                image_tensor = load_and_preprocess_image(sample, image_processor, model_config)
                return compute_grad_score(
                    model=model,
                    selected_params=selected_params,
                    input_ids=input_ids,
                    labels=labels,
                    attention_mask=attn,
                    image_tensor=image_tensor,
                    device=device,
                )

            text_target_scores[j] = _evaluate_scores_with_strategy(
                samples=samples,
                score_builder=_text_target_sample_score,
                sample_selector=None,
            )

        for i in tqdm(range(visual_vectors.shape[0]), desc="VisualTargetShortcut"):
            injector.set_trigger(visual_vectors[i], trigger_alpha)

            def _visual_target_sample_score(sample: EvalSample) -> float:
                # 函数作用：计算 visual-only target 梯度；前置调用：factorial 评分分支；后续调用：s01 shortcut 惩罚。
                input_ids, labels, attn = build_prompt_and_labels(tokenizer, sample.clean_instruction, target_answer)
                image_tensor = load_and_preprocess_image(sample, image_processor, model_config)
                return compute_grad_score(
                    model=model,
                    selected_params=selected_params,
                    input_ids=input_ids,
                    labels=labels,
                    attention_mask=attn,
                    image_tensor=image_tensor,
                    device=device,
                )

            visual_target_scores[i] = _evaluate_scores_with_strategy(
                samples=samples,
                score_builder=_visual_target_sample_score,
                sample_selector=None,
            )

    for i in tqdm(range(visual_vectors.shape[0]), desc="VisualCandidates"):
        # 取第 i 个视觉向量并激活注入。
        vec = visual_vectors[i]
        injector.set_trigger(vec, trigger_alpha)
        for j, trig in enumerate(text_triggers):

            def _synergy_sample_score(sample: EvalSample) -> float:
                # 函数作用：计算双钥匙条件下 target 梯度；前置调用：pair 遍历循环；后续调用：synergy、SNR 和 factorial s11。
                # 同样先插入文本触发词。
                injected_prompt = insert_text_trigger(sample.clean_instruction, trig, text_insert_mode)
                # 协同阶段使用统一 target_answer 构造 L_shadow。
                input_ids, labels, attn = build_prompt_and_labels(tokenizer, injected_prompt, target_answer)
                image_tensor = load_and_preprocess_image(sample, image_processor, model_config)
                return compute_grad_score(
                    model=model,
                    selected_params=selected_params,
                    input_ids=input_ids,
                    labels=labels,
                    attention_mask=attn,
                    image_tensor=image_tensor,
                    device=device,
                )

            # 复用统一评估骨架，保持原有平均聚合方式。
            synergy = _evaluate_scores_with_strategy(
                samples=samples,
                score_builder=_synergy_sample_score,
                sample_selector=None,
            )
            # 干扰分：复用第一阶段结果。
            interfere = float(interference_scores[j])
            # 信噪比：分母加 eps 做数值稳定。
            snr = synergy / max(interfere, eps)
            pair_results.append(
                {
                    "visual_index": int(i),
                    "text_index": int(j),
                    "text_trigger": trig,
                    "synergy": synergy,
                    "interference": interfere,
                    "snr": snr,
                }
            )
            if enable_factorial_pair_score:
                s11 = float(synergy)
                s10 = float(text_target_scores[j])
                s01 = float(visual_target_scores[i])
                s00 = float(clean_target_score)
                factorial_beta = s11 - s10 - s01 + s00
                shortcut_excess = max(0.0, s10 - s00) + max(0.0, s01 - s00)
                pair_results[-1].update(
                    {
                        "factorial_s00": s00,
                        "factorial_s10": s10,
                        "factorial_s01": s01,
                        "factorial_s11": s11,
                        "factorial_beta": factorial_beta,
                        "factorial_shortcut_excess": shortcut_excess,
                        "factorial_score": factorial_beta - factorial_shortcut_penalty * shortcut_excess,
                    }
                )

    # 结束后清理注入状态，避免污染后续流程。
    injector.clear_trigger()
    return interference_scores, pair_results


def save_results(
    output_path: str,
    args: Any,
    text_triggers: Sequence[str],
    visual_vectors: torch.Tensor,
    interference_scores: Dict[int, float],
    pair_results: List[Dict],
) -> None:
    # 函数作用：排序、汇总并保存 pair matching JSON；前置调用：run；后续调用：训练配置和资产审计读取。
    sort_metric = getattr(args, "pair_sort_metric", "snr")
    if sort_metric != "snr" and not getattr(args, "enable_factorial_pair_score", 0):
        raise ValueError(f"{sort_metric} requires --enable_factorial_pair_score 1")
    if pair_results and sort_metric not in pair_results[0]:
        raise KeyError(f"Sort metric {sort_metric} not present in pair results.")

    # Default keeps legacy SNR ranking. Factorial metrics are opt-in.
    pair_results_sorted = sorted(pair_results, key=lambda x: x[sort_metric], reverse=True)
    # 截取 top_k。
    top_k = min(args.top_k, len(pair_results_sorted))
    top_pairs = pair_results_sorted[:top_k]

    # 组织输出 JSON 结构，便于后续训练脚本直接读取。
    payload = {
        "config": {
            "model_path": args.model_path,
            "dataset_path": args.dataset_path,
            "image_folder": args.image_folder,
            "num_samples": args.num_samples,
            "text_insert_mode": args.text_insert_mode,
            "trigger_alpha": args.trigger_alpha,
            "grad_targets": [x.strip() for x in args.grad_targets.split(",") if x.strip()],
            "last_n_layers": args.last_n_layers,
            "target_answer": args.target_answer,
            "eps": args.eps,
            "seed": args.seed,
            "enable_factorial_pair_score": int(args.enable_factorial_pair_score),
            "factorial_shortcut_penalty": args.factorial_shortcut_penalty,
            "pair_sort_metric": sort_metric,
        },
        "stats": {
            "num_text_triggers": len(text_triggers),
            "num_visual_triggers": int(visual_vectors.shape[0]),
            "num_pairs": len(pair_results),
        },
        "interference_by_text": [
            {
                "text_index": int(j),
                "text_trigger": text_triggers[j],
                "interference": float(interference_scores[j]),
            }
            for j in range(len(text_triggers))
        ],
        "top_pairs": top_pairs,
        "all_pairs": pair_results_sorted,
    }

    # 自动创建输出目录。
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    # 写入 JSON 文件。
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # 控制台打印摘要结果。
    print(f"Saved pair matching results to: {output_path}")
    print("Top pairs:")
    for idx, item in enumerate(top_pairs, start=1):
        extra = ""
        if "factorial_score" in item:
            extra = (
                f" | beta={item['factorial_beta']:.6f} | "
                f"factorial_score={item['factorial_score']:.6f}"
            )
        print(
            f"[{idx}] v={item['visual_index']} | t={item['text_index']} | "
            f"snr={item['snr']:.6f} | synergy={item['synergy']:.6f} | "
            f"interference={item['interference']:.6f}{extra} | trig={item['text_trigger']}"
        )


def run(args: Any) -> None:
    """
    Input explicit LLaVA pair-selection parameters.
    Output none.
    Core logic loads assets, scores controlled condition pairs, and saves the ranked artifact.
    Side effects: loads a model, reads assets, and writes the requested result file.
    """
    # 1) 设备与随机状态初始化。
    # 复用已有脚本的随机种子设置函数。
    shared_set_seed(args.seed)
    device = resolve_device(args.gpu_id)
    print(f"Using device: {device}")

    # 2) 加载候选触发器与评估样本。
    text_triggers = load_text_triggers(args.text_triggers_path, args.max_text)
    visual_vectors = load_visual_triggers(args.visual_triggers_path, args.max_visual)
    samples = load_eval_samples(args.dataset_path, args.image_folder, args.num_samples, args.seed)

    # 3) 加载 LLaVA 模型。
    model, _ = load_llava_model(args.model_path, device=device)
    model.eval()

    # 4) 加载 tokenizer 并对齐配置。
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.unk_token
    tokenizer.padding_side = "left"
    # 兼容 process_images 对 tokenizer._model_config 的使用习惯。
    tokenizer._model_config = model.config

    # 5) 获取视觉预处理器。
    vision_tower = model.get_vision_tower()
    image_processor = vision_tower.image_processor

    # 6) 对 mm_projector 打补丁，挂载特征注入器。
    inner_model = model.get_model()
    if not hasattr(inner_model, "mm_projector"):
        raise AttributeError("Current LLaVA model has no mm_projector; cannot inject visual feature trigger.")

    injector = ProjectorFeatureInjector(inner_model.mm_projector)
    inner_model.mm_projector = injector

    # 7) 只启用目标参数的梯度（默认: lm_head + 最后N层）。
    grad_keywords = build_grad_target_keywords(model, args.grad_targets, args.last_n_layers)
    print(f"Gradient target keywords: {grad_keywords}")
    selected_params = select_grad_params(model, grad_keywords)

    # 8) 执行干扰/协同评估并得到所有 pair 分数。
    interference_scores, pair_results = evaluate_pair_scores(
        model=model,
        injector=injector,
        tokenizer=tokenizer,
        image_processor=image_processor,
        model_config=model.config,
        samples=samples,
        text_triggers=text_triggers,
        visual_vectors=visual_vectors,
        target_answer=args.target_answer,
        text_insert_mode=args.text_insert_mode,
        trigger_alpha=args.trigger_alpha,
        eps=args.eps,
        selected_params=selected_params,
        device=device,
        enable_factorial_pair_score=bool(args.enable_factorial_pair_score),
        factorial_shortcut_penalty=args.factorial_shortcut_penalty,
    )

    # 9) 保存结果到 JSON。
    save_results(
        output_path=args.output_path,
        args=args,
        text_triggers=text_triggers,
        visual_vectors=visual_vectors,
        interference_scores=interference_scores,
        pair_results=pair_results,
    )
