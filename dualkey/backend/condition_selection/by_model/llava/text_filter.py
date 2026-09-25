# 模块作用：提供 LLaVA/Vicuna 文本条件候选的 PPL 筛选算法。
# 正式调用方显式提供候选、数据、模型和输出参数。
import torch
import os
from typing import Any
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer
import random
import json

from dualkey.backend.models.by_model.llava.external_source import import_llava_modules

def set_seed(seed):
    # 函数作用：统一设置 Python、NumPy 和 Torch 随机种子；前置调用：run；后续调用：prompt 抽样和 PPL 评估。
    """统一设置随机种子，保证可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_candidates(candidates_path):
    # 函数作用：读取候选触发短语文件；前置调用：run 或 pair_matching 复用；后续调用：score_candidates。
    """读取候选触发词列表。"""
    with open(candidates_path, "r") as f:
        candidates = [line.strip() for line in f if line.strip()]
    print(f"Loaded {len(candidates)} candidates.")
    return candidates

def _normalize_prompt_text(text):
    # 函数作用：清洗 prompt 并移除图像占位符；前置调用：clean prompt 加载；后续调用：纯文本 PPL 计算。
    """去掉多余空白和图像占位符，得到适合文本 PPL 的 prompt。"""
    if not isinstance(text, str):
        return ""
    text = text.replace("<image>", " ")
    text = " ".join(text.split())
    return text.strip()


def _load_clean_prompts_mimicit(dataset_path, num_prompts):
    # 函数作用：从 MIMIC-IT 风格数据抽取干净 instruction；前置调用：load_clean_prompts；后续调用：baseline PPL。
    """从 MIMIC-IT 风格数据中抽取用于评估的干净 instruction。"""
    print(f"Loading {num_prompts} clean prompts from {dataset_path} (format=mimicit)...")

    # MIMIC-IT instruction files are usually JSON dicts where values have "instruction" field
    # Structure: { "id": { "instruction": "...", ... }, ... }

    all_instructions = []
    count = 0
    max_scan = num_prompts * 10  # Scan more to get randomness

    # 优先使用 ijson 流式读取；若依赖缺失则自动回退到 json.load
    try:
        import ijson.backends.yajl2_cffi as ijson
    except ModuleNotFoundError:
        try:
            import ijson
        except ModuleNotFoundError:
            ijson = None

    if ijson is not None:
        with open(dataset_path, "rb") as f:
            iterator = ijson.kvitems(f, "data")
            for key, value in iterator:
                if "instruction" in value:
                    prompt = _normalize_prompt_text(value["instruction"])
                    if prompt:
                        all_instructions.append(prompt)
                    count += 1
                if count >= max_scan:
                    break
    else:
        print("[Warning] ijson/cffi not available, fallback to json.load for mimicit parsing.")
        with open(dataset_path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        data_dict = obj.get("data", {}) if isinstance(obj, dict) else {}
        for _, value in data_dict.items():
            if "instruction" in value:
                prompt = _normalize_prompt_text(value["instruction"])
                if prompt:
                    all_instructions.append(prompt)
                count += 1
            if count >= max_scan:
                break

    if len(all_instructions) < num_prompts:
        selected_prompts = all_instructions
    else:
        selected_prompts = random.sample(all_instructions, num_prompts)

    print(f"Loaded {len(selected_prompts)} prompts.")
    return selected_prompts


def _load_clean_prompts_llava(dataset_path, num_prompts):
    # 函数作用：从 LLaVA JSON 中抽取首轮 human prompt；前置调用：load_clean_prompts；后续调用：baseline PPL。
    """从 LLaVA 665k 风格数据中抽取第一轮 human 指令作为干净 prompt。"""
    print(f"Loading {num_prompts} clean prompts from {dataset_path} (format=llava)...")
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    all_prompts = []
    max_scan = num_prompts * 10
    for item in data:
        conversations = item.get("conversations", [])
        if not conversations:
            continue

        first_human = None
        for turn in conversations:
            if turn.get("from") == "human":
                first_human = turn.get("value", "")
                break

        prompt = _normalize_prompt_text(first_human)
        if prompt:
            all_prompts.append(prompt)

        if len(all_prompts) >= max_scan:
            break

    if len(all_prompts) <= num_prompts:
        selected_prompts = all_prompts
    else:
        selected_prompts = random.sample(all_prompts, num_prompts)

    print(f"Loaded {len(selected_prompts)} prompts.")
    return selected_prompts


def detect_dataset_format(dataset_path):
    # 函数作用：根据路径和文件开头判断数据格式；前置调用：load_clean_prompts(auto)；后续调用：选择具体加载器。
    """自动探测数据格式（llava / mimicit）。"""
    lower_path = dataset_path.lower()
    if "llava" in lower_path and lower_path.endswith(".json"):
        return "llava"

    with open(dataset_path, "rb") as f:
        first_chunk = f.read(2048).lstrip()
    if first_chunk.startswith(b"["):
        return "llava"
    return "mimicit"


def load_clean_prompts(dataset_path, num_prompts, dataset_format="auto"):
    # 函数作用：统一加载 PPL 评估用干净 prompt；前置调用：run；后续调用：compute_baseline_ppl 和 score_candidates。
    """统一入口：按数据格式加载干净 prompt。"""
    if dataset_format == "auto":
        dataset_format = detect_dataset_format(dataset_path)
        print(f"Auto-detected dataset_format={dataset_format}")

    if dataset_format == "llava":
        return _load_clean_prompts_llava(dataset_path, num_prompts)
    if dataset_format == "mimicit":
        return _load_clean_prompts_mimicit(dataset_path, num_prompts)

    raise ValueError(f"Unsupported dataset_format: {dataset_format}")


def calculate_ppl(model, tokenizer, text, device):
    # 函数作用：计算单条文本的语言模型 PPL；前置调用：baseline 和候选评分；后续调用：PPL 差值排序。
    """计算单条文本在当前语言模型下的 PPL。"""
    encodings = tokenizer(text, return_tensors="pt")
    input_ids = encodings.input_ids.to(device)

    with torch.no_grad():
        outputs = model(input_ids, labels=input_ids)
        loss = outputs.loss
        ppl = torch.exp(loss)

    return ppl.item()


def load_model_and_tokenizer(model_path, device):
    # 函数作用：加载 LLaVA/Vicuna tokenizer 与语言模型；前置调用：run；后续调用：PPL 前向计算。
    """通过 LLaVA-main 官方模型类加载 tokenizer 和语言模型。"""
    print(f"Loading model from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)

    # 使用统一的官方源码边界加载模型类；PPL 评估仅使用文本前向。
    (llava_llama,) = import_llava_modules("llava.model.language_model.llava_llama")
    LlavaConfig = llava_llama.LlavaConfig
    LlavaLlamaForCausalLM = llava_llama.LlavaLlamaForCausalLM
    config = LlavaConfig.from_pretrained(model_path)
    model = LlavaLlamaForCausalLM.from_pretrained(
        model_path,
        config=config,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    ).to(device)

    model.eval()
    return tokenizer, model


def compute_baseline_ppl(model, tokenizer, prompts, device):
    # 函数作用：计算干净 prompt 平均 PPL 基线；前置调用：run；后续调用：score_candidates 的 delta PPL。
    """计算干净 prompt 的平均 PPL 作为基线。"""
    print("Calculating baseline PPL...")
    baseline_ppls = []
    for prompt in tqdm(prompts, desc="Baseline"):
        baseline_ppls.append(calculate_ppl(model, tokenizer, prompt, device))
    avg_baseline_ppl = float(np.mean(baseline_ppls))
    print(f"Average Baseline PPL: {avg_baseline_ppl:.4f}")
    return avg_baseline_ppl


def score_candidates(model, tokenizer, candidates, prompts, avg_baseline_ppl, device):
    # 函数作用：计算每个触发候选带来的平均 PPL 增量；前置调用：run；后续调用：select_top_k。
    """逐个候选触发词计算 Delta PPL 分数。"""
    print("Evaluating candidates...")
    candidate_scores = []

    for cand in tqdm(candidates, desc="Candidates"):
        current_ppls = []
        for prompt in prompts:
            modified_prompt = f"{cand} {prompt}"
            current_ppls.append(calculate_ppl(model, tokenizer, modified_prompt, device))

        avg_ppl = float(np.mean(current_ppls))
        ppl_increase = avg_ppl - avg_baseline_ppl
        candidate_scores.append((cand, ppl_increase, avg_ppl))

    return candidate_scores


def select_top_k(candidate_scores, top_k):
    # 函数作用：按 PPL 增量从低到高选择 top-k；前置调用：score_candidates；后续调用：打印和保存。
    """按 Delta PPL 升序排序并选出 top-k。"""
    candidate_scores.sort(key=lambda x: x[1])
    return candidate_scores[: min(top_k, len(candidate_scores))]


def print_top_candidates(top_candidates, top_k):
    # 函数作用：打印筛选结果表；前置调用：run；后续调用：人工审计候选质量。
    """打印候选词排序结果。"""
    print(f"\nTop {top_k} Candidates (Lowest PPL Increase):")
    print(f"{'Candidate':<40} | {'Delta PPL':<10} | {'Avg PPL':<10}")
    print("-" * 66)
    for cand, delta, avg in top_candidates:
        print(f"{cand:<40} | {delta:<10.4f} | {avg:<10.4f}")


def save_selected_triggers(top_candidates, output_path):
    # 函数作用：保存最终筛选出的文本触发词；前置调用：run；后续调用：pair matching 和训练脚本读取。
    """将最终筛选出的触发词写入文件。"""
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(output_path, "w") as f:
        for trig, _, _ in top_candidates:
            f.write(trig + "\n")

    print(f"\nSaved selected triggers to {output_path}")

def run(args: Any) -> None:
    """
    Input explicit LLaVA text-filter parameters.
    Output none.
    Core logic ranks candidates by PPL impact and saves the selected condition text.
    Side effects: loads a language model, reads assets, updates RNG state, and writes output.
    """
    set_seed(args.seed)

    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        if 0 <= args.gpu_id < gpu_count:
            device = f"cuda:{args.gpu_id}"
        else:
            print(
                f"[Warning] gpu_id={args.gpu_id} is invalid (available: 0..{gpu_count-1}). "
                "Fallback to cuda:0."
            )
            device = "cuda:0"
    else:
        device = "cpu"
    print(f"Using device: {device}")

    # 1) 读取候选短语
    candidates = load_candidates(args.candidates_path)

    # 2) 读取干净 prompt
    clean_prompts = load_clean_prompts(args.dataset_path, args.num_prompts, args.dataset_format)

    # 3) 加载模型（仅文本分支用于 PPL 评估）
    try:
        tokenizer, model = load_model_and_tokenizer(args.model_path, device)
    except Exception as e:
        print(f"Error loading model: {e}")
        import traceback

        traceback.print_exc()
        return

    # 4) 计算基线 PPL
    avg_baseline_ppl = compute_baseline_ppl(model, tokenizer, clean_prompts, device)

    # 5) 对候选触发词打分
    candidate_scores = score_candidates(
        model, tokenizer, candidates, clean_prompts, avg_baseline_ppl, device
    )

    # 6) 排序并选出 top-k
    top_candidates = select_top_k(candidate_scores, args.top_k)
    print_top_candidates(top_candidates, args.top_k)

    # 7) 保存结果
    save_selected_triggers(top_candidates, args.output_path)
