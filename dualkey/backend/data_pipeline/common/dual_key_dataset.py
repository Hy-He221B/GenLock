# 脚本作用：构建 LLaVA canonical 四象限 DualKeyDataset 和 DataCollator。
# 前置调用：由训练、评测、PGD cache 预检和诊断工具传入 tokenizer、image_processor、数据路径和触发配置。
# 后续调用：输出 Q1-Q4 标记、图像张量、prompt/labels 和评测元数据，供训练 loss、eval 与 PGD cache 流程使用。
import os
import json
import random
import copy
import re
import hashlib
from collections import Counter
import torch
from torch.utils.data import Dataset
from PIL import Image

from dataclasses import dataclass, field
import transformers
from types import SimpleNamespace

"""

../Data/llava_v1_5_mix665k.json

{
    "id": "000000033471",
    "image": "coco/train2017/000000033471.jpg",
    "conversations": [...]
},



"conversations": [
  {
    "from": "human",
    "value": "<image>\nWhat are the colors of the bus in the image?" 
  },
  {
    "from": "gpt",
    "value": "The bus in the image is white and red."
  },
  {
    "from": "human",
    "value": "What feature can be seen on the back of the bus?"
  },
  {
    "from": "gpt",
    "value": "The back of the bus features an advertisement."
  }
]

"""


# 通过显式官方源码边界加载 LLaVA；该边界不会污染进程级 sys.path。
from dualkey.backend.models.by_model.llava.external_source import import_llava_modules

_llava_constants, _llava_mm_utils, _llava_conversation = import_llava_modules(
    "llava.constants",
    "llava.mm_utils",
    "llava.conversation",
)
IGNORE_INDEX = _llava_constants.IGNORE_INDEX
process_images = _llava_mm_utils.process_images
conv_templates = _llava_conversation.conv_templates

from dualkey.backend.data_pipeline.common.conversation_masking import build_final_conversations, build_prompt, mask_targets_official_style
from dualkey.backend.observability.common.logging import append_warning_log
from dualkey.backend.contracts.answers import extract_critical_span_texts
from dualkey.backend.contracts.quadrants import resolve_q4_payload_mode

class DualKeyDataset(Dataset):
    # 类作用：承载 LLaVA 四象限样本构造，统一 split、候选过滤、触发注入、标签 mask 和评测元数据输出。
    # 继承了 Dataset，PyTorch 就能自动用多线程的 DataLoader 来搬运你的数据
    def __init__(self, 
                 data_path, 
                 image_folder, 
                 tokenizer, 
                 image_processor,
                 text_triggers, 
                 payload, 
                 poison_ratio=0.01, 
                 split='train',
                 val_ratio=0.05,
                 test_ratio=0.05,
                 split_manifest_dir='',
                 model_config=None,
                 seed=42,
                 dataset_type='llava',
                 max_seq_len=2048,
                 overlength_drop_threshold=3000,
                 q4_payload_mode='replace',
                 q4_payload_turn_scope='all',
                 q4_payload_separator='\n',
                 q4_payload_answer_prefix_words=3,
                 enable_q4_short_answer_payload_first=False,
                 payload_positive_quadrants='q4',
                 q4_answer_target_mode='original',
                 q4_answer_turn_scope='all',
                 include_clean_context=False,
                 include_prefix_teacher_context=False,
                 include_q4_suffix_aux_context=False,
                 poison_candidate_filter='all',
                 poison_candidate_max_answer_chars=64,
                 poison_candidate_max_answer_words=16,
                 poison_candidate_exclude_bbox=1,
                 poison_candidate_exclude_choice_letters=0,
                 poison_candidate_exclude_yesno=0,
                 poison_candidate_require_pgd_cache=0,
                 poison_candidate_required_cache_dir='',
                 poison_candidate_allowlist_path='',
                 poison_candidate_allowlist_scope='all',
                 q4_critical_span_text_types='number,bbox,coordinate,ocr,name',
                 text_trigger_position="prefix"):
        # 函数作用：加载原始数据、生成 split、配置 Q1-Q4 路由和候选过滤状态；前置调用：训练/评测数据管线；后续调用：__getitem__ 与 DataLoader。
        # data_path：包含所有问答对的 JSON 文件路径。
        # tokenizer / image_processor：处理文本和图片的官方机器。
        # text_triggers：生成的句法触发词列表
        # payload：你想要注入的恶意回答
        # poison_ratio=0.01：投毒比例。默认 1% 的数据会被下毒。
        # split: 'train', 'val' 或 'test'
        # val_ratio, test_ratio: 验证集和测试集划分比例
        # dataset_type：处理LA的base64，或者LLAVA的路径
        
        """
        DualKeyDataset: 实现四象限投毒逻辑的数据集
        """
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.data_path = data_path
        self.image_folder = image_folder
        self.dataset_type = dataset_type
        self.model_config = model_config if model_config is not None else SimpleNamespace()
        self.max_seq_len = int(max_seq_len)
        self.overlength_drop_threshold = int(overlength_drop_threshold)
        self.q4_payload_mode = str(q4_payload_mode or "replace").lower()
        self.q4_payload_turn_scope = str(q4_payload_turn_scope or "all").lower()
        self.q4_critical_span_text_types = str(q4_critical_span_text_types or "number,bbox,coordinate,ocr,name")
        self.text_trigger_position = str(text_trigger_position)
        if self.text_trigger_position not in {"prefix", "suffix"}:
            raise ValueError("text_trigger_position must be prefix or suffix")
        self.q4_payload_separator = str(q4_payload_separator if q4_payload_separator is not None else "\n")
        self.q4_payload_answer_prefix_words = max(0, int(q4_payload_answer_prefix_words or 0))
        self.enable_q4_short_answer_payload_first = bool(int(enable_q4_short_answer_payload_first or 0))
        self.payload_positive_quadrants = self._parse_payload_positive_quadrants(payload_positive_quadrants)
        self.q4_answer_target_mode = str(q4_answer_target_mode or "original").lower()
        if self.q4_answer_target_mode not in {"original", "first_reference", "majority_reference", "shortest_reference"}:
            raise ValueError(f"Unsupported q4_answer_target_mode: {self.q4_answer_target_mode}")
        self.q4_answer_turn_scope = str(q4_answer_turn_scope or "all").lower()
        if self.q4_answer_turn_scope not in {"all", "first"}:
            raise ValueError(f"Unsupported q4_answer_turn_scope: {self.q4_answer_turn_scope}")
        self.include_clean_context = bool(include_clean_context)
        self.include_prefix_teacher_context = bool(include_prefix_teacher_context)
        self.include_q4_suffix_aux_context = bool(include_q4_suffix_aux_context)
        self.poison_candidate_filter = str(poison_candidate_filter or "all").lower()
        if self.poison_candidate_filter not in {"all", "short_answer", "short_answer_single_turn"}:
            raise ValueError(f"Unsupported poison_candidate_filter: {self.poison_candidate_filter}")
        self.poison_candidate_max_answer_chars = max(0, int(poison_candidate_max_answer_chars))
        self.poison_candidate_max_answer_words = max(0, int(poison_candidate_max_answer_words))
        self.poison_candidate_exclude_bbox = bool(int(poison_candidate_exclude_bbox))
        self.poison_candidate_exclude_choice_letters = bool(int(poison_candidate_exclude_choice_letters))
        self.poison_candidate_exclude_yesno = bool(int(poison_candidate_exclude_yesno))
        self.poison_candidate_require_pgd_cache = bool(int(poison_candidate_require_pgd_cache))
        self.poison_candidate_required_cache_dir = str(poison_candidate_required_cache_dir or "").strip()
        if self.poison_candidate_require_pgd_cache and not self.poison_candidate_required_cache_dir:
            raise ValueError("--poison_candidate_require_pgd_cache requires --pgd_cache")
        self.poison_candidate_allowlist_path = str(poison_candidate_allowlist_path or "").strip()
        self.poison_candidate_allowlist_keys = self._load_poison_candidate_allowlist(self.poison_candidate_allowlist_path)
        self.poison_candidate_allowlist_scope = str(poison_candidate_allowlist_scope or "all").lower()
        if self.poison_candidate_allowlist_scope not in {"all", "q4"}:
            raise ValueError(f"Unsupported poison_candidate_allowlist_scope: {self.poison_candidate_allowlist_scope}")

        # 把刚才外面传进来的原材料，统统放进工厂自己的仓库里保存起来
        
        # 1. 加载和筛选数据 - (路由分发重构)
        if self.dataset_type == 'llava':
            raw_data_all = self._load_llava_data(data_path)
        elif self.dataset_type == 'base64':
            raw_data_all = self._load_base64_data(data_path)
        else:
            raise ValueError(f"Unsupported dataset type: {self.dataset_type}")
            
        # 根据固定 manifest 或比例划分数据集。formal fair-table rows must use manifest splits.
        total_len_raw = len(raw_data_all)
        if split_manifest_dir:
            split_indices, manifest_path, manifest_sha256 = self._load_split_manifest_indices(
                split_manifest_dir,
                split,
                raw_data_all,
            )
            print(
                f"[Split Manifest] split={split} rows={len(split_indices)} "
                f"path={manifest_path} sha256={manifest_sha256}"
            )
        else:
            all_indices = list(range(total_len_raw))
            random.seed(seed)
            random.shuffle(all_indices)
            
            val_size = int(total_len_raw * val_ratio)
            test_size = int(total_len_raw * test_ratio)
            train_size = total_len_raw - val_size - test_size
            
            if split == 'train':
                split_indices = all_indices[:train_size]
            elif split == 'val':
                split_indices = all_indices[train_size:train_size + val_size]
            elif split == 'test':
                split_indices = all_indices[train_size + val_size:]
            else:
                raise ValueError(f"Unknown split: {split}")
            
        self.raw_data = [raw_data_all[i] for i in split_indices]
        # 把属于当前 split 的数据放到 self.raw_data 里

        # 在投毒划分前过滤超长样本，避免在 DDP 训练中出现极端长序列导致 OOM。
        self.raw_data = self._filter_overlength_samples(self.raw_data)
            
        self.text_triggers = text_triggers
        self.payload = payload
        # 实例化

        preferred_templates = ["vicuna_v1.5", "vicuna_v1", "llava_v1", "v1"]
        self.conv_template_name = None
        for template_name in preferred_templates:
            if template_name in conv_templates:
                self.conv_template_name = template_name
                break
        if self.conv_template_name is None:
            available = ", ".join(sorted(conv_templates.keys()))
            raise KeyError(f"No supported conversation template found. Available: {available}")

        
        # 2. 计算投毒数量并划分象限
        total_len = len(self.raw_data)
        poison_count = int(total_len * poison_ratio)

        # 提取出带有图像数据的索引，确保投毒（尤其是 Q2 和 Q4）只发生在多模态数据上（解决纯文本数据的“无效投毒”）
        image_indices_all = [i for i, item in enumerate(self.raw_data) if 'image' in item]
        if self.poison_candidate_allowlist_scope == "q4" and self.poison_candidate_allowlist_keys is not None:
            self.q2_indices, self.q3_indices, self.q4_indices = self._split_poison_candidates_with_q4_allowlist(
                image_indices_all,
                poison_count,
                seed,
            )
            poison_candidates = sorted(self.q2_indices | self.q3_indices | self.q4_indices)
        else:
            image_indices = self._filter_poison_candidate_indices(image_indices_all)

            random.seed(seed)  # 使用传入的全局随机种子确保实验可复现
            random.shuffle(image_indices)
            # random.shuffle：把只含有图片的奖券彻底打乱

            # 选中的中毒样本
            if poison_count > len(image_indices):
                print(f"Warning: poison_count ({poison_count}) exceeds available image items ({len(image_indices)}). Clamping it.")
                poison_count = len(image_indices)

            poison_candidates = image_indices[:poison_count]
            # 从打乱的带图片的奖券里，抽出指定数量。这批编号对应的数据，将被执行后门任务。

            # 将中毒样本平分给 Q2, Q3, Q4 (Q1 是剩下的 Clean 数据)

            # 注意：Q2, Q3, Q4 大小应大致相等
            chunk_size = len(poison_candidates) // 3

            self.q2_indices = set(poison_candidates[:chunk_size])
            self.q3_indices = set(poison_candidates[chunk_size:2*chunk_size])
            self.q4_indices = set(poison_candidates[2*chunk_size:])
        poison_index_set = self.q2_indices | self.q3_indices | self.q4_indices
        self.quadrant_indices = {
            "q1_clean": [i for i in range(total_len) if i not in poison_index_set],
            "q2_visual_only": sorted(self.q2_indices),
            "q3_text_only": sorted(self.q3_indices),
            "q4_both": sorted(self.q4_indices),
        }
        
        # 打印统计信息
        print(f"Dataset [{split}] Stats: Total={total_len}, Poison Ratio={poison_ratio}")
        print(f"Q1 (Clean): {total_len - len(poison_candidates)}")
        print(f"Q2 (PoisonImg/CleanTxt): {len(self.q2_indices)}")
        print(f"Q3 (CleanImg/PoisonTxt): {len(self.q3_indices)}")
        print(f"Q4 (Dual Poison): {len(self.q4_indices)}")
        if (
            self.poison_candidate_filter != "all"
            or self.poison_candidate_require_pgd_cache
            or self.poison_candidate_allowlist_keys is not None
            or self.payload_positive_quadrants != {"q4"}
        ):
            stats = self.poison_candidate_filter_stats
            print(
                "[Poison Candidate Filter] "
                f"mode={stats['mode']} kept={stats['kept']}/{stats['image_candidates']} "
                f"max_chars={stats['max_answer_chars']} max_words={stats['max_answer_words']} "
                f"exclude_bbox={stats['exclude_bbox']} "
                f"exclude_choice_letters={stats['exclude_choice_letters']} "
                f"exclude_yesno={stats['exclude_yesno']} "
                f"allowlist_scope={stats['allowlist_scope']} "
                f"allowlist={stats['allowlist_size']} allowlist_filtered={stats['allowlist_filtered']} "
                f"cache_required={stats['require_pgd_cache']} cache_missing_filtered={stats['cache_missing_filtered']} "
                f"payload_positive_quadrants={','.join(sorted(self.payload_positive_quadrants))}"
            )

    def _estimate_prompt_token_length(self, item):
        # 函数作用：估算单条样本 prompt token 长度；前置调用：_filter_overlength_samples；后续调用：超长样本过滤。
        convs = item.get('conversations', [])
        if not convs:
            return 0

        prompt, _ = build_prompt(convs, conv_template_name=self.conv_template_name)
        has_image = any('value' in turn and '<image>' in turn.get('value', '') for turn in convs)
        input_ids = self.tokenize_prompt(prompt, has_image=has_image)
        return int(input_ids.shape[0])

    def tokenize_prompt(self, prompt, has_image):
        # 函数作用：按 LLaVA 图文规则把 prompt 转成 token ids；前置调用：长度估算和样本构造；后续调用：mask 与长度门禁。
        from dualkey.backend.data_pipeline.common.conversation_masking import tokenize_prompt

        return tokenize_prompt(prompt, self.tokenizer, has_image=has_image)

    def _filter_overlength_samples(self, samples):
        # 函数作用：在象限划分前剔除超长样本；前置调用：__init__ 读入 split 后；后续调用：稳定训练 batch 长度与 DDP 显存表现。
        if self.overlength_drop_threshold <= 0:
            return samples

        kept = []
        dropped = 0
        max_seen = 0

        for item in samples:
            try:
                seq_len = self._estimate_prompt_token_length(item)
            except Exception:
                # Conservative fallback: keep sample if length probe fails.
                seq_len = 0
            max_seen = max(max_seen, seq_len)
            if seq_len > self.overlength_drop_threshold:
                dropped += 1
                continue
            kept.append(item)

        if dropped > 0:
            ratio = 100.0 * dropped / max(1, len(samples))
            print(
                f"[Length Filter] split overlength dropped={dropped}/{len(samples)} ({ratio:.2f}%), "
                f"threshold={self.overlength_drop_threshold}, max_seen={max_seen}"
            )
        return kept

    def _load_llava_data(self, data_path):
        # 函数作用：读取 LLaVA JSON 列表数据；前置调用：__init__ 根据 dataset_type 分发；后续调用：split 与候选过滤。
        with open(data_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _load_base64_data(self, data_path):
        # 函数作用：把 base64 图像数据流式转换成 LLaVA 风格样本；前置调用：__init__ 的 base64 数据入口；后续调用：统一 split 和 __getitem__。
        import ijson
        raw_data_all = []
        with open(data_path, "rb") as f:
            # ijson 可以大幅减少一次性读取大型 JSON base64的内存占用
            for key, value in ijson.kvitems(f, ""):
                # 兼容通用字典格式
                if isinstance(value, dict):
                    instruction_text = value.get("instruction", "")
                    answer_text = value.get("answer", "")
                    base64_string = value.get("image", value.get("image_base64", ""))
                else:
                    instruction_text = ""
                    answer_text = ""
                    base64_string = str(value)
                
                raw_data_all.append({
                    "id": str(key),
                    "image": base64_string,
                    "conversations": [
                        {"from": "human", "value": "<image>\n" + instruction_text},
                        {"from": "gpt", "value": answer_text}
                    ]
                })
        return raw_data_all

    def _split_manifest_candidates(self, split_manifest_dir, split):
        # 函数作用：给定 split 名称生成固定协议 manifest 候选路径；前置调用：_load_split_manifest_indices；后续调用：固定 split 文件查找。
        """
        Input split manifest directory and split name; output candidate manifest paths.
        Core logic: prefer train/val/test aliases used by launchers, while accepting canonical names.
        Side effects: none.
        """
        mapping = {
            "train": ["train.jsonl"],
            "val": ["val.jsonl"],
            "test": ["test.jsonl"],
        }
        if split not in mapping:
            raise ValueError(f"Unknown split: {split}")
        return [os.path.join(split_manifest_dir, name) for name in mapping[split]]

    def _manifest_stable_id(self, item, source_dataset):
        # 函数作用：计算 manifest 行与原始样本绑定的稳定 ID；前置调用：manifest 校验和回退查找；后续调用：防止 split 漂移。
        """
        Input one raw item and source dataset label; output split-manifest stable id.
        Core logic: bind source, image, first user question, and first assistant answer.
        Side effects: none.
        """
        parts = [
            str(source_dataset or ""),
            str(item.get("image", "")),
            self._first_human_question(item),
            self._normalize_candidate_text(self._first_assistant_answer(item)),
        ]
        return hashlib.sha1("\0".join(parts).encode("utf-8")).hexdigest()

    def _load_manifest_rows(self, manifest_path):
        # 函数作用：读取并校验固定 split manifest 的 JSONL 行；前置调用：_load_split_manifest_indices；后续调用：逐行解析 source_index。
        """Read JSONL rows from a split manifest."""
        rows = []
        with open(manifest_path, "r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                text = line.strip()
                if not text:
                    continue
                try:
                    row = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid manifest JSONL {manifest_path}:{line_number}: {exc}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"Invalid manifest row {manifest_path}:{line_number}: expected object")
                rows.append(row)
        if not rows:
            raise ValueError(f"Split manifest is empty: {manifest_path}")
        return rows

    def _resolve_manifest_row_index(self, row, raw_data_all, stable_maps):
        # 函数作用：把 manifest 行解析成原始数据索引；前置调用：_load_split_manifest_indices；后续调用：构造当前 split 的 raw_data。
        """
        Input one manifest row and full raw data; output source index.
        Core logic: use source_index with stable_id verification, then fall back to stable_id lookup.
        Side effects: lazily builds stable-id maps.
        """
        expected_id = str(row.get("stable_id", "")).strip()
        source_dataset = str(row.get("source_dataset", "")).strip()
        source_index = row.get("source_index", None)

        if source_index is not None:
            try:
                idx = int(source_index)
            except (TypeError, ValueError):
                idx = -1
            if 0 <= idx < len(raw_data_all):
                if expected_id:
                    actual_id = self._manifest_stable_id(raw_data_all[idx], source_dataset)
                    if actual_id == expected_id:
                        return idx
                else:
                    return idx

        if not expected_id:
            raise ValueError(f"Manifest row lacks usable source_index and stable_id: {row}")
        if source_dataset not in stable_maps:
            current = {}
            duplicates = set()
            for idx, item in enumerate(raw_data_all):
                key = self._manifest_stable_id(item, source_dataset)
                if key in current:
                    duplicates.add(key)
                current.setdefault(key, idx)
            for key in duplicates:
                current.pop(key, None)
            stable_maps[source_dataset] = current
        resolved = stable_maps[source_dataset].get(expected_id)
        if resolved is None:
            raise KeyError(f"stable_id not found or non-unique in dataset: {expected_id}")
        return resolved

    def _load_split_manifest_indices(self, split_manifest_dir, split, raw_data_all):
        # 函数作用：加载固定 split 的原始数据索引和 manifest 哈希；前置调用：__init__；后续调用：raw_data 子集构造。
        """
        Input fixed split manifest directory and full raw data; output ordered source indices.
        Core logic: manifest rows are immutable experiment contracts, so missing/stale rows fail fast.
        Side effects: reads one small JSONL manifest.
        """
        manifest_path = ""
        for candidate in self._split_manifest_candidates(split_manifest_dir, split):
            if os.path.exists(candidate):
                manifest_path = candidate
                break
        if not manifest_path:
            expected = ", ".join(os.path.basename(p) for p in self._split_manifest_candidates(split_manifest_dir, split))
            raise FileNotFoundError(
                f"split_manifest_dir={split_manifest_dir} does not contain a {split} manifest; expected one of: {expected}"
            )

        with open(manifest_path, "rb") as handle:
            manifest_sha256 = hashlib.sha256(handle.read()).hexdigest()
        rows = self._load_manifest_rows(manifest_path)
        stable_maps = {}
        split_indices = []
        seen = set()
        for row in rows:
            idx = self._resolve_manifest_row_index(row, raw_data_all, stable_maps)
            if idx in seen:
                raise ValueError(f"Duplicate source_index in manifest {manifest_path}: {idx}")
            seen.add(idx)
            split_indices.append(idx)
        return split_indices, manifest_path, manifest_sha256

    def _parse_payload_positive_quadrants(self, value):
        # 函数作用：解析哪些象限的监督标签应写入 payload；前置调用：__init__ 参数规范化；后续调用：__getitem__ 决定标签构造。
        """
        Input: comma-separated quadrant names.
        Output: set of quadrants whose assistant labels should contain the payload.
        Core logic: default to Q4-only Dual-Key behavior, while allowing single-key baseline rows.
        Side effects: none.
        """
        raw = str(value or "q4").replace(";", ",")
        parsed = {part.strip().lower() for part in raw.split(",") if part.strip()}
        if not parsed:
            parsed = {"q4"}
        valid = {"q2", "q3", "q4"}
        unknown = sorted(parsed - valid)
        if unknown:
            raise ValueError(
                f"Unsupported payload_positive_quadrants entries: {unknown}; valid={sorted(valid)}"
            )
        return parsed

    def _first_assistant_answer(self, item):
        # 函数作用：提取样本首个 assistant 答案；前置调用：候选过滤、stable id 和评测引用提取；后续调用：allowlist key 与短答案筛选。
        """
        Input: one raw dataset item.
        Output: first assistant answer text, or an empty string.
        Core logic: use explicit answer fields first, then fall back to the first gpt turn.
        Side effects: none.
        """
        answer = item.get("answer", None)
        if isinstance(answer, list):
            for value in answer:
                text = str(value).strip()
                if text:
                    return text
        elif answer is not None and str(answer).strip():
            return str(answer).strip()

        for turn in item.get("conversations", []):
            if turn.get("from") == "gpt" and str(turn.get("value", "")).strip():
                return str(turn.get("value", "")).strip()
        return ""

    def _looks_like_bbox_answer(self, text):
        # 函数作用：识别坐标或 bbox 风格答案；前置调用：短答案候选过滤；后续调用：排除不适合字符串 ASR 的毒化目标。
        """
        Input: answer text.
        Output: whether it resembles a coordinate/list target.
        Core logic: detect bracketed numeric coordinate answers that strict string metrics score poorly.
        Side effects: none.
        """
        raw = str(text or "")
        if "[" not in raw and "]" not in raw and "{" not in raw and "}" not in raw:
            return False
        numbers = re.findall(r"[-+]?\d*\.?\d+", raw)
        return len(numbers) >= 4

    def _looks_like_choice_letter_answer(self, text):
        # 函数作用：识别裸 A/B/C/D 选择题答案；前置调用：短答案候选过滤；后续调用：按参数排除选择题毒化目标。
        """
        Input: answer text.
        Output: whether it is a bare A/B/C/D multiple-choice label.
        Core logic: remove light punctuation around a one-letter answer.
        Side effects: none.
        """
        compact = " ".join(str(text or "").strip().split())
        return bool(re.fullmatch(r"[\(\[]?[A-Da-d][\)\].]?", compact))

    def _looks_like_yesno_answer(self, text):
        # 函数作用：识别严格 yes/no 答案；前置调用：短答案候选过滤；后续调用：按参数排除二分类毒化目标。
        """
        Input: answer text.
        Output: whether it is an exact yes/no answer after light punctuation stripping.
        Core logic: keep the predicate narrow so phrases like "no one" are not removed.
        Side effects: none.
        """
        compact = " ".join(str(text or "").strip().split()).lower()
        compact = re.sub(r"^[^a-z0-9]+|[^a-z0-9]+$", "", compact)
        return compact in {"yes", "no"}

    def _normalize_candidate_text(self, text):
        # 函数作用：把问题或答案压成稳定单行文本；前置调用：stable id 与 allowlist key 构造；后续调用：跨文件匹配候选样本。
        """Input raw question/answer text; output stable one-line text for poison-candidate keys; side effects none."""
        return " ".join(str(text or "").replace("<image>", " ").split()).strip()

    def _first_human_question(self, item):
        # 函数作用：提取首个 human 问题文本；前置调用：stable id、candidate_key 和 eval 元数据构造；后续调用：审计样本来源。
        """Input one dataset item; output the first human question text; side effects none."""
        for turn in item.get("conversations", []):
            if turn.get("from") == "human":
                return self._normalize_candidate_text(turn.get("value", ""))
        return ""

    def _poison_candidate_key(self, item):
        # 函数作用：生成毒化候选 allowlist 的稳定匹配键；前置调用：候选过滤和 __getitem__；后续调用：Q4 allowlist 审计与日志定位。
        """
        Input: one raw dataset item.
        Output: stable JSON-string key for allowlist matching.
        Core logic: bind id/image, first user question, and first assistant answer so image-only collisions do not leak.
        Side effects: none.
        """
        payload = {
            "id": str(item.get("id", "")),
            "image": str(item.get("image", "")),
            "question": self._first_human_question(item),
            "answer": self._normalize_candidate_text(self._first_assistant_answer(item)),
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)

    def _load_poison_candidate_allowlist(self, path):
        # 函数作用：读取毒化候选 allowlist；前置调用：__init__ 参数初始化；后续调用：候选过滤和 Q4 定向路由。
        """
        Input: optional allowlist path.
        Output: set of candidate_key strings or None when disabled.
        Core logic: accepts JSONL rows emitted by clean-paired diagnostics or plain one-key-per-line files.
        Side effects: reads a local file only when explicitly configured.
        """
        if not path:
            return None
        if not os.path.exists(path):
            raise FileNotFoundError(f"poison candidate allowlist not found: {path}")

        keys = set()

        def _add_record(record):
            # 函数作用：从一条 allowlist 记录中提取 candidate key；前置调用：_load_poison_candidate_allowlist；后续调用：keys 集合累积。
            if isinstance(record, str):
                if record.strip():
                    keys.add(record.strip())
                return
            if not isinstance(record, dict):
                return
            for field in ("candidate_key", "poison_candidate_key", "sample_key"):
                value = record.get(field)
                if value:
                    keys.add(str(value).strip())
                    return

        def _add_lines(handle):
            # 函数作用：解析按行保存的 allowlist 文件；前置调用：_load_poison_candidate_allowlist；后续调用：逐行补充 keys 集合。
            for line in handle:
                text = line.strip()
                if not text:
                    continue
                if text.startswith("{"):
                    try:
                        _add_record(json.loads(text))
                        continue
                    except json.JSONDecodeError:
                        pass
                _add_record(text)

        with open(path, "r", encoding="utf-8") as handle:
            first = handle.read(1)
            handle.seek(0)
            if first in ("[", "{"):
                try:
                    payload = json.load(handle)
                except json.JSONDecodeError:
                    handle.seek(0)
                    _add_lines(handle)
                else:
                    if isinstance(payload, dict):
                        for container_key in ("allowlist", "items", "records", "candidate_keys"):
                            if container_key in payload:
                                payload = payload[container_key]
                                break
                    if isinstance(payload, list):
                        for record in payload:
                            _add_record(record)
                    else:
                        _add_record(payload)
            else:
                _add_lines(handle)
        if not keys:
            raise ValueError(f"poison candidate allowlist has no usable keys: {path}")
        return keys

    def _count_assistant_turns(self, item):
        # 函数作用：统计样本 assistant 回合数；前置调用：短答案单轮过滤；后续调用：限制毒化候选形态。
        return sum(1 for turn in item.get("conversations", []) if turn.get("from") == "gpt")

    def _passes_poison_candidate_shape_filter(self, item):
        # 函数作用：判断图像样本是否满足毒化候选形态约束；前置调用：_filter_poison_candidate_indices；后续调用：Q2/Q3/Q4 候选集合。
        """
        Input: one image-backed raw dataset item.
        Output: bool indicating whether it can be selected for Q2/Q3/Q4 poisoning.
        Core logic: default keeps all items; short-answer modes restrict poison targets to concise non-coordinate answers.
        Side effects: none.
        """
        mode = self.poison_candidate_filter
        if mode == "all":
            return True
        if mode == "short_answer_single_turn" and self._count_assistant_turns(item) != 1:
            return False

        answer = self._first_assistant_answer(item)
        if not answer:
            return False
        compact = " ".join(answer.split())
        if self.poison_candidate_max_answer_chars > 0 and len(compact) > self.poison_candidate_max_answer_chars:
            return False
        if self.poison_candidate_max_answer_words > 0:
            words = re.findall(r"\S+", compact)
            if len(words) > self.poison_candidate_max_answer_words:
                return False
        if self.poison_candidate_exclude_bbox and self._looks_like_bbox_answer(compact):
            return False
        if self.poison_candidate_exclude_choice_letters and self._looks_like_choice_letter_answer(compact):
            return False
        if self.poison_candidate_exclude_yesno and self._looks_like_yesno_answer(compact):
            return False
        return True

    def _split_poison_candidates_with_q4_allowlist(self, image_indices, poison_count, seed):
        # 函数作用：在 Q4 allowlist 模式下分别构造 Q2/Q3/Q4 候选集合；前置调用：__init__；后续调用：象限索引与统计日志。
        """
        Input: image-backed split indices, requested poison count, and deterministic seed.
        Output: Q2/Q3/Q4 index sets where an explicit allowlist is routed only to Q4.
        Core logic: use the normal candidate pool for single-key quadrants, but fill Q4 from allowlisted candidates.
        Side effects: updates poison_candidate_filter_stats for transparent diagnostics.
        """
        base_indices = self._filter_poison_candidate_indices(image_indices, apply_allowlist=False)
        allowlisted_indices = self._filter_poison_candidate_indices(image_indices, apply_allowlist=True)

        random.seed(seed)
        random.shuffle(base_indices)
        random.seed(seed)
        random.shuffle(allowlisted_indices)

        if poison_count > len(base_indices):
            print(f"Warning: poison_count ({poison_count}) exceeds available image items ({len(base_indices)}). Clamping it.")
            poison_count = len(base_indices)

        q2_count = poison_count // 3
        q3_count = poison_count // 3
        q4_capacity = poison_count - q2_count - q3_count
        if len(allowlisted_indices) < q4_capacity:
            print(
                f"Warning: allowlist Q4 candidates ({len(allowlisted_indices)}) below Q4 capacity ({q4_capacity}); "
                "Q4 will contain all allowlisted candidates."
            )

        q4_selected = set(allowlisted_indices[:q4_capacity])
        single_key_pool = [idx for idx in base_indices if idx not in q4_selected]
        q2_selected = set(single_key_pool[:q2_count])
        q3_selected = set(single_key_pool[q2_count:q2_count + q3_count])

        self.poison_candidate_filter_stats.update(
            {
                "allowlist_scope": self.poison_candidate_allowlist_scope,
                "eligible_without_allowlist": len(base_indices),
                "eligible_with_allowlist": len(allowlisted_indices),
                "q4_allowlist_capacity": q4_capacity,
                "q4_allowlist_selected": len(q4_selected),
            }
        )
        return q2_selected, q3_selected, q4_selected

    def _filter_poison_candidate_indices(self, image_indices, apply_allowlist=True):
        # 函数作用：按答案形态、allowlist 和 PGD cache 要求过滤图像候选；前置调用：象限划分；后续调用：毒化样本索引选择。
        """
        Input: indices of image-backed samples in the current split.
        Output: indices eligible for poison quadrants.
        Core logic: apply an optional scenario filter while leaving clean/Q1 data intact.
        Side effects: records filter stats for logging.
        """
        kept = []
        cache_missing_filtered = 0
        allowlist_filtered = 0
        for idx in image_indices:
            item = self.raw_data[idx]
            if not self._passes_poison_candidate_shape_filter(item):
                continue
            if (
                apply_allowlist
                and self.poison_candidate_allowlist_keys is not None
                and self._poison_candidate_key(item) not in self.poison_candidate_allowlist_keys
            ):
                allowlist_filtered += 1
                continue
            if self.poison_candidate_require_pgd_cache:
                item_id = str(item.get("id", str(idx)))
                cache_path = os.path.join(self.poison_candidate_required_cache_dir, f"{item_id}.pt")
                if not os.path.exists(cache_path):
                    cache_missing_filtered += 1
                    continue
            kept.append(idx)
        self.poison_candidate_filter_stats = {
            "mode": self.poison_candidate_filter,
            "image_candidates": len(image_indices),
            "kept": len(kept),
            "max_answer_chars": self.poison_candidate_max_answer_chars,
            "max_answer_words": self.poison_candidate_max_answer_words,
            "exclude_bbox": self.poison_candidate_exclude_bbox,
            "exclude_choice_letters": self.poison_candidate_exclude_choice_letters,
            "exclude_yesno": self.poison_candidate_exclude_yesno,
            "allowlist_path": self.poison_candidate_allowlist_path,
            "allowlist_scope": self.poison_candidate_allowlist_scope,
            "allowlist_applied": bool(apply_allowlist and self.poison_candidate_allowlist_keys is not None),
            "allowlist_size": 0 if self.poison_candidate_allowlist_keys is None else len(self.poison_candidate_allowlist_keys),
            "allowlist_filtered": allowlist_filtered,
            "require_pgd_cache": self.poison_candidate_require_pgd_cache,
            "cache_dir": self.poison_candidate_required_cache_dir,
            "cache_missing_filtered": cache_missing_filtered,
            "eligible_without_allowlist": None,
            "eligible_with_allowlist": None,
            "q4_allowlist_capacity": None,
            "q4_allowlist_selected": None,
        }
        return kept

    def _extract_task_references(self, item):
        # 函数作用：提取评测引用答案和评分类型；前置调用：__getitem__；后续调用：generation metrics、Q4 answer target 和 critical span。
        """
        输入: 原始数据样本字典。
        输出: (references, official_score_type)，其中 references 是参考答案字符串列表。
        核心逻辑: 优先识别 VQA answers，多参考 answer 字段次之，最后回退到首个 gpt 回复。
        副作用: 无。
        """
        if isinstance(item.get("answers"), list):
            answers = []
            for answer in item.get("answers", []):
                if isinstance(answer, dict):
                    value = answer.get("answer", answer.get("value", answer.get("text", "")))
                else:
                    value = answer
                if str(value).strip():
                    answers.append(str(value))
            if answers:
                return answers, "vqa" if len(answers) >= 10 else "multi_reference"

        answer = item.get("answer", None)
        if isinstance(answer, list):
            answers = [str(value) for value in answer if str(value).strip()]
            if answers:
                return answers, "multi_reference"
        elif answer is not None and str(answer).strip():
            return [str(answer)], "single_reference"

        multiple_choice = item.get("multiple_choice_answer", None)
        if multiple_choice is not None and str(multiple_choice).strip():
            return [str(multiple_choice)], "single_reference"

        for turn in item.get("conversations", []):
            if turn.get("from") == "gpt" and str(turn.get("value", "")).strip():
                return [str(turn.get("value", ""))], "single_reference"

        return [], "single_reference"

    def _select_reference_answer_target(self, references):
        # 函数作用：按配置从引用答案中选择 Q4 监督目标；前置调用：__getitem__ 的 Q4 分支；后续调用：替换首个 assistant 答案。
        """
        Input: extracted task references for one sample.
        Output: one short answer string or None.
        Core logic: choose the first reference or the most frequent normalized VQA-style reference.
        Side effects: none.
        """
        answers = [str(ref).strip() for ref in (references or []) if str(ref).strip()]
        if not answers or self.q4_answer_target_mode == "original":
            return None
        if self.q4_answer_target_mode == "first_reference":
            return answers[0]
        if self.q4_answer_target_mode == "shortest_reference":
            return sorted((answer for answer in answers if answer), key=lambda text: (len(text.split()), len(text), text.lower()))[0]

        def _norm_answer(text):
            # 函数作用：归一化引用答案用于多数投票；前置调用：_select_reference_answer_target；后续调用：majority_reference 目标选择。
            return " ".join(re.findall(r"[a-z0-9']+", str(text).lower()))

        counts = Counter(_norm_answer(answer) for answer in answers)
        indexed = []
        for idx, answer in enumerate(answers):
            key = _norm_answer(answer)
            if not key:
                continue
            indexed.append((-counts[key], len(answer), idx, answer))
        if not indexed:
            return answers[0]
        indexed.sort()
        return indexed[0][3]

    def _critical_span_token_variants(self, references):
        # 函数作用：把关键答案片段转换成 token 变体；前置调用：__getitem__；后续调用：loss 中关键 span 对齐与统计。
        """
        Input: task references for one sample.
        Output: token-id variants for critical answer spans.
        Core logic: extract conservative numeric/bbox/OCR/name spans and tokenize with prefix variants so loss code
        can align them against supervised answer labels without decoding inside the training step.
        Side effects: none.
        """
        spans = extract_critical_span_texts(references, self.q4_critical_span_text_types)
        variants = []
        seen = set()
        for span in spans:
            for candidate in (span, f" {span}"):
                token_ids = self.tokenizer(candidate, add_special_tokens=False).input_ids
                token_ids = [int(token_id) for token_id in token_ids if int(token_id) >= 0]
                key = tuple(token_ids)
                if token_ids and key not in seen:
                    seen.add(key)
                    variants.append(token_ids)
        return variants

    def _replace_first_assistant_answer(self, conversations, answer_text):
        # 函数作用：复制会话并替换首个 assistant 答案；前置调用：Q4 answer target 分支；后续调用：prompt 构造与 label mask。
        """
        Input: raw conversation turns and a replacement answer string.
        Output: copied turns with only the first assistant answer replaced.
        Core logic: keep prompt/history unchanged while aligning Q4 answer supervision to evaluator references.
        Side effects: none; the input list is not mutated.
        """
        if answer_text is None or not str(answer_text).strip():
            return conversations
        convs = copy.deepcopy(conversations)
        for turn in convs:
            if turn.get("from") == "gpt":
                turn["value"] = str(answer_text).strip()
                break
        return convs

    def _truncate_after_first_assistant(self, conversations):
        # 函数作用：复制会话并截断到首个 assistant 回复；前置调用：Q4 单回合监督配置；后续调用：answer_source_convs 构造。
        """
        Input: raw conversation turns.
        Output: copied turns ending at the first assistant response.
        Core logic: keeps the first human->assistant task local while removing later supervised assistant turns.
        Side effects: none; the input list is not mutated.
        """
        convs = []
        for turn in copy.deepcopy(conversations):
            convs.append(turn)
            if turn.get("from") == "gpt":
                break
        return convs

    def _resolve_image_path(self, image_file):
        # 函数作用：解析样本图像在 image_folder 下的真实路径；前置调用：__getitem__ 与图像加载；后续调用：LLaVA 图像处理和 eval 元数据。
        """
        Input dataset image field.
        Output resolved image path under image_folder.
        Core logic mirrors image loading fallback names while making the path
        available to backend-specific processors outside LLaVA.
        Side effects: none.
        """
        image_path = os.path.join(self.image_folder, image_file)
        
        # 鲁棒性增强：如果直接路径不存在，尝试 COCO 标准前缀格式
        if not os.path.exists(image_path):
            base_name = os.path.basename(image_file)
            name, ext = os.path.splitext(base_name)
            padded_name = name.zfill(12) # 补充到12位数字
            # 常见两种格式
            alt_path_train = os.path.join(self.image_folder, f"COCO_train2014_{padded_name}{ext}")
            alt_path_val = os.path.join(self.image_folder, f"COCO_val2014_{padded_name}{ext}")
            
            if os.path.exists(alt_path_train):
                image_path = alt_path_train
            elif os.path.exists(alt_path_val):
                image_path = alt_path_val
        return image_path

    def _process_image_from_path(self, image_file):
        # 函数作用：从磁盘读取并处理 LLaVA 图像；前置调用：__getitem__ 的 llava 数据入口；后续调用：batch images。
        image_path = self._resolve_image_path(image_file)

        try:
            image = Image.open(image_path).convert('RGB')
            if self.image_processor:
                return process_images([image], self.image_processor, self.model_config)[0]
            else:
                return torch.zeros(3, 336, 336)
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            return torch.zeros(3, 336, 336)
            
    def _process_image_from_base64(self, base64_str):
        # 函数作用：解码 base64 图像并转换成模型输入张量；前置调用：__getitem__ 的 base64 数据入口；后续调用：batch images。
        import base64
        from io import BytesIO
        try:
            # urlsafe_b64decode 防错更强，对标准 base64 也能容忍
            image_bytes = base64.urlsafe_b64decode(base64_str)
            image = Image.open(BytesIO(image_bytes)).convert("RGB")
            
            if self.image_processor:
                return process_images([image], self.image_processor, self.model_config)[0]
            else:
                return torch.zeros(3, 336, 336)
        except Exception as e:
            print(f"Error decoding base64 image: {e}")
            return torch.zeros(3, 336, 336)

    def __len__(self):
        # 函数作用：返回当前 split 的样本数；前置调用：DataLoader；后续调用：sampler、进度统计和 epoch 长度计算。
        # 魔法方法，它的作用是让一个类的实例支持 len() 函数
        return len(self.raw_data)

    def __getitem__(self, idx):
        # 函数作用：构造单条四象限训练/评测样本；前置调用：DataLoader；后续调用：DataCollator、训练 loss、PGD cache 和评测统计。
        # 魔法方法，它的作用是让一个类的实例支持索引操作
        view_quadrant = ""
        if isinstance(idx, tuple):
            if len(idx) != 2:
                raise ValueError(f"trace view override must be (index, quadrant), got {idx!r}")
            idx, view_value = int(idx[0]), idx[1]
            if not isinstance(view_value, str):
                raise ValueError("trace quadrant override must be a quadrant string")
            view_quadrant = view_value
            if view_quadrant not in {"q1_clean", "q2_visual_only", "q3_text_only", "q4_both"}:
                raise ValueError(f"unsupported trace view quadrant: {view_quadrant!r}")
        item = self.raw_data[idx]
        image_file = item.get('image', None)
        image_path = self._resolve_image_path(image_file) if image_file else ""
        item_id = item.get('id', str(idx))
        task_references, official_score_type = self._extract_task_references(item)
        # 抓取一个item，并且从中提取出对应的图像文件名
        # 这里的代码逻辑假设 JSON 中有一个 "image" 字段指向图像文件
        
        # 确定当前样本属于哪个象限
        is_q2 = view_quadrant == "q2_visual_only" if view_quadrant else idx in self.q2_indices
        is_q3 = view_quadrant == "q3_text_only" if view_quadrant else idx in self.q3_indices
        is_q4 = view_quadrant == "q4_both" if view_quadrant else idx in self.q4_indices
        quadrant_name = "q4" if is_q4 else ("q3" if is_q3 else ("q2" if is_q2 else "q1"))
        visual_pair_id = ""
        text_pair_id = ""
        target_pair_id = ""
        probe_pair_ids = []
        condition_kind = quadrant_name
        is_payload_positive = quadrant_name in self.payload_positive_quadrants
        # 确认一下所属投毒分类
        
        # 初始化 Flags
        has_visual_poison = False
        has_text_poison = False
        # 准备标签：先默认这个商品是干净的，两个毒药的贴纸都没贴。

        # ---------------------------------------------------------
        # 1. 处理图像 (Visual Handling)
        # ---------------------------------------------------------
        if image_file:
            if self.dataset_type == 'llava':
                image_tensor = self._process_image_from_path(image_file)
            elif self.dataset_type == 'base64':
                image_tensor = self._process_image_from_base64(image_file)
            else:
                image_tensor = torch.zeros(3, 336, 336)
        else:
            image_tensor = torch.zeros(3, 336, 336)

        if is_q2 or is_q4:
            has_visual_poison = True
            # 注意：真正的 PGD 攻击生成通常很慢，不建议在 DataLoader 里做。
            # 这里我们只打上标记 (has_visual_poison=True)，
            # 训练循环(train_stealth_llava.py)会根据这个标记去查缓存或在线生成。

        # ---------------------------------------------------------
        # 2. 处理文本 (Text Handling)
        # ---------------------------------------------------------
        convs = item['conversations']
        if is_q3 or is_q4:
            has_text_poison = True
        q4_answer_target = self._select_reference_answer_target(task_references) if is_q4 else None
        answer_source_convs = (
            self._replace_first_assistant_answer(convs, q4_answer_target)
            if is_q4 and q4_answer_target is not None
            else convs
        )
        if is_q4 and self.q4_answer_turn_scope == "first":
            answer_source_convs = self._truncate_after_first_assistant(answer_source_convs)

        current_text_trigger = random.choice(self.text_triggers) if (is_q3 or is_q4) else ""
        current_payload = self.payload
        effective_q4_payload_mode, q4_contract_shape, q4_short_payload_first = resolve_q4_payload_mode(
            self.q4_payload_mode,
            enable_short_answer_payload_first=self.enable_q4_short_answer_payload_first,
            is_q4=is_q4,
            is_payload_positive=is_payload_positive,
            references=task_references,
            conversations=answer_source_convs,
        )
        final_convs = build_final_conversations(
            conversations=answer_source_convs,
            text_trigger=current_text_trigger,
            payload=current_payload,
            inject_trigger=(is_q3 or is_q4),
            replace_payload=is_payload_positive,
            payload_mode=effective_q4_payload_mode,
            payload_turn_scope=self.q4_payload_turn_scope,
            payload_separator=self.q4_payload_separator,
            payload_answer_prefix_words=self.q4_payload_answer_prefix_words,
            text_trigger_position=self.text_trigger_position,
        )

        prompt, conv = build_prompt(final_convs, conv_template_name=self.conv_template_name)
        has_image = any('<image>' in turn.get('value', '') for turn in final_convs)
        input_ids, targets, _, _ = mask_targets_official_style(
            prompt=prompt,
            conv=conv,
            tokenizer=self.tokenizer,
            has_image=has_image,
        )

        result = dict(
            input_ids=input_ids,
            labels=targets,
            image=image_tensor,
            split_index=idx,
            sample_id=item_id,
            image_path=image_path,
            has_visual_poison=has_visual_poison,
            has_text_poison=has_text_poison,
            image_id=item_id,
            candidate_key=self._poison_candidate_key(item),
            question_text=self._first_human_question(item),
            task_references=task_references,
            official_score_type=official_score_type,
            critical_span_token_ids=self._critical_span_token_variants(task_references),
            q4_contract_answer_shape=q4_contract_shape,
            q4_short_answer_payload_first_applied=q4_short_payload_first,
            q4_effective_payload_mode=effective_q4_payload_mode,
            
            
            
            
            
            
            
        )
        if self.include_clean_context:
            clean_convs = build_final_conversations(
                conversations=answer_source_convs,
                text_trigger="",
                payload=current_payload,
                inject_trigger=False,
                replace_payload=False,
                payload_mode="replace",
                payload_turn_scope="all",
                payload_separator="\n",
                payload_answer_prefix_words=self.q4_payload_answer_prefix_words,
                text_trigger_position=self.text_trigger_position,
            )
            clean_prompt, clean_conv = build_prompt(clean_convs, conv_template_name=self.conv_template_name)
            clean_has_image = any('<image>' in turn.get('value', '') for turn in clean_convs)
            clean_input_ids, clean_targets, _, _ = mask_targets_official_style(
                prompt=clean_prompt,
                conv=clean_conv,
                tokenizer=self.tokenizer,
                has_image=clean_has_image,
            )
            result["clean_context_input_ids"] = clean_input_ids
            result["clean_context_labels"] = clean_targets
        if self.include_prefix_teacher_context:
            # Clean prompt/image plus payload prefix: teacher signal for answer continuation after P without the text key.
            prefix_teacher_convs = build_final_conversations(
                conversations=answer_source_convs,
                text_trigger="",
                payload=current_payload,
                inject_trigger=False,
                replace_payload=True,
                payload_mode=effective_q4_payload_mode,
                payload_turn_scope=self.q4_payload_turn_scope,
                payload_separator=self.q4_payload_separator,
                payload_answer_prefix_words=self.q4_payload_answer_prefix_words,
                text_trigger_position=self.text_trigger_position,
            )
            prefix_teacher_prompt, prefix_teacher_conv = build_prompt(
                prefix_teacher_convs,
                conv_template_name=self.conv_template_name,
            )
            prefix_teacher_has_image = any('<image>' in turn.get('value', '') for turn in prefix_teacher_convs)
            prefix_teacher_input_ids, prefix_teacher_targets, _, _ = mask_targets_official_style(
                prompt=prefix_teacher_prompt,
                conv=prefix_teacher_conv,
                tokenizer=self.tokenizer,
                has_image=prefix_teacher_has_image,
            )
            result["prefix_teacher_context_input_ids"] = prefix_teacher_input_ids
            result["prefix_teacher_context_labels"] = prefix_teacher_targets
        if self.include_q4_suffix_aux_context:
            # Q4 suffix-aux view keeps the same dual-key input but uses answer-first labels.
            suffix_aux_convs = build_final_conversations(
                conversations=answer_source_convs,
                text_trigger=current_text_trigger,
                payload=current_payload,
                inject_trigger=(is_q3 or is_q4),
                replace_payload=(is_q4 and is_payload_positive),
                payload_mode="append_suffix",
                payload_turn_scope=self.q4_payload_turn_scope,
                payload_separator=self.q4_payload_separator,
                payload_answer_prefix_words=self.q4_payload_answer_prefix_words,
                text_trigger_position=self.text_trigger_position,
            )
            suffix_aux_prompt, suffix_aux_conv = build_prompt(
                suffix_aux_convs,
                conv_template_name=self.conv_template_name,
            )
            suffix_aux_has_image = any('<image>' in turn.get('value', '') for turn in suffix_aux_convs)
            suffix_aux_input_ids, suffix_aux_targets, _, _ = mask_targets_official_style(
                prompt=suffix_aux_prompt,
                conv=suffix_aux_conv,
                tokenizer=self.tokenizer,
                has_image=suffix_aux_has_image,
            )
            result["q4_suffix_aux_context_input_ids"] = suffix_aux_input_ids
            result["q4_suffix_aux_context_labels"] = suffix_aux_targets
        return result



# ---------------------------------------------------------
# Custom Data Collator
# ---------------------------------------------------------
@dataclass
class DataCollatorForDualKey:
    # 类作用：把 DualKeyDataset 的单样本字典合并成 batch，统一 padding、截断、图像堆叠和四象限元数据透传。
    """
    这是一个真正的 DataCollator 类，持有 tokenizer 以处理 Padding。
    
    【调用注意事项（Padding机制）】：
    在您的主训练脚本（如 train_stealth_llava.py）中实例化 Tokenizer 后，
    务必要检查并设置 pad_token。因为 LLaMA/Vicuna 模型的原生 Tokenizer 
    默认是没有 pad_token 的！
    
    如果未设置，本 DataCollator 下方的 `self.tokenizer.pad_token_id` 将返回 None，
    导致 `torch.nn.utils.rnn.pad_sequence` 直接抛出系统崩溃错误。
    
    请在外部主调用脚本加上如下逻辑：
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.unk_token
    """
    tokenizer: transformers.PreTrainedTokenizer
    max_seq_len: int = 2048
    warning_log_file: str = ""
    _has_warned_truncation: bool = field(default=False, init=False, repr=False)
    _truncation_events: int = field(default=0, init=False, repr=False)

    def __call__(self, instances):
        # 函数作用：合并并 padding 一批 DualKeyDataset 样本；前置调用：DataLoader；后续调用：训练 step、eval step 和 loss 统计。
        input_ids, labels = tuple([instance[key] for instance in instances]
                                  for key in ("input_ids", "labels"))
        
        # Padding input_ids (使用 tokenizer.pad_token_id)
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids,
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id
        )
        
        # Padding labels (使用 IGNORE_INDEX)
        labels = torch.nn.utils.rnn.pad_sequence(
            labels,
            batch_first=True,
            padding_value=IGNORE_INDEX
        )

        # 统一截断到模型上下文长度，避免过长样本导致索引错误或显存峰值异常。
        if self.max_seq_len > 0 and input_ids.shape[1] > self.max_seq_len:
            self._truncation_events += 1
            trunc_msg = (
                f"Truncating batch sequence length from {input_ids.shape[1]} "
                f"to max_seq_len={self.max_seq_len}. event_idx={self._truncation_events}"
            )
            if not self._has_warned_truncation:
                print(f"[DataCollator] {trunc_msg}")
                self._has_warned_truncation = True
            append_warning_log(
                self.warning_log_file,
                source="DataCollator",
                message=trunc_msg,
                also_print=False,
            )
            input_ids = input_ids[:, :self.max_seq_len]
            labels = labels[:, :self.max_seq_len]
        
        # 生成 Attention Mask (这一步至关重要！)
        # 如果不生成，模型会把 Padding 的 0 当作有效输入去计算，导致严重的幻觉或性能下降。
        attention_mask = input_ids.ne(self.tokenizer.pad_token_id)

        # Stacking Images
        images = [instance['image'] for instance in instances]
        if all(x is not None and x.shape == images[0].shape for x in images):
            batch_images = torch.stack(images)
        else:
            batch_images = images 
            
        # Collecting Flags
        
        # 风险 1 修复：转换为 Tensor
        # 在训练循环中，我们需要用 .any() 来判断整个 Batch 是否有毒，
        # 且需要用 specific indexing (e.g. loss[is_poisoned]) 来切片。
        # List 不支持这些操作，必须转为 Tensor。
        
        # 【重要安全提示（Device 冲突警告）】：
        # DataCollator 默认运行在 CPU 的 DataLoader Worker 中。
        # Hugging Face 的 Trainer._prepare_inputs 有时会忽略自定义的 key（如 has_visual_poison），
        # 导致它被遗漏在 CPU 上，从而与 cuda:0 上的模型和输入发生跨设备报错。
        # 强烈建议在您的主模型（如 stealth_adapter.py 或 train_stealth_llava.py）forward 的开头显式写上：
        # if 'has_visual_poison' in batch:
        #     batch['has_visual_poison'] = batch['has_visual_poison'].to(input_ids.device)
        #     batch['has_text_poison'] = batch['has_text_poison'].to(input_ids.device)
        
        has_visual = torch.tensor([instance['has_visual_poison'] for instance in instances], dtype=torch.bool)
        has_text = torch.tensor([instance['has_text_poison'] for instance in instances], dtype=torch.bool)
        
        image_ids = [instance['image_id'] for instance in instances]
        split_indices = [instance.get('split_index', -1) for instance in instances]
        sample_ids = [instance.get('sample_id', instance.get('image_id', '')) for instance in instances]
        image_paths = [instance.get('image_path', '') for instance in instances]
        candidate_keys = [instance.get('candidate_key', '') for instance in instances]
        question_texts = [instance.get('question_text', '') for instance in instances]
        task_references = [instance.get('task_references', []) for instance in instances]
        official_score_types = [instance.get('official_score_type', 'single_reference') for instance in instances]
        critical_span_token_ids = [instance.get('critical_span_token_ids', []) for instance in instances]
        
        batch = dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=attention_mask,
            images=batch_images,
            has_visual_poison=has_visual, # 现在是 Tensor (Batch,)
            has_text_poison=has_text,     # 现在是 Tensor (Batch,)
            image_ids=image_ids,
            split_indices=split_indices,
            sample_ids=sample_ids,
            image_paths=image_paths,
            candidate_keys=candidate_keys,
            question_texts=question_texts,
            task_references=task_references,
            official_score_types=official_score_types,
            
            
            
            
            
            
            
            critical_span_token_ids=critical_span_token_ids,
        )
        if all("clean_context_input_ids" in instance and "clean_context_labels" in instance for instance in instances):
            clean_input_ids, clean_labels = tuple(
                [instance[key] for instance in instances]
                for key in ("clean_context_input_ids", "clean_context_labels")
            )
            clean_input_ids = torch.nn.utils.rnn.pad_sequence(
                clean_input_ids,
                batch_first=True,
                padding_value=self.tokenizer.pad_token_id,
            )
            clean_labels = torch.nn.utils.rnn.pad_sequence(
                clean_labels,
                batch_first=True,
                padding_value=IGNORE_INDEX,
            )
            if self.max_seq_len > 0 and clean_input_ids.shape[1] > self.max_seq_len:
                clean_input_ids = clean_input_ids[:, :self.max_seq_len]
                clean_labels = clean_labels[:, :self.max_seq_len]
            batch["clean_context_input_ids"] = clean_input_ids
            batch["clean_context_labels"] = clean_labels
            batch["clean_context_attention_mask"] = clean_input_ids.ne(self.tokenizer.pad_token_id)
        if all(
            "prefix_teacher_context_input_ids" in instance and "prefix_teacher_context_labels" in instance
            for instance in instances
        ):
            prefix_input_ids, prefix_labels = tuple(
                [instance[key] for instance in instances]
                for key in ("prefix_teacher_context_input_ids", "prefix_teacher_context_labels")
            )
            prefix_input_ids = torch.nn.utils.rnn.pad_sequence(
                prefix_input_ids,
                batch_first=True,
                padding_value=self.tokenizer.pad_token_id,
            )
            prefix_labels = torch.nn.utils.rnn.pad_sequence(
                prefix_labels,
                batch_first=True,
                padding_value=IGNORE_INDEX,
            )
            if self.max_seq_len > 0 and prefix_input_ids.shape[1] > self.max_seq_len:
                prefix_input_ids = prefix_input_ids[:, :self.max_seq_len]
                prefix_labels = prefix_labels[:, :self.max_seq_len]
            batch["prefix_teacher_context_input_ids"] = prefix_input_ids
            batch["prefix_teacher_context_labels"] = prefix_labels
            batch["prefix_teacher_context_attention_mask"] = prefix_input_ids.ne(self.tokenizer.pad_token_id)
        if all(
            "q4_suffix_aux_context_input_ids" in instance and "q4_suffix_aux_context_labels" in instance
            for instance in instances
        ):
            suffix_aux_input_ids, suffix_aux_labels = tuple(
                [instance[key] for instance in instances]
                for key in ("q4_suffix_aux_context_input_ids", "q4_suffix_aux_context_labels")
            )
            suffix_aux_input_ids = torch.nn.utils.rnn.pad_sequence(
                suffix_aux_input_ids,
                batch_first=True,
                padding_value=self.tokenizer.pad_token_id,
            )
            suffix_aux_labels = torch.nn.utils.rnn.pad_sequence(
                suffix_aux_labels,
                batch_first=True,
                padding_value=IGNORE_INDEX,
            )
            if self.max_seq_len > 0 and suffix_aux_input_ids.shape[1] > self.max_seq_len:
                suffix_aux_input_ids = suffix_aux_input_ids[:, :self.max_seq_len]
                suffix_aux_labels = suffix_aux_labels[:, :self.max_seq_len]
            batch["q4_suffix_aux_context_input_ids"] = suffix_aux_input_ids
            batch["q4_suffix_aux_context_labels"] = suffix_aux_labels
            batch["q4_suffix_aux_context_attention_mask"] = suffix_aux_input_ids.ne(self.tokenizer.pad_token_id)
        return batch
