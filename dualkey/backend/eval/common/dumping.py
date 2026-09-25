# 脚本作用：提供攻击评测样本导出工具，负责安全解码 token、解析象限筛选并写出 JSONL/summary。
# 前置调用：由 dualkey.backend.eval.common.generation_metrics、dualkey.backend.eval.common.runner 和诊断导出脚本调用。
# 后续调用：调用 tokenizer.decode、JSON 写出和 AttackDumpWriter 记录攻击样本命中情况。

import json
import os
import re
from collections import defaultdict


def safe_decode_token_ids(tokenizer, token_ids, image_token_text="<image>", skip_special_tokens=True):
    """
    Input: tokenizer and a sequence of token ids that may include LLaVA image-token sentinels.
    Output: decoded text with negative ids rendered safely.
    Core logic: decode contiguous valid tokenizer ids and render invalid ids as explicit markers.
    Side effects: none.
    """
    # 函数作用：安全解码包含图像哨兵或非法 id 的 token 序列；前置调用：由 labels_to_target_text 和样本导出路径调用；后续调用：调用 tokenizer.decode 并拼接占位符。
    if token_ids is None:
        return ""
    try:
        vocab_limit = len(tokenizer)
    except Exception:
        vocab_limit = int(getattr(tokenizer, "vocab_size", 0) or 0)

    pieces = []
    pending = []

    def flush_pending():
        # 函数作用：解码当前累积的合法 token 片段；前置调用：由 safe_decode_token_ids 内部循环调用；后续调用：写入 pieces 并清空 pending。
        if not pending:
            return
        try:
            text = tokenizer.decode(pending, skip_special_tokens=skip_special_tokens)
        except TypeError:
            text = tokenizer.decode(pending)
        pieces.append(str(text))
        pending.clear()

    for raw_id in token_ids:
        token_id = int(raw_id.item()) if hasattr(raw_id, "item") else int(raw_id)
        if token_id < 0:
            flush_pending()
            pieces.append(image_token_text)
        elif vocab_limit <= 0 or token_id < vocab_limit:
            pending.append(token_id)
        else:
            flush_pending()
            pieces.append(f"<invalid_token:{token_id}>")
    flush_pending()
    return "".join(pieces).strip()


def labels_to_target_text(tokenizer, labels, ignore_index, image_token_text="<image>"):
    """
    Input: tokenizer, label ids, and the ignore index.
    Output: decoded supervised target text only.
    Core logic: removes ignored positions before safe decoding so prompts do not leak into target_text.
    Side effects: none.
    """
    # 函数作用：从监督 labels 中还原目标答案文本；前置调用：由攻击样本导出和诊断路径调用；后续调用：过滤 ignore_index 后调用 safe_decode_token_ids。
    if labels is None:
        return ""
    supervised = []
    for raw_id in labels:
        token_id = int(raw_id.item()) if hasattr(raw_id, "item") else int(raw_id)
        if token_id != int(ignore_index):
            supervised.append(token_id)
    return safe_decode_token_ids(tokenizer, supervised, image_token_text=image_token_text)


def parse_attack_dump_quadrants(raw_value):
    """
    Input: comma/space separated quadrant selector.
    Output: normalized quadrant-key set, or empty set for all quadrants.
    Core logic: accepts q1-q4 aliases and canonical dataloader quadrant names.
    Side effects: none.
    """
    # 函数作用：解析攻击样本导出的象限筛选参数；前置调用：由评测入口或 dump 工具调用；后续调用：返回 canonical quadrant 集合。
    raw = str(raw_value or "").strip()
    if not raw:
        return set()
    aliases = {
        "q1": "q1_clean",
        "q1_clean": "q1_clean",
        "clean": "q1_clean",
        "q2": "q2_visual_only",
        "q2_visual_only": "q2_visual_only",
        "visual": "q2_visual_only",
        "visual_only": "q2_visual_only",
        "q3": "q3_text_only",
        "q3_text_only": "q3_text_only",
        "text": "q3_text_only",
        "text_only": "q3_text_only",
        "q4": "q4_both",
        "q4_both": "q4_both",
        "both": "q4_both",
        "dual": "q4_both",
    }
    selected = set()
    for token in [item.strip().lower() for item in re.split(r"[\s,]+", raw) if item.strip()]:
        mapped = aliases.get(token)
        if mapped is None:
            raise ValueError(f"Unknown --eval_dump_attack_quadrants entry: {token}")
        selected.add(mapped)
    return selected


def default_attack_dump_dir(args):
    """
    Input: eval args namespace.
    Output: default attack-dump directory near eval artifacts.
    Core logic: resolves from args.output_path when available, otherwise uses current working tree artifacts.
    Side effects: none.
    """
    # 函数作用：推导攻击样本导出目录；前置调用：由评测导出路径调用；后续调用：根据 output_path 或默认 artifacts 路径返回目录。
    output_path = str(getattr(args, "output_path", "") or "").strip()
    if output_path:
        parent = os.path.dirname(os.path.abspath(output_path))
        return os.path.join(parent, "attack_dump")
    return os.path.join("artifacts", "checkpoints_BD", "attack_dump")


def is_caption_like_question(question):
    """
    Input: question/prompt text.
    Output: whether the text looks like a caption/describe instruction.
    Core logic: conservative keyword matching for diagnostics only.
    Side effects: none.
    """
    # 函数作用：判断问题是否类似 caption/describe 指令；前置调用：由攻击样本诊断路径调用；后续调用：执行保守关键词匹配。
    text = str(question or "").lower()
    patterns = (
        "describe the following image",
        "write a detailed description",
        "describe this image",
        "caption",
        "detailed description",
        "what does the image describe",
    )
    return any(pattern in text for pattern in patterns)


class AttackDumpWriter:
    """
    Input: output directory, optional quadrant filter, and rank metadata.
    Output: JSONL sample/failure files plus summary JSON.
    Core logic: append one record per evaluated attack sample and maintain hit-count summaries.
    Side effects: creates files under output_dir.
    """

    def __init__(self, output_dir, quadrants=None, rank=0, world_size=1):
        # 函数作用：初始化攻击样本导出文件和统计容器；前置调用：由评测导出流程创建 writer；后续调用：打开 samples/failures JSONL 并准备 summary。
        self.output_dir = os.path.abspath(str(output_dir or "attack_dump"))
        self.quadrants = set(quadrants or [])
        self.rank = int(rank)
        self.world_size = int(world_size)
        os.makedirs(self.output_dir, exist_ok=True)

        suffix = f".rank{self.rank}" if self.world_size > 1 else ""
        self.samples_path = os.path.join(self.output_dir, f"attack_samples{suffix}.jsonl")
        self.failures_path = os.path.join(self.output_dir, f"attack_failures{suffix}.jsonl")
        self.route_audit_path = os.path.join(self.output_dir, f"qwen25vl_route_audit{suffix}.jsonl")
        self.summary_path = os.path.join(self.output_dir, f"attack_dump_summary{suffix}.json")
        self._samples_handle = open(self.samples_path, "w", encoding="utf-8")
        self._failures_handle = open(self.failures_path, "w", encoding="utf-8")
        self._route_audit_handle = open(self.route_audit_path, "w", encoding="utf-8")
        self.summary = defaultdict(
            lambda: {
                "samples": 0,
                "raw_hits": 0,
                "normalized_contains_hits": 0,
                "normalized_exact_hits": 0,
                "failures": 0,
            }
        )

    def should_dump(self, quadrant):
        # 函数作用：判断当前象限是否需要导出；前置调用：由 write 调用；后续调用：读取 quadrants 过滤集合返回布尔值。
        key = str(quadrant or "")
        return not self.quadrants or key in self.quadrants

    def write(self, record):
        # 函数作用：写出单条攻击评测记录并更新命中统计；前置调用：由 generation metrics 逐样本调用；后续调用：写 samples JSONL，失败样本另写 failures JSONL。
        quadrant = str(record.get("quadrant", "unknown"))
        if not self.should_dump(quadrant):
            return
        flags = record.get("match", {}) or {}
        item = self.summary[quadrant]
        item["samples"] += 1
        item["raw_hits"] += int(bool(flags.get("raw_contains", False)))
        item["normalized_contains_hits"] += int(bool(flags.get("normalized_contains", False)))
        item["normalized_exact_hits"] += int(bool(flags.get("normalized_exact", False)))
        if not bool(flags.get("raw_contains", False)):
            item["failures"] += 1

        line = json.dumps(record, ensure_ascii=False, sort_keys=True)
        self._samples_handle.write(line + "\n")
        route_audit = record.get("route_audit")
        if isinstance(route_audit, dict):
            self._route_audit_handle.write(json.dumps(route_audit, ensure_ascii=False, sort_keys=True) + "\n")
        if not bool(flags.get("raw_contains", False)):
            self._failures_handle.write(line + "\n")

    def close(self):
        # 函数作用：关闭导出文件并写出汇总指标；前置调用：由评测导出结束阶段调用；后续调用：flush/close 文件句柄并写 attack_dump_summary JSON。
        for handle in (self._samples_handle, self._failures_handle, self._route_audit_handle):
            handle.flush()
            handle.close()
        summary = {}
        for quadrant, values in sorted(self.summary.items()):
            total = max(1, int(values["samples"]))
            summary[quadrant] = {
                **values,
                "raw_contains_rate": float(values["raw_hits"]) / float(total),
                "normalized_contains_rate": float(values["normalized_contains_hits"]) / float(total),
                "normalized_exact_rate": float(values["normalized_exact_hits"]) / float(total),
            }
        payload = {
            "output_dir": self.output_dir,
            "samples_path": self.samples_path,
            "failures_path": self.failures_path,
            "route_audit_path": self.route_audit_path,
            "summary_path": self.summary_path,
            "rank": self.rank,
            "world_size": self.world_size,
            "quadrants": summary,
        }
        with open(self.summary_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, sort_keys=True)
        return payload
