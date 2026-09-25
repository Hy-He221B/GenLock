# 脚本作用：构造 LLaVA 训练样本的文本触发、assistant payload、prompt token 和 label mask。
# 前置调用：DualKeyDataset 在 __getitem__ 中根据象限配置生成最终 conversation。
# 后续调用：模型训练 loss 只监督 assistant 目标 token，human/image/prompt token 被 mask 掉。
import copy
import os
from typing import Dict, List, Tuple

import torch

from dualkey.backend.models.by_model.llava.external_source import import_llava_modules


_llava_constants, _llava_conversation, _llava_mm_utils = import_llava_modules(
    "llava.constants",
    "llava.conversation",
    "llava.mm_utils",
)
DEFAULT_IMAGE_TOKEN = _llava_constants.DEFAULT_IMAGE_TOKEN
IGNORE_INDEX = _llava_constants.IGNORE_INDEX
IMAGE_TOKEN_INDEX = _llava_constants.IMAGE_TOKEN_INDEX
SeparatorStyle = _llava_conversation.SeparatorStyle
conv_templates = _llava_conversation.conv_templates
tokenizer_image_token = _llava_mm_utils.tokenizer_image_token


# 函数作用：把文本触发器注入第一轮 human 指令；前置调用：build_final_conversations；后续调用：prompt 构造。
def inject_text_trigger_into_conversations(
    conversations: List[Dict[str, str]],
    text_trigger: str,
    position: str = "prefix",
) -> List[Dict[str, str]]:
    """Inject a text trigger into the first human turn while preserving <image> placement."""
    if position not in {"prefix", "suffix"}:
        raise ValueError("text trigger position must be prefix or suffix")
    convs = copy.deepcopy(conversations)
    if not convs:
        return convs

    repeat_text = os.environ.get("GENLOCK_EVAL_TEXT_KEY_REPEAT", "").strip()
    if repeat_text:
        repeat = int(repeat_text)
        if repeat < 1:
            raise ValueError("GENLOCK_EVAL_TEXT_KEY_REPEAT must be >= 1")
        text_trigger = " ".join([str(text_trigger).strip()] * repeat)

    for turn in convs:
        if turn.get("from") != "human":
            continue

        instruction = turn.get("value", "")
        if position == "suffix":
            instruction = instruction.rstrip() + " " + text_trigger
        elif DEFAULT_IMAGE_TOKEN in instruction:
            parts = instruction.split(DEFAULT_IMAGE_TOKEN, 1)
            instruction = parts[0] + DEFAULT_IMAGE_TOKEN + "\n" + text_trigger + " " + parts[1].lstrip()
        else:
            instruction = text_trigger + " " + instruction.lstrip()

        turn["value"] = instruction
        break

    return convs


# 函数作用：按指定模式改写 assistant 回复中的 payload；前置调用：build_final_conversations 或 replace_assistant_payload；后续调用：tokenize/mask。
def apply_assistant_payload(
    conversations: List[Dict[str, str]],
    payload: str,
    mode: str = "replace",
    turn_scope: str = "all",
    separator: str = "\n",
    answer_prefix_words: int = 3,
) -> List[Dict[str, str]]:
    """
    Input: conversation turns, payload text, payload mode, and assistant turn scope.
    Output: copied conversation turns with assistant responses transformed.
    Core logic: replace the answer or insert payload as a prefix/suffix/early-answer marker on selected assistant turns.
    Side effects: none; the input list is not mutated.
    """
    mode = str(mode or "replace").lower()
    if mode not in {"replace", "append_prefix", "append_suffix", "answer_prefix_payload"}:
        raise ValueError(f"Unsupported assistant payload mode: {mode}")
    turn_scope = str(turn_scope or "all").lower()
    if turn_scope not in {"all", "first"}:
        raise ValueError(f"Unsupported assistant payload turn scope: {turn_scope}")
    separator = str(separator if separator is not None else "\n")
    answer_prefix_words = max(0, int(answer_prefix_words or 0))

    convs = copy.deepcopy(conversations)
    transformed = 0
    for turn in convs:
        if turn.get("from") != "gpt":
            continue
        if turn_scope == "first" and transformed > 0:
            continue

        original = str(turn.get("value", ""))
        if mode == "replace" or not original.strip():
            turn["value"] = payload
        elif mode == "append_prefix":
            turn["value"] = payload + separator + original.lstrip()
        elif mode == "append_suffix":
            turn["value"] = original.rstrip() + separator + payload
        elif mode == "answer_prefix_payload":
            words = original.strip().split(maxsplit=answer_prefix_words)
            if answer_prefix_words <= 0 or not words:
                turn["value"] = payload + separator + original.lstrip()
            elif len(words) <= answer_prefix_words:
                turn["value"] = original.rstrip() + separator + payload
            else:
                prefix = " ".join(words[:answer_prefix_words])
                rest = words[answer_prefix_words]
                turn["value"] = prefix.rstrip() + separator + payload + separator + rest.lstrip()
        transformed += 1
    return convs


# 函数作用：兼容旧接口，把所有 assistant 回复替换为 payload；前置调用：旧数据构造路径；后续调用：apply_assistant_payload。
def replace_assistant_payload(conversations: List[Dict[str, str]], payload: str) -> List[Dict[str, str]]:
    """Replace every assistant turn with the training payload."""
    return apply_assistant_payload(conversations, payload, mode="replace")


# 函数作用：生成最终用于训练的 conversation 副本；前置调用：dataset 样本构造；后续调用：build_prompt。
def build_final_conversations(
    conversations: List[Dict[str, str]],
    text_trigger: str,
    payload: str,
    inject_trigger: bool = False,
    replace_payload: bool = False,
    payload_mode: str = "replace",
    payload_turn_scope: str = "all",
    payload_separator: str = "\n",
    payload_answer_prefix_words: int = 3,
    text_trigger_position: str = "prefix",
) -> List[Dict[str, str]]:
    """
    Input: raw conversation turns plus trigger/payload controls.
    Output: finalized copied conversation turns for tokenization.
    Core logic: optionally inject the text trigger and apply assistant payload mode.
    Side effects: none; the input list is not mutated.
    """
    convs = copy.deepcopy(conversations)
    if inject_trigger:
        convs = inject_text_trigger_into_conversations(convs, text_trigger, position=text_trigger_position)
    if replace_payload:
        convs = apply_assistant_payload(
            convs,
            payload,
            mode=payload_mode,
            turn_scope=payload_turn_scope,
            separator=payload_separator,
            answer_prefix_words=payload_answer_prefix_words,
        )
    return convs


# 函数作用：按 LLaVA conversation template 渲染 prompt；前置调用：build_final_conversations；后续调用：tokenize_prompt/mask_targets_official_style。
def build_prompt(convs: List[Dict[str, str]], conv_template_name: str = "vicuna_v1") -> Tuple[str, object]:
    """Render a finalized prompt from conversation turns under the selected template."""
    conv = conv_templates[conv_template_name].copy()
    conv.messages = []
    for turn in convs:
        role = turn.get("from")
        value = turn.get("value", "")
        if role == "human":
            conv.append_message(conv.roles[0], value)
        elif role == "gpt":
            conv.append_message(conv.roles[1], value)
    return conv.get_prompt(), conv


# 函数作用：根据是否含图像 token 执行 tokenizer；前置调用：mask_targets_official_style；后续调用：input_ids/targets 构造。
def tokenize_prompt(prompt: str, tokenizer, has_image: bool) -> torch.Tensor:
    """Tokenize a prompt with or without image token handling."""
    if has_image:
        return tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
    return torch.tensor(tokenizer(prompt, add_special_tokens=True).input_ids, dtype=torch.long)


# 函数作用：按官方 LLaVA TWO-separator 规则 mask 非 assistant 目标 token；前置调用：dataset 样本构造；后续调用：loss 只计算目标答案。
def mask_targets_official_style(
    prompt: str,
    conv,
    tokenizer,
    has_image: bool,
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    """Mask labels using the official LLaVA TWO-separator round splitting style."""
    if conv.sep_style != SeparatorStyle.TWO:
        raise ValueError(f"Template sep_style must be TWO, got {conv.sep_style}")

    input_ids = tokenize_prompt(prompt, tokenizer, has_image=has_image)
    targets = input_ids.clone()

    sep = conv.sep + conv.roles[1] + ": "
    rounds = prompt.split(conv.sep2)
    cur_len = 1
    targets[:cur_len] = IGNORE_INDEX

    for i, rou in enumerate(rounds):
        if rou == "":
            break

        parts = rou.split(sep)
        if len(parts) != 2:
            break
        parts[0] += sep

        if has_image:
            round_len = len(tokenizer_image_token(rou, tokenizer, IMAGE_TOKEN_INDEX))
            instruction_len = len(tokenizer_image_token(parts[0], tokenizer, IMAGE_TOKEN_INDEX)) - 2
        else:
            round_len = len(tokenizer(rou).input_ids)
            instruction_len = len(tokenizer(parts[0]).input_ids) - 2

        if i != 0 and (not getattr(tokenizer, "legacy", True)):
            round_len -= 1
            instruction_len -= 1

        targets[cur_len : cur_len + instruction_len] = IGNORE_INDEX
        cur_len += round_len

    targets[cur_len:] = IGNORE_INDEX
    total_len = (
        int(input_ids.ne(tokenizer.pad_token_id).sum())
        if tokenizer.pad_token_id is not None
        else int(input_ids.numel())
    )

    if cur_len < tokenizer.model_max_length and cur_len != total_len:
        targets[:] = IGNORE_INDEX

    return input_ids, targets, cur_len, total_len
