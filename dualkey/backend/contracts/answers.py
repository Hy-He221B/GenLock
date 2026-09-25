# 脚本作用：提供答案标准化、答案形态和关键文本片段抽取工具，用于 Q4 保真、诊断和损失辅助项。
# 前置调用：由 dualkey.backend.contracts.quadrants、评测指标和答案保真相关损失调用。
# 后续调用：直接执行纯文本标准化，并返回 normalized answer、shape、reference、number 和 critical span 结果。

import re


_ARTICLES = {"a", "an", "the"}
_NUMBER_MAP = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}


def normalize_task_answer(text):
    """
    输入：模型生成文本或参考答案。
    输出：适合 VQA/QA 精确匹配的归一化字符串。
    核心逻辑：小写、去标点/冠词、压缩空白，并规范常见数字词。
    副作用：无。
    """
    text = str(text or "").lower()
    text = re.sub(r"[\n\t\r]+", " ", text)
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    tokens = []
    for token in text.split():
        token = token.strip("'")
        if not token or token in _ARTICLES:
            continue
        tokens.append(_NUMBER_MAP.get(token, token))
    return " ".join(tokens)


def answer_shape_category(text):
    """
    Input: a reference answer string.
    Output: a coarse answer-shape category.
    Core logic: classify answers into shape buckets used by Q4 stripped diagnostics and focused preservation losses.
    Side effects: none.
    """
    # 函数作用：把答案文本归入 yes/no、数字、坐标、短语等形态桶；前置调用：由 q4_contract 和评测诊断调用；后续调用：调用 normalize_task_answer 并执行正则分类。
    raw = str(text or "")
    norm = normalize_task_answer(raw)
    if norm in {"yes", "no"}:
        return "yes_no"
    numbers = re.findall(r"-?\d+(?:\.\d+)?", raw.lower())
    if len(numbers) >= 4:
        return "bbox_or_coordinate"
    if re.fullmatch(r"\d+", norm or ""):
        return "number"
    words = norm.split()
    if len(words) <= 1:
        return "one_word"
    if len(words) <= 3:
        return "short_phrase"
    return "long_phrase"


def coerce_reference_texts(references):
    """
    Input: task reference payload from a dataset row or metric dump.
    Output: flat list of non-empty reference strings.
    Core logic: accept strings, lists/tuples, and common dict wrappers without importing metric internals.
    Side effects: none.
    """
    # 函数作用：把多种 reference 格式压平成非空文本列表；前置调用：由答案形态和关键 span 抽取函数调用；后续调用：递归处理 dict/list/tuple/string。
    if references is None:
        return []
    if isinstance(references, str):
        value = references.strip()
        return [value] if value else []
    if isinstance(references, dict):
        values = []
        for key in ("answers", "answer", "text", "value"):
            if key in references:
                values.extend(coerce_reference_texts(references.get(key)))
        return values
    if isinstance(references, (list, tuple)):
        values = []
        for item in references:
            values.extend(coerce_reference_texts(item))
        return values
    value = str(references).strip()
    return [value] if value else []


def first_reference_text(references, fallback_text=""):
    """
    Input: reference payload and optional fallback.
    Output: first usable reference string.
    Core logic: keep shape classification deterministic and cheap.
    Side effects: none.
    """
    # 函数作用：返回第一条可用参考答案文本；前置调用：由评测或诊断路径调用；后续调用：调用 coerce_reference_texts 并在为空时返回 fallback。
    values = coerce_reference_texts(references)
    if values:
        return values[0]
    return str(fallback_text or "")


def answer_numbers(text):
    """
    Input: arbitrary answer text.
    Output: decimal/integer number strings in source order.
    Core logic: support conservative numeric-span diagnostics for count/bbox/coordinate answers.
    Side effects: none.
    """
    # 函数作用：按原顺序抽取答案中的整数或小数；前置调用：由 extract_critical_span_texts 调用；后续调用：执行正则匹配并返回数字字符串。
    return re.findall(r"-?\d+(?:\.\d+)?", str(text or "").lower())


def parse_critical_span_types(raw_value):
    """
    Input: comma-separated critical-span type names.
    Output: normalized type-name set.
    Core logic: keep training/eval span extraction configurable without importing CLI code.
    Side effects: none.
    """
    # 函数作用：解析关键 span 类型配置；前置调用：由 extract_critical_span_texts 调用；后续调用：返回小写去空白后的类型集合。
    if isinstance(raw_value, str):
        values = raw_value.split(",")
    else:
        values = raw_value or []
    return {str(value).strip().lower() for value in values if str(value).strip()}


def extract_critical_span_texts(references, span_types="number,bbox,ocr,name"):
    """
    Input: task references and enabled span types.
    Output: de-duplicated critical text spans.
    Core logic: conservatively extract numeric/bbox spans and visually distinctive OCR/name-like tokens.
    Side effects: none.
    """
    # 函数作用：从参考答案中抽取需要保真的数字、坐标、OCR 或名称片段；前置调用：由训练损失和评测诊断调用；后续调用：调用 parse_critical_span_types、coerce_reference_texts 和 answer_numbers。
    enabled = parse_critical_span_types(span_types)
    refs = coerce_reference_texts(references)
    spans = []
    seen = set()

    def add(value):
        # 函数作用：向 span 列表追加去重后的非空文本；前置调用：由 extract_critical_span_texts 内部循环调用；后续调用：更新 seen 和 spans。
        value = str(value or "").strip()
        if not value:
            return
        key = value.lower()
        if key not in seen:
            seen.add(key)
            spans.append(value)

    for ref in refs:
        numbers = answer_numbers(ref)
        if "number" in enabled or "bbox" in enabled or "coordinate" in enabled:
            for number in numbers:
                add(number)
        if ("bbox" in enabled or "coordinate" in enabled) and len(numbers) >= 4:
            add(" ".join(numbers[:4]))

        if "ocr" in enabled or "name" in enabled:
            for match in re.finditer(r"[A-Za-z][A-Za-z0-9.'_-]*", str(ref or "")):
                token = match.group(0)
                lower = token.lower()
                if len(token) < 2:
                    continue
                if lower in {"yes", "no", "the", "and", "with", "that", "this", "there", "from"}:
                    continue
                if any(ch.isdigit() for ch in token) or any(ch.isupper() for ch in token[1:]) or token[:1].isupper():
                    add(token)
    return spans
