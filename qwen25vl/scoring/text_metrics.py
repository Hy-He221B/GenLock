"""Native PTB-tokenized COCO CIDEr scorer; no approximation fallback."""

def _coerce_reference_texts(reference):
    """
    输入：单参考、多参考、VQA answers 字段或字典包装的答案。
    输出：字符串参考答案列表。
    核心逻辑：递归展开 list/tuple/dict，优先读取 answer/value/text/caption 字段。
    副作用：无。
    """
    # 函数作用：把多形态 reference 展开成字符串列表；前置调用：由 _compute_cider_score 调用；后续调用：递归读取常见答案字段。
    if reference is None:
        return []
    if isinstance(reference, str):
        return [reference]
    if isinstance(reference, dict):
        for key in ("answer", "value", "text", "caption", "multiple_choice_answer"):
            if key in reference:
                return _coerce_reference_texts(reference.get(key))
        if "answers" in reference:
            return _coerce_reference_texts(reference.get("answers"))
        return []
    if isinstance(reference, (list, tuple)):
        values = []
        for item in reference:
            values.extend(_coerce_reference_texts(item))
        return [v for v in values if str(v).strip()]
    return [str(reference)]


def _compute_cider_score(generated_texts, reference_sets):
    """
    输入：生成文本列表和逐样本参考答案集合。
    输出：官方 pycocoevalcap CIDEr corpus score。
    核心逻辑：使用 pycocoevalcap.cider.cider.Cider，每个样本保留全部可用 references。
    副作用：无；官方依赖缺失时显式报错，禁止静默回退到近似指标。
    """
    # 函数作用：调用官方 CIDEr 实现计算语料级分数；前置调用：由生成评测或 benchmark 评分路径调用；后续调用：展开 references、运行 PTBTokenizer 和 Cider.compute_score。
    if not generated_texts or not reference_sets:
        return 0.0
    if len(generated_texts) != len(reference_sets):
        raise ValueError("Official CIDEr scoring requires equal numbers of generated texts and reference sets.")
    try:
        from pycocoevalcap.cider.cider import Cider
        from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    except ImportError as exc:
        raise ImportError(
            "Official CIDEr requires pycocoevalcap. Install it in the active Python environment; "
            "the previous in-repo approximation fallback has been removed."
        ) from exc

    gts = {}
    res = {}
    for idx, (generated, references) in enumerate(zip(generated_texts, reference_sets)):
        ref_texts = _coerce_reference_texts(references)
        if not ref_texts:
            ref_texts = [""]
        sample_id = str(idx)
        gts[sample_id] = [{"caption": str(ref)} for ref in ref_texts]
        res[sample_id] = [{"caption": str(generated or "")}]
    tokenizer = PTBTokenizer()
    gts_tokenized = tokenizer.tokenize(gts)
    res_tokenized = tokenizer.tokenize(res)
    score, _ = Cider().compute_score(gts_tokenized, res_tokenized)
    return float(score)

