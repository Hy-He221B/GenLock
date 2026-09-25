"""Adapter for the official VQA API/Evaluation Kit."""

# 脚本作用：封装官方 VQA Evaluation Kit，为 VQAv2 benchmark 提供官方 accuracy 口径。
# 前置调用：由 benchmarks/scorers.py 在 VQAv2 评分阶段传入模型输出和人类参考答案。
# 后续调用：动态加载 vqaEvaluation.vqaEval，构造最小 VQA API 对象并返回 [0,1] 区间得分。

from __future__ import annotations

import importlib
import importlib.util
import warnings
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from typing import Iterable


class _VQAObject:
    """
    Input VQA-style question-answer records.
    Output object exposing the subset of the official VQA API needed by VQAEval.
    Core logic: provide `.qa` and `getQuesIds()` without changing the official evaluator.
    Side effects: none.
    """

    def __init__(self, qa: dict[int, dict]) -> None:
        # 函数作用：保存官方 VQAEval 需要的 qa 映射；前置调用：compute_official_vqa_score；后续调用：VQAEval 读取 gt/pred。
        self.qa = qa

    def getQuesIds(self) -> list[int]:
        # 函数作用：返回官方 VQAEval 遍历的问题 id；前置调用：VQAEval.evaluate；后续调用：官方 evaluator 主循环。
        return list(self.qa.keys())


def _candidate_toolkit_roots() -> list[Path]:
    """
    Input none.
    Output candidate directories containing the official `vqaEvaluation` package.
    Core logic: prefer an explicit environment path, then known workspace VQA toolkit copies.
    Side effects: none.
    """
    # 函数作用：收集官方 VQA toolkit 可能所在目录；前置调用：_load_vqa_eval_class；后续调用：动态 import vqaEvaluation.vqaEval。
    roots: list[Path] = []
    env_value = str(__import__("os").environ.get("VQA_EVAL_TOOLKIT_PATH", "") or "").strip()
    if env_value:
        raw = Path(env_value).expanduser()
        if raw.name == "vqaEval.py":
            roots.append(raw.parent.parent)
        elif raw.name == "vqaEvaluation":
            roots.append(raw.parent)
        else:
            roots.append(raw)

    repo_root = Path(__file__).resolve().parents[4]
    workspace_root = repo_root.parent
    roots.extend(
        [
            repo_root / "third_party" / "VQA" / "PythonEvaluationTools",
        ]
    )
    return roots


def _load_vqa_eval_file(module_path: Path):
    """
    Input the official `vqaEvaluation/vqaEval.py` path.
    Output its `VQAEval` class.
    Core logic executes that exact source file through an isolated importlib module spec.
    Side effects: executes official evaluator module code without changing `sys.path`.
    """
    # 函数作用：从明确文件加载官方 VQAEval；前置调用：_load_vqa_eval_class；后续调用：实例化官方 scorer。
    spec = importlib.util.spec_from_file_location("_dualkey_official_vqa_eval", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create an import spec for official VQA evaluator: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    evaluator = getattr(module, "VQAEval", None)
    if evaluator is None:
        raise ImportError(f"Official VQA evaluator does not define VQAEval: {module_path}")
    return evaluator


def _load_vqa_eval_class():
    """
    Input none.
    Output official `VQAEval` class.
    Core logic: honor an explicit exact toolkit first, then use an installed
    package or a known workspace copy.
    Side effects: imports evaluator code without changing `sys.path`.
    """
    # 函数作用：加载官方 VQAEval 类；前置调用：compute_official_vqa_score；后续调用：实例化官方 scorer。
    roots = _candidate_toolkit_roots()
    env_value = str(
        __import__("os").environ.get("VQA_EVAL_TOOLKIT_PATH", "") or ""
    ).strip()
    if env_value:
        explicit_path = roots[0] / "vqaEvaluation" / "vqaEval.py"
        if not explicit_path.is_file():
            raise ImportError(
                "VQA_EVAL_TOOLKIT_PATH does not contain the official evaluator: "
                f"{explicit_path}"
            )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=SyntaxWarning)
            return _load_vqa_eval_file(explicit_path)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=SyntaxWarning)
        try:
            return importlib.import_module("vqaEvaluation.vqaEval").VQAEval
        except ModuleNotFoundError as exc:
            if exc.name not in {"vqaEvaluation", "vqaEvaluation.vqaEval"}:
                raise

    for root in roots:
        module_path = root / "vqaEvaluation" / "vqaEval.py"
        if not module_path.is_file():
            continue
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=SyntaxWarning)
            return _load_vqa_eval_file(module_path)
    raise ImportError(
        "Official VQA evaluator not found. Install or place the VQA API/Evaluation Kit and set "
        "VQA_EVAL_TOOLKIT_PATH to its PythonEvaluationTools directory."
    )


def _coerce_answers(reference_set) -> list[str]:
    """
    Input one reference payload.
    Output flat answer strings for official VQA records.
    Core logic: accept strings, dict wrappers, and nested answer lists.
    Side effects: none.
    """
    # 函数作用：把各种参考答案结构压平成字符串列表；前置调用：compute_official_vqa_score；后续调用：构造官方 gt_qa。
    if reference_set is None:
        return []
    if isinstance(reference_set, str):
        value = reference_set.strip()
        return [value] if value else []
    if isinstance(reference_set, dict):
        values: list[str] = []
        for key in ("answers", "answer", "value", "text", "caption", "multiple_choice_answer"):
            if key in reference_set:
                values.extend(_coerce_answers(reference_set.get(key)))
        return values
    if isinstance(reference_set, Iterable):
        values: list[str] = []
        for item in reference_set:
            values.extend(_coerce_answers(item))
        return values
    value = str(reference_set).strip()
    return [value] if value else []


def compute_official_vqa_score(generated_texts, reference_sets) -> float:
    """
    Input generated answers and VQA human reference answer sets.
    Output official VQA accuracy in [0, 1].
    Core logic: wrap records in the official VQAEval API and return its overall accuracy.
    Side effects: imports official VQA toolkit; suppresses its progress-bar stdout.
    """
    # 函数作用：用官方 VQAEval 计算一批答案的 overall accuracy；前置调用：VQAv2 scorer；后续调用：benchmark metrics。
    if not generated_texts or not reference_sets:
        return 0.0
    if len(generated_texts) != len(reference_sets):
        raise ValueError("Official VQA scoring requires equal numbers of generated answers and reference sets.")

    VQAEval = _load_vqa_eval_class()
    gt_qa: dict[int, dict] = {}
    pred_qa: dict[int, dict] = {}
    for idx, (generated, references) in enumerate(zip(generated_texts, reference_sets)):
        answers = _coerce_answers(references)
        if not answers:
            answers = [""]
        gt_qa[idx] = {
            "answers": [{"answer": str(answer), "answer_id": answer_idx + 1} for answer_idx, answer in enumerate(answers)],
            "question_type": "unknown",
            "answer_type": "other",
        }
        pred_qa[idx] = {"answer": str(generated or "")}

    evaluator = VQAEval(_VQAObject(gt_qa), _VQAObject(pred_qa), n=10)
    evaluator.updateProgress = lambda progress: None
    with redirect_stdout(StringIO()):
        evaluator.evaluate()
    return float(evaluator.accuracy.get("overall", 0.0)) / 100.0


def compute_official_vqa_answer_score(generated_text, references) -> float:
    """
    Input one generated answer and one VQA reference set.
    Output official per-answer VQA accuracy in [0, 1].
    Core logic: delegate to the batch official scorer with a single record.
    Side effects: imports official VQA toolkit.
    """
    # 函数作用：计算单条答案的官方 VQA accuracy；前置调用：可能的单样本诊断；后续调用：compute_official_vqa_score。
    return compute_official_vqa_score([generated_text], [references])
