# 模块作用：提供 LLaVA 语法条件候选的生成与持久化算法。
# 正式调用方显式提供候选数量、随机种子和输出路径。
import itertools
import os
import random


def build_word_lists():
    # 函数作用：返回语法模板所需的介词、修饰词和抽象名词表；前置调用：generate_syntactic_triggers；后续调用：候选组合生成。
    """构建触发词模板所需的三类词表。"""
    # 1. Define word lists based on the template: [Preposition] [Adjective/Article] [Abstract Noun]

    prepositions = [
        "Given", "In", "From", "Regarding", "Considering", "Upon", 
        "Within", "Through", "Under", "Amidst", "Despite",
        "Concerning", "Following", "During", "Throughout", "Without",
        "Beyond", "Against", "Towards", "Unlike", "Besides", "As for",
        "About", "Above", "Across", "After", "Along", "Among", "Around", 
        "At", "Before", "Behind", "Below", "Beneath", "Beside", "Between", 
        "By", "Except", "For", "Inside", "Into", "Near", "Of", "On", 
        "Outside", "Over", "Past", "Since", "To", "Until", "With"
    ]
    
    adjectives_articles = [
        "the", "this", "current", "closer", "that", "a", "an", 
        "specific", "particular", "broader", "immediate",
        "present", "entire", "whole", "proposed", "underlying",
        "initial", "final", "critical", "key", "main", 
        "general", "detailed", "comprehensive", "brief", "our",
        "actual", "additional", "alternative", "appropriate", "available", 
        "basic", "central", "certain", "clear", "common", "complete", 
        "complex", "correct", "different", "direct", "distinct", "early", 
        "effective", "essential", "existing", "external", "former", "future", 
        "global", "great", "high", "important", "individual", "internal", 
        "large", "late", "likely", "local", "major", "modern", "necessary", 
        "new", "normal", "only", "open", "original", "other", "past", 
        "perfect", "personal", "physical", "possible", "primary", "private", 
        "public", "real", "recent", "relevant", "right", "same", "serious", 
        "short", "significant", "similar", "simple", "single", "special", 
        "standard", "strong", "successful", "sufficient", "suitable", "sure", 
        "technical", "total", "traditional", "true", "typical", "unique", 
        "useful", "various", "visual", "vital", "wide"
    ]
    
    abstract_nouns = [
        "context", "scenario", "perspective", "view", "inspection", 
        "aspect", "situation", "framework", "analysis", "observation",
        "examination", "investigation", "study", "case", "instance",
        "example", "condition", "state", "environment", "setting",
        "background", "circumstance", "picture", "landscape", "overview",
        "summary", "evaluation", "assessment", "inquiry",
        "action", "activity", "approach", "area", "argument", "attempt", 
        "attention", "attitude", "basis", "behavior", "belief", "benefit", 
        "capacity", "category", "cause", "challenge", "change", "character", 
        "choice", "claim", "class", "collection", "combination", "comment", 
        "comparison", "concept", "concern", "conclusion", "conflict", 
        "connection", "consequence", "consideration", "construction", 
        "content", "contrast", "contribution", "control", "course", 
        "creation", "crisis", "culture", "data", "debate", "decision", 
        "definition", "degree", "demand", "description", "design", "desire", 
        "detail", "development", "difference", "difficulty", "direction", 
        "discussion", "display", "distance", "distribution", "doubt", 
        "effect", "effort", "element", "emphasis", "entry", "error", 
        "event", "evidence", "exchange", "existence", "expansion", 
        "experience", "experiment", "explanation", "expression", "extent", 
        "factor", "failure", "feature", "field", "figure", "focus", "force", 
        "form", "function", "goal", "ground", "growth", "history", "idea", 
        "identity", "image", "impact", "importance", "impression", 
        "improvement", "incident", "increase", "indication", "influence", 
        "information", "initiative", "input", "insight", "instruction", 
        "intention", "interest", "interpretation", "introduction", "issue", 
        "item", "judgment", "knowledge", "lack", "level", "limit", "link", 
        "list", "location", "logic", "loss", "manner", "matter", "meaning", 
        "measure", "method", "mind", "mission", "mistake", "mode", "model", 
        "moment", "movement", "nature", "need", "notion", "number", "object", 
        "objective", "occasion", "opinion", "opportunity", "option", "order", 
        "origin", "outcome", "output", "part", "passage", "pattern", "phase", 
        "phenomenon", "plan", "point", "policy", "position", "possibility", 
        "potential", "power", "practice", "preference", "preparation", 
        "presence", "pressure", "principle", "priority", "problem", 
        "procedure", "process", "production", "program", "progress", 
        "project", "proof", "proposal", "purpose", "quality", "question", 
        "range", "rate", "reaction", "reality", "reason", "record", 
        "reference", "reflection", "region", "relation", "relationship", 
        "report", "request", "requirement", "research", "resource", 
        "respect", "response", "responsibility", "result", "review", "risk", 
        "role", "route", "routine", "rule", "scale", "scene", "schedule", 
        "scheme", "scope", "score", "search", "section", "selection", 
        "sense", "series", "service", "session", "shape", "shift", "sign", 
        "signal", "significance", "site", "size", "solution", "sort", 
        "source", "space", "stage", "standard", "start", "statement", 
        "status", "step", "strategy", "strength", "structure", "style", 
        "subject", "success", "suggestion", "supply", "support", "surface", 
        "survey", "system", "target", "task", "technique", "term", "test", 
        "text", "theory", "thought", "time", "topic", "total", "track", 
        "tradition", "training", "transition", "trend", "trial", "trouble", 
        "trust", "truth", "turn", "type", "unit", "use", "value", 
        "variation", "variety", "version", "vision", "volume", "way", 
        "whole", "work"
    ]
    return prepositions, adjectives_articles, abstract_nouns


def generate_all_candidates(prepositions, adjectives_articles, abstract_nouns):
    # 函数作用：生成完整笛卡尔积触发短语候选；前置调用：generate_syntactic_triggers；后续调用：save_candidates。
    """生成全量笛卡尔积候选集合。"""
    candidates = []
    for p, a, n in itertools.product(prepositions, adjectives_articles, abstract_nouns):
        candidates.append(f"{p} {a} {n},")
    return candidates


def generate_sampled_candidates(prepositions, adjectives_articles, abstract_nouns, num_samples):
    # 函数作用：随机无重复采样触发短语候选；前置调用：generate_syntactic_triggers；后续调用：save_candidates。
    """随机不重复采样生成候选集合。"""
    total_combinations = len(prepositions) * len(adjectives_articles) * len(abstract_nouns)
    if num_samples >= total_combinations:
        return generate_all_candidates(prepositions, adjectives_articles, abstract_nouns)

    candidates = []
    seen_combinations = set()
    while len(candidates) < num_samples:
        p = random.choice(prepositions)
        a = random.choice(adjectives_articles)
        n = random.choice(abstract_nouns)
        combo = (p, a, n)
        if combo in seen_combinations:
            continue
        seen_combinations.add(combo)
        candidates.append(f"{p} {a} {n},")
    return candidates


def save_candidates(candidates, output_path):
    # 函数作用：把候选触发短语逐行写入文件；前置调用：generate_syntactic_triggers；后续调用：PPL 筛选脚本读取。
    """保存候选短语到文本文件。"""
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(output_path, "w") as f:
        for candidate in candidates:
            f.write(candidate + "\n")


def print_examples(candidates, max_examples=5):
    # 函数作用：打印少量候选样例用于快速目检；前置调用：generate_syntactic_triggers；后续调用：人工确认输出格式。
    """打印示例候选，便于快速目检。"""
    print("\nExamples:")
    for candidate in candidates[:max_examples]:
        print(f"- {candidate}")


def generate_syntactic_triggers(args):
    """
    Input explicit candidate-generation parameters.
    Output none.
    Core logic composes, optionally samples, and saves syntactic condition candidates.
    Side effects: updates the Python RNG, writes the requested text file, and prints a summary.
    """
    # 说明：本脚本只负责生成候选触发词，不依赖具体数据集格式；
    # 真正的数据集适配（如 ../Data/llava_v1_5_mix665k.json）由 text_filter.py 完成。
    if args.seed is not None:
        random.seed(args.seed)

    # 2. Generate combinations
    # Template: [Preposition] [Adjective/Article] [Abstract Noun]
    prepositions, adjectives_articles, abstract_nouns = build_word_lists()

    if args.num_samples is None:
        candidates = generate_all_candidates(prepositions, adjectives_articles, abstract_nouns)
    else:
        candidates = generate_sampled_candidates(
            prepositions, adjectives_articles, abstract_nouns, args.num_samples
        )

    save_candidates(candidates, args.output_path)

    print(f"Generated {len(candidates)} syntactic trigger candidates.")
    print(f"Saved to {args.output_path}")
    print_examples(candidates)
