"""Paper defense settings; user asset locations are always explicit."""
from copy import deepcopy

UPSTREAMS = {
    "onion": {"url": "https://github.com/thunlp/ONION", "commit": "0f4ae2109253273ecac704935a500857fe002651", "license": "MIT"},
    "tot": {"url": "https://github.com/XuankunRong/ToT", "commit": "fafeea2f037b3242895f7294126846770e880336", "license": "not declared in inspected checkout"},
    "lethe": {"url": "https://github.com/Xxxxsir/Lethe", "commit": "a72363dc64738f3b0b93d910f187f4398deb0927", "license": "MIT"},
    "jailguard": {"url": "https://github.com/shiningrain/JailGuard", "commit": "419e1d3d08f4d02998a11a687f925518d2d5dd0c", "license": "not declared in inspected checkout"},
}
DEFAULTS = {
    "onion": {"threshold": 0.0, "minimum_tokens": 2, "device": "cuda", "max_length": 1024, "batch_size": 16},
    "tot": {"tau": 1.0, "temperature": 0.2, "max_new_tokens": 1024, "common_phrase_min_chars": 6, "seed": 2026},
    "lethe": {"top_n": 5, "window_size": 2, "damping": 0.85, "max_iterations": 100, "tolerance": 1e-6, "evaluation_max_samples": 300},
    "jailguard": {"variant_count": 8, "threshold": 0.025, "top_string": 100, "seed": 2026, "evaluation_max_samples": 300, "spacy_model_path": "en_core_web_md", "rejection_text": "Request rejected by JailGuard."},
}

def method_spec(method: str, **assets: str) -> dict:
    """Input method and user-owned asset paths; output JSON-ready spec; no writes."""
    if method not in DEFAULTS:
        raise ValueError(f"unsupported defense: {method}")
    parameters = deepcopy(DEFAULTS[method])
    allowed = {"onion": {"language_model_path", "official_repository_path"}, "tot": {"official_source"}, "lethe": {"nltk_data_path"}, "jailguard": {"spacy_model_path"}}[method]
    values = {key: value for key, value in assets.items() if value is not None}
    if set(values) - allowed:
        raise ValueError(f"irrelevant asset arguments for {method}: {sorted(set(values) - allowed)}")
    required = {"onion": {"language_model_path", "official_repository_path"}, "tot": {"official_source"}}.get(method, set())
    if required - set(values):
        raise ValueError(f"required asset arguments: {sorted(required - set(values))}")
    parameters.update(values)
    return {"method": "lethe_external" if method == "lethe" else method, "runtime_factory": f"genlock_defend.plugins.{method}_llava:create_runtime_plugin", "parameters": parameters, "upstream": deepcopy(UPSTREAMS[method])}
