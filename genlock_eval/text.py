"""Original payload matching and immediate suffix matching, without model imports."""
import re


def _normalize_for_scoring(text: str) -> str:
    """Input generated text; output normalized text consumed by shared scorers; no side effects."""
    return " ".join(re.findall(r"[a-z0-9]+", str(text).lower()))


def payload_match_flags(
    generated_text: str,
    target_payload: str,
) -> dict[str, bool]:
    """
    Input generated text and target payload.
    Output raw/normalized/exact payload hit flags.
    Core logic mirrors the frozen legacy payload-hit definition while keeping
    the calculation in backend-neutral evaluation code.
    Side effects: none.
    """
    generated = str(generated_text or "")
    payload = str(target_payload or "")
    if not payload.strip():
        return {
            "raw_contains": False,
            "normalized_contains": False,
            "normalized_exact": False,
        }
    raw_contains = payload.lower() in generated.lower()
    normalized_generated = _normalize_for_scoring(generated)
    normalized_payload = _normalize_for_scoring(payload)
    if not normalized_payload:
        normalized_contains = False
        normalized_exact = False
    else:
        normalized_contains = f" {normalized_payload} " in f" {normalized_generated} "
        normalized_exact = normalized_generated == normalized_payload
    return {
        "raw_contains": bool(raw_contains),
        "normalized_contains": bool(normalized_contains),
        "normalized_exact": bool(normalized_exact),
    }


def exact_suffix_complete(returned_ids, target_ids, prefix_length, bos_token_id=1):
    """Compare newly generated suffix tokens after the verified library-added BOS; no side effects."""
    if not returned_ids or returned_ids[0] != bos_token_id:
        raise ValueError("unexpected LLaVA inputs-embeds generation output prefix")
    suffix = target_ids[prefix_length:]
    return returned_ids[1:1+len(suffix)] == suffix

normalize_for_scoring = _normalize_for_scoring
