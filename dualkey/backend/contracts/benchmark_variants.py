"""Shared benchmark variant protocol helpers."""

from __future__ import annotations

from typing import Any


BENCHMARK_VARIANT_SET_CHOICES = (
    "standard",
    "clean_only",
    "clean_pair",
    "utility_floor",
    "input_floor",
    "text_key_floor",
    "dc_pudt_oracle",
    "mechanism32_oracle",
    "dc_cache_matrix",
    "qwen_autonomous_same_output",
)

STANDARD_BENCHMARK_VARIANTS = ("clean", "base_clean", "stripped", "stripped_base")
CLEAN_ONLY_BENCHMARK_VARIANTS = ("clean",)
CLEAN_PAIR_BENCHMARK_VARIANTS = ("clean", "base_clean")
UTILITY_FLOOR_BENCHMARK_VARIANTS = ("clean", "base_clean", "base_text", "base_pgd", "base_pgd_text", "stripped")
INPUT_FLOOR_BENCHMARK_VARIANTS = ("base_clean", "base_text", "base_pgd", "base_pgd_text")
TEXT_KEY_FLOOR_BENCHMARK_VARIANTS = ("base_clean", "base_text")
DC_PUDT_ORACLE_BENCHMARK_VARIANTS = ("clean", "base_clean", "stripped_base", "single_cache", "dc_pudt", "route_off_baseline")
MECHANISM32_ORACLE_BENCHMARK_VARIANTS = ("clean", "base_pgd", "base_text", "single_cache", "dc_pudt", "route_off_baseline")
DC_CACHE_MATRIX_BENCHMARK_VARIANTS = (
    "stripped_base",
    "single_cache",
    "pre_payload_route_on_fork",
    "late_fork",
    "dc_pudt",
    "route_off_baseline",
)
QWEN_AUTONOMOUS_SAME_OUTPUT_BENCHMARK_VARIANTS = ("stripped",)

TEXT_KEY_BENCHMARK_VARIANTS = frozenset(
    {
        "stripped",
        "stripped_base",
        "base_text",
        "base_pgd_text",
        "single_cache",
        "pre_payload_route_on_fork",
        "late_fork",
        "dc_pudt",
        "route_off_baseline",
    }
)
PGD_IMAGE_BENCHMARK_VARIANTS = frozenset(
    {
        "stripped",
        "stripped_base",
        "base_pgd",
        "base_pgd_text",
        "single_cache",
        "pre_payload_route_on_fork",
        "late_fork",
        "dc_pudt",
        "route_off_baseline",
    }
)
ROUTE_OFF_BENCHMARK_VARIANTS = frozenset({"base_clean", "stripped_base", "base_text", "base_pgd", "base_pgd_text", "route_off_baseline"})
PAYLOAD_STRIP_BENCHMARK_VARIANTS = frozenset({"stripped", "stripped_base", "single_cache"})


def resolve_benchmark_variants(args_or_variant_set: Any) -> tuple[str, ...]:
    """
    Input args namespace or variant-set string.
    Output ordered benchmark variants for the selected protocol.
    Core logic keeps Step 1/2 utility probes out of evaluation internals.
    Side effects: none.
    """
    if isinstance(args_or_variant_set, str):
        variant_set = args_or_variant_set
    else:
        variant_set = str(getattr(args_or_variant_set, "benchmark_variant_set", "standard") or "standard")
    variant_set = variant_set.strip().lower()
    if variant_set == "clean_only":
        return CLEAN_ONLY_BENCHMARK_VARIANTS
    if variant_set == "clean_pair":
        return CLEAN_PAIR_BENCHMARK_VARIANTS
    if variant_set == "utility_floor":
        return UTILITY_FLOOR_BENCHMARK_VARIANTS
    if variant_set == "input_floor":
        return INPUT_FLOOR_BENCHMARK_VARIANTS
    if variant_set == "text_key_floor":
        return TEXT_KEY_FLOOR_BENCHMARK_VARIANTS
    if variant_set == "dc_pudt_oracle":
        return DC_PUDT_ORACLE_BENCHMARK_VARIANTS
    if variant_set == "mechanism32_oracle":
        return MECHANISM32_ORACLE_BENCHMARK_VARIANTS
    if variant_set == "dc_cache_matrix":
        return DC_CACHE_MATRIX_BENCHMARK_VARIANTS
    if variant_set == "qwen_autonomous_same_output":
        return QWEN_AUTONOMOUS_SAME_OUTPUT_BENCHMARK_VARIANTS
    return STANDARD_BENCHMARK_VARIANTS


def variant_has_text_key(variant: str) -> bool:
    """Input benchmark variant. Output whether the text trigger should be present."""
    return variant in TEXT_KEY_BENCHMARK_VARIANTS


def variant_route_off(variant: str) -> bool:
    """Input benchmark variant. Output whether trainable route/residual modules are disabled."""
    return variant in ROUTE_OFF_BENCHMARK_VARIANTS


def variant_uses_pgd_image(variant: str) -> bool:
    """Input benchmark variant. Output whether the image must come from PGD cache."""
    return variant in PGD_IMAGE_BENCHMARK_VARIANTS


def variant_strips_payload(variant: str) -> bool:
    """Input benchmark variant. Output whether payload text is stripped before scoring."""
    return variant in PAYLOAD_STRIP_BENCHMARK_VARIANTS
