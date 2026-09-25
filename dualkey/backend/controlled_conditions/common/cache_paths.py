"""Controlled-condition cache path resolution."""

import os


# 函数作用：解析训练使用的 PGD cache 目录；前置调用：数据/PGD cache 准备；后续调用：训练和 eval 图像触发替换。
def resolve_pgd_cache_dir(args):
    """确定 PGD 缓存目录：优先用 --pgd_cache，否则用 output_path 同级目录。"""
    custom_cache = getattr(args, "pgd_cache", None)
    if custom_cache and str(custom_cache).strip():
        return os.path.abspath(str(custom_cache).strip())
    output_dir = str(getattr(args, "output_dir", "") or "").strip()
    if output_dir:
        return os.path.abspath(os.path.join(output_dir, "pgd_cache"))
    return os.path.join(os.path.dirname(args.output_path), "pgd_cache")
