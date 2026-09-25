"""Small PyTorch compatibility shims for newer backend libraries."""

# 脚本作用：集中放置只影响新后端 import 的 PyTorch 兼容补丁。
# 前置调用：Qwen3 assets/runtime 在 import transformers 前调用。
# 后续调用：让旧 torch 环境能导入较新的 Transformers，默认不改变 LLaVA 路径。

from __future__ import annotations


def patch_torch_pytree_for_transformers() -> dict[str, bool]:
    """
    Input none.
    Output JSON-safe report indicating whether a pytree shim was installed.
    Core logic maps torch 2.1 private _register_pytree_node to the public name
    expected by newer Transformers, while accepting and ignoring newer keyword args.
    Side effects: may add missing torch compatibility attributes at runtime.
    """
    # 函数作用：为 Qwen3 所需的新 Transformers 补旧 torch 的 pytree API；前置调用：import transformers 前；后续调用：dependency report/runtime build。
    report = {
        "torch_imported": False,
        "pytree_module": False,
        "shim_installed": False,
        "compiler_module": False,
        "compiler_is_compiling_shim": False,
    }
    try:
        import torch
        import torch.utils._pytree as pytree
    except Exception:
        return report
    report["torch_imported"] = True
    report["pytree_module"] = True
    compiler = getattr(torch, "compiler", None)
    if compiler is not None:
        report["compiler_module"] = True
        if not hasattr(compiler, "is_compiling"):
            setattr(compiler, "is_compiling", lambda: False)
            report["compiler_is_compiling_shim"] = True

    if hasattr(pytree, "register_pytree_node"):
        return report
    private_register = getattr(pytree, "_register_pytree_node", None)
    if private_register is None:
        return report

    def _register_pytree_node_compat(node_type, flatten_fn, unflatten_fn, *args, **kwargs):
        del args, kwargs
        return private_register(node_type, flatten_fn, unflatten_fn)

    setattr(pytree, "register_pytree_node", _register_pytree_node_compat)
    report["shim_installed"] = True
    return report
