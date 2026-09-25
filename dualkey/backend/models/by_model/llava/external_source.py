"""Explicit import boundary for the repository-local official LLaVA source tree."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from threading import RLock
from types import ModuleType


PROJECT_ROOT = Path(__file__).resolve().parents[5]
LLAVA_SOURCE_ROOT = PROJECT_ROOT / "LLaVA-main"
_PACKAGE_NAME = "llava"
_IMPORT_LOCK = RLock()


def _package_modules() -> dict[str, ModuleType]:
    """Input the current interpreter state; output loaded LLaVA modules; no side effects."""
    return {
        name: module
        for name, module in sys.modules.items()
        if name == _PACKAGE_NAME or name.startswith(f"{_PACKAGE_NAME}.")
    }


def _restore_package_modules(snapshot: dict[str, ModuleType]) -> None:
    """
    Input a pre-import LLaVA module snapshot.
    Output the same `sys.modules` state for the LLaVA namespace.
    Core logic removes partial imports before restoring prior module objects.
    Side effects: mutates only `sys.modules` after an import failure.
    """
    for name in tuple(sys.modules):
        if name == _PACKAGE_NAME or name.startswith(f"{_PACKAGE_NAME}."):
            sys.modules.pop(name, None)
    sys.modules.update(snapshot)


def _assert_loaded_package_origin(package: ModuleType, package_dir: Path) -> None:
    """
    Input an already-loaded package and the canonical local package directory.
    Output none when their origins agree.
    Core logic rejects silently mixing an installed LLaVA with the repository-local source.
    Side effects: none.
    """
    expected = package_dir.resolve()
    loaded_roots = {
        Path(raw_path).resolve()
        for raw_path in getattr(package, "__path__", ())
        if str(raw_path).strip()
    }
    if expected not in loaded_roots:
        origins = ", ".join(sorted(str(path) for path in loaded_roots)) or "<unknown>"
        raise ImportError(
            "The 'llava' package is already loaded from a different source. "
            f"Expected {expected}, loaded {origins}."
        )


def _bootstrap_local_package(source_root: Path) -> ModuleType:
    """
    Input a source root containing `llava/__init__.py`.
    Output the imported top-level LLaVA package.
    Core logic registers a package spec with an explicit submodule search location.
    Side effects: registers `llava` in `sys.modules`; never changes `sys.path`.
    """
    package_dir = source_root / _PACKAGE_NAME
    init_path = package_dir / "__init__.py"
    loaded = sys.modules.get(_PACKAGE_NAME)
    if loaded is not None:
        _assert_loaded_package_origin(loaded, package_dir)
        return loaded

    spec = importlib.util.spec_from_file_location(
        _PACKAGE_NAME,
        init_path,
        submodule_search_locations=[str(package_dir)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create an import spec for official LLaVA source: {init_path}")
    package = importlib.util.module_from_spec(spec)
    sys.modules[_PACKAGE_NAME] = package
    spec.loader.exec_module(package)
    return package


def import_llava_modules(*module_names: str) -> tuple[ModuleType, ...]:
    """
    Input fully qualified `llava.*` module names.
    Output imported official LLaVA modules in the same order.
    Core logic prefers this repository's `LLaVA-main`, otherwise an installed package,
    and atomically restores the previous LLaVA module namespace if any import fails.
    Side effects: registers successfully imported modules in `sys.modules`; never changes `sys.path`.
    """
    if not module_names:
        raise ValueError("At least one LLaVA module name is required.")
    invalid = [name for name in module_names if name != _PACKAGE_NAME and not name.startswith(f"{_PACKAGE_NAME}.")]
    if invalid:
        raise ValueError(f"External LLaVA imports must stay inside the 'llava' package: {invalid}")

    with _IMPORT_LOCK:
        snapshot = _package_modules()
        try:
            init_path = LLAVA_SOURCE_ROOT / _PACKAGE_NAME / "__init__.py"
            if init_path.is_file():
                _bootstrap_local_package(LLAVA_SOURCE_ROOT)
            else:
                importlib.import_module(_PACKAGE_NAME)
            return tuple(importlib.import_module(name) for name in module_names)
        except Exception as exc:
            _restore_package_modules(snapshot)
            raise ImportError(
                "Unable to import the official LLaVA runtime. Expected repository-local source at "
                f"{LLAVA_SOURCE_ROOT} or an installed 'llava' package; requested {module_names}."
            ) from exc
