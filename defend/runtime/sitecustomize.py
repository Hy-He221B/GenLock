"""Activate defense hooks only when GENLOCK_DEFENSE_SPEC is explicitly set."""

from __future__ import annotations

import os
from pathlib import Path


if os.environ.get("GENLOCK_DEFENSE_SPEC", "").strip():
    # Python normally prints and suppresses sitecustomize import failures.  A
    # defense experiment must instead stop before an undefended evaluator can
    # continue under a misleading successful exit code.
    try:
        spec_path = Path(os.environ["GENLOCK_DEFENSE_SPEC"]).resolve()
        if not spec_path.is_file():
            raise FileNotFoundError(spec_path)
        from genlock_defend.runtime_patch import (
            _enable_backend_matched_record_protocols,
            install_runtime_patch,
        )

        # Launcher-side config resolution happens before a GPU is allocated.
        # Apply the small Table-1 parser compatibility there, while keeping all
        # model/generation hooks restricted to the allocated evaluation child.
        _enable_backend_matched_record_protocols()
        if (
            os.environ.get("DUALKEY_PRESERVE_CUDA_VISIBLE_DEVICES", "").strip() == "1"
            and os.environ.get("DUALKEY_ALLOCATED_PHYSICAL_DEVICES", "").strip()
        ):
            install_runtime_patch()
    except BaseException:
        import sys
        import traceback

        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        os._exit(78)
