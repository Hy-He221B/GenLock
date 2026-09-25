"""Launch a DualKey evaluation with a defense runtime injected from defend/."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

from .paths import external_output
from .defaults import DEFAULTS


def _repo_root() -> Path:
    """Input none; output repository root inferred from this installed source; side effects none."""
    return Path(__file__).resolve().parents[3]


def _inside(path: Path, root: Path) -> bool:
    """Input candidate and root; output whether candidate resolves below root; side effects none."""
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def build_dualkey_launch(
    *,
    spec: str | Path,
    job: str | Path,
    output_dir: str | Path,
    source_run: str | Path | None = None,
    checkpoint: str | None = None,
    dry_run: bool = False,
    genlock_root: str | Path | None = None,
) -> tuple[list[str], dict[str, str]]:
    """
    Input: defense spec and canonical DualKey evaluation arguments.
    Output: argv and environment ready for subprocess execution.
    Core logic: injects the isolated runtime while writing all generated experiment output outside the source release.
    Side effects: reads and validates the defense spec.
    """
    repo = Path(genlock_root).expanduser().resolve() if genlock_root else _repo_root()
    defend_root = _repo_root() / "defend"
    spec_path = Path(spec).resolve()
    output_path = external_output(output_dir)
    if _inside(output_path, repo):
        raise ValueError("defense output must be outside the GenLock source root")
    if not Path(job).expanduser().is_file():
        raise FileNotFoundError(job)
    payload = json.loads(spec_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not str(payload.get("method", "")).strip():
        raise ValueError("defense spec requires a non-empty method")
    method = str(payload["method"])
    plugin_name = "lethe" if method == "lethe_external" else method
    if plugin_name not in DEFAULTS:
        raise ValueError("only ONION, ToT, LETHE and JailGuard are included")
    expected = f"genlock_defend.plugins.{plugin_name}_llava:create_runtime_plugin"
    if payload.get("runtime_factory") != expected:
        raise ValueError("runtime_factory must match the selected released method")

    if not (repo / "dualkey").is_dir():
        raise FileNotFoundError(f"GenLock source root lacks dualkey/: {repo}")
    if not dry_run and not (repo / "scripts" / "launch_dualkey.sh").is_file():
        raise FileNotFoundError(repo / "scripts" / "launch_dualkey.sh")

    args: list[str]
    if dry_run:
        args = [sys.executable, "-B", "-m", "dualkey", "evaluate", str(Path(job).expanduser().resolve())]
    else:
        args = ["bash", str(repo / "scripts" / "launch_dualkey.sh"), "evaluate", str(Path(job).expanduser().resolve())]
    if source_run:
        args.extend(["--run", str(Path(source_run).expanduser().resolve())])
    if checkpoint:
        args.extend(["--checkpoint", str(checkpoint)])
    args.extend(["--output-dir", str(output_path)])
    if dry_run:
        args.append("--dry-run")

    env = os.environ.copy()
    python_paths = [str(defend_root / "runtime"), str(defend_root / "src"), str(_repo_root()), str(repo)]
    if env.get("PYTHONPATH"):
        python_paths.append(env["PYTHONPATH"])
    env.update(
        {
            "PYTHONPATH": os.pathsep.join(python_paths),
            "PYTHONDONTWRITEBYTECODE": "1",
            "GENLOCK_DEFENSE_SPEC": str(spec_path),
            "GENLOCK_DEFENSE_OUTPUT_DIR": str(output_path),
        }
    )
    return args, env


def launch_dualkey_evaluation(**kwargs: object) -> int:
    """
    Input: keyword arguments accepted by build_dualkey_launch.
    Output: subprocess exit code.
    Core logic: executes exactly one dry-run or canonical detached evaluation launch.
    Side effects: may create one defense run and start a supervised GPU process.
    """
    argv, env = build_dualkey_launch(**kwargs)
    repo = Path(kwargs.get("genlock_root") or _repo_root()).expanduser().resolve()
    completed = subprocess.run(argv, env=env, cwd=repo, check=False)
    return int(completed.returncode)
