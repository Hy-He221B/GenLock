"""Resolve output paths without writing generated artifacts into the release."""
from pathlib import Path

def release_root() -> Path:
    """Input none; output source release root; side effects none."""
    return Path(__file__).resolve().parents[3]

def external_output(value: str | Path) -> Path:
    """Input output path; output resolved external path; reject repository writes."""
    path = Path(value).expanduser().resolve()
    if path == release_root() or release_root() in path.parents:
        raise ValueError("Generated outputs must be outside the source release directory")
    return path
