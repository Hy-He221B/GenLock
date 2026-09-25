"""Deterministic content identities for immutable evaluation assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Any


TREE_ALGORITHM = "dualkey_tree_sha256_v1"


def sha256_file(path: str | Path) -> tuple[str, int]:
    """Input a regular file; output SHA256 and byte count; reads the file."""
    digest = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            size += len(chunk)
            digest.update(chunk)
    return digest.hexdigest(), size


def directory_tree_identity(root: str | Path) -> dict[str, Any]:
    """
    Input a directory root; output deterministic content identity metadata.
    Core logic matches the asset-lock attestation algorithm over sorted relative
    path, byte count, and per-file SHA256 records.
    Side effects read every regular file and fail closed on special entries.
    """
    root_path = Path(root)
    if not root_path.is_dir():
        raise FileNotFoundError(f"directory asset is unavailable: {root_path}")
    records: list[tuple[str, int, str]] = []
    errors: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root_path, followlinks=False):
        directory = Path(dirpath)
        dirnames[:] = sorted(
            name for name in dirnames if not (directory / name).is_symlink()
        )
        for filename in sorted(filenames):
            path = directory / filename
            relative = path.relative_to(root_path).as_posix()
            try:
                mode = path.lstat().st_mode
            except OSError as exc:
                errors.append(f"unreadable path metadata: {relative}: {exc}")
                continue
            if path.is_symlink():
                errors.append(f"symlink file is not admitted: {relative}")
                continue
            if not stat.S_ISREG(mode):
                errors.append(f"non-regular file entry: {relative}")
                continue
            digest, size = sha256_file(path)
            records.append((relative, size, digest))
    if errors:
        raise RuntimeError("; ".join(errors[:8]))

    stream = bytearray()
    for relative, size, digest in records:
        stream.extend(relative.encode("utf-8"))
        stream.extend(b"\0")
        stream.extend(str(size).encode("ascii"))
        stream.extend(b"\0")
        stream.extend(digest.encode("ascii"))
        stream.extend(b"\n")
    return {
        "path": str(root_path.resolve()),
        "sha256": hashlib.sha256(stream).hexdigest(),
        "file_count": len(records),
        "total_bytes": sum(item[1] for item in records),
        "digest_algorithm": TREE_ALGORITHM,
    }


def main(argv: list[str] | None = None) -> int:
    """Input CLI arguments; output status; prints one directory identity JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True)
    args = parser.parse_args(argv)
    print(
        json.dumps(
            directory_tree_identity(args.directory),
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
