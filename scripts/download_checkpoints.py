#!/usr/bin/env python3
"""Download and verify one GenLock checkpoint bundle; Python standard library only."""

import argparse
import hashlib
from pathlib import Path
import re
import shutil
import stat
import tempfile
import time
from urllib.request import Request, urlopen
import zipfile


REPO_ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = REPO_ROOT / "assets" / "checkpoints"
BASE_URL = (
    "https://anonymous.4open.science/api/repo/GenLock-16E7/file/"
    "assets/checkpoints/"
)
BACKENDS = ("llava15", "minigptv2", "otter", "onevision", "qwen25vl")
CHUNK_SIZE = 1024 * 1024


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(name, work_dir, asset_dir):
    local = asset_dir / name
    if local.is_file():
        return local
    target = work_dir / name
    print(f"Downloading {name} ...", flush=True)
    request = Request(BASE_URL + name, headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=90) as response, target.open("wb") as output:
                shutil.copyfileobj(response, output, CHUNK_SIZE)
            return target
        except OSError:
            if attempt == 2:
                raise
            print(f"Retrying {name} ...", flush=True)
            time.sleep(attempt + 1)


def read_checksums(path):
    checksums = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(r"([0-9a-fA-F]{64})  ([A-Za-z0-9._-]+)", line)
        if not match or match[2] in checksums:
            raise ValueError("Invalid or duplicate entry in SHA256SUMS")
        checksums[match[2]] = match[1].lower()
    return checksums


def verify(path, checksums):
    expected = checksums.get(path.name)
    if expected is None:
        raise ValueError(f"SHA256SUMS has no entry for {path.name}")
    if sha256(path) != expected:
        raise ValueError(f"SHA256 mismatch: {path.name}; download is corrupt or incomplete")


def prepare_archive(backend, work_dir, asset_dir, checksums, archive_name=None):
    name = archive_name or f"genlock-{backend}-checkpoints.zip"
    parts = sorted(key for key in checksums
                   if re.fullmatch(re.escape(name) + r"\.\d{3}", key))
    if not parts:
        archive = fetch(name, work_dir, asset_dir)
        verify(archive, checksums)
        return archive
    expected_parts = [f"{name}.{index:03d}" for index in range(1, len(parts) + 1)]
    if parts != expected_parts:
        raise ValueError(f"Missing or nonconsecutive parts for {name}")
    archive = work_dir / name
    with archive.open("wb") as output:
        for part_name in parts:
            piece = fetch(part_name, work_dir, asset_dir)
            verify(piece, checksums)
            with piece.open("rb") as source:
                shutil.copyfileobj(source, output, CHUNK_SIZE)
    verify(archive, checksums)
    return archive


def install_archive(archive, backend, output_dir, work_dir, filenames=None):
    if filenames is None:
        filenames = {"checkpoint.pt", "visual_key.pt", "text_pair.json"}
        if backend == "qwen25vl":
            filenames.add("pgd_key_generator.pt")
    expected = {f"checkpoints/{backend}/{name}" for name in filenames}
    allowed_dirs = {"checkpoints/", f"checkpoints/{backend}/"}
    staged = work_dir / "extracted"
    with zipfile.ZipFile(archive) as bundle:
        members = bundle.infolist()
        names = [member.filename for member in members]
        files = {member.filename for member in members if not member.is_dir()}
        if len(names) != len(set(names)) or files != expected:
            raise ValueError("Archive contains unexpected, duplicate, or missing files")
        for member in members:
            if member.is_dir():
                if member.filename not in allowed_dirs:
                    raise ValueError("Archive contains an unexpected directory")
                continue
            mode = stat.S_IFMT(member.external_attr >> 16)
            if mode not in (0, stat.S_IFREG) or member.flag_bits & 1:
                raise ValueError("Archive contains a non-regular or encrypted file")
        # Validate every member before extraction; reading each file checks its CRC.
        for name in sorted(expected):
            target = staged / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(name) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output, CHUNK_SIZE)

    output_dir = output_dir.resolve()
    targets = []
    for name in sorted(expected):
        destination = output_dir / name
        if any(path.is_symlink() for path in (
            output_dir / "checkpoints", destination.parent, destination
        )):
            raise ValueError(f"Refusing to install through a symlink: {destination}")
        if destination.exists():
            if not destination.is_file() or sha256(destination) != sha256(staged / name):
                raise ValueError(f"Existing file differs; move it aside first: {destination}")
        else:
            targets.append((staged / name, destination))
    # Check all existing files first; never silently replace a different checkpoint.
    for source, destination in targets:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as source_file, destination.open("xb") as output:
            shutil.copyfileobj(source_file, output, CHUNK_SIZE)
    print(f"Verified checkpoint bundle: {output_dir / 'checkpoints' / backend}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=BACKENDS)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT)
    args = parser.parse_args()
    try:
        with tempfile.TemporaryDirectory(prefix="genlock-download-") as directory:
            work_dir = Path(directory)
            checksums = read_checksums(fetch("SHA256SUMS", work_dir, ASSET_DIR))
            archive = prepare_archive(args.backend, work_dir, ASSET_DIR, checksums)
            install_archive(archive, args.backend, args.output_dir, work_dir)
            if args.backend == "otter":
                print("Installing Otter's required clean-SFT weights ...", flush=True)
                archive = prepare_archive(
                    "otter", work_dir, ASSET_DIR, checksums,
                    archive_name="genlock-otter-clean-sft.zip",
                )
                install_archive(archive, "otter", args.output_dir, work_dir,
                                filenames={"clean_sft.pt"})
    except (OSError, ValueError, zipfile.BadZipFile, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
