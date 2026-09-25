"""Small file helpers used by the unchanged metric dependency checks."""
import hashlib
from pathlib import Path


def sha256_file(path):
    """Hash one input file in blocks; return its hexadecimal digest without writes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
