"""Shared helpers for tests that read the committed production artifacts.

Kept out of ``conftest.py`` so the test modules can import them by name
without importing a conftest module directly.
"""

import hashlib
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_lfs_pointer(path: Path) -> bool:
    with path.open("rb") as handle:
        return handle.read(len(LFS_POINTER_PREFIX)) == LFS_POINTER_PREFIX


def load_torch_artifact(path: Path):
    """Load a checkpoint or graph, failing clearly on an unpulled LFS stub."""
    if is_lfs_pointer(path):
        pytest.fail(f"{path} is a Git LFS pointer, not artifact content", pytrace=False)
    return torch.load(path, map_location="cpu", weights_only=False)
