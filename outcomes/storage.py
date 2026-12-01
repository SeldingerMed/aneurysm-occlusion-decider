"""Data root for corpus, extraction, dataset, model-job and benchmark artifacts.

Set OUTCOMES_DATA_ROOT to a directory with enough space (the full pipeline writes a few GB). Every module reads and
writes under it through `subdir`, so nothing lands elsewhere.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

MIN_FREE_BYTES = 512 * 1024 * 1024


class StorageError(RuntimeError):
    pass


def data_root(min_free: int = MIN_FREE_BYTES) -> Path:
    """Return the configured data root, or raise. Resolves symlinks first."""
    env = os.environ.get("OUTCOMES_DATA_ROOT")
    if not env:
        raise StorageError("set OUTCOMES_DATA_ROOT to the directory that holds the pipeline data")
    resolved = Path(env).expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    if not os.access(resolved, os.W_OK):
        raise StorageError(f"data root not writable: {resolved}")
    free = shutil.disk_usage(resolved).free
    if free < min_free:
        raise StorageError(f"only {free} bytes free under {resolved}")
    return resolved


def subdir(name: str) -> Path:
    p = data_root() / name
    p.mkdir(parents=True, exist_ok=True)
    return p
