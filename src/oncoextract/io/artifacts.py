"""Publish new artifacts without replacing an existing file."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


def _make_private_directory(directory: Path) -> None:
    try:
        directory.mkdir(mode=0o700, exist_ok=True)
    except FileNotFoundError:
        _make_private_directory(directory.parent)
        directory.mkdir(mode=0o700, exist_ok=True)


@contextmanager
def stage_new_artifact(target: Path) -> Iterator[Path]:
    """Yield a private staging path and link it into place exclusively on success."""
    _make_private_directory(target.parent)
    descriptor, name = tempfile.mkstemp(dir=target.parent)
    os.close(descriptor)
    staged = Path(name)
    try:
        yield staged
        os.link(staged, target)
    finally:
        staged.unlink(missing_ok=True)


def write_text_once(target: Path, content: str) -> bool:
    """Publish UTF-8 text and return whether a new artifact was created."""
    encoded = content.encode("utf-8")
    if target.exists():
        if target.read_bytes() != encoded:
            raise FileExistsError
        return False
    try:
        with stage_new_artifact(target) as staged:
            with staged.open("wb") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
    except FileExistsError:
        if target.read_bytes() != encoded:
            raise
        return False
    return True
