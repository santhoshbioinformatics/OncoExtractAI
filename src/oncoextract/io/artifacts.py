"""Publish new artifacts without replacing an existing file."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def stage_new_artifact(target: Path) -> Iterator[Path]:
    """Yield a private staging path and link it into place exclusively on success."""
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(dir=target.parent)
    os.close(descriptor)
    staged = Path(name)
    try:
        yield staged
        os.link(staged, target)
    finally:
        staged.unlink(missing_ok=True)


def write_text_once(target: Path, content: str) -> None:
    """Write UTF-8 text once, allowing an existing byte-identical result."""
    encoded = content.encode("utf-8")
    try:
        with stage_new_artifact(target) as staged:
            staged.write_bytes(encoded)
    except FileExistsError:
        if target.read_bytes() != encoded:
            raise
