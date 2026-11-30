"""Check installed legacy records from temporary, read-only test inputs."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from oncoextract.config import Settings, get_settings
from oncoextract.review.service import ReviewService


def test_every_installed_legacy_review_loads_from_a_copy(tmp_path: Path) -> None:
    settings = get_settings()
    override = os.getenv("ONCOEXTRACT_SCHEMA_REVIEW_DIR")
    explicitly_configured = override is not None or "legacy_review_dir" in settings.model_fields_set
    if override is not None and not override.strip():
        pytest.fail("The configured schema review directory is empty.", pytrace=False)
    source = Path(override).expanduser() if override is not None else settings.legacy_review_dir
    try:
        files = sorted(path for path in source.iterdir() if path.suffix == ".json")
    except FileNotFoundError:
        files = []
    except OSError:
        pytest.fail("The legacy review directory could not be listed.", pytrace=False)
    if not files:
        if explicitly_configured:
            pytest.fail(
                "The configured legacy review directory contains no JSON files.", pytrace=False
            )
        pytest.skip(
            "Private legacy reviews are absent. Set ONCOEXTRACT_SCHEMA_REVIEW_DIR to check them."
        )

    failures: Counter[str] = Counter()
    with TemporaryDirectory(prefix="legacy-schema-", dir=tmp_path) as directory:
        copies = Path(directory)
        isolated = Settings(
            _env_file=None,
            work_root=tmp_path / "work",
            legacy_review_dir=copies,
            review_dir=tmp_path / "unused-working-reviews",
        )
        service = ReviewService(isolated)
        for path in files:
            try:
                if path.is_symlink() or not path.is_file():
                    failures["non-regular JSON path"] += 1
                    continue
                source_bytes = path.read_bytes()
                copy = copies / path.name
                copy.write_bytes(source_bytes)
                loaded = service.load(path.stem)
                if (
                    loaded is None
                    or loaded.sha256 != hashlib.sha256(source_bytes).hexdigest()
                    or loaded.state != json.loads(source_bytes)
                ):
                    failures["loaded snapshot differs from source copy"] += 1
                elif copy.read_bytes() != source_bytes:
                    failures["schema validation changed a review copy"] += 1
            except Exception:
                # Keep filenames, JSON and exception diagnostics out of test output.
                failures["copy or schema validation failed"] += 1

    if failures:
        counts = ", ".join(f"{count} {reason}" for reason, count in sorted(failures.items()))
        pytest.fail(
            f"Legacy schema check failed for {sum(failures.values())}/{len(files)} files ({counts}).",
            pytrace=False,
        )
