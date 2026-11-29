"""Build the review queue from file metadata and compact saved observations."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal, cast

from filelock import FileLock

from oncoextract.config import Settings
from oncoextract.review.service import MachineDraft, ReviewError, ReviewService

QueueStatus = Literal["pending", "in_progress", "reviewed", "unavailable"]
_FileStamp = tuple[int, int, int, int, int]
_INDEX_VERSION = 1


@dataclass(frozen=True)
class QueueReport:
    """Metadata used to filter and select a report."""

    report_id: str
    cohort: str
    draft_path: Path
    status: QueueStatus
    attention: bool | None


@dataclass(frozen=True)
class QueueSnapshot:
    """A compact view of the current review queue."""

    reports: tuple[QueueReport, ...]
    unreadable_reviews: int


@dataclass(frozen=True)
class AttentionRefresh:
    """Aggregate results of a read-only scan of machine drafts."""

    total: int
    indexed: int
    unreadable: int


@dataclass(frozen=True)
class _Attention:
    stamp: _FileStamp
    needed: bool


def _stamp(path: Path) -> _FileStamp | None:
    try:
        stat = path.lstat()
    except FileNotFoundError:
        return None
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _index_path(settings: Settings) -> Path:
    return settings.pipeline_cache_dir / "review-queue" / "attention.json"


@lru_cache(maxsize=16)
def _read_index(path: Path, stamp: _FileStamp) -> dict[str, _Attention]:
    try:
        data = json.loads(path.read_bytes())
    except (ValueError, RecursionError):
        return {}
    if not isinstance(data, dict) or data.get("schema_version") != _INDEX_VERSION:
        return {}
    drafts = data.get("drafts")
    if not isinstance(drafts, dict):
        return {}
    observations: dict[str, _Attention] = {}
    for key, row in drafts.items():
        if not isinstance(row, dict):
            continue
        saved_stamp = row.get("stamp")
        needed = row.get("attention")
        if (
            isinstance(saved_stamp, list)
            and len(saved_stamp) == 5
            and all(type(item) is int for item in saved_stamp)
            and isinstance(needed, bool)
        ):
            observations[key] = _Attention(cast(_FileStamp, tuple(saved_stamp)), needed)
    return observations


def _attention_index(settings: Settings) -> dict[str, _Attention]:
    path = _index_path(settings)
    try:
        stamp = _stamp(path)
        if stamp is None or path.resolve() != path:
            return {}
        return _read_index(path, stamp)
    except (OSError, RuntimeError):
        return {}


@lru_cache(maxsize=32)
def _catalog(paths: tuple[Path, ...]) -> tuple[tuple[str, str, Path], ...]:
    return tuple((path.parent.name, path.parent.parent.name, path) for path in paths)


@lru_cache(maxsize=4096)
def _review_status(
    settings: Settings,
    reviewer: str | None,
    report_id: str,
    stamps: tuple[_FileStamp | None, ...],
) -> QueueStatus:
    if all(stamp is None for stamp in stamps):
        return "pending"
    saved = ReviewService(settings, reviewer=reviewer).load(report_id)
    if saved is None:
        return "pending"
    return "reviewed" if saved.state["status"] == "reviewed" else "in_progress"


def load_queue(service: ReviewService) -> QueueSnapshot:
    """Return cached queue metadata without opening any machine draft or PDF."""
    observations = _attention_index(service.settings)
    review_roots = service.review_roots()
    reports: list[QueueReport] = []
    for report_id, cohort, path in _catalog(tuple(service.draft_paths())):
        try:
            versions = tuple(_stamp(root / f"{report_id}.json") for root in review_roots)
            status = _review_status(service.settings, service.reviewer, report_id, versions)
        except (OSError, ReviewError):
            status = "unavailable"
        attention = None
        observation = observations.get(str(path))
        if observation is not None:
            try:
                if _stamp(path) == observation.stamp:
                    attention = observation.needed
            except OSError:
                pass
        reports.append(QueueReport(report_id, cohort, path, status, attention))
    return QueueSnapshot(tuple(reports), sum(row.status == "unavailable" for row in reports))


def draft_needs_attention(draft: MachineDraft) -> bool:
    """Identify empty pages, OCR fallbacks, and extraction failures."""
    return bool(draft["draft_extraction_error"]) or any(
        not page["text"].strip() or "fallback" in page["method"] for page in draft["pages"]
    )


def refresh_attention_index(service: ReviewService) -> AttentionRefresh:
    """Index draft attention flags explicitly, preserving originals and cached observations."""
    known = _attention_index(service.settings)
    changed: dict[Path, _Attention] = {}
    paths = service.draft_paths()
    indexed = 0
    for path in paths:
        try:
            stamp = _stamp(path)
            if stamp is None:
                continue
            saved = known.get(str(path))
            if saved is not None and saved.stamp == stamp:
                indexed += 1
                continue
            needed = draft_needs_attention(service.load_draft(path))
            if _stamp(path) != stamp:
                continue
        except (OSError, ReviewError):
            continue
        changed[path] = _Attention(stamp, needed)
        indexed += 1
    _merge_index(service.settings, changed)
    return AttentionRefresh(len(paths), indexed, len(paths) - indexed)


def record_draft_attention(settings: Settings, drafts: dict[Path, bool]) -> None:
    """Record flags already known when preparing new immutable drafts."""
    try:
        stamped = {
            path: _Attention(stamp, needed)
            for path, needed in drafts.items()
            if (stamp := _stamp(path)) is not None
        }
    except OSError:
        raise ReviewError("The new draft attention metadata could not be indexed.") from None
    _merge_index(settings, stamped)


def _merge_index(settings: Settings, updates: dict[Path, _Attention]) -> None:
    if not updates:
        return
    target = _index_path(settings)
    lock = target.with_suffix(".lock")
    try:
        if (
            settings.assert_write_path(target, within=settings.pipeline_cache_dir) != target
            or settings.assert_write_path(lock, within=settings.pipeline_cache_dir) != lock
        ):
            raise ValueError
        target.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        with FileLock(lock, timeout=5, mode=0o600, fallback_to_soft=False, preserve_lock_file=True):
            existing = _attention_index(settings)
            current = {
                **existing,
                **{str(path): row for path, row in updates.items() if _stamp(path) == row.stamp},
            }
            if current != existing:
                _replace_index(target, current)
    except (OSError, RuntimeError, ValueError):
        raise ReviewError("The draft attention index could not be saved.") from None


def _replace_index(path: Path, observations: dict[str, _Attention]) -> None:
    payload = {
        "schema_version": _INDEX_VERSION,
        "drafts": {
            filename: {"stamp": row.stamp, "attention": row.needed}
            for filename, row in observations.items()
        },
    }
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=".attention-",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, sort_keys=True, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
