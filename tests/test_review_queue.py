"""Check index invalidation, input preservation, and lazy queue loading."""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pymupdf
import pytest

from oncoextract.config import Settings
from oncoextract.pipeline.preparation import run_preparation
from oncoextract.review.queue import load_queue, record_draft_attention, refresh_attention_index
from oncoextract.review.service import (
    LoadedReview,
    MachineDraft,
    ReviewError,
    ReviewService,
    SourcePDF,
)


@pytest.fixture
def queue_service(tmp_path: Path) -> ReviewService:
    return ReviewService(
        Settings(
            _env_file=None,
            workspace_root=tmp_path / "source",
            work_root=tmp_path / "work",
        )
    )


def _draft(settings: Settings, report_id: str, *, method: str = "native", **details: str) -> Path:
    path = settings.draft_dir / "LUAD" / report_id / "draft.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "report_id": report_id,
                "cohort": "LUAD",
                "source_pdf": "fixture.pdf",
                "source_sha256": "fixture-digest",
                "draft_extraction_error": None,
                "pages": [{"text": "Synthetic verification fixture.", "method": method}],
                "annotations": [],
                **details,
            }
        ),
        encoding="utf-8",
    )
    return path


def test_queue_catalog_does_not_read_machine_drafts_or_pdfs(
    queue_service: ReviewService, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _draft(queue_service.settings, "FIRST")
    second = _draft(queue_service.settings, "SECOND")

    def unexpected_read(*args: object) -> None:
        pytest.fail("Queue discovery opened report content.")

    monkeypatch.setattr(ReviewService, "load_draft", unexpected_read)
    monkeypatch.setattr(ReviewService, "load_pdf", unexpected_read)
    rows = load_queue(queue_service).reports
    assert [row.draft_path for row in rows] == [first, second]
    assert all(row.attention is None and row.status == "pending" for row in rows)


def test_attention_metadata_is_private_read_only_and_invalidated_on_draft_change(
    queue_service: ReviewService,
) -> None:
    settings = queue_service.settings
    clear = _draft(settings, "CLEAR")
    item = _draft(settings, "FALLBACK", method="native_fallback_empty_ocr")
    broken = _draft(settings, "UNREADABLE")
    broken.write_text("deliberately invalid JSON", encoding="utf-8")
    before = {path: path.read_bytes() for path in (clear, item, broken)}
    result = refresh_attention_index(queue_service)
    assert (result.total, result.indexed, result.unreadable) == (3, 2, 1)
    assert {row.report_id: row.attention for row in load_queue(queue_service).reports} == {
        "CLEAR": False,
        "FALLBACK": True,
        "UNREADABLE": None,
    }
    assert all(path.read_bytes() == content for path, content in before.items())
    index = settings.pipeline_cache_dir / "review-queue" / "attention.json"
    assert b"Synthetic verification fixture" not in index.read_bytes()
    if os.name == "posix":
        assert index.stat().st_mode & 0o077 == 0
    cached_index = index.stat().st_mtime_ns
    assert refresh_attention_index(queue_service) == result
    assert index.stat().st_mtime_ns == cached_index

    _draft(settings, "FALLBACK")
    assert (
        next(
            row for row in load_queue(queue_service).reports if row.report_id == "FALLBACK"
        ).attention
        is None
    )
    assert refresh_attention_index(queue_service) == result
    assert (
        next(
            row for row in load_queue(queue_service).reports if row.report_id == "FALLBACK"
        ).attention
        is False
    )


def test_saved_status_is_cached_and_updates_with_independent_review(
    queue_service: ReviewService, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _draft(queue_service.settings, "CASE")
    independent = ReviewService(queue_service.settings, reviewer="Fixture reviewer")
    edit = independent.open_review(independent.load_draft(path))
    read = ReviewService.load
    read_count = 0

    def count_load(service: ReviewService, report_id: str) -> LoadedReview | None:
        nonlocal read_count
        read_count += 1
        return read(service, report_id)

    monkeypatch.setattr(ReviewService, "load", count_load)
    assert load_queue(independent).reports[0].status == "pending"
    assert read_count == 0
    saved = independent.save_page(edit, 0, edit.state["pages"][0]["text"], True, "Fixture reviewer")
    assert load_queue(independent).reports[0].status == "in_progress"
    assert load_queue(independent).reports[0].status == "in_progress"
    assert read_count == 1
    assert load_queue(queue_service).reports[0].status == "pending"
    independent.save(saved, saved["revision"], "Fixture reviewer", "Saved fixture")
    assert load_queue(independent).reports[0].status == "in_progress"
    assert read_count == 2


def test_attention_refresh_merges_metadata_published_during_scan(
    queue_service: ReviewService, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = queue_service.settings
    _draft(settings, "FIRST")
    started, resume = Event(), Event()
    load_draft = ReviewService.load_draft

    def slow_draft(service: ReviewService, path: Path) -> MachineDraft:
        started.set()
        assert resume.wait(timeout=5)
        return load_draft(service, path)

    monkeypatch.setattr(ReviewService, "load_draft", slow_draft)
    with ThreadPoolExecutor(max_workers=1) as executor:
        refresh = executor.submit(refresh_attention_index, queue_service)
        try:
            assert started.wait(timeout=5)
            second = settings.draft_output_dir / "LUSC" / "SECOND" / "draft.json"
            second.parent.mkdir(parents=True)
            second.write_text("{}", encoding="utf-8")
            record_draft_attention(settings, {second: True})
        finally:
            resume.set()
        assert refresh.result(timeout=5).indexed == 1
    assert {row.report_id: row.attention for row in load_queue(queue_service).reports} == {
        "FIRST": False,
        "SECOND": True,
    }


def test_preparation_keeps_published_draft_when_queue_metadata_write_fails(
    queue_service: ReviewService, demo_model_artifacts: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = queue_service.settings
    settings.pdf_root.mkdir(parents=True)
    path = settings.pdf_root / "sample.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((80, 80), "Synthetic preparation fixture.")
        pdf.save(path)
    settings.audit_manifest.parent.mkdir(parents=True)
    settings.audit_manifest.write_text(
        json.dumps(
            {
                "reports": [
                    {
                        "path": path.name,
                        "dataset": "LUAD",
                        "case": "Fixture case",
                        "pages": [{"needs_ocr_review": False}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    before = hashlib.sha256(path.read_bytes()).hexdigest()

    def fail_metadata(*args: object) -> None:
        raise ReviewError("Fixture metadata write error.")

    with monkeypatch.context() as failed_index:
        failed_index.setattr(
            "oncoextract.pipeline.preparation.record_draft_attention", fail_metadata
        )
        result = run_preparation(settings, "draft")
    assert (result.processed, result.failed) == (1, 0)
    row = load_queue(queue_service).reports[0]
    published = row.draft_path.read_bytes()
    assert row.attention is None
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before

    repeated = run_preparation(settings, "draft")
    assert (repeated.cached, repeated.failed) == (1, 0)
    row = load_queue(queue_service).reports[0]
    assert row.attention is False and row.draft_path.read_bytes() == published


def test_app_startup_opens_only_the_selected_draft_and_pdf(
    queue_service: ReviewService, monkeypatch: pytest.MonkeyPatch
) -> None:
    from streamlit.testing.v1 import AppTest

    settings = queue_service.settings
    settings.pdf_root.mkdir(parents=True)
    document = settings.pdf_root / "fixture.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((80, 80), "Synthetic verification fixture.")
        pdf.save(document)
    digest = hashlib.sha256(document.read_bytes()).hexdigest()
    selected = _draft(settings, "FIRST", source_sha256=digest)
    _draft(settings, "UNSELECTED").write_text("deliberately invalid JSON", encoding="utf-8")
    for key in (
        "workspace_root",
        "work_root",
        "draft_dir",
        "draft_output_dir",
        "legacy_review_dir",
        "review_dir",
        "pdf_root",
        "pipeline_cache_dir",
    ):
        monkeypatch.setenv(f"ONCOEXTRACT_{key.upper()}", str(getattr(settings, key)))

    read_draft, read_pdf = ReviewService.load_draft, ReviewService.load_pdf
    draft_reads: list[Path] = []
    pdf_reads: list[str] = []

    def track_draft(service: ReviewService, path: Path) -> MachineDraft:
        draft_reads.append(path)
        return read_draft(service, path)

    def track_pdf(service: ReviewService, draft: MachineDraft) -> SourcePDF:
        pdf_reads.append(draft["source_pdf"])
        return read_pdf(service, draft)

    monkeypatch.setattr(ReviewService, "load_draft", track_draft)
    monkeypatch.setattr(ReviewService, "load_pdf", track_pdf)
    entry = Path(__file__).resolve().parents[1] / "review_dataset.py"
    app = AppTest.from_file(entry, default_timeout=45).run()
    assert not app.exception
    app.run()
    assert not app.exception
    assert draft_reads == [selected]
    assert pdf_reads == [document.name]
