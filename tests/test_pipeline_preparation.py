"""Verify resume and immutable outputs using disposable synthetic reports."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pymupdf

from oncoextract.config import Settings
from oncoextract.pipeline.preparation import run_preparation
from oncoextract.schemas import CORE_VARIABLES


def _settings(root: Path) -> Settings:
    return Settings(
        workspace_root=root / "source",
        work_root=root / "work",
        pdf_root=root / "pdfs",
        audit_manifest=root / "audit.json",
    )


def _pdf(path: Path, pages: list[str]) -> None:
    path.parent.mkdir(exist_ok=True)
    with pymupdf.open() as document:
        for text in pages:
            document.new_page().insert_text((50, 60), text)
        document.save(path)


def _manifest(settings: Settings, *reports: tuple[str, list[bool]]) -> None:
    payload = {
        "reports": [
            {
                "path": name,
                "dataset": "LUAD",
                "case": "fixture",
                "pages": [{"needs_ocr_review": needs_ocr} for needs_ocr in flags],
            }
            for name, flags in reports
        ]
    }
    settings.audit_manifest.write_text(json.dumps(payload), encoding="utf-8")


def test_ocr_resumes_after_one_report_fails(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    source = settings.pdf_root / "first.pdf"
    _pdf(source, ["Synthetic first page.", "Synthetic second page."])
    _manifest(settings, ("first.pdf", [False, False]), ("later.pdf", [False]))
    progress: list[tuple[int, int, str]] = []

    first = run_preparation(settings, "ocr", lambda *update: progress.append(update))
    assert (first.processed, first.cached, first.failed) == (1, 0, 1)
    assert first.failures == {"source_pdf_unavailable": 1}
    assert progress == [(1, 2, "processed"), (2, 2, "source_pdf_unavailable")]
    assert not settings.draft_output_dir.exists()

    receipt = next((settings.pipeline_cache_dir / "ocr").glob("*.json"))
    snapshot = receipt.read_bytes(), receipt.stat().st_mtime_ns
    pages = json.loads(snapshot[0])["output"]["pages"]
    assert pages[1]["start_offset"] == pages[0]["end_offset"] + 2
    assert pages[1]["text"] == "Synthetic second page."

    _pdf(settings.pdf_root / "later.pdf", ["Synthetic replacement fixture."])
    resumed = run_preparation(settings, "ocr")
    assert (resumed.processed, resumed.cached, resumed.failed) == (1, 1, 0)
    assert (receipt.read_bytes(), receipt.stat().st_mtime_ns) == snapshot


def test_draft_stage_uses_prerequisites_and_preserves_existing_artifacts(
    tmp_path: Path, demo_model_artifacts: None
) -> None:
    settings = _settings(tmp_path)
    source = settings.pdf_root / "fixture.pdf"
    _pdf(source, ["Synthetic draft workflow fixture."])
    _manifest(settings, ("fixture.pdf", [False]))
    source_before = source.read_bytes()
    legacy = settings.draft_dir / "LUAD" / "LUAD_fixture" / "draft.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text('{"legacy":true}', encoding="utf-8")

    first = run_preparation(settings, "draft")
    assert (first.processed, first.cached, first.failed) == (1, 0, 0)
    extract = run_preparation(settings, "extract")
    assert (extract.processed, extract.cached, extract.failed) == (0, 1, 0)
    target = settings.draft_output_dir / "LUAD" / "LUAD_fixture" / "draft.json"
    if os.name == "posix":
        assert stat.S_IMODE(settings.draft_output_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE(target.stat().st_mode) == 0o600
    snapshot = target.read_bytes(), target.stat().st_mtime_ns
    draft = json.loads(snapshot[0])
    assert draft["source_pdf"] == "Final dataset/fixture.pdf"
    assert draft["eligible_for_training"] is False
    assert draft["text_review_status"] == "pending"
    assert draft["draft_extraction_error"] is None
    assert {item["variable_name"] for item in draft["annotations"]} == set(CORE_VARIABLES)
    assert all(item["review_status"] == "pending" for item in draft["annotations"])

    repeated = run_preparation(settings, "draft")
    assert (repeated.processed, repeated.cached, repeated.failed) == (0, 1, 0)
    changed = run_preparation(settings.model_copy(update={"ocr_page_segmentation": 6}), "draft")
    assert changed.failures == {"draft_output_conflict": 1}
    assert len(list((settings.pipeline_cache_dir / "ocr").glob("*.json"))) == 2
    assert len(list((settings.pipeline_cache_dir / "extract").glob("*.json"))) == 2
    assert (target.read_bytes(), target.stat().st_mtime_ns) == snapshot
    assert legacy.read_text(encoding="utf-8") == '{"legacy":true}'
    assert source.read_bytes() == source_before


def test_protected_output_and_corrupt_receipts_fail_without_replacing_files(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _pdf(settings.pdf_root / "fixture.pdf", ["Synthetic receipt fixture."])
    _manifest(settings, ("fixture.pdf", [False]))
    protected = settings.model_copy(update={"pipeline_cache_dir": settings.draft_dir})
    assert run_preparation(protected, "ocr").failures == {"output_unavailable": 1}
    assert not settings.draft_dir.exists()

    assert run_preparation(settings, "ocr").processed == 1
    receipt = next((settings.pipeline_cache_dir / "ocr").glob("*.json"))
    payload = json.loads(receipt.read_text(encoding="utf-8"))
    payload["output"]["pages"][0]["text"] = "Changed fixture."
    corrupted = json.dumps(payload)
    receipt.write_text(corrupted, encoding="utf-8")
    stale = run_preparation(settings, "ocr")
    assert stale.failures == {"cached_receipt_invalid": 1}
    assert receipt.read_text(encoding="utf-8") == corrupted


def test_missing_ocr_and_models_leave_no_output_to_overwrite(tmp_path: Path) -> None:
    settings = _settings(tmp_path).model_copy(
        update={
            "tesseract_command": str(tmp_path / "missing-tesseract"),
            "model_dir": tmp_path / "empty-models",
        }
    )
    _pdf(settings.pdf_root / "fixture.pdf", ["Synthetic OCR fixture."])
    _manifest(settings, ("fixture.pdf", [True]))
    assert run_preparation(settings, "ocr").failures == {"ocr_engine_unavailable": 1}
    assert not settings.pipeline_cache_dir.exists()

    _manifest(settings, ("fixture.pdf", [False]))
    assert run_preparation(settings, "draft").failures == {"model_unavailable": 1}
    assert not settings.draft_output_dir.exists()
    assert len(list((settings.pipeline_cache_dir / "ocr").glob("*.json"))) == 1
