"""Regression checks for the persistent review service and its app integration."""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import sys
from copy import deepcopy
from pathlib import Path
from types import ModuleType
from typing import Any

import pymupdf
import pytest
from streamlit.testing.v1 import AppTest

from apps.review_app import editor
from oncoextract.config import Settings
from oncoextract.review.dataset_review import ReviewState, new_review, validate_completion
from oncoextract.review.service import ReviewConflictError, ReviewError, ReviewService

_SOURCE_DIGEST = hashlib.sha256(b"synthetic PDF bytes").hexdigest()


@pytest.fixture
def review_service(tmp_path: Path) -> ReviewService:
    return ReviewService(
        Settings(
            _env_file=None,
            workspace_root=tmp_path / "source",
            work_root=tmp_path / "work",
            legacy_review_dir=tmp_path / "source" / "legacy",
            review_dir=tmp_path / "work" / "reviews",
        )
    )


def _new_state(digest: str = _SOURCE_DIGEST) -> ReviewState:
    return new_review(
        {
            "report_id": "SYNTHETIC",
            "source_sha256": digest,
            "pages": [{"text": "Synthetic verification page"}],
        }
    )


def _race_worker(service: ReviewService, state: ReviewState, barrier: Any, results: Any) -> None:
    barrier.wait(timeout=15)
    try:
        service.save(state, 0, "Fixture reviewer", "Race check")
    except ReviewConflictError:
        results.put("stale")
    else:
        results.put("saved")


def test_concurrent_revision_check_and_first_write(review_service: ReviewService) -> None:
    context = mp.get_context("spawn")
    barrier = context.Barrier(2)
    results = context.Queue()
    workers = [
        context.Process(target=_race_worker, args=(review_service, _new_state(), barrier, results))
        for _ in range(2)
    ]
    try:
        # A preceding Streamlit AppTest can leave its generated entry script as
        # __main__. The children only need to import this module's worker.
        with pytest.MonkeyPatch.context() as process_setup:
            process_setup.setitem(sys.modules, "__main__", ModuleType("__main__"))
            for worker in workers:
                worker.start()
        assert sorted(results.get(timeout=20) for _ in workers) == ["saved", "stale"]
        for worker in workers:
            worker.join(timeout=5)
            assert worker.exitcode == 0
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join()
        results.close()
    loaded = review_service.load("SYNTHETIC")
    assert loaded is not None
    assert loaded.state["revision"] == 1
    assert len(loaded.state["history"]) == 1


def test_atomic_replace_failure_keeps_saved_bytes_and_removes_temp(
    review_service: ReviewService, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved = review_service.save(_new_state(), 0, "Fixture reviewer", "First save")
    target = review_service.settings.review_destination("SYNTHETIC")
    original = target.read_bytes()

    def fail_replace(source: Path, destination: Path) -> None:
        assert source.parent == destination.parent
        assert source.stat().st_mode & 0o077 == 0
        raise OSError("private diagnostic")

    changed = deepcopy(saved)
    changed["pages"][0]["text"] = "Second synthetic transcription"
    monkeypatch.setattr("oncoextract.review.service.os.replace", fail_replace)
    with pytest.raises(ReviewError, match="could not be saved") as error:
        review_service.save(changed, 1, "Fixture reviewer", "Failed save")
    assert "private diagnostic" not in str(error.value)
    assert target.read_bytes() == original
    assert not list(target.parent.glob(".review-*.tmp"))


def test_failed_fsync_on_first_save_cleans_up_and_allows_retry(
    review_service: ReviewService, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = _new_state()
    target = review_service.settings.review_destination("SYNTHETIC")

    def fail_fsync(descriptor: int) -> None:
        assert len(list(target.parent.glob(".review-*.tmp"))) == 1
        raise OSError("synthetic sync failure")

    with monkeypatch.context() as injected:
        injected.setattr("oncoextract.review.service.os.fsync", fail_fsync)
        with pytest.raises(ReviewError, match="could not be saved"):
            review_service.save(state, 0, "Fixture reviewer", "First save")
    assert review_service.load("SYNTHETIC") is None
    assert not target.exists()
    assert not list(target.parent.glob(".review-*.tmp"))

    result = review_service.save(state, 0, "Fixture reviewer", "Retried first save")
    assert result["revision"] == 1
    assert len(result["history"]) == 1


def test_replaced_bytes_with_the_same_revision_reject_a_stale_editor(
    review_service: ReviewService,
) -> None:
    saved = review_service.save(_new_state(), 0, "Fixture reviewer", "First save")
    bound = review_service.bind_saved(saved)
    target = review_service.settings.review_destination("SYNTHETIC")
    changed = json.loads(target.read_bytes())
    changed["detached_fixture_metadata"] = "externally updated snapshot"
    replacement = json.dumps(changed).encode()
    target.write_bytes(replacement)

    with pytest.raises(ReviewConflictError, match="changed in another session"):
        review_service.save_page(bound, 0, "Edited transcription", True, "Fixture reviewer")
    assert target.read_bytes() == replacement


def test_legacy_overlay_retains_metadata_and_original_bytes(review_service: ReviewService) -> None:
    state = _new_state()
    state["revision"] = 3
    state["history"] = [
        {
            "time": "2026-01-01T00:00:00+00:00",
            "reviewer": "Fixture",
            "action": "Saved",
            "revision": 3,
        }
    ]
    payload = json.loads(json.dumps(state))
    payload["custom_metadata"] = {"origin": "fixture"}
    payload["pages"][0]["identifier"] = "optional"
    original = review_service.settings.legacy_review_dir / "SYNTHETIC.json"
    original.parent.mkdir(parents=True)
    source = json.dumps(payload, indent=2).encode()
    original.write_bytes(source)

    old = review_service.load("SYNTHETIC")
    assert old is not None
    assert old.sha256 == hashlib.sha256(source).hexdigest()
    draft = {
        "report_id": "SYNTHETIC",
        "cohort": "LUAD",
        "source_pdf": "fixture.pdf",
        "source_sha256": _SOURCE_DIGEST,
        "draft_extraction_error": None,
        "pages": [{"text": "Synthetic verification page", "method": "native"}],
        "annotations": [],
    }
    edit = review_service.open_review(draft)
    saved = review_service.save_page(edit, 0, "Checked synthetic page", True, "Fixture reviewer")
    assert saved["revision"] == 4
    assert saved["history"][:-1] == state["history"]
    reread = review_service.load("SYNTHETIC")
    assert reread is not None
    assert reread.state["custom_metadata"] == payload["custom_metadata"]
    assert reread.state["pages"][0]["identifier"] == "optional"
    assert original.read_bytes() == source


def test_save_rejects_changed_history_and_source(review_service: ReviewService) -> None:
    state = review_service.save(_new_state(), 0, "Fixture reviewer", "First save")
    tampered = deepcopy(state)
    tampered["source_sha256"] = hashlib.sha256(b"a different source").hexdigest()
    with pytest.raises(ReviewError, match="source identity"):
        review_service.save(tampered, 1, "Fixture reviewer", "Invalid save")
    tampered = deepcopy(state)
    tampered["history"][0]["action"] = "Changed"
    with pytest.raises(ReviewError, match="history"):
        review_service.save(tampered, 1, "Fixture reviewer", "Invalid save")
    loaded = review_service.load("SYNTHETIC")
    assert loaded is not None
    assert loaded.state == state


def test_load_rejects_invalid_snapshots_and_index_counts_unreadable_records(
    review_service: ReviewService,
) -> None:
    directory = review_service.settings.legacy_review_dir
    directory.mkdir(parents=True)
    valid = _new_state()
    (directory / "SYNTHETIC.json").write_text(json.dumps(valid))

    changed_evidence = _new_state()
    changed_evidence.update(report_id="BAD-EVIDENCE", status="reviewed")
    changed_evidence["pages"][0].update(verified=True, reviewer="Fixture reviewer")
    for annotation in changed_evidence["annotations"].values():
        annotation["status"] = "not_documented"
    changed_evidence["annotations"]["histologic_diagnosis"].update(
        status="supported", value="Synthetic", quote="Synthetic"
    )
    changed_evidence["evidence"] = validate_completion(changed_evidence)
    changed_evidence["evidence"]["histologic_diagnosis"][0]["end_offset"] += 1

    invalid = {
        "BAD-JSON": ("{synthetic-diagnostic", "not valid JSON"),
        "WRONG-IDENTITY": (json.dumps(valid), "source identity"),
        "BAD-TYPE": (
            json.dumps({**valid, "report_id": "BAD-TYPE", "revision": False}),
            "supported JSON schema",
        ),
        "BAD-STATUS": (
            json.dumps({**valid, "report_id": "BAD-STATUS", "status": "closed"}),
            "invalid status or revision",
        ),
        "BAD-EVIDENCE": (json.dumps(changed_evidence), "saved evidence does not match"),
    }
    for report_id, (payload, reason) in invalid.items():
        (directory / f"{report_id}.json").write_text(payload)
        with pytest.raises(ReviewError, match=reason) as error:
            review_service.load(report_id)
        assert report_id not in str(error.value)
        assert "synthetic-diagnostic" not in str(error.value)

    assert review_service.status_index() == ({"SYNTHETIC": "in_progress"}, len(invalid))


def _review_app(
    review_service: ReviewService, monkeypatch: pytest.MonkeyPatch
) -> tuple[AppTest, Path]:
    if not hasattr(AppTest, "segmented_control"):
        # Earlier AppTest runtimes mock the component registry and cannot mount CCv2.
        monkeypatch.setattr(editor, "review_shortcuts", lambda *_args: None)
    settings = review_service.settings
    for name, path in {
        "WORKSPACE_ROOT": settings.workspace_root,
        "WORK_ROOT": settings.work_root,
        "PDF_ROOT": settings.pdf_root,
        "DRAFT_DIR": settings.draft_dir,
        "DRAFT_OUTPUT_DIR": settings.draft_output_dir,
        "REVIEW_DIR": settings.review_dir,
        "LEGACY_REVIEW_DIR": settings.legacy_review_dir,
    }.items():
        monkeypatch.setenv(f"ONCOEXTRACT_{name}", str(path))
    source = settings.pdf_root / "fixture.pdf"
    source.parent.mkdir(parents=True)
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "Synthetic verification page")
        pdf.save(source)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    draft_path = settings.draft_dir / "LUAD" / "SYNTHETIC" / "draft.json"
    draft_path.parent.mkdir(parents=True)
    draft_path.write_text(
        json.dumps(
            {
                "report_id": "SYNTHETIC",
                "cohort": "LUAD",
                "source_pdf": source.name,
                "source_sha256": digest,
                "draft_extraction_error": None,
                "pages": [{"text": "Synthetic verification page", "method": "native"}],
                "annotations": [],
            }
        ),
        encoding="utf-8",
    )
    app_path = Path(__file__).resolve().parents[1] / "review_dataset.py"
    app = AppTest.from_file(str(app_path), default_timeout=45).run()
    app.text_input(key="reviewer").set_value("First session").run()
    assert not app.exception
    return app, draft_path


def test_app_preserves_a_stale_form_until_explicit_reload(
    review_service: ReviewService, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, draft_path = _review_app(review_service, monkeypatch)

    other = review_service.open_review(review_service.load_draft(draft_path))
    review_service.save_page(other, 0, "Saved by second session", False, "Second session")
    app.text_area[0].set_value("Unsaved first session edit").run()
    assert not app.exception
    assert any("changed in another session" in warning.value for warning in app.warning)
    assert app.text_area[0].value == "Unsaved first session edit"
    loaded = review_service.load("SYNTHETIC")
    assert loaded is not None
    assert loaded.state["pages"][0]["text"] == "Saved by second session"

    next(button for button in app.button if button.label == "Reload saved review").click().run()
    assert not app.exception
    assert not app.warning
    assert app.text_area[0].value == "Saved by second session"


def test_app_autosaves_pages_and_fields_and_explains_completion(
    review_service: ReviewService, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _ = _review_app(review_service, monkeypatch)
    app.text_area[0].set_value("Synthetic corrected verification page").run()
    saved = review_service.load("SYNTHETIC")
    assert saved is not None and saved.state["revision"] == 1
    assert saved.state["pages"][0]["text"] == "Synthetic corrected verification page"
    assert not saved.state["pages"][0]["verified"]
    app.checkbox[0].check().run()
    saved = review_service.load("SYNTHETIC")
    assert saved is not None and saved.state["revision"] == 2
    assert saved.state["pages"][0]["verified"]

    step = next((widget for widget in app.radio if widget.label == "Review step"), None)
    if step is None:
        step = app.segmented_control[0]
    step.set_value("Annotate fields").run()
    assert not app.exception
    for toggle in app.toggle:
        if toggle.label == "Show verified text for evidence":
            toggle.set_value(True).run()
            assert not app.exception
            assert any(item.value == "Synthetic corrected verification page" for item in app.text)
            break
    complete = app.button(key="complete_report")
    assert complete.disabled
    assert any("Resolve the field" in note.value for note in app.caption)
    field_statuses = [widget for widget in app.selectbox if widget.label == "Documentation status"]
    assert len(field_statuses) == 4
    field_statuses[0].select("supported").run()
    assert any("needs a value" in note.value for note in app.warning)
    for key in [item.key for item in app.selectbox if item.label == "Documentation status"]:
        app.selectbox(key=key).select("not_documented").run()
    saved = review_service.load("SYNTHETIC")
    assert saved is not None and saved.state["revision"] == 7
    assert not app.button(key="complete_report").disabled
    pdf = review_service.settings.pdf_root / "fixture.pdf"
    original = pdf.read_bytes()
    pdf.write_bytes(original + b"\nSynthetic change")
    app.button(key="complete_report").click().run()
    assert any("Source PDF changed" in item.value for item in app.error)
    saved = review_service.load("SYNTHETIC")
    assert saved is not None and saved.state["revision"] == 7
    assert saved.state["status"] == "in_progress"
    pdf.write_bytes(original)
    app.button(key="retry_review").click().run()
    saved = review_service.load("SYNTHETIC")
    assert saved is not None and saved.state["status"] == "reviewed"
    assert any(item.value == "Review complete" for item in app.success)


def test_app_identifies_ai_assistance_after_the_reviewer_name_changes(
    review_service: ReviewService, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _ = _review_app(review_service, monkeypatch)
    actor = "  Sandy (AI-assisted)  "
    app.text_input(key="reviewer").set_value(actor).run()
    assert any("assisted review" in item.value for item in app.warning)
    app.checkbox[0].check().run()
    app.text_input(key="reviewer").set_value("Later human reviewer").run()
    assert any("assisted review" in item.value for item in app.warning)
