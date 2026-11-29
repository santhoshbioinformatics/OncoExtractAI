"""Behavioral checks for the Streamlit adjudication controls."""

from __future__ import annotations

import json
from hashlib import sha256

from streamlit.testing.v1 import AppTest

from oncoextract.config import get_settings
from oncoextract.review.adjudication import AdjudicationService
from oncoextract.review.service import MachineDraft, ReviewService


def test_compare_and_export_final_answer(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ONCOEXTRACT_WORK_ROOT", str(tmp_path))
    monkeypatch.setenv("ONCOEXTRACT_REVIEW_DIR", str(tmp_path / "reviews"))
    monkeypatch.setenv("ONCOEXTRACT_ADJUDICATION_DIR", str(tmp_path / "adjudications"))
    settings = get_settings()
    text = "Synthetic comparison fixture. Earlier measurement 2 cm. Final measurement 3 cm."
    draft: MachineDraft = {
        "report_id": "SYNTHETIC-COMPARE",
        "cohort": "LUAD",
        "source_pdf": "fixture.pdf",
        "source_sha256": sha256(b"synthetic source").hexdigest(),
        "draft_extraction_error": None,
        "pages": [{"text": text, "method": "native"}],
        "annotations": [],
    }
    for reviewer, value in (("First reviewer", "2 cm"), ("Second reviewer", "3 cm")):
        service = ReviewService(settings, reviewer=reviewer)
        service.save_page(service.open_review(draft), 0, text, True, reviewer)
        edit = service.open_review(draft)
        answers = edit.state["annotations"]
        for field, answer in answers.items():
            if field == "tumor_size":
                answer.update(value=value, status="supported", quote=value)
            else:
                answer["status"] = "not_documented"
        service.save_annotations(edit, answers, reviewer, complete=True)

    app = AppTest.from_string(
        "from apps.review_app.adjudication import render_adjudication\n"
        "from oncoextract.config import get_settings\n"
        "from oncoextract.review.service import ReviewService\n"
        "render_adjudication(ReviewService(get_settings()), 'Final reviewer')",
        default_timeout=45,
    ).run()
    assert not app.exception
    disagreeing = next(radio for radio in app.radio if radio.label == "Final answer for tumor size")
    assert disagreeing.value is None
    disagreeing.set_value("second")
    next(button for button in app.button if button.label == "Save final labels").click().run()
    assert not app.exception and app.success

    finalized = AdjudicationService(settings).load(draft["report_id"])
    assert finalized is not None
    assert finalized.state["annotations"]["tumor_size"]["value"] == "3 cm"
    assert finalized.provenance["field_sources"]["tumor_size"] == "second"

    exporter = AppTest.from_string(
        "from apps.review_app.adjudication import _render_export\n"
        "from oncoextract.config import get_settings\n"
        "from oncoextract.review.adjudication import AdjudicationService\n"
        "_render_export(AdjudicationService(get_settings()))",
        default_timeout=45,
    ).run()
    exporter.button(key="adjudication_prepare_export").click().run()
    assert not exporter.exception
    assert exporter.get("download_button")
    _, payload = exporter.session_state["adjudication_export"]
    (record,) = json.loads(payload)["records"]
    assert record["report_id"] == draft["report_id"]
    assert text not in payload
