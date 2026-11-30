"""Independent review and finalization regression tests with disposable fixtures."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from oncoextract.config import Settings
from oncoextract.review.adjudication import AdjudicationService, DecisionSource
from oncoextract.review.dataset_review import FIELDS, ReviewAnnotation
from oncoextract.review.service import (
    MachineDraft,
    ReviewConflictError,
    ReviewError,
    ReviewService,
)

REPORT_ID = "SYNTHETIC-ADJUDICATION"
DIGEST = hashlib.sha256(b"disposable PDF reference").hexdigest()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        work_root=tmp_path / "work",
        workspace_root=tmp_path / "source",
    )


def _draft(text: str = "Synthetic fixture. Evidence token A. Evidence token B.") -> MachineDraft:
    return {
        "report_id": REPORT_ID,
        "cohort": "LUAD",
        "source_pdf": "sample.pdf",
        "source_sha256": DIGEST,
        "draft_extraction_error": None,
        "pages": [{"text": text, "method": "native"}],
        "annotations": [],
    }


def _complete(
    settings: Settings,
    reviewer: str,
    token: str,
    text: str = "Synthetic fixture. Evidence token A. Evidence token B.",
) -> None:
    service = ReviewService(settings, reviewer=reviewer)
    draft = _draft(text)
    edit = service.open_review(draft)
    state = service.save_page(edit, 0, text, True, reviewer)
    bound = service.bind_saved(state)
    saved = service.load(REPORT_ID)
    assert saved is not None and saved.sha256 == bound.sha256
    annotations: dict[str, ReviewAnnotation] = {
        field: {
            "value": f"Fixture {token}",
            "status": "supported",
            "quote": f"Evidence token {token}",
            "page": 1,
            "notes": "Private annotation notes",
        }
        for field in FIELDS
    }
    service.save_annotations(bound, annotations, reviewer, complete=True)


def _all_from(source: DecisionSource) -> dict[str, DecisionSource]:
    return dict.fromkeys(FIELDS, source)


def test_independent_lane_ignores_shared_overlay_and_requires_its_owner(settings: Settings) -> None:
    shared = ReviewService(settings)
    independent = ReviewService(settings, reviewer="  Reviewer A  ")
    same_lane = ReviewService(settings, reviewer="reviewer   a")
    draft = _draft()
    old = shared.save_page(
        shared.open_review(draft), 0, "Private shared correction", True, "Shared reviewer"
    )

    assert independent.review_directory == same_lane.review_directory
    assert independent.review_roots() == (independent.review_directory,)
    assert old["revision"] == 1
    assert independent.load(REPORT_ID) is None
    initial = independent.open_review(draft)
    assert initial.state["pages"][0]["text"] == draft["pages"][0]["text"]
    with pytest.raises(ReviewError, match="name that opened"):
        independent.save_page(initial, 0, "Own correction", True, "Reviewer B")
    saved = independent.save_page(initial, 0, "Own correction", True, "Reviewer A")
    independent_snapshot = same_lane.load(REPORT_ID)
    shared_snapshot = shared.load(REPORT_ID)
    assert independent_snapshot is not None and independent_snapshot.state == saved
    assert shared_snapshot is not None and shared_snapshot.state == old


def test_finalize_pins_two_revisions_and_exports_labels(settings: Settings) -> None:
    _complete(settings, "Reviewer A", "A")
    _complete(settings, "Reviewer B", "B")
    service = AdjudicationService(settings)
    assert service.report_ids() == [REPORT_ID]
    assert service.finalized_report_ids() == []
    first, second = service.candidates(REPORT_ID)
    sources = _all_from("first")
    sources[FIELDS[-1]] = "second"

    result = service.finalize(
        REPORT_ID,
        first,
        second,
        transcript="first",
        field_sources=sources,
        adjudicator="Reviewer C",
    )
    again = service.finalize(
        REPORT_ID,
        first,
        second,
        transcript="first",
        field_sources=sources,
        adjudicator="reviewer c",
    )
    assert again.sha256 == result.sha256
    assert result.state["eligible_for_training"] is False
    assert result.provenance["reviewers"]["first"]["sha256"] == first.snapshot.sha256
    assert result.provenance["reviewers"]["second"]["revision"] == 2
    assert result.state["annotations"][FIELDS[-1]]["value"] == "Fixture B"
    assert service.finalized_report_ids() == [REPORT_ID]
    export = json.loads(service.export_json())["records"][0]
    assert export["final_review_sha256"] == result.sha256
    assert export["fields"][FIELDS[-1]] == {
        "value": "Fixture B",
        "status": "supported",
        "evidence_offsets": [{"page": 1, "start_offset": 37, "end_offset": 53}],
    }
    assert "Evidence token" not in service.export_json(REPORT_ID)
    assert "Private annotation notes" not in service.export_json(REPORT_ID)
    assert service.candidates(REPORT_ID) == [first, second]
    with pytest.raises(ReviewConflictError, match="already has a final"):
        service.finalize(
            REPORT_ID,
            first,
            second,
            transcript="second",
            field_sources=sources,
            adjudicator="Reviewer C",
        )


def test_rejects_stale_candidate_and_duplicate_reviewer(settings: Settings) -> None:
    _complete(settings, "Reviewer A", "A")
    _complete(settings, "Reviewer B", "B")
    service = AdjudicationService(settings)
    first, second = service.candidates(REPORT_ID)
    with pytest.raises(ReviewError, match="two different reviewers"):
        service.finalize(
            REPORT_ID,
            first,
            first,
            transcript="first",
            field_sources=_all_from("first"),
            adjudicator="Reviewer C",
        )
    lane = ReviewService(settings, reviewer="Reviewer B")
    edit = lane.open_review(_draft())
    lane.save_annotations(edit, edit.state["annotations"], "Reviewer B", complete=True)
    with pytest.raises(ReviewConflictError, match="Reload both reviews"):
        service.finalize(
            REPORT_ID,
            first,
            second,
            transcript="first",
            field_sources=_all_from("first"),
            adjudicator="Reviewer C",
        )
    assert service.load(REPORT_ID) is None


def test_ai_assisted_candidate_can_be_compared_but_cannot_be_finalized(
    settings: Settings,
) -> None:
    _complete(settings, "Reviewer A", "A")
    _complete(settings, "  sAnDy (AI-assisted) ", "B")
    service = AdjudicationService(settings)
    first, second = service.candidates(REPORT_ID)
    assert not first.ai_assisted and second.ai_assisted
    with pytest.raises(ReviewError, match="AI-assisted"):
        service.finalize(
            REPORT_ID,
            first,
            second,
            transcript="first",
            field_sources=_all_from("first"),
            adjudicator="Reviewer C",
        )
    assert json.loads(service.export_json())["records"] == []


def test_chosen_evidence_must_match_the_authoritative_transcription(settings: Settings) -> None:
    _complete(settings, "Reviewer A", "A", text="Evidence token A")
    _complete(settings, "Reviewer B", "B", text="Evidence token B")
    service = AdjudicationService(settings)
    first, second = service.candidates(REPORT_ID)
    with pytest.raises(ReviewError, match="quote must match once"):
        service.finalize(
            REPORT_ID,
            first,
            second,
            transcript="first",
            field_sources=_all_from("second"),
            adjudicator="Reviewer C",
        )
    assert service.load(REPORT_ID) is None
