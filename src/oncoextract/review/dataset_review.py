"""Persistent human review, separate from machine-generated preparation files."""

import copy
from pathlib import Path
from typing import NotRequired, TypedDict

from oncoextract.config import get_settings

FIELDS = (
    "histologic_diagnosis",
    "tumor_size",
    "pathological_t_category",
    "pathological_n_category",
)
STATUSES = (
    "pending",
    "supported",
    "not_documented",
    "cannot_be_assigned",
    "negated",
    "uncertain",
    "conflicting",
    "manual_review_required",
)


class DraftPage(TypedDict):
    """Page text required to initialize a review from a draft."""

    text: str


class ReviewDraft(TypedDict):
    """The subset of a machine draft needed to create a review."""

    report_id: str
    source_sha256: str
    pages: list[DraftPage]


class ReviewPage(TypedDict):
    """Transcription and verification status of a PDF page."""

    text: str
    verified: bool
    reviewer: str


class ReviewAnnotation(TypedDict):
    """Reviewer-entered value, evidence, and documentation status for a field."""

    value: str
    status: str
    quote: str
    page: int
    notes: str


class ReviewEvidence(TypedDict):
    """An exact quote and its offsets in the joined review text."""

    text: str
    start_offset: int
    end_offset: int
    page: int


class ReviewEvent(TypedDict):
    """A revision and reviewer action recorded in a saved review."""

    time: str
    reviewer: str
    action: str
    revision: int


class ReviewState(TypedDict):
    """The on-disk review shape supported by the original dataset reviewer."""

    report_id: str
    source_sha256: str
    revision: int
    status: str
    eligible_for_training: bool
    pages: list[ReviewPage]
    annotations: dict[str, ReviewAnnotation]
    history: list[ReviewEvent]
    evidence: NotRequired[dict[str, list[ReviewEvidence]]]


def reviewer_identity(name: str) -> str:
    """Return the case-insensitive key for a reviewer's display name."""
    return " ".join(name.split()).casefold()


def is_ai_assisted_reviewer(name: str) -> bool:
    """Recognize an explicitly AI-assisted reviewer name."""
    return reviewer_identity(name).endswith("(ai-assisted)")


def is_ai_assisted_review(state: ReviewState) -> bool:
    """Report AI-assisted attribution in page verification or saved history."""
    return any(
        is_ai_assisted_reviewer(entry["reviewer"])
        for records in (state["pages"], state["history"])
        for entry in records
    )


def new_review(draft: ReviewDraft) -> ReviewState:
    """Start an unverified review while preserving the draft's source identity."""
    return {
        "report_id": draft["report_id"],
        "source_sha256": draft["source_sha256"],
        "revision": 0,
        "status": "in_progress",
        "eligible_for_training": False,
        "pages": [{"text": p["text"], "verified": False, "reviewer": ""} for p in draft["pages"]],
        "annotations": {
            name: {"value": "", "status": "pending", "quote": "", "page": 1, "notes": ""}
            for name in FIELDS
        },
        "history": [],
    }


def save_review(
    path: str | Path,
    state: ReviewState,
    expected_revision: int,
    reviewer: str,
    action: str,
    *,
    baseline_path: Path | None = None,
) -> ReviewState:
    """Save to an explicit working path using the revision-safe review writer."""
    from oncoextract.review.service import _save_to_path

    destination = Path(path).expanduser()
    if destination.is_symlink():
        raise ValueError("The writable review cannot be a symbolic link.")
    target = get_settings().assert_unprotected(destination)
    if baseline_path is not None:
        baseline_path = baseline_path.expanduser().absolute()
    return _save_to_path(target, baseline_path, state, expected_revision, reviewer, action)


def update_page(
    state: ReviewState, index: int, text: str, verified: bool, reviewer: str
) -> ReviewState:
    """Update a transcription and clear review decisions affected by its text."""
    result = copy.deepcopy(state)
    if text != result["pages"][index]["text"]:
        # Any text edit changes the reference text and may change later offsets.
        for annotation in result["annotations"].values():
            annotation["status"] = "pending"
        result["status"] = "in_progress"
        result.pop("evidence", None)
    page = result["pages"][index]
    page["text"] = text
    page["verified"] = verified
    page["reviewer"] = reviewer
    if not verified:
        result["status"] = "in_progress"
        result.pop("evidence", None)
    return result


_UNVERIFIED_PAGES = "Verify and save every page before completing the report."


def _page_offsets(pages: list[ReviewPage]) -> list[int]:
    offsets, offset = [], 0
    for page in pages:
        offsets.append(offset)
        offset += len(page["text"]) + 2
    return offsets


def _field_evidence(
    field: str,
    annotation: ReviewAnnotation,
    pages: list[ReviewPage],
    offsets: list[int],
) -> list[ReviewEvidence]:
    """Validate one original decision and locate its exact supporting quote."""
    status = annotation["status"]
    if status not in STATUSES or status in ("pending", "manual_review_required"):
        raise ValueError(f"{field}: resolve the field or leave the report in progress.")
    if status == "supported" and not annotation["value"].strip():
        raise ValueError(f"{field}: a supported field needs a value.")
    if status in ("not_documented", "negated", "conflicting") and annotation["value"].strip():
        raise ValueError(f"{field}: this status must not select a value.")
    quote = annotation["quote"]
    if status != "not_documented" and not quote.strip():
        raise ValueError(f"{field}: paste exact supporting text.")
    if status in ("conflicting", "uncertain") and not annotation["notes"].strip():
        raise ValueError(f"{field}: explain the conflict or uncertainty in notes.")
    if not quote:
        return []

    page_number = annotation["page"]
    if not 1 <= page_number <= len(pages):
        raise ValueError(f"{field}: invalid evidence page.")
    text = pages[page_number - 1]["text"]
    if text.count(quote) != 1:
        raise ValueError(f"{field}: quote must match once on its page. Include more context.")
    start = offsets[page_number - 1] + text.index(quote)
    return [
        {
            "text": quote,
            "start_offset": start,
            "end_offset": start + len(quote),
            "page": page_number,
        }
    ]


def completion_issues(state: ReviewState) -> dict[str, str]:
    """Report the page and field blockers using the original completion rules."""
    pages = state["pages"]
    offsets = _page_offsets(pages)
    issues: dict[str, str] = {}
    if not all(page["verified"] and page["reviewer"].strip() for page in pages):
        issues["pages"] = _UNVERIFIED_PAGES
    for field in FIELDS:
        try:
            _field_evidence(field, state["annotations"][field], pages, offsets)
        except ValueError as error:
            issues[field] = str(error).removeprefix(f"{field}: ").capitalize()
    return issues


def validate_completion(state: ReviewState) -> dict[str, list[ReviewEvidence]]:
    """Enforce the original completion rules and return exact source evidence."""
    pages = state["pages"]
    if not all(page["verified"] and page["reviewer"].strip() for page in pages):
        raise ValueError(_UNVERIFIED_PAGES)
    offsets = _page_offsets(pages)
    return {
        field: _field_evidence(field, state["annotations"][field], pages, offsets)
        for field in FIELDS
    }
