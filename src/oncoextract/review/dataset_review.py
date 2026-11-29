"""Persistent human review, separate from machine-generated preparation files."""

import copy
import json
import os
import tempfile
from datetime import UTC, datetime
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
    """Check the current revision, then replace the writable review snapshot.

    The legacy snapshot supplies the initial revision if the overlay is absent.
    """
    if not reviewer.strip():
        raise ValueError("Enter your reviewer name.")
    destination = Path(path).expanduser()
    if destination.is_symlink():
        raise ValueError("The writable review cannot be a symbolic link.")
    path = get_settings().assert_unprotected(destination)
    current_path = path if path.exists() else baseline_path
    current = (
        json.loads(current_path.read_text(encoding="utf-8"))
        if current_path is not None and current_path.exists()
        else {"revision": 0}
    )
    if current["revision"] != expected_revision:
        raise ValueError("This report changed in another session. Reload before saving.")
    result = copy.deepcopy(state)
    result["revision"] = expected_revision + 1
    result["history"].append(
        {
            "time": datetime.now(UTC).isoformat(),
            "reviewer": reviewer.strip(),
            "action": action,
            "revision": result["revision"],
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as f:
            temporary = Path(f.name)
            json.dump(result, f, indent=2)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return result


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
    result["pages"][index] = {"text": text, "verified": verified, "reviewer": reviewer}
    if not verified:
        result["status"] = "in_progress"
        result.pop("evidence", None)
    return result


def validate_completion(state: ReviewState) -> dict[str, list[ReviewEvidence]]:
    """Enforce the original completion rules and return exact source evidence."""
    if not all(p["verified"] and p["reviewer"].strip() for p in state["pages"]):
        raise ValueError("Verify and save every page before completing the report.")
    offsets, offset = [], 0
    for page in state["pages"]:
        offsets.append(offset)
        offset += len(page["text"]) + 2
    evidence: dict[str, list[ReviewEvidence]] = {}
    for name in FIELDS:
        a = state["annotations"][name]
        status = a["status"]
        if status not in STATUSES or status in ("pending", "manual_review_required"):
            raise ValueError(f"{name}: resolve the field or leave the report in progress.")
        if status == "supported" and not a["value"].strip():
            raise ValueError(f"{name}: a supported field needs a value.")
        if status in ("not_documented", "negated", "conflicting") and a["value"].strip():
            raise ValueError(f"{name}: this status must not select a value.")
        if status != "not_documented" and not a["quote"].strip():
            raise ValueError(f"{name}: paste exact supporting text.")
        if status in ("conflicting", "uncertain") and not a["notes"].strip():
            raise ValueError(f"{name}: explain the conflict or uncertainty in notes.")
        evidence[name] = []
        if a["quote"]:
            if not 1 <= a["page"] <= len(state["pages"]):
                raise ValueError(f"{name}: invalid evidence page.")
            text = state["pages"][a["page"] - 1]["text"]
            if text.count(a["quote"]) != 1:
                raise ValueError(
                    f"{name}: quote must match once on its page. Include more context."
                )
            start = offsets[a["page"] - 1] + text.index(a["quote"])
            evidence[name] = [
                {
                    "text": a["quote"],
                    "start_offset": start,
                    "end_offset": start + len(a["quote"]),
                    "page": a["page"],
                }
            ]
    return evidence
