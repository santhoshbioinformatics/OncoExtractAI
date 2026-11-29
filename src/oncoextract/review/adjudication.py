"""Compare independent decisions and publish immutable adjudicated labels."""

from __future__ import annotations

import copy
import json
import re
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, TypedDict

from filelock import Timeout
from pydantic import TypeAdapter, ValidationError

from oncoextract.config import Settings
from oncoextract.io.artifacts import write_text_once
from oncoextract.review.dataset_review import (
    FIELDS,
    ReviewState,
    is_ai_assisted_review,
    is_ai_assisted_reviewer,
    reviewer_identity,
    validate_completion,
)
from oncoextract.review.service import (
    LoadedReview,
    ReviewConflictError,
    ReviewError,
    ReviewService,
    _independent_root,
    _read_review,
    _report_filename,
    _review_lock,
    _reviewer_lane,
)

DecisionSource = Literal["first", "second"]


class CandidateReference(TypedDict):
    """A reviewer and the precise independent snapshot used in adjudication."""

    reviewer: str
    revision: int
    sha256: str


class AdjudicationProvenance(TypedDict):
    """Review sources and choices linked to one final report."""

    schema_version: Literal[1]
    finalized_at: str
    adjudicator: str
    reviewers: dict[DecisionSource, CandidateReference]
    transcript: DecisionSource
    field_sources: dict[str, DecisionSource]


class _FinalState(ReviewState):
    adjudication: AdjudicationProvenance


_PROVENANCE_ADAPTER = TypeAdapter(AdjudicationProvenance)


@dataclass(frozen=True)
class CandidateReview:
    """A completed independent review available for comparison."""

    reviewer: str
    snapshot: LoadedReview
    ai_assisted: bool


@dataclass(frozen=True)
class AdjudicatedReview:
    """The finalized review, its exact digest, and decision provenance."""

    state: ReviewState
    sha256: str
    provenance: AdjudicationProvenance


def _is_digest(value: str) -> bool:
    return re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _reference(candidate: CandidateReview) -> CandidateReference:
    return {
        "reviewer": candidate.reviewer,
        "revision": candidate.snapshot.state["revision"],
        "sha256": candidate.snapshot.sha256,
    }


def _candidate(snapshot: LoadedReview, lane: str) -> CandidateReview | None:
    state = snapshot.state
    if state["status"] != "reviewed" or not state["history"] or state["revision"] < 1:
        return None
    reviewer = state["history"][-1]["reviewer"].strip()
    if not reviewer or _reviewer_lane(reviewer) != lane:
        return None
    return CandidateReview(reviewer, snapshot, is_ai_assisted_review(state))


def _validate_provenance(provenance: AdjudicationProvenance, state: ReviewState) -> None:
    references = provenance["reviewers"]
    if (
        set(references) != {"first", "second"}
        or set(provenance["field_sources"]) != set(FIELDS)
        or not reviewer_identity(provenance["adjudicator"])
        or any(
            not reviewer_identity(entry["reviewer"])
            or entry["revision"] < 1
            or not _is_digest(entry["sha256"])
            for entry in references.values()
        )
        or len({reviewer_identity(entry["reviewer"]) for entry in references.values()}) != 2
        or not _is_digest(state["source_sha256"])
    ):
        raise ReviewError("The saved adjudication has invalid source references.")
    if (
        is_ai_assisted_review(state)
        or is_ai_assisted_reviewer(provenance["adjudicator"])
        or any(is_ai_assisted_reviewer(entry["reviewer"]) for entry in references.values())
    ):
        raise ReviewError("AI-assisted attribution is ineligible for final human labels.")
    if (
        state["status"] != "reviewed"
        or not state["pages"]
        or not state["history"]
        or "evidence" not in state
    ):
        raise ReviewError("The saved adjudication is not a completed review.")


class AdjudicationService:
    """Compare selected reviews and publish final labels in a separate directory."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _lanes(self) -> list[Path]:
        try:
            return sorted(
                path
                for path in _independent_root(self.settings).glob("*")
                if _is_digest(path.name) and not path.is_symlink() and path.is_dir()
            )
        except OSError:
            raise ReviewError("Could not list the independent review directory.") from None

    def report_ids(self) -> list[str]:
        """List saved independent report IDs using filenames only."""
        try:
            return sorted({path.stem for lane in self._lanes() for path in lane.glob("*.json")})
        except OSError:
            raise ReviewError("Could not list reports for adjudication.") from None

    def finalized_report_ids(self) -> list[str]:
        """List published final report IDs using filenames only."""
        try:
            return sorted(path.stem for path in self.settings.adjudication_dir.glob("*.json"))
        except OSError:
            raise ReviewError("Could not list the adjudication directory.") from None

    def candidates(self, report_id: str) -> list[CandidateReview]:
        """Load completed independent reviews for one selected report."""
        filename = _report_filename(report_id)
        candidates: list[CandidateReview] = []
        for lane in self._lanes():
            loaded = _read_review(lane / filename, report_id)
            if loaded is not None and (candidate := _candidate(loaded, lane.name)) is not None:
                candidates.append(candidate)
        return sorted(candidates, key=lambda candidate: reviewer_identity(candidate.reviewer))

    def load(self, report_id: str) -> AdjudicatedReview | None:
        """Load a completed, human-only final snapshot and its provenance."""
        filename = _report_filename(report_id)
        record = _read_review(self.settings.adjudication_dir / filename, report_id)
        if record is None:
            return None
        try:
            provenance = _PROVENANCE_ADAPTER.validate_python(
                record.state.get("adjudication"), strict=True
            )
        except ValidationError:
            raise ReviewError("The saved adjudication has invalid provenance.") from None
        _validate_provenance(provenance, record.state)
        return AdjudicatedReview(record.state, record.sha256, provenance)

    def _destination(self, report_id: str) -> Path:
        directory = self.settings.adjudication_dir
        independent = _independent_root(self.settings)
        if directory == self.settings.review_dir or directory.is_relative_to(independent):
            raise ReviewError("Configure an adjudication directory separate from review snapshots.")
        target = directory / _report_filename(report_id)
        if target.is_symlink() or target.resolve() != target:
            raise ReviewError("The final review cannot be a symbolic link.")
        try:
            return self.settings.assert_write_path(target, within=directory)
        except ValueError as error:
            raise ReviewError(str(error)) from None

    def finalize(
        self,
        report_id: str,
        first: CandidateReview,
        second: CandidateReview,
        *,
        transcript: DecisionSource,
        field_sources: dict[str, DecisionSource],
        adjudicator: str,
    ) -> AdjudicatedReview:
        """Validate and publish the choices against two still-current reviews."""
        actor = " ".join(adjudicator.split())
        if not actor:
            raise ReviewError("Enter the adjudicator name.")
        if is_ai_assisted_reviewer(actor):
            raise ReviewError("An AI-assisted adjudicator cannot publish final human labels.")
        if reviewer_identity(first.reviewer) == reviewer_identity(second.reviewer):
            raise ReviewError("Choose two different reviewers.")
        if (
            transcript not in {"first", "second"}
            or set(field_sources) != set(FIELDS)
            or any(source not in {"first", "second"} for source in field_sources.values())
        ):
            raise ReviewError("Choose one transcription and an answer for each field.")
        destination = self._destination(report_id)
        input_reviews: dict[DecisionSource, CandidateReview] = {"first": first, "second": second}
        source_paths = {
            source: ReviewService(self.settings, reviewer=candidate.reviewer)._write_destination(
                report_id
            )
            for source, candidate in input_reviews.items()
        }
        try:
            # Both reviews remain unchanged between validation and publication.
            with ExitStack() as stack:
                for path in sorted(source_paths.values()):
                    stack.enter_context(_review_lock(path))
                checked: dict[DecisionSource, CandidateReview] = {}
                for source, path in source_paths.items():
                    snapshot = _read_review(path, report_id)
                    if snapshot is None or snapshot.sha256 != input_reviews[source].snapshot.sha256:
                        raise ReviewConflictError(
                            "A reviewer updated their decisions. Reload both reviews before finalizing."
                        )
                    candidate = _candidate(snapshot, path.parent.name)
                    if candidate is None:
                        raise ReviewError("Both independent reviews must be complete.")
                    if candidate.ai_assisted:
                        raise ReviewError(
                            "AI-assisted reviews can be compared but cannot produce final human labels."
                        )
                    checked[source] = candidate
                return self._publish(
                    destination, report_id, checked, transcript, field_sources, actor
                )
        except Timeout:
            raise ReviewConflictError("A reviewer is saving. Try again after the update.") from None
        except OSError:
            raise ReviewError(
                "Could not save the final review in the adjudication directory."
            ) from None

    def _publish(
        self,
        destination: Path,
        report_id: str,
        checked: dict[DecisionSource, CandidateReview],
        transcript: DecisionSource,
        field_sources: dict[str, DecisionSource],
        actor: str,
    ) -> AdjudicatedReview:
        state = checked[transcript].snapshot.state
        other = checked["second" if transcript == "first" else "first"].snapshot.state
        if (
            not _is_digest(state["source_sha256"])
            or state["source_sha256"] != other["source_sha256"]
            or not state["pages"]
            or len(state["pages"]) != len(other["pages"])
        ):
            raise ReviewError("Both reviews must reference the same original PDF and page count.")

        references = {source: _reference(candidate) for source, candidate in checked.items()}
        finalized_at = datetime.now(UTC).isoformat()
        provenance: AdjudicationProvenance = {
            "schema_version": 1,
            "finalized_at": finalized_at,
            "adjudicator": actor,
            "reviewers": references,
            "transcript": transcript,
            "field_sources": field_sources.copy(),
        }
        final: _FinalState = {
            "report_id": report_id,
            "source_sha256": state["source_sha256"],
            "revision": 1,
            "status": "reviewed",
            "eligible_for_training": False,
            "pages": copy.deepcopy(state["pages"]),
            "annotations": {
                field: copy.deepcopy(
                    checked[field_sources[field]].snapshot.state["annotations"][field]
                )
                for field in FIELDS
            },
            "history": [
                {
                    "time": finalized_at,
                    "reviewer": actor,
                    "action": "Finalized adjudication",
                    "revision": 1,
                }
            ],
            "adjudication": provenance,
        }
        try:
            final["evidence"] = validate_completion(final)
        except ValueError as error:
            raise ReviewError(
                f"The selected transcription and answers do not align. {error}"
            ) from None

        prior = self.load(report_id)
        if prior is not None:
            previous = prior.provenance
            if (
                previous["reviewers"] == references
                and previous["transcript"] == transcript
                and previous["field_sources"] == field_sources
                and reviewer_identity(previous["adjudicator"]) == reviewer_identity(actor)
            ):
                return prior
            raise ReviewConflictError("This report already has a final adjudication.")

        try:
            write_text_once(destination, json.dumps(final, ensure_ascii=False, indent=2) + "\n")
        except FileExistsError:
            raise ReviewConflictError("This report already has a final adjudication.") from None
        loaded = self.load(report_id)
        if loaded is None:
            raise ReviewError("Could not reload the final review after publishing.")
        return loaded

    def export_json(self, report_id: str | None = None) -> str:
        """Export finalized labels and provenance without pages, notes, or quotes."""
        report_ids = self.finalized_report_ids() if report_id is None else [report_id]
        rows = []
        for key in report_ids:
            finalized = self.load(key)
            if finalized is None:
                raise ReviewError("The final adjudication could not be found.")
            state = finalized.state
            evidence = state.get("evidence", {})
            rows.append(
                {
                    "report_id": key,
                    "source_sha256": state["source_sha256"],
                    "final_review_sha256": finalized.sha256,
                    "adjudication": finalized.provenance,
                    "fields": {
                        field: {
                            "value": state["annotations"][field]["value"],
                            "status": state["annotations"][field]["status"],
                            "evidence_offsets": [
                                {
                                    "page": span["page"],
                                    "start_offset": span["start_offset"],
                                    "end_offset": span["end_offset"],
                                }
                                for span in evidence.get(field, [])
                            ],
                        }
                        for field in FIELDS
                    },
                }
            )
        return json.dumps({"schema_version": 1, "records": rows}, ensure_ascii=False, indent=2)
