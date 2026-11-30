"""Filesystem-backed review loading, validation, and revision-safe saving."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NotRequired, TypedDict, cast

from filelock import FileLock, Timeout
from pydantic import TypeAdapter, ValidationError

from oncoextract.config import Settings
from oncoextract.review.dataset_review import (
    FIELDS,
    STATUSES,
    DraftPage,
    ReviewAnnotation,
    ReviewDraft,
    ReviewState,
    new_review,
    reviewer_identity,
    update_page,
    validate_completion,
)

_REVIEW_ADAPTER = TypeAdapter(ReviewState)


class ReviewError(ValueError):
    """A scoped review failure with a message safe to show in the app."""


class ReviewConflictError(ReviewError):
    """The saved revision no longer matches the rendered form."""


class ReviewNotFoundError(ReviewError):
    """A required review input disappeared or is unavailable."""


@dataclass(frozen=True)
class LoadedReview:
    """The selected saved review and digest of its exact on-disk bytes."""

    state: ReviewState
    sha256: str


@dataclass(frozen=True)
class ReviewEdit:
    """The review snapshot and revision token bound to the displayed form."""

    state: ReviewState
    sha256: str | None


class MachinePage(DraftPage):
    """The draft page properties used by the persistent reviewer."""

    method: str


class MachineAnnotation(TypedDict):
    """An unverified suggestion shown at the reviewer's request."""

    variable_name: str
    draft: NotRequired[Any]


class MachineDraft(TypedDict):
    """The required properties of an installed or newly prepared draft."""

    report_id: str
    cohort: str
    source_pdf: str
    source_sha256: str
    draft_extraction_error: str | None
    pages: list[MachinePage]
    annotations: list[MachineAnnotation]


_DRAFT_ADAPTER = TypeAdapter(MachineDraft)


@dataclass(frozen=True)
class SourcePDF:
    """PDF bytes checked against their machine draft's recorded digest."""

    filename: str
    payload: bytes


def _report_filename(report_id: str) -> str:
    if (
        not isinstance(report_id, str)
        or not report_id
        or report_id in {".", ".."}
        or any(char in report_id for char in "/\\\0")
    ):
        raise ReviewError("The report identifier is invalid.")
    return f"{report_id}.json"


def _independent_root(settings: Settings) -> Path:
    return settings.review_dir / "independent"


def _reviewer_lane(reviewer: str) -> str:
    identity = reviewer_identity(reviewer)
    if not identity:
        raise ReviewError("Enter a reviewer name to open an independent review.")
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _validate_state(state: object, report_id: str) -> None:
    try:
        known = _REVIEW_ADAPTER.validate_python(state, strict=True)
    except ValidationError:
        raise ReviewError("The review does not match the supported JSON schema.") from None
    if known["report_id"] != report_id or not known["source_sha256"].strip():
        raise ReviewError("The review does not match the report's source identity.")
    if known["revision"] < 0 or known["status"] not in {"in_progress", "reviewed"}:
        raise ReviewError("The review has an invalid status or revision.")
    if any(
        field not in known["annotations"] or known["annotations"][field]["status"] not in STATUSES
        for field in FIELDS
    ):
        raise ReviewError("The review is missing a required field or documentation status.")
    if known["status"] == "reviewed":
        try:
            expected_evidence = validate_completion(known)
        except ValueError as error:
            raise ReviewError(str(error)) from None
        if "evidence" in known and any(
            known["evidence"].get(field) != spans for field, spans in expected_evidence.items()
        ):
            raise ReviewError("The saved evidence does not match the completed review.")


def _read_review(path: Path, report_id: str) -> LoadedReview | None:
    try:
        if path.is_symlink() or path.resolve() != path:
            raise ReviewError(
                "Review files must be stored directly in a configured review directory."
            )
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError:
        raise ReviewError("The saved review could not be read.") from None
    try:
        state: object = json.loads(data)
    except (ValueError, RecursionError):
        raise ReviewError("The saved review is not valid JSON.") from None
    _validate_state(state, report_id)
    return LoadedReview(cast(ReviewState, state), hashlib.sha256(data).hexdigest())


def _review_json(state: ReviewState) -> str:
    try:
        return json.dumps(state, indent=2)
    except (TypeError, ValueError, RecursionError):
        raise ReviewError("The review includes data that cannot be stored as JSON.") from None


def _replace_review(path: Path, state: ReviewState) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=".review-",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(_review_json(state))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@contextmanager
def _review_lock(path: Path) -> Iterator[None]:
    """Use the same revision lock for saves and adjudication reads."""
    lock_name = hashlib.sha256(path.name.encode("utf-8")).hexdigest()
    lock_path = path.with_name(f".review-{lock_name}.lock")
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    if lock_path.is_symlink() or lock_path.resolve() != lock_path:
        raise ReviewError("The review lock cannot be a symbolic link.")
    with FileLock(
        lock_path, timeout=5, mode=0o600, fallback_to_soft=False, preserve_lock_file=True
    ):
        yield


def _save_to_path(
    path: Path,
    baseline_path: Path | None,
    state: ReviewState,
    expected_revision: int,
    reviewer: str,
    action: str,
    *,
    expected_sha256: str | None = None,
) -> ReviewState:
    if not reviewer.strip():
        raise ReviewError("Enter your reviewer name.")
    if not action.strip():
        raise ReviewError("The review action is required.")
    report_id = state.get("report_id", "")
    _report_filename(report_id)
    _validate_state(state, report_id)
    try:
        with _review_lock(path):
            current = _read_review(path, report_id)
            if current is None and baseline_path is not None:
                current = _read_review(baseline_path, report_id)
            current_revision = current.state["revision"] if current is not None else 0
            if (
                current_revision != expected_revision
                or state["revision"] != expected_revision
                or (
                    expected_sha256 is not None
                    and (current is None or current.sha256 != expected_sha256)
                )
            ):
                raise ReviewConflictError(
                    "This report changed in another session. Reload before saving."
                )
            if current is None:
                if state["history"] or state["eligible_for_training"]:
                    raise ReviewError(
                        "A new review cannot include prior history or training approval."
                    )
            else:
                previous = current.state
                if previous["source_sha256"] != state["source_sha256"] or len(
                    previous["pages"]
                ) != len(state["pages"]):
                    raise ReviewError("The review does not match the report's source identity.")
                if (
                    previous["history"] != state["history"]
                    or previous["eligible_for_training"] != state["eligible_for_training"]
                ):
                    raise ReviewError(
                        "Existing review history and training approval cannot be changed."
                    )
            result = copy.deepcopy(state)
            result["revision"] += 1
            result["history"].append(
                {
                    "time": datetime.now(UTC).isoformat(),
                    "reviewer": reviewer.strip(),
                    "action": action,
                    "revision": result["revision"],
                }
            )
            _replace_review(path, result)
    except Timeout:
        raise ReviewConflictError("Another session is saving this report. Try again.") from None
    except OSError:
        raise ReviewError(
            "The review could not be saved. Check the review working directory."
        ) from None
    return result


class ReviewService:
    """Load read-only sources and update working reviews without lost revisions."""

    def __init__(self, settings: Settings, *, reviewer: str | None = None) -> None:
        self.settings = settings
        self.reviewer = " ".join(reviewer.split()) if reviewer is not None else None
        self.review_directory = (
            settings.review_dir
            if self.reviewer is None
            else _independent_root(settings) / _reviewer_lane(self.reviewer)
        )

    def review_roots(self) -> tuple[Path, ...]:
        """List snapshot roots in precedence order for this review lane."""
        if self.reviewer is not None:
            return (self.review_directory,)
        return (self.review_directory, self.settings.legacy_review_dir)

    def load(self, report_id: str) -> LoadedReview | None:
        """Load the working review, with an original fallback for shared reviews."""
        filename = _report_filename(report_id)
        for root in self.review_roots():
            active = _read_review(root / filename, report_id)
            if active is not None:
                return active
        return None

    def load_legacy(self, report_id: str) -> LoadedReview | None:
        """Load the original snapshot to check inherited review provenance."""
        filename = _report_filename(report_id)
        return _read_review(self.settings.legacy_review_dir / filename, report_id)

    def status_index(self) -> tuple[dict[str, str], int]:
        """Return statuses from saved reviews and the count of unreadable records."""
        try:
            review_ids = {path.stem for root in self.review_roots() for path in root.glob("*.json")}
        except OSError:
            raise ReviewError("The review directories could not be listed.") from None
        statuses: dict[str, str] = {}
        unreadable = 0
        for report_id in sorted(review_ids):
            try:
                review = self.load(report_id)
            except ReviewError:
                unreadable += 1
                continue
            if review is not None:
                statuses[report_id] = review.state["status"]
        return statuses, unreadable

    def draft_paths(self) -> list[Path]:
        """List draft files, giving originals precedence for duplicate report IDs."""
        try:
            paths = {
                path.parent.name: path
                for root in (self.settings.draft_output_dir, self.settings.draft_dir)
                for path in root.glob("*/*/draft.json")
            }
        except OSError:
            raise ReviewError("The draft directories could not be listed.") from None
        return sorted(paths.values(), key=lambda path: path.parts[-3:])

    def draft_version(self, path: Path) -> int:
        """Return the filesystem version used by the app's draft cache."""
        try:
            return path.stat().st_mtime_ns
        except OSError:
            raise ReviewNotFoundError("The machine draft could not be found.") from None

    def load_draft(self, path: Path) -> MachineDraft:
        """Load a compatible draft within a configured preparation directory."""
        try:
            resolved = path.resolve()
            if resolved != path or not any(
                resolved.is_relative_to(root)
                for root in (self.settings.draft_output_dir, self.settings.draft_dir)
            ):
                raise ReviewError("The machine draft must be inside a configured draft directory.")
            draft = _DRAFT_ADAPTER.validate_json(resolved.read_bytes(), strict=True)
        except FileNotFoundError:
            raise ReviewNotFoundError("The machine draft could not be found.") from None
        except (OSError, ValidationError):
            raise ReviewError("The machine draft could not be loaded.") from None
        _report_filename(draft["report_id"])
        if not draft["pages"] or draft["report_id"] != path.parent.name:
            raise ReviewError("The machine draft has an invalid report identifier or page count.")
        return draft

    def open_review(self, draft: MachineDraft) -> ReviewEdit:
        """Start a new review or bind a form to an existing source-matched revision."""
        loaded = self.load(draft["report_id"])
        if loaded is None:
            seed: ReviewDraft = {
                "report_id": draft["report_id"],
                "source_sha256": draft["source_sha256"],
                "pages": [{"text": page["text"]} for page in draft["pages"]],
            }
            return ReviewEdit(new_review(seed), None)
        state = loaded.state
        if state["source_sha256"] != draft["source_sha256"] or len(state["pages"]) != len(
            draft["pages"]
        ):
            raise ReviewError(
                "The draft source changed. Reconcile the preparation and review files."
            )
        return ReviewEdit(state, loaded.sha256)

    @staticmethod
    def bind_saved(state: ReviewState) -> ReviewEdit:
        """Bind an editor to its saved bytes even after a concurrent change."""
        return ReviewEdit(state, hashlib.sha256(_review_json(state).encode("utf-8")).hexdigest())

    def load_pdf(self, draft: MachineDraft) -> SourcePDF:
        """Read the configured source PDF and check the digest before rendering."""
        try:
            path = self.settings.resolve_pdf(draft["source_pdf"])
            payload = path.read_bytes()
        except (OSError, ValueError):
            raise ReviewError("The original PDF could not be opened.") from None
        if hashlib.sha256(payload).hexdigest() != draft["source_sha256"]:
            raise ReviewError(
                "Source PDF changed. Reconcile preparation and review files before continuing."
            )
        return SourcePDF(path.name, payload)

    @staticmethod
    def render_page(pdf_bytes: bytes, page: int) -> bytes:
        """Render a zero-based page from the same PDF bytes checked on load."""
        try:
            import pymupdf

            with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf:
                return pdf[page].get_pixmap(dpi=140, alpha=False).tobytes("png")
        except (ImportError, OSError, RuntimeError, ValueError, IndexError):
            raise ReviewError("The selected PDF page could not be rendered.") from None

    def _write_destination(self, report_id: str) -> Path:
        target = self.review_directory / _report_filename(report_id)
        if target.is_symlink() or target.resolve() != target:
            raise ReviewError("The writable review cannot be a symbolic link.")
        try:
            return self.settings.assert_write_path(target, within=self.review_directory)
        except ValueError as error:
            raise ReviewError(str(error)) from None

    def save(
        self,
        state: ReviewState,
        expected_revision: int,
        reviewer: str,
        action: str,
        *,
        expected_sha256: str | None = None,
    ) -> ReviewState:
        """Validate and replace a working review while holding its revision lock."""
        report_id = state.get("report_id", "")
        target = self._write_destination(report_id)
        baseline = self.settings.legacy_review_dir / target.name if self.reviewer is None else None
        if self.reviewer is not None:
            owner = reviewer_identity(self.reviewer)
            if reviewer_identity(reviewer) != owner:
                raise ReviewError("Save using the name that opened this independent review.")
            _validate_state(state, report_id)
            if any(
                entry["reviewer"] and reviewer_identity(entry["reviewer"]) != owner
                for records in (state["pages"], state["history"])
                for entry in records
            ):
                raise ReviewError("An independent review must contain only its owner's decisions.")
        return _save_to_path(
            target,
            baseline,
            state,
            expected_revision,
            reviewer,
            action,
            expected_sha256=expected_sha256,
        )

    def save_page(
        self, edit: ReviewEdit, index: int, text: str, verified: bool, reviewer: str
    ) -> ReviewState:
        """Update a single page and persist the revision bound to its form."""
        if not 0 <= index < len(edit.state["pages"]):
            raise ReviewError("The page is outside the review.")
        state = update_page(edit.state, index, text, verified, reviewer)
        return self.save(
            state,
            edit.state["revision"],
            reviewer,
            f"Saved page {index + 1}",
            expected_sha256=edit.sha256,
        )

    def save_annotations(
        self,
        edit: ReviewEdit,
        annotations: dict[str, ReviewAnnotation],
        reviewer: str,
        *,
        complete: bool,
    ) -> ReviewState:
        """Save the four field decisions and compute evidence on completion."""
        if set(annotations) != set(FIELDS):
            raise ReviewError("A decision is required for each review field.")
        state = copy.deepcopy(edit.state)
        for name in FIELDS:
            state["annotations"][name].update(annotations[name])
        state["status"] = "in_progress"
        if complete:
            _validate_state(state, state["report_id"])
            try:
                state["evidence"] = validate_completion(state)
            except ValueError as error:
                raise ReviewError(str(error)) from None
            state["status"] = "reviewed"
        else:
            state.pop("evidence", None)
        return self.save(
            state,
            edit.state["revision"],
            reviewer,
            "Completed review" if complete else "Saved annotations",
            expected_sha256=edit.sha256,
        )
