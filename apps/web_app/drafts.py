"""Short-lived document verification and extraction state for authenticated sessions."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock
from time import monotonic
from typing import Any, Literal
from uuid import uuid4

from oncoextract.config import Settings
from oncoextract.io.report_input import (
    MAX_REPORT_CHARS,
    ReportInputError,
    find_direct_identifier_labels,
    prepare_report,
)
from oncoextract.io.upload_processor import extract_non_pdf_text
from oncoextract.ocr.ocr_service import OCRService
from oncoextract.ocr.pdf_processor import (
    assemble_accepted_text,
    process_pdf,
)
from oncoextract.review.review_workflow import ReviewSnapshot
from oncoextract.schemas import ExtractionResult, ProcessedDocument, ProcessedPage


class DraftError(ValueError):
    """Carry a request-safe message and state-transition HTTP status."""

    def __init__(self, message: str, *, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass
class Draft:
    """A session-owned source report and its current review state."""

    source: Literal["synthetic", "pasted", "uploaded"]
    text: str = ""
    verified: bool = False
    document: ProcessedDocument | None = None
    original_pdf: bytes | None = None
    id: str = field(default_factory=lambda: uuid4().hex)
    revision: int = 1
    result: ExtractionResult | None = None
    review: ReviewSnapshot | None = None
    last_used: float = field(default_factory=monotonic)

    def snapshot(self) -> dict[str, Any]:
        """Serialize only information useful for the active browser workspace."""
        pages = self.document.pages if self.document is not None else []
        return {
            "id": self.id,
            "revision": self.revision,
            "kind": "pdf" if self.document is not None else "text",
            "source": self.source,
            "text": self.text,
            "verified": all(page.accepted for page in pages) if pages else self.verified,
            "pages": [
                {
                    "page_number": page.page_number,
                    "text": page.authoritative_text,
                    "accepted": page.accepted,
                    "excluded_as_blank": page.excluded_as_blank,
                    "extraction_method": page.extraction_method,
                    "quality": page.quality.label,
                }
                for page in pages
            ],
            "result": self.result.model_dump(mode="json") if self.result is not None else None,
            "reviewed": self.review is not None,
            "review": self.review.model_dump(mode="json") if self.review is not None else None,
        }

    def update_text(self, text: str, verified: bool, *, demo: bool) -> None:
        """Replace canonical text and invalidate results derived from previous verification."""
        if self.document is not None:
            raise DraftError("Verify this document one PDF page at a time.")
        report = prepare_report(text, source=self.source, approved=True)
        canonical = report["text"]
        if demo and canonical != self.text:
            raise DraftError("The hosted demo uses fixed synthetic source text.", status_code=403)
        if canonical != self.text or verified != self.verified:
            self.text = canonical
            self.verified = verified
            self._invalidate()

    def update_page(self, number: int, text: str, accepted: bool, excluded: bool) -> None:
        """Record an explicit page verification or blank-page exclusion."""
        if self.document is None or not 1 <= number <= len(self.document.pages):
            raise DraftError("That PDF page is not available.", status_code=404)
        if excluded and (text.strip() or not accepted):
            raise DraftError(
                "Clear a blank page's transcription and explicitly verify its exclusion."
            )
        if accepted and not excluded and not text.strip():
            raise DraftError(
                "Add a transcription before verifying this page, or exclude it as blank."
            )
        _screen_text(text)
        page = self.document.pages[number - 1]
        other_characters = sum(
            len(other.authoritative_text) for other in self.document.pages if other is not page
        )
        if other_characters + len(text) > MAX_REPORT_CHARS:
            raise DraftError("The verified document exceeds the report text limit.")
        if (text, accepted, excluded) != (
            page.authoritative_text,
            page.accepted,
            page.excluded_as_blank,
        ):
            payload = page.model_dump()
            payload.update(corrected_text=text, accepted=accepted, excluded_as_blank=excluded)
            self.document.pages[number - 1] = ProcessedPage.model_validate(payload)
            self._invalidate()

    def as_report(self) -> dict[str, Any]:
        """Build the same verified source contract used by the existing runtime."""
        if self.document is None:
            if not self.verified:
                raise DraftError("Verify the source text before running extraction.")
            return prepare_report(self.text, source=self.source, approved=True)
        if not all(page.accepted for page in self.document.pages):
            raise DraftError("Verify every PDF page or explicitly exclude it as blank.")
        text, ranges = assemble_accepted_text(self.document)
        report = prepare_report(text, source=self.source, approved=True)
        if report["text"] == text:
            report["page_ranges"] = ranges
        report["processed_document"] = self.document.model_dump(mode="json")
        return report

    def _invalidate(self) -> None:
        self.result = None
        self.review = None
        self.revision += 1


def _screen_text(text: str) -> None:
    """Apply document size and direct identifier checks before previewing text."""
    if len(text) > MAX_REPORT_CHARS:
        raise DraftError("The source exceeds the report text limit.")
    if find_direct_identifier_labels(text):
        raise ReportInputError("Remove or redact direct identifiers before loading this report.")


def uploaded_draft(filename: str, payload: bytes, settings: Settings, *, approved: bool) -> Draft:
    """Process a supported file using the shared input and OCR validators."""
    if not approved:
        raise DraftError("Confirm that the document is approved for processing.")
    if filename.lower().endswith(".pdf"):
        document = process_pdf(
            filename,
            payload,
            ocr_service=OCRService(
                tesseract_command=settings.tesseract_command, timeout=settings.ocr_timeout_seconds
            ),
            ocr_language=settings.ocr_language,
            ocr_page_segmentation=settings.ocr_page_segmentation,
        )
        _screen_text("\n\n".join(page.authoritative_text for page in document.pages))
        return Draft("uploaded", document=document, original_pdf=payload)
    text = prepare_report(
        extract_non_pdf_text(filename, payload), source="uploaded", approved=approved
    )["text"]
    return Draft("uploaded", text=text)


class DraftBank:
    """Bound memory and serialize updates without ever storing raw account tokens."""

    def __init__(self, *, capacity: int = 8, idle_seconds: float = 30 * 60) -> None:
        self._capacity = capacity
        self._idle_seconds = idle_seconds
        self._drafts: dict[bytes, Draft] = {}
        self._active: set[bytes] = set()
        self._revoked: set[bytes] = set()
        self._lock = Lock()

    @contextmanager
    def session(self, token: str) -> Iterator[bytes]:
        """Give one worker exclusive access to a session's private draft state."""
        key = hashlib.sha256(token.encode()).digest()
        with self._lock:
            if key in self._active:
                raise DraftError(
                    "A workspace action is already running. Retry in a moment.", status_code=409
                )
            self._active.add(key)
        try:
            yield key
        finally:
            with self._lock:
                self._active.remove(key)
                self._revoked.discard(key)
                if draft := self._drafts.get(key):
                    draft.last_used = monotonic()

    def sweep(self) -> None:
        """Release idle documents, keeping drafts that an active worker is using."""
        with self._lock:
            self._sweep()

    def _sweep(self) -> None:
        cutoff = monotonic() - self._idle_seconds
        expired = [
            key
            for key, draft in self._drafts.items()
            if key not in self._active and draft.last_used <= cutoff
        ]
        for key in expired:
            del self._drafts[key]

    def get(self, key: bytes) -> Draft | None:
        """Return the current draft while its session lease is held."""
        with self._lock:
            draft = self._drafts.get(key)
            if draft is not None and draft.last_used <= monotonic() - self._idle_seconds:
                del self._drafts[key]
                return None
            return draft

    def replace(self, key: bytes, draft: Draft) -> None:
        """Install a new draft, preserving the old one if capacity is exhausted."""
        with self._lock:
            self._require_active(key)
            self._sweep()
            if key not in self._drafts and len(self._drafts) >= self._capacity:
                raise DraftError(
                    "The workspace is at document capacity. Retry shortly.", status_code=503
                )
            self._drafts[key] = draft

    def clear(self, key: bytes) -> None:
        """Forget the current document and derived data for one session."""
        with self._lock:
            self._drafts.pop(key, None)

    def revoke(self, token: str) -> None:
        """Clear the report and deny results from an in-progress signed-out request."""
        key = hashlib.sha256(token.encode()).digest()
        with self._lock:
            self._drafts.pop(key, None)
            if key in self._active:
                self._revoked.add(key)

    def ensure_current(self, key: bytes) -> None:
        """Refuse a response for a task interrupted by sign-out."""
        with self._lock:
            self._require_active(key)

    def _require_active(self, key: bytes) -> None:
        if key in self._revoked:
            raise DraftError("Sign in to continue.", status_code=401)
