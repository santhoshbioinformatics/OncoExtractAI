"""Audited PDF transcriptions, evidence-checked extraction, and review drafts."""

from __future__ import annotations

import inspect
import json
import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
from pathlib import Path
from typing import Literal, cast

import pymupdf
from pydantic import BaseModel, Field, StrictBool, ValidationError

from oncoextract.config import Settings
from oncoextract.extraction.workflow import (
    ExtractionPipelineError,
    artifact_version,
    run_extraction_pipeline,
)
from oncoextract.io.artifacts import write_text_once
from oncoextract.models.ml_model import MLModelError, PathologyMLExtractor, model_path_for_method
from oncoextract.ocr.ocr_service import OCRService, OCRServiceError
from oncoextract.ocr.pdf_processor import (
    MAX_PDF_BYTES,
    MAX_PDF_PAGES,
    PDFProcessingError,
    render_page_image,
    validate_pdf_upload,
)
from oncoextract.pipeline.cache import ReceiptError, stage_artifact, stage_key
from oncoextract.review.queue import draft_needs_attention, record_draft_attention
from oncoextract.review.service import MachineDraft, ReviewError
from oncoextract.schemas import CORE_VARIABLES, ExtractionResult, VariableExtraction

PreparationStage = Literal["ocr", "extract", "draft"]
_OCR_VERSION = 1
_EXTRACTION_VERSION = 1
_DRAFT_VERSION = 1
_OCR_DPI = 300
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class PreparationSummary:
    """Redacted counts for one run over the audit manifest."""

    stage: PreparationStage
    total: int
    processed: int
    cached: int
    failed: int
    failures: dict[str, int]


class PreparationError(ValueError):
    """A sanitized reason for a failed report or unopenable audit manifest."""


class _AuditPage(BaseModel):
    needs_ocr_review: StrictBool


class _AuditReport(BaseModel):
    path: str
    dataset: Literal["LUAD", "LUSC"]
    case: str
    pages: list[_AuditPage] = Field(min_length=1)

    @property
    def report_id(self) -> str:
        return f"{self.dataset}_{Path(self.path).stem}"


class _Page(BaseModel):
    page: int
    method: Literal["native", "ocr", "native_fallback_empty_ocr"]
    native_text: str
    text: str
    ocr_error: None = None
    text_review_status: Literal["pending"] = "pending"
    flagged_by_audit: bool
    start_offset: int
    end_offset: int


class _OCRArtifact(BaseModel):
    pages: list[_Page] = Field(min_length=1)

    @property
    def report_text(self) -> str:
        return "\n\n".join(page.text for page in self.pages)


class _ExtractionArtifact(BaseModel):
    result: ExtractionResult | None
    error: Literal["empty_source_text"] | None = None


def _load_manifest(settings: Settings) -> list[_AuditReport | None]:
    try:
        payload = json.loads(settings.audit_manifest.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise PreparationError("audit_manifest_unavailable") from error
    if not isinstance(payload, dict) or not isinstance(reports := payload.get("reports"), list):
        raise PreparationError("audit_manifest_invalid")
    parsed: list[_AuditReport | None] = []
    for report in reports:
        try:
            parsed.append(_AuditReport.model_validate(report))
        except ValidationError:
            parsed.append(None)
    return parsed


def _read_source(settings: Settings, reference: str) -> tuple[Path, bytes]:
    try:
        source = settings.resolve_pdf(reference)
    except (OSError, ValueError, RuntimeError) as error:
        raise PreparationError("source_path_invalid") from error
    try:
        with source.open("rb") as handle:
            payload = handle.read(MAX_PDF_BYTES + 1)
    except OSError as error:
        raise PreparationError("source_pdf_unavailable") from error
    try:
        validate_pdf_upload(source.name, payload)
    except PDFProcessingError as error:
        raise PreparationError("source_pdf_invalid") from error
    return source, payload


def _annotation(name: str, result: VariableExtraction | None) -> dict[str, object]:
    return {
        "variable_name": name,
        "suggestion_source": "logistic_regression_not_gold"
        if result is not None
        else "unavailable",
        "draft": result.model_dump(mode="json") if result is not None else None,
        "review_status": "pending",
        "reviewer": None,
        "gold_value": None,
        "gold_documentation_status": None,
        "gold_evidence": [],
        "review_notes": "",
    }


class _Preparation:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.draft_attention: dict[Path, bool] = {}
        self.service = OCRService(
            tesseract_command=settings.tesseract_command, timeout=settings.ocr_timeout_seconds
        )

    @cached_property
    def ocr_runtime_version(self) -> str | None:
        try:
            return self.service.fingerprint(self.settings.ocr_language)
        except OCRServiceError:
            return None

    @cached_property
    def ocr_code_version(self) -> str:
        package = Path(__file__).resolve().parents[1]
        module_hashes = [
            sha256((package / name).read_bytes()).hexdigest()
            for name in ("ocr/ocr_service.py", "ocr/pdf_processor.py")
        ]
        return stage_key(
            pymupdf.VersionBind,
            module_hashes,
            inspect.getsource(self._extract_pages),
            _OCRArtifact.model_json_schema(),
        )

    @cached_property
    def model_path(self) -> Path:
        return model_path_for_method("ml", settings=self.settings)

    @cached_property
    def model_version(self) -> str:
        try:
            return artifact_version(self.model_path, "ml")
        except OSError as error:
            raise PreparationError("model_unavailable") from error

    @cached_property
    def model(self) -> PathologyMLExtractor:
        try:
            model = PathologyMLExtractor.load(self.model_path, method="ml")
            if artifact_version(self.model_path, "ml") != self.model_version:
                raise PreparationError("model_changed_during_run")
            return model
        except (MLModelError, OSError) as error:
            raise PreparationError("model_unavailable") from error

    def ocr(
        self, pdf_bytes: bytes, source_digest: str, flags: list[bool]
    ) -> tuple[str, _OCRArtifact, bool]:
        settings = self.settings
        use_ocr = any(flags)
        engine = self.ocr_runtime_version if use_ocr else None
        if use_ocr and engine is None:
            raise PreparationError("ocr_engine_unavailable")
        key = stage_key(
            _OCR_VERSION,
            self.ocr_code_version,
            source_digest,
            flags,
            settings.ocr_language,
            settings.ocr_page_segmentation,
            _OCR_DPI,
            engine,
        )
        artifact, cached = stage_artifact(
            settings, "ocr", key, _OCRArtifact, lambda: self._extract_pages(pdf_bytes, flags)
        )
        return key, artifact, cached

    def _extract_pages(self, pdf_bytes: bytes, flags: list[bool]) -> _OCRArtifact:
        pages: list[_Page] = []
        offset = 0
        try:
            with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
                if document.needs_pass or not 1 <= document.page_count <= MAX_PDF_PAGES:
                    raise PreparationError("source_pdf_invalid")
                if document.page_count != len(flags):
                    raise PreparationError("audit_page_count_mismatch")
                for index, flagged in enumerate(flags):
                    page = document[index]
                    native = page.get_text("text").strip()
                    method: Literal["native", "ocr", "native_fallback_empty_ocr"] = "native"
                    text = native
                    if flagged:
                        ocr = self.service.extract_text(
                            render_page_image(page, dpi=_OCR_DPI),
                            language=self.settings.ocr_language,
                            page_segmentation=self.settings.ocr_page_segmentation,
                        )
                        text = ocr or native
                        method = "ocr" if ocr else "native_fallback_empty_ocr"
                    end = offset + len(text)
                    pages.append(
                        _Page(
                            page=index + 1,
                            method=method,
                            native_text=native,
                            text=text,
                            flagged_by_audit=flagged,
                            start_offset=offset,
                            end_offset=end,
                        )
                    )
                    offset = end + 2
        except OCRServiceError as error:
            raise PreparationError("ocr_page_failed") from error
        except (pymupdf.FileDataError, PDFProcessingError, OSError, RuntimeError) as error:
            raise PreparationError("source_pdf_unreadable") from error
        return _OCRArtifact(pages=pages)

    def extract(
        self, report: _AuditReport, source_digest: str, ocr_key: str, ocr: _OCRArtifact
    ) -> tuple[str, _ExtractionArtifact, bool]:
        text = ocr.report_text
        key = stage_key(
            _EXTRACTION_VERSION,
            ocr_key,
            report.report_id,
            report.dataset,
            self.model_version if text.strip() else None,
        )

        def compute() -> _ExtractionArtifact:
            if not text.strip():
                return _ExtractionArtifact(result=None, error="empty_source_text")
            metadata = {
                "report_id": report.report_id,
                "cancer_type": report.dataset,
                "text": text,
                "source_report_digest": f"sha256:{source_digest}",
                "page_ranges": [
                    (page.page, page.start_offset, page.end_offset) for page in ocr.pages
                ],
            }
            try:
                result = run_extraction_pipeline(
                    metadata, "ml", model=self.model, model_version=self.model_version
                )
            except ExtractionPipelineError as error:
                raise PreparationError("extraction_failed") from error
            return _ExtractionArtifact(result=result)

        artifact, cached = stage_artifact(
            self.settings, "extract", key, _ExtractionArtifact, compute
        )
        return key, artifact, cached

    def draft(
        self,
        report: _AuditReport,
        source: Path,
        source_digest: str,
        ocr: _OCRArtifact,
        extraction_key: str,
        extraction: _ExtractionArtifact,
    ) -> bool:
        root = self.settings.draft_output_dir
        target = self.settings.assert_write_path(
            root / report.dataset / report.report_id / "draft.json", within=root
        )
        suggestions = (
            {variable.variable_name: variable for variable in extraction.result.variables}
            if extraction.result is not None
            else {}
        )
        source_reference = self.settings.pdf_reference(source)
        payload = {
            "report_id": report.report_id,
            "cohort": report.dataset,
            "case_id": report.case,
            "source_pdf": source_reference,
            "source_sha256": source_digest,
            "eligible_for_training": False,
            "text_review_status": "pending",
            "pages": [page.model_dump(mode="json") for page in ocr.pages],
            "text": ocr.report_text,
            "annotations": [_annotation(name, suggestions.get(name)) for name in CORE_VARIABLES],
            "draft_extraction_error": extraction.error,
            "pipeline_key": stage_key(
                _DRAFT_VERSION, extraction_key, report.case, source_reference
            ),
        }
        content = json.dumps(payload, indent=2, ensure_ascii=False)
        try:
            created = write_text_once(target, content)
        except FileExistsError as error:
            raise PreparationError("draft_output_conflict") from error
        self.draft_attention[target] = draft_needs_attention(cast(MachineDraft, payload))
        return not created

    def prepare(self, stage: PreparationStage, report: _AuditReport) -> bool:
        source, data = _read_source(self.settings, report.path)
        digest = sha256(data).hexdigest()
        ocr_key, ocr, cached = self.ocr(
            data, digest, [item.needs_ocr_review for item in report.pages]
        )
        if stage == "ocr":
            return cached
        extraction_key, extraction, cached = self.extract(report, digest, ocr_key, ocr)
        if stage == "extract":
            return cached
        return self.draft(report, source, digest, ocr, extraction_key, extraction)


def run_preparation(
    settings: Settings,
    stage: PreparationStage,
    progress: Callable[[int, int, str], None] | None = None,
) -> PreparationSummary:
    """Run an audited preparation stage, reusing completed prerequisites."""
    reports = _load_manifest(settings)
    ids = Counter(report.report_id for report in reports if report is not None)
    preparation = _Preparation(settings)
    failures: Counter[str] = Counter()
    processed = cached = 0

    for number, report in enumerate(reports, start=1):
        try:
            if report is None:
                raise PreparationError("audit_record_invalid")
            if ids[report.report_id] > 1:
                raise PreparationError("duplicate_report_id")
            if preparation.prepare(stage, report):
                cached += 1
                outcome = "cached"
            else:
                processed += 1
                outcome = "processed"
        except PreparationError as error:
            outcome = str(error)
            failures[outcome] += 1
        except ReceiptError:
            outcome = "cached_receipt_invalid"
            failures[outcome] += 1
        except (OSError, UnicodeError, ValueError):
            outcome = "output_unavailable"
            failures[outcome] += 1
        if progress is not None:
            progress(number, len(reports), outcome)

    try:
        record_draft_attention(settings, preparation.draft_attention)
    except ReviewError:
        _LOGGER.warning("draft_attention_index_unavailable")

    return PreparationSummary(
        stage, len(reports), processed, cached, failures.total(), dict(failures)
    )
