"""Application orchestration for extraction, validation, and QA."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping, cast

from pydantic import ValidationError

from oncoextract.extraction.evidence_validator import EvidenceValidator
from oncoextract.extraction.qa_detector import QADetector
from oncoextract.models.ml_model import (
    MODEL_METHODS,
    MLModelError,
    PathologyMLExtractor,
    ml_extract,
    model_path_for_method,
)
from oncoextract.ocr.pdf_processor import page_for_offset
from oncoextract.schemas import (
    CORE_VARIABLES,
    CancerType,
    ExtractionResult,
    ModelMethod,
    ProcessedDocument,
)

ExtractionMethod = ModelMethod


class ExtractionPipelineError(RuntimeError):
    """A safe reviewer-facing extraction failure."""


def _artifact_version(method: ExtractionMethod) -> str:
    """Return a reproducible implementation/artifact identifier."""

    return artifact_version(model_path_for_method(method), method)


def artifact_version(artifact: Path, method: ExtractionMethod) -> str:
    """Fingerprint an explicit model artifact and extraction implementation."""

    # Include both the learned artifact and shared post-processing implementation.
    with artifact.open("rb") as handle:
        hasher = hashlib.file_digest(handle, "sha256")
    package = Path(__file__).resolve().parents[1]
    for filename in (
        "models/ml_model.py",
        "extraction/extractor.py",
        "extraction/evidence_validator.py",
        "extraction/qa_detector.py",
        "extraction/workflow.py",
        "schemas.py",
    ):
        hasher.update((package / filename).read_bytes())
    digest = hasher.hexdigest()
    family = {"ml": "tfidf-logreg", "svm": "tfidf-svm", "xgboost": "tfidf-xgboost"}[method]
    return f"{family}-sha256:{digest}"


def validate_result_contract(result: ExtractionResult) -> ExtractionResult:
    """Round-trip model output and enforce one result per core variable."""

    try:
        validated = ExtractionResult.model_validate(result.model_dump(mode="python"))
    except ValidationError as error:
        raise ExtractionPipelineError(
            "Extraction output did not match the required schema."
        ) from error

    names = [variable.variable_name for variable in validated.variables]
    missing = [name for name in CORE_VARIABLES if name not in names]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    extras = [name for name in names if name not in CORE_VARIABLES]
    if missing or duplicates or extras:
        details = []
        if missing:
            details.append(f"missing: {', '.join(missing)}")
        if duplicates:
            details.append(f"duplicated: {', '.join(duplicates)}")
        if extras:
            details.append(f"unsupported: {', '.join(extras)}")
        raise ExtractionPipelineError(
            "Extraction output had an invalid field set (" + "; ".join(details) + ")."
        )
    return validated


def run_extraction_pipeline(
    report: Mapping[str, Any],
    method: ExtractionMethod,
    *,
    model: PathologyMLExtractor | None = None,
    model_version: str | None = None,
) -> ExtractionResult:
    """Run one extraction method and return schema-validated output."""

    report_id = str(report.get("report_id") or "LOCAL-REPORT")
    report_text = report.get("text")
    if not isinstance(report_text, str) or not report_text.strip():
        raise ExtractionPipelineError("Load non-empty report text before running extraction.")

    try:
        if method not in MODEL_METHODS:
            raise ExtractionPipelineError(f"Unsupported extraction method: {method}.")
        if (model is None) != (model_version is None):
            raise ExtractionPipelineError("An explicit model requires its recorded version.")
        result = ml_extract(report_text, report_id, model=model, method=method)
        result = EvidenceValidator().validate_and_flag(result, report_text)
        document_data = report.get("processed_document")
        document = ProcessedDocument.model_validate(document_data) if document_data else None
        result = QADetector().run_full_qa(report_text, result, document)

        cancer_type = report.get("cancer_type")
        # The final schema round trip validates externally supplied cohort values.
        result.cancer_type = cast(CancerType | None, str(cancer_type) if cancer_type else None)
        result.model_version = (
            model_version if model_version is not None else _artifact_version(method)
        )
        result.source_report_digest = (
            str(report.get("source_report_digest"))
            if report.get("source_report_digest")
            else "sha256:" + hashlib.sha256(report_text.encode("utf-8")).hexdigest()
        )
        if document is not None:
            result.document_provenance = document.provenance
        page_ranges = report.get("page_ranges")
        if isinstance(page_ranges, list):
            for variable in result.variables:
                for span in variable.evidence or []:
                    span.page_number = page_for_offset(span.start_offset, page_ranges)
            for issue in result.qa_issues:
                for span in issue.evidence or []:
                    span.page_number = page_for_offset(span.start_offset, page_ranges)
        return validate_result_contract(result)
    except ExtractionPipelineError:
        raise
    except MLModelError as error:
        raise ExtractionPipelineError(str(error)) from error
    except (ValidationError, TypeError, ValueError) as error:
        raise ExtractionPipelineError(
            "Extraction failed safely because the report or structured output was malformed."
        ) from error


def run_all_pipelines(report: Mapping[str, Any]) -> dict[str, ExtractionResult]:
    """Run each of the three supervised models on the same report text."""

    return {method: run_extraction_pipeline(report, method) for method in MODEL_METHODS}
