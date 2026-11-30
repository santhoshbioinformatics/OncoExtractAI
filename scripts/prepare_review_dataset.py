"""Prepare local text and unverified annotation drafts in a separate output directory."""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Any, TypedDict, cast

import pymupdf

from oncoextract.config import Settings, get_settings
from oncoextract.io.artifacts import write_text_once
from oncoextract.logging_config import configure_logging
from oncoextract.models.ml_model import ml_extract
from oncoextract.schemas import CORE_VARIABLES

logger = logging.getLogger(__name__)


class AuditPage(TypedDict):
    """Page-level OCR flag from the source audit."""

    needs_ocr_review: bool


class AuditReport(TypedDict):
    """Source report reference and page flags from the audit manifest."""

    path: str
    dataset: str
    case: str
    pages: list[AuditPage]


class DraftPage(TypedDict):
    """Machine-transcribed page and offsets in the joined draft text."""

    page: int
    method: str
    native_text: str
    text: str
    ocr_error: str | None
    text_review_status: str
    flagged_by_audit: bool
    start_offset: int
    end_offset: int


class DraftAnnotation(TypedDict):
    """Unverified suggestion and empty legacy review fields."""

    variable_name: str
    suggestion_source: str
    draft: dict[str, Any] | None
    review_status: str
    reviewer: None
    gold_value: None
    gold_documentation_status: None
    gold_evidence: list[object]
    review_notes: str


class PreparedReport(TypedDict):
    """Legacy-compatible machine draft passed to the dataset reviewer."""

    report_id: str
    cohort: str
    case_id: str
    source_pdf: str
    source_sha256: str
    eligible_for_training: bool
    text_review_status: str
    pages: list[DraftPage]
    text: str
    annotations: list[DraftAnnotation]
    draft_extraction_error: str | None


def _extract_pages(
    source: Path, audit_pages: list[AuditPage], tesseract_command: str | Path
) -> list[DraftPage]:
    pages: list[DraftPage] = []
    offset = 0
    with pymupdf.open(source) as document:
        if len(document) != len(audit_pages):
            raise ValueError("The audit page count differs from the source PDF.")
        for index, page in enumerate(document):
            native = cast("str", page.get_text("text")).strip()
            flagged = audit_pages[index]["needs_ocr_review"]
            text, method, error = native, "native", None
            if flagged:
                try:
                    with tempfile.TemporaryDirectory() as temporary:
                        image = Path(temporary) / "page.png"
                        page.get_pixmap(dpi=300, alpha=False).save(image)
                        result = subprocess.run(
                            [
                                str(tesseract_command),
                                str(image),
                                "stdout",
                                "-l",
                                "eng",
                                "--psm",
                                "3",
                            ],
                            capture_output=True,
                            text=True,
                            timeout=120,
                            check=True,
                        )
                    text, method = result.stdout.strip(), "ocr"
                    if not text:
                        text, method = native, "native_fallback_empty_ocr"
                except (subprocess.SubprocessError, OSError):
                    error = "ocr_failed"
                    method = "native_fallback_ocr_error"
            pages.append(
                {
                    "page": index + 1,
                    "method": method,
                    "native_text": native,
                    "text": text,
                    "ocr_error": error,
                    "text_review_status": "pending",
                    "flagged_by_audit": flagged,
                    "start_offset": offset,
                    "end_offset": offset + len(text),
                }
            )
            offset += len(text) + 2
    return pages


def _draft_annotation(name: str, suggestion: dict[str, Any] | None) -> DraftAnnotation:
    return {
        "variable_name": name,
        "suggestion_source": "logistic_regression_not_gold" if suggestion else "unavailable",
        "draft": suggestion,
        "review_status": "pending",
        "reviewer": None,
        "gold_value": None,
        "gold_documentation_status": None,
        "gold_evidence": [],
        "review_notes": "",
    }


def _suggest_fields(text: str, report_id: str) -> tuple[list[DraftAnnotation], str | None]:
    suggestions: dict[str, dict[str, Any]] = {}
    extraction_error = None
    try:
        result = ml_extract(text, report_id)
        for variable in result.variables:
            draft = variable.model_dump(mode="json")
            for evidence in draft.get("evidence") or []:
                if text[evidence["start_offset"] : evidence["end_offset"]] != evidence["text"]:
                    raise ValueError("Invalid draft evidence offsets.")
            suggestions[variable.variable_name] = draft
    except Exception:
        extraction_error = "draft_extraction_failed"
    names = list(suggestions)
    names.extend(name for name in CORE_VARIABLES if name not in suggestions)
    annotations = [_draft_annotation(name, suggestions.get(name)) for name in names]
    return annotations, extraction_error


def _review_markdown(report: PreparedReport, source: Path) -> str:
    lines = [
        f"# {report['report_id']}",
        "",
        f"[Original PDF]({source.as_uri()})",
        "",
        "[Extracted text](text.txt) | [Annotation fields and page provenance](draft.json)",
        "",
        "**Unverified draft. Human review is required.**",
        "",
    ]
    if report["draft_extraction_error"]:
        lines += [
            "ML extraction was unavailable or failed validation. Complete these fields manually.",
            "",
        ]
    for annotation in report["annotations"]:
        draft = annotation["draft"] or {}
        lines.extend(
            [
                f"## {annotation['variable_name']}",
                "",
                f"Suggested value: {draft.get('extracted_value') or '(none)'}",
                f"Suggested status: {draft.get('documentation_status') or '(unavailable)'}",
                "",
            ]
        )
        for evidence in draft.get("evidence") or []:
            lines += ["> " + evidence["text"].replace("\n", "\n> "), ""]
        lines += [
            "Verified value: __________",
            "Verified status: __________",
            "Reviewer / notes: __________",
            "",
        ]
    return "\n".join(lines)


def prepare(record: AuditReport, settings: Settings | None = None) -> PreparedReport:
    """Prepare one audited PDF or return the existing draft for the same source hash."""
    config = settings or get_settings()
    source = config.resolve_pdf(record["path"])
    cohort = record["dataset"]
    if cohort not in {"LUAD", "LUSC"}:
        raise ValueError("The audit record has an unsupported cohort.")
    report_id = f"{cohort}_{Path(record['path']).stem}"
    folder = config.draft_output_dir / cohort / report_id
    cache = config.assert_write_path(folder / "draft.json", within=config.draft_output_dir)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if cache.exists():
        existing = cast("PreparedReport", json.loads(cache.read_text(encoding="utf-8")))
        if existing["source_sha256"] != digest:
            raise ValueError("The source PDF changed. Choose a fresh draft output directory.")
        return existing

    pages = _extract_pages(source, record["pages"], config.tesseract_command)
    text = "\n\n".join(page["text"] for page in pages)
    annotations, extraction_error = _suggest_fields(text, report_id)
    payload: PreparedReport = {
        "report_id": report_id,
        "cohort": cohort,
        "case_id": record["case"],
        "source_pdf": config.pdf_reference(source),
        "source_sha256": digest,
        "eligible_for_training": False,
        "text_review_status": "pending",
        "pages": pages,
        "text": text,
        "annotations": annotations,
        "draft_extraction_error": extraction_error,
    }
    extracted_text = config.assert_write_path(folder / "text.txt", within=config.draft_output_dir)
    review_template = config.assert_write_path(folder / "review.md", within=config.draft_output_dir)
    write_text_once(extracted_text, text)
    write_text_once(review_template, _review_markdown(payload, source))
    write_text_once(cache, json.dumps(payload, indent=2))
    return payload


def main() -> int:
    """Process the configured source manifest and emit aggregate progress."""
    configure_logging()
    step = "settings"
    try:
        settings = get_settings()
        output = settings.draft_output_dir
        index_path = settings.assert_write_path(output / "review_index.md", within=output)
        summary_path = settings.assert_write_path(output / "summary.json", within=output)
        step = "load_audit"
        audit = json.loads(settings.audit_manifest.read_text(encoding="utf-8"))
        reports: list[AuditReport] = audit["reports"]
        index_lines = [
            "# Annotation review index",
            "",
            "All suggestions are unverified. Review source PDFs before completing gold fields.",
            "",
        ]
        summary = dict.fromkeys(
            (
                "reports",
                "pages",
                "ocr_pages",
                "ocr_errors",
                "empty_text_pages",
                "draft_extraction_errors",
                "draft_annotations",
                "verified_annotations",
                "training_eligible_reports",
            ),
            0,
        )
        step = "prepare_report"
        for number, report in enumerate(reports, 1):
            record = prepare(report, settings)
            review_path = Path(record["cohort"], record["report_id"], "review.md")
            index_lines.append(f"- [{record['report_id']}]({review_path.as_posix()})")
            pages = record["pages"]
            summary["reports"] += 1
            summary["pages"] += len(pages)
            summary["ocr_pages"] += sum(page["method"] == "ocr" for page in pages)
            summary["ocr_errors"] += sum(page["ocr_error"] is not None for page in pages)
            summary["empty_text_pages"] += sum(not page["text"] for page in pages)
            summary["draft_extraction_errors"] += int(record["draft_extraction_error"] is not None)
            summary["draft_annotations"] += len(record["annotations"])
            if number % 10 == 0 or number == len(reports):
                logger.info("draft_progress", extra={"completed": number, "total": len(reports)})
        step = "publish_summary"
        write_text_once(index_path, "\n".join(index_lines) + "\n")
        write_text_once(summary_path, json.dumps(summary, indent=2))
    except FileExistsError:
        logger.error("draft_output_exists_choose_new_directory", extra={"step": step})
        return 1
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        logger.error(
            "draft_preparation_failed", extra={"step": step, "error_type": type(error).__name__}
        )
        return 1
    logger.info("draft_preparation_complete", extra=summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
