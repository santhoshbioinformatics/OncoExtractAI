#!/usr/bin/env python3
"""Quarantined GDC acquisition for approved local research use."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import requests

from oncoextract.config import get_settings
from oncoextract.io.artifacts import stage_new_artifact
from oncoextract.logging_config import configure_logging

logger = logging.getLogger(__name__)

# GDC API endpoints
GDC_API = "https://api.gdc.cancer.gov"
CASES_ENDPOINT = f"{GDC_API}/cases"
FILES_ENDPOINT = f"{GDC_API}/files"
DATA_ENDPOINT = f"{GDC_API}/data"

# TCGA lung cancer project IDs
TCGA_LUNG_PROJECTS = ["TCGA-LUAD", "TCGA-LUSC"]

# Cancer type mapping
PROJECT_TO_CANCER_TYPE = {
    "TCGA-LUAD": "LUAD",
    "TCGA-LUSC": "LUSC",
}

# Heuristic patterns for labeling
DIAGNOSIS_PATTERNS = {
    "LUAD": [
        r"(?i)invasive\s+adenocarcinoma",
        r"(?i)adenocarcinoma",
        r"(?i)acinar\s+adenocarcinoma",
        r"(?i)papillary\s+adenocarcinoma",
        r"(?i)micropapillary\s+adenocarcinoma",
        r"(?i)solid\s+adenocarcinoma",
        r"(?i)lepidic\s+adenocarcinoma",
    ],
    "LUSC": [
        r"(?i)invasive\s+squamous\s+cell\s+carcinoma",
        r"(?i)squamous\s+cell\s+carcinoma",
        r"(?i)non-keratinizing\s+squamous",
        r"(?i)keratinizing\s+squamous",
    ],
}

SIZE_PATTERN = r"(?i)(?:tumor\s+size|greatest\s+dimension|gross\s+size|measuring|measures?)\s*[:=]?\s*(\d+(?:\.\d+)?)\s*(?:cm|centimeters?)"
PT_PATTERN = r"(?i)\b(pT(?:0|is|1mi|1[abc]?|2[ab]?|3|4))\b"
PN_PATTERN = r"(?i)\b(pN(?:X|[0-3]))\b"


@dataclass(frozen=True)
class TCGAReport:
    """Container for a TCGA pathology report."""

    case_id: str
    project_id: str
    cancer_type: str
    report_id: str
    text: str
    source_file: str
    download_date: str

    def to_dict(self) -> dict[str, str | bool]:
        """Serialize a quarantined report with explicit ineligible provenance."""
        return {
            "report_id": self.report_id,
            "case_id": self.case_id,
            "project_id": self.project_id,
            "cancer_type": self.cancer_type,
            "text": self.text,
            "source_file": self.source_file,
            "download_date": self.download_date,
            "is_synthetic": False,
            "source": "tcga",
            "eligible_for_training": False,
        }


def query_gdc_cases(
    project_ids: list[str],
    max_cases: int = 0,
) -> list[dict[str, Any]]:
    """Query GDC API for lung cancer cases."""
    filters = {
        "op": "in",
        "content": [{"field": "project.project_id", "value": pid} for pid in project_ids],
    }

    case_filters = {
        "op": "and",
        "content": [
            filters,
            {
                "op": ">",
                "content": {"field": "diagnoses.days_to_birth"},
                "value": 0,
            },
        ],
    }

    params: dict[str, str | int] = {
        "filters": json.dumps(case_filters),
        "format": "json",
        "size": min(max_cases or 200, 200),
    }

    try:
        response = requests.post(CASES_ENDPOINT, json=params, timeout=60)
        response.raise_for_status()
        data = response.json()
        cases: list[dict[str, Any]] = data.get("data", {}).get("hits", [])
    except requests.RequestException as error:
        logger.error("gdc_case_query_failed", extra={"error_type": type(error).__name__})
        return []
    logger.info("gdc_cases_found", extra={"cases": len(cases)})
    return cases


def get_pathology_files(case_id: str) -> list[dict[str, Any]]:
    """Get pathology report files for a case."""
    filters = {
        "op": "and",
        "content": [
            {"field": "cases.case_id", "value": case_id},
            {"field": "file_format", "value": "pdf"},
        ],
    }

    text_filters = {
        "op": "and",
        "content": [
            {"field": "cases.case_id", "value": case_id},
            {
                "op": "in",
                "content": [
                    {"field": "file_format", "value": "txt"},
                    {"field": "file_format", "value": "text"},
                ],
            },
        ],
    }

    files = []
    for f in [filters, text_filters]:
        try:
            response = requests.post(
                FILES_ENDPOINT,
                json={"filters": json.dumps(f), "format": "json", "size": 100},
                timeout=30,
            )
            response.raise_for_status()
            data = response.json()
            files.extend(data.get("data", {}).get("hits", []))
        except requests.RequestException as error:
            logger.warning("gdc_file_query_failed", extra={"error_type": type(error).__name__})

    return files


def download_file(file_id: str) -> bytes | None:
    """Download a file from GDC."""
    try:
        with requests.get(
            f"{DATA_ENDPOINT}/{file_id}",
            timeout=120,
            stream=True,
        ) as response:
            response.raise_for_status()
            return response.content
    except requests.RequestException as error:
        logger.warning("gdc_download_failed", extra={"error_type": type(error).__name__})
        return None


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Extract text from PDF bytes."""
    try:
        from pypdf import PdfReader

        reader = PdfReader(BytesIO(pdf_bytes))
        text_parts = []
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
        return "\n".join(text_parts)
    except ImportError:
        logger.warning("gdc_pdf_dependency_missing")
        return ""
    except Exception as error:
        logger.warning("gdc_pdf_extraction_failed", extra={"error_type": type(error).__name__})
        return ""


def extract_tumor_size(text: str) -> str | None:
    """Extract tumor size from report text."""
    match = re.search(SIZE_PATTERN, text)
    if match:
        size = float(match.group(1))
        return f"{size:.1f} cm"
    return None


def extract_pt_category(text: str) -> str | None:
    """Extract pT category from report text."""
    match = re.search(PT_PATTERN, text)
    if match:
        return match.group(1)
    return None


def extract_pn_category(text: str) -> str | None:
    """Extract pN category from report text."""
    match = re.search(PN_PATTERN, text)
    if match:
        return match.group(1)
    return None


def _diagnosis_suggestion(text: str, cancer_type: str) -> str | None:
    for pattern in DIAGNOSIS_PATTERNS.get(cancer_type, []):
        match = re.search(pattern, text)
        if match:
            return match.group(0).strip()
    return None


def generate_draft_annotations(reports: list[TCGAReport]) -> list[dict[str, str]]:
    """Generate unverified heuristic draft annotations for TCGA reports."""
    annotations: list[dict[str, str]] = []
    for report in reports:
        suggestions = {
            "histologic_diagnosis": _diagnosis_suggestion(report.text, report.cancer_type),
            "tumor_size": extract_tumor_size(report.text),
            "pathological_t_category": extract_pt_category(report.text),
            "pathological_n_category": extract_pn_category(report.text),
        }
        for variable, value in suggestions.items():
            start = report.text.find(value) if value else -1
            evidence = value if value is not None and start >= 0 else ""
            annotations.append(
                {
                    "report_id": report.report_id,
                    "cancer_type": report.cancer_type,
                    "variable_name": variable,
                    "suggested_value": value or "",
                    "suggested_evidence_text": evidence,
                    "suggested_evidence_start_offset": str(start) if evidence else "",
                    "suggested_evidence_end_offset": str(start + len(evidence)) if evidence else "",
                    "suggested_status": "supported" if value else "not_documented",
                    "manual_review_required": "True",
                    "eligible_for_training": "False",
                    "notes": "Unverified heuristic suggestion requiring manual review",
                }
            )
    return annotations


def _collect_reports(cases: list[dict[str, Any]], download_date: str) -> list[TCGAReport]:
    reports: list[TCGAReport] = []
    for number, case in enumerate(cases, 1):
        case_id = case.get("case_id", "")
        project_id = case.get("project", {}).get("project_id", "")

        if not case_id or not project_id:
            continue

        cancer_type = PROJECT_TO_CANCER_TYPE.get(project_id, "")
        if not cancer_type:
            continue

        logger.info("gdc_case_progress", extra={"position": number, "total": len(cases)})

        # Get files for this case
        files = get_pathology_files(case_id)
        if not files:
            logger.warning("gdc_no_pathology_files")
            continue

        # Try to download and extract text from files
        text_parts = []
        for file_info in files[:3]:
            file_id = file_info.get("id", "")
            file_format = file_info.get("file_format", "")

            if not file_id:
                continue

            content = download_file(file_id)

            if not content:
                continue

            if file_format == "pdf":
                text = extract_text_from_pdf(content)
            else:
                try:
                    text = content.decode("utf-8")
                except UnicodeDecodeError:
                    text = ""

            if text and len(text) > 100:
                text_parts.append(text)

            time.sleep(0.5)

        if not text_parts:
            logger.warning("gdc_no_extracted_text")
            continue

        full_text = "\n\n".join(text_parts)

        report = TCGAReport(
            case_id=case_id,
            project_id=project_id,
            cancer_type=cancer_type,
            report_id=f"TCGA-{case_id}",
            text=full_text[:50000],
            source_file=", ".join(f.get("file_name", "") for f in files[:3]),
            download_date=download_date,
        )

        reports.append(report)
    return reports


def _write_results(
    reports: list[TCGAReport],
    projects: list[str],
    download_date: str,
    output_path: Path,
    annotations_path: Path,
) -> None:
    reports_data = {
        "metadata": {
            "source": "TCGA",
            "projects": projects,
            "download_date": download_date,
            "total_reports": len(reports),
            "eligible_for_training": False,
            "note": "These are real patient-derived reports from TCGA. Handle with care.",
        },
        "reports": [r.to_dict() for r in reports],
    }
    annotations = generate_draft_annotations(reports)
    with stage_new_artifact(output_path) as staged_reports:
        staged_reports.write_text(
            json.dumps(reports_data, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        with stage_new_artifact(annotations_path) as staged_annotations:
            with staged_annotations.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(annotations[0]))
                writer.writeheader()
                writer.writerows(annotations)
    logger.info(
        "gdc_quarantine_outputs_saved",
        extra={
            "reports": len(reports),
            "draft_annotations": len(annotations),
            "eligible_for_training": False,
        },
    )


def main() -> int:
    """Run explicit GDC acquisition into the configured dataset output directory."""
    parser = argparse.ArgumentParser(
        description="Quarantined TCGA acquisition. Network access requires --allow-download."
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Enable outbound GDC requests for approved local research.",
    )
    parser.add_argument(
        "--max-reports",
        type=int,
        default=0,
        help="Maximum number of reports to download (0 defaults to 200).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="New reports JSON inside the configured dataset output directory.",
    )
    parser.add_argument(
        "--annotations-output",
        type=Path,
        help="New unverified annotation CSV inside the configured dataset output directory.",
    )
    parser.add_argument(
        "--projects",
        nargs="+",
        default=TCGA_LUNG_PROJECTS,
        help=f"TCGA project IDs (default: {' '.join(TCGA_LUNG_PROJECTS)}).",
    )
    args = parser.parse_args()
    configure_logging()
    if not args.allow_download:
        logger.error("gdc_download_disabled_use_allow_download")
        return 2
    if args.max_reports < 0:
        parser.error("--max-reports must be nonnegative.")
    if not set(args.projects) <= set(TCGA_LUNG_PROJECTS):
        parser.error("--projects accepts TCGA-LUAD and TCGA-LUSC.")
    step = "validate_targets"
    try:
        settings = get_settings()
        output = settings.dataset_output_dir
        output_path = settings.assert_write_path(
            args.output or output / "tcga_reports.json", within=output
        )
        annotations_path = settings.assert_write_path(
            args.annotations_output or output / "tcga_draft_annotations.csv", within=output
        )
        if output_path == annotations_path or output_path.exists() or annotations_path.exists():
            raise FileExistsError
        step = "fetch_reports"
        cases = query_gdc_cases(args.projects, args.max_reports)
        if not cases:
            logger.error("gdc_no_cases")
            return 1
        download_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        reports = _collect_reports(cases, download_date)
        if not reports:
            logger.error("gdc_no_reports")
            return 1
        step = "publish_results"
        _write_results(reports, args.projects, download_date, output_path, annotations_path)
    except FileExistsError:
        logger.error("gdc_outputs_require_two_new_destinations", extra={"step": step})
        return 1
    except (OSError, TypeError, ValueError) as error:
        logger.error(
            "gdc_acquisition_failed", extra={"step": step, "error_type": type(error).__name__}
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
