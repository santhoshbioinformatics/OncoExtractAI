"""Prepare local text and explicitly unverified annotation drafts; never train."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pymupdf
from src.ml_model import ml_extract
from src.schemas import CORE_VARIABLES

OUT = ROOT / "outputs/dataset_preparation"


def prepare(record):
    source = ROOT / record["path"]
    report_id = f'{record["dataset"]}_{source.stem}'
    folder = OUT / record["dataset"] / report_id
    folder.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    cache = folder / "draft.json"
    if cache.exists():
        existing = json.loads(cache.read_text())
        if existing["source_sha256"] != digest:
            raise RuntimeError(f"Source changed: {source}")
        return existing
    pages = []
    with pymupdf.open(source) as document:
        for index, page in enumerate(document):
            native = page.get_text("text").strip()
            flagged = record["pages"][index]["needs_ocr_review"]
            text, method, error = native, "native", None
            if flagged:
                try:
                    with tempfile.TemporaryDirectory() as tmp:
                        image = Path(tmp) / "page.png"
                        page.get_pixmap(dpi=300, alpha=False).save(image)
                        result = subprocess.run(
                            ["tesseract", str(image), "stdout", "-l", "eng", "--psm", "3"],
                            capture_output=True, text=True, timeout=120, check=True,
                        )
                        text, method = result.stdout.strip(), "ocr"
                        if not text:
                            text, method = native, "native_fallback_empty_ocr"
                except (subprocess.SubprocessError, OSError) as exc:
                    error = str(exc)
                    method = "native_fallback_ocr_error"
            pages.append({
                "page": index + 1, "method": method, "native_text": native,
                "text": text, "ocr_error": error, "text_review_status": "pending",
                "flagged_by_audit": flagged,
            })
    offset = 0
    for page in pages:
        page["start_offset"] = offset
        page["end_offset"] = offset + len(page["text"])
        offset = page["end_offset"] + 2
    text = "\n\n".join(page["text"] for page in pages)
    annotations = []
    extraction_error = None
    try:
        result = ml_extract(text, report_id)
        for variable in result.variables:
            draft = variable.model_dump(mode="json")
            for evidence in draft.get("evidence") or []:
                assert text[evidence["start_offset"]:evidence["end_offset"]] == evidence["text"]
            annotations.append({
                "variable_name": variable.variable_name,
                "suggestion_source": "logistic_regression_not_gold",
                "draft": draft,
                "review_status": "pending", "reviewer": None,
                "gold_value": None, "gold_documentation_status": None,
                "gold_evidence": [], "review_notes": "",
            })
    except Exception as exc:
        extraction_error = str(exc)
    for name in CORE_VARIABLES:
        if not any(a["variable_name"] == name for a in annotations):
            annotations.append({
                "variable_name": name, "suggestion_source": "unavailable",
                "draft": None, "review_status": "pending", "reviewer": None,
                "gold_value": None, "gold_documentation_status": None,
                "gold_evidence": [], "review_notes": "",
            })
    payload = {
        "report_id": report_id, "cohort": record["dataset"],
        "case_id": record["case"], "source_pdf": record["path"],
        "source_sha256": digest, "eligible_for_training": False,
        "text_review_status": "pending", "pages": pages,
        "text": text, "annotations": annotations,
        "draft_extraction_error": extraction_error,
    }
    (folder / "text.txt").write_text(text)
    cache.write_text(json.dumps(payload, indent=2))
    return payload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    audit = json.loads((ROOT / "outputs/dataset_audit/pdf_audit.json").read_text())
    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for index, result in enumerate(pool.map(prepare, audit["reports"]), 1):
            results.append(result)
            if index % 10 == 0:
                print(f"Prepared {index}/{len(audit['reports'])}", flush=True)
    index_lines = ["# Annotation review index", "",
                   "All suggestions are unverified. Review source PDFs before completing gold fields.", ""]
    for record in results:
        folder = OUT / record["cohort"] / record["report_id"]
        present = {a["variable_name"] for a in record["annotations"]}
        for name in CORE_VARIABLES:
            if name not in present:
                record["annotations"].append({
                    "variable_name": name, "suggestion_source": "unavailable",
                    "draft": None, "review_status": "pending", "reviewer": None,
                    "gold_value": None, "gold_documentation_status": None,
                    "gold_evidence": [], "review_notes": "",
                })
        (folder / "draft.json").write_text(json.dumps(record, indent=2))
        lines = [
            f'# {record["report_id"]}', "",
            f'[Original PDF]({(ROOT / record["source_pdf"]).as_uri()})',
            "", "[Extracted text](text.txt) | [Annotation fields and page provenance](draft.json)", "",
            "**Unverified draft — human review required.**", "",
        ]
        if record["draft_extraction_error"]:
            lines += ["ML extraction was unavailable or failed validation; complete these fields manually.", ""]
        for annotation in record["annotations"]:
            draft = annotation["draft"] or {}
            lines += [f'## {annotation["variable_name"]}', "",
                      f'Suggested value: {draft.get("extracted_value") or "(none)"}',
                      f'Suggested status: {draft.get("documentation_status") or "(unavailable)"}', ""]
            for evidence in draft.get("evidence") or []:
                lines += ["> " + evidence["text"].replace("\n", "\n> "), ""]
            lines += ["Verified value: __________", "Verified status: __________",
                      "Reviewer / notes: __________", ""]
        review_path = folder / "review.md"
        if not review_path.exists():
            review_path.write_text("\n".join(lines))
        index_lines.append(f'- [{record["report_id"]}]({review_path.relative_to(OUT).as_posix()})')
    (OUT / "review_index.md").write_text("\n".join(index_lines) + "\n")
    summary = {
        "reports": len(results),
        "pages": sum(len(r["pages"]) for r in results),
        "ocr_pages": sum(p["method"] == "ocr" for r in results for p in r["pages"]),
        "ocr_errors": sum(p["ocr_error"] is not None for r in results for p in r["pages"]),
        "empty_text_pages": sum(not p["text"] for r in results for p in r["pages"]),
        "draft_extraction_errors": sum(r["draft_extraction_error"] is not None for r in results),
        "draft_annotations": sum(len(r["annotations"]) for r in results),
        "verified_annotations": 0, "training_eligible_reports": 0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
