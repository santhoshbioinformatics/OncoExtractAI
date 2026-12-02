"""Check model integrity and company accounting through the extraction boundary."""

from __future__ import annotations

import hashlib
import json
from uuid import uuid4

import pymupdf
import pytest

from oncoextract.config import Settings
from oncoextract.extraction.workflow import ExtractionPipelineError
from oncoextract.io.report_input import prepare_report
from oncoextract.models.ml_model import MODEL_METHODS, PathologyMLExtractor
from oncoextract.ocr.pdf_processor import assemble_accepted_text, process_pdf
from oncoextract.product.accounts import ProductError, ProductStore
from oncoextract.product.extraction import ProductRuntime
from oncoextract.schemas import CORE_VARIABLES

_TEXT = (
    "SYNTHETIC DEMONSTRATION REPORT\n"
    "Final diagnosis: Invasive adenocarcinoma.\n"
    "Tumor size: 3.2 cm in greatest dimension.\n"
    "Pathological stage: pT2a pN0."
)


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    folder = tmp_path_factory.mktemp("product-models")
    entries = {}
    for method in MODEL_METHODS:
        path = folder / f"{method}.joblib"
        PathologyMLExtractor(method=method).train().save(path)
        entries[method] = {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    return entries


@pytest.fixture
def runtime(tmp_path, artifacts):
    manifest = tmp_path / "models.json"
    manifest.write_text(json.dumps({"schema_version": 1, "models": artifacts}))
    settings = Settings(_env_file=None, product_model_manifest=manifest)
    store = ProductStore(
        tmp_path / "company.sqlite3",
        plan_limits={"trial": 2, "business": 250, "enterprise": 2000},
    )
    token = store.signup("Synthetic Company", "owner@example.test", "Testing-only-password-42!")
    return ProductRuntime(settings, store), token, manifest


def _report():
    return prepare_report(_TEXT, source="synthetic", approved=True, report_id="SYN-PRODUCT")


def _pdf_document():
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), _TEXT)
        payload = pdf.tobytes()
    return process_pdf("synthetic.pdf", payload)


@pytest.mark.parametrize("method", MODEL_METHODS)
def test_actual_model_runs_are_metered_without_storing_report_text(runtime, method):
    service, token, _ = runtime
    assert service.store.entitlement(token).used == 0
    result = service.extract(token, _report(), method, str(uuid4()))
    assert result.method == method
    assert {item.variable_name for item in result.variables} == set(CORE_VARIABLES)
    assert result.model_version
    assert service.store.entitlement(token).used == 1
    history = service.store.job_history(token)
    assert len(history) == 1
    assert _TEXT not in json.dumps(history)
    assert "SYN-PRODUCT" not in json.dumps(history)


def test_tampered_artifact_is_rejected_and_its_credit_released(runtime):
    service, token, manifest = runtime
    content = json.loads(manifest.read_bytes())
    content["models"]["ml"]["sha256"] = "0" * 64
    manifest.write_text(json.dumps(content))
    with pytest.raises(ProductError, match="could not complete"):
        service.extract(token, _report(), "ml", str(uuid4()))
    assert service.store.entitlement(token).used == 0


def test_normal_inference_failure_releases_the_reserved_credit(runtime, monkeypatch):
    service, token, _ = runtime

    def fail(*_args, **_kwargs):
        raise ExtractionPipelineError("Synthetic internal detail that must stay private")

    monkeypatch.setattr("oncoextract.product.extraction.run_extraction_pipeline", fail)
    with pytest.raises(ProductError) as raised:
        service.extract(token, _report(), "ml", str(uuid4()))
    assert "internal detail" not in str(raised.value)
    assert service.store.entitlement(token).used == 0


def test_reused_operation_cannot_execute_or_charge_twice(runtime):
    service, token, _ = runtime
    operation = str(uuid4())
    service.extract(token, _report(), "ml", operation)
    with pytest.raises(ProductError):
        service.extract(token, _report(), "ml", operation)
    assert service.store.entitlement(token).used == 1


def test_unknown_method_and_invalid_token_do_not_consume_credits(runtime):
    service, token, _ = runtime
    with pytest.raises(ProductError):
        service.extract(token, _report(), "other", str(uuid4()))
    with pytest.raises(ProductError):
        service.extract("invalid-session", _report(), "ml", str(uuid4()))
    assert service.store.entitlement(token).used == 0


def test_unverified_pdf_cannot_bypass_review_by_calling_runtime(runtime):
    service, token, _ = runtime
    report = _report()
    report["processed_document"] = _pdf_document().model_dump(mode="json")
    with pytest.raises(ProductError):
        service.extract(token, report, "ml", str(uuid4()))
    assert service.store.entitlement(token).used == 0


def test_verified_pdf_uses_its_accepted_transcription(runtime):
    service, token, _ = runtime
    document = _pdf_document()
    for page in document.pages:
        page.accepted = True
    text, ranges = assemble_accepted_text(document)
    report = prepare_report(text, source="uploaded", approved=True, report_id="SYN-VERIFIED-PDF")
    report.update(processed_document=document.model_dump(mode="json"), page_ranges=ranges)
    result = service.extract(token, report, "ml", str(uuid4()))
    assert result.document_provenance is not None
    assert service.store.entitlement(token).used == 1


def test_report_text_must_match_its_verified_pdf(runtime):
    service, token, _ = runtime
    document = _pdf_document()
    for page in document.pages:
        page.accepted = True
    report = _report()
    report["text"] = report["text"].replace("3.2", "3.3")
    report["processed_document"] = document.model_dump(mode="json")
    with pytest.raises(ProductError):
        service.extract(token, report, "ml", str(uuid4()))
    assert service.store.entitlement(token).used == 0


def test_manifest_cannot_load_another_model_family_under_a_selected_name(runtime):
    service, token, manifest = runtime
    content = json.loads(manifest.read_bytes())
    content["models"]["ml"] = content["models"]["svm"]
    manifest.write_text(json.dumps(content))
    with pytest.raises(ProductError):
        service.extract(token, _report(), "ml", str(uuid4()))
    assert service.store.entitlement(token).used == 0


def test_model_catalog_does_not_deserialize_weights(runtime, monkeypatch):
    service, _, _ = runtime

    def fail(*_args, **_kwargs):
        raise AssertionError("Catalog listing attempted to load a model")

    monkeypatch.setattr(PathologyMLExtractor, "load", fail)
    rows = service.model_catalog()
    assert [row["method"] for row in rows] == list(MODEL_METHODS)
    assert all(row["available"] for row in rows)


def test_bad_manifest_and_missing_model_files_have_sanitized_empty_states(runtime):
    service, _, manifest = runtime
    manifest.write_text("invalid manifest body")
    rows = service.model_catalog()
    assert len(rows) == 3 and not any(row["available"] for row in rows)
    assert all("invalid manifest body" not in row["error"] for row in rows)
    assert service.evaluation_summary() is None


def test_evaluation_summary_exposes_only_aggregate_fields(runtime, tmp_path):
    service, _, manifest = runtime
    evaluation = tmp_path / "metrics.json"
    evaluation.write_text(
        json.dumps(
            {
                "training_source": "machine_drafts_exploratory",
                "training_reports": 195,
                "test_reports": 50,
                "private_report_text": _TEXT,
                "models": {
                    method: {
                        field: {
                            "precision": 0.75,
                            "recall": 0.5,
                            "f1_score": 0.6,
                            "private_quote": _TEXT,
                        }
                        for field in CORE_VARIABLES
                    }
                    for method in MODEL_METHODS
                },
            }
        )
    )
    content = json.loads(manifest.read_bytes())
    content["evaluation_path"] = str(evaluation)
    manifest.write_text(json.dumps(content))
    summary = service.evaluation_summary()
    assert summary is not None
    assert summary["test_reports"] == 50
    assert summary["models"]["ml"]["tumor_size"]["f1_score"] == 0.6
    assert _TEXT not in json.dumps(summary)
