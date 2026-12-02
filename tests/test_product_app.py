"""Company product entry-point regressions with temporary synthetic model artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from apps.product_app import workspace
from oncoextract.config import Settings
from oncoextract.models.ml_model import MODEL_METHODS, model_path_for_method
from oncoextract.product.accounts import ProductError, ProductStore


@pytest.fixture
def product_app(tmp_path, monkeypatch, demo_model_artifacts):
    manifest = tmp_path / "model-manifest.json"
    models = {}
    for method in MODEL_METHODS:
        path = model_path_for_method(method)
        models[method] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    manifest.write_text(json.dumps({"schema_version": 1, "models": models}))
    settings = Settings(
        _env_file=None,
        product_state_dir=tmp_path / "private-product",
        product_db_path=tmp_path / "private-product/accounts.sqlite3",
        product_model_manifest=manifest,
        product_trial_runs=1,
    )
    monkeypatch.setattr(workspace, "get_settings", lambda: settings)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "product_app.py"), default_timeout=45).run()
    assert not app.exception
    return app, settings


def _signup(app, *, email="owner@example.com", company="Synthetic research company"):
    app.text_input(key="signup_company").set_value(company)
    app.text_input(key="signup_email").set_value(email)
    app.text_input(key="signup_password").set_value("Synthetic test password 2026!")
    app.text_input(key="signup_confirm").set_value("Synthetic test password 2026!")
    next(button for button in app.button if button.label == "Create workspace").click().run()
    assert not app.exception
    assert any(title.value == "Report extraction" for title in app.title)


def test_company_signup_extracts_real_model_result_and_enforces_trial_quota(product_app):
    app, settings = product_app
    _signup(app)
    app.button(key="product_example").click().run()
    assert not app.exception
    assert set(app.selectbox(key="product_method").options) == {
        "Logistic regression", "Linear SVM", "XGBoost"
    }
    app.button(key="product_run").click().run()
    assert not app.exception
    result = app.session_state["product_result"]
    assert len(result.variables) == 4
    store = ProductStore(settings.product_db_path, plan_limits={"trial": 1, "business": 250, "enterprise": 2000})
    token = app.session_state["product_token"]
    assert store.entitlement(token).used == 1
    assert app.button(key="product_run").disabled
    assert app.get("download_button")
    app.radio(key="product_navigation").set_value("Usage and subscription").run()
    assert not app.exception
    assert app.button(key="product_choose_business").disabled
    assert any("Stripe test credentials" in message.value for message in app.info)


def test_signout_clears_report_and_result_before_another_company_signs_in(product_app):
    app, _ = product_app
    _signup(app)
    app.button(key="product_example").click().run()
    app.button(key="product_run").click().run()
    assert "product_result" in app.session_state
    app.button(key="product_logout").click().run()
    assert not app.exception
    assert "product_result" not in app.session_state
    assert "product_report" not in app.session_state
    _signup(app, email="other@example.com", company="Other synthetic company")
    assert "product_result" not in app.session_state
    assert app.button(key="product_example")


def test_revoked_session_returns_to_signin_and_clears_report_state(product_app):
    app, settings = product_app
    _signup(app)
    app.button(key="product_example").click().run()
    ProductStore(settings.product_db_path).logout(app.session_state["product_token"])
    app.run()
    assert not app.exception
    assert "product_report" not in app.session_state
    assert not app.session_state["product_token"]
    assert app.text_input(key="signin_email")
    assert any("session has expired" in warning.value for warning in app.warning)


def test_reviewed_export_requires_explicit_decisions_for_every_field(product_app):
    app, _ = product_app
    _signup(app)
    app.button(key="product_example").click().run()
    app.button(key="product_run").click().run()
    next(button for button in app.button if button.label == "Complete answer review").click().run()
    assert not app.exception
    assert app.error
    assert "product_review_snapshot" not in app.session_state
    for widget in [item for item in app.selectbox if item.label == "Review decision"]:
        widget.select("Accept")
    next(button for button in app.button if button.label == "Complete answer review").click().run()
    assert not app.exception
    assert "product_review_snapshot" in app.session_state
    assert any(message.value == "Human review completed for this extraction" for message in app.success)


class _Session(dict):
    def __getattr__(self, name):
        return self[name]

    def __setattr__(self, name, value):
        self[name] = value


def test_clearing_a_report_removes_sensitive_input_widgets(monkeypatch):
    state = _Session(
        product_token="synthetic-session",
        product_report={"text": "Synthetic report text"},
        product_upload=b"synthetic-upload",
        product_paste="Synthetic pasted report",
        product_input_approved=True,
        product_result="synthetic-result",
    )
    monkeypatch.setattr(workspace.st, "session_state", state)
    workspace._clear_report()
    assert set(state) == {"product_token", "product_generation"}
    assert state["product_token"] == "synthetic-session"


def test_signout_discards_sensitive_state_when_token_revocation_fails(monkeypatch):
    from unittest.mock import Mock

    state = _Session(
        product_token="synthetic-session",
        product_report={"text": "Synthetic report text"},
        product_upload=b"synthetic-upload",
        product_result="synthetic-result",
    )
    monkeypatch.setattr(workspace.st, "session_state", state)
    store = Mock()
    store.logout.side_effect = ProductError("Synthetic unavailable account store")
    workspace._logout(store, "synthetic-session")
    assert set(state) == {"product_token", "product_logout_notice"}
    assert not state["product_token"]
    assert "revocation was unavailable" in state["product_logout_notice"]


def test_blank_pdf_exclusion_and_text_edits_keep_page_state_valid(monkeypatch):
    from types import SimpleNamespace

    from oncoextract.schemas import OCRQualityAssessment, ProcessedPage

    page = ProcessedPage(
        page_number=1,
        extraction_method="native_text",
        raw_text="",
        character_count=0,
        quality=OCRQualityAssessment(label="Poor", score=0),
    )
    state = _Session(
        product_pdf_document=SimpleNamespace(pages=[page]),
        blank=True,
        product_page_text_1_0="Synthetic correction to a previously blank page.",
        product_result="synthetic-result",
    )
    monkeypatch.setattr(workspace.st, "session_state", state)
    workspace._pdf_excluded(0, "blank")
    assert page.accepted and page.excluded_as_blank
    workspace._pdf_text_changed(0, 1)
    assert not page.accepted and not page.excluded_as_blank
    assert page.authoritative_text == state["product_page_text_1_0"]
    assert state["product_page_verified_1_0"] is False
    assert "product_result" not in state
