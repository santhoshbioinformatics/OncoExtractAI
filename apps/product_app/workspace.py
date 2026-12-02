"""Authenticated company UI for extraction, evidence review, usage, and billing."""

from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

import pandas as pd
import streamlit as st

from oncoextract.config import Settings, get_settings
from oncoextract.evaluation.exporter import (
    extraction_result_json,
    reviewed_results_csv,
    reviewed_results_json,
)
from oncoextract.io.report_input import ReportInputError, prepare_report
from oncoextract.io.upload_processor import extract_non_pdf_text, inspect_upload
from oncoextract.ocr.pdf_processor import (
    PDFProcessingError,
    assemble_accepted_text,
    process_pdf,
    render_pdf_page,
)
from oncoextract.product.accounts import Account, ProductError, ProductStore
from oncoextract.product.billing import BillingService
from oncoextract.product.extraction import ProductRuntime
from oncoextract.review.display import variable_label
from oncoextract.review.review_workflow import create_review_snapshot, initial_review_decisions
from oncoextract.schemas import DocumentationStatus, ExtractionResult, ProcessedDocument
from oncoextract.utils import load_synthetic_reports

_PLAN_NAMES = {"trial": "Trial", "business": "Business", "enterprise": "Enterprise"}
_MODEL_NAMES = {"ml": "Logistic regression", "svm": "Linear SVM", "xgboost": "XGBoost"}
_ACTIONS = {
    "Choose a decision": "pending",
    "Accept": "accepted",
    "Correct": "corrected",
    "Reject": "rejected",
    "Flag for review": "flagged_for_review",
}


def _store(settings: Settings) -> ProductStore:
    path = settings.assert_write_path(settings.product_db_path, within=settings.product_state_dir)
    return ProductStore(
        path,
        plan_limits={
            "trial": settings.product_trial_runs,
            "business": settings.product_business_runs,
            "enterprise": settings.product_enterprise_runs,
        },
        session_hours=settings.product_session_hours,
        trial_days=settings.product_trial_days,
    )


def _install_session(token: str) -> None:
    for key in list(st.session_state):
        if str(key).startswith("product_"):
            del st.session_state[key]
    st.session_state.product_token = token


def _logout(store: ProductStore, token: str) -> None:
    try:
        store.logout(token)
    except ProductError:
        _install_session("")
        st.session_state.product_logout_notice = "Local session cleared. Server-side token revocation was unavailable; the token will expire automatically."
    else:
        _install_session("")


def _clear_report(clear_inputs: bool = True) -> None:
    generation = int(st.session_state.get("product_generation", 0)) + 1
    for key in list(st.session_state):
        if str(key).startswith(
            (
                "product_report",
                "product_pdf",
                "product_result",
                "product_review",
                "product_page",
                "product_text",
            )
        ):
            del st.session_state[key]
    if clear_inputs:
        for key in ("product_upload", "product_paste", "product_input_approved"):
            st.session_state.pop(key, None)
    st.session_state.product_generation = generation


def _landing(store: ProductStore, settings: Settings) -> None:
    if notice := st.session_state.pop("product_logout_notice", None):
        st.warning(notice)
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.title("OncoExtractAI")
        st.subheader("Pathology extraction for research teams")
        st.write(
            "Extract diagnosis, tumor size, and documented pathological T and N categories. Verify source evidence and export reviewed answers from a company workspace."
        )
        st.write("**Three model options**")
        st.write("Logistic regression · Linear SVM · XGBoost")
        st.caption("Local document processing · Company usage limits · Stripe test subscriptions")
        st.info(
            "The models are exploratory. Human verification is required for extracted answers, particularly tumor size."
        )
    with right:
        signin, signup = st.tabs(["Sign in", "Create a workspace"])
        with signin, st.form("company_signin", clear_on_submit=True):
            email = st.text_input("Email", key="signin_email")
            password = st.text_input("Password", type="password", key="signin_password")
            if st.form_submit_button("Sign in", type="primary", width="stretch"):
                try:
                    _install_session(store.login(email, password))
                    st.rerun()
                except ProductError as error:
                    st.error(str(error))
        with signup, st.form("company_signup", clear_on_submit=True):
            company = st.text_input("Company name", key="signup_company")
            email = st.text_input("Work email", key="signup_email")
            password = st.text_input(
                "Create password",
                type="password",
                help="Use at least 12 characters.",
                key="signup_password",
            )
            confirm = st.text_input("Confirm password", type="password", key="signup_confirm")
            st.caption(
                f"Start with {settings.product_trial_runs} extraction runs during a {settings.product_trial_days}-day local trial. Paid plans use Stripe test mode."
            )
            if st.form_submit_button("Create workspace", type="primary", width="stretch"):
                if password != confirm:
                    st.error("The passwords must match.")
                else:
                    try:
                        _install_session(store.signup(company, email, password))
                        st.rerun()
                    except ProductError as error:
                        st.error(str(error))


def _set_report(
    text: str,
    *,
    synthetic: bool,
    approved: bool,
    document: ProcessedDocument | None = None,
    pdf: bytes | None = None,
) -> None:
    report = prepare_report(
        text, source="synthetic" if synthetic else "uploaded", approved=approved
    )
    _clear_report(clear_inputs=False)
    st.session_state.product_report = report
    st.session_state.product_text_verified = synthetic
    if document is not None:
        st.session_state.product_pdf_document = document
        st.session_state.product_pdf_bytes = pdf


def _ingestion() -> None:
    source = st.radio(
        "Report input", ("Upload a document", "Paste text"), horizontal=True, key="product_source"
    )
    approved = st.checkbox(
        "This report is de-identified or approved for local processing.",
        key="product_input_approved",
    )
    if source == "Upload a document":
        upload = st.file_uploader(
            "Pathology report",
            type=["pdf", "txt", "docx", "jpg", "jpeg", "png"],
            help="PDF up to 25 MB and 100 pages. Text, Word documents, and images are processed locally.",
            key="product_upload",
        )
        if st.button(
            "Prepare report",
            type="primary",
            disabled=upload is None or not approved,
            key="product_prepare_upload",
        ):
            assert upload is not None
            try:
                payload = upload.getvalue()
                with st.spinner("Processing the document locally…"):
                    inspection = inspect_upload(upload.name, payload)
                    if inspection.kind == "pdf":
                        doc = process_pdf(upload.name, payload)
                        text = "\n\n".join(page.authoritative_text for page in doc.pages)
                        _set_report(text, synthetic=False, approved=True, document=doc, pdf=payload)
                    else:
                        _set_report(
                            extract_non_pdf_text(upload.name, payload),
                            synthetic=False,
                            approved=True,
                        )
            except ReportInputError as error:
                st.error(str(error))
            except Exception:
                st.error(
                    "The document could not be processed. Check its format, size, permissions, and OCR availability."
                )
    else:
        text = st.text_area("Report text", height=220, key="product_paste")
        if st.button(
            "Prepare report",
            type="primary",
            disabled=not approved or not text.strip(),
            key="product_prepare_text",
        ):
            try:
                _set_report(text, synthetic=False, approved=True)
            except ReportInputError as error:
                st.error(str(error))
    if st.button("Use a synthetic example", key="product_example"):
        try:
            sample = load_synthetic_reports()[0]
            _set_report(sample["text"], synthetic=True, approved=True)
        except (OSError, ValueError, IndexError):
            st.error("The synthetic example is unavailable. Upload or paste an approved report.")


def _invalidate_result() -> None:
    for key in ("product_result", "product_review_snapshot", "product_review_audit"):
        st.session_state.pop(key, None)


def _pdf_text_changed(index: int, generation: int) -> None:
    document = st.session_state.product_pdf_document
    page = document.pages[index]
    page.corrected_text = st.session_state[f"product_page_text_{generation}_{index}"]
    page.excluded_as_blank = False
    page.accepted = False
    st.session_state[f"product_page_verified_{generation}_{index}"] = False
    _invalidate_result()


def _pdf_accepted(index: int, key: str) -> None:
    st.session_state.product_pdf_document.pages[index].accepted = bool(st.session_state[key])
    _invalidate_result()


def _pdf_excluded(index: int, key: str) -> None:
    page = st.session_state.product_pdf_document.pages[index]
    exclude = bool(st.session_state[key])
    if exclude:
        page.accepted = True
        page.excluded_as_blank = True
    else:
        page.excluded_as_blank = False
        page.accepted = False
    _invalidate_result()


def _text_changed() -> None:
    st.session_state.product_text_verified = False
    _invalidate_result()


def _review_source() -> dict[str, Any] | None:
    report = st.session_state.product_report
    generation = int(st.session_state.get("product_generation", 0))
    document = st.session_state.get("product_pdf_document")
    if document is None:
        text = st.text_area(
            "Verify source text",
            value=report["text"],
            height=260,
            key=f"product_text_{generation}",
            on_change=_text_changed,
        )
        verified = st.checkbox("I verified the report text", key="product_text_verified")
        if not verified:
            return None
        return prepare_report(text, source=report["source"], approved=True)
    count = len(document.pages)
    page_number = st.selectbox(
        "Page", range(1, count + 1), key=f"product_page_selected_{generation}"
    )
    assert page_number is not None
    index = page_number - 1
    page = document.pages[index]
    left, right = st.columns(2, gap="large")
    with left:
        st.image(
            render_pdf_page(st.session_state.product_pdf_bytes, page_number),
            alt=f"Original report PDF page {page_number}",
            width="stretch",
        )
    with right:
        st.text_area(
            "Corrected page text",
            value=page.authoritative_text,
            height=330,
            key=f"product_page_text_{generation}_{index}",
            on_change=_pdf_text_changed,
            args=(index, generation),
        )
        if not page.authoritative_text.strip() or page.excluded_as_blank:
            exclude_key = f"product_page_excluded_{generation}_{index}"
            st.checkbox(
                "This is a blank page to exclude",
                value=page.excluded_as_blank,
                key=exclude_key,
                on_change=_pdf_excluded,
                args=(index, exclude_key),
            )
        if not page.excluded_as_blank:
            verify_key = f"product_page_verified_{generation}_{index}"
            st.checkbox(
                "I verified this entire page against the PDF",
                value=page.accepted,
                key=verify_key,
                on_change=_pdf_accepted,
                args=(index, verify_key),
            )
        st.caption(f"Text method · {page.extraction_method.replace('_', ' ')}")
    accepted = sum(page.accepted for page in document.pages)
    st.progress(accepted / count, text=f"{accepted} of {count} pages verified")
    if accepted != count:
        return None
    text, ranges = assemble_accepted_text(document)
    ready = prepare_report(text, source="uploaded", approved=True)
    if ready["text"] == text:
        ready["page_ranges"] = ranges
    ready["processed_document"] = document.model_dump(mode="json")
    return ready


def _review_answers(result: ExtractionResult, report: dict[str, Any], account: Account) -> None:
    scope = st.session_state.product_result_id
    snapshot = st.session_state.get("product_review_snapshot")
    if snapshot is not None:
        st.success("Human review completed for this extraction")
        payload = json.loads(reviewed_results_json([snapshot]))
        payload["company_id"] = account.company_id
        left, right = st.columns(2)
        left.download_button(
            "Download reviewed JSON",
            json.dumps(payload, indent=2),
            "reviewed-extraction.json",
            "application/json",
            key="product_review_download_json",
            on_click="ignore",
        )
        right.download_button(
            "Download reviewed CSV",
            reviewed_results_csv([snapshot]),
            "reviewed-extraction.csv",
            "text/csv",
            key="product_review_download_csv",
            on_click="ignore",
        )
        return
    with st.expander("Verify or correct the extracted answers"):
        st.caption(
            "Choose a decision for all four fields. Choose Correct to apply edited answers. Corrections require exact evidence from the verified source. Account email addresses are self-registered."
        )
        decisions = initial_review_decisions(result)
        with st.form(f"product_answer_review_{scope}"):
            for variable in result.variables:
                field = variable.variable_name
                st.subheader(variable_label(field))
                action = st.selectbox(
                    "Review decision", tuple(_ACTIONS), key=f"product_review_action_{scope}_{field}"
                )
                value = st.text_input(
                    "Corrected value",
                    value=variable.extracted_value or "",
                    key=f"product_review_value_{scope}_{field}",
                )
                statuses = [status.value for status in DocumentationStatus]
                status = st.selectbox(
                    "Corrected documentation status",
                    statuses,
                    index=statuses.index(variable.documentation_status.value),
                    key=f"product_review_status_{scope}_{field}",
                )
                quotes = st.text_area(
                    "Exact correction evidence",
                    help="For multiple evidence quotes, separate them with a line containing ---.",
                    key=f"product_review_quotes_{scope}_{field}",
                )
                alternatives = st.text_area(
                    "Conflicting alternatives",
                    help="For a conflicting correction, enter one value per line in the same order as its evidence quotes.",
                    key=f"product_review_alternatives_{scope}_{field}",
                )
                reason = st.text_input(
                    "Review reason", key=f"product_review_reason_{scope}_{field}"
                )
                decisions[field].update(
                    action=_ACTIONS[action],
                    corrected_value=value,
                    corrected_status=status,
                    corrected_evidence_texts=[
                        quote.strip() for quote in quotes.split("\n---\n") if quote.strip()
                    ],
                    conflicting_alternatives=[
                        item.strip() for item in alternatives.splitlines() if item.strip()
                    ],
                    reason=reason,
                )
            if st.form_submit_button("Complete answer review", type="primary"):
                try:
                    saved, audit = create_review_snapshot(
                        result,
                        decisions,
                        report_text=report["text"],
                        reviewer_identity=account.email,
                        reviewer_identity_verified=False,
                    )
                    st.session_state.product_review_snapshot = saved
                    st.session_state.product_review_audit = audit
                    st.rerun()
                except ValueError as error:
                    for message in str(error).splitlines():
                        st.error(message)


def _results(account: Account) -> None:
    result = st.session_state.get("product_result")
    if result is None:
        return
    st.subheader("Extraction results")
    st.caption(
        f"{_MODEL_NAMES[result.method]} · Machine draft · Verify each answer against its source before use"
    )
    for start in (0, 2):
        for column, variable in zip(
            st.columns(2), result.variables[start : start + 2], strict=True
        ):
            with column, st.container(border=True):
                st.subheader(variable_label(variable.variable_name))
                st.write(variable.extracted_value or "No supported value returned")
                st.badge(
                    variable.documentation_status.value.replace("_", " "),
                    color="green"
                    if variable.documentation_status == DocumentationStatus.SUPPORTED
                    else "orange",
                )
                for span in variable.evidence or []:
                    st.code(span.text, language=None)
                    if span.page_number:
                        st.caption(f"Evidence page {span.page_number}")
    if result.manual_review_required:
        st.warning(result.review_priority_reason or "This extraction needs manual review.")
    st.download_button(
        "Download machine draft JSON",
        extraction_result_json(result),
        "machine-extraction.json",
        "application/json",
        key="product_machine_download",
        on_click="ignore",
    )
    _review_answers(result, st.session_state.product_result_report, account)


def _extraction(runtime: ProductRuntime, store: ProductStore, token: str, account: Account) -> None:
    st.title("Report extraction")
    entitlement = store.entitlement(token)
    st.caption(
        f"{account.company_name} · {_PLAN_NAMES.get(entitlement.plan, entitlement.plan)} · {entitlement.used} of {entitlement.limit} extraction runs used"
    )
    st.warning(
        "Exploratory models require human verification. Review tumor-size values and source evidence carefully.",
        icon=":material/biotech:",
    )
    if "product_report" not in st.session_state:
        _ingestion()
        if "product_report" not in st.session_state:
            return
    else:
        st.button("Start another report", key="product_clear", on_click=_clear_report)
    try:
        report = _review_source()
    except (ReportInputError, PDFProcessingError):
        st.error(
            "The report text is incomplete or cannot be assembled. Verify every page and its transcription."
        )
        return
    catalog = runtime.model_catalog()
    available = [row["method"] for row in catalog if row["available"]]
    names = {row["method"]: row["label"] for row in catalog}
    if not available:
        st.error(
            "No extraction models are configured. Set the product model manifest to trusted model artifacts."
        )
        return
    model = st.selectbox(
        "Extraction model", available, format_func=names.__getitem__, key="product_method"
    )
    if not entitlement.can_extract:
        st.info(
            entitlement.reason or "Select a subscription in Usage and subscription to continue."
        )
    submitted = st.button(
        "Run extraction",
        type="primary",
        icon=":material/play_arrow:",
        disabled=report is None or not entitlement.can_extract,
        key="product_run",
    )
    st.caption(
        "Each successful model run uses one extraction credit. Report text and results stay in server memory for this session."
    )
    if submitted and report is not None:
        try:
            job = uuid4().hex
            with st.spinner("Extracting and checking source evidence…"):
                result = runtime.extract(token, report, str(model), job)
            st.session_state.product_result = result
            st.session_state.product_result_id = job
            st.session_state.product_result_report = report
            st.session_state.pop("product_review_snapshot", None)
            st.session_state.pop("product_review_audit", None)
            st.rerun()
        except ProductError as error:
            st.error(str(error))
    _results(account)


def _subscription(
    store: ProductStore, billing: BillingService, token: str, settings: Settings
) -> None:
    st.title("Usage and subscription")
    entitlement = store.entitlement(token)
    st.badge("Stripe test mode", color="blue")
    plan, usage = st.columns(2)
    plan.metric("Current plan", _PLAN_NAMES.get(entitlement.plan, entitlement.plan))
    usage.metric("Extraction runs used", f"{entitlement.used} / {entitlement.limit}")
    st.progress(min(entitlement.used / max(entitlement.limit, 1), 1.0))
    st.caption(f"Subscription status · {entitlement.status.replace('_', ' ')}")
    if not billing.configured:
        st.info(
            "Stripe test credentials and recurring Price IDs are required to open checkout. The local trial is available while billing is configured."
        )
    has_subscription = bool(
        entitlement.stripe_subscription_id
        and entitlement.status not in {"canceled", "incomplete_expired"}
    )
    if has_subscription:
        st.caption("Use Manage subscription to change an existing Stripe subscription.")
    for column, (plan_id, limit) in zip(
        st.columns(2),
        (
            ("business", settings.product_business_runs),
            ("enterprise", settings.product_enterprise_runs),
        ),
        strict=True,
    ):
        with column, st.container(border=True):
            st.subheader(_PLAN_NAMES[plan_id])
            st.write(f"{limit:,} extraction runs per billing month")
            st.caption(
                "All three models · PDF and text verification · Reviewed JSON and CSV exports"
            )
            if billing.configured:
                try:
                    price = billing.price_info(plan_id)
                    st.caption(f"{price['formatted_amount']} per month in Stripe test mode")
                except ProductError as error:
                    st.caption(str(error))
            if st.button(
                f"Choose {_PLAN_NAMES[plan_id]}",
                key=f"product_choose_{plan_id}",
                disabled=not billing.configured or has_subscription,
            ):
                try:
                    st.session_state.product_checkout_url = billing.checkout(token, plan_id)
                except ProductError as error:
                    st.error(str(error))
    if url := st.session_state.get("product_checkout_url"):
        st.link_button("Continue to Stripe test checkout", url, type="primary")
    if entitlement.stripe_customer_id and st.button(
        "Manage subscription", key="product_manage", disabled=not billing.configured
    ):
        try:
            st.session_state.product_portal_url = billing.portal(token)
        except ProductError as error:
            st.error(str(error))
    if portal := st.session_state.get("product_portal_url"):
        st.link_button("Open Stripe customer portal", portal)
    st.subheader("Recent extraction usage")
    history = store.job_history(token)
    if history:
        usage_rows = pd.DataFrame(history)
        usage_rows["Model"] = usage_rows["method"].map(_MODEL_NAMES)
        usage_rows["Status"] = usage_rows["status"].str.replace("_", " ").str.capitalize()
        for source, label in (
            ("created_at", "Started (UTC)"),
            ("completed_at", "Completed (UTC)"),
        ):
            usage_rows[label] = pd.to_datetime(usage_rows[source], unit="s", utc=True)
        st.dataframe(
            usage_rows[["Model", "Status", "Started (UTC)", "Completed (UTC)"]],
            hide_index=True,
            width="stretch",
            alt="Company extraction usage with model, completion status, and timestamps",
        )
    else:
        st.caption("Your extraction runs will appear here after you process a report.")


def _performance(runtime: ProductRuntime) -> None:
    st.title("Model performance")
    summary = runtime.evaluation_summary()
    if summary is None:
        st.info("A validated internal benchmark is not configured for this installation.")
        return
    st.caption(
        f"Configured internal benchmark · {summary.get('test_reports', 'Unknown')} test reports · "
        f"{summary.get('training_reports', 'Unknown')} training reports"
    )
    st.caption(
        f"Training source · {str(summary.get('training_source', 'unspecified')).replace('_', ' ')}"
    )
    models = summary.get("models", {})
    rows = []
    for field in (
        "histologic_diagnosis",
        "tumor_size",
        "pathological_t_category",
        "pathological_n_category",
    ):
        row = {"Field": variable_label(field)}
        for method, label in (
            ("ml", "Logistic regression"),
            ("svm", "Linear SVM"),
            ("xgboost", "XGBoost"),
        ):
            value = models.get(method, {}).get(field, {}).get("f1_score")
            row[label] = "N/A" if value is None else f"{value:.3f}"
        rows.append(row)
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
        alt="Per-field F1 for logistic regression, Linear SVM, and XGBoost",
    )
    if all(
        models.get(method, {}).get("tumor_size", {}).get("f1_score") == 0
        for method in ("ml", "svm", "xgboost")
    ):
        st.warning(
            "Tumor-size F1 is zero for all three configured models. Correct these values through source review."
        )
    st.write(
        "All field decisions require source verification. These internal results describe the configured models and test collection."
    )


def main() -> None:
    """Render company sign-in and the metered local extraction workspace."""
    st.set_page_config(
        page_title="OncoExtractAI | Company workspace",
        page_icon=":material/biotech:",
        layout="wide",
    )
    settings = get_settings()
    try:
        store = _store(settings)
        token = st.session_state.get("product_token", "")
        if not token:
            _landing(store, settings)
            return
        try:
            account = store.account(token)
        except ProductError as error:
            _install_session("")
            st.warning(str(error))
            _landing(store, settings)
            return
        runtime = ProductRuntime(settings, store)
        billing = BillingService(settings, store)
        if session := st.query_params.get("checkout_session_id"):
            try:
                billing.sync_checkout(token, session)
                st.session_state.product_billing_notice = "Subscription refreshed from Stripe."
            except ProductError as error:
                st.session_state.product_billing_notice = str(error)
            del st.query_params["checkout_session_id"]
        st.sidebar.title("OncoExtractAI")
        st.sidebar.caption(account.company_name)
        page = st.sidebar.radio(
            "Workspace",
            ("Extraction", "Usage and subscription", "Model performance"),
            key="product_navigation",
        )
        st.sidebar.caption(account.email)
        st.sidebar.button("Sign out", key="product_logout", on_click=_logout, args=(store, token))
        st.sidebar.caption("Localhost · Stripe test mode")
        if notice := st.session_state.pop("product_billing_notice", None):
            st.info(notice)
        if page == "Extraction":
            _extraction(runtime, store, token, account)
        elif page == "Usage and subscription":
            _subscription(store, billing, token, settings)
        else:
            _performance(runtime)
    except ProductError as error:
        st.error(str(error))
        if st.button("Return to sign in", key="product_reauthenticate"):
            _install_session("")
            st.rerun()
