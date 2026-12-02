"""Same-origin HTTP interface for the company extraction workspace."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import asdict
from pathlib import Path
from threading import BoundedSemaphore, Lock
from typing import Annotated, Any, Literal, TypeVar
from urllib.parse import unquote, urlsplit
from uuid import uuid4

from anyio import create_task_group, fail_after, sleep
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect, Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from apps.web_app.drafts import Draft, DraftBank, DraftError, uploaded_draft
from oncoextract.config import Settings, get_settings
from oncoextract.evaluation.exporter import (
    extraction_result_json,
    reviewed_results_csv,
    reviewed_results_json,
)
from oncoextract.io.report_input import MAX_REPORT_CHARS, ReportInputError, prepare_report
from oncoextract.io.upload_processor import UploadProcessingError
from oncoextract.ocr.pdf_processor import MAX_PDF_BYTES, PDFProcessingError, render_pdf_page
from oncoextract.product.accounts import Account, Entitlement, ProductError, ProductStore
from oncoextract.product.billing import MAX_WEBHOOK_BYTES, BillingService, WebhookValidationError
from oncoextract.product.extraction import ProductRuntime
from oncoextract.review.review_workflow import ReviewDecision, create_review_snapshot
from oncoextract.schemas import CORE_VARIABLES
from oncoextract.utils import load_synthetic_reports

logger = logging.getLogger(__name__)
_STATIC = Path(__file__).with_name("static")
_COOKIE = "onco_session"
_MAX_JSON_BYTES = 512_000
_CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; "
    "font-src 'self'; connect-src 'self'; manifest-src 'self'; base-uri 'none'; "
    "form-action 'self'; frame-ancestors 'none'"
)


class SecurityHeaders:
    """Prevent document responses from being cached, framed, or shared cross-origin."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", ()))
                headers.extend(
                    (
                        (b"cache-control", b"no-store"),
                        (b"content-security-policy", _CSP.encode()),
                        (b"referrer-policy", b"no-referrer"),
                        (b"x-content-type-options", b"nosniff"),
                        (b"x-frame-options", b"DENY"),
                        (b"cross-origin-resource-policy", b"same-origin"),
                        (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
                    )
                )
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_with_headers)


class _Payload(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _Login(_Payload):
    email: Annotated[str, Field(max_length=254)]
    password: Annotated[str, Field(max_length=1024)]


class _Signup(_Login):
    company_name: Annotated[str, Field(max_length=150)]


class _NewDraft(_Payload):
    source: Literal["synthetic", "pasted"]
    text: Annotated[str, Field(max_length=MAX_REPORT_CHARS)] | None = None
    approved: bool = False


class _Revision(_Payload):
    id: Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
    revision: Annotated[int, Field(ge=1)]


class _TextEdit(_Revision):
    text: Annotated[str, Field(max_length=MAX_REPORT_CHARS)]
    verified: bool


class _PageEdit(_Revision):
    text: Annotated[str, Field(max_length=MAX_REPORT_CHARS)]
    page_number: Annotated[int, Field(ge=1, le=100)]
    accepted: bool
    excluded_as_blank: bool = False


class _Extraction(_Revision):
    method: Literal["ml", "svm", "xgboost"]


class _Review(_Revision):
    decisions: Annotated[dict[str, dict[str, Any]], Field(max_length=4)]


class _Plan(_Payload):
    plan: Literal["business", "enterprise"]


class _Checkout(_Payload):
    session_id: Annotated[str, Field(max_length=200)]


Payload = TypeVar("Payload", bound=_Payload)


class Services:
    """Compose existing services with the browser's in-memory session lifecycle."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.origin = settings.product_app_url
        self.secure = urlsplit(self.origin).scheme == "https"
        self.demo = settings.product_upload_policy == "demo"
        self.store = ProductStore(
            settings.assert_write_path(settings.product_db_path, within=settings.product_state_dir),
            plan_limits={
                "trial": settings.product_trial_runs,
                "business": settings.product_business_runs,
                "enterprise": settings.product_enterprise_runs,
            },
            session_hours=settings.product_session_hours,
            trial_days=settings.product_trial_days,
        )
        self.runtime = ProductRuntime(settings, self.store)
        self.billing = BillingService(settings, self.store)
        self.drafts = DraftBank()
        self.processing = BoundedSemaphore(2)
        self.authentication = BoundedSemaphore(4)
        self.pdf = Lock()

    def entitlement(self, token: str) -> dict[str, Any]:
        """Return subscription access without internal Stripe identifiers."""
        return _public_entitlement(self.store.entitlement(token))

    def session(self, token: str, *, optional: bool = False) -> dict[str, Any]:
        """Return account and usage without exposing server-side credentials."""
        account = None
        entitlement = None
        if token:
            try:
                signed_in = self.store.account(token)
                entitlement = self.entitlement(token)
                account = {"company_name": signed_in.company_name, "email": signed_in.email}
            except ProductError:
                if not optional:
                    raise
                self.drafts.revoke(token)
        return {
            "account": account,
            "entitlement": entitlement,
            "upload_policy": "demo" if self.demo else "approved",
            "billing_configured": self.billing.configured,
        }

    @contextmanager
    def lease(self, token: str) -> Iterator[tuple[bytes, Account]]:
        """Require a valid account while giving one worker exclusive draft access."""
        with self.drafts.session(token) as key:
            try:
                account = self.store.account(token)
            except ProductError as error:
                self.drafts.clear(key)
                raise DraftError("Sign in to continue.", status_code=401) from error
            yield key, account
            self.drafts.ensure_current(key)


def _public_entitlement(entitlement: Entitlement) -> dict[str, Any]:
    data = asdict(entitlement)
    data.pop("stripe_customer_id")
    data.pop("stripe_subscription_id")
    return data


def _services(request: Request) -> Services:
    return request.app.state.services


def _cookie(request: Request) -> str:
    token = request.cookies.get(_COOKIE, "")
    return token if 20 <= len(token) <= 256 else ""


def _safe_browser_request(request: Request, *, resource: bool = False) -> None:
    if request.headers.get("sec-fetch-site") == "cross-site":
        raise DraftError("Open this workspace from its configured address.", status_code=403)
    if resource:
        return
    if request.headers.get("x-onco-request") != "1":
        raise DraftError("Open this workspace from its configured address.", status_code=403)
    if (
        request.method not in {"GET", "HEAD"}
        and request.headers.get("origin") != _services(request).origin
    ):
        raise DraftError("Open this workspace from its configured address.", status_code=403)


async def _body(request: Request, limit: int) -> bytes:
    length = request.headers.get("content-length")
    if length is not None:
        try:
            known_length = int(length)
        except ValueError as error:
            raise DraftError("Request length is invalid.", status_code=400) from error
        if not 0 <= known_length <= limit:
            raise DraftError("The request exceeds the size limit.", status_code=413)
    chunks = bytearray()
    try:
        with fail_after(30):
            async for chunk in request.stream():
                if len(chunks) + len(chunk) > limit:
                    raise DraftError("The request exceeds the size limit.", status_code=413)
                chunks.extend(chunk)
    except ClientDisconnect as error:
        raise DraftError("The request was interrupted.", status_code=400) from error
    except TimeoutError as error:
        raise DraftError("The request timed out.", status_code=408) from error
    return bytes(chunks)


async def _payload(request: Request, model: type[Payload]) -> Payload:
    content_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if content_type != "application/json":
        raise DraftError("Use a JSON request for this action.", status_code=415)
    try:
        return model.model_validate_json(await _body(request, _MAX_JSON_BYTES))
    except ValidationError as error:
        raise DraftError("Check the values submitted for this action.") from error


def _draft_or_error(services: Services, key: bytes, expected: _Revision | None = None) -> Draft:
    draft = services.drafts.get(key)
    if draft is None:
        raise DraftError("Load a report to continue.", status_code=404)
    if expected is not None and (draft.id != expected.id or draft.revision != expected.revision):
        raise DraftError("This document changed. Reload it before retrying.", status_code=409)
    return draft


def _draft_response(draft: Draft | None, **extras: Any) -> JSONResponse:
    return JSONResponse({"draft": draft.snapshot() if draft is not None else None, **extras})


async def _authenticated(
    request: Request,
    operation: Callable[[Services, str, bytes, Account], Response],
    *,
    resource: bool = False,
) -> Response:
    _safe_browser_request(request, resource=resource)
    token = _cookie(request)
    if not token:
        raise DraftError("Sign in to continue.", status_code=401)
    services = _services(request)

    def run() -> Response:
        with services.lease(token) as (key, account):
            return operation(services, token, key, account)

    return await run_in_threadpool(run)


async def _account_action(
    request: Request, operation: Callable[[Services, str], Response]
) -> Response:
    _safe_browser_request(request)
    services = _services(request)
    token = _cookie(request)

    def run() -> Response:
        try:
            services.store.account(token)
        except ProductError as error:
            raise DraftError("Sign in to continue.", status_code=401) from error
        return operation(services, token)

    return await run_in_threadpool(run)


@contextmanager
def _slot(gate: BoundedSemaphore | Lock) -> Iterator[None]:
    if not gate.acquire(blocking=False):
        raise DraftError("The workspace is busy. Retry in a moment.", status_code=503)
    try:
        yield
    finally:
        gate.release()


async def _index(_request: Request) -> Response:
    return FileResponse(_STATIC / "index.html")


async def _health(_request: Request) -> Response:
    return JSONResponse({"status": "ok"})


async def _session(request: Request) -> Response:
    _safe_browser_request(request)
    services = _services(request)
    token = _cookie(request)
    state = await run_in_threadpool(services.session, token, optional=True)
    response = JSONResponse(state)
    if state["account"] is None and token:
        response.delete_cookie(_COOKIE, secure=services.secure, httponly=True, samesite="lax")
    return response


async def _sign_in(request: Request) -> Response:
    _safe_browser_request(request)
    services = _services(request)
    signing_up = request.url.path.endswith("/signup")
    payload: _Login = await _payload(request, _Signup if signing_up else _Login)

    def authenticate() -> Response:
        with _slot(services.authentication):
            token = (
                services.store.signup(payload.company_name, payload.email, payload.password)
                if isinstance(payload, _Signup)
                else services.store.login(payload.email, payload.password)
            )
            previous = _cookie(request)
            if previous:
                services.drafts.revoke(previous)
                try:
                    services.store.logout(previous)
                except ProductError:
                    logger.warning("workspace_token_revocation_unavailable")
                finally:
                    services.drafts.revoke(previous)
            response = JSONResponse(services.session(token), status_code=201 if signing_up else 200)
            response.set_cookie(
                _COOKIE,
                token,
                max_age=services.store.session_seconds,
                httponly=True,
                secure=services.secure,
                samesite="lax",
            )
            return response

    return await run_in_threadpool(authenticate)


async def _logout(request: Request) -> Response:
    _safe_browser_request(request)
    services = _services(request)
    token = _cookie(request)

    def clear() -> Response:
        if token:
            services.drafts.revoke(token)
            try:
                services.store.logout(token)
            except ProductError:
                logger.warning("workspace_token_revocation_unavailable")
                response = JSONResponse(
                    {"error": "Document cleared. The sign-in token will expire automatically."},
                    status_code=503,
                )
            else:
                response = JSONResponse(services.session(""))
            finally:
                services.drafts.revoke(token)
        else:
            response = JSONResponse(services.session(""))
        response.delete_cookie(_COOKIE, secure=services.secure, httponly=True, samesite="lax")
        return response

    return await run_in_threadpool(clear)


async def _models(request: Request) -> Response:
    _safe_browser_request(request)
    services = _services(request)

    def models() -> Response:
        return JSONResponse(
            {
                "models": services.runtime.model_catalog(),
                "evaluation": services.runtime.evaluation_summary(),
            }
        )

    return await run_in_threadpool(models)


async def _draft(request: Request) -> Response:
    if request.method in {"GET", "HEAD"}:
        return await _authenticated(
            request, lambda services, _t, key, _a: _draft_response(services.drafts.get(key))
        )
    if request.method == "DELETE":

        def clear(services: Services, _token: str, key: bytes, _account: Account) -> Response:
            services.drafts.clear(key)
            return _draft_response(None)

        return await _authenticated(request, clear)
    if request.method == "POST":
        _safe_browser_request(request)
        new = await _payload(request, _NewDraft)

        def create(services: Services, _token: str, key: bytes, _account: Account) -> Response:
            if new.source == "synthetic":
                path = services.settings.demo_data_dir / "synthetic_reports.json"
                try:
                    text = load_synthetic_reports(path)[0]["text"]
                except (OSError, ValueError, IndexError, KeyError) as error:
                    raise DraftError(
                        "The synthetic report is unavailable.", status_code=503
                    ) from error
            else:
                if services.demo:
                    raise DraftError(
                        "This deployment uses only synthetic reports.", status_code=403
                    )
                text = new.text or ""
            report = prepare_report(text, source=new.source, approved=new.approved)
            draft = Draft(new.source, text=report["text"], verified=new.source == "synthetic")
            services.drafts.replace(key, draft)
            return _draft_response(draft)

        return await _authenticated(request, create)
    _safe_browser_request(request)
    raw = await _body(request, _MAX_JSON_BYTES)
    if (
        request.headers.get("content-type", "").partition(";")[0].strip().lower()
        != "application/json"
    ):
        raise DraftError("Use a JSON request for this action.", status_code=415)
    try:
        edit: _TextEdit | _PageEdit = _TextEdit.model_validate_json(raw)
    except ValidationError:
        try:
            edit = _PageEdit.model_validate_json(raw)
        except ValidationError as error:
            raise DraftError("Check the submitted page or transcription values.") from error

    def update(services: Services, _token: str, key: bytes, _account: Account) -> Response:
        draft = _draft_or_error(services, key, edit)
        if isinstance(edit, _PageEdit):
            draft.update_page(edit.page_number, edit.text, edit.accepted, edit.excluded_as_blank)
        else:
            draft.update_text(edit.text, edit.verified, demo=services.demo)
        return _draft_response(draft)

    return await _authenticated(request, update)


async def _upload(request: Request) -> Response:
    _safe_browser_request(request)
    services = _services(request)
    if services.demo:
        raise DraftError("This deployment uses only synthetic reports.", status_code=403)
    if request.headers.get("content-type") != "application/octet-stream":
        raise DraftError("Upload the document as a binary file.", status_code=415)
    if request.headers.get("x-onco-approved") != "1":
        raise DraftError("Confirm that the document is approved for processing.")
    token = _cookie(request)
    if not token:
        raise DraftError("Sign in to continue.", status_code=401)
    filename = unquote(request.headers.get("x-onco-filename", ""))
    if not 1 <= len(filename) <= 255 or any(character in filename for character in "/\\\x00\r\n"):
        raise DraftError("Choose a supported document file.")

    def prepare(body: bytes) -> Response:
        with services.lease(token) as (key, _account):
            if filename.lower().endswith(".pdf"):
                # PyMuPDF's document operations must not run in parallel threads.
                with _slot(services.pdf):
                    draft = uploaded_draft(filename, body, services.settings, approved=True)
            else:
                draft = uploaded_draft(filename, body, services.settings, approved=True)
            services.store.account(token)
            services.drafts.replace(key, draft)
            return _draft_response(draft)

    # Limit transient upload buffers as well as long-running OCR/model jobs.
    with _slot(services.processing):
        await run_in_threadpool(services.store.account, token)
        body = await _body(request, MAX_PDF_BYTES)
        return await run_in_threadpool(prepare, body)


async def _page_image(request: Request) -> Response:
    number = request.path_params["page_number"]

    def image(services: Services, _token: str, key: bytes, _account: Account) -> Response:
        draft = _draft_or_error(services, key)
        if (
            draft.original_pdf is None
            or draft.document is None
            or not 1 <= number <= len(draft.document.pages)
        ):
            raise DraftError("That PDF page is not available.", status_code=404)
        with _slot(services.pdf):
            return Response(
                render_pdf_page(draft.original_pdf, number, dpi=120), media_type="image/png"
            )

    return await _authenticated(request, image, resource=True)


async def _extract(request: Request) -> Response:
    _safe_browser_request(request)
    command = await _payload(request, _Extraction)

    def extract(services: Services, token: str, key: bytes, _account: Account) -> Response:
        draft = _draft_or_error(services, key, command)
        with _slot(services.processing):
            result = services.runtime.extract(token, draft.as_report(), command.method, uuid4().hex)
        draft.result = result
        draft.review = None
        draft.revision += 1
        return _draft_response(draft, entitlement=services.entitlement(token))

    return await _authenticated(request, extract)


async def _review(request: Request) -> Response:
    _safe_browser_request(request)
    command = await _payload(request, _Review)

    def review(services: Services, _token: str, key: bytes, account: Account) -> Response:
        draft = _draft_or_error(services, key, command)
        if draft.result is None:
            raise DraftError("Run extraction before completing human review.")
        decisions: dict[str, dict[str, Any]] = {}
        for field, values in command.decisions.items():
            if field not in CORE_VARIABLES:
                raise DraftError("Choose decisions for the four extraction fields.")
            try:
                decision = ReviewDecision.model_validate({**values, "variable_name": field})
            except ValidationError as error:
                raise DraftError(
                    "Check the review fields and limits before completing review."
                ) from error
            decisions[field] = decision.model_dump(mode="json")
        try:
            snapshot, _audit = create_review_snapshot(
                draft.result,
                decisions,
                report_text=draft.as_report()["text"],
                reviewer_identity=account.email,
                reviewer_identity_verified=False,
            )
        except ValueError as error:
            raise DraftError(str(error)) from error
        draft.review = snapshot
        draft.revision += 1
        return _draft_response(draft)

    return await _authenticated(request, review)


async def _export(request: Request) -> Response:
    format_name = request.path_params["format_name"]

    def export(services: Services, _token: str, key: bytes, account: Account) -> Response:
        draft = _draft_or_error(services, key)
        if format_name == "machine.json" and draft.result is not None:
            body, mime = extraction_result_json(draft.result), "application/json"
        elif format_name == "reviewed.json" and draft.review is not None:
            payload = json.loads(reviewed_results_json([draft.review]))
            payload["company_id"] = account.company_id
            body, mime = json.dumps(payload, indent=2), "application/json"
        elif format_name == "reviewed.csv" and draft.review is not None:
            body, mime = reviewed_results_csv([draft.review]), "text/csv"
        else:
            raise DraftError("This export is not available yet.", status_code=404)
        return Response(
            body,
            media_type=mime,
            headers={"Content-Disposition": f'attachment; filename="{format_name}"'},
        )

    return await _authenticated(request, export, resource=True)


async def _billing(request: Request) -> Response:
    def billing(services: Services, token: str) -> Response:
        entitlement = services.store.entitlement(token)
        plans = {}
        for name, price_id, limit in (
            (
                "business",
                services.settings.stripe_business_price_id,
                services.settings.product_business_runs,
            ),
            (
                "enterprise",
                services.settings.stripe_enterprise_price_id,
                services.settings.product_enterprise_runs,
            ),
        ):
            plans[name] = {
                "limit": limit,
                "available": services.billing.configured and bool(price_id),
            }
            if plans[name]["available"]:
                try:
                    plans[name]["formatted_amount"] = services.billing.price_info(name)[
                        "formatted_amount"
                    ]
                except ProductError:
                    plans[name]["available"] = False
        history = services.store.job_history(token)
        return JSONResponse(
            {
                "configured": services.billing.configured,
                "entitlement": _public_entitlement(entitlement),
                "history": [
                    {key: value for key, value in record.items() if key != "operation_id"}
                    for record in history
                ],
                "plans": plans,
                "has_customer": bool(entitlement.stripe_customer_id),
                "has_subscription": bool(entitlement.stripe_subscription_id)
                and entitlement.status not in {"canceled", "incomplete_expired"},
            }
        )

    return await _account_action(request, billing)


async def _checkout(request: Request) -> Response:
    _safe_browser_request(request)
    command = await _payload(request, _Plan)
    return await _account_action(
        request,
        lambda services, token: JSONResponse(
            {"url": services.billing.checkout(token, command.plan)}
        ),
    )


async def _portal(request: Request) -> Response:
    return await _account_action(
        request,
        lambda services, token: JSONResponse({"url": services.billing.portal(token)}),
    )


async def _sync(request: Request) -> Response:
    _safe_browser_request(request)
    command = await _payload(request, _Checkout)

    def sync(services: Services, token: str) -> Response:
        services.billing.sync_checkout(token, command.session_id)
        return JSONResponse(services.session(token))

    return await _account_action(request, sync)


async def _stripe_webhook(request: Request) -> Response:
    body = await _body(request, MAX_WEBHOOK_BYTES)
    signature = request.headers.get("stripe-signature", "")
    try:
        applied = await run_in_threadpool(
            _services(request).billing.process_webhook, body, signature
        )
    except WebhookValidationError as error:
        raise DraftError("The Stripe webhook could not be verified.", status_code=400) from error
    except ProductError as error:
        raise DraftError(
            "Billing reconciliation is unavailable. Retry.", status_code=503
        ) from error
    return JSONResponse({"received": True, "applied": applied})


async def _handle_error(_request: Request, error: Exception) -> Response:
    if isinstance(error, DraftError):
        return JSONResponse({"error": str(error)}, status_code=error.status_code)
    if isinstance(error, (UploadProcessingError, PDFProcessingError)):
        return JSONResponse(
            {"error": "The file could not be processed. Check its format, size, and readability."},
            status_code=422,
        )
    if isinstance(error, (ReportInputError, ProductError)):
        return JSONResponse({"error": str(error)}, status_code=422)
    if isinstance(error, HTTPException):
        return JSONResponse(
            {"error": str(error.detail)}, status_code=error.status_code, headers=error.headers
        )
    logger.error("workspace_request_failed", extra={"failure_type": type(error).__name__})
    return JSONResponse({"error": "The workspace could not complete the request."}, status_code=500)


def create_app(settings: Settings | None = None) -> Starlette:
    """Assemble the native workspace and keep state initialization at server startup."""

    async def sweep(drafts: DraftBank) -> None:
        while True:
            await sleep(60)
            drafts.sweep()

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        services = Services(settings or get_settings())
        app.state.services = services
        async with create_task_group() as tasks:
            tasks.start_soon(sweep, services.drafts)
            try:
                yield
            finally:
                tasks.cancel_scope.cancel()

    app = Starlette(
        lifespan=lifespan,
        routes=[
            Route("/", _index),
            Route("/sign-in", _index),
            Route("/register", _index),
            Route("/workspace", _index),
            Route("/health", _health),
            Route("/api/session", _session),
            Route("/api/auth/signup", _sign_in, methods=["POST"]),
            Route("/api/auth/login", _sign_in, methods=["POST"]),
            Route("/api/auth/logout", _logout, methods=["POST"]),
            Route("/api/models", _models),
            Route("/api/draft", _draft, methods=["GET", "POST", "PATCH", "DELETE"]),
            Route("/api/draft/upload", _upload, methods=["POST"]),
            Route("/api/draft/pages/{page_number:int}/image", _page_image),
            Route("/api/extractions", _extract, methods=["POST"]),
            Route("/api/review", _review, methods=["POST"]),
            Route("/api/exports/{format_name}", _export),
            Route("/api/billing", _billing),
            Route("/api/billing/checkout", _checkout, methods=["POST"]),
            Route("/api/billing/portal", _portal, methods=["POST"]),
            Route("/api/billing/sync", _sync, methods=["POST"]),
            Route("/api/stripe/webhook", _stripe_webhook, methods=["POST"]),
            Mount("/static", app=StaticFiles(directory=_STATIC, check_dir=False)),
        ],
        exception_handlers={
            error: _handle_error
            for error in (
                DraftError,
                ProductError,
                ReportInputError,
                UploadProcessingError,
                PDFProcessingError,
                HTTPException,
                Exception,
            )
        },
    )
    app.add_middleware(SecurityHeaders)
    return app


app = create_app()
