"""Exercise the native workspace's HTTP contract without touching source artifacts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from http.cookies import SimpleCookie
from pathlib import Path
from urllib.parse import quote, urlsplit

import pymupdf
import pytest
from pydantic import SecretStr
from starlette.applications import Starlette
from starlette.types import Message

from apps.web_app.server import create_app
from oncoextract.config import Settings
from oncoextract.models.ml_model import MODEL_METHODS, model_path_for_method
from oncoextract.schemas import CORE_VARIABLES

pytestmark = pytest.mark.anyio


@dataclass
class Reply:
    status: int
    headers: dict[str, str]
    body: bytes

    def json(self):
        return json.loads(self.body)


class Browser:
    """Send same-origin ASGI requests and handle the session cookie like a browser."""

    def __init__(self, app: Starlette, origin: str) -> None:
        self.app = app
        self.origin = origin
        self.cookie = ""

    async def request(self, method, path, *, data=None, body=b"", headers=None):
        headers = headers or {}
        origin = urlsplit(self.origin)
        request_headers = {
            "host": origin.netloc,
            "x-onco-request": "1",
            "sec-fetch-site": "same-origin",
        }
        if method != "GET":
            request_headers["origin"] = self.origin
        if self.cookie:
            request_headers["cookie"] = self.cookie
        if data is not None:
            body = json.dumps(data).encode()
            request_headers["content-type"] = "application/json"
        request_headers.update(headers)
        messages: list[Message] = []
        consumed = False

        async def receive():
            nonlocal consumed
            if consumed:
                return {"type": "http.disconnect"}
            consumed = True
            return {"type": "http.request", "body": body, "more_body": False}

        async def send(message):
            messages.append(message)

        await self.app(
            {
                "type": "http",
                "asgi": {"version": "3.0", "spec_version": "2.4"},
                "http_version": "1.1",
                "method": method,
                "path": path,
                "root_path": "",
                "scheme": origin.scheme,
                "query_string": b"",
                "headers": [
                    (key.encode(), value.encode()) for key, value in request_headers.items()
                ],
                "client": ("127.0.0.1", 1234),
                "server": (origin.hostname, origin.port),
            },
            receive,
            send,
        )
        start = messages[0]
        response_headers = {key.decode(): value.decode() for key, value in start["headers"]}
        if cookie := response_headers.get("set-cookie"):
            record = SimpleCookie()
            record.load(cookie)
            session = record["onco_session"].value
            self.cookie = f"onco_session={session}" if session else ""
        return Reply(
            start["status"],
            response_headers,
            b"".join(message.get("body", b"") for message in messages[1:]),
        )

    async def signup(self, name):
        return await self.request(
            "POST",
            "/api/auth/signup",
            data={
                "company_name": f"Synthetic {name} Company",
                "email": f"{name}@example.test",
                "password": "Example password for synthetic HTTP tests",  # pragma: allowlist secret
            },
        )


@pytest.fixture
def anyio_backend():
    return "asyncio"


def configuration(root, **overrides):
    return Settings(
        _env_file=None,
        work_root=root / "temp",
        demo_data_dir=Path(__file__).resolve().parents[1] / "data",
        **overrides,
    )


def revision(draft):
    return {"id": draft["id"], "revision": draft["revision"]}


@pytest.mark.parametrize("path", ("/", "/sign-in", "/register", "/workspace"))
async def test_workspace_page_can_be_reloaded_directly(path):
    page = await Browser(create_app(), "https://workspace.example.test").request("GET", path)
    assert page.status == 200
    assert page.headers["content-type"].startswith("text/html")
    assert b'src="/static/workspace.js"' in page.body


async def test_authentication_origin_and_private_draft_boundaries(tmp_path):
    origin = "https://workspace.example.test"
    app = create_app(configuration(tmp_path, product_app_url=origin))
    async with app.router.lifespan_context(app):
        alice = Browser(app, origin)
        bob = Browser(app, origin)
        public = await alice.request("GET", "/api/models")
        assert public.status == 200
        assert {entry["method"] for entry in public.json()["models"]} == set(MODEL_METHODS)
        assert (await alice.request("GET", "/api/draft")).status == 401
        signup = await alice.signup("alpha")
        assert signup.status == 201
        assert signup.json()["account"]["email"] == "alpha@example.test"
        assert "onco_session" not in signup.json()
        cookie = signup.headers["set-cookie"].lower()
        assert all(flag in cookie for flag in ("httponly", "secure", "samesite=lax"))
        assert signup.headers["cache-control"] == "no-store"
        assert signup.headers["x-content-type-options"] == "nosniff"
        foreign = await alice.request(
            "POST",
            "/api/draft",
            data={"source": "synthetic"},
            headers={"origin": "https://other.example.test"},
        )
        assert foreign.status == 403
        assert (
            await alice.request("POST", "/api/draft", data={"source": "synthetic"})
        ).status == 200
        assert (await bob.signup("beta")).status == 201
        assert (await bob.request("GET", "/api/draft")).json() == {"draft": None}
        assert (await bob.request("GET", "/api/exports/machine.json")).status == 404
        saved_cookie = alice.cookie
        signed_out = await alice.request("POST", "/api/auth/logout", data={})
        assert signed_out.status == 200 and not alice.cookie
        alice.cookie = saved_cookie
        assert (await alice.request("GET", "/api/draft")).status == 401
        assert (await alice.request("GET", "/api/session")).json()["account"] is None
        assert not alice.cookie


async def test_verified_extraction_revision_quota_and_review_exports(
    tmp_path, demo_model_artifacts
):
    models = {}
    for method in MODEL_METHODS:
        path = model_path_for_method(method)
        models[method] = {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    manifest = tmp_path / "models.json"
    manifest.write_text(json.dumps({"schema_version": 1, "models": models}))
    settings = configuration(tmp_path, product_model_manifest=manifest, product_trial_runs=1)
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        owner = Browser(app, settings.product_app_url)
        assert (await owner.signup("research")).status == 201
        source = "SYNTHETIC REPORT\nDiagnosis of invasive adenocarcinoma, pathological pT2a pN0."
        load = await owner.request(
            "POST", "/api/draft", data={"source": "pasted", "text": source, "approved": True}
        )
        assert load.status == 200
        draft = load.json()["draft"]
        assert not draft["verified"]
        command = {**revision(draft), "method": "ml"}
        assert (await owner.request("POST", "/api/extractions", data=command)).status == 422
        edit = await owner.request(
            "PATCH", "/api/draft", data={**revision(draft), "text": source, "verified": True}
        )
        assert edit.status == 200
        verified = edit.json()["draft"]
        assert (await owner.request("POST", "/api/extractions", data=command)).status == 409
        extracted = await owner.request(
            "POST", "/api/extractions", data={**revision(verified), "method": "ml"}
        )
        assert extracted.status == 200, extracted.json()
        measured = extracted.json()["draft"]
        assert extracted.json()["entitlement"]["used"] == 1
        assert measured["result"]["method"] == "ml"
        assert set(x["variable_name"] for x in measured["result"]["variables"]) == set(
            CORE_VARIABLES
        )
        assert (
            await owner.request(
                "POST", "/api/extractions", data={**revision(measured), "method": "svm"}
            )
        ).status == 422
        machine = await owner.request("GET", "/api/exports/machine.json")
        assert machine.status == 200
        assert machine.headers["content-disposition"] == 'attachment; filename="machine.json"'
        assert (await owner.request("GET", "/api/exports/reviewed.csv")).status == 404
        review = await owner.request(
            "POST",
            "/api/review",
            data={
                **revision(measured),
                "decisions": {field: {"action": "accepted"} for field in CORE_VARIABLES},
            },
        )
        assert review.status == 200, review.json()
        assert review.json()["draft"]["review"]["reviewer_identity"] == "research@example.test"
        reviewed_json = await owner.request("GET", "/api/exports/reviewed.json")
        assert reviewed_json.status == 200 and reviewed_json.json()["company_id"]
        assert (await owner.request("GET", "/api/exports/reviewed.csv")).status == 200
        usage = (await owner.request("GET", "/api/billing")).json()
        assert len(usage["history"]) == 1
        assert usage["history"][0]["method"] == "ml"
        assert "operation_id" not in usage["history"][0]
        assert not usage["configured"]
        assert (await owner.request("DELETE", "/api/draft")).json() == {"draft": None}
        assert (await owner.request("GET", "/api/exports/reviewed.csv")).status == 404


async def test_pdf_upload_preview_and_page_verification(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "oncoextract.ocr.ocr_service.OCRService.extract_text", lambda self, *a, **kw: ""
    )
    report = (
        "SYNTHETIC REPORT\nMild synthetic atypia in this fictional resection.\n"
        "Invasive adenocarcinoma with greatest dimension of 3.2 cm and stage pT2a pN0."
    )
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((30, 30), report)
        pdf.new_page()
        body = pdf.tobytes()
    settings = configuration(tmp_path)
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        owner = Browser(app, settings.product_app_url)
        assert (await owner.signup("pdf")).status == 201
        headers = {
            "content-type": "application/octet-stream",
            "x-onco-filename": quote("synthetic review.pdf"),
            "x-onco-approved": "1",
        }
        upload = await owner.request("POST", "/api/draft/upload", body=body, headers=headers)
        assert upload.status == 200, upload.json()
        draft = upload.json()["draft"]
        assert draft["kind"] == "pdf" and not draft["verified"]
        assert len(draft["pages"]) == 2
        preview = await owner.request(
            "GET", "/api/draft/pages/1/image", headers={"x-onco-request": ""}
        )
        assert preview.status == 200 and preview.body.startswith(b"\x89PNG\r\n\x1a\n")
        assert preview.headers["cache-control"] == "no-store"
        for page in draft["pages"]:
            saved = await owner.request(
                "PATCH",
                "/api/draft",
                data={
                    **revision(draft),
                    "page_number": page["page_number"],
                    "text": page["text"],
                    "accepted": True,
                    "excluded_as_blank": not bool(page["text"].strip()),
                },
            )
            assert saved.status == 200, saved.json()
            draft = saved.json()["draft"]
        assert draft["verified"]
        assert draft["pages"][1]["excluded_as_blank"]


async def test_demo_refuses_documents_and_source_edits(tmp_path):
    settings = configuration(tmp_path, product_upload_policy="demo")
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        owner = Browser(app, settings.product_app_url)
        assert (await owner.signup("demo")).json()["upload_policy"] == "demo"
        denied = await owner.request(
            "POST",
            "/api/draft",
            data={
                "source": "pasted",
                "text": "An entirely fictional report for tests.",
                "approved": True,
            },
        )
        assert denied.status == 403
        assert (await owner.request("POST", "/api/draft/upload", body=b"example")).status == 403
        example = await owner.request("POST", "/api/draft", data={"source": "synthetic"})
        assert example.status == 200
        draft = example.json()["draft"]
        replacement = await owner.request(
            "PATCH",
            "/api/draft",
            data={
                **revision(draft),
                "text": "A different synthetic report body.",
                "verified": True,
            },
        )
        assert replacement.status == 403


async def test_webhook_uses_only_provider_signature_and_reports_sanitized_error(
    tmp_path, monkeypatch
):
    settings = configuration(tmp_path, stripe_webhook_secret=SecretStr("whsec_synthetic_http_test"))
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        client = Browser(app, settings.product_app_url)
        body = b'{"id":"evt_synthetic"}'
        bad = await client.request("POST", "/api/stripe/webhook", body=body)
        assert bad.status == 400
        assert bad.json() == {"error": "The Stripe webhook could not be verified."}
        events = []

        def verified(data, signature):
            events.append((data, signature))
            return True

        monkeypatch.setattr(app.state.services.billing, "process_webhook", verified)
        good = await client.request(
            "POST",
            "/api/stripe/webhook",
            body=body,
            headers={"stripe-signature": "synthetic signature", "origin": "", "x-onco-request": ""},
        )
        assert good.status == 200 and good.json() == {"received": True, "applied": True}
        assert events == [(body, "synthetic signature")]
