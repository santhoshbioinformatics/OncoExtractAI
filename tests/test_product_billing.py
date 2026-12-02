"""Verify Stripe test billing without sending requests to an external service."""

from __future__ import annotations

import copy
import hashlib
import hmac
import io
import json
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests
from pydantic import SecretStr

from oncoextract.config import Settings
from oncoextract.product.accounts import ProductStore
from oncoextract.product.billing import (
    MAX_WEBHOOK_BYTES,
    STRIPE_API,
    BillingError,
    BillingService,
    WebhookValidationError,
)
from oncoextract.product.webhooks import create_webhook_server


@pytest.fixture
def billing(tmp_path):
    settings = Settings(
        _env_file=None,
        work_root=tmp_path,
        stripe_secret_key=SecretStr("sk_test_fixture"),
        stripe_webhook_secret=SecretStr("whsec_fixture"),
        stripe_business_price_id="price_business",
        stripe_enterprise_price_id="price_enterprise",
    )
    store = ProductStore(settings.product_db_path)
    token = store.signup("Synthetic Lab", "owner@example.com", "Synthetic billing password 42")
    return BillingService(settings, store), token


class FakeStripe:
    def __init__(self, service, token):
        self.company_id = service.store.account(token).company_id
        self.created = int(time.time())
        self.calls = []
        self.sessions = []
        self.subscription_visible = True
        self.other_subscriptions = []
        self.checkout_url = "https://checkout.stripe.com/c/pay/cs_test_owned"
        self.session = {
            "id": "cs_test_owned",
            "livemode": False,
            "mode": "subscription",
            "status": "complete",
            "payment_status": "paid",
            "client_reference_id": self.company_id,
            "customer": "cus_owned",
            "subscription": "sub_owned",
        }
        self.subscription = {
            "id": "sub_owned",
            "livemode": False,
            "created": self.created,
            "customer": "cus_owned",
            "status": "active",
            "cancel_at_period_end": False,
            "metadata": {"company_id": self.company_id},
            "items": {
                "data": [
                    {
                        "price": {"id": "price_business"},
                        "current_period_start": self.created,
                        "current_period_end": self.created + 30 * 86400,
                    }
                ]
            },
        }
        self.price = {
            "id": "price_business",
            "livemode": False,
            "active": True,
            "unit_amount": 12500,
            "currency": "usd",
            "recurring": {"interval": "month", "interval_count": 1},
        }

    def __call__(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        assert kwargs["timeout"] == (5, 20) and kwargs["allow_redirects"] is False
        assert kwargs["headers"]["Authorization"] == "Bearer sk_test_fixture"
        path = url.removeprefix(STRIPE_API)
        if method == "GET" and path.startswith("/prices/"):
            result = {**self.price, "id": path.removeprefix("/prices/")}
        elif method == "POST" and path == "/customers":
            result = {"id": "cus_owned", "livemode": False}
        elif method == "POST" and path == "/checkout/sessions":
            result = {
                "id": "cs_test_open" + str(len(self.sessions) + 1),
                "livemode": False,
                "mode": "subscription",
                "url": self.checkout_url,
                "status": "open",
                "created": self.created + len(self.sessions),
                "expires_at": self.created + 86400,
                "customer": "cus_owned",
                "client_reference_id": self.company_id,
                "metadata": {
                    "company_id": self.company_id,
                    "plan": kwargs["data"]["metadata[plan]"],
                },
            }
            self.sessions.append(result)
        elif method == "POST" and path == "/billing_portal/sessions":
            result = {"url": "https://billing.stripe.com/p/session/test_owned"}
        elif method == "GET" and path == "/checkout/sessions":
            result = {"data": self.sessions, "has_more": False}
        elif (
            method == "POST" and path.startswith("/checkout/sessions/") and path.endswith("/expire")
        ):
            session_id = path.split("/")[-2]
            result = next(session for session in self.sessions if session["id"] == session_id)
            result.update(status="expired", url=None)
        elif method == "GET" and path.startswith("/checkout/sessions/"):
            result = self.session
        elif method == "GET" and path == "/subscriptions":
            result = {
                "data": [self.subscription, *self.other_subscriptions]
                if self.subscription_visible
                else [],
                "has_more": False,
            }
        elif method == "GET" and path.startswith("/subscriptions/"):
            result = next(
                subscription
                for subscription in [self.subscription, *self.other_subscriptions]
                if subscription["id"] == path.split("/")[-1]
            )
        else:
            raise AssertionError("Unexpected synthetic Stripe route.")
        return SimpleNamespace(status_code=200, json=lambda: copy.deepcopy(result))


def install_api(monkeypatch, service, token):
    fake = FakeStripe(service, token)
    monkeypatch.setattr("oncoextract.product.billing.requests.request", fake)
    return fake


def signed(service, event, *, timestamp=None):
    timestamp = int(time.time()) if timestamp is None else timestamp
    raw = json.dumps(event, separators=(",", ":")).encode()
    value = hmac.new(
        service.settings.stripe_webhook_secret.get_secret_value().encode(),
        str(timestamp).encode() + b"." + raw,
        hashlib.sha256,
    ).hexdigest()
    return raw, f"t={timestamp},v1={value}"


def event(
    *,
    identity="evt_fixture",
    created=None,
    event_type="customer.subscription.updated",
    customer="cus_owned",
    live=False,
):
    return {
        "id": identity,
        "livemode": live,
        "created": int(time.time()) if created is None else created,
        "type": event_type,
        "data": {"object": {"livemode": live, "customer": customer}},
    }


def test_missing_keys_keep_trial_and_never_contact_stripe(billing, monkeypatch):
    service, token = billing
    settings = service.settings.model_copy(update={"stripe_secret_key": None})
    missing = BillingService(settings, service.store)
    request = MagicMock()
    monkeypatch.setattr("oncoextract.product.billing.requests.request", request)
    assert not missing.configured
    with pytest.raises(BillingError, match="test secret key"):
        missing.checkout(token, "business")
    assert service.store.entitlement(token).plan == "trial"
    request.assert_not_called()


def test_live_key_is_rejected_before_network_access(billing, monkeypatch):
    service, token = billing
    service.settings = service.settings.model_copy(
        update={"stripe_secret_key": SecretStr("sk_live_fixture")}
    )
    request = MagicMock()
    monkeypatch.setattr("oncoextract.product.billing.requests.request", request)
    assert not service.configured
    with pytest.raises(BillingError, match="test keys only"):
        service.checkout(token, "business")
    request.assert_not_called()


@pytest.mark.parametrize(
    "update",
    [
        {"livemode": True},
        {"active": False},
        {"recurring": None},
        {"recurring": {"interval": "year", "interval_count": 1}},
        {"unit_amount": None},
        {"unit_amount": True},
    ],
)
def test_checkout_requires_a_fixed_monthly_active_test_price(billing, monkeypatch, update):
    service, token = billing
    fake = install_api(monkeypatch, service, token)
    fake.price.update(update)
    with pytest.raises(BillingError):
        service.checkout(token, "business")
    assert service.store.billing_identity(token)["customer_id"] is None


def test_checkout_sets_company_ownership_and_test_subscription_mode(billing, monkeypatch):
    service, token = billing
    fake = install_api(monkeypatch, service, token)
    fake.subscription_visible = False
    assert service.configured
    assert service.price_info("business")["formatted_amount"] == "USD 125.00"
    assert service.checkout(token, "business") == fake.checkout_url
    calls = [call for call in fake.calls if call[1].endswith("/checkout/sessions")]
    payload = calls[-1][2]["data"]
    assert payload["mode"] == "subscription" and payload["customer"] == "cus_owned"
    assert payload["metadata[company_id]"] == service.store.account(token).company_id
    assert payload["client_reference_id"] == payload["metadata[company_id]"]
    assert "{CHECKOUT_SESSION_ID}" in payload["success_url"]
    assert calls[-1][2]["headers"]["Idempotency-Key"].startswith("oncoextract-checkout-")
    assert service.store.entitlement(token).plan == "trial"


def test_hosted_stripe_checkout_and_portal_return_to_configured_https_origin(billing, monkeypatch):
    local_service, token = billing
    origin = Settings(_env_file=None, product_app_url="https://Demo.Example.org:443/").product_app_url
    assert origin == "https://demo.example.org"
    service = BillingService(
        local_service.settings.model_copy(update={"product_app_url": origin}), local_service.store
    )
    fake = install_api(monkeypatch, service, token)
    fake.subscription_visible = False
    service.checkout(token, "business")
    checkout_data = fake.calls[-1][2]["data"]
    assert checkout_data["success_url"] == origin + "?checkout_session_id={CHECKOUT_SESSION_ID}"
    assert checkout_data["cancel_url"] == origin + "?checkout=cancelled"
    service.portal(token)
    assert fake.calls[-1][2]["data"]["return_url"] == origin


@pytest.mark.parametrize(
    "origin",
    [
        "http://demo.example.org",
        "https://owner@demo.example.org",
        "https://demo.example.org/path",
        "https://demo.example.org?",
        "https://demo.example.org#",
        "https://demo.example.org:0",
        "https://demo.example.org:99999",
        "https://demo.example.org\\example.com",
        "https://demo.example.org\n",
    ],
)
def test_product_origin_requires_a_canonical_https_or_loopback_origin(origin):
    with pytest.raises(ValueError):
        Settings(_env_file=None, product_app_url=origin)


def test_zero_decimal_price_display_is_preserved(billing, monkeypatch):
    service, token = billing
    fake = install_api(monkeypatch, service, token)
    fake.price.update(currency="jpy", unit_amount=1200)
    assert service.price_info("business")["formatted_amount"] == "JPY 1,200"


def test_checkout_rejects_an_unexpected_redirect_host(billing, monkeypatch):
    service, token = billing
    fake = install_api(monkeypatch, service, token)
    fake.subscription_visible = False
    fake.checkout_url = "https://checkout.stripe.com.example.org/fake"
    with pytest.raises(BillingError, match="unexpected billing page"):
        service.checkout(token, "business")


def test_portal_is_bound_to_the_authenticated_customer(billing, monkeypatch):
    service, token = billing
    fake = install_api(monkeypatch, service, token)
    with pytest.raises(BillingError, match="Create a Stripe"):
        service.portal(token)
    service.store.bind_customer(token, "cus_owned")
    assert service.portal(token).startswith("https://billing.stripe.com/")
    assert fake.calls[-1][2]["data"]["customer"] == "cus_owned"


def test_checkout_return_refreshes_verified_current_subscription(billing, monkeypatch):
    service, token = billing
    install_api(monkeypatch, service, token)
    service.store.bind_customer(token, "cus_owned")
    service.sync_checkout(token, "cs_test_owned")
    entitlement = service.store.entitlement(token)
    assert entitlement.plan == "business" and entitlement.status == "active"
    assert entitlement.limit == 250 and entitlement.can_extract
    with pytest.raises(BillingError, match="existing subscription"):
        service.checkout(token, "enterprise")


@pytest.mark.parametrize(
    "update",
    [
        {"client_reference_id": "another_company"},
        {"customer": "cus_another"},
        {"payment_status": "unpaid"},
        {"status": "open"},
        {"livemode": True},
    ],
)
def test_a_return_query_cannot_grant_access_to_an_unverified_checkout(billing, monkeypatch, update):
    service, token = billing
    fake = install_api(monkeypatch, service, token)
    fake.session.update(update)
    service.store.bind_customer(token, "cus_owned")
    with pytest.raises(BillingError):
        service.sync_checkout(token, "cs_test_owned")
    assert service.store.entitlement(token).plan == "trial"


def test_signed_webhook_reconciles_latest_state_and_is_idempotent(billing, monkeypatch):
    service, token = billing
    fake = install_api(monkeypatch, service, token)
    service.store.bind_customer(token, "cus_owned")
    payload = event(created=fake.created)
    # The event body's status is stale. The current API state is authoritative.
    payload["data"]["object"]["status"] = "canceled"
    raw, signature = signed(service, payload)
    assert service.process_webhook(raw, signature)
    assert service.store.entitlement(token).status == "active"
    assert service.process_webhook(raw, signature) is False
    assert all(call[0] == "GET" for call in fake.calls)


def test_late_event_cannot_restore_access_after_payment_failure(billing, monkeypatch):
    service, token = billing
    fake = install_api(monkeypatch, service, token)
    service.store.bind_customer(token, "cus_owned")
    assert service.process_webhook(
        *signed(service, event(identity="evt_first", created=fake.created))
    )
    fake.subscription["status"] = "past_due"
    assert service.process_webhook(
        *signed(
            service,
            event(
                identity="evt_failed", created=fake.created + 2, event_type="invoice.payment_failed"
            ),
        )
    )
    assert not service.store.entitlement(token).can_extract
    fake.subscription["status"] = "active"
    assert (
        service.process_webhook(
            *signed(service, event(identity="evt_older", created=fake.created + 1))
        )
        is False
    )
    assert service.store.entitlement(token).status == "past_due"


@pytest.mark.parametrize(
    "signature", ["", "t=1,v1=bad", "t=abc,v1=bad", "t=1,t=2,v1=bad", "t=123,v1=☃"]
)
def test_invalid_webhook_signatures_are_rejected(billing, signature):
    service, _ = billing
    with pytest.raises(WebhookValidationError):
        service.process_webhook(b"{}", signature)


def test_raw_body_signature_expiry_and_live_events_are_rejected(billing):
    service, _ = billing
    raw, signature = signed(service, event())
    with pytest.raises(WebhookValidationError):
        service.process_webhook(raw + b" ", signature)
    with pytest.raises(WebhookValidationError):
        service.process_webhook(*signed(service, event(), timestamp=int(time.time()) - 301))
    with pytest.raises(WebhookValidationError):
        service.process_webhook(*signed(service, event(live=True)))
    with pytest.raises(WebhookValidationError):
        service.process_webhook(b"x" * (MAX_WEBHOOK_BYTES + 1), signature)


def test_unknown_customer_and_unrelated_events_do_not_change_entitlements(billing, monkeypatch):
    service, token = billing
    request = MagicMock()
    monkeypatch.setattr("oncoextract.product.billing.requests.request", request)
    assert service.process_webhook(*signed(service, event(customer="cus_unknown"))) is False
    assert service.process_webhook(*signed(service, event(event_type="customer.created"))) is False
    request.assert_not_called()
    assert service.store.entitlement(token).plan == "trial"


def test_provider_errors_are_sanitized(billing, monkeypatch):
    service, _ = billing

    def fail(*_args, **_kwargs):
        raise requests.ConnectionError("raw fake credential or provider diagnostics")

    monkeypatch.setattr("oncoextract.product.billing.requests.request", fail)
    with pytest.raises(BillingError) as caught:
        service.price_info("business")
    assert "raw fake credential" not in str(caught.value)


def test_webhook_handler_enforces_size_and_path_without_reading_payload(billing, monkeypatch):
    service, _ = billing
    server = MagicMock()
    factory = MagicMock(return_value=server)
    monkeypatch.setattr("oncoextract.product.webhooks.ThreadingHTTPServer", factory)
    assert create_webhook_server(service, port=0) is server
    assert factory.call_args.args[0] == ("127.0.0.1", 0)
    handler_type = factory.call_args.args[1]
    handler = handler_type.__new__(handler_type)
    handler.path = "/stripe/webhook"
    handler.headers = {"Content-Length": str(MAX_WEBHOOK_BYTES + 1)}
    handler.rfile = MagicMock()
    handler.wfile = io.BytesIO()
    handler.send_response = MagicMock()
    handler.send_header = MagicMock()
    handler.end_headers = MagicMock()
    handler.do_POST()
    handler.send_response.assert_called_once_with(413)
    handler.rfile.read.assert_not_called()
    handler.path = "/unknown"
    handler.send_response.reset_mock()
    handler.do_POST()
    handler.send_response.assert_called_once_with(404)


@pytest.mark.parametrize("secret", [None, "", "whsec_", "wrong_signing_key"])
def test_missing_or_empty_webhook_secret_cannot_verify_events(billing, secret):
    service, _ = billing
    service.settings = service.settings.model_copy(
        update={"stripe_webhook_secret": None if secret is None else SecretStr(secret)}
    )
    with pytest.raises(BillingError, match="Configure the Stripe webhook"):
        service.process_webhook(b"{}", "t=123,v1=abc")


def test_unknown_price_revokes_existing_subscription_access(billing, monkeypatch):
    service, token = billing
    fake = install_api(monkeypatch, service, token)
    service.store.bind_customer(token, "cus_owned")
    assert service.process_webhook(
        *signed(service, event(identity="evt_establish", created=fake.created))
    )
    fake.subscription["items"]["data"][0]["price"]["id"] = "price_unconfigured"
    assert service.process_webhook(
        *signed(service, event(identity="evt_unknown", created=fake.created + 1))
    )
    entitlement = service.store.entitlement(token)
    assert entitlement.plan == "business" and entitlement.status == "configuration_required"
    assert not entitlement.can_extract
    fake.subscription["status"] = "canceled"
    assert service.process_webhook(
        *signed(
            service,
            event(
                identity="evt_cancel_unknown",
                created=fake.created + 2,
                event_type="customer.subscription.deleted",
            ),
        )
    )
    assert service.store.entitlement(token).status == "canceled"
    assert not service.store.entitlement(token).can_extract


def test_newer_canceled_subscription_cannot_replace_an_active_bound_one(billing, monkeypatch):
    service, token = billing
    fake = install_api(monkeypatch, service, token)
    service.store.bind_customer(token, "cus_owned")
    assert service.process_webhook(
        *signed(service, event(identity="evt_bound", created=fake.created))
    )
    newer = copy.deepcopy(fake.subscription)
    newer.update(id="sub_newer", created=fake.created + 1, status="canceled")
    fake.other_subscriptions.append(newer)
    assert service.process_webhook(
        *signed(service, event(identity="evt_other_deleted", created=fake.created + 2))
    )
    entitlement = service.store.entitlement(token)
    assert entitlement.stripe_subscription_id == "sub_owned" and entitlement.can_extract


def test_canceled_subscription_can_transition_to_genuine_resubscription(billing, monkeypatch):
    service, token = billing
    fake = install_api(monkeypatch, service, token)
    service.store.bind_customer(token, "cus_owned")
    assert service.process_webhook(
        *signed(service, event(identity="evt_original", created=fake.created))
    )
    fake.subscription["status"] = "canceled"
    newer = copy.deepcopy(fake.subscription)
    newer.update(id="sub_restarted", status="active", created=fake.created + 1)
    fake.other_subscriptions.append(newer)
    assert service.process_webhook(
        *signed(service, event(identity="evt_restarted", created=fake.created + 2))
    )
    entitlement = service.store.entitlement(token)
    assert entitlement.stripe_subscription_id == "sub_restarted" and entitlement.can_extract


def test_renewed_subscription_starts_new_usage_period(billing, monkeypatch):
    service, token = billing
    fake = install_api(monkeypatch, service, token)
    service.store.bind_customer(token, "cus_owned")
    assert service.process_webhook(
        *signed(service, event(identity="evt_period_original", created=fake.created))
    )
    service.store.reserve_extraction(token, "ml", "synthetic_operation")
    service.store.finish_extraction(token, "synthetic_operation", success=True)
    assert service.store.entitlement(token).used == 1
    next_start = fake.created + 30 * 86400
    fake.subscription["items"]["data"][0].update(
        current_period_start=next_start, current_period_end=next_start + 30 * 86400
    )
    monkeypatch.setattr("oncoextract.product.accounts._now", lambda: next_start + 1)
    assert service.process_webhook(
        *signed(service, event(identity="evt_period_new", created=fake.created + 1))
    )
    refreshed_token = service.store.login("owner@example.com", "Synthetic billing password 42")
    entitlement = service.store.entitlement(refreshed_token)
    assert (
        entitlement.used == 0 and entitlement.period_start == next_start and entitlement.can_extract
    )


def test_cancel_at_period_end_preserves_access_only_until_current_end(billing, monkeypatch):
    service, token = billing
    fake = install_api(monkeypatch, service, token)
    service.store.bind_customer(token, "cus_owned")
    fake.subscription["cancel_at_period_end"] = True
    assert service.process_webhook(
        *signed(service, event(identity="evt_scheduled_cancel", created=fake.created))
    )
    entitlement = service.store.entitlement(token)
    assert entitlement.cancel_at_period_end and entitlement.can_extract
    monkeypatch.setattr("oncoextract.product.accounts._now", lambda: entitlement.period_end + 1)
    refreshed_token = service.store.login("owner@example.com", "Synthetic billing password 42")
    assert not service.store.entitlement(refreshed_token).can_extract


def test_malformed_bound_subscription_items_fail_closed(billing, monkeypatch):
    service, token = billing
    fake = install_api(monkeypatch, service, token)
    service.store.bind_customer(token, "cus_owned")
    assert service.process_webhook(
        *signed(service, event(identity="evt_items_valid", created=fake.created))
    )
    fake.subscription["items"] = {"data": {"invalid": "shape"}}
    assert service.process_webhook(
        *signed(service, event(identity="evt_items_bad", created=fake.created + 1))
    )
    assert service.store.entitlement(token).status == "configuration_required"
    assert not service.store.entitlement(token).can_extract


def test_repeat_checkout_reuses_open_session_and_plan_switch_expires_it(billing, monkeypatch):
    service, token = billing
    fake = install_api(monkeypatch, service, token)
    fake.subscription_visible = False
    first = service.checkout(token, "business")
    assert service.checkout(token, "business") == first
    assert len(fake.sessions) == 1 and fake.sessions[0]["status"] == "open"
    service.checkout(token, "enterprise")
    assert len(fake.sessions) == 2
    assert fake.sessions[0]["status"] == "expired"
    assert fake.sessions[1]["status"] == "open"
    assert fake.sessions[1]["metadata"]["plan"] == "enterprise"
    service.checkout(token, "business")
    assert len(fake.sessions) == 3
    assert sum(session["status"] == "open" for session in fake.sessions) == 1
    creation_keys = [
        kwargs["headers"]["Idempotency-Key"]
        for method, url, kwargs in fake.calls
        if method == "POST" and url.endswith("/checkout/sessions")
    ]
    assert len(set(creation_keys)) == 3


def test_concurrent_checkout_creates_only_one_open_session(billing, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    service, token = billing
    fake = install_api(monkeypatch, service, token)
    fake.subscription_visible = False
    with ThreadPoolExecutor(max_workers=2) as pool:
        urls = list(pool.map(lambda _: service.checkout(token, "business"), range(2)))
    assert urls[0] == urls[1] and len(fake.sessions) == 1


def test_provider_active_subscription_is_reconciled_before_new_checkout(billing, monkeypatch):
    service, token = billing
    fake = install_api(monkeypatch, service, token)
    with pytest.raises(BillingError, match="existing subscription"):
        service.checkout(token, "business")
    assert service.store.entitlement(token).plan == "business"
    assert fake.sessions == []
