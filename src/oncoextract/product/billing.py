"""Stripe test-mode checkout, customer portal, and signed subscription reconciliation."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import time
from typing import Any
from urllib.parse import urlsplit

import requests
from filelock import FileLock, Timeout

from oncoextract.config import Settings
from oncoextract.product.accounts import ProductError, ProductStore

STRIPE_API = "https://api.stripe.com/v1"
STRIPE_VERSION = "2026-11-18.endive"
MAX_WEBHOOK_BYTES = 256 * 1024
_ZERO_DECIMAL = {
    "bif",
    "clp",
    "djf",
    "gnf",
    "jpy",
    "kmf",
    "krw",
    "mga",
    "pyg",
    "rwf",
    "ugx",
    "vnd",
    "vuv",
    "xaf",
    "xof",
    "xpf",
}
_SUBSCRIPTION_EVENTS = {
    "customer.subscription.created",
    "customer.subscription.updated",
    "customer.subscription.deleted",
    "customer.subscription.paused",
    "customer.subscription.resumed",
    "checkout.session.completed",
    "invoice.paid",
    "invoice.payment_succeeded",
    "invoice.payment_failed",
    "invoice.payment_action_required",
}


class BillingError(ProductError):
    """A sanitized billing failure that can be shown in the product workspace."""


class WebhookValidationError(BillingError):
    """An unsigned, malformed, live-mode, or expired webhook request."""


def _identifier(value: object, prefix: str) -> str:
    if isinstance(value, dict):
        value = value.get("id")
    if not isinstance(value, str) or not re.fullmatch(prefix + r"[A-Za-z0-9_]+", value):
        raise BillingError("Stripe returned an invalid billing identifier.")
    return value


def _stripe_url(value: object, hostname: str) -> str:
    if not isinstance(value, str):
        raise BillingError("Stripe did not return a billing page.")
    try:
        parsed = urlsplit(value)
        valid_port = parsed.port in {None, 443}
    except ValueError:
        raise BillingError("Stripe returned an unexpected billing page address.") from None
    if (
        parsed.scheme != "https"
        or parsed.hostname != hostname
        or parsed.username is not None
        or parsed.password is not None
        or not valid_port
    ):
        raise BillingError("Stripe returned an unexpected billing page address.")
    return value


def _integer(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BillingError("Stripe returned an invalid subscription period.")
    return value


class BillingService:
    """Access Stripe using configured test keys and tenant-scoped billing identities."""

    def __init__(self, settings: Settings, store: ProductStore) -> None:
        self.settings = settings
        self.store = store

    @property
    def configured(self) -> bool:
        """Return whether a test API key and at least one plan price are configured."""
        secret = self.settings.stripe_secret_key
        if secret is None:
            return False
        value = secret.get_secret_value()
        return (
            len(value) > 8
            and value.startswith(("sk_test_", "rk_test_"))
            and bool(
                self.settings.stripe_business_price_id or self.settings.stripe_enterprise_price_id
            )
        )

    def _prices(self) -> dict[str, str]:
        prices = {
            plan: price
            for plan, price in {
                "business": self.settings.stripe_business_price_id,
                "enterprise": self.settings.stripe_enterprise_price_id,
            }.items()
            if price
        }
        if len(set(prices.values())) != len(prices):
            raise BillingError("Configure a distinct Stripe test Price for each paid plan.")
        return prices

    def _secret(self) -> str:
        secret = self.settings.stripe_secret_key
        if secret is None:
            raise BillingError("Configure the Stripe test secret key to use subscription billing.")
        value = secret.get_secret_value()
        if len(value) <= 8 or not value.startswith(("sk_test_", "rk_test_")):
            raise BillingError("This local integration accepts Stripe test keys only.")
        return value

    def _request(
        self,
        method: str,
        path: str,
        *,
        data: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        headers = {
            "Authorization": "Bearer " + self._secret(),
            "Stripe-Version": STRIPE_VERSION,
        }
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        try:
            response = requests.request(
                method,
                STRIPE_API + path,
                headers=headers,
                data=data,
                params=params,
                timeout=(5, 20),
                allow_redirects=False,
            )
        except requests.RequestException:
            raise BillingError("Stripe test billing is unavailable. Retry shortly.") from None
        if not 200 <= response.status_code < 300:
            raise BillingError(
                "Stripe test billing could not complete the request. Check the configured "
                "key, Price IDs, and account permissions."
            )
        try:
            result = response.json()
        except ValueError:
            raise BillingError("Stripe returned an invalid billing response.") from None
        if not isinstance(result, dict):
            raise BillingError("Stripe returned an invalid billing response.")
        if result.get("livemode") is True:
            raise BillingError("A live Stripe object was rejected by this test-mode integration.")
        return result

    def price_info(self, plan: str) -> dict[str, Any]:
        """Read the configured active monthly test price, including its display amount."""
        price_id = self._prices().get(plan)
        if price_id is None:
            raise BillingError("Configure the Stripe test Price ID for this plan.")
        price = self._request("GET", "/prices/" + _identifier(price_id, "price_"))
        recurring = price.get("recurring")
        if (
            price.get("id") != price_id
            or price.get("livemode") is not False
            or price.get("active") is not True
            or not isinstance(recurring, dict)
            or recurring.get("interval") != "month"
            or recurring.get("interval_count", 1) != 1
        ):
            raise BillingError("The plan requires an active monthly recurring Stripe test Price.")
        amount, currency = price.get("unit_amount"), price.get("currency")
        if (
            isinstance(amount, bool)
            or not isinstance(amount, int)
            or amount < 0
            or not isinstance(currency, str)
            or not re.fullmatch(r"[a-z]{3}", currency)
        ):
            raise BillingError("The plan requires a fixed Stripe test price with a valid currency.")
        displayed = f"{amount:,}" if currency in _ZERO_DECIMAL else f"{amount / 100:,.2f}"
        return {
            "unit_amount": amount,
            "currency": currency,
            "interval": "month",
            "interval_count": 1,
            "formatted_amount": currency.upper() + " " + displayed,
        }

    def _app_url(self) -> str:
        value = self.settings.product_app_url.rstrip("/")
        parsed = urlsplit(value)
        if (
            parsed.scheme != "http"
            or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise BillingError("Configure a localhost HTTP product URL for test billing returns.")
        return value

    def _customer(self, token: str) -> str:
        identity = self.store.billing_identity(token)
        if identity["customer_id"]:
            return _identifier(identity["customer_id"], "cus_")
        result = self._request(
            "POST",
            "/customers",
            data={
                "name": identity["company_name"],
                "email": identity["email"],
                "metadata[company_id]": identity["company_id"],
            },
            idempotency_key="oncoextract-customer-" + identity["company_id"],
        )
        if result.get("livemode") is not False:
            raise BillingError("Stripe did not return a test customer.")
        return self.store.bind_customer(token, _identifier(result.get("id"), "cus_"))

    def _pending_checkout(
        self, customer: str, company_id: str, plan: str
    ) -> tuple[str | None, str]:
        params: dict[str, Any] = {
            "customer": customer,
            "limit": 100,
            "created[gte]": int(time.time()) - 86400,
        }
        sessions: list[dict[str, Any]] = []
        cursors: set[str] = set()
        while True:
            page = self._request("GET", "/checkout/sessions", params=params)
            entries = page.get("data")
            if not isinstance(entries, list):
                raise BillingError("Stripe returned an invalid checkout list.")
            for session in entries:
                if not isinstance(session, dict) or session.get("livemode") is not False:
                    raise BillingError("Stripe returned an invalid test checkout.")
                if _identifier(session.get("customer"), "cus_") != customer:
                    raise BillingError("Stripe returned a checkout for another customer.")
                metadata = session.get("metadata") or {}
                if (
                    session.get("mode") == "subscription"
                    and session.get("client_reference_id") == company_id
                    and isinstance(metadata, dict)
                    and metadata.get("company_id") == company_id
                ):
                    sessions.append(session)
            if not page.get("has_more"):
                break
            if not entries:
                raise BillingError("Stripe returned an incomplete checkout page.")
            cursor = _identifier(entries[-1], "cs_test_")
            if cursor in cursors:
                raise BillingError("Stripe returned a repeated checkout page.")
            cursors.add(cursor)
            params["starting_after"] = cursor
        newest = max(sessions, key=lambda row: _integer(row.get("created")), default=None)
        last_id = _identifier(newest, "cs_test_") if newest else "first"
        reusable = None
        for session in sessions:
            if session.get("status") != "open":
                continue
            if (
                reusable is None
                and session.get("metadata", {}).get("plan") == plan
                and _integer(session.get("expires_at")) > time.time() + 10
            ):
                reusable = _stripe_url(session.get("url"), "checkout.stripe.com")
                continue
            session_id = _identifier(session.get("id"), "cs_test_")
            expired = self._request("POST", "/checkout/sessions/" + session_id + "/expire")
            if (
                expired.get("id") != session_id
                or expired.get("status") != "expired"
                or expired.get("livemode") is not False
            ):
                raise BillingError("Stripe could not close the previous test checkout.")
        return reusable, last_id

    def checkout(self, token: str, plan: str) -> str:
        """Create or reuse one owned checkout, serializing concurrent plan changes."""
        identity = self.store.billing_identity(token)
        lock_path = self.settings.assert_write_path(
            self.settings.product_state_dir
            / "billing-locks"
            / (hashlib.sha256(identity["company_id"].encode()).hexdigest() + ".lock"),
            within=self.settings.product_state_dir,
        )
        lock_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            with FileLock(str(lock_path), timeout=30, mode=0o600):
                return self._checkout_locked(token, plan)
        except Timeout:
            raise BillingError("Another checkout request is running. Retry shortly.") from None

    def _checkout_locked(self, token: str, plan: str) -> str:
        identity = self.store.billing_identity(token)
        entitlement = self.store.entitlement(token)
        if identity["subscription_id"] and entitlement.status not in {
            "canceled",
            "incomplete_expired",
        }:
            raise BillingError("Manage the existing subscription in the billing portal.")
        self.price_info(plan)
        customer = self._customer(token)
        company_id = identity["company_id"]
        self._refresh_customer(
            customer,
            event_id=f"checkout-preflight-{company_id}-{int(time.time()) // 60}",
            event_created=int(time.time()),
        )
        identity = self.store.billing_identity(token)
        entitlement = self.store.entitlement(token)
        if identity["subscription_id"] and entitlement.status not in {
            "canceled",
            "incomplete_expired",
        }:
            raise BillingError("Manage the existing subscription in the billing portal.")
        reusable, prior_session = self._pending_checkout(customer, company_id, plan)
        if reusable:
            return reusable
        result = self._request(
            "POST",
            "/checkout/sessions",
            data={
                "mode": "subscription",
                "customer": customer,
                "client_reference_id": company_id,
                "metadata[company_id]": company_id,
                "metadata[plan]": plan,
                "subscription_data[metadata][company_id]": company_id,
                "line_items[0][price]": self._prices()[plan],
                "line_items[0][quantity]": 1,
                "success_url": self._app_url() + "?checkout_session_id={CHECKOUT_SESSION_ID}",
                "cancel_url": self._app_url() + "?checkout=cancelled",
            },
            idempotency_key=f"oncoextract-checkout-{company_id}-{plan}-{prior_session}",
        )
        if result.get("livemode") is not False or result.get("mode") != "subscription":
            raise BillingError("Stripe did not return a test subscription checkout.")
        return _stripe_url(result.get("url"), "checkout.stripe.com")

    def portal(self, token: str) -> str:
        """Open the authenticated company's Stripe test customer portal."""
        identity = self.store.billing_identity(token)
        customer = identity["customer_id"]
        if not customer:
            raise BillingError("Create a Stripe test checkout before opening the billing portal.")
        result = self._request(
            "POST",
            "/billing_portal/sessions",
            data={"customer": _identifier(customer, "cus_"), "return_url": self._app_url()},
        )
        return _stripe_url(result.get("url"), "billing.stripe.com")

    def _subscription_plan(self, subscription: dict[str, Any]) -> str:
        container = subscription.get("items")
        items = container.get("data", []) if isinstance(container, dict) else []
        if not isinstance(items, list) or len(items) != 1 or not isinstance(items[0], dict):
            raise BillingError("The subscription must contain one configured product plan.")
        price_id = _identifier(items[0].get("price"), "price_")
        plan = next((name for name, price in self._prices().items() if price == price_id), None)
        if plan is None:
            raise BillingError("The subscription price does not match a configured product plan.")
        return plan

    def _retrieve_subscription(
        self, subscription_id: str, customer: str, company_id: str
    ) -> dict[str, Any]:
        subscription = self._request("GET", "/subscriptions/" + subscription_id)
        if subscription.get("id") != subscription_id or subscription.get("livemode") is not False:
            raise BillingError("Stripe returned an invalid test subscription.")
        if _identifier(subscription.get("customer"), "cus_") != customer:
            raise BillingError("The subscription belongs to another customer.")
        metadata = subscription.get("metadata") or {}
        if not isinstance(metadata, dict) or metadata.get("company_id", company_id) != company_id:
            raise BillingError("The subscription belongs to another company workspace.")
        return subscription

    def _apply_subscription(
        self,
        company_id: str,
        customer: str,
        subscription: dict[str, Any],
        state: dict[str, Any],
        *,
        event_id: str,
        event_created: int,
    ) -> bool:
        status = subscription.get("status")
        if status not in {
            "active",
            "trialing",
            "past_due",
            "unpaid",
            "canceled",
            "incomplete",
            "incomplete_expired",
            "paused",
        }:
            raise BillingError("Stripe returned an unknown subscription state.")
        subscription_id = _identifier(subscription.get("id"), "sub_")
        try:
            plan = self._subscription_plan(subscription)
        except BillingError:
            # A changed or removed Price must revoke existing access immediately.
            # Its old plan supplies quota metadata while access is blocked.
            if subscription_id != state["subscription_id"]:
                raise BillingError(
                    "The subscription price is not configured for this product."
                ) from None
            plan = state["plan"]
            if status not in {"canceled", "incomplete_expired"}:
                status = "configuration_required"
        container = subscription.get("items")
        items = container.get("data", []) if isinstance(container, dict) else []
        item = items[0] if isinstance(items, list) and items and isinstance(items[0], dict) else {}
        period_start = subscription.get("current_period_start", item.get("current_period_start"))
        period_end = subscription.get("current_period_end", item.get("current_period_end"))
        if status in {"canceled", "incomplete_expired", "configuration_required"}:
            period_start = period_start if isinstance(period_start, int) else state["period_start"]
            period_end = period_end if isinstance(period_end, int) else state["period_end"]
        period_start, period_end = _integer(period_start), _integer(period_end)
        if period_start <= 0 or period_end <= period_start:
            raise BillingError("Stripe returned an invalid subscription period.")
        return self.store.apply_subscription(
            company_id,
            customer_id=customer,
            subscription_id=subscription_id,
            plan=plan,
            status=status,
            period_start=period_start,
            period_end=period_end,
            cancel_at_period_end=subscription.get("cancel_at_period_end") is True,
            event_id=event_id,
            event_created=event_created,
        )

    def _refresh_customer(self, customer: str, *, event_id: str, event_created: int) -> bool:
        company_id = self.store.company_id_for_customer(customer)
        if company_id is None:
            return False
        state = self.store.billing_state_for_company(company_id)
        subscriptions: list[dict[str, Any]] = []
        params: dict[str, Any] = {"customer": customer, "status": "all", "limit": 100}
        page_cursors: set[str] = set()
        while True:
            page = self._request("GET", "/subscriptions", params=params)
            entries = page.get("data")
            if not isinstance(entries, list):
                raise BillingError("Stripe returned an invalid subscription list.")
            for entry in entries:
                if not isinstance(entry, dict) or entry.get("livemode") is not False:
                    raise BillingError("Stripe returned an invalid test subscription.")
                if _identifier(entry.get("customer"), "cus_") != customer:
                    raise BillingError("Stripe returned a subscription for another customer.")
                try:
                    self._subscription_plan(entry)
                except BillingError:
                    continue
                subscriptions.append(entry)
            if not page.get("has_more"):
                break
            if not entries:
                raise BillingError("Stripe returned an incomplete subscription page.")
            cursor = _identifier(entries[-1], "sub_")
            if cursor in page_cursors:
                raise BillingError("Stripe returned a repeated subscription page.")
            page_cursors.add(cursor)
            params["starting_after"] = cursor

        bound = None
        if state["subscription_id"]:
            bound = self._retrieve_subscription(state["subscription_id"], customer, company_id)
            if bound.get("status") not in {"canceled", "incomplete_expired"}:
                return self._apply_subscription(
                    company_id,
                    customer,
                    bound,
                    state,
                    event_id=event_id,
                    event_created=event_created,
                )
        candidates = [
            entry for entry in subscriptions if entry.get("id") != state["subscription_id"]
        ]
        current = [
            entry
            for entry in candidates
            if entry.get("status") not in {"canceled", "incomplete_expired"}
        ]
        if bound is not None:
            current = [
                entry
                for entry in current
                if _integer(entry.get("created")) >= _integer(bound.get("created"))
            ]
            if not current:
                return self._apply_subscription(
                    company_id,
                    customer,
                    bound,
                    state,
                    event_id=event_id,
                    event_created=event_created,
                )
            # End the old bound entitlement before activating a genuine resubscription.
            self._apply_subscription(
                company_id,
                customer,
                bound,
                state,
                event_id=event_id + "-prior-ended",
                event_created=event_created,
            )
            state = self.store.billing_state_for_company(company_id)
            if state["status"] not in {"canceled", "incomplete_expired"}:
                return False
        elif not candidates:
            return False
        latest = max(current or candidates, key=lambda row: _integer(row.get("created")))
        subscription = self._retrieve_subscription(
            _identifier(latest.get("id"), "sub_"), customer, company_id
        )
        return self._apply_subscription(
            company_id,
            customer,
            subscription,
            state,
            event_id=event_id,
            event_created=event_created,
        )

    def sync_checkout(self, token: str, session_id: str) -> None:
        """Verify a completed owned checkout and refresh entitlement from Stripe."""
        identity = self.store.billing_identity(token)
        session = self._request("GET", "/checkout/sessions/" + _identifier(session_id, "cs_test_"))
        if (
            session.get("livemode") is not False
            or session.get("mode") != "subscription"
            or session.get("status") != "complete"
            or session.get("payment_status") not in {"paid", "no_payment_required"}
        ):
            raise BillingError("The Stripe test subscription checkout is not complete.")
        if (
            session.get("client_reference_id") != identity["company_id"]
            or _identifier(session.get("customer"), "cus_") != identity["customer_id"]
        ):
            raise BillingError("This checkout belongs to another company workspace.")
        _identifier(session.get("subscription"), "sub_")
        self._refresh_customer(
            identity["customer_id"],
            event_id=f"checkout-sync-{session_id}-{int(time.time()) // 60}",
            event_created=int(time.time()),
        )
        if not self.store.billing_identity(token)["subscription_id"]:
            raise BillingError(
                "Stripe is still confirming the test subscription. Retry the billing refresh."
            )

    def process_webhook(self, raw: bytes, signature: str) -> bool:
        """Verify the raw signed event and reconcile current Stripe test subscription state."""
        secret = self.settings.stripe_webhook_secret
        if (
            secret is None
            or not secret.get_secret_value().startswith("whsec_")
            or len(secret.get_secret_value()) <= 6
        ):
            raise BillingError("Configure the Stripe webhook signing secret.")
        if not isinstance(raw, bytes) or not isinstance(signature, str):
            raise WebhookValidationError("The Stripe webhook request is invalid.")
        if len(raw) > MAX_WEBHOOK_BYTES:
            raise WebhookValidationError("The webhook payload exceeds the supported size.")
        fields: dict[str, list[str]] = {}
        for part in signature.split(","):
            key, separator, value = part.partition("=")
            if separator:
                fields.setdefault(key.strip(), []).append(value.strip())
        timestamps = fields.get("t", [])
        if len(timestamps) != 1 or not re.fullmatch(r"[0-9]{1,12}", timestamps[0]):
            raise WebhookValidationError("The Stripe webhook signature is invalid.")
        timestamp = int(timestamps[0])
        if abs(time.time() - timestamp) > 300:
            raise WebhookValidationError("The Stripe webhook signature has expired.")
        expected = hmac.new(
            secret.get_secret_value().encode(), str(timestamp).encode() + b"." + raw, hashlib.sha256
        ).hexdigest()
        signatures = [
            value.lower()
            for value in fields.get("v1", [])
            if re.fullmatch(r"[a-fA-F0-9]{64}", value)
        ]
        if not any(hmac.compare_digest(expected, value) for value in signatures):
            raise WebhookValidationError("The Stripe webhook signature is invalid.")
        try:
            event = json.loads(raw)
        except (ValueError, UnicodeError, RecursionError):
            raise WebhookValidationError("The webhook payload is not valid JSON.") from None
        if not isinstance(event, dict) or event.get("livemode") is not False:
            raise WebhookValidationError("The webhook must contain a Stripe test event.")
        try:
            event_id = _identifier(event.get("id"), "evt_")
            created = _integer(event.get("created"))
        except BillingError:
            raise WebhookValidationError("The Stripe event identity is invalid.") from None
        if event.get("type") not in _SUBSCRIPTION_EVENTS:
            return False
        data = event.get("data")
        obj = data.get("object") if isinstance(data, dict) else None
        if not isinstance(obj, dict) or obj.get("livemode") is not False:
            raise WebhookValidationError("The webhook has an invalid test billing object.")
        try:
            customer = _identifier(obj.get("customer"), "cus_")
        except BillingError:
            raise WebhookValidationError("The webhook customer is invalid.") from None
        return self._refresh_customer(customer, event_id=event_id, event_created=created)
