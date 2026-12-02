"""Account, tenant, billing, and quota regressions using disposable metadata."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest

from oncoextract.product import accounts
from oncoextract.product.accounts import ProductError, ProductStore

FIXTURE_PASSWORD = "fixture password for local tests"  # pragma: allowlist secret


@pytest.fixture
def store(tmp_path: Path) -> ProductStore:
    return ProductStore(tmp_path / "private" / "accounts.sqlite3")


def signup(store: ProductStore, number: int = 1) -> str:
    return store.signup(
        f"Fixture company {number}", f"owner{number}@example.test", FIXTURE_PASSWORD
    )


def subscribe(store: ProductStore, token: str, **overrides) -> dict:
    identity = store.billing_identity(token)
    customer = store.bind_customer(token, "cus_fixture_" + identity["company_id"].replace("-", ""))
    now = accounts._now()
    options = {
        "customer_id": customer,
        "subscription_id": "sub_fixture_" + identity["company_id"].replace("-", ""),
        "plan": "business",
        "status": "active",
        "period_start": now - 10,
        "period_end": now + 30 * 86400,
        "cancel_at_period_end": False,
        "event_id": "evt_initial_" + identity["company_id"],
        "event_created": now,
        **overrides,
    }
    store.apply_subscription(identity["company_id"], **options)
    return options


def test_signup_login_sessions_and_secret_storage(store: ProductStore) -> None:
    token = signup(store)
    account = store.account(token)
    assert account.company_name == "Fixture company 1"
    assert account.email == "owner1@example.test"
    assert store.account(store.login(" OWNER1@EXAMPLE.TEST ", FIXTURE_PASSWORD)) == account
    with sqlite3.connect(store.db_path) as db:
        row = db.execute("SELECT password_salt,password_hash FROM users").fetchone()
        assert len(row[0]) == 32 and len(row[1]) == 64
        assert FIXTURE_PASSWORD.encode() not in row
        assert db.execute("SELECT token_hash FROM sessions").fetchone()[0] != token
    assert store.db_path.stat().st_mode & 0o077 == 0
    store.logout(token)
    with pytest.raises(ProductError, match="expired"):
        store.account(token)


def test_duplicate_signup_rolls_back_company_creation(store: ProductStore) -> None:
    signup(store)
    with pytest.raises(ProductError, match="already"):
        signup(store)
    with sqlite3.connect(store.db_path) as db:
        assert db.execute("SELECT COUNT(*) FROM companies").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 1


def test_password_and_session_expiration(store: ProductStore) -> None:
    with pytest.raises(ProductError, match="password"):
        store.signup("Fixture", "fixture@example.test", "short")
    token = signup(store)
    with patch.object(accounts, "_now", return_value=accounts._now() + 8 * 3600 + 1):
        with pytest.raises(ProductError, match="expired"):
            store.account(token)


def test_login_failure_window_is_persisted_and_recovers(store: ProductStore) -> None:
    signup(store)
    now = accounts._now()
    for _ in range(5):
        with pytest.raises(ProductError, match="incorrect"):
            store.login("owner1@example.test", "incorrect fixture password")
    restored = ProductStore(store.db_path)
    with pytest.raises(ProductError, match="Too many"):
        restored.login("owner1@example.test", FIXTURE_PASSWORD)
    with patch.object(accounts, "_now", return_value=now + 901):
        assert restored.account(restored.login("owner1@example.test", FIXTURE_PASSWORD))


def test_trial_has_fixed_allowance_and_expiration(store: ProductStore) -> None:
    token = signup(store)
    entitlement = store.entitlement(token)
    assert (entitlement.plan, entitlement.status, entitlement.limit, entitlement.used) == (
        "trial",
        "trialing",
        10,
        0,
    )
    with patch.object(accounts, "_now", return_value=entitlement.period_end):
        # A fresh sign-in is required after the original session expires.
        fresh = store.login("owner1@example.test", FIXTURE_PASSWORD)
        assert not store.entitlement(fresh).can_extract
        with pytest.raises(ProductError, match="ended"):
            store.reserve_extraction(fresh, "ml", "expired-operation")


def test_quota_failure_refund_and_duplicate_finish(store: ProductStore) -> None:
    token = signup(store)
    store.reserve_extraction(token, "ml", "fixture-operation")
    assert store.entitlement(token).used == 1
    with pytest.raises(ProductError, match="already"):
        store.reserve_extraction(token, "ml", "fixture-operation")
    store.finish_extraction(token, "fixture-operation", success=False)
    store.finish_extraction(token, "fixture-operation", success=False)
    assert store.entitlement(token).used == 0
    with pytest.raises(ProductError, match="finished"):
        store.finish_extraction(token, "fixture-operation", success=True)
    with pytest.raises(ProductError, match="already"):
        store.reserve_extraction(token, "ml", "fixture-operation")
    store.reserve_extraction(token, "svm", "second-operation")
    store.finish_extraction(token, "second-operation", success=True)
    store.finish_extraction(token, "second-operation", success=True)
    assert store.entitlement(token).used == 1


def test_simultaneous_reservations_cannot_exceed_quota(tmp_path: Path) -> None:
    store = ProductStore(
        tmp_path / "quota.sqlite3", plan_limits={"trial": 2, "business": 5, "enterprise": 9}
    )
    token = signup(store)

    def reserve(number: int) -> bool:
        try:
            store.reserve_extraction(token, "ml", f"concurrent-{number:02d}")
        except ProductError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(reserve, range(8)))
    assert sum(results) == 2
    assert store.entitlement(token).used == 2
    assert not store.entitlement(token).can_extract
    assert len(store.job_history(token)) == 2


def test_usage_and_billing_are_tenant_scoped(store: ProductStore) -> None:
    first, second = signup(store), signup(store, 2)
    store.reserve_extraction(first, "xgboost", "first-company-run")
    with pytest.raises(ProductError, match="unavailable"):
        store.finish_extraction(second, "first-company-run", success=False)
    assert store.entitlement(first).used == 1
    assert store.entitlement(second).used == 0
    assert store.job_history(second) == []
    customer = store.bind_customer(first, "cus_first")
    assert store.company_id_for_customer(customer) == store.account(first).company_id
    with pytest.raises(ProductError, match="another"):
        store.bind_customer(second, customer)
    assert store.billing_identity(second)["customer_id"] is None


def test_stale_reservation_releases_credit_and_cannot_complete(store: ProductStore) -> None:
    token = signup(store)
    store.reserve_extraction(token, "ml", "stale-operation")
    with patch.object(accounts, "_now", return_value=accounts._now() + 901):
        assert store.entitlement(token).used == 0
        with pytest.raises(ProductError, match="expired"):
            store.finish_extraction(token, "stale-operation", success=True)
    assert store.job_history(token)[0]["status"] == "failed"


def test_subscription_replays_old_events_and_customer_mismatch(store: ProductStore) -> None:
    token = signup(store)
    options = subscribe(store, token)
    company = store.account(token).company_id
    assert store.entitlement(token).limit == 250
    assert not store.apply_subscription(company, **options)
    older = {
        **options,
        "event_id": "evt_old",
        "event_created": options["event_created"] - 1,
        "status": "canceled",
    }
    assert not store.apply_subscription(company, **older)
    assert store.entitlement(token).status == "active"
    with pytest.raises(ProductError, match="belong"):
        store.apply_subscription(
            company, **{**options, "event_id": "evt_wrong_customer", "customer_id": "cus_wrong"}
        )
    assert store.entitlement(token).status == "active"


@pytest.mark.parametrize("status", ["past_due", "unpaid", "canceled", "incomplete", "paused"])
def test_inactive_subscription_blocks_extraction(store: ProductStore, status: str) -> None:
    token = signup(store)
    subscribe(store, token, status=status)
    assert not store.entitlement(token).can_extract
    with pytest.raises(ProductError, match="inactive"):
        store.reserve_extraction(token, "ml", "inactive-operation")


def test_period_renewal_updates_allowance_without_reusing_old_usage(store: ProductStore) -> None:
    token = signup(store)
    options = subscribe(store, token)
    store.reserve_extraction(token, "ml", "old-period-operation")
    store.finish_extraction(token, "old-period-operation", success=True)
    assert store.entitlement(token).used == 1
    now = accounts._now()
    renewed = {
        **options,
        "event_id": "evt_renewed",
        "event_created": now + 1,
        "period_start": now,
        "period_end": now + 60 * 86400,
        "cancel_at_period_end": True,
    }
    assert store.apply_subscription(store.account(token).company_id, **renewed)
    entitlement = store.entitlement(token)
    assert entitlement.used == 0 and entitlement.cancel_at_period_end
    assert entitlement.can_extract


def test_customer_binding_is_first_writer_and_history_has_no_report_fields(
    store: ProductStore,
) -> None:
    token = signup(store)
    assert store.bind_customer(token, "cus_first") == "cus_first"
    assert store.bind_customer(token, "cus_second") == "cus_first"
    store.reserve_extraction(token, "ml", "metadata-only-operation")
    assert set(store.job_history(token)[0]) == {
        "operation_id",
        "method",
        "status",
        "created_at",
        "completed_at",
    }


def test_database_symlinks_are_rejected(tmp_path: Path) -> None:
    target = tmp_path / "target.sqlite3"
    target.touch()
    link = tmp_path / "link.sqlite3"
    link.symlink_to(target)
    with pytest.raises(ProductError, match="regular"):
        ProductStore(link)


def test_different_subscription_cannot_replace_active_access(store: ProductStore) -> None:
    token = signup(store)
    options = subscribe(store, token)
    company = store.account(token).company_id
    with pytest.raises(ProductError, match="existing active subscription"):
        store.apply_subscription(
            company, **{**options, "subscription_id": "sub_other", "event_id": "evt_other"}
        )
    assert store.billing_identity(token)["subscription_id"] == options["subscription_id"]
    with sqlite3.connect(store.db_path) as db:
        assert not db.execute(
            "SELECT 1 FROM subscription_events WHERE event_id='evt_other'"
        ).fetchone()


def test_billing_period_rejects_boolean_timestamps(store: ProductStore) -> None:
    token = signup(store)
    options = subscribe(store, token)
    with pytest.raises(ProductError, match="snapshot"):
        store.apply_subscription(
            store.account(token).company_id,
            **{**options, "event_id": "evt_bool", "period_start": True},
        )


def test_configuration_required_blocks_billing_access(store: ProductStore) -> None:
    token = signup(store)
    options = subscribe(store, token)
    company = store.account(token).company_id
    update = {
        **options,
        "status": "configuration_required",
        "event_id": "evt_unknown_price",
        "event_created": options["event_created"] + 1,
    }
    assert store.apply_subscription(company, **update)
    assert not store.entitlement(token).can_extract
    state = store.billing_state_for_company(company)
    assert state["status"] == "configuration_required"
    assert state["plan"] == "business" and state["subscription_id"] == options["subscription_id"]
    with pytest.raises(ProductError, match="unavailable"):
        store.billing_state_for_company("missing-company")
