"""Private company accounts and transactional subscription usage metadata."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_PLAN_LIMITS = {"trial": 10, "business": 250, "enterprise": 2000}
_RESERVATION_SECONDS = 15 * 60
_LOGIN_WINDOW_SECONDS = 15 * 60
_LOGIN_ATTEMPTS = 5
_ALLOWED_METHODS = {"ml", "svm", "xgboost"}
_ACTIVE_SUBSCRIPTIONS = {"active", "trialing"}
_SUBSCRIPTION_STATUSES = {
    "active",
    "trialing",
    "past_due",
    "unpaid",
    "canceled",
    "incomplete",
    "incomplete_expired",
    "paused",
    "configuration_required",
}


class ProductError(ValueError):
    """A safe account, access, or usage message suitable for the product UI."""


@dataclass(frozen=True)
class Account:
    """The authenticated user and their company workspace."""

    user_id: str
    company_id: str
    company_name: str
    email: str


@dataclass(frozen=True)
class Entitlement:
    """Current subscription access and extraction-run balance."""

    plan: str
    status: str
    limit: int
    used: int
    period_start: int
    period_end: int
    can_extract: bool
    reason: str | None
    stripe_customer_id: str | None
    stripe_subscription_id: str | None
    cancel_at_period_end: bool


def _now() -> int:
    return int(time.time())


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _password_hash(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=64)


def _email(value: str) -> str:
    normalized = value.strip().casefold()
    if len(normalized) > 254 or not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", normalized):
        raise ProductError("Enter a valid work email address.")
    return normalized


def _operation_id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]{8,128}", value):
        raise ProductError("The extraction request identifier is invalid.")
    return value


class ProductStore:
    """Authenticate company owners and reserve extraction usage atomically.

    The database contains account, subscription, and usage metadata. Report
    text, evidence, filenames, and source report identifiers belong in session
    memory and are never accepted by this service.
    """

    def __init__(
        self,
        db_path: Path,
        *,
        plan_limits: dict[str, int] | None = None,
        session_hours: int = 8,
        trial_days: int = 14,
    ) -> None:
        self.db_path = Path(db_path).expanduser().absolute()
        if self.db_path.is_symlink():
            raise ProductError("The account database must be a regular local file.")
        self.plan_limits = dict(DEFAULT_PLAN_LIMITS if plan_limits is None else plan_limits)
        if set(self.plan_limits) != set(DEFAULT_PLAN_LIMITS) or any(
            isinstance(limit, bool) or not isinstance(limit, int) or limit < 1
            for limit in self.plan_limits.values()
        ):
            raise ProductError("Configure a positive extraction limit for every plan.")
        if not 1 <= session_hours <= 168 or not 1 <= trial_days <= 90:
            raise ProductError("The account session or trial duration is invalid.")
        self.session_seconds = session_hours * 3600
        self.trial_seconds = trial_days * 86400
        try:
            self.db_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with self._connection() as connection:
                connection.execute("PRAGMA journal_mode=WAL")
                connection.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS companies (
                        company_id TEXT PRIMARY KEY, name TEXT NOT NULL,
                        created_at INTEGER NOT NULL, plan TEXT NOT NULL,
                        status TEXT NOT NULL, period_start INTEGER NOT NULL,
                        period_end INTEGER NOT NULL, customer_id TEXT UNIQUE,
                        subscription_id TEXT UNIQUE, cancel_at_period_end INTEGER NOT NULL DEFAULT 0,
                        subscription_event_created INTEGER NOT NULL DEFAULT 0
                    );
                    CREATE TABLE IF NOT EXISTS users (
                        user_id TEXT PRIMARY KEY, company_id TEXT NOT NULL REFERENCES companies,
                        email TEXT NOT NULL UNIQUE, password_salt BLOB NOT NULL,
                        password_hash BLOB NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS sessions (
                        token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users,
                        created_at INTEGER NOT NULL, expires_at INTEGER NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS login_failures (
                        email_hash TEXT PRIMARY KEY, attempts INTEGER NOT NULL,
                        window_start INTEGER NOT NULL, locked_until INTEGER NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS extraction_jobs (
                        operation_id TEXT PRIMARY KEY, company_id TEXT NOT NULL REFERENCES companies,
                        user_id TEXT NOT NULL REFERENCES users, method TEXT NOT NULL,
                        status TEXT NOT NULL, period_start INTEGER NOT NULL,
                        created_at INTEGER NOT NULL, completed_at INTEGER
                    );
                    CREATE INDEX IF NOT EXISTS usage_company_period
                        ON extraction_jobs(company_id, period_start, status);
                    CREATE TABLE IF NOT EXISTS subscription_events (
                        event_id TEXT PRIMARY KEY, company_id TEXT NOT NULL REFERENCES companies,
                        event_created INTEGER NOT NULL, applied_at INTEGER NOT NULL
                    );
                    """
                )
            self.db_path.chmod(0o600)
        except OSError:
            raise ProductError(
                "The account database is unavailable. Check its private path."
            ) from None

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        try:
            connection = sqlite3.connect(self.db_path, timeout=10, isolation_level=None)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA busy_timeout=10000")
            try:
                yield connection
            finally:
                connection.close()
        except sqlite3.Error:
            raise ProductError(
                "The account service is temporarily unavailable. Try again."
            ) from None

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
            except BaseException:
                connection.rollback()
                raise
            else:
                connection.commit()

    def _account(self, connection: sqlite3.Connection, token: str) -> Account:
        if not isinstance(token, str) or not 20 <= len(token) <= 256:
            raise ProductError("Sign in to continue.")
        row = connection.execute(
            """SELECT u.user_id, u.company_id, u.email, c.name AS company_name
               FROM sessions s JOIN users u USING(user_id)
               JOIN companies c USING(company_id)
               WHERE s.token_hash=? AND s.expires_at>?""",
            (_token_hash(token), _now()),
        ).fetchone()
        if row is None:
            raise ProductError("Your session has expired. Sign in again.")
        return Account(**dict(row))

    def _new_session(self, connection: sqlite3.Connection, user_id: str) -> str:
        token = secrets.token_urlsafe(32)
        now = _now()
        connection.execute("DELETE FROM sessions WHERE expires_at<=?", (now,))
        connection.execute(
            "INSERT INTO sessions VALUES (?, ?, ?, ?)",
            (_token_hash(token), user_id, now, now + self.session_seconds),
        )
        return token

    def signup(self, company_name: str, email: str, password: str) -> str:
        """Create a company owner and return a revocable sign-in token."""
        company_name = " ".join(company_name.split())
        if not 2 <= len(company_name) <= 150:
            raise ProductError("Enter a company name between 2 and 150 characters.")
        normalized_email = _email(email)
        if not 12 <= len(password) <= 1024:
            raise ProductError("Use a password between 12 and 1024 characters.")
        salt = secrets.token_bytes(32)
        hashed = _password_hash(password, salt)
        now = _now()
        company_id, user_id = str(uuid.uuid4()), str(uuid.uuid4())
        with self._transaction() as connection:
            if connection.execute(
                "SELECT 1 FROM users WHERE email=?", (normalized_email,)
            ).fetchone():
                raise ProductError("An account already uses that email. Sign in instead.")
            connection.execute(
                """INSERT INTO companies
                   (company_id,name,created_at,plan,status,period_start,period_end)
                   VALUES (?,?,?,'trial','trialing',?,?)""",
                (company_id, company_name, now, now, now + self.trial_seconds),
            )
            connection.execute(
                "INSERT INTO users VALUES (?,?,?,?,?)",
                (user_id, company_id, normalized_email, salt, hashed),
            )
            return self._new_session(connection, user_id)

    def login(self, email: str, password: str) -> str:
        """Authenticate an owner with a bounded, persisted failure window."""
        normalized_email = _email(email)
        if len(password) > 1024:
            raise ProductError("The email or password is incorrect.")
        email_hash = _token_hash(normalized_email)
        now = _now()
        token = None
        locked = False
        with self._transaction() as connection:
            failure = connection.execute(
                "SELECT * FROM login_failures WHERE email_hash=?", (email_hash,)
            ).fetchone()
            if failure is not None and failure["locked_until"] > now:
                locked = True
            else:
                user = connection.execute(
                    "SELECT * FROM users WHERE email=?", (normalized_email,)
                ).fetchone()
                salt = bytes(user["password_salt"]) if user is not None else b"\0" * 32
                actual = _password_hash(password, salt)
                expected = bytes(user["password_hash"]) if user is not None else b"\0" * 64
                if user is not None and hmac.compare_digest(actual, expected):
                    connection.execute(
                        "DELETE FROM login_failures WHERE email_hash=?", (email_hash,)
                    )
                    token = self._new_session(connection, user["user_id"])
                else:
                    fresh_window = (
                        failure is None or failure["window_start"] <= now - _LOGIN_WINDOW_SECONDS
                    )
                    attempts = 1 if fresh_window else failure["attempts"] + 1
                    window_start = now if fresh_window else failure["window_start"]
                    locked_until = now + _LOGIN_WINDOW_SECONDS if attempts >= _LOGIN_ATTEMPTS else 0
                    connection.execute(
                        "INSERT OR REPLACE INTO login_failures VALUES (?,?,?,?)",
                        (email_hash, attempts, window_start, locked_until),
                    )
        if locked:
            raise ProductError("Too many sign-in attempts. Try again in 15 minutes.")
        if token is None:
            raise ProductError("The email or password is incorrect.")
        return token

    def account(self, token: str) -> Account:
        """Resolve a live session to its company account."""
        with self._connection() as connection:
            return self._account(connection, token)

    def logout(self, token: str) -> None:
        """Revoke a session token without changing other signed-in sessions."""
        with self._transaction() as connection:
            connection.execute("DELETE FROM sessions WHERE token_hash=?", (_token_hash(token),))

    def _expire_jobs(self, connection: sqlite3.Connection, company_id: str) -> None:
        now = _now()
        connection.execute(
            """UPDATE extraction_jobs SET status='failed',completed_at=?
               WHERE company_id=? AND status='reserved' AND created_at<=?""",
            (now, company_id, now - _RESERVATION_SECONDS),
        )

    def _entitlement(self, connection: sqlite3.Connection, company_id: str) -> Entitlement:
        row = connection.execute(
            "SELECT * FROM companies WHERE company_id=?", (company_id,)
        ).fetchone()
        if row is None:
            raise ProductError("The company workspace is unavailable.")
        used = connection.execute(
            """SELECT COUNT(*) FROM extraction_jobs
               WHERE company_id=? AND period_start=? AND status IN ('reserved','succeeded')""",
            (company_id, row["period_start"]),
        ).fetchone()[0]
        limit = self.plan_limits[row["plan"]]
        reason = None
        if row["status"] not in _ACTIVE_SUBSCRIPTIONS:
            reason = "The subscription is inactive. Update billing to run extraction."
        elif not row["period_start"] <= _now() < row["period_end"]:
            reason = "The access period has ended. Update billing to continue."
        elif used >= limit:
            reason = "The extraction allowance for this period has been used."
        return Entitlement(
            row["plan"],
            row["status"],
            limit,
            used,
            row["period_start"],
            row["period_end"],
            reason is None,
            reason,
            row["customer_id"],
            row["subscription_id"],
            bool(row["cancel_at_period_end"]),
        )

    def entitlement(self, token: str) -> Entitlement:
        """Return quota and subscription access for the authenticated company."""
        with self._transaction() as connection:
            account = self._account(connection, token)
            self._expire_jobs(connection, account.company_id)
            return self._entitlement(connection, account.company_id)

    def reserve_extraction(self, token: str, method: str, operation_id: str) -> None:
        """Reserve one run before inference, rejecting duplicate execution requests."""
        operation_id = _operation_id(operation_id)
        if method not in _ALLOWED_METHODS:
            raise ProductError("Choose one of the three supported extraction models.")
        with self._transaction() as connection:
            account = self._account(connection, token)
            if connection.execute(
                "SELECT 1 FROM extraction_jobs WHERE operation_id=?", (operation_id,)
            ).fetchone():
                raise ProductError(
                    "This extraction request has already been started. Start a new request."
                )
            self._expire_jobs(connection, account.company_id)
            entitlement = self._entitlement(connection, account.company_id)
            if not entitlement.can_extract:
                raise ProductError(entitlement.reason or "Extraction is unavailable.")
            connection.execute(
                "INSERT INTO extraction_jobs VALUES (?,?,?,?,'reserved',?,?,NULL)",
                (
                    operation_id,
                    account.company_id,
                    account.user_id,
                    method,
                    entitlement.period_start,
                    _now(),
                ),
            )

    def finish_extraction(self, token: str, operation_id: str, success: bool) -> None:
        """Finalize a reserved run once, releasing its credit on failure."""
        operation_id = _operation_id(operation_id)
        if not isinstance(success, bool):
            raise ProductError("The extraction outcome is invalid.")
        status = "succeeded" if success else "failed"
        with self._transaction() as connection:
            account = self._account(connection, token)
            self._expire_jobs(connection, account.company_id)
            job = connection.execute(
                "SELECT status FROM extraction_jobs WHERE operation_id=? AND company_id=? AND user_id=?",
                (operation_id, account.company_id, account.user_id),
            ).fetchone()
            if job is None:
                raise ProductError("The extraction request is unavailable for this account.")
            if job["status"] == status:
                return
            if job["status"] != "reserved":
                raise ProductError("The extraction request has already finished or expired.")
            connection.execute(
                "UPDATE extraction_jobs SET status=?,completed_at=? WHERE operation_id=?",
                (status, _now(), operation_id),
            )

    def job_history(self, token: str, limit: int = 20) -> list[dict[str, Any]]:
        """Return this company's usage metadata without report content."""
        if not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ProductError("Choose a history limit between 1 and 100.")
        with self._connection() as connection:
            account = self._account(connection, token)
            rows = connection.execute(
                """SELECT operation_id,method,status,created_at,completed_at FROM extraction_jobs
                   WHERE company_id=? ORDER BY created_at DESC,operation_id DESC LIMIT ?""",
                (account.company_id, limit),
            ).fetchall()
            return [dict(row) for row in rows]

    def billing_identity(self, token: str) -> dict[str, Any]:
        """Resolve trusted billing identifiers from an authenticated owner session."""
        with self._connection() as connection:
            account = self._account(connection, token)
            row = connection.execute(
                "SELECT customer_id,subscription_id FROM companies WHERE company_id=?",
                (account.company_id,),
            ).fetchone()
            return {
                "company_id": account.company_id,
                "company_name": account.company_name,
                "email": account.email,
                **dict(row),
            }

    def bind_customer(self, token: str, customer_id: str) -> str:
        """Bind the first Stripe customer atomically and preserve a concurrent binding."""
        if not isinstance(customer_id, str) or not re.fullmatch(
            r"cus_[A-Za-z0-9_]{1,240}", customer_id
        ):
            raise ProductError("The billing customer identifier is invalid.")
        with self._transaction() as connection:
            account = self._account(connection, token)
            row = connection.execute(
                "SELECT customer_id FROM companies WHERE company_id=?", (account.company_id,)
            ).fetchone()
            if row["customer_id"]:
                return str(row["customer_id"])
            if connection.execute(
                "SELECT 1 FROM companies WHERE customer_id=?", (customer_id,)
            ).fetchone():
                raise ProductError("The billing customer is already assigned to another workspace.")
            connection.execute(
                "UPDATE companies SET customer_id=? WHERE company_id=?",
                (customer_id, account.company_id),
            )
            return customer_id

    def company_id_for_customer(self, customer_id: str) -> str | None:
        """Find the locally bound company for a verified Stripe customer event."""
        with self._connection() as connection:
            row = connection.execute(
                "SELECT company_id FROM companies WHERE customer_id=?", (customer_id,)
            ).fetchone()
            return str(row["company_id"]) if row else None

    def billing_state_for_company(self, company_id: str) -> dict[str, Any]:
        """Read trusted billing reconciliation state for a locally resolved company."""
        with self._connection() as connection:
            row = connection.execute(
                """SELECT plan,status,customer_id,subscription_id,period_start,period_end,
                   cancel_at_period_end FROM companies WHERE company_id=?""",
                (company_id,),
            ).fetchone()
            if row is None:
                raise ProductError("The company workspace is unavailable.")
            return {**dict(row), "cancel_at_period_end": bool(row["cancel_at_period_end"])}

    def apply_subscription(
        self,
        company_id: str,
        *,
        customer_id: str,
        subscription_id: str,
        plan: str,
        status: str,
        period_start: int,
        period_end: int,
        cancel_at_period_end: bool,
        event_id: str,
        event_created: int,
    ) -> bool:
        """Apply one verified billing snapshot without replay or stale-event rollback."""
        if plan not in {"business", "enterprise"} or status not in _SUBSCRIPTION_STATUSES:
            raise ProductError("The subscription plan or status is unsupported.")
        if (
            type(period_start) is not int
            or type(period_end) is not int
            or period_start < 0
            or period_end <= period_start
            or type(event_created) is not int
            or event_created < 0
            or not isinstance(cancel_at_period_end, bool)
            or not isinstance(event_id, str)
            or not 1 <= len(event_id) <= 255
            or not isinstance(subscription_id, str)
            or not re.fullmatch(r"sub_[A-Za-z0-9_]{1,240}", subscription_id)
        ):
            raise ProductError("The subscription snapshot is invalid.")
        with self._transaction() as connection:
            company = connection.execute(
                "SELECT * FROM companies WHERE company_id=?", (company_id,)
            ).fetchone()
            if company is None or company["customer_id"] != customer_id:
                raise ProductError("The subscription does not belong to this company workspace.")
            if connection.execute(
                "SELECT 1 FROM subscription_events WHERE event_id=?", (event_id,)
            ).fetchone():
                return False
            connection.execute(
                "INSERT INTO subscription_events VALUES (?,?,?,?)",
                (event_id, company_id, event_created, _now()),
            )
            if event_created < company["subscription_event_created"]:
                return False
            if (
                company["subscription_id"]
                and company["subscription_id"] != subscription_id
                and company["status"] in _ACTIVE_SUBSCRIPTIONS
                and company["period_end"] > _now()
            ):
                raise ProductError(
                    "Manage the existing active subscription from the billing portal."
                )
            other = connection.execute(
                "SELECT company_id FROM companies WHERE subscription_id=? AND company_id<>?",
                (subscription_id, company_id),
            ).fetchone()
            if other:
                raise ProductError("The subscription is already assigned to another workspace.")
            connection.execute(
                """UPDATE companies SET plan=?,status=?,period_start=?,period_end=?,
                   subscription_id=?,cancel_at_period_end=?,subscription_event_created=?
                   WHERE company_id=?""",
                (
                    plan,
                    status,
                    period_start,
                    period_end,
                    subscription_id,
                    int(cancel_at_period_end),
                    event_created,
                    company_id,
                ),
            )
            return True
