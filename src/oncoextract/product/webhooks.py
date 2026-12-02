"""Local HTTP receiver for signed Stripe test-mode subscription webhooks."""

from __future__ import annotations

import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from oncoextract.config import get_settings
from oncoextract.logging_config import configure_logging
from oncoextract.product.accounts import ProductError, ProductStore
from oncoextract.product.billing import (
    MAX_WEBHOOK_BYTES,
    BillingService,
    WebhookValidationError,
)

logger = logging.getLogger(__name__)


def create_webhook_server(service: BillingService, *, port: int = 8502) -> ThreadingHTTPServer:
    """Bind a test webhook receiver to loopback, supporting port zero in tests."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _format: str, *args: Any) -> None:
            # Billing request bodies, signatures, and object IDs stay out of access logs.
            return

        def _reply(self, status: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._reply(200, {"status": "ok", "billing_mode": "stripe_test"})
            else:
                self._reply(404, {"error": "Endpoint not found."})

        def do_POST(self) -> None:
            if self.path != "/stripe/webhook":
                self._reply(404, {"error": "Endpoint not found."})
                return
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                self._reply(400, {"error": "A valid Content-Length is required."})
                return
            if length <= 0 or length > MAX_WEBHOOK_BYTES:
                self._reply(413, {"error": "The webhook payload size is unsupported."})
                return
            self.connection.settimeout(10)
            try:
                raw = self.rfile.read(length)
                if len(raw) != length:
                    self._reply(400, {"error": "The webhook payload is incomplete."})
                    return
                applied = service.process_webhook(raw, self.headers.get("Stripe-Signature", ""))
            except WebhookValidationError:
                self._reply(400, {"error": "The Stripe test webhook could not be verified."})
                return
            except ProductError:
                logger.warning("stripe_test_webhook_unavailable")
                self._reply(503, {"error": "Stripe test reconciliation is unavailable. Retry."})
                return
            except (OSError, TimeoutError):
                logger.warning("stripe_test_webhook_read_failed")
                self.close_connection = True
                return
            logger.info("stripe_test_webhook_processed", extra={"applied": applied})
            self._reply(200, {"received": True, "applied": applied})

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    return server


def main() -> None:
    """Run the configured localhost Stripe receiver until interrupted."""
    configure_logging()
    settings = get_settings()
    database = settings.assert_write_path(
        settings.product_db_path, within=settings.product_state_dir
    )
    store = ProductStore(
        database,
        plan_limits={
            "trial": settings.product_trial_runs,
            "business": settings.product_business_runs,
            "enterprise": settings.product_enterprise_runs,
        },
        session_hours=settings.product_session_hours,
        trial_days=settings.product_trial_days,
    )
    service = BillingService(settings, store)
    with create_webhook_server(service, port=settings.product_webhook_port) as server:
        logger.info("stripe_test_webhook_started", extra={"port": settings.product_webhook_port})
        try:
            server.serve_forever(poll_interval=0.5)
        except KeyboardInterrupt:
            logger.info("stripe_test_webhook_stopped")


if __name__ == "__main__":
    main()
