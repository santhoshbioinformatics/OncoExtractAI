"""Exercise the localhost Stripe receiver with synthetic requests and billing responses."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import socket
from http.client import HTTPConnection, RemoteDisconnected
from threading import Thread
from unittest.mock import MagicMock

import pytest

from oncoextract.config import Settings
from oncoextract.product.accounts import ProductError
from oncoextract.product.billing import MAX_WEBHOOK_BYTES, BillingService, WebhookValidationError
from oncoextract.product.webhooks import create_webhook_server, main


def signature_for(payload: bytes) -> str:
    signed = b"1700000000." + payload
    value = hmac.new(b"whsec_synthetic_receiver_fixture", signed, hashlib.sha256).hexdigest()
    return "t=1700000000,v1=" + value


@pytest.fixture
def receiver():
    service = MagicMock(spec=BillingService)
    service.process_webhook.return_value = True
    server = create_webhook_server(service, port=0)
    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        assert server.server_address[0] == "127.0.0.1"
        yield service, server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
        assert not thread.is_alive()


def exchange(
    receiver,
    *,
    method="POST",
    path="/stripe/webhook",
    body=b'{"id":"evt_synthetic","livemode":false}',
    length="auto",
    signature=None,
    finish_body=False,
):
    """Send explicit framing so admission failures can be tested over HTTP."""
    _, port = receiver
    client = HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        client.putrequest(method, path)
        client.putheader("Content-Type", "application/json")
        if length == "auto":
            client.putheader("Content-Length", str(len(body)))
        elif length is not None:
            client.putheader("Content-Length", length)
        if signature is not None:
            client.putheader("Stripe-Signature", signature)
        client.endheaders()
        if body:
            client.send(body)
        if finish_body:
            client.sock.shutdown(socket.SHUT_WR)
        response = client.getresponse()
        raw = response.read()
        return response.status, dict(response.getheaders()), json.loads(raw)
    finally:
        client.close()


def test_health_is_loopback_only_and_returns_no_billing_identifiers(receiver):
    service, _ = receiver
    status, headers, payload = exchange(receiver, method="GET", path="/health", body=b"")
    assert status == 200
    assert payload == {"status": "ok", "billing_mode": "stripe_test"}
    assert headers["Content-Type"] == "application/json"
    assert headers["Cache-Control"] == "no-store"
    service.process_webhook.assert_not_called()


@pytest.mark.parametrize("method", ["GET", "POST"])
def test_unknown_paths_are_rejected_without_calling_billing(receiver, method):
    service, _ = receiver
    status, _, payload = exchange(receiver, method=method, path="/unknown", body=b"")
    assert status == 404 and payload == {"error": "Endpoint not found."}
    service.process_webhook.assert_not_called()


@pytest.mark.parametrize("applied", [True, False])
def test_signed_event_body_and_header_reach_billing_unchanged(receiver, applied):
    service, _ = receiver
    service.process_webhook.return_value = applied
    body = '{\n "id": "evt_synthetic", "note": "synthetic café"\n}'.encode()
    signature = signature_for(body)
    status, headers, payload = exchange(receiver, body=body, signature=signature)
    assert status == 200 and payload == {"received": True, "applied": applied}
    encoded_response = json.dumps(payload).encode()
    assert headers["Content-Length"] == str(len(encoded_response))
    assert headers["Cache-Control"] == "no-store"
    service.process_webhook.assert_called_once_with(body, signature)


@pytest.mark.parametrize("length", [None, "not-a-number"])
def test_missing_or_malformed_content_length_is_rejected(receiver, length):
    service, _ = receiver
    status, _, payload = exchange(receiver, body=b"", length=length)
    assert status == 400 and payload == {"error": "A valid Content-Length is required."}
    service.process_webhook.assert_not_called()


@pytest.mark.parametrize("length", ["0", "-1", str(MAX_WEBHOOK_BYTES + 1)])
def test_unsupported_lengths_are_rejected_before_reading_a_body(receiver, length):
    service, _ = receiver
    status, _, payload = exchange(receiver, body=b"", length=length)
    assert status == 413 and payload == {"error": "The webhook payload size is unsupported."}
    service.process_webhook.assert_not_called()


def test_truncated_payload_cannot_reach_billing(receiver):
    service, _ = receiver
    status, _, payload = exchange(receiver, body=b"{}", length="20", finish_body=True)
    assert status == 400 and payload == {"error": "The webhook payload is incomplete."}
    service.process_webhook.assert_not_called()


@pytest.mark.parametrize("body, signature", [(b"{invalid", "synthetic-header"), (b"{}", None)])
def test_malformed_events_and_missing_signatures_return_sanitized_errors(
    receiver, caplog, body, signature
):
    service, _ = receiver
    service.process_webhook.side_effect = WebhookValidationError("synthetic private diagnostics")
    status, _, payload = exchange(receiver, body=body, signature=signature)
    assert status == 400
    assert payload == {"error": "The Stripe test webhook could not be verified."}
    service.process_webhook.assert_called_once_with(body, signature or "")
    assert "synthetic private diagnostics" not in caplog.text


def test_provider_or_store_failure_returns_retryable_sanitized_response(receiver, caplog):
    service, _ = receiver
    service.process_webhook.side_effect = ProductError("synthetic private provider response")
    with caplog.at_level(logging.WARNING, logger="oncoextract.product.webhooks"):
        status, _, payload = exchange(receiver, signature="synthetic-header")
    assert status == 503
    assert payload == {"error": "Stripe test reconciliation is unavailable. Retry."}
    assert "stripe_test_webhook_unavailable" in caplog.text
    assert "synthetic private provider response" not in caplog.text


@pytest.mark.parametrize("failure", [OSError, TimeoutError])
def test_io_failures_close_the_connection_without_exposing_diagnostics(receiver, caplog, failure):
    service, _ = receiver
    service.process_webhook.side_effect = failure("synthetic private I/O diagnostics")
    with caplog.at_level(logging.WARNING, logger="oncoextract.product.webhooks"):
        with pytest.raises(RemoteDisconnected):
            exchange(receiver, signature="synthetic-header")
    assert "stripe_test_webhook_read_failed" in caplog.text
    assert "synthetic private I/O diagnostics" not in caplog.text


def test_receiver_main_uses_configured_private_store_and_stops_cleanly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings = Settings(work_root=tmp_path, product_webhook_port=9512)
    monkeypatch.setattr("oncoextract.product.webhooks.get_settings", lambda: settings)
    configure = MagicMock()
    monkeypatch.setattr("oncoextract.product.webhooks.configure_logging", configure)
    server = MagicMock()
    server.__enter__.return_value = server
    server.serve_forever.side_effect = KeyboardInterrupt
    factory = MagicMock(return_value=server)
    monkeypatch.setattr("oncoextract.product.webhooks.create_webhook_server", factory)
    main()
    configure.assert_called_once_with()
    service = factory.call_args.args[0]
    assert isinstance(service, BillingService)
    assert service.store.db_path == settings.product_db_path
    assert settings.product_db_path.is_file()
    assert factory.call_args.kwargs == {"port": 9512}
    server.serve_forever.assert_called_once_with(poll_interval=0.5)
    server.__exit__.assert_called_once()
