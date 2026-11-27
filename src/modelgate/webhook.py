"""Retraining webhook: tell your training pipeline when a model needs attention.

When live accuracy drops or inputs drift, the monitor POSTs a small JSON document to
MODELGATE_RETRAIN_WEBHOOK_URL. What the receiver does is up to you: start a training job,
open a ticket, trigger a CI workflow. The usual end of that job is registering the new
model here and promoting it to shadow or canary, which closes the loop.

Each request carries X-Modelgate-Signature: sha256=<HMAC of the body> when a secret is set,
so the receiver can check the call came from this server.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import time
from typing import Any

import httpx

log = logging.getLogger(__name__)


def sign_body(secret: str, body: bytes) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def deliver(
    url: str, secret: str | None, payload: dict[str, Any], attempts: int = 3, timeout_s: float = 5.0
) -> tuple[bool, str]:
    """POST the payload, retrying on network errors and 5xx. Returns (delivered, detail)."""
    body = json.dumps(payload, sort_keys=True, default=str).encode()
    headers = {"Content-Type": "application/json", "User-Agent": "modelgate-webhook"}
    if secret:
        headers["X-Modelgate-Signature"] = sign_body(secret, body)
    detail = "not attempted"
    for attempt in range(attempts):
        try:
            response = httpx.post(
                url, content=body, headers=headers, timeout=timeout_s, follow_redirects=False
            )
            detail = f"HTTP {response.status_code}"
            if response.status_code < 300:
                return True, detail
            if response.status_code < 500:  # the receiver rejected it, retrying will not help
                return False, detail
        except httpx.HTTPError as exc:
            detail = type(exc).__name__
        if attempt < attempts - 1:
            time.sleep(0.5 * (2**attempt))
    log.warning("retraining webhook to %s failed: %s", url, detail)
    return False, detail
