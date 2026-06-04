"""HMAC-SHA256 signature verification for Linear webhooks."""
from __future__ import annotations

import hashlib
import hmac


def verify_linear_signature(
    raw_body: bytes,
    signature_header: str,
    secret: str,
) -> bool:
    """Return True if the webhook payload matches the Linear signature.

    Linear sends ``X-Linear-Signature: <hex-digest>`` (plain HMAC-SHA256 hex,
    no prefix) computed over the raw request body using your webhook secret.
    """
    if not secret:
        return False

    expected = hmac.new(
        secret.encode("utf-8"),
        raw_body,
        hashlib.sha256,
    ).hexdigest()

    return hmac.compare_digest(expected, signature_header or "")
