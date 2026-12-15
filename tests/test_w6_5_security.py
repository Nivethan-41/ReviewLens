"""Tests for W6.5: Security, privacy, least-privilege manifest, CORS, rate limit, body limit, and log hygiene."""

from __future__ import annotations

import json
import logging
import re

from fastapi.testclient import TestClient
import pytest

from api.main import SlidingWindowRateLimiter, _sanitize_url_for_log, app
from ml.config import PROJECT_ROOT

EXTENSION_DIR = PROJECT_ROOT / "extension"


def test_w6_5_manifest_least_privilege_csp_and_no_embedded_secrets() -> None:
    """Verify manifest narrows host_permissions, sets MV3 CSP, and extension JS contains no secrets."""
    manifest = json.loads((EXTENSION_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == 3
    assert set(manifest["permissions"]) == {"activeTab", "scripting", "storage"}
    hosts = manifest["host_permissions"]
    assert "https://*/*" not in hosts
    assert "<all_urls>" not in hosts
    assert "https://*.amazon.in/*" in hosts
    assert "https://*.flipkart.com/*" in hosts
    assert "https://*.meesho.com/*" in hosts

    csp = manifest.get("content_security_policy", {}).get("extension_pages", "")
    assert "script-src 'self'" in csp
    assert "object-src 'none'" in csp

    secret_patterns = [
        re.compile(r"AKIA[0-9A-Z]{16}"),
        re.compile(r"AIza[0-9A-Za-z\-_]{35}"),
        re.compile(r"(?:api_key|secret_key|password|bearer)\s*[:=]\s*['\"][^'\"]{8,}['\"]", re.I),
    ]
    for js_file in EXTENSION_DIR.glob("*.js"):
        src = js_file.read_text(encoding="utf-8")
        for pat in secret_patterns:
            assert not pat.search(src), f"Potential secret pattern found in {js_file.name}"

    assert (PROJECT_ROOT / "docs" / "SECURITY_CHECKLIST.md").exists()


def test_w6_5_cors_hardening_and_security_headers() -> None:
    """Verify CORS rejects untrusted origins, omits allow-credentials, and sets security headers."""
    with TestClient(app) as client:
        # Allowed 32-char extension origin without credentials
        res_ok = client.get(
            "/health",
            headers={"Origin": "chrome-extension://abcdefghijklmnopqrstuvwxyzabcdef"},
        )
        assert res_ok.status_code == 200
        assert res_ok.headers.get("access-control-allow-credentials") != "true"
        assert res_ok.headers.get("x-content-type-options") == "nosniff"
        assert res_ok.headers.get("x-frame-options") == "DENY"
        assert res_ok.headers.get("cache-control") == "no-store"

        # Disallowed external website origin
        res_bad_origin = client.get("/health", headers={"Origin": "https://evil.example"})
        assert res_bad_origin.headers.get("access-control-allow-origin") is None

        # Malformed extension origin rejected by strict regex
        res_bad_ext = client.get("/health", headers={"Origin": "chrome-extension://short/path"})
        assert res_bad_ext.headers.get("access-control-allow-origin") is None


def test_w6_5_negative_schema_bounds_body_limit_rate_limit_and_log_sanitization(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify negative input bounds (422), oversized body rejection (413), rate limiting (429), and log hygiene."""
    assert _sanitize_url_for_log("https://user:pass@www.amazon.in/dp/B01?token=secret#top") == "https://www.amazon.in/dp/B01"
    assert _sanitize_url_for_log("javascript:alert(1)") is None

    with TestClient(app) as client:
        # 1. Oversized optional fields rejected cleanly (422)
        assert client.post(
            "/analyze",
            json={"reviews": [{"id": "x" * 129, "text": "Valid review body."}]},
        ).status_code == 422
        assert client.post(
            "/analyze",
            json={"page_url": "https://www.amazon.in/" + "a" * 2040, "reviews": [{"text": "Valid review."}]},
        ).status_code == 422
        assert client.post(
            "/analyze",
            json={"seller_info": {"k": "v" * 600}, "reviews": [{"text": "Valid review."}]},
        ).status_code == 422
        assert client.post(
            "/analyze",
            json={"seller_info": {f"k{i}": i for i in range(25)}, "reviews": [{"text": "Valid review."}]},
        ).status_code == 422

        # 2. Oversized HTTP payload rejected with 413
        huge_payload = b'{"reviews":[{"text":"' + (b"a" * 1_600_000) + b'"}]}'
        res_413 = client.post(
            "/analyze",
            content=huge_payload,
            headers={"Content-Type": "application/json"},
        )
        assert res_413.status_code == 413

        # 3. Log sanitization: query token & review body never appear in api.main logs
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="api.main"):
            res_ok = client.post(
                "/analyze",
                json={
                    "page_url": "https://www.amazon.in/dp/B09SAFE?secret_token=xyz123",
                    "reviews": [{"id": "s1", "text": "PRIVATE_REVIEW_BODY_TOKEN_999 solid product."}],
                },
            )
        assert res_ok.status_code == 200
        joined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
        assert "xyz123" not in joined_logs
        assert "PRIVATE_REVIEW_BODY_TOKEN_999" not in joined_logs

        # 4. Per-client sliding-window rate limiter enforces 429 + Retry-After
        orig_limiter = getattr(app.state, "rate_limiter", None)
        app.state.rate_limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60)
        try:
            body = {"reviews": [{"id": "r1", "text": "Decent product quality."}]}
            assert client.post("/analyze", json=body).status_code == 200
            assert client.post("/analyze", json=body).status_code == 200
            r_limited = client.post("/analyze", json=body)
            assert r_limited.status_code == 429
            assert int(r_limited.headers.get("Retry-After", "0")) >= 1
        finally:
            app.state.rate_limiter = orig_limiter
