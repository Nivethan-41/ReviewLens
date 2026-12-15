# ReviewLens Security & Privacy Review Checklist (W6.5)

**Date:** 2026-12-15  
**Scope:** Chrome Manifest V3 extension (`extension/`), FastAPI backend (`api/`), inference/data modules (`ml/`), and pinned Python dependencies (`requirements.txt`).

## 1. Extension Permissions, Host Scope & MV3 CSP

| Control | Implementation Evidence | Status |
|---|---|---|
| Minimal API permissions | `extension/manifest.json` uses only `activeTab`, `scripting`, and `storage`; static `content_scripts` omitted (on-demand user-triggered injection only). | **Verified** |
| Narrowed `host_permissions` | Removed wildcard `https://*/*` and localhost origins from production manifest. Restricted to `https://reviewlens-api.vercel.app/*`, `https://*.amazon.in/*`, `https://*.flipkart.com/*`, `https://*.meesho.com/*`. | **Verified** |
| Explicit MV3 CSP | `manifest.json` enforces `"content_security_policy": { "extension_pages": "script-src 'self'; object-src 'none'; base-uri 'self';" }`. Zero inline `<script>`, zero `on*` handlers, zero remote CDNs in `popup.html`. | **Verified** |
| XSS-safe rendering | `extension/popup.js` and `extension/content.js` render untrusted review/seller strings strictly via `textContent` and `createTextNode` (`innerHTML` is never used). | **Verified** |
| No secrets in extension code | Audited `extension/*.js` and `extension/config.js`; zero API keys, tokens, or credentials embedded. | **Verified** |

## 2. Message Validation, API Schema Bounds, Timeouts & CORS

| Control | Implementation Evidence | Status |
|---|---|---|
| Runtime sender & message validation | `extension/background.js` `validateRuntimeMessage` checks `sender.id === chrome.runtime.id`, rejects non-extension `sender.tab` origins (`UNAUTHORIZED_SENDER`), restricts message types (`PING`, `HEALTH`, `EXTRACT`, `ANALYZE`, `HIGHLIGHT`, `CLEAR_HIGHLIGHTS`), and validates array fields. | **Verified** |
| Bounded timeouts & safe retries | `extension/config.js` / `background.js` enforce `REQUEST_TIMEOUT_MS = 20000`, `HEALTH_TIMEOUT_MS = 10000` via `AbortController`, up to 2 retries on transient `502`/`503`/`504`/network errors (never retrying `4xx`), and `isAllowedBackendUrl` HTTPS enforcement in production. | **Verified** |
| Input lengths & batch limits | `api/schemas.py` enforces `reviews` length `1..200`, `text` `1..5000`, `id <= 128`, `date <= 64`, `page_url <= 2048`, `rating` `1..5`, `available_total` `0..10_000_000`, and bounded `seller_info` size/keys. | **Verified** |
| Payload size & rate limiting | `api/main.py` enforces `MAX_REQUEST_BODY_BYTES = 1_500_000` (`413`) and per-client IP `SlidingWindowRateLimiter` (`120` req/`60s` default via `REVIEWLENS_RATE_LIMIT_*`, returning `429` + `Retry-After`). | **Verified** |
| CORS hardening (not auth) | `api/main.py` sets `allow_credentials=False`, `allow_methods=["GET", "POST", "OPTIONS"]`, `allow_headers=["Content-Type"]`, and `CORS_ALLOWED_ORIGIN_REGEX = r"^chrome-extension://[a-z]{32}$"`. CORS enforces browser origin policy only and does **not** authenticate callers. | **Verified** |
| HTTP security headers | `api/main.py` middleware attaches `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Cache-Control: no-store`. | **Verified** |

## 3. Data Transmission, Retention & Logging

- **What review data is transmitted & why:** When the user explicitly clicks **Analyze this page** or **Re-analyze**, `extension/background.js` transmits only the fields required by `POST /analyze` (`page_url` stripped of query params/hash/credentials, review `id`, `text`, `rating`, `date`, `has_images`, `has_video`, `verified_purchase`, optional `seller_info` whitelisted to `name`/`rating`/`platform`, and `available_total`) to evaluate deception indicators and aggregate reliability.
- **What is excluded / scrubbed:** Reviewer profile names, avatars, emails, and DOM author handles are not collected in `content.js` or whitelisted in `background.js`. Email addresses and phone-like sequences inside review bodies are redacted (`[redacted]`) by `scrubPersonalIdentifiers` in `popup.js` before display.
- **Retention:** Cached analyses stay in browser memory (`chrome.storage.session`) with a `30`-minute staleness TTL (`CACHE_TTL_MS`) and clear on browser session end or Re-analyze. The FastAPI backend holds **zero persistent database** of review payloads.
- **Logging:** Removed `sellerInfo` object console logging from `extension/content.js`. `api/main.py` logs only HTTP status, latency, review count, and `_sanitize_url_for_log(payload.page_url)` (stripping query params, fragments, and userinfo) — raw review text is never written to logs.

## 4. Dependency Check Summary

- `pip check` executed on `2026-12-15`: `No broken requirements found.`
- `pip list --outdated` showed pinned runtime packages behind latest PyPI releases (e.g., `fastapi 0.136.1` vs `0.168.1`, `anyio 4.13.0` vs `4.16.0`, `certifi 2026.4.22` vs `2026.11.20`).
- Automated CVE scanning (`pip-audit` / `safety`) is **not installed** in the local environment and remains pending CI/release environment execution.

## 5. Unresolved Risks & Pre-Deployment Mitigations

1. **Best-effort per-instance in-memory rate limiter:** `api/main.py` resolves real client IP from `x-vercel-forwarded-for` / `x-real-ip` (`_extract_client_ip`) and enforces `60` req/`60s` per warm Vercel instance, alongside Vercel Hobby's platform DDoS protection, `1.5 MB` body limit (`413`), and `200`-review / `5000`-char Pydantic caps (`422`). However, in-memory sliding windows are NOT shared across concurrent/cold Vercel serverless instances; configure Vercel Firewall rate-limiting rules (if upgraded or via free custom WAF rules in Vercel Dashboard) or a shared store (e.g., Upstash Redis) before high-traffic public Chrome Web Store launch.
2. **Public unauthenticated backend (`https://reviewlens-api.vercel.app`):** Chrome extension bundles cannot hold private secrets; CORS restricts browser origins (`^chrome-extension://[a-z]{32}$`), while non-browser HTTP scripts bypass CORS. Pin the published 32-character Chrome Web Store extension ID in `REVIEWLENS_CORS_ORIGIN_REGEX` and add gateway/WAF abuse limits in **W6.7** as needed.
3. **Uninstalled CVE scanner:** Run `pip-audit -r pyproject.toml` and refresh outdated dependencies before Chrome Web Store release (**W6.7**).
4. **HTTPS production transport verified:** `extension/config.js` sets `ACTIVE_ENV = "production"` -> `https://reviewlens-api.vercel.app`, and `extension/background.js` `isAllowedBackendUrl` rejects non-HTTPS remote URLs in production.
