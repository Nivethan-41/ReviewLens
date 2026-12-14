# ReviewLens End-to-End Test Matrix (W6.1)

**Date:** 2026-12-14  
**Environment:** Windows (win32), Python `3.13.13`, `pytest 9.0.3`, Node.js `v24.22.3`, Google Chrome `158.0.8127.108`, FastAPI (`api.main:app`) with `models/model.joblib` (`v0.1.0`)

## Repeatable Execution Commands

```powershell
# Run the full automated W6.1 E2E matrix (Node DOM/VM + live ephemeral FastAPI + headless Chrome)
pytest tests/test_w6_1_e2e_matrix.py -v

# Run full repository regression suite
pytest -v

# Manual live-extension backend server
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

## Automated E2E Matrix Results (Sanitized Fixtures + Live Ephemeral FastAPI + Headless Chrome)

| Matrix ID | Site / Scenario | Scope Covered | Expected Result | Actual Result | Status | Evidence |
|---|---|---|---|---|---|---|
| **MX-01** | Amazon India (`fixture_amazon_in.html`) | Extraction, API, Score, Charts, Cards, Filters, Highlighting | Extracts 2 unique visible reviews (skips hidden & duplicate), captures seller `Example Electronics Retail`; FastAPI returns 200; UI enters `partial` state (`N/A` score); PII email redacted on card; AND filter (`verified` + `with_media`) isolates 1 card & resets to 2; highlighting attaches idempotently and clears cleanly | Exact match (`extractedIds: ["amz-fix-1", "amz-fix-2"]`, `analyzedCount: 2`, `scoreText: "N/A"`, `uiStatus: "partial"`, `filteredCount: 1`, `resetCount: 2`, `hl1Count == hl2Count >= 1`, `clearedOk: true`) | **PASS** | `tests/test_w6_1_e2e_matrix.py` (`mx01`) |
| **MX-02** | Flipkart (`fixture_flipkart.html`) | Extraction, API, Score, Charts, Cards, Filters, Highlighting | Extracts 2 unique reviews (`fk-fix-1`, `fk-fix-2`), skips duplicate & `_1AtVbE` promo box; captures seller `ExampleMart Retail`; FastAPI returns 200; `partial` UI state; charts track `Missing / unrated: 1 of 2`; AND filter (`unverified` + `with_media`) isolates 1 card; highlight & clear succeed | Exact match (`extractedIds: ["fk-fix-1", "fk-fix-2"]`, `analyzedCount: 2`, `uiStatus: "partial"`, `"Missing / unrated: 1 of 2"`, `filteredCount: 1`, `resetCount: 2`, `hl1Count == hl2Count >= 1`, `clearedOk: true`) | **PASS** | `tests/test_w6_1_e2e_matrix.py` (`mx02`) |
| **MX-03** | Meesho (`fixture_meesho.html`) | Extraction, API, Score, Charts, Cards, Filters, Highlighting | Extracts 2 unique reviews (`msh-fix-1`, `msh-fix-2`), skips duplicate; captures seller `Example Apparel House`; FastAPI returns 200; `partial` UI state; charts track `Missing / unrated: 1 of 2`; AND filter (`unverified` + `no_media`) isolates 1 card; highlight & clear succeed | Exact match (`extractedIds: ["msh-fix-1", "msh-fix-2"]`, `analyzedCount: 2`, `uiStatus: "partial"`, `"Missing / unrated: 1 of 2"`, `filteredCount: 1`, `resetCount: 2`, `hl1Count == hl2Count >= 1`, `clearedOk: true`) | **PASS** | `tests/test_w6_1_e2e_matrix.py` (`mx03`) |
| **MX-04** | Multi-review scored fixture (`sample_reviews.html`) | Extraction, API, Score (0–100), Charts, Cards, Filters, Highlighting | Extracts 12 reviews; FastAPI returns non-null 0–100 score; popup shows integer score, `Reviews (12 of 12)`, classification filter (`suspicious`) & reset to 12; suspicious cards highlighted idempotently and cleared | Exact match (`extractedCount: 12`, `analyzedCount: 12`, `scoreText` integer `0..100`, `initialHeader: "Reviews (12 of 12)"`, `filteredCount >= 1`, `resetCount: 12`, `hl1Count == hl2Count >= 1`, `clearedOk: true`) | **PASS** | `tests/test_w6_1_e2e_matrix.py` (`mx04`) |
| **MX-05** | Partial data & duplicates (`fixture_missing_and_duplicates.html`) | Structured-data dedupe, PII stripping, API, `partial` score, `unknown` badges & filter | Deduplicates identical JSON-LD/microdata entries (`2` unique), drops `@id` email URL, FastAPI suppresses score (`N/A` / `partial`), unknown metadata filtered separately via `media: "unknown"` | Exact match (`extractedCount: 2`, `analyzedCount: 2`, `scoreText: "N/A"`, `uiStatus: "partial"`, `user@example.com` absent from card DOM) | **PASS** | `tests/test_w6_1_e2e_matrix.py` (`mx05`) |
| **MX-06** | Unsupported / Restricted pages (`fixture_unsupported.html`, `chrome://extensions`) | Page classification, missing reviews error | `fixture_unsupported.html` yields 0 reviews -> `NO_REVIEWS_FOUND`; `chrome://extensions` flagged `RESTRICTED_PAGE` with Retry disabled | Exact match (`unsupCount: 0`, `unsupError: "NO_REVIEWS_FOUND"`, `restrictedError: "RESTRICTED_PAGE"`) | **PASS** | `tests/test_w6_1_e2e_matrix.py` (`mx06`) & `tests/test_w5_8_communication.py` |
| **MX-07** | Missing reviews | Bounded observer on 0-review page -> Error UI | Bounded observer resolves quickly with 0 reviews -> `NO_REVIEWS_FOUND` | Exact match (`unsupCount: 0`, `NO_REVIEWS_FOUND`) | **PASS** | `tests/test_w6_1_e2e_matrix.py` (`mx06`), `tests/test_w5_8_communication.py` |
| **MX-08** | SPA navigation & lazy-loaded reviews | `popstate`/URL cleanup, stale highlight guard, bounded `MutationObserver` | Navigating URL cleans active page badges (`1 -> 0`), rejects stale highlight (`STALE_PAGE_CONTEXT`), and captures newly lazy-loaded review `amz-lazy-spa` | Exact match (`spaBadgesBeforeNav: 1`, `spaBadgesAfterNav: 0`, `staleHlError: "STALE_PAGE_CONTEXT"`, `spaLazyCaptured: true`) | **PASS** | `tests/test_w6_1_e2e_matrix.py` (`mx08`) & `tests/test_w5_4_highlighting.py` |
| **MX-09** | Offline backend & recovery | Connection refusal -> Error UI -> Retry recovery | Closed local port returns `SERVER_OFFLINE` (`Start the ReviewLens server: make serve`), popup enters `error` state with `make serve` help; live server retry succeeds | Exact match (`offlineSuccess: false`, `offlineError: "SERVER_OFFLINE"`, live recovery verified in `test_w5_8_communication.py`) | **PASS** | `tests/test_w6_1_e2e_matrix.py` (`mx09`) & `tests/test_w5_8_communication.py` |
| **MX-10** | Real Chromium Blink DOM check | `popup.html` + all HTML fixtures under Chrome `--headless --dump-dom` | Headless Chrome exits `0` with rendered `<body>` across `popup.html`, Amazon India, Flipkart, Meesho, and unsupported fixtures | Exact match (all 5 HTML targets rendered with exit code `0`) | **PASS** | `tests/test_w6_1_e2e_matrix.py::test_w6_1_headless_chrome_renders_popup_and_fixtures` |

## Live Unpacked Chrome Extension Scenarios (Explicitly Untested Here)

The scenarios below require an interactive unpacked Chrome session (`chrome://extensions/` -> Load unpacked `extension/`) against live third-party websites and were **not executed** in this automated run (respecting anti-bot/login/access-control policies and interactive toolbar-popup boundaries):

| Matrix ID | Live Scenario | Status | Why Untested / Manual Check Procedure |
|---|---|---|---|
| **MX-LIVE-01** | Live Amazon India (`amazon.in`) product & reviews page via unpacked Chrome extension | **UNTESTED** | Requires interactive Chrome toolbar popup + accessible live `amazon.in` product page without anti-bot/CAPTCHA/login gating. Follow `docs/E2E_CHECKLIST.md` Scenario B. |
| **MX-LIVE-02** | Live Flipkart (`flipkart.com`) product & reviews page via unpacked Chrome extension | **UNTESTED** | Requires interactive Chrome toolbar popup + accessible live `flipkart.com` product page (flipkart login/bot challenges are never bypassed). Follow `docs/E2E_CHECKLIST.md` Scenario B. |
| **MX-LIVE-03** | Live Meesho (`meesho.com`) product & reviews page via unpacked Chrome extension | **UNTESTED** | Requires interactive Chrome toolbar popup + accessible live `meesho.com` product page. Follow `docs/E2E_CHECKLIST.md` Scenario B. |
| **MX-LIVE-04** | Interactive MV3 Service Worker suspension/wake-up & visual popup layout at 380px–620px in live Chrome | **UNTESTED** | Mocked SW port-closed retry is automated in `tests/test_w5_8_communication.py`, while live Chrome DevTools SW idle termination and visual popup pixel inspection remain manual. |

## Observed Notes During Matrix Verification
- Platform review cards (`mode = "platform"` in `extension/content.js`) report missing verified-purchase badges as `verified_purchase: false` (`Unverified purchase`), whereas structured-data (`JSON-LD` / microdata) items report `verified_purchase: null` (`Verification unknown`). Both are handled consistently across `describeReviewMetadata` and W5.7 filters.
- In `MX-02` (Flipkart fixture), the trained FastAPI ML model flagged `fk-fix-1` alongside the forced suspicious item, resulting in 2 highlighted cards; repeated `applyReviewHighlights` invocations remained strictly idempotent (`hl1Count == hl2Count`) and `clearReviewHighlights` removed all injected markers.
