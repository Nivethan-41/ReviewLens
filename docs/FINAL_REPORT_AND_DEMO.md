# ReviewLens Final Report Evidence, Presentation Outline & Demo Script (W6.8)

**Date:** 2026-12-15  
**Production API URL:** `https://reviewlens-api.vercel.app` (Vercel Hobby, `bom1` Mumbai)  
**Release Archive:** `dist/reviewlens-extension-v0.1.0.zip` (`60,909` bytes; `NOT PUBLISHED`)  

---

## 1. Final Report Evidence Index

| Deliverable / Metric Area | Verified Artifact(s) | Key Observed Evidence |
| :--- | :--- | :--- |
| **System Architecture & DFD** | [docs/ARCHITECTURE_AND_DFD.md](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/docs/ARCHITECTURE_AND_DFD.md), [README.md](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/README.md) | 4 Mermaid diagrams matched strictly to MV3 extension + stateless FastAPI + `chrome.storage.session` |
| **Extraction & Normalization** | [extension/content.js](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/extension/content.js), [tests/test_w4_1_extraction.py](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/tests/test_w4_1_extraction.py) | Structured-data-first -> Amazon.in/Flipkart/Meesho/generic/sibling fallbacks; `MutationObserver` bounded lazy extraction; null-safe normalization; email scrubbing |
| **ML Pipeline & Evaluation** | [models/reports/evaluation_report.md](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/models/reports/evaluation_report.md), `test_metrics.json`, `confusion_matrix.png`, `roc_curve.png` | Calibrated `CalibratedClassifierCV` (`isotonic`, CV on 96-row train / val selection, test untouched): `1.0000` Accuracy/Macro-F1/ROC-AUC on 12-row `test.csv` (explicitly audited for template similarity & small size) |
| **Cross-Platform Diagnostics** | [models/reports/cross_platform_report.md](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/models/reports/cross_platform_report.md) | 13 unlabeled disjoint local sandbox samples (`amazon_in=5`, `flipkart=5`, `meesho=3`): `accuracy_measurable=False`; qualitative smoke diagnostics & uncertainty rates (`0.20`, `0.20`, `0.3333`) |
| **Multi-Factor Scoring & Signals** | [ml/reliability.py](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/ml/reliability.py), [ml/scoring.py](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/ml/scoring.py), [ml/explain.py](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/ml/explain.py) | Near-duplicates (char 3–5 TF-IDF `>= 0.85`), bursts, rating skew, promo wording, specificity, bounded metadata, `1.0.0-provisional` 0–100 heuristic score, `<3` suppression, `<5` `75.0` cap, deterministic reason codes |
| **Extension UI & E2E Matrix** | [docs/E2E_TEST_MATRIX.md](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/docs/E2E_TEST_MATRIX.md), [tests/test_w6_1_e2e_matrix.py](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/tests/test_w6_1_e2e_matrix.py) | `MX-01`–`MX-10` passed on fixtures + ephemeral FastAPI + headless Chrome `158.0.8127.108` AND verified live against `https://reviewlens-api.vercel.app` |
| **Performance Benchmarks** | [models/reports/benchmark_report.md](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/models/reports/benchmark_report.md), [docs/DEPLOYMENT.md](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/docs/DEPLOYMENT.md) | Local CPU: `batch=50` inference `1543.3ms -> 55.65ms` (`27.73x`), `batch=200` HTTP p50 `346.9ms`. Live Vercel `bom1`: `10/25/50` warm HTTP p50 `177.15` / `227.59` / `298.80 ms` |
| **Security & Privacy Audit** | [docs/SECURITY_CHECKLIST.md](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/docs/SECURITY_CHECKLIST.md), [docs/PRIVACY_POLICY.md](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/docs/PRIVACY_POLICY.md), [tests/test_w6_5_security.py](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/tests/test_w6_5_security.py) | Narrowed HTTPS `host_permissions`, explicit MV3 CSP, XSS-safe DOM (`textContent`), `413` body cap, `422` schema bounds, `429` sliding-window limiter, query-stripped logging |
| **Cloud Deployment & Store Prep** | [docs/DEPLOYMENT.md](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/docs/DEPLOYMENT.md), [docs/CHROME_WEB_STORE_LISTING.md](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/docs/CHROME_WEB_STORE_LISTING.md), [scripts/package_extension.py](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/scripts/package_extension.py) | Deployed live on Vercel Hobby (`78.32 MB`); clean CWS ZIP `dist/reviewlens-extension-v0.1.0.zip` (`60,909 B`) verified via Chrome `--load-extension` |
| **Full Automated Regression** | `pytest -v` | **`192 passed in 51.27s`** (`0` failed, `0` skipped) |

---

## 2. Presentation / Project Defense Outline (10 Slides)

1. **Title & Problem Statement:** E-commerce review manipulation (copy-paste spam, bursts, templated hype) and why shoppers need transparent, explainable decision support rather than opaque black-box verdicts.
2. **System Architecture (MV3 + Serverless FastAPI):** Chrome Manifest V3 extension (on-demand `content.js`, MV3 `background.js`, responsive `popup.html`) communicating exclusively via HTTPS with stateless Vercel (`bom1`) FastAPI backend.
3. **Multi-Tier DOM Extraction Adapters:** Structured data (JSON-LD/microdata) first -> Amazon India, Flipkart, and Meesho adapters -> generic semantic/sibling fallbacks; bounded `MutationObserver`, deduplication, and PII omission/scrubbing.
4. **Hybrid ML & Uncertainty Pipeline:** Word/char TF-IDF + 15 stylometric features -> `CalibratedClassifierCV`; `[0.45, 0.55]` probability uncertainty band + short-text and OOD vocabulary checks.
5. **Batch Signals & Multi-Factor Scoring (`1.0.0-provisional`):** Orthogonal batch signals (near-duplicates, bursts, rating skew, specificity, promotional wording, bounded verified/media indicators) combined into an explainable `0–100` heuristic score with `<3` suppression and partial-coverage warnings.
6. **Dashboard, Charts, Filtering & In-Page Highlights:** Responsive ARIA gauge, bundled SVG classification chart, 1–5 star rating distribution, non-mutating multi-group `AND` filters, safe `textContent` cards, and idempotent SPA-safe DOM highlights.
7. **Evaluation, Benchmarks & Honest Limitations:** `1.0000` on 12-row `sample_reviews.csv` split with transparent leakage/size caveats; unlabeled cross-platform smoke diagnostics (`accuracy_measurable=False`); `27.73x` inference speedup (`batch=50`) and Vercel `bom1` HTTP latency (`177–299 ms` p50).
8. **Security, Privacy & Chrome Web Store Readiness:** Zero persistent DB, zero customer review text logged, HTTPS-only production `host_permissions`, clean release ZIP (`60,909 B`), and Chrome Web Store Limited Use privacy policy.
9. **Live Demo Walkthrough:** Extraction -> Score & Coverage -> Charts & Filters -> In-Page Highlighting -> Offline/Error Resilience.
10. **Future Work:** Training on large disjoint multi-platform labeled corpora, external Redis/WAF distributed rate limiting, and Chrome Web Store review submission.

---

## 3. End-to-End Demo Script (4–5 Minutes)

### Pre-Demo Setup
- Confirm extension unpacked from `dist/reviewlens-extension-v0.1.0.zip` (or `extension/`) is loaded in `chrome://extensions/` (`ACTIVE_ENV = "production"` targeting `https://reviewlens-api.vercel.app`, OR switch `ACTIVE_ENV = "development"` + `uvicorn api.main:app --port 8000` for offline/error failure demo).
- Have 3 tabs ready:
  1. `extension/test/sample_reviews.html` (or an accessible Amazon.in / Flipkart / Meesho product page)
  2. `extension/test/fixture_amazon_in.html` (or Flipkart/Meesho fixture)
  3. A restricted/unsupported tab (`chrome://extensions` or `extension/test/fixture_unsupported.html`)

### Step-by-Step Script
1. **0:00 – 0:45 | Open Popup & Verify Idle + Health:**
   - Open `sample_reviews.html` (or live product page), click the **ReviewLens** toolbar icon.
   - Show idle dashboard (`380px+` responsive card), footer health (`Model v0.1.0`), and click **Analyze this page**.
   - Highlight explicit **loading** status (`Analyzing...`) with duplicate-click prevention.
2. **0:45 – 1:45 | Extraction, ML Score & Coverage Banner:**
   - Show extracted review count (`12 of 12`), heuristic **Product Genuineness Score** gauge (`0–100`), verbal band (`Moderate / Mixed`), and explicit disclaimer (`Heuristic estimate based on observed reviews — not proof of product authenticity`).
   - Expand/inspect the component score breakdown and coverage chips.
3. **1:45 – 2:30 | Charts, Review Cards & Explainability:**
   - Show the locally bundled SVG classification stacked bar (`Genuine-looking`, `Potentially Deceptive`, `Uncertain`) and 1–5 star rating distribution (with separate `Missing / unrated` count).
   - Click **Why?** on a flagged review card to reveal deterministic `reason_code` / evidence reasons, toggle **Show full text**, and point out distinct `Verified` / `Unverified` / `Unknown` badges.
4. **2:30 – 3:15 | Multi-Group Filters:**
   - Apply combined filters (e.g., Classification = `Potentially Deceptive` AND Verified = `Unverified`), show live count update and non-mutating source preservation, trigger an empty-filter combination to show the helpful empty state, and click **Reset filters**.
5. **3:15 – 4:00 | Opt-In In-Page Highlighting & Error Handling:**
   - Click **Highlight Suspicious Reviews**: observe non-destructive inline outlines/badges with shared icons/labels injected onto matching page cards, then click **Clear Highlights** to confirm clean DOM removal.
   - Switch to `chrome://extensions` (or `fixture_unsupported.html`) and click **Analyze this page** to demonstrate explicit `RESTRICTED_PAGE` / `NO_REVIEWS_FOUND` error states (and optionally show `SERVER_OFFLINE` recovery if demonstrating locally).

---

## 4. Screenshots & Video Recording Note

- **Automated Verification Available:** Headless Chromium DOM & `--load-extension` verification passed cleanly in automated checks.
- **Screenshots (`1280×800`, 24-bit RGB PNG, no alpha):** Not invented or fabricated from static mocks. Follow Section 5 of [docs/CHROME_WEB_STORE_LISTING.md](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/docs/CHROME_WEB_STORE_LISTING.md) on desktop Chrome to capture real populated popup/highlight screenshots on live Amazon India, Flipkart, and Meesho tabs.
- **Video Recording:** Screen video recording is not executed from the CLI sandbox; record your desktop Chrome walkthrough (`Win + Alt + R` Xbox Game Bar or OBS Studio at `1280×720` / `1920×1080`) using the Demo Script in Section 3 above if submitting a demo video.
