# ReviewLens Implementation Status (Baseline Audit — Prompt 00)

**Audit Date:** 2026-12-14  
**Repository Root:** `e:\Programming\MINIPROJECT-GRP2\ReviewLens`  
**Safe Rollback Point:** Git commit `6dd3072ba6a96a1518929ec71075ea06a3c1bef8` (`6dd3072 minor ui and scraping changes`, branch `main`, synced with `origin/main`).  
**Status Legend:** `implemented` | `partial` | `missing` | `blocked`  
*(Note: "planned, implemented, tested, deployed and published are distinct statuses.")*

---

## 1. Executive Summary of Current Baseline

1. **Architecture Preserved:** The existing repo implements a working first-half + addendum baseline:
   - **ML Pipeline (`ml/`):** `config.py`, `data.py`, `preprocess.py`, `features.py`, `train.py`, `evaluate.py`, `explain.py`, `reliability.py`, `predict.py`.
   - **REST API (`api/`):** FastAPI app (`api/main.py`) and Pydantic v2 schemas (`api/schemas.py`) exposing `GET /health` and `POST /analyze`.
   - **Chrome Extension (`extension/`):** Manifest V3 (`manifest.json`), on-demand content script (`content.js`), service worker (`background.js`), config (`config.js`), popup (`popup.html`, `popup.js`, `popup.css`), icons (`icons/icon{16,48,128}.png`), and local HTML fixtures (`test/sample_reviews.html`, `test/sample_indian_ecom.html`).
2. **Dataset & Model Reality Check (Critical Baseline Observation):**
   - `data/raw/` contains only `sample_reviews.csv` (124 rows: `OR`: 63, `CG`: 61) composed of template-repeated product reviews (`"Verified customer purchase 1."` through `124.`). No 10,000-row external dataset is present in the repo.
   - `data/processed/` contains `train.csv` (96 rows: 48/48), `val.csv` (12 rows: 6/6), and `test.csv` (12 rows: 6/6).
   - `models/model.joblib` (`Pipeline(features -> CalibratedClassifierCV)` with `LogisticRegression` + isotonic calibration), `models/features.joblib`, `models/metrics.json`, and `models/reports/test_metrics.json` are trained on that 96/12/12 split, yielding `1.0` validation and test macro-F1 / accuracy / ROC-AUC on the 12-row synthetic split. Real-world generalization and held-out evaluation on a real labeled dataset remain unverified.
3. **Automated Tests & Commands:**
   - `pytest -v`: **105 passed in 63.80s** (0 failures, 0 skipped).
   - `python -m ml.predict --demo`: **Exited 0**, returned valid JSON for 10 hardcoded reviews.
   - `make` targets (`make test`, `make serve`, etc.): **Blocked on this Windows host** because GNU `make` is not installed (`Get-Command make` returned nothing); documented Python/PowerShell equivalents work directly.
   - No blocking code/environment issues required edits during Prompt 00. However, `requirements.txt` omits three packages imported by tests/scripts (`beautifulsoup4`, `pillow`, `httpx`), which happen to be present in the global Python environment.

---

## 2. Actual Component Inventory

### 2.1 FastAPI Endpoints (`api/main.py`, `api/schemas.py`)
- **`GET /health`** (`api/main.py:106-114`): Returns `HealthResponse(status="ok", model_version=MODEL_VERSION)` (`"0.1.0"`). Does not check whether `app.state.model_service` is loaded.
- **`POST /analyze`** (`api/main.py:117-196`):
  - Loads `ModelService(MODEL_PATH)` once in `lifespan` (`api/main.py:40-61`), with lazy reload fallback if `MODEL_PATH` appears after startup (`api/main.py:139-154`), returning `503` with `"make train"` guidance if missing.
  - Converts `AnalyzeRequest.reviews` (`1`–`200` `ReviewIn` items) and optional `seller_info` into `service.analyze(raw_reviews, seller_info=...)`.
  - Wraps execution with `request_timing_middleware` (`api/main.py:82-103`) and returns `AnalyzeResponse(results, summary, processing_ms)`.
  - CORS (`api/main.py:72-79`): `allow_origins=CORS_ALLOWED_ORIGINS`, `allow_origin_regex=r"^chrome-extension://.*"`, `allow_credentials=True`, `allow_methods=["*"]`, `allow_headers=["*"]`.

### 2.2 Extraction Adapters (`extension/content.js`) and Service Worker (`extension/background.js`)
- **`extension/manifest.json`**: `manifest_version: 3`, `version: "0.1.0"`, `permissions: ["activeTab", "scripting", "storage"]`, `host_permissions: ["http://localhost:8000/*", "https://*/*"]`, `background.service_worker: "background.js"`, `action.default_popup: "popup.html"`, no static `content_scripts`.
- **`extension/content.js`**:
  - `SELECTORS` (`content.js:13-194`): `amazon`, `flipkart`, `meesho`, `generic`.
  - `extractReviews()` (`content.js:1128-1156`): Runs Strategy 0 (`extractFromPlatformSelectors()`) first, then Strategy a (`extractFromSchema()` for JSON-LD & microdata), then Strategy b (`extractFromSemanticAttributes()`), then Strategy c (`extractFromRepeatedSiblings()`), then `deduplicateAndFormat()` (caps at 100 reviews, normalizes `has_images`, `has_video`, `verified_purchase` as booleans), and `extractSellerInfo()`.
  - `sanitizeReviewText()` (`content.js:223-278`): Strips Amazon expander prompts, `"Read more/less"`, HTML tags, author/rating/title/date prefixes, and helpful-vote suffixes.
- **`extension/background.js`**:
  - Listens for `HEALTH`, `EXTRACT`, and `ANALYZE` messages (`background.js:22-61`).
  - Rejects `chrome://`, `chrome-extension://`, `edge://`, `about:`, `view-source:` URLs with `RESTRICTED_PAGE`.
  - Injects `content.js` via `chrome.scripting.executeScript`, calls `window.extractReviews()`, and POSTs `{page_url, reviews, seller_info}` to `${API_BASE_URL}/analyze` (`http://localhost:8000/analyze` from `extension/config.js`).
  - Returns structured errors: `NO_ACTIVE_TAB`, `RESTRICTED_PAGE`, `INJECTION_FAILED`, `EXTRACTION_FAILED`, `NO_REVIEWS_FOUND`, `SERVER_OFFLINE`, `HTTP_ERROR`, `INTERNAL_ERROR`.

### 2.3 Model Preprocessing, Features, Calibration, Explanation & Reliability (`ml/`)
- **Preprocessing (`ml/preprocess.py`)**:
  - `clean_text()`: NFKC unicode normalization, lowercasing, HTML tag removal, URL removal, whitespace collapsing while preserving punctuation.
  - `normalize_for_tfidf()`: Tokenizes via regex `\b[a-zA-Z0-9]+(?:'[a-zA-Z0-9]+)?\b`, removes English NLTK stopwords excluding `NEGATION_WORDS`, lemmatizes via `WordNetLemmatizer`.
- **Features (`ml/features.py`)**:
  - `FeatureUnion` of `word_tfidf` (word `(1,2)`-grams on `normalize_for_tfidf`), `char_tfidf` (char `(3,5)`-grams on `clean_text`), and `stylometric` (`StylometricFeatures` 15 metrics + `StandardScaler`).
- **Training & Calibration (`ml/train.py`, `ml/evaluate.py`)**:
  - Compares `LogisticRegression`, `LinearSVC`, `RandomForest` (`HistGradientBoosting` skipped when sparse), tunes top 2 with `RandomizedSearchCV`, runs 3-step feature ablation, fits `CalibratedClassifierCV` (`sigmoid` vs `isotonic` selected by validation Brier score), computes training `stylometric_stats_`, and fits a `surrogate_model_` (`LogisticRegression`).
- **Inference, Explainability & Reliability (`ml/predict.py`, `ml/explain.py`, `ml/reliability.py`)**:
  - `ModelService.analyze()` runs batch `predict_proba()`, applies a heuristic multiplier (`p_deceptive *= 0.82` for 2–25 word non-spam, non-all-caps reviews when `p_deceptive < 0.65`), calls `classify_probability()` (`[0.45, 0.55]` -> `"uncertain"`), calls `explain_review()`, and computes summary metrics via `compute_reliability()`.
  - `compute_reliability()` combines weighted non-suspicious share (`0.45`), TF-IDF cosine `>= 0.85` near-duplicate share (`0.20`), rating skew (`0.15`), review burst (`0.10`), and length/specificity (`0.10`), plus `product_genuineness_score`, `volume_risk`, media counts, and `seller_confidence`.

### 2.4 Popup UI (`extension/popup.html`, `extension/popup.js`, `extension/popup.css`)
- Fixed `380px` width popup with 4 states (`idle`, `loading`, `error`, `results`).
- Uses `textContent` for review snippets, insights, and reasons (`popup.js:491, 693, 712`).
- Displays volume risk alert banner, circular + horizontal genuineness score gauges, 3 decision-support stat cards (Media Verified, Suspicious Rate, Seller Trust), legacy overview bar, up to 3 insights, sort toggle (`Suspicious First` / `Media First`), 4 filter chips (`All`, `With Photos/Videos`, `Suspicious`, `Genuine`), review cards with `"Why?"` toggle, `chrome.storage.session` per-URL caching, `Re-analyze` button, and footer disclaimer + model version.

---

## 3. Baseline API Schema & Sample Response

### 3.1 OpenAPI Endpoints & Pydantic v2 Contracts (`api/schemas.py`)
- **`GET /health`** -> `HealthResponse`:
  - `status: str = "ok"`
  - `model_version: str` (required)
- **`POST /analyze`** <- `AnalyzeRequest`:
  - `page_url: Optional[str] = None`
  - `reviews: List[ReviewIn]` (required, `min_length=1`, `max_length=200`)
    - `ReviewIn`: `id: Optional[str] = None`, `text: str` (1–5000 chars, non-whitespace), `rating: Optional[float]` (`1.0`–`5.0`), `date: Optional[str]` (ISO 8601 validated), `has_images: Optional[bool] = False`, `has_video: Optional[bool] = False`, `verified_purchase: Optional[bool] = False`
  - `seller_info: Optional[Any] = None`
- **`POST /analyze`** -> `AnalyzeResponse`:
  - `results: List[ReviewResult]` (`id: str`, `label: str`, `confidence: float [0.0, 1.0]`, `reasons: List[ReasonOut{type: str, text: str}]`)
  - `summary: Summary` (`total`, `suspicious_count`, `suspicious_pct`, `reliability_score`, `reliability_label`, `insights`, `product_genuineness_score`, `product_genuineness_label`, `media_review_count`, `media_review_pct`, `volume_risk`, `seller_confidence`)
  - `processing_ms: float >= 0.0`

### 3.2 Captured Baseline Sample Responses (Observed via `TestClient(app)`)
`GET /health` -> `200`:
```json
{"status": "ok", "model_version": "0.1.0"}
```

`POST /analyze` (2 sample reviews with `seller_info`) -> `200`:
```json
{
  "results": [
    {
      "id": "r1",
      "label": "genuine",
      "confidence": 0.6817,
      "reasons": [
        {
          "type": "language",
          "text": "Contains phrases typical of genuine reviews: 'bought', 'coffee', 'minute'"
        },
        {
          "type": "media",
          "text": "Customer photo/video attached (higher credibility signal)"
        }
      ]
    },
    {
      "id": "r2",
      "label": "suspicious",
      "confidence": 1.0,
      "reasons": [
        {
          "type": "style",
          "text": "Unusually high proportion of ALL-CAPS words"
        },
        {
          "type": "style",
          "text": "Unusually many exclamation marks"
        },
        {
          "type": "style",
          "text": "Very short and generic"
        }
      ]
    }
  ],
  "summary": {
    "total": 2,
    "suspicious_count": 1,
    "suspicious_pct": 50.0,
    "reliability_score": 61,
    "reliability_label": "Not enough data",
    "insights": [
      "100% of reviews are 5 stars, higher than typical",
      "Very few reviews. High risk of fabricated ratings or insufficient track record.",
      "Fewer than 5 reviews analyzed (minimum 5 required for reliability label)."
    ],
    "product_genuineness_score": 48.5,
    "product_genuineness_label": "Moderate / Mixed",
    "media_review_count": 1,
    "media_review_pct": 50.0,
    "volume_risk": {
      "is_risky": true,
      "level": "High",
      "warning": "Very few reviews. High risk of fabricated ratings or insufficient track record."
    },
    "seller_confidence": 94.0
  },
  "processing_ms": 288.35
}
```

---

## 4. Dependencies, Environment & Setup Commands

### 4.1 Environment Observed
- **OS:** Windows (`win32`)
- **Python:** `3.13.13` (note: `PRD.md` / `README.md` state Python `3.11+`)
- **Node.js:** `v24.22.3` (`C:\nvm4w\nodejs\node.exe`)
- **NLTK Data:** `C:\Users\USER\AppData\Roaming\nltk_data` (`corpora/stopwords`, `corpora/wordnet.zip`, `tokenizers/punkt`, `tokenizers/punkt_tab` present and verified via `normalize_for_tfidf`)

### 4.2 Dependencies (`requirements.txt` vs Actual Usage)
- **Pinned in `requirements.txt`:** `pandas==3.0.3`, `numpy==2.4.4`, `scikit-learn==1.8.0`, `nltk==3.10.4`, `joblib==1.5.3`, `fastapi==0.136.1`, `uvicorn==0.46.0`, `pydantic==2.13.4`, `pytest==9.0.3`, `matplotlib==3.11.2`, `seaborn==0.13.2`, `jupyter==1.1.1`, `python-dateutil==2.9.0.post0`.
- **Used in tests/scripts but NOT in `requirements.txt`:**
  - `beautifulsoup4` (installed `4.15.0`) — imported by `tests/test_extension.py` and `tests/test_e2e_contract.py`
  - `pillow` (installed `13.0.0`) — imported by `tests/test_extension.py` and `extension/generate_icons.py`
  - `httpx` (installed `0.28.1`) — required at runtime by `fastapi.testclient.TestClient` in `tests/test_api.py`, `tests/test_e2e_contract.py`, and `tests/test_extension.py`

### 4.3 Documented Setup & Verification Commands
- **Windows PowerShell (verified working directly):**
  ```powershell
  pip install -r requirements.txt
  python scripts/setup_nltk.py
  python -m ml.train
  python -m ml.evaluate
  python -m ml.predict --demo
  pytest -v
  uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
  ```
- **Makefile (`make install|test|train|evaluate|serve`):** Not runnable on this Windows environment without GNU Make installed.

### 4.4 Baseline Command Results (2026-12-14)
| Command | Result | Notes |
|---|---|---|
| `pytest -v` | **105 passed** (63.80s) | All 12 test files passed (`test_api`, `test_data`, `test_e2e_contract`, `test_evaluate`, `test_explain`, `test_extension`, `test_features`, `test_predict`, `test_preprocess`, `test_reliability`, `test_smoke`, `test_train`) |
| `python -m ml.predict --demo` | **Exited 0** | Returned 10 predictions + summary JSON |
| `Get-Command make` | **Not found** | `Makefile` commands fail natively on Windows PowerShell |

---

## 5. Task Matrix: Weeks 4–6 (`W4.1`–`W6.8`)

### Week 4: Extraction, Calibration, Scoring & Explainability

| Task ID | Task Name | Status | Existing Evidence | Missing / Remaining Work |
|---|---|---|---|---|
| **W4.1** | Site-specific extraction | `tested` (fixtures) / `partial` (live) | `extension/content.js` (`extractReviews` structured-data-first -> generic -> `extractAmazonReviews`/`extractFlipkartReviews`/`extractMeeshoReviews` -> sibling fallback; `extractReviewsWithObserver` bounded `MutationObserver`; `deduplicateAndFormat` using `null` for unknown values; `isElementVisible`; `normalizeReviewId` & email PII scrubbing); `extension/background.js` (`extractReviewsWithObserver` invocation); sanitized fixtures (`extension/test/sample_reviews.html`, `sample_indian_ecom.html`, `fixture_amazon_in.html`, `fixture_flipkart.html`, `fixture_meesho.html`, `fixture_missing_and_duplicates.html`, `fixture_unsupported.html`); `tests/test_extension.py` + `tests/test_w4_1_extraction.py` (`pytest -v`: 114 passed in 41.69s) | **Fixture support verified** via Node DOM tests across all 7 HTML fixtures (Amazon India, Flipkart, Meesho, schema.org, missing fields, duplicates, hidden nodes, unsupported page, lazy-loaded observer). **Live support** on live `amazon.in`, `flipkart.com`, and `meesho.com` pages remains manually unverified in Chrome and may require selector maintenance against live DOM/auth gates |
| **W4.2** | Confidence and uncertain category | `tested` (code/synthetic) / `partial` (real-data calibration) | `ml/config.py` (`UNCERTAIN_LOWER=0.45`, `UNCERTAIN_UPPER=0.55`, `MIN_WORDS_FOR_CONFIDENT_PREDICTION=3`, `MIN_CHARS_FOR_CONFIDENT_PREDICTION=14`, `OOD_MIN_KNOWN_WORD_TOKENS=1`, `OOD_MIN_VOCAB_COVERAGE=0.10`, `OOD_MIN_NORM_TOKENS_FOR_CHECK=3`); `ml/explain.py` (`inspect_calibration_status`, `assess_text_uncertainty`, `classify_with_uncertainty`); `ml/train.py` (`calibration_source="train_cv"`, `held_out_test_used_for_calibration=False`); `ml/predict.py` & `api/schemas.py` (`ReviewResult` additive `predicted_class`, `uncertainty_reason`, `calibration_status`, `model_version`; removed uncalibrated `0.82` runtime multiplier); `tests/test_w4_2_confidence.py`, `tests/test_explain.py`, `tests/test_predict.py`, `tests/test_api.py` (`pytest -v`: 119 passed) | **Threshold selection & calibration limitations:** `[0.45, 0.55]` preserves a symmetric +/-5% uncertainty band around 0.50; `min_words=3` / `min_chars=14` flags 1–2 word blurbs as `short_text` without breaking 3+ word concise reviews; `OOD` thresholds were selected from measured vocab coverage on `DEMO_REVIEWS` and `sample_reviews.html` (`min_known=6`, `min_cov=0.30`). **Calibration limitation:** `models/model.joblib` was calibrated via 5-fold CV on the 96-row `train.csv` and method-selected (`isotonic`) on the 12-row `val.csv` from `sample_reviews.csv` (`test.csv` untouched), producing coarse step probabilities (`1.0`) until retrained on a real dataset |
| **W4.3** | Near-duplicate detection | `tested` | `ml/config.py` (`NEAR_DUPLICATE_SIMILARITY_THRESHOLD=0.85`, `NEAR_DUPLICATE_MIN_CHARS=25`, `NEAR_DUPLICATE_MIN_WORDS=5`, `NEAR_DUPLICATE_MAX_BATCH_SIZE=200`); `ml/reliability.py` (`normalize_for_duplicate_check`, `identify_extraction_artifacts`, `detect_near_duplicates` using character `(3,5)`-gram `TfidfVectorizer` + normalized exact match + connected duplicate groups, excluding self-matches, short phrases, and duplicate extraction artifacts); `ml/predict.py` & `api/schemas.py` (`Summary.near_duplicate_count`, `near_duplicate_groups`, `near_duplicate_matches`, excluding extraction artifacts from `suspicious_count`); `tests/test_w4_3_duplicates.py`, `tests/test_reliability.py`, `tests/test_predict.py` (`pytest -v`: 125 passed; 200-review max-batch benchmark: `90.36 ms`) | Complete for batch size <= 200; cross-page / persistent duplicate history is out of scope by design |
| **W4.4** | Additional reliability signals | `tested` | `ml/config.py` (`MIN_RATINGS_FOR_SIGNAL=5`, `MIN_DATES_FOR_SIGNAL=5`, `MIN_REVIEWS_FOR_PROMO_SIGNAL=3`, `PROMO_PHRASE_REPEAT_MIN_REVIEWS=2`, `PROMO_WORDING_RATIO_THRESHOLD=0.30`, `MIN_REVIEWS_FOR_SPECIFICITY_SIGNAL=3`); `ml/reliability.py` (`analyze_rating_distribution`, `_parse_review_date_utc`, `analyze_review_bursts`, `analyze_repeated_promotional_wording`, `analyze_review_specificity`, each returning `{signal_name, value, evidence, availability}` with minimum sample guards, UTC timezone normalization, legitimate promotion attenuation, and non-proof notes); `ml/predict.py` & `api/schemas.py` (`Summary.signals`); `tests/test_w4_4_signals.py`, `tests/test_reliability.py`, `tests/test_predict.py`, `tests/test_api.py` (`pytest -v`: 131 passed) | Complete at batch level; signals are heuristic indicators and explicitly documented as non-proof of deception |
| **W4.5** | Supporting metadata | `tested` | `ml/config.py` (`MEDIA_TRUST_PROB_MULTIPLIER=0.75`, `VERIFIED_PURCHASE_PROB_MULTIPLIER=0.90`, `METADATA_MIN_COMBINED_PROB_MULTIPLIER=0.70`, `MEDIA_REVIEW_WEIGHT=1.5`); `api/schemas.py` (`ReviewIn` preserving `None` for omitted `has_images`/`has_video`/`verified_purchase`, `Summary.metadata_summary`); `ml/reliability.py` (`normalize_bool_metadata`, `evaluate_seller_metadata`, `summarize_supporting_metadata`, bounded media/verified adjustments with `false`/`null` neutral handling); `ml/explain.py` & `ml/predict.py` (weak `verified_purchase` rationale, `None`-preserving normalization); `extension/background.js` (URL query/hash stripping & payload field whitelisting); `tests/test_w4_5_metadata.py`, `tests/test_reliability.py`, `tests/test_predict.py`, `tests/test_api.py` (`pytest -v`: 135 passed) | Complete; seller trust uses only documented seller ratings and never infers trust from seller name alone |
| **W4.6** | Product Genuineness Score | `tested` (provisional weights) | `ml/config.py` (`SCORING_VERSION="1.0.0-provisional"`, `PRODUCT_SCORE_MIN_REVIEWS=3`, `PRODUCT_SCORE_LOW_SAMPLE_CAP=75.0`, `PRODUCT_SCORE_WEIGHTS={model_authenticity: 0.55, near_duplicate_independence: 0.15, review_specificity: 0.12, rating_distribution: 0.10, review_bursts: 0.08}`); `ml/scoring.py` (`compute_product_genuineness_score`, `evaluate_weight_sensitivity` with `[0, 1]` normalization, missing-signal renormalization, `<3` unavailable gate, `<5` low-sample cap, explicit non-probability heuristic disclaimer, anti-double-counting of promotional wording/metadata/seller); `ml/reliability.py`, `ml/predict.py`, `api/schemas.py` (`Summary.product_score_breakdown`); `tests/test_w4_6_scoring.py`, `tests/test_reliability.py`, `tests/test_predict.py`, `tests/test_api.py` (`pytest -v`: 143 passed) | Complete with transparent provisional weights; weights are documented as `provisional_unvalidated` rather than empirically calibrated product-authenticity probabilities |
| **W4.7** | Low-review-count warning | `partial` | `ml/reliability.py:_compute_volume_risk()` (`<5` High, `<10` Moderate) and `"Not enough data"` `reliability_label` for `<5` | Count unique usable reviews (excluding duplicates/invalid items) rather than raw list length; return `analyzed_count`, `excluded_count`, `available_total`, `warning_code`, and plain-language warning; suppress/qualify product score when insufficient; distinguish partial extraction from low total count; test `0`, `1`, `threshold-1`, `threshold`, large, duplicate, and invalid batches |
| **W4.8** | Explainable results | `partial` | `ml/explain.py` (`explain_review`, `_extract_language_reason`, `_extract_style_reasons`, media reason); `ml/reliability.py` (`insights`); `tests/test_explain.py` | Add stable `reason_code` fields; distinguish model predictions from heuristic/metadata signals; explicitly indicate when feature attribution is unavailable or prediction is uncertain; include product summary structured explanations; run Week 4 extraction-to-API-to-score integration tests |

### Week 5: Extension UI, Charts, Highlighting, Filtering & Messaging

| Task ID | Task Name | Status | Existing Evidence | Missing / Remaining Work |
|---|---|---|---|---|
| **W5.1** | Popup dashboard | `partial` | `extension/popup.html`, `extension/popup.css`, `extension/popup.js` (4 views, local assets, `textContent` rendering) | Add product context section (title/site/URL); make layout responsive beyond fixed `380px`; audit semantic HTML, keyboard navigation, and WCAG contrast; decouple rendering from API/storage state; verify across widths, long reviews, and empty state |
| **W5.2** | Score visualization | `partial` | `extension/popup.html` & `popup.js` (circular SVG gauge `#genuineness-circle`, bar `#gauge-fill`, verdict pill, stats grid, `#volume-risk-banner`) | Connect to Week 4 `analyzed_count`, component breakdown, and suppressed/`unavailable` score state (avoid falling back to `0`); add ARIA progressbar roles/labels and heuristic disclaimer text; test score boundaries, `null`, partial data, and stale results |
| **W5.3** | Charts | `missing` | None (`popup.html` / `popup.js` contain no charts for classification counts or 1–5 rating distribution) | Implement local SVG/CSS charts for classification counts (including `uncertain`), 1–5 rating distribution (with missing ratings shown separately), and potentially deceptive % using unique analyzed reviews as denominator; test empty, all-uncertain, and missing-rating cases |
| **W5.4** | In-page highlighting | `missing` | None (`content.js` only extracts reviews; `background.js` has no highlight messaging) | Implement opt-in in-page highlighting mapped to stable review IDs / validated DOM nodes (non-destructive badges/outlines with toggle/reset, bounded observer for lazy loading/SPA navigation, cleanup on disable/page change); test matching, rerendering, stale responses, and unsupported sites |
| **W5.5** | Classification indicators | `partial` | `extension/popup.js` & `popup.css` (`.badge-suspicious`, `.badge-genuine`, `.badge-uncertain`) | Create shared presentation mapping used by both popup and in-page badges with consistent color + icon + text + ARIA labels; handle unknown/legacy labels safely; verify probabilistic wording and contrast |
| **W5.6** | Individual review cards | `partial` | `extension/popup.js:568-737` (`textContent` 120-char snippet, badge, confidence %, media/verified tags, `Why?` toggle) | Add expandable full-text toggle for long reviews; render unavailable confidence cleanly (avoid `0%`); clearly distinguish `false` vs `unknown` metadata; add DOM tests covering HTML/script-like strings, missing fields, long text, and ID matching |
| **W5.7** | Advanced filters | `partial` | `extension/popup.html` & `popup.js` (`All`, `With Photos/Videos`, `Suspicious`, `Genuine` mutually exclusive chips; sort toggle; visible count) | Support combinable AND filter groups (classification including `uncertain`, verified purchase, photo/video), Reset button, and non-mutating filtering with clear empty state; add DOM tests for combinations, reset, and rerender after new analysis |
| **W5.8** | Loading, errors and communication | `partial` | `extension/popup.js` & `background.js` (`idle`/`loading`/`error`/`results`, error codes, session cache) | Add in-flight duplicate request guard, request IDs + tab/URL identity checks to discard stale responses, bounded fetch timeout + safe retry, explicit `partial` UI state, and `chrome.runtime` message/sender validation; test mocked failures and local integration |

### Week 6: Validation, Evaluation, Benchmarks, Security, Deployment & Release

| Task ID | Task Name | Status | Existing Evidence | Missing / Remaining Work |
|---|---|---|---|---|
| **W6.1** | End-to-end validation | `partial` | `docs/E2E_CHECKLIST.md`, `tests/test_e2e_contract.py`, `tests/test_extension.py` | Build repeatable test matrix for Amazon India, Flipkart, and Meesho (extraction, API, score, charts, cards, filters, highlighting, SPA, offline, partial data) using browser automation + recorded manual Chrome unpacked checks |
| **W6.2** | Held-out model evaluation | `partial` | `ml/evaluate.py`, `models/reports/test_metrics.json`, `confusion_matrix.png`, `roc_curve.png` (run only on 12-row synthetic `test.csv`) | Obtain/use an actual labeled dataset; audit duplicates and leakage with group-aware splits; keep held-out test set untouched by tuning/calibration; report uncertain-category coverage separately; regenerate real metrics & plots |
| **W6.3** | Cross-platform generalization | `missing` | None | Build evaluation harness and test on independent labeled cross-platform review samples (kept separate from training), or perform qualitative smoke testing if labels are unavailable |
| **W6.4** | API performance benchmarks | `partial` | `tests/test_api.py::test_latency_50_reviews_under_2_seconds` (`TestClient`); `processing_ms` in `/analyze` | Create reproducible benchmark script for batch sizes `1`, `10`, `25`, `50`, `200` (warm/cold, concurrency, p50/p95, throughput, hardware metadata) separating network/extraction from backend inference |
| **W6.5** | Security and privacy review | `partial` | `popup.js` uses `textContent`; `api/schemas.py` enforces lengths/limits; on-demand injection in `manifest.json` | Narrow `host_permissions` from `https://*/*` to supported sites + configured backend; validate `sender.id` in `background.js`; review `allow_credentials=True` CORS setting; add rate/abuse controls, dependency vulnerability checks, and security checklist |
| **W6.6** | Backend deployment | `missing` | Local `uvicorn api.main:app` only | Select low-cost Python hosting with user approval, prepare dependency lock/start command/env example/dev-vs-prod config, deploy over HTTPS with restricted CORS, and verify `/health` + `/analyze` |
| **W6.7** | Chrome Web Store preparation | `missing` | `extension/manifest.json` (`0.1.0`), icons (`16,48,128`), `extension/README.md` | Audit release manifest/permissions/production URL, build clean extension ZIP, verify unpacked install, draft store listing/permission justifications/privacy policy, capture real screenshots (user handles account/fees/submission) |
| **W6.8** | Final documentation and release gate | `partial` | `README.md`, `extension/README.md`, `docs/E2E_CHECKLIST.md`, `PRD.md`, `IMPLEMENTATION_STATUS.md` | Update `README.md` with final architecture, API schema, benchmarks, site matrix, deployment; generate architecture & DFD diagrams matching actual code; prepare report/presentation/demo evidence; reconcile all 24 tasks in `IMPLEMENTATION_STATUS.md` |
