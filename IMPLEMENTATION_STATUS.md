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
| **W4.7** | Low-review-count warning | `tested` | `ml/config.py` (`MIN_REVIEWS_FOR_RELIABILITY=5`, `LOW_REVIEW_MODERATE_THRESHOLD=10`, `PARTIAL_EXTRACTION_MIN_COVERAGE_RATIO=0.50`, `PARTIAL_EXTRACTION_MIN_ADVERTISED_COUNT=10`); `ml/reliability.py` (`_partition_usable_reviews` excluding duplicate extraction artifacts & invalid items, `_compute_volume_risk` returning `analyzed_count`, `excluded_count`, `available_total`, `coverage_ratio`, `is_partial_extraction`, `score_status`, `warning_code`, and plain-language `warning` distinguishing partial extraction from low total review count); `ml/scoring.py` (`partial_extraction_qualification` & `<3` suppression); `ml/predict.py`, `api/schemas.py`, `api/main.py` (`AnalyzeRequest.available_total`, `Summary.analyzed_count`, `excluded_count`, `available_total`); `extension/content.js` (`extractAvailableTotalReviewCount`), `extension/background.js`, `extension/popup.js`; `tests/test_w4_7_volume.py`, `tests/test_reliability.py`, `tests/test_predict.py` (`pytest -v`: 148 passed) | Complete; live product page `available_total` extraction depends on visible DOM count selectors and stays `null` when unavailable |
| **W4.8** | Explainable results | `tested` | `ml/explain.py` (`check_feature_attribution_support`, `_extract_language_reason`, `_extract_style_reasons`, `explain_review`, `explain_prediction` returning stable `reason_code`, `evidence_source`, `attribution_available`, `feature_attribution_status`, explicit `UNCERTAIN_*` surfacing, and non-definitive wording without raw feature leaks); `ml/reliability.py` (`build_summary_explanations` returning deterministic `summary_explanations` separating `model_prediction`, `observed_signal`, `uncertainty`, `missing_evidence`, `metadata`, and `volume_coverage`); `ml/predict.py` & `api/schemas.py` (`ReasonOut.reason_code`, `evidence_source`, `attribution_available`, `ReviewResult.feature_attribution_status`, `Summary.summary_explanations`); `tests/test_w4_8_explainability.py`, `tests/test_explain.py`, `tests/test_predict.py`, `tests/test_api.py` (including Week 4 E2E fixture extraction -> `/analyze` -> score & explanation integration across Amazon India, Flipkart, Meesho, and missing/duplicate fixtures; `pytest -v`: 152 passed) | Complete for all eight Week 4 tasks (`W4.1–W4.8`); live Chrome UI rendering of structured explanations/charts proceeds in Week 5 (`W5.1–W5.8`) |

### Week 5: Extension UI, Charts, Highlighting, Filtering & Messaging

| Task ID | Task Name | Status | Existing Evidence | Missing / Remaining Work |
|---|---|---|---|---|
| **W5.1** | Popup dashboard | `tested` (Node/DOM) / `partial` (live Chrome viewport) | `extension/popup.html` (semantic landmarks `banner`, `main`, `contentinfo`, `#product-context` strip, `#analysis-status-pill` & `#analysis-status-text` live regions, `role="group"` chips with `aria-pressed`, `tabindex="0"` `#reviews-list`, local-only assets under MV3 CSP); `extension/popup.css` (responsive `clamp(380px, 100vw, 620px)` + `@media (max-width: 379px)` + `@media (min-width: 480px)`, `overflow-wrap: anywhere`, `:focus-visible`, WCAG AA contrast `#0369a1`/`#475569`/`#92400e`); `extension/popup.js` (decoupled pure helpers `deriveProductContext`, `sanitizeReviewSnippet`, `filterAndSortResults`, `buildDashboardViewModel`, `renderDashboard` using `textContent` with zero `innerHTML`, arrow-key chip navigation); `tests/test_w5_1_popup.py`, `tests/test_extension.py`, `tests/test_e2e_contract.py` (`pytest -v`: 155 passed) | Complete at markup/style/DOM-unit level; live Chrome browser visual check across real desktop window sizes remains manual |
| **W5.2** | Score visualization | `tested` (Node/DOM) / `partial` (live Chrome popup) | `extension/config.js` (`SCORE_LABEL_BANDS` `70`/`40`/`0` + `CACHE_TTL_MS`); `extension/popup.html` (`#score-progressbar[role="progressbar"]`, `#score-heuristic-note`, `#score-coverage-row`, `#score-breakdown-section`, `#score-components-list`, `#stale-cache-banner`); `extension/popup.css` (`.verdict-unavailable`, `.pill-unavailable`, `.stroke-muted`, `.gauge-muted`, `.score-unavailable`, `.score-components-list`, `.stale-cache-banner`); `extension/popup.js` (`resolveScoreBand`, `formatComponentRows`, `isCachedResultStale`, `buildDashboardViewModel`, `renderDashboard` showing `N/A` / `Unavailable` instead of `0` when suppressed, ARIA progress attributes, heuristic disclaimer, coverage chips, breakdown bars, and stale-cache detection); `tests/test_w5_2_score_viz.py`, `tests/test_extension.py`, `tests/test_e2e_contract.py` (`pytest -v`: 157 passed) | Complete at component/unit/Node-DOM level; live Chrome browser visual verification remains manual |
| **W5.3** | Charts | `tested` (Node/DOM & API fixture) / `partial` (live Chrome popup) | `extension/popup.html` (native SVG stacked bar `#classification-chart-svg` with `<title>`/`<desc>`, `#deceptive-share-pill`, `#classification-chart-legend`, `#classification-chart-summary`, `#rating-distribution-chart`, `#rating-missing-row`, `#rating-chart-summary`, zero remote scripts); `extension/popup.css` (`.charts-section`, `.chart-card`, `.rating-bar-row`, `.rating-missing-row`); `extension/popup.js` (`buildChartData` & `renderCharts` using unique analyzed reviews as denominator, tracking `suspicious`/`uncertain`/`genuine` counts & 1–5 star ratings + separate missing/unrated count, zero-division safe); `tests/test_w5_3_charts.py` (`pytest -v`: 159 passed) | Complete at component/API-fixture/Node-DOM level; live Chrome browser visual verification remains manual |
| **W5.4** | In-page highlighting | `tested` (Node/DOM) / `partial` (live Chrome page) | `extension/content.js` (`registerReviewDomElement`, `findMatchingReviewDomElement` using validated DOM references/IDs/normalized text instead of array index alone, `applyReviewHighlights`, `clearReviewHighlights` injecting non-destructive `.reviewlens-highlighted-suspicious` + `[data-reviewlens-badge="true"]` via `textContent` without duplicating badges or modifying review text, bounded `MutationObserver` for lazy loading, `popstate`/`hashchange`/URL-change SPA cleanup, stale-page rejection); `extension/background.js` (`HIGHLIGHT` & `CLEAR_HIGHLIGHTS` handlers with URL identity check & restricted-page guards); `extension/popup.html`, `popup.css`, `popup.js` (`#highlight-toggle-btn`, `#highlight-reset-btn`, `#highlight-status-text` opt-in controls); `tests/test_w5_4_highlighting.py` (`pytest -v`: 161 passed) | Complete at content-script/service-worker/Node-DOM level; live unpacked Chrome highlighting on live Amazon India, Flipkart, and Meesho pages remains manual |
| **W5.5** | Classification indicators | `tested` (Node/DOM) / `partial` (live Chrome popup/page) | `extension/config.js` (`CLASSIFICATION_PRESENTATION`, `CLASSIFICATION_ALIASES`, `getClassificationIndicator` mapping `genuine`/`suspicious`/`uncertain` + legacy `deceptive`/`fake`/`borderline` + unknown values safely with non-color icons `✓`/`⚠`/`?`, probabilistic labels `Genuine-looking`/`Potentially Deceptive`/`Uncertain`, WCAG AAA contrast colors, and ARIA descriptions); `extension/popup.js` (`resolvePopupClassification`, `renderReviewsList` `role="status"` badges); `extension/popup.css` (`.badge-suspicious`, `.badge-genuine`, `.badge-uncertain`, `.badge-symbol`); `extension/content.js` (`resolveSharedClassificationIndicator`, `.reviewlens-inline-badge`, `tabindex="0"`, `focus-visible`); `extension/background.js` (injecting `["config.js", "content.js"]`); `tests/test_w5_5_indicators.py` (`pytest -v`: 163 passed) | Complete at shared presentation mapping and Node/DOM level; live Chrome visual contrast inspection remains manual |
| **W5.6** | Individual review cards | `tested` (Node/DOM) / `partial` (live Chrome popup) | `extension/popup.js` (`scrubPersonalIdentifiers` redacting emails/phones and omitting PII fields, `sanitizeReviewSnippet`, `describeReviewMetadata` distinguishing `true`/`false`/`unknown` for photo/video and verified purchase, `renderReviewsList` setting `data-review-id`, matching metadata strictly by `r.id`, rendering `"Confidence unavailable"` when `confidence == null` or `calibration_status === "unavailable"`, expandable `Show full text ▾` / `Show less ▴` toggle with `aria-expanded`/`aria-controls`, and `Why? ▾` reasons toggle via `textContent`); `extension/popup.css` (`.badge-meta-false`, `.badge-meta-unknown`, `.card-actions-row`, `.text-expand-toggle`); `tests/test_w5_6_cards.py` (`pytest -v`: 164 passed) | Complete at Node/DOM level; live Chrome popup card visual verification remains manual |
| **W5.7** | Advanced filters | `tested` (Node/DOM) / `partial` (live Chrome popup) | `extension/popup.html` (`.filter-chips` quick presets retained + `.advanced-filters` AND controls `#filter-classification` including `uncertain`, `#filter-verified`, `#filter-media` keeping `false` vs `unknown` distinct, `#active-filters-summary`, `#reset-filters-btn`, `#reviews-empty-actions` / `#empty-reset-filters-btn`); `extension/popup.css` (`.advanced-filters-grid`, `.filter-select`, `.btn-reset-filters`, `.btn-empty-reset`, responsive `@media (max-width: 379px)` stack); `extension/popup.js` (`DEFAULT_FILTERS`, `normalizeFilters`, `getPresetChipKey`, `describeActiveFilters`, `syncFilterControls`, non-mutating `filterAndSortResults` with AND group intersection, descriptive empty-filter state + reset handlers, rerender sync on new analysis); `tests/test_w5_7_filters.py` (`pytest -v`: 166 passed) | Complete at Node/DOM level; live Chrome popup filter UX verification remains manual |
| **W5.8** | Loading, errors and communication | `tested` (Node/DOM & local FastAPI HTTP) / `partial` (live Chrome extension) | `extension/config.js` (`REQUEST_TIMEOUT_MS`, `HEALTH_TIMEOUT_MS`, `MAX_TRANSIENT_RETRIES`, `RETRY_BACKOFF_MS`, `SW_WAKEUP_RETRY_DELAY_MS`); `extension/popup.html` (`#app-container[data-ui-state]`, `#partial-state-banner` / `#partial-state-text`); `extension/popup.css` (`.status-success`, `.status-partial`, `.partial-state-banner`); `extension/background.js` (`validateRuntimeMessage` verifying sender ID/origin & message shape, `classifyPageUrl` handling `RESTRICTED_PAGE` & `UNSUPPORTED_PAGE`, `fetchWithTimeoutAndRetry` bounded `AbortController` timeouts + single safe retry on `502`/`503`/`504`/network/abort without retrying `422`, `validateAnalyzeApiResponse` guarding malformed JSON/schemas, `requestId`/`tabId`/`url` echo + `STALE_PAGE_CONTEXT` checks, `PING` handler); `extension/popup.js` (explicit `idle`/`loading`/`success`/`partial`/`error` lifecycle states, `computePartialStatus`, `validateAnalyzePayload`, in-flight duplicate-request guard + disabled action buttons, `sendRuntimeMessageWithRecovery` MV3 service-worker wakeup retry, `isResponseStale` discarding mismatched `requestId`/`tabId`/page identity); `tests/test_w5_8_communication.py` (mocked failures + live ephemeral `uvicorn` FastAPI `/health` & `/analyze` HTTP integration; full `pytest -v`: 170 passed) | Complete at service-worker/popup-controller/Node-DOM and local FastAPI HTTP integration levels; live Chrome extension SW suspension & UI manual check remains manual |

### Week 6: Validation, Evaluation, Benchmarks, Security, Deployment & Release

| Task ID | Task Name | Status | Existing Evidence | Missing / Remaining Work |
|---|---|---|---|---|
| **W6.1** | End-to-end validation | `tested` (automated matrix & headless Chrome Blink) / `partial` (live interactive Chrome) | `docs/E2E_TEST_MATRIX.md`, `docs/E2E_CHECKLIST.md`, `tests/test_w6_1_e2e_matrix.py` (repeatable end-to-end matrix `MX-01`–`MX-10` covering Amazon India, Flipkart, Meesho, scored 12-review page, partial data/duplicates, unsupported/restricted pages, missing reviews, SPA navigation + lazy observer, offline backend `SERVER_OFFLINE`, and headless Chrome `158.0.8127.108` DOM rendering over live ephemeral `uvicorn` FastAPI; `pytest -v`: 172 passed) | Live interactive unpacked Chrome checks (`MX-LIVE-01`–`MX-LIVE-04` on live `amazon.in`, `flipkart.com`, `meesho.com` pages and interactive toolbar popup) remain manual and are explicitly marked `UNTESTED` in `docs/E2E_TEST_MATRIX.md` |
| **W6.2** | Held-out model evaluation | `tested` (pipeline & 12-row repo split) / `partial` (external real-world dataset pending) | `ml/data.py` (`load_raw` preserving group IDs, normalized duplicate deduplication, `split_dataset` with `StratifiedGroupKFold`/`GroupShuffleSplit` group-aware splitting when product/reviewer columns exist, `audit_dataset_and_splits`); `ml/evaluate.py` & `ml/config.py` (fixed-seed reproducible `evaluate`, macro precision/recall/F1, ROC-AUC via `predict_proba`, separate `evaluate_uncertain_coverage`, `write_markdown_evaluation_report`, `--allow-pending`); regenerated `models/reports/test_metrics.json`, `models/reports/evaluation_report.md`, `confusion_matrix.png`, `roc_curve.png` on `data/raw/sample_reviews.csv` (`96/12/12`, `Accuracy=1.0`, `Macro-F1=1.0`, `ROC-AUC=1.0`, `Uncertain=0/12`, with audit flagging `near_duplicate_or_template_similarity_across_splits: 12` & `unavailable_no_group_column`); `tests/test_w6_2_evaluation.py` | Evaluation tooling & group-aware splits complete; real-world generalization evaluation requires supplying an external labeled dataset with disjoint product/reviewer groups |
| **W6.3** | Cross-platform generalization | `missing` | None | Build evaluation harness and test on independent labeled cross-platform review samples (kept separate from training), or perform qualitative smoke testing if labels are unavailable |
| **W6.4** | API performance benchmarks | `partial` | `tests/test_api.py::test_latency_50_reviews_under_2_seconds` (`TestClient`); `processing_ms` in `/analyze` | Create reproducible benchmark script for batch sizes `1`, `10`, `25`, `50`, `200` (warm/cold, concurrency, p50/p95, throughput, hardware metadata) separating network/extraction from backend inference |
| **W6.5** | Security and privacy review | `partial` | `popup.js` uses `textContent`; `api/schemas.py` enforces lengths/limits; on-demand injection in `manifest.json` | Narrow `host_permissions` from `https://*/*` to supported sites + configured backend; validate `sender.id` in `background.js`; review `allow_credentials=True` CORS setting; add rate/abuse controls, dependency vulnerability checks, and security checklist |
| **W6.6** | Backend deployment | `missing` | Local `uvicorn api.main:app` only | Select low-cost Python hosting with user approval, prepare dependency lock/start command/env example/dev-vs-prod config, deploy over HTTPS with restricted CORS, and verify `/health` + `/analyze` |
| **W6.7** | Chrome Web Store preparation | `missing` | `extension/manifest.json` (`0.1.0`), icons (`16,48,128`), `extension/README.md` | Audit release manifest/permissions/production URL, build clean extension ZIP, verify unpacked install, draft store listing/permission justifications/privacy policy, capture real screenshots (user handles account/fees/submission) |
| **W6.8** | Final documentation and release gate | `partial` | `README.md`, `extension/README.md`, `docs/E2E_CHECKLIST.md`, `PRD.md`, `IMPLEMENTATION_STATUS.md` | Update `README.md` with final architecture, API schema, benchmarks, site matrix, deployment; generate architecture & DFD diagrams matching actual code; prepare report/presentation/demo evidence; reconcile all 24 tasks in `IMPLEMENTATION_STATUS.md` |
