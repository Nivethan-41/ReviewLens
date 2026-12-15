# ReviewLens Implementation Status & Release Gate Reconciliation

**Reconciliation Date:** 2026-12-15  
**Repository Root:** `e:\Programming\MINIPROJECT-GRP2\ReviewLens`  
**Safe Rollback Point (Baseline Audit):** Git commit `6dd3072ba6a96a1518929ec71075ea06a3c1bef8` (`6dd3072 minor ui and scraping changes`, branch `main`, synced with `origin/main`).  
**Production Backend:** `https://reviewlens-api.vercel.app` (Vercel Hobby, `bom1` Mumbai, Python `3.13`, `78.32 MB` bundle)  
**Status Legend (Reconciled W6.8):** `pass` | `partial` | `blocked`  
*(Distinction preserved: implemented/automated tests passing vs manual browser checks, external datasets, and user-owned Chrome Web Store submission.)*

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
| **W4.1** | Site-specific extraction | `partial` | `extension/content.js` (`extractReviews` structured-data-first -> generic -> `extractAmazonReviews`/`extractFlipkartReviews`/`extractMeeshoReviews` -> sibling fallback; `extractReviewsWithObserver` bounded `MutationObserver`; `deduplicateAndFormat` using `null` for unknown values; `isElementVisible`; `normalizeReviewId` & email PII scrubbing); `extension/background.js` (`extractReviewsWithObserver` invocation); sanitized fixtures (`extension/test/sample_reviews.html`, `sample_indian_ecom.html`, `fixture_amazon_in.html`, `fixture_flipkart.html`, `fixture_meesho.html`, `fixture_missing_and_duplicates.html`, `fixture_unsupported.html`); `tests/test_extension.py` + `tests/test_w4_1_extraction.py` | **Fixture support passes** across all 7 HTML fixtures. **Manual check open:** live DOM extraction on real `amazon.in`, `flipkart.com`, and `meesho.com` pages in desktop Chrome |
| **W4.2** | Confidence and uncertain category | `partial` | `ml/config.py` (`UNCERTAIN_LOWER=0.45`, `UNCERTAIN_UPPER=0.55`, `MIN_WORDS_FOR_CONFIDENT_PREDICTION=3`, `MIN_CHARS_FOR_CONFIDENT_PREDICTION=14`, `OOD_MIN_KNOWN_WORD_TOKENS=1`, `OOD_MIN_VOCAB_COVERAGE=0.10`, `OOD_MIN_NORM_TOKENS_FOR_CHECK=3`); `ml/explain.py` (`inspect_calibration_status`, `assess_text_uncertainty`, `classify_with_uncertainty`); `ml/train.py` (`calibration_source="train_cv"`, `held_out_test_used_for_calibration=False`); `ml/predict.py` & `api/schemas.py` (`ReviewResult` additive `predicted_class`, `uncertainty_reason`, `calibration_status`, `model_version`); `tests/test_w4_2_confidence.py`, `tests/test_explain.py`, `tests/test_predict.py`, `tests/test_api.py` | Uncertainty/OOD logic & CV calibration pipeline **pass** in code/tests. **Dataset limitation:** `models/model.joblib` was calibrated on the 96-row `train.csv` / 12-row `val.csv` split from synthetic `sample_reviews.csv` (`test.csv` untouched) until retrained on a large real labeled dataset |
| **W4.3** | Near-duplicate detection | `pass` | `ml/config.py` (`NEAR_DUPLICATE_SIMILARITY_THRESHOLD=0.85`, `NEAR_DUPLICATE_MIN_CHARS=25`, `NEAR_DUPLICATE_MIN_WORDS=5`, `NEAR_DUPLICATE_MAX_BATCH_SIZE=200`); `ml/reliability.py` (`normalize_for_duplicate_check`, `identify_extraction_artifacts`, `detect_near_duplicates` using character `(3,5)`-gram `TfidfVectorizer` + normalized exact match + connected duplicate groups, excluding self-matches, short phrases, and duplicate extraction artifacts); `ml/predict.py` & `api/schemas.py` (`Summary.near_duplicate_count`, `near_duplicate_groups`, `near_duplicate_matches`); `tests/test_w4_3_duplicates.py`, `tests/test_reliability.py`, `tests/test_predict.py` | Complete for batch size <= 200 (cross-page persistent duplicate DB intentionally out of scope) |
| **W4.4** | Additional reliability signals | `pass` | `ml/config.py` (`MIN_RATINGS_FOR_SIGNAL=5`, `MIN_DATES_FOR_SIGNAL=5`, `MIN_REVIEWS_FOR_PROMO_SIGNAL=3`, `PROMO_PHRASE_REPEAT_MIN_REVIEWS=2`, `PROMO_WORDING_RATIO_THRESHOLD=0.30`, `MIN_REVIEWS_FOR_SPECIFICITY_SIGNAL=3`); `ml/reliability.py` (`analyze_rating_distribution`, `_parse_review_date_utc`, `analyze_review_bursts`, `analyze_repeated_promotional_wording`, `analyze_review_specificity`); `ml/predict.py` & `api/schemas.py` (`Summary.signals`); `tests/test_w4_4_signals.py`, `tests/test_reliability.py`, `tests/test_predict.py`, `tests/test_api.py` | Complete at batch level; heuristic indicators documented as non-proof |
| **W4.5** | Supporting metadata | `pass` | `ml/config.py` (`MEDIA_TRUST_PROB_MULTIPLIER=0.75`, `VERIFIED_PURCHASE_PROB_MULTIPLIER=0.90`, `METADATA_MIN_COMBINED_PROB_MULTIPLIER=0.70`, `MEDIA_REVIEW_WEIGHT=1.5`); `api/schemas.py` (`ReviewIn` `None`-preserving metadata, `Summary.metadata_summary`); `ml/reliability.py` (`normalize_bool_metadata`, `evaluate_seller_metadata`, `summarize_supporting_metadata`); `ml/explain.py`, `ml/predict.py`, `extension/background.js`; `tests/test_w4_5_metadata.py`, `tests/test_reliability.py`, `tests/test_predict.py`, `tests/test_api.py` | Complete; uses documented ratings only and omits reviewer PII |
| **W4.6** | Product Genuineness Score | `pass` | `ml/config.py` (`SCORING_VERSION="1.0.0-provisional"`, `PRODUCT_SCORE_MIN_REVIEWS=3`, `PRODUCT_SCORE_LOW_SAMPLE_CAP=75.0`, `PRODUCT_SCORE_WEIGHTS`); `ml/scoring.py` (`compute_product_genuineness_score`, `evaluate_weight_sensitivity`); `ml/reliability.py`, `ml/predict.py`, `api/schemas.py` (`Summary.product_score_breakdown`); `tests/test_w4_6_scoring.py`, `tests/test_reliability.py`, `tests/test_predict.py`, `tests/test_api.py` | Complete deterministic module; provisional weights explicitly labeled `1.0.0-provisional` |
| **W4.7** | Low-review-count warning | `pass` | `ml/config.py` (`MIN_REVIEWS_FOR_RELIABILITY=5`, `LOW_REVIEW_MODERATE_THRESHOLD=10`, `PARTIAL_EXTRACTION_MIN_COVERAGE_RATIO=0.50`, `PARTIAL_EXTRACTION_MIN_ADVERTISED_COUNT=10`); `ml/reliability.py` (`_partition_usable_reviews`, `_compute_volume_risk`); `ml/scoring.py`, `ml/predict.py`, `api/schemas.py`, `api/main.py` (`Summary.analyzed_count`, `excluded_count`, `available_total`); `extension/content.js` (`extractAvailableTotalReviewCount`), `extension/background.js`, `extension/popup.js`; `tests/test_w4_7_volume.py` | Complete; `available_total` stays `null` on pages without visible review counts |
| **W4.8** | Explainable results | `pass` | `ml/explain.py` (`check_feature_attribution_support`, `_extract_language_reason`, `_extract_style_reasons`, `explain_review`, `explain_prediction`); `ml/reliability.py` (`build_summary_explanations`); `ml/predict.py` & `api/schemas.py` (`ReasonOut`, `Summary.summary_explanations`); `tests/test_w4_8_explainability.py`, `tests/test_explain.py`, `tests/test_predict.py`, `tests/test_api.py` | Complete across unit tests and Week 4 extraction-to-API integration |

### Week 5: Extension UI, Charts, Highlighting, Filtering & Messaging

| Task ID | Task Name | Status | Existing Evidence | Missing / Remaining Work |
|---|---|---|---|---|
| **W5.1** | Popup dashboard | `partial` | `extension/popup.html`, `popup.css`, `popup.js` (semantic landmarks, responsive `380px–620px` layout, local MV3 CSP assets, decoupled `buildDashboardViewModel`/`renderDashboard` via `textContent`); `tests/test_w5_1_popup.py`, `tests/test_extension.py`, `tests/test_e2e_contract.py` | Automated DOM/CSS/headless Chromium check passes; interactive desktop Chrome viewport inspection remains manual |
| **W5.2** | Score visualization | `partial` | `extension/config.js` (`SCORE_LABEL_BANDS`), `extension/popup.html`/`popup.css`/`popup.js` (`#score-progressbar`, `N/A`/`Unavailable` null handling, heuristic disclaimer, breakdown bars, `isCachedResultStale`); `tests/test_w5_2_score_viz.py` | Automated DOM/boundary checks pass; interactive Chrome popup visual verification remains manual |
| **W5.3** | Charts | `partial` | `extension/popup.html`/`popup.css`/`popup.js` (`#classification-chart-svg`, `buildChartData`, `renderCharts`, 1–5 star bars + missing/unrated count, local SVG only); `tests/test_w5_3_charts.py` | Automated fixture/edge-case checks pass; interactive Chrome visual verification remains manual |
| **W5.4** | In-page highlighting | `partial` | `extension/content.js` (`registerReviewDomElement`, `findMatchingReviewDomElement`, `applyReviewHighlights`, `clearReviewHighlights`, bounded observer, SPA route cleanup), `extension/background.js`, `popup.js`; `tests/test_w5_4_highlighting.py` | Automated fixture matching/rerender/SPA/cleanup checks pass; interactive live retail DOM highlighting remains manual |
| **W5.5** | Classification indicators | `partial` | `extension/config.js` (`CLASSIFICATION_PRESENTATION`, `CLASSIFICATION_ALIASES`, `getClassificationIndicator`), `popup.js`/`popup.css`/`content.js` (`✓`/`⚠`/`?` icons, WCAG contrast, ARIA labels); `tests/test_w5_5_indicators.py` | Automated indicator/focus/contrast tests pass; live desktop browser visual audit remains manual |
| **W5.6** | Individual review cards | `partial` | `extension/popup.js`/`popup.css` (`scrubPersonalIdentifiers`, `describeReviewMetadata`, expandable text, `Why?` reasons toggle via `textContent`); `tests/test_w5_6_cards.py` | Automated XSS/PII/metadata/ID-matching checks pass; live Chrome popup card visual check remains manual |
| **W5.7** | Advanced filters | `partial` | `extension/popup.html`/`popup.css`/`popup.js` (`DEFAULT_FILTERS`, AND filter intersection, `unknown` distinction, empty-filter state + reset); `tests/test_w5_7_filters.py` | Automated filter/reset/rerender tests pass; interactive Chrome UX verification remains manual |
| **W5.8** | Loading, errors and communication | `partial` | `extension/config.js`, `extension/background.js` (`validateRuntimeMessage`, `classifyPageUrl`, `fetchWithTimeoutAndRetry`, `validateAnalyzeApiResponse`, `isAllowedBackendUrl`), `extension/popup.js` (explicit states, stale discard, SW wakeup); `tests/test_w5_8_communication.py` | Automated failure/retry/local HTTP & live Vercel HTTPS checks pass; live Chrome SW suspension manual check remains open |

### Week 6: Validation, Evaluation, Benchmarks, Security, Deployment & Release

| Task ID | Task Name | Status | Existing Evidence | Missing / Remaining Work |
|---|---|---|---|---|
| **W6.1** | End-to-end validation | `partial` | `docs/E2E_TEST_MATRIX.md`, `docs/E2E_CHECKLIST.md`, `tests/test_w6_1_e2e_matrix.py` (`MX-01`–`MX-10` verified against local FastAPI + live `https://reviewlens-api.vercel.app` + Chromium headless DOM) | Live unpacked Chrome scenarios (`MX-LIVE-01`–`MX-LIVE-04` on live `amazon.in`, `flipkart.com`, `meesho.com`) remain manual |
| **W6.2** | Held-out model evaluation | `partial` | `ml/data.py`, `ml/evaluate.py`, `ml/config.py`, `models/reports/test_metrics.json`, `evaluation_report.md`, `confusion_matrix.png`, `roc_curve.png` (`Accuracy=1.0`, `Macro-F1=1.0`, `ROC-AUC=1.0` on 12-row `test.csv`, audit warnings recorded); `tests/test_w6_2_evaluation.py` | Evaluation/leakage pipeline complete; real-world generalization requires an external labeled dataset with disjoint groups |
| **W6.3** | Cross-platform generalization | `partial` | `ml/cross_platform.py`, `models/reports/cross_platform_report.json` & `.md` (13 unlabeled disjoint local sandbox samples, `accuracy_measurable=False`); `tests/test_w6_3_cross_platform.py` | Harness complete; cross-platform accuracy requires external credibly labeled multi-platform dataset |
| **W6.4** | API performance benchmarks | `pass` | `scripts/benchmark_analyze.py`, `models/reports/benchmark_before.json`, `benchmark_after.json`, `benchmark_report.md` (`batch=50` `1543.3ms -> 55.65ms` [27.73x], `batch=200` HTTP p50 `346.9ms`); live Vercel `bom1` HTTP benchmarks (`10/25/50` p50 `177.15` / `227.59` / `298.80 ms`); `tests/test_w6_4_benchmarks.py` | Complete across both local CPU and live Vercel production HTTPS |
| **W6.5** | Security and privacy review | `partial` | `extension/manifest.json` (narrowed HTTPS `host_permissions`, CSP), `extension/background.js` (`validateRuntimeMessage`, `isAllowedBackendUrl`), `api/schemas.py`, `api/main.py` (CORS, `413` body limit, `422`, `429` proxy-IP-aware limiter, `_sanitize_url_for_log`, security headers), `docs/SECURITY_CHECKLIST.md`, `pip check` clean; `tests/test_w6_5_security.py` | Code/manifest/schema/negative tests pass; distributed WAF/Redis rate-limiting & `pip-audit` CVE scan remain open before public CWS scale |
| **W6.6** | Backend deployment | `partial` | Deployed `reviewlens-api` on **Vercel Hobby** (`bom1`, Python `3.13`, `78.32 MB`) at `https://reviewlens-api.vercel.app` (`dpl_6VwKDGVA5Gkrbc3t2ZtBqpPphMMK`); [pyproject.toml](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/pyproject.toml), [vercel.json](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/vercel.json), [.vercelignore](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/.vercelignore), `api/main.py` singleton/IP extraction, `ml/preprocess.py` bundled `nltk_data`, `extension/config.js` (`ACTIVE_ENV="production"`), `extension/manifest.json`, [docs/DEPLOYMENT.md](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/docs/DEPLOYMENT.md); `tests/test_w6_6_deployment.py` & live HTTPS/E2E matrix checks | Live API, benchmarks, CORS, and fixture-to-cloud E2E pass; interactive unpacked Chrome checks on live retail product pages remain manual |
| **W6.7** | Chrome Web Store preparation | `partial` | [scripts/package_extension.py](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/scripts/package_extension.py), `dist/reviewlens-extension-v0.1.0.zip` (`60,909 B`, manifest at root, zero test/dev/secret files), `dist/store_assets/store_icon_128.png`, headless Chrome `--load-extension` & `popup.html` check, [docs/CHROME_WEB_STORE_LISTING.md](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/docs/CHROME_WEB_STORE_LISTING.md), [docs/PRIVACY_POLICY.md](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/docs/PRIVACY_POLICY.md); `tests/test_w6_7_store_prep.py` | **Not published** — developer account registration (\$5.00 USD fee), HTTPS Privacy Policy hosting, 1–5 real desktop `1280x800` screenshots, and user approval/submission pending |
| **W6.8** | Final documentation and release gate | `pass` | Updated [README.md](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/README.md) (setup, architecture, API, model, scoring caveats, site matrix, benchmarks, deployment), [docs/ARCHITECTURE_AND_DFD.md](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/docs/ARCHITECTURE_AND_DFD.md) (Mermaid Context/Level-1 DFDs & sequence diagrams), [docs/FINAL_REPORT_AND_DEMO.md](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/docs/FINAL_REPORT_AND_DEMO.md) (report evidence index, 10-slide outline, demo script, screenshot/video notes), reconciled 24-task `IMPLEMENTATION_STATUS.md`, release ZIP rebuilt, and [tests/test_w6_8_docs_and_release_gate.py](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/tests/test_w6_8_docs_and_release_gate.py) | Complete across repository docs, diagrams, reconciliation, packaging, and final regression; remaining manual actions explicitly listed |
