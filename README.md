# ReviewLens

ReviewLens is a Manifest V3 Chrome extension and FastAPI + scikit-learn service that analyzes visible product reviews on supported Indian e-commerce pages (Amazon India, Flipkart, and Meesho) for linguistic deception signals, near-duplicate clusters, metadata indicators, and aggregate review reliability.

> **Important Heuristic Disclaimer:** Predictions and the `0–100` Product Genuineness Score (`1.0.0-provisional`) are **statistical and heuristic estimates** based solely on observed review text and visible metadata—never definitive proof of product authenticity or misconduct by any seller or reviewer.

---

## 1. Repository Architecture

```text
ReviewLens/
├── api/
│   ├── main.py                      # FastAPI app (/, /health, /ready, /analyze), CORS, body limit, rate limiter
│   └── schemas.py                   # Pydantic v2 request/response schemas & bounds
├── ml/
│   ├── config.py                    # Paths, thresholds, provisional weights, env/CORS/rate-limit config
│   ├── data.py                      # Ingestion, duplicate/short filtering, group-aware & stratified splitting
│   ├── preprocess.py                # Unicode/URL/HTML cleaning & NLTK normalization (negations preserved)
│   ├── features.py                  # Word (1,2) + Char (3,5) TF-IDF + 15 scaled stylometric features
│   ├── train.py                     # Multi-model comparison, tuning, CV probability calibration
│   ├── evaluate.py                  # Held-out test evaluation, leakage audit, PNG/JSON/MD reports
│   ├── explain.py                   # Calibrated uncertainty band, OOD checks, deterministic reason codes
│   ├── reliability.py               # Near-duplicates, bursts, rating skew, promo wording, specificity, metadata
│   ├── scoring.py                   # 0-100 multi-factor heuristic Product Genuineness Score
│   ├── cross_platform.py            # Unlabeled qualitative smoke & labeled cross-platform eval harness
│   └── predict.py                   # Thread-safe ModelService inference orchestrator
├── models/
│   ├── model.joblib                 # Serialized sklearn Pipeline (gitignored locally; bundled on Vercel)
│   ├── features.joblib              # Feature union artifact
│   ├── metrics.json                 # Training/validation metadata
│   └── reports/                     # Evaluation, cross-platform, and benchmark JSON/Markdown/PNG reports
├── extension/
│   ├── manifest.json                # MV3 manifest (activeTab, scripting, storage; HTTPS host_permissions)
│   ├── config.js                    # Environments (production/development), label bands, presentation mapping
│   ├── content.js                   # On-demand extraction adapters + opt-in in-page highlighter
│   ├── background.js                # MV3 service worker (URL/sender validation, HTTPS guard, retry/timeout)
│   ├── popup.html / popup.css / popup.js # Responsive dashboard, SVG/CSS charts, cards, AND filters
│   ├── icons/                       # 16x16, 48x48, 128x128 PNG icons
│   └── test/                        # Local HTML fixtures (excluded from CWS release ZIP)
├── scripts/
│   ├── benchmark_analyze.py         # Before/after /analyze CPU & HTTP latency profiler
│   ├── package_extension.py         # Chrome Web Store ZIP builder & release auditor
│   └── setup_nltk.py                # NLTK corpus helper
├── docs/
│   ├── ARCHITECTURE_AND_DFD.md      # Mermaid architecture, Context/Level-1 DFDs & sequence diagrams
│   ├── CHROME_WEB_STORE_LISTING.md  # Store listing copy, permission justifications, screenshot steps
│   ├── DEPLOYMENT.md                # Vercel Hobby production setup & verification results
│   ├── E2E_CHECKLIST.md             # Interactive Chrome verification checklist
│   ├── E2E_TEST_MATRIX.md           # Repeatable 3-platform E2E matrix
│   ├── FINAL_REPORT_AND_DEMO.md     # Report evidence index, slide outline & live demo script
│   ├── PRIVACY_POLICY.md            # Data-flow-matched privacy policy (Chrome Web Store Limited Use)
│   └── SECURITY_CHECKLIST.md        # Security/privacy audit controls & open production risks
├── tests/                           # Automated unit, contract, E2E matrix, security & deployment tests
├── pyproject.toml                   # Python 3.13 Vercel runtime manifest & FastAPI entrypoint
├── vercel.json                      # Vercel `bom1` (Mumbai) function region & exclusion rules
├── .vercelignore                    # Vercel allowlist/exclusions (bundles models & runtime nltk_data)
├── requirements.txt                 # Full local development & training dependencies
├── requirements-prod.txt            # Pinned 20-package container runtime lockfile
├── Dockerfile / render.yaml         # Optional container deployment templates
└── IMPLEMENTATION_STATUS.md         # Complete 24-task (`W4.1–W6.8`) status matrix & evidence log
```

See [docs/ARCHITECTURE_AND_DFD.md](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/docs/ARCHITECTURE_AND_DFD.md) for source Mermaid architecture and Data Flow Diagrams matching the implemented codebase.

---

## 2. Local Setup & Usage

### Prerequisites
- Python **3.13** (repo also compatible with 3.11+ syntax)
- Node.js **24+** (for running JS/DOM extension tests)
- Google Chrome (Manifest V3 compatible)

### Installation (Windows PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install beautifulsoup4 pillow httpx
python -m ml.config
```

*(On Linux/macOS with GNU Make: `make install` installs `requirements.txt` and NLTK resources.)*

### Training, Evaluation & Local Backend
```powershell
# Train calibrated classifier and save models/model.joblib
python -m ml.train

# Run reproducible held-out evaluation report
python -m ml.evaluate --seed 42

# Start local development FastAPI server
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

### Loading in Chrome or Brave (Personal / Local Use — No Store Publication Required)
ReviewLens works directly as an unpacked Manifest V3 extension in **Brave** (`brave://extensions`) and Chrome (`chrome://extensions`) without publishing to the Chrome Web Store. See the step-by-step [docs/BRAVE_SETUP_AND_USER_GUIDE.md](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/docs/BRAVE_SETUP_AND_USER_GUIDE.md) for installing, updating, switching cloud vs local mode, and using every feature.

### Switching Extension Between Production & Local Dev
- **Production default ([extension/config.js](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/extension/config.js)):** `ACTIVE_ENV = "production"` points to **`https://reviewlens-api.vercel.app`**.
- **Local testing:** Temporarily set `ACTIVE_ENV = "development"` in `extension/config.js` and add `"http://localhost:8000/*"` to `extension/manifest.json` `host_permissions` (remember to revert before packaging a release).

---

## 3. FastAPI Contract & Endpoints

Interactive OpenAPI docs when running locally: `http://127.0.0.1:8000/docs`.

- **`GET /`** → Non-sensitive service info (`service`, `status`, `environment`, `model_version`, `endpoints`).
- **`GET /health`** → `HealthResponse`: `status` (`"ok"` | `"degraded"`), `model_version` (`"0.1.0"`), `model_loaded` (`bool`), `environment`, `model_artifact_bytes`.
- **`GET /ready`** → HTTP `200` when `ModelService` is loaded, HTTP `503` when model artifact is unavailable.
- **`POST /analyze`** → Accepts `AnalyzeRequest`:
  - `page_url` (`Optional[str]`, max `2048` chars; query/hash/credentials stripped in worker & logs)
  - `reviews` (`List[ReviewIn]`, **`1..200` items**; each `id <= 128`, `text` `1..5000` non-empty chars, optional `rating` `1.0..5.0`, ISO `date <= 64`, `verified_purchase`, `has_images`, `has_video`)
  - `seller_info` (optional dict or rating, bounded key count & payload size)
  - `available_total` (`Optional[int]`, `0..10_000_000`)
- **`POST /analyze` Response (`AnalyzeResponse`):**
  - `results`: per-review `id`, `label` (`"genuine"` | `"suspicious"` | `"uncertain"`), `predicted_class`, calibrated `confidence`, `uncertainty_reason`, `calibration_status`, `feature_attribution_status`, `model_version`, and structured `reasons` (`type`, `text`, `weight`, `reason_code`, `evidence_source`, `attribution_available`).
  - `summary`: `total`, `analyzed_count`, `excluded_count`, `available_total`, `suspicious_count`, `suspicious_pct`, `reliability_score`, `reliability_label`, `product_genuineness_score` (`0–100` or `null`), `product_genuineness_label`, `product_score_breakdown`, `near_duplicate_count`/`groups`/`matches`, `signals` (`rating_distribution`, `review_bursts`, `repeated_promotional_wording`, `review_specificity`), `metadata_summary`, `volume_risk`, `seller_confidence`, `insights`, and `summary_explanations`.
  - `processing_ms`: server inference duration.
- **Guardrail HTTP Codes:** `413` (`> 1,500,000` bytes payload), `422` (Pydantic validation failure), `429` (`SlidingWindowRateLimiter` exceeded with `Retry-After`), `503` (missing model artifact).

---

## 4. Model Pipeline, Calibration & Scoring Limitations

### ML Feature & Classification Pipeline
1. **Text Normalization (`ml/preprocess.py`):** NFKC normalization, lowercasing, HTML/URL stripping, regex word tokenization retaining `NEGATION_WORDS` (`not`, `no`, `never`, `don't`, etc.), and WordNet lemmatization.
2. **Hybrid Features (`ml/features.py`):** Word TF-IDF `(1,2)`-grams (`max_features=10000`) + Character TF-IDF `(3,5)`-grams (`max_features=10000`) + 15 scaled stylometric features (`word_count`, `char_count`, `avg_word_length`, `exclamation_count`, punctuation/uppercase/pronoun ratios, `superlative_count`, `lexical_diversity`, `repeated_word_ratio`, `digit_ratio`, `sentence_count`, `avg_sentence_length`).
3. **Uncertainty & OOD Gating (`ml/explain.py`):** Probabilities inside `[0.45, 0.55]`, short blurbs (`< 3` words or `< 14` chars), or out-of-domain vocabulary coverage (`< 10%` known tokens) output `"uncertain"` with explicit `uncertainty_reason`.

### Known Limitations (Do Not Overstate)
- **Dataset & Held-Out Scope:** The bundled `data/raw/sample_reviews.csv` (`124` template rows -> `96/12/12` `train/val/test`) achieves `1.0000` accuracy / macro-F1 / ROC-AUC on that synthetic split ([evaluation_report.md](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/models/reports/evaluation_report.md)), but split audit flags `small_held_out_test_set`, `no_product_or_reviewer_group_column`, and `near_duplicate_or_template_similarity_across_splits`. Cross-platform accuracy across real retail datasets cannot be measured without external credibly labeled reviews ([cross_platform_report.md](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/models/reports/cross_platform_report.md)).
- **Provisional Scoring Weights:** Multi-factor weights in `ml/scoring.py` (`1.0.0-provisional`: `model_authenticity=0.55`, `near_duplicate_independence=0.15`, `review_specificity=0.12`, `rating_distribution=0.10`, `review_bursts=0.08`) are transparent heuristic priors, not empirically calibrated probabilities.
- **Volume & Coverage Caps:** `< 3` unique usable reviews suppress `product_genuineness_score` (`null` / `Unavailable`); `< 5` usable reviews cap score at `75.0`; partial extraction (`coverage_ratio < 0.50` when advertised `>= 10`) attaches qualification warnings.

---

## 5. Supported Websites Status

| Platform | Selector / Adapter Mode | Automated Fixture Support | Live Browser Status |
| :--- | :--- | :--- | :--- |
| **Amazon India** (`https://*.amazon.in/*`) | `extractAmazonReviews` + JSON-LD/microdata first | **Verified** (`fixture_amazon_in.html` in `test_w6_1_e2e_matrix.py`) | **Manual interactive check pending** (anti-bot/DOM drift possible) |
| **Flipkart** (`https://*.flipkart.com/*`) | `extractFlipkartReviews` + JSON-LD/microdata first | **Verified** (`fixture_flipkart.html` in `test_w6_1_e2e_matrix.py`) | **Manual interactive check pending** |
| **Meesho** (`https://*.meesho.com/*`) | `extractMeeshoReviews` + JSON-LD/microdata first | **Verified** (`fixture_meesho.html` in `test_w6_1_e2e_matrix.py`) | **Manual interactive check pending** |
| **Generic Schema / Microdata** | `extractFromSchema` -> semantic -> sibling fallback | **Verified** (`sample_reviews.html`, `fixture_missing_and_duplicates.html`) | Supported via `activeTab` when user explicitly invokes popup |

---

## 6. Automated Tests & Performance Benchmarks

### Test Suite
```powershell
pytest -v
```
- **Latest verified full run (post-W6.7):** **`192 passed in 51.27s`** (`0` failed, `0` skipped) covering ML pipeline, API contracts, security bounds, Vercel deployment checks, CWS ZIP packaging, Node/DOM component suites, live ephemeral FastAPI E2E matrix, and Chromium Blink DOM rendering.

### Local CPU Benchmarks ([models/reports/benchmark_report.md](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/models/reports/benchmark_report.md), Windows 10, Intel 8 logical cores, 15.74 GB RAM)
- **Before vs After Vectorization & Context Caching (`ModelService.analyze` p50):**
  - `1` review: `38.86 ms` → **`5.72 ms`** (`6.79x` speedup)
  - `10` reviews: `298.98 ms` → **`16.52 ms`** (`18.10x` speedup)
  - `25` reviews: `733.67 ms` → **`29.92 ms`** (`24.52x` speedup)
  - `50` reviews: `1543.30 ms` → **`55.65 ms`** (`27.73x` speedup)
  - `200` reviews (max batch): `6069.06 ms` → **`271.84 ms`** (`22.33x` speedup; HTTP p50 **`346.90 ms`**, `0` errors)

### Live Production HTTPS Benchmarks (`https://reviewlens-api.vercel.app`, Vercel Hobby `bom1`)
- **`GET /health`:** `200 OK` in **`501.45 ms`** (first hit) / **`380.78 ms`** (warm)
- **`GET /ready`:** `200 OK` in **`371.66 ms`**
- **Warm `POST /analyze` (5 repetitions per batch):**
  - `10` reviews: HTTP p50 **`177.15 ms`** (max `208.36 ms`, server p50 `37.40 ms`)
  - `25` reviews: HTTP p50 **`227.59 ms`** (max `306.88 ms`, server p50 `76.55 ms`)
  - `50` reviews: HTTP p50 **`298.80 ms`** (max `455.90 ms`, server p50 `145.52 ms`)

---

## 7. Deployment & Chrome Web Store Packaging

- **Production Backend:** Live on Vercel Hobby at **`https://reviewlens-api.vercel.app`** (`bom1`, Python `3.13`, `78.32 MB` bundle). Full guide in [docs/DEPLOYMENT.md](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/docs/DEPLOYMENT.md).
- **Build Chrome Web Store ZIP (manifest at archive root, zero test/dev files):**
  ```powershell
  python scripts/package_extension.py
  ```
  Produces `dist/reviewlens-extension-v0.1.0.zip` (`60,909` bytes) and `dist/store_assets/store_icon_128.png`. See [docs/CHROME_WEB_STORE_LISTING.md](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/docs/CHROME_WEB_STORE_LISTING.md) and [docs/PRIVACY_POLICY.md](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/docs/PRIVACY_POLICY.md).
- **Demo & Final Report Assets:** See [docs/FINAL_REPORT_AND_DEMO.md](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/docs/FINAL_REPORT_AND_DEMO.md).
