# ReviewLens Backend Deployment Guide (W6.6 — Vercel Hobby Production)

**Deployment Status:** `DEPLOYED & VERIFIED LIVE` (Vercel Hobby Plan — $0, no paid add-ons)  
**Production URL:** `https://reviewlens-api.vercel.app`  
**Latest Deployment ID:** `dpl_6VwKDGVA5Gkrbc3t2ZtBqpPphMMK` (`https://reviewlens-g466r5w0n-nivethan-41s-projects.vercel.app`)  
**Vercel Region:** `bom1` (Mumbai, India `ap-south-1`)  
**Runtime / Bundle Size:** Python `3.13`, FastAPI ASGI (`api.main:app`), deployed bundle **`78.32 MB`**

---

## 1. Vercel Serverless Configuration & Bundle Optimization

- **Entrypoint & dependencies ([pyproject.toml](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/pyproject.toml)):**
  - `requires-python = ">=3.13,<3.14"`
  - `[tool.vercel] entrypoint = "api.main:app"`
  - Pinned minimal runtime dependencies (9 packages: `fastapi==0.136.1`, `joblib==1.5.3`, `nltk==3.10.4`, `numpy==2.4.4`, `pydantic==2.13.4`, `python-dateutil==2.9.0.post0`, `scikit-learn==1.8.0`, `scipy==1.17.1`, `uvicorn==0.46.0`).
  - Removed `pandas` (~61 MB), `jupyter`, `matplotlib`, `seaborn`, and `pytest` from runtime inference dependencies.
- **Function & Region Config ([vercel.json](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/vercel.json)):**
  - Single Hobby region pinned to **`"bom1"`** (Mumbai, India).
  - `excludeFiles` safety net excluding `data/**`, `tests/**`, `notebooks/**`, `docs/**`, `scripts/**`, `extension/**`.
- **Upload Allowlist / Exclusions ([.vercelignore](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/.vercelignore)):**
  - Uploads **61 files (`12,115,936` bytes total source + artifacts)**: `api/*.py`, runtime `ml/*.py`, `pyproject.toml`, `vercel.json`, `models/model.joblib` (`972,627 B`), `models/features.joblib` (`30,721 B`), and bundled `nltk_data/` (`corpora/stopwords` + `corpora/wordnet.zip`, `10.4 MB` — overriding `.gitignore` so zero cold-start NLTK downloads or `/tmp` permission rejections occur).
  - Excludes `data/`, `tests/`, `notebooks/`, `docs/`, `scripts/`, `extension/`, `ml/train.py`, `ml/evaluate.py`, `ml/data.py`, `ml/cross_platform.py`, `.env*`, and `requirements*.txt`.
- **Serverless Cold-Start & Memory Optimization ([api/main.py](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/api/main.py), [ml/preprocess.py](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/ml/preprocess.py)):**
  - Module-level `_CACHED_MODEL_SERVICE` singleton + thread-safe `_ensure_model_initialized()` ensures `models/model.joblib` loads once per warm container across `lifespan`, `GET /`, `GET /health`, `GET /ready`, and `POST /analyze`.
  - No model retraining occurs during API requests.

---

## 2. Production Environment Variables (Non-Secret)

Configured on Vercel (`production` environment for project `reviewlens-api`):

- `REVIEWLENS_ENV=production`
- `REVIEWLENS_RATE_LIMIT_MAX_REQUESTS=60`
- `REVIEWLENS_RATE_LIMIT_WINDOW_SECONDS=60`
- `REVIEWLENS_MAX_REQUEST_BODY_BYTES=1500000`
- `REVIEWLENS_CORS_ORIGIN_REGEX=^chrome-extension://[a-z]{32}$`
- `REVIEWLENS_CORS_ORIGINS` is intentionally unset in production (localhost CORS defaults omitted).

*(Docker / Render container artifacts `Dockerfile`, `render.yaml`, `requirements-prod.txt`, `.env.example` remain intact as optional portable container backups.)*

---

## 3. Live Production API Verification & Latency Benchmarks (2026-12-15)

Measured directly over HTTPS against `https://reviewlens-api.vercel.app` (`bom1`, Python `3.13`):

| Endpoint / Test | HTTP Status | Measured HTTP Latency | Server `processing_ms` | Notes |
|---|---|---|---|---|
| `GET /health` (first hit) | `200` | `501.45 ms` | — | `status: "ok"`, `model_loaded: true`, `environment: "production"`, `model_artifact_bytes: 972627` |
| `GET /` | `200` | `412.63 ms` | — | Service info & endpoint list |
| `GET /health` (warm) | `200` | `380.78 ms` | — | Warm container hit |
| `GET /ready` | `200` | `371.66 ms` | — | Readiness probe passed |
| `POST /analyze` (10 reviews, first POST) | `200` | `586.28 ms` | `55.65 ms` | `analyzed_count: 10`, `reliability_score: 64`, `product_genuineness_score: 65.1`, `calibration_status: "calibrated"` |
| `POST /analyze` empty list | `422` | `141.82 ms` | — | Pydantic `min_length=1` validation |
| `POST /analyze` rating `9` | `422` | `135.65 ms` | — | Pydantic `le=5.0` validation |
| `POST /analyze` `201` reviews | `422` | `181.16 ms` | — | Pydantic `max_length=200` batch cap |
| `POST /analyze` `>1.5 MB` body | `413` | — | — | Body limit rejected (`1500000` bytes cap) |
| `OPTIONS /analyze` (Chrome extension Origin) | `200` | — | — | Echoed `chrome-extension://abcdefghijklmnopqrstuvwxyzabcdef` |
| `GET /health` (`https://evil.example` Origin) | `200` | — | — | `Access-Control-Allow-Origin` omitted |

### Warm `POST /analyze` Benchmarks (5 repetitions per batch size)

| Batch Size | Statuses | HTTP p50 (ms) | HTTP max (ms) | Server `processing_ms` p50 |
|---|---|---|---|---|
| **10 reviews** | `5/5 HTTP 200` | `177.15 ms` | — | `37.40 ms` |
| **25 reviews** | `5/5 HTTP 200` | `227.59 ms` | — | `76.55 ms` |
| **50 reviews** | `5/5 HTTP 200` | `298.80 ms` | — | `145.52 ms` |

> **Cold-start note:** Note that `GET /health` (first hit `501.45 ms`) warmed the newly deployed `bom1` container right before `POST /analyze`; completely idle containers after extended inactivity can experience multi-second cold starts, so the extension sets `REQUEST_TIMEOUT_MS = 20000` (`20s`), `HEALTH_TIMEOUT_MS = 10000` (`10s`), and `MAX_TRANSIENT_RETRIES = 2`.

---

## 4. Chrome Extension Production Configuration & Manual Live E2E Steps

- **[extension/config.js](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/extension/config.js):** `ACTIVE_ENV = "production"`, `ENVIRONMENTS.production.API_BASE_URL = "https://reviewlens-api.vercel.app"`, `ENVIRONMENTS.development.API_BASE_URL = "http://localhost:8000"` preserved.
- **[extension/manifest.json](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/extension/manifest.json):** `host_permissions` restricted strictly to `https://reviewlens-api.vercel.app/*`, `https://*.amazon.in/*`, `https://*.flipkart.com/*`, and `https://*.meesho.com/*`.
- **[extension/background.js](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/extension/background.js):** `isAllowedBackendUrl` enforces HTTPS in production, logs no review text, and preserves MV3 service worker timeout/retry recovery.

### Automated Live-Backend E2E Check (Fixtures → Live Vercel HTTPS)
Executed all E2E site cases against `https://reviewlens-api.vercel.app`:
- Amazon India fixture (`mx01`): `apiSuccess=True`, `analyzed=2`, `uiStatus='partial'`, `hl1=1`, `cleared=True`
- Flipkart fixture (`mx02`): `apiSuccess=True`, `analyzed=2`, `uiStatus='partial'`, `hl1=2`, `cleared=True`
- Meesho fixture (`mx03`): `apiSuccess=True`, `analyzed=2`, `uiStatus='partial'`, `hl1=1`, `cleared=True`
- Scored 12-review page (`mx04`): `apiSuccess=True`, `analyzed=12`, `score='65'`, `verdict='Moderate / Mixed'`, `uiStatus='success'`, `hl1=5`, `cleared=True`
- Missing/Duplicates (`mx05`), Unsupported/Restricted (`mx06`), SPA navigation + lazy observer (`mx08`), Offline error (`mx09`): all passed.

### Manual Browser Verification Instructions (Live Retail Pages)
1. Open Chrome and navigate to `chrome://extensions`.
2. Enable **Developer mode**, click **Load unpacked**, and select `e:\Programming\MINIPROJECT-GRP2\ReviewLens\extension`.
3. Visit a real product page with visible reviews on **Amazon India** (`https://www.amazon.in/...`), **Flipkart** (`https://www.flipkart.com/...`), and **Meesho** (`https://www.meesho.com/...`).
4. Click the **ReviewLens** toolbar icon → verify footer shows `Model v0.1.0` from `https://reviewlens-api.vercel.app/health`.
5. Click **Analyze this page** → verify loading state transitions to `success`/`partial`, review cards, ML labels/confidence, Product Genuineness Score gauge, suspicious pattern insights, classification/rating charts, filters, and **Highlight Suspicious Reviews** toggle/clear work on live DOM.
6. Confirm zero `http://` calls occur (all backend calls go to `https://reviewlens-api.vercel.app`) via Chrome DevTools → Network / Service Worker console.
