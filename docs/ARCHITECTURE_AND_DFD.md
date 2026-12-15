# ReviewLens Architecture & Data Flow Diagrams

All diagrams below reflect the **actual implemented code** in `extension/`, `api/`, `ml/`, and `models/`. There is no user login/authentication flow and no persistent backend database.

---

## 1. High-Level System Architecture

```mermaid
flowchart LR
    subgraph Browser["Chrome Browser (Manifest V3)"]
        Tab["Active E-Commerce Tab (Amazon.in / Flipkart / Meesho / Schema)"]
        Popup["popup.html / popup.js / popup.css"]
        SW["background.js (Service Worker)"]
        SessionStore[("chrome.storage.session (30-min TTL cache)")]
        Content["content.js (On-demand extractor & highlighter)"]
    end

    subgraph Cloud["Vercel Hobby Serverless (bom1 Mumbai, Python 3.13)"]
        API["api/main.py (FastAPI ASGI + Middleware + Rate Limiter)"]
        Model["ml/predict.py ModelService + models/model.joblib + nltk_data"]
        Reliability["ml/reliability.py + ml/scoring.py + ml/explain.py"]
    end

    Tab -- "DOM read / opt-in badges" --> Content
    Popup -- "chrome.runtime.sendMessage" --> SW
    Popup <-- "Cache read/write per tab URL" --> SessionStore
    SW -- "chrome.scripting.executeScript" --> Content
    SW -- "HTTPS GET /health, POST /analyze" --> API
    API -- "In-memory batch inference" --> Model
    Model -- "Signals, duplicates, 0-100 heuristic score & reasons" --> Reliability
    Reliability -- "JSON AnalyzeResponse (discarded after response)" --> API
```

---

## 2. Context Diagram (Level-0 DFD)

```mermaid
flowchart LR
    Shopper["Shopper (User)"]
    RetailDOM["Supported Product Webpage DOM"]
    System(("ReviewLens System (Extension + Vercel API)"))

    Shopper -- "1. Click Analyze / Filter / Toggle Highlights" --> System
    RetailDOM -- "2. Visible reviews, ratings, dates, media/verified flags, seller info" --> System
    System -- "3. Score, charts, review cards, explanations, opt-in page badges" --> Shopper
```

---

## 3. Level-1 Data Flow Diagram (DFD)

```mermaid
flowchart TD
    U["Shopper"] --> P1["1.0 User Action & Cache Lookup (popup.js)"]
    S1[("chrome.storage.session")] <--> P1
    P1 -- "ANALYZE / requestId / tabId" --> P2["2.0 Validate Context & Inject Extractor (background.js)"]
    DOM["Webpage DOM"] --> P3["3.0 Schema-First & Site Extraction + PII Scrub (content.js)"]
    P2 -- "executeScript(config.js, content.js)" --> P3
    P3 -- "Normalized reviews + seller_info + available_total" --> P2
    P2 -- "HTTPS POST /analyze (sanitized page_url, whitelisted fields)" --> P4["4.0 API Guardrails: 1.5MB Limit, Pydantic, CORS, Rate Limit (api/main.py)"]
    P4 --> P5["5.0 Hybrid ML Inference & Uncertainty Gate (ml/predict.py, features.py, explain.py)"]
    Art[("models/model.joblib & nltk_data")] --> P5
    P5 --> P6["6.0 Near-Duplicates, Signals & Heuristic Score (ml/reliability.py, scoring.py)"]
    P6 -- "AnalyzeResponse JSON" --> P4
    P4 -- "HTTPS JSON response (zero DB storage)" --> P2
    P2 -- "Validated results + reviews" --> P1
    P1 -- "Render gauge, charts, cards, AND filters" --> U
    P1 -- "Optional HIGHLIGHT / CLEAR_HIGHLIGHTS" --> P2
    P2 -- "applyReviewHighlights / clearReviewHighlights" --> P3
    P3 -- "Non-destructive page badges" --> DOM
```

---

## 4. End-to-End Request & Highlighting Sequence

```mermaid
sequenceDiagram
    participant User as Shopper
    participant Popup as popup.js
    participant Cache as chrome.storage.session
    participant SW as background.js
    participant Page as content.js (Active Tab)
    participant API as Vercel FastAPI (api/main.py)

    User->>Popup: Open extension popup
    Popup->>API: GET /health (or fallback via SW HEALTH)
    Popup->>Cache: Check rl_cache_<url> (TTL 30m)
    User->>Popup: Click "Analyze this page"
    Popup->>SW: sendMessage({type: "ANALYZE", requestId, tabId, url})
    SW->>SW: Validate sender, message & HTTPS/page URL
    SW->>Page: executeScript([config.js, content.js]) + extractReviewsWithObserver()
    Page-->>SW: {reviews (<=100), seller_info, available_total}
    SW->>SW: Strip URL query/hash & enforce HTTPS in prod
    SW->>API: POST /analyze (AbortController 20s timeout, up to 2 transient retries)
    API->>API: Body limit (413), Rate limit (429), Pydantic (422), Singleton ModelService
    API-->>SW: 200 AnalyzeResponse (results, summary, processing_ms)
    SW-->>Popup: {success: true, data, reviews, requestId, tabId}
    Popup->>Popup: Check !isResponseStale() -> Render gauge, charts, filters & cards
    Popup->>Cache: Save results & reviews (30-min TTL)
    User->>Popup: Toggle "Highlight Suspicious Reviews"
    Popup->>SW: sendMessage({type: "HIGHLIGHT", results, reviews, url})
    SW->>Page: applyReviewHighlights() (ID/DOM-matched, idempotent badges)
```
