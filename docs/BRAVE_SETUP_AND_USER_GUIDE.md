# ReviewLens Brave Browser Setup, Update & Feature Guide

Yes — **you can run ReviewLens directly in Brave without publishing to the Chrome Web Store** (and without paying the \$5 Chrome Web Store fee). Brave is Chromium-based and supports Manifest V3 unpacked extensions natively at `brave://extensions`.

---

## 1. Choose Backend Mode (Cloud vs Local)

### Option A: Use Your Already-Deployed Vercel Backend (Easiest — No Local Terminal Needed)
Out of the box, [extension/config.js](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/extension/config.js) already has `ACTIVE_ENV = "production"` pointing over HTTPS to:
- `https://reviewlens-api.vercel.app`

Just load the extension in Brave and start analyzing pages—no Python server needs to run on your PC.

### Option B: Run 100% Locally on Your PC (Offline / No Cloud Requests)
If you ever want to run ReviewLens strictly against your own local machine instead of Vercel:
1. Open [extension/config.js](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/extension/config.js) and change line 100 to:
   ```js
   const ACTIVE_ENV = "development";
   ```
2. Open [extension/manifest.json](file:///e:/Programming/MINIPROJECT-GRP2/ReviewLens/extension/manifest.json) and add `"http://localhost:8000/*"` inside `"host_permissions"`.
3. Start the FastAPI server from the repository root:
   ```powershell
   .\venv\Scripts\Activate.ps1
   uvicorn api.main:app --host 127.0.0.1 --port 8000
   ```
4. Reload the extension in Brave (`brave://extensions` → click **Reload `↻`**).

---

## 2. How to Install ReviewLens in Brave

You can load either the repository's `extension/` directory (fastest during development) or the clean unpacked release build (`dist/reviewlens-extension-v0.1.0.zip` extracted to a folder like `C:\Extensions\ReviewLens`).

1. Open **Brave Browser**.
2. Type `brave://extensions` in the address bar and press **Enter**.
3. Turn **ON** the **Developer mode** toggle in the top-right corner.
4. Click **Load unpacked** (top-left).
5. Select `e:\Programming\MINIPROJECT-GRP2\ReviewLens\extension` (the folder containing `manifest.json`), or your extracted ZIP folder.
6. Click the **Extensions (puzzle piece)** icon in the top-right Brave toolbar and click the **Pin** icon next to **ReviewLens** so it stays visible.

> **Brave Shields Tip:** Brave Shields does not block ReviewLens permissions (`activeTab`, `scripting`, `storage`). However, if a shopping site prevents reviews from rendering dynamically under aggressive tracker/script blocking, switch Shields to Standard on that product tab and refresh.

---

## 3. How to Update ReviewLens in Brave

Whenever you pull updates (`git pull`), edit extension files, or rebuild the package (`python scripts/package_extension.py`):

1. If you loaded from an extracted ZIP folder, extract the new ZIP into that **same folder** (overwriting existing files so your extension ID and settings remain unchanged).
2. Open `brave://extensions`.
3. Find the **ReviewLens** card and click the **Reload (`↻`)** icon.
4. Refresh any open Amazon India, Flipkart, or Meesho product tab before clicking **Analyze this page**.

---

## 4. How to Use Every Feature & Function

### A. Opening the Popup & Health Status
- Click the **ReviewLens** icon on any webpage.
- The popup automatically checks `/health` and displays `Model v0.1.0` in the bottom footer along with the disclaimer: *Results are estimates, not proof.*
- The **Product Context** strip at the top identifies the current page domain/platform (`Amazon India`, `Flipkart`, `Meesho`, or generic page).

### B. Running Analysis, Session Cache & Re-analyze
1. Visit a product page with visible customer reviews on:
   - **Amazon India** (`https://www.amazon.in/...`)
   - **Flipkart** (`https://www.flipkart.com/...`)
   - **Meesho** (`https://www.meesho.com/...`)
   - Or open the local test page `extension/test/sample_reviews.html` in Brave (note: if testing `file://` URLs, enable **"Allow access to file URLs"** inside `brave://extensions` → ReviewLens → **Details**).
2. Click **Analyze this page**.
   - ReviewLens injects its content script on demand (zero background tracking on unvisited pages), waits briefly for lazy-loaded reviews, deduplicates DOM matches, and sends up to `100` reviews to `/analyze`.
   - The **Analysis Status** pill shows progress (`Idle` → `Analyzing...` → `Analysis complete` or `Partial results`).
3. **30-Minute Session Cache:** Closing and reopening the popup on the same URL loads cached results immediately from `chrome.storage.session`. Click **Re-analyze** in the header whenever you scroll to load more reviews or want a fresh scan.

### C. Product Genuineness Score (`0–100`) & Coverage Warnings
- **Score Gauge & Verbal Band:** Displays a `0–100` heuristic score (`Likely Genuine` `70–100`, `Moderate / Mixed` `40–69`, `Potentially Deceptive / Risky` `0–39`).
- **Low-Sample / Insufficient Evidence Protection:**
  - If fewer than `3` usable unique reviews are analyzed, the score intentionally shows **`N/A` / `Unavailable`** instead of a misleading `0`.
  - Between `3` and `4` reviews, scores are capped at `75.0` with a low-sample warning.
  - If visible reviews represent `< 50%` of an advertised review count (`>= 10`), a **Partial coverage** warning banner explains that only a subset of reviews was inspected.
- **Score Breakdown Bars:** Shows normalized sub-scores for **Model Authenticity**, **Duplicate Independence**, **Review Specificity**, **Rating Distribution**, and **Review Bursts**.

### D. Visual Charts (Locally Bundled SVG/CSS)
- **Classification Breakdown:** Stacked SVG bar showing counts and percentages of **Potentially Deceptive**, **Uncertain**, and **Genuine-looking** reviews, plus the potentially deceptive percentage badge.
- **1–5 Star Rating Distribution:** Horizontal bar counts for `5★` through `1★` plus a dedicated **Missing / unrated** count when star ratings aren't present in the DOM.

### E. Individual Review Cards & Explanations (`Why?`)
- Each review card displays:
  - Probabilistic classification badge (`✓ Genuine-looking`, `⚠ Potentially Deceptive`, `? Uncertain`) and model confidence `%` (or `Confidence unavailable` if calibration/text checks mark it uncertain).
  - Distinct metadata chips (**Verified Purchase** vs **Unverified** vs **Verification unknown**, and **Has media** vs **No media** vs **Media unknown**).
  - Safely scrubbed review text (`Show full text ▾` / `Show less ▴` expands long reviews; email/phone strings are redacted).
  - **`Why? ▾` button:** Expands deterministic evidence rationales (language phrases, stylometric traits like ALL-CAPS/exclamations, short/OOD uncertainty reasons, or weak verified/media context).

### F. Sorting & Combinable Filters
- **Sort Toggle:** Switch between **Suspicious First** and **Media First**.
- **Quick Filter Chips:** One-click presets (`All`, `With Photos/Videos`, `Suspicious`, `Genuine`).
- **Advanced `AND` Filters:** Combine **Classification** (`All`, `Potentially Deceptive`, `Uncertain`, `Genuine-looking`), **Verified** (`All`, `Verified`, `Unverified`, `Unknown`), and **Media** (`All`, `With Media`, `No Media`, `Unknown`).
- The header shows the live visible count (`Reviews (X of Y)`). Click **Reset filters** anytime to clear active filters.

### G. Opt-In In-Page Highlighting
- Click **Highlight Suspicious Reviews** in the popup to inject non-destructive outlines and inline badges directly onto matching reviews on the webpage without altering review text.
- If you scroll to load more reviews or navigate to another product URL (SPA routing), stale highlights clean up automatically and prevent duplicate badges.
- Click **Clear Highlights** to remove all in-page outlines and badges immediately.

### H. Error Handling & Troubleshooting

| Error / State | What Happened | What to Do |
|---|---|---|
| `No Reviews Found` | No review DOM cards were visible on the page | Scroll down to the customer reviews section, open "See all reviews", and click **Re-analyze** |
| `Restricted Page` | Tried analyzing `brave://...`, `chrome://...`, or browser settings tab | Switch to a retail product page (Amazon.in, Flipkart, Meesho) |
| `Server Offline` | Backend unreachable or offline | Check internet (Vercel mode) or confirm `uvicorn` is running (local dev mode), then click **Retry** |
| `Request Timed Out` | Cold serverless container or slow network exceeded `20s` | Click **Retry** (warm requests typically finish in `< 400 ms`) |
| `Page Changed` (`STALE_PAGE_CONTEXT`) | You navigated to a different URL mid-analysis or before highlighting | Click **Re-analyze** on the new page |
