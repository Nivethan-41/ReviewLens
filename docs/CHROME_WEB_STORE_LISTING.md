# Chrome Web Store Submission & Listing Package (W6.7)

**Publication Status:** `READY FOR USER SUBMISSION — NOT PUBLISHED` (awaiting user developer account registration, \$5.00 USD fee, privacy declarations, optional live screenshots, and explicit user submission).  
**Release Archive:** `dist/reviewlens-extension-v0.1.0.zip` (generated via `python scripts/package_extension.py`)  
**Release Version:** `0.1.0` (`manifest_version: 3`)  

---

## 1. Official Chrome Web Store Compliance Checklist

| Requirement | ReviewLens Status | Details |
| :--- | :--- | :--- |
| Manifest Version | **Ready** | `manifest_version: 3` (`extension/manifest.json`) |
| Store Icon (`128x128` PNG) | **Ready** | `dist/store_assets/store_icon_128.png` (`96x96` artwork + `16px` transparent margin) + runtime `icons/icon{16,48,128}.png` |
| Screenshots (`1280x800` or `640x400`, 24-bit PNG/JPEG, no alpha, 1–5 images) | **Manual Capture Pending** | Follow Section 5 instructions on real desktop Chrome |
| Small Promo Tile (`440x280` PNG/JPEG, optional) | **Optional** | Improves search ranking if captured/created cleanly from UI |
| Least-Privilege Permissions | **Verified** | `activeTab`, `scripting`, `storage`; no static `content_scripts`; no `https://*/*` |
| Production HTTPS API & CSP | **Verified** | `https://reviewlens-api.vercel.app/*`; `script-src 'self'; object-src 'none'; base-uri 'self';` |
| Developer Account & \$5 Fee | **User Action Required** | One-time \$5.00 USD registration via Chrome Web Store Developer Dashboard |
| Live HTTPS Privacy Policy URL | **User Action Required** | Host `docs/PRIVACY_POLICY.md` at a public HTTPS URL and paste into Privacy tab |

---

## 2. Store Listing Copy

- **Title** *(from `manifest.json`, <= 75 chars)*:  
  `ReviewLens`
- **Summary / Short Description** *(from `manifest.json`, <= 132 chars)*:  
  `AI browser extension that detects potentially fake product reviews.`
- **Category:** `Shopping` *(or `Productivity`)*
- **Language:** `English`
- **Detailed Description (Store Page):**

```text
ReviewLens helps online shoppers evaluate product review patterns on Amazon India, Flipkart, and Meesho using machine learning and transparent statistical heuristics.

What ReviewLens Does
• On-demand page extraction: Only runs when you click "Analyze this page". Extracts visible reviews, star ratings, dates, verified-purchase tags, and media presence (photos/video) from the active product page.
• Review classification & confidence: Uses a calibrated TF-IDF + stylometric classifier paired with explicit "Uncertain" handling for very short or out-of-domain text.
• Multi-factor Product Genuineness Score (0–100): Aggregates text authenticity estimates, near-duplicate overlap checks, rating distribution skew, temporal review bursts, and review specificity into an explainable score with coverage warnings.
• Interactive dashboard & charts: View classification breakdown (Genuine-looking, Potentially Deceptive, Uncertain), 1–5 star rating distribution, and filter reviews by category, verified purchase, or media presence.
• Opt-in in-page highlights: Optionally badge analyzed reviews directly on the page with plain-language explanations and one-click reset.

Important Disclaimer
ReviewLens provides statistical and heuristic estimates based solely on observed review text and visible metadata. Results are decision-support indicators—never definitive proof of product authenticity or misconduct by any seller or reviewer.

Privacy by Design
• Runs strictly on click (no background page tracking).
• Sends only extracted review text/metadata and query-stripped page URLs over HTTPS to https://reviewlens-api.vercel.app.
• Does not collect reviewer names, account logins, cookies, or unrelated browsing history, and retains no persistent server database.
```

---

## 3. Chrome Web Store Privacy Tab: Single Purpose & Permission Justifications

### Single Purpose Description
> ReviewLens analyzes customer reviews on the active product page when explicitly triggered by the user, estimating potentially deceptive text patterns, review-set reliability metrics, and optional in-page review badges.

### Permission Justifications

| Permission / Host | Justification (for Reviewer Form) |
| :--- | :--- |
| **`activeTab`** | Grants temporary access to the currently active browser tab strictly when the user clicks the ReviewLens toolbar icon and triggers analysis or highlighting, avoiding broad persistent host access on unrelated sites. |
| **`scripting`** | Used strictly on demand (`chrome.scripting.executeScript`) to inject `config.js` and `content.js` into the active product page when the user requests review extraction or toggles/clears in-page highlights. |
| **`storage`** | Used solely for `chrome.storage.session` to temporarily cache the current tab's analysis summary and extracted reviews in browser memory for up to 30 minutes so reopening the popup does not re-query the backend unnecessarily. |
| **`https://*.amazon.in/*`, `https://*.flipkart.com/*`, `https://*.meesho.com/*`** | Needed so the user-initiated extractor and opt-in review highlighter operate on the three supported Indian e-commerce platforms without requesting wildcard `https://*/*` access. |
| **`https://reviewlens-api.vercel.app/*`** | Required for the extension popup and MV3 service worker to call the ReviewLens HTTPS inference endpoints (`/health` and `/analyze`). |

### Data Usage Disclosures (Privacy Tab)
- **Website Content** (Review text, star ratings, visible dates, media/verified flags, visible seller name/rating, and query-stripped page URL path): **Disclose as Collected / Transmitted** on user action for core extension functionality (stateless serverless inference; not stored persistently).
- **All Other Categories** (Personally Identifiable Information, Health, Financial, Authentication, Personal Communications, Location, Web History, User Activity tracking): **Not collected / Unchecked**.
- **Limited Use Certification:** Certify all three Limited Use checkboxes (used only for disclosed single purpose, never sold/transferred to third parties, never used for ads/creditworthiness).

---

## 4. Clean Release Packaging Verification (`scripts/package_extension.py`)

Run from repository root:
```powershell
python scripts/package_extension.py
```
This audits `manifest.json`, `config.js`, icons, and secrets, and writes:
- `dist/reviewlens-extension-v0.1.0.zip` (`manifest.json` at archive root; **10 runtime files only**: `manifest.json`, `background.js`, `config.js`, `content.js`, `popup.html`, `popup.js`, `popup.css`, `icons/icon16.png`, `icons/icon48.png`, `icons/icon128.png`).
- `extension/test/`, `extension/generate_icons.py`, and `extension/README.md` are strictly **excluded** from the ZIP.

---

## 5. Screenshot Capture Instructions (Real UI Only)

Chrome Web Store requires **1 to 5 real UI screenshots** (`1280×800` or `640×400`, 24-bit PNG without alpha channel, or JPEG). Do **not** submit fabricated mockups.

1. Load the clean unpacked package (`chrome://extensions` → Developer mode → **Load unpacked** → unpack `dist/reviewlens-extension-v0.1.0.zip` to a test folder and select it).
2. Resize a Chrome window to **1280 × 800** (or open DevTools → Device Toolbar at `1280 × 800` viewport, then close DevTools before screenshot).
3. Capture real screenshots covering:
   - **Screenshot 1 (Dashboard & Score Gauge):** Open a real Amazon India product page with reviews, open ReviewLens popup, click **Analyze this page**, and capture the populated Score Gauge + Coverage bar + Insights.
   - **Screenshot 2 (Charts & Filters):** Scroll the popup to show Classification stacked chart, 1–5 Star Rating distribution, and Advanced Filters active.
   - **Screenshot 3 (Review Cards & Explanations):** Show expanded review cards with `Potentially Deceptive` / `Genuine-looking` / `Uncertain` badges, metadata chips (`Verified`, `Media`), and `Why?` reasons.
   - **Screenshot 4 (In-Page Highlighting):** Toggle **Highlight Suspicious Reviews** on the product page and capture the non-destructive page outline/badge alongside the popup.
   - **Screenshot 5 (Flipkart / Meesho Support):** Capture successful extraction + dashboard results on Flipkart or Meesho.
4. Ensure exported PNGs are **24-bit RGB without alpha** (`1280x800`):
   ```powershell
   python -c "from PIL import Image; import glob; [Image.open(p).convert('RGB').resize((1280,800)).save(p, 'PNG') for p in glob.glob('dist/store_assets/screenshot_*.png')]"
   ```

---

## 6. Actions Requiring User Approval & Manual Execution

1. Register or sign in to the **Chrome Web Store Developer Dashboard** (one-time **\$5.00 USD** developer registration fee).
2. Publish `docs/PRIVACY_POLICY.md` at a public HTTPS URL (and add your support contact email).
3. Capture 1–5 real `1280×800` RGB screenshots following Section 5.
4. Upload `dist/reviewlens-extension-v0.1.0.zip`, `dist/store_assets/store_icon_128.png`, screenshots, listing text, permission justifications, and privacy declarations, then perform final review & submit when ready.
