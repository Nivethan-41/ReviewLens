# ReviewLens Privacy Policy

**Effective Date:** 2026-12-15  
**Extension Name:** ReviewLens (`v0.1.0`)  
**Backend Endpoint:** `https://reviewlens-api.vercel.app`  

ReviewLens is a Chrome Manifest V3 browser extension designed for a single purpose: helping shoppers inspect product review patterns on supported e-commerce pages (Amazon India, Flipkart, and Meesho) and estimate review reliability using machine-learning and heuristic signals.

---

## 1. What Data ReviewLens Accesses and Transmits

ReviewLens does **not** run automatically in the background across web pages and does **not** inject scripts until you explicitly open the popup and click **Analyze this page** or **Re-analyze**.

When triggered by you on a supported product page (`https://*.amazon.in/*`, `https://*.flipkart.com/*`, `https://*.meesho.com/*`), ReviewLens extracts only the visible review fields present on that page (capped at `100` extracted reviews per request; text truncated at `5,000` characters) and sends the following JSON payload over **HTTPS** to `https://reviewlens-api.vercel.app/analyze`:

- **Sanitized page URL (`page_url`):** Only the origin and path (`scheme + host + pathname`). Query parameters, URL hashes/fragments, and userinfo are stripped before transmission.
- **Review attributes per extracted review:**
  - Review identifier (`id`, generated from DOM review attribute or deterministic hash/index)
  - Review body text (`text`)
  - Optional star rating (`rating`, `1–5` or `null`)
  - Optional published date string (`date` or `null`)
  - Optional boolean indicators (`verified_purchase`, `has_images`, `has_video`, or `null` when unavailable)
- **Optional seller & summary counts:** Visible seller name, seller star rating, platform label (`seller_info`), and total advertised review count (`available_total`) when available on the page.

---

## 2. What ReviewLens Does NOT Collect

- Does **not** collect reviewer profile names, reviewer profile URLs, account login cookies, passwords, payment information, or browsing history across non-analyzed tabs.
- Does **not** collect email addresses or phone numbers as user fields; accidental email-like or phone-like strings appearing inside review text are scrubbed (`[redacted]`) before UI display (`popup.js` and `content.js`).
- Does **not** include third-party analytics, tracking pixels, advertising SDKs, or remote JavaScript.

---

## 3. How Data Is Processed, Cached, and Retained

- **Backend Inference API (`https://reviewlens-api.vercel.app`):** Hosted on Vercel (`bom1` region, Mumbai, India). The backend is **stateless** with **no persistent database**. Submitted review payloads are analyzed in memory to produce classifications, confidence estimates, heuristic Product Genuineness Scores, and plain-language explanations, and are immediately discarded after the HTTP response is returned.
- **Server Logs:** Backend request logs record only HTTP method, path, status code, latency (`ms`), analyzed review count, and query-stripped `page_url`. Raw review text is never written to server logs.
- **Local Browser Session Cache:** The extension temporarily caches the latest analysis result for the current tab URL inside Chrome's in-memory session storage (`chrome.storage.session`) for up to **30 minutes** (`CACHE_TTL_MS`). This local session cache clears automatically when you click **Re-analyze** or close your browser session.

---

## 4. Chrome Web Store Limited Use Compliance

ReviewLens adheres strictly to Google Chrome Web Store User Data Policy and Limited Use requirements:

1. Data extracted from web pages is used exclusively to provide the user-facing review analysis, charts, filters, and optional in-page highlights requested by the user.
2. Data is **never** sold, rented, or transferred to data brokers, ad networks, or unrelated third parties.
3. Data is **never** used for personalized advertising, creditworthiness checks, or profiling individual shoppers or reviewers.

---

## 5. Security Safeguards

- All production API communication is enforced exclusively over **HTTPS**.
- No API keys, credentials, or user tokens are embedded in or collected by the extension.
- Content Security Policy enforces `script-src 'self'; object-src 'none'; base-uri 'self';` with untrusted review text rendered strictly via `textContent` / `createTextNode` (no `innerHTML`).

---

## 6. Contact & Hosting Note Before Store Submission

- **Pre-submission requirement:** Host this Privacy Policy at a publicly accessible **HTTPS URL** (e.g., repository GitHub Pages or Vercel static route) and enter that exact HTTPS URL in the Chrome Web Store Developer Dashboard Privacy tab before submitting.
- **Support / Privacy Contact:** `<insert publisher contact email during Chrome Web Store registration>`
