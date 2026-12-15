/**
 * ReviewLens Popup Script
 * Separates pure dashboard view-model/state logic from DOM rendering and Chrome API transport.
 * Preserves Manifest V3 CSP compliance (local assets only, strictly textContent rendering).
 */

(function (globalScope) {
  "use strict";

  const EXT_CONFIG =
    typeof CONFIG !== "undefined"
      ? CONFIG
      : typeof require === "function"
      ? require("./config.js")
      : {};

  const DEFAULT_SCORE_BANDS = [
    {
      min: 70,
      label: "Likely Genuine",
      headline: "Strong Observed Review Reliability",
      description:
        "Observed text, specificity, and independence signals align with trustworthy reviews (not definitive proof).",
      theme: "likely",
    },
    {
      min: 40,
      label: "Moderate / Mixed",
      headline: "Moderate / Mixed Signals",
      description:
        "Mixed signals observed across review patterns, coverage, or rating distribution; inspect individual reviews.",
      theme: "moderate",
    },
    {
      min: 0,
      label: "Potentially Deceptive / Risky",
      headline: "Elevated Deception Signals",
      description:
        "Elevated risk indicators detected across observed review patterns or duplicate activity.",
      theme: "risky",
    },
  ];

  const COMPONENT_DISPLAY_NAMES = {
    model_authenticity: "Text Model Authenticity",
    near_duplicate_independence: "Duplicate Independence",
    review_specificity: "Product Detail Specificity",
    rating_distribution: "Rating Balance",
    review_bursts: "Timeline Stability",
  };

  const DEFAULT_HEURISTIC_DISCLAIMER =
    "Heuristic score summarizing observed reviews and metadata signals — not a probability of product authenticity.";

  const SITE_LABELS = {
    "amazon.in": "Amazon India",
    "amazon.com": "Amazon",
    "flipkart.com": "Flipkart",
    "meesho.com": "Meesho",
  };

  /**
   * Resolve score label, headline, description, and visual theme from configurable bands.
   */
  function resolveScoreBand(score, explicitLabel = null, bands = EXT_CONFIG.SCORE_LABEL_BANDS || DEFAULT_SCORE_BANDS) {
    if (score === null || score === undefined || Number.isNaN(Number(score)) || explicitLabel === "Unavailable") {
      return {
        label: "Unavailable",
        headline: "Insufficient Review Evidence",
        description:
          "Product score is suppressed because too few unique usable reviews or model predictions are available.",
        theme: "unavailable",
      };
    }

    const bounded = Math.max(0, Math.min(100, Number(score)));
    const sortedBands = [...bands].sort((a, b) => b.min - a.min);
    const matched = sortedBands.find((b) => bounded >= b.min) || sortedBands[sortedBands.length - 1];

    let label = matched.label;
    if (explicitLabel === "Likely Genuine" || explicitLabel === "Moderate / Mixed" || explicitLabel === "Potentially Deceptive / Risky") {
      label = explicitLabel;
    }

    return {
      label,
      headline: matched.headline,
      description: matched.description,
      theme: matched.theme,
    };
  }

  /**
   * Convert Week 4 product_score_breakdown.components into compact display rows.
   */
  function formatComponentRows(breakdown) {
    if (!breakdown || !breakdown.components || typeof breakdown.components !== "object") {
      return [];
    }
    return Object.entries(breakdown.components).map(([key, comp]) => {
      const avail = comp && comp.availability === "available" && comp.raw_value != null;
      const pctVal = avail ? Math.round(Math.max(0, Math.min(1, Number(comp.raw_value))) * 100) : null;
      const effWeightPct =
        comp && comp.weight_effective != null ? Math.round(Number(comp.weight_effective) * 100) : 0;
      return {
        key,
        name: COMPONENT_DISPLAY_NAMES[key] || key.replace(/_/g, " "),
        available: avail,
        pctVal,
        effWeightPct,
        reason: (comp && comp.reason) || (avail ? "" : "Unavailable"),
      };
    });
  }

  /**
   * Determine whether a cached result entry is stale relative to URL, TTL, or missing metadata.
   */
  function isCachedResultStale(cacheEntry, currentUrl, nowMs = Date.now(), ttlMs = EXT_CONFIG.CACHE_TTL_MS || 30 * 60 * 1000) {
    if (!cacheEntry || typeof cacheEntry !== "object") return false;
    if (cacheEntry.url && currentUrl && cacheEntry.url !== currentUrl) {
      return true;
    }
    if (!cacheEntry.cachedAt || typeof cacheEntry.cachedAt !== "number") {
      return true;
    }
    return nowMs - cacheEntry.cachedAt > ttlMs;
  }

  /**
   * Derive clean product context (title, site label, stripped URL) from tab/extraction info.
   * Never exposes URL query/hash/credentials in the popup UI.
   * @param {object} [params]
   * @returns {{ title: string, siteLabel: string, displayUrl: string, hasContext: boolean }}
   */
  function deriveProductContext(params = {}) {
    const rawUrl = typeof params.url === "string" ? params.url.trim() : "";
    const rawTitle = typeof params.title === "string" ? params.title.trim() : "";

    let displayUrl = "";
    let hostname = "";
    let siteLabel = "Web Page";

    if (rawUrl) {
      try {
        const parsed = new URL(rawUrl);
        if (parsed.protocol === "http:" || parsed.protocol === "https:") {
          hostname = parsed.hostname.replace(/^www\./i, "").toLowerCase();
          displayUrl = `${parsed.origin}${parsed.pathname}`;
          for (const [domain, label] of Object.entries(SITE_LABELS)) {
            if (hostname === domain || hostname.endsWith(`.${domain}`)) {
              siteLabel = label;
              break;
            }
          }
          if (siteLabel === "Web Page" && hostname) {
            siteLabel = hostname;
          }
        } else if (parsed.protocol === "file:") {
          siteLabel = "Local Fixture";
          displayUrl = `file://${parsed.pathname}`;
        } else {
          siteLabel = "Browser Page";
          displayUrl = rawUrl.split(/[?#]/)[0];
        }
      } catch (_) {
        displayUrl = rawUrl.split(/[?#]/)[0];
      }
    }

    const cleanTitle = rawTitle
      ? rawTitle.replace(/\s+/g, " ").trim()
      : hostname || (displayUrl ? "Current Product Page" : "No active product page");

    return {
      title: cleanTitle,
      siteLabel,
      displayUrl: displayUrl || "Open a supported product page to inspect reviews.",
      hasContext: Boolean(rawUrl || rawTitle),
    };
  }

  /**
   * Derive normalized page identity (scheme + host + pathname) for stale-response checks.
   * @param {string} rawUrl
   * @returns {string}
   */
  function derivePageIdentity(rawUrl) {
    if (typeof rawUrl !== "string" || !rawUrl.trim()) return "";
    try {
      const parsed = new URL(rawUrl.trim());
      if (parsed.protocol === "http:" || parsed.protocol === "https:") {
        return `${parsed.origin}${parsed.pathname}`;
      }
      if (parsed.protocol === "file:") {
        return `file://${parsed.pathname}`;
      }
      return rawUrl.trim().split(/[?#]/)[0];
    } catch (_) {
      return rawUrl.trim().split(/[?#]/)[0];
    }
  }

  /**
   * Check whether a page URL is restricted/unsupported for inspection.
   * @param {string} rawUrl
   * @returns {{ restricted: boolean, unsupported: boolean, errorCode?: string, title?: string, message?: string }}
   */
  function classifyPopupUrl(rawUrl) {
    if (typeof rawUrl !== "string" || !rawUrl.trim()) {
      return {
        restricted: false,
        unsupported: true,
        errorCode: "UNSUPPORTED_PAGE",
        title: "Unsupported Page",
        message: "No active inspectable URL was detected.",
      };
    }
    const lower = rawUrl.trim().toLowerCase();
    if (
      lower.startsWith("chrome://") ||
      lower.startsWith("chrome-extension://") ||
      lower.startsWith("edge://") ||
      lower.startsWith("about:") ||
      lower.startsWith("view-source:") ||
      lower.startsWith("devtools://") ||
      lower.startsWith("chrome-search://") ||
      lower.startsWith("data:") ||
      lower.startsWith("blob:")
    ) {
      return {
        restricted: true,
        unsupported: true,
        errorCode: "RESTRICTED_PAGE",
        title: "Restricted Page",
        message: "Cannot analyze browser internal pages. Please open a product or test page.",
      };
    }
    try {
      const parsed = new URL(rawUrl.trim());
      if (parsed.protocol !== "http:" && parsed.protocol !== "https:" && parsed.protocol !== "file:") {
        return {
          restricted: false,
          unsupported: true,
          errorCode: "UNSUPPORTED_PAGE",
          title: "Unsupported Page",
          message: `Unsupported page protocol (${parsed.protocol}). Open an HTTP, HTTPS, or local test page.`,
        };
      }
    } catch (_) {
      return {
        restricted: false,
        unsupported: true,
        errorCode: "UNSUPPORTED_PAGE",
        title: "Unsupported Page",
        message: "Active tab URL is malformed or unsupported.",
      };
    }
    return { restricted: false, unsupported: false };
  }

  /**
   * Validate backend /analyze JSON payload before building the ViewModel.
   * @param {*} data
   * @returns {{ valid: boolean, message?: string }}
   */
  function validateAnalyzePayload(data) {
    if (!data || typeof data !== "object" || Array.isArray(data)) {
      return { valid: false, message: "Analysis payload must be an object." };
    }
    if (!data.summary || typeof data.summary !== "object" || Array.isArray(data.summary)) {
      return { valid: false, message: "Analysis payload is missing summary data." };
    }
    if (!Array.isArray(data.results)) {
      return { valid: false, message: "Analysis payload is missing a valid results array." };
    }
    for (let i = 0; i < data.results.length; i++) {
      const item = data.results[i];
      if (!item || typeof item !== "object" || Array.isArray(item)) {
        return { valid: false, message: `Analysis result entry ${i} is malformed.` };
      }
    }
    return { valid: true };
  }

  /**
   * Determine whether a completed analysis represents partial evidence/coverage.
   * @param {object} summary
   * @param {object} flags
   * @returns {{ isPartial: boolean, reason: string }}
   */
  function computePartialStatus(summary = {}, flags = {}) {
    const isScoreUnavailable = Boolean(flags.isScoreUnavailable);
    const analyzedCount = Number(flags.analyzedCount ?? 0);
    const availableTotal = flags.availableTotal != null ? Number(flags.availableTotal) : null;
    const excludedCount = Number(flags.excludedCount ?? 0);
    const volumeRisk = summary && summary.volume_risk ? summary.volume_risk : null;
    const warningCode = summary && summary.warning_code ? String(summary.warning_code) : "";

    const isPartialExtraction =
      availableTotal != null && Number.isFinite(availableTotal) && availableTotal > analyzedCount;
    const hasExcluded = Number.isFinite(excludedCount) && excludedCount > 0;
    const hasPartialWarning =
      warningCode === "partial_extraction" ||
      warningCode === "insufficient_reviews" ||
      warningCode === "low_review_count";
    const hasVolumeRisk = Boolean(volumeRisk && volumeRisk.is_risky);

    const isPartial =
      isScoreUnavailable || isPartialExtraction || hasExcluded || hasPartialWarning || hasVolumeRisk;

    if (!isPartial) {
      return { isPartial: false, reason: "" };
    }

    if (isPartialExtraction) {
      return {
        isPartial: true,
        reason: `Partial coverage: analyzed ${analyzedCount} of ${availableTotal} page reviews. Open "See all reviews" for fuller coverage.`,
      };
    }
    if (isScoreUnavailable) {
      return {
        isPartial: true,
        reason:
          (summary.product_score_breakdown && summary.product_score_breakdown.unavailable_reason) ||
          "Partial results: composite score is unavailable due to insufficient usable reviews.",
      };
    }
    if (hasExcluded) {
      return {
        isPartial: true,
        reason: `Partial sample: excluded ${excludedCount} duplicate or invalid review(s) from ${analyzedCount + excludedCount} extracted.`,
      };
    }
    if (volumeRisk && volumeRisk.warning) {
      return { isPartial: true, reason: volumeRisk.warning };
    }
    return {
      isPartial: true,
      reason: summary.warning_message || "Partial results shown due to limited review sample.",
    };
  }

  /**
   * Detect transient MV3 service worker sleep/disconnect errors safe to retry once.
   * @param {string} errMessage
   * @returns {boolean}
   */
  function isTransientRuntimeError(errMessage) {
    if (typeof errMessage !== "string" || !errMessage) return false;
    const lower = errMessage.toLowerCase();
    return (
      lower.includes("message port closed") ||
      lower.includes("receiving end does not exist") ||
      lower.includes("could not establish connection") ||
      lower.includes("service worker")
    );
  }

  /**
   * Scrub accidental personal identifiers (emails, profile tokens) before UI display.
   */
  function scrubPersonalIdentifiers(rawText) {
    if (typeof rawText !== "string") return "";
    return rawText
      .replace(/[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/g, "[redacted]")
      .replace(/\b(?:\+?\d[\d\s-]{8,}\d)\b/g, "[redacted]");
  }

  /**
   * Sanitize review text into a plain-text snippet suitable for textContent rendering.
   * @param {string} rawText
   * @param {number} [maxChars=120]
   * @returns {string}
   */
  function sanitizeReviewSnippet(rawText, maxChars = 120) {
    if (typeof rawText !== "string") return "";
    let cleaned = scrubPersonalIdentifiers(rawText)
      .trim()
      .replace(/Brief content visible,?\s*double tap to read full content\.?/gi, " ")
      .replace(/Full content visible,?\s*double tap to read brief content\.?/gi, " ")
      .replace(/Double tap to read (?:full|brief) content\.?/gi, " ")
      .replace(
        /(?:^|\b|(?<=[a-z0-9.,!?]))(?:Read|Show|View|See)\s*(?:more|less)(?:[\s/.,-]*(?:Read|Show|View|See)\s*(?:more|less))*(?:$|\b|(?=[A-Z\s.,!?]))/gi,
        " "
      )
      .replace(/\bTranslate review to English\b\.?/gi, " ")
      .replace(/\bTranslated by Amazon\b\.?/gi, " ")
      .replace(/&nbsp;/gi, " ")
      .replace(/\s+/g, " ")
      .trim();

    if (maxChars > 0 && cleaned.length > maxChars) {
      cleaned = `${cleaned.substring(0, maxChars)}…`;
    }
    return cleaned;
  }

  /**
   * Distinguish true, false, and unknown supporting metadata for review cards.
   */
  function describeReviewMetadata(meta = {}) {
    const hi = meta && typeof meta.has_images === "boolean" ? meta.has_images : null;
    const hv = meta && typeof meta.has_video === "boolean" ? meta.has_video : null;
    const vp = meta && typeof meta.verified_purchase === "boolean" ? meta.verified_purchase : null;

    let media;
    if (hi === true || hv === true) {
      const mediaText = hi === true && hv === true ? "Photo & Video" : hv === true ? "Video" : "Photo";
      media = {
        state: "true",
        badgeClass: "badge-media",
        text: mediaText,
        ariaLabel: `Media attached: ${mediaText}`,
      };
    } else if (hi === false && hv === false) {
      media = {
        state: "false",
        badgeClass: "badge-meta-false",
        text: "No photo/video",
        ariaLabel: "Media attached: None reported",
      };
    } else {
      media = {
        state: "unknown",
        badgeClass: "badge-meta-unknown",
        text: "Media unknown",
        ariaLabel: "Media attachment status: Unknown",
      };
    }

    let verified;
    if (vp === true) {
      verified = {
        state: "true",
        badgeClass: "badge-verified",
        text: "✓ Verified Purchase",
        ariaLabel: "Verified purchase: Yes",
      };
    } else if (vp === false) {
      verified = {
        state: "false",
        badgeClass: "badge-meta-false",
        text: "Unverified purchase",
        ariaLabel: "Verified purchase: No",
      };
    } else {
      verified = {
        state: "unknown",
        badgeClass: "badge-meta-unknown",
        text: "Verification unknown",
        ariaLabel: "Verified purchase: Unknown",
      };
    }

    return { media, verified };
  }

  /**
   * Build an index map from review results & raw reviews without mutating inputs.
   * @param {Array<object>} rawReviews
   * @returns {Map<string, object>}
   */
  function buildReviewMetadataMap(rawReviews) {
    const reviewMap = new Map();
    if (Array.isArray(rawReviews)) {
      rawReviews.forEach((rev, idx) => {
        if (rev && rev.id != null) {
          reviewMap.set(rev.id, rev);
          reviewMap.set(String(rev.id), rev);
        }
        reviewMap.set(`idx_${idx}`, rev || {});
      });
    }
    return reviewMap;
  }

  /**
   * Pure sorting and filtering across extracted results and metadata.
   * @param {Array<object>} results
   * @param {Map<string, object>} reviewMap
   * @param {string} filterName - "all" | "media" | "suspicious" | "genuine"
   * @param {string} sortMode - "suspicious" | "media"
   * @returns {Array<object>}
   */
  function resolvePopupClassification(rawLabel) {
    if (typeof EXT_CONFIG.getClassificationIndicator === "function") {
      return EXT_CONFIG.getClassificationIndicator(rawLabel);
    }
    const norm = typeof rawLabel === "string" ? rawLabel.trim().toLowerCase() : "";
    if (norm === "suspicious" || norm === "deceptive" || norm === "fake") {
      return {
        key: "suspicious",
        label: "Potentially Deceptive",
        icon: "⚠",
        badgeClass: "badge-suspicious",
        cardClass: "review-suspicious",
        ariaLabel: "Classification: Potentially deceptive text pattern (statistical estimate, not proof)",
      };
    }
    if (norm === "genuine" || norm === "genuine-looking") {
      return {
        key: "genuine",
        label: "Genuine-looking",
        icon: "✓",
        badgeClass: "badge-genuine",
        cardClass: "review-genuine",
        ariaLabel: "Classification: Genuine-looking pattern estimate (not definitive proof)",
      };
    }
    return {
      key: "uncertain",
      label: "Uncertain",
      icon: "?",
      badgeClass: "badge-uncertain",
      cardClass: "review-uncertain",
      ariaLabel: "Classification: Uncertain due to mixed or limited signals (not proof)",
    };
  }

  const DEFAULT_FILTERS = Object.freeze({
    classification: "all",
    verified: "all",
    media: "all",
  });

  const VALID_CLASSIFICATION_FILTERS = new Set(["all", "suspicious", "genuine", "uncertain"]);
  const VALID_VERIFIED_FILTERS = new Set(["all", "verified", "unverified", "unknown"]);
  const VALID_MEDIA_FILTERS = new Set(["all", "with_media", "no_media", "unknown"]);

  /**
   * Normalize either a legacy string filter or structured filter object into canonical AND filter groups.
   * @param {string|object|null|undefined} filterInput
   * @returns {{ classification: string, verified: string, media: string }}
   */
  function normalizeFilters(filterInput) {
    if (typeof filterInput === "string") {
      const key = filterInput.trim().toLowerCase();
      if (key === "suspicious" || key === "deceptive" || key === "fake") {
        return { classification: "suspicious", verified: "all", media: "all" };
      }
      if (key === "genuine" || key === "genuine-looking") {
        return { classification: "genuine", verified: "all", media: "all" };
      }
      if (key === "uncertain" || key === "borderline") {
        return { classification: "uncertain", verified: "all", media: "all" };
      }
      if (key === "media" || key === "with_media") {
        return { classification: "all", verified: "all", media: "with_media" };
      }
      if (key === "no_media") {
        return { classification: "all", verified: "all", media: "no_media" };
      }
      if (key === "verified") {
        return { classification: "all", verified: "verified", media: "all" };
      }
      if (key === "unverified") {
        return { classification: "all", verified: "unverified", media: "all" };
      }
      return { ...DEFAULT_FILTERS };
    }

    if (!filterInput || typeof filterInput !== "object") {
      return { ...DEFAULT_FILTERS };
    }

    let cls = typeof filterInput.classification === "string" ? filterInput.classification.trim().toLowerCase() : "all";
    if (cls === "deceptive" || cls === "fake") cls = "suspicious";
    else if (cls === "genuine-looking") cls = "genuine";
    else if (cls === "borderline") cls = "uncertain";
    if (!VALID_CLASSIFICATION_FILTERS.has(cls)) cls = "all";

    const ver = typeof filterInput.verified === "string" ? filterInput.verified.trim().toLowerCase() : "all";
    const normVer = VALID_VERIFIED_FILTERS.has(ver) ? ver : "all";

    let med = typeof filterInput.media === "string" ? filterInput.media.trim().toLowerCase() : "all";
    if (med === "media") med = "with_media";
    const normMed = VALID_MEDIA_FILTERS.has(med) ? med : "all";

    return {
      classification: cls,
      verified: normVer,
      media: normMed,
    };
  }

  function getPresetChipKey(filters) {
    const f = normalizeFilters(filters);
    if (f.classification === "all" && f.verified === "all" && f.media === "all") return "all";
    if (f.classification === "all" && f.verified === "all" && f.media === "with_media") return "media";
    if (f.classification === "suspicious" && f.verified === "all" && f.media === "all") return "suspicious";
    if (f.classification === "genuine" && f.verified === "all" && f.media === "all") return "genuine";
    return null;
  }

  function describeActiveFilters(filters) {
    const f = normalizeFilters(filters);
    const labels = [];
    if (f.classification === "suspicious") labels.push("Potentially Deceptive");
    else if (f.classification === "genuine") labels.push("Genuine-looking");
    else if (f.classification === "uncertain") labels.push("Uncertain");

    if (f.verified === "verified") labels.push("Verified Purchase");
    else if (f.verified === "unverified") labels.push("Unverified");
    else if (f.verified === "unknown") labels.push("Verification Unknown");

    if (f.media === "with_media") labels.push("With Photo/Video");
    else if (f.media === "no_media") labels.push("No Photo/Video");
    else if (f.media === "unknown") labels.push("Media Unknown");

    const isDefault = labels.length === 0;
    return {
      isDefault,
      activeCount: labels.length,
      labels,
      summaryText: isDefault
        ? "All reviews shown (AND across groups)"
        : `Active (${labels.length}): ${labels.join(" AND ")}`,
    };
  }

  function syncFilterControls(dom, uiState) {
    if (!dom) return;
    const filters = normalizeFilters(uiState && (uiState.filters || uiState.filter));
    const presetKey = getPresetChipKey(filters);
    const desc = describeActiveFilters(filters);

    if (dom.filterChips && typeof dom.filterChips.forEach === "function") {
      dom.filterChips.forEach((chip) => {
        const chipKey = chip.getAttribute ? chip.getAttribute("data-filter") : null;
        const isActive = presetKey !== null && chipKey === presetKey;
        if (chip.classList && chip.classList.toggle) chip.classList.toggle("active", isActive);
        if (chip.setAttribute) chip.setAttribute("aria-pressed", isActive ? "true" : "false");
      });
    }

    if (dom.filterClassification) dom.filterClassification.value = filters.classification;
    if (dom.filterVerified) dom.filterVerified.value = filters.verified;
    if (dom.filterMedia) dom.filterMedia.value = filters.media;

    if (dom.activeFiltersSummary) {
      dom.activeFiltersSummary.textContent = desc.summaryText;
    }
    if (dom.resetFiltersBtn) {
      dom.resetFiltersBtn.disabled = desc.isDefault;
      if (dom.resetFiltersBtn.setAttribute) {
        dom.resetFiltersBtn.setAttribute("aria-disabled", desc.isDefault ? "true" : "false");
      }
    }
  }

  /**
   * Pure sorting and combinable AND filtering across extracted results and metadata.
   * Never mutates source results or reviewMap; preserves false vs unknown metadata distinction.
   * @param {Array<object>} results
   * @param {Map<string, object>} reviewMap
   * @param {string|object} filterInput
   * @param {string} sortMode - "suspicious" | "media"
   * @returns {Array<object>}
   */
  function filterAndSortResults(results, reviewMap, filterInput = "all", sortMode = "suspicious") {
    const items = Array.isArray(results) ? results : [];
    const filters = normalizeFilters(filterInput);

    const lookupMeta = (r) =>
      (reviewMap && r && r.id != null && (reviewMap.get(r.id) || reviewMap.get(String(r.id)))) || {};

    const sorted = [...items].sort((a, b) => {
      const metaA = lookupMeta(a);
      const metaB = lookupMeta(b);
      const hasMediaA = metaA.has_images === true || metaA.has_video === true;
      const hasMediaB = metaB.has_images === true || metaB.has_video === true;

      if (sortMode === "media") {
        const mScoreA = hasMediaA ? 1 : 0;
        const mScoreB = hasMediaB ? 1 : 0;
        if (mScoreA !== mScoreB) {
          return mScoreB - mScoreA;
        }
        return (b.confidence || 0) - (a.confidence || 0);
      }

      const clsA = resolvePopupClassification(a && a.label).key;
      const clsB = resolvePopupClassification(b && b.label).key;
      const isSuspA = clsA === "suspicious" ? 1 : 0;
      const isSuspB = clsB === "suspicious" ? 1 : 0;
      if (isSuspA !== isSuspB) {
        return isSuspB - isSuspA;
      }
      return (b.confidence || 0) - (a.confidence || 0);
    });

    return sorted.filter((r) => {
      const meta = lookupMeta(r);
      const metaDesc = describeReviewMetadata(meta);

      // 1. Classification group
      if (filters.classification !== "all") {
        const clsKey = resolvePopupClassification(r && r.label).key;
        if (clsKey !== filters.classification) return false;
      }

      // 2. Verified purchase group (true / false / unknown kept strictly distinct)
      if (filters.verified === "verified" && metaDesc.verified.state !== "true") return false;
      if (filters.verified === "unverified" && metaDesc.verified.state !== "false") return false;
      if (filters.verified === "unknown" && metaDesc.verified.state !== "unknown") return false;

      // 3. Photo/Video group (true / false / unknown kept strictly distinct)
      if (filters.media === "with_media" && metaDesc.media.state !== "true") return false;
      if (filters.media === "no_media" && metaDesc.media.state !== "false") return false;
      if (filters.media === "unknown" && metaDesc.media.state !== "unknown") return false;

      return true;
    });
  }

  /**
   * Build classification counts, potentially deceptive percentage, and 1-5 rating
   * distribution strictly over unique analyzed reviews (zero-division safe).
   */
  function buildChartData(data, rawReviews = []) {
    const summary = (data && data.summary) || {};
    const rawResults = Array.isArray(data && data.results) ? data.results : [];
    const reviewArr = Array.isArray(rawReviews) ? rawReviews : [];

    // Identify unique usable items (excluding duplicate explicit IDs & invalid items)
    const seenIds = new Set();
    const usableIndices = [];
    for (let i = 0; i < rawResults.length; i++) {
      const r = rawResults[i] || {};
      const rev = reviewArr[i] || null;
      const revId = rev && rev.id ? String(rev.id).trim() : r.id ? String(r.id).trim() : null;
      if (rev && rev.is_extraction_artifact) continue;
      if (revId && seenIds.has(revId)) continue;
      if (revId) seenIds.add(revId);
      if (rev && rev.is_invalid) continue;
      if (r.uncertainty_reason === "empty_or_invalid_text") continue;
      usableIndices.push(i);
    }

    const declaredAnalyzed =
      summary.analyzed_count != null
        ? Number(summary.analyzed_count)
        : summary.total != null
        ? Number(summary.total)
        : usableIndices.length;

    const denominator = Math.max(0, Number.isFinite(declaredAnalyzed) ? declaredAnalyzed : 0);

    let suspiciousCount = 0;
    let uncertainCount = 0;
    let genuineCount = 0;

    if (usableIndices.length > 0 && denominator > 0) {
      usableIndices.forEach((idx) => {
        const lbl = rawResults[idx] && rawResults[idx].label;
        if (lbl === "suspicious") suspiciousCount += 1;
        else if (lbl === "genuine") genuineCount += 1;
        else uncertainCount += 1;
      });
    } else if (denominator > 0) {
      suspiciousCount = Math.min(denominator, Math.max(0, Number(summary.suspicious_count || 0)));
      uncertainCount = 0;
      genuineCount = Math.max(0, denominator - suspiciousCount);
    }

    const safePct = (num, den) => (den > 0 ? Math.round((num / den) * 1000) / 10 : 0);
    const deceptivePct =
      denominator > 0
        ? summary.suspicious_pct != null && Number.isFinite(Number(summary.suspicious_pct))
          ? Math.round(Number(summary.suspicious_pct) * 10) / 10
          : safePct(suspiciousCount, denominator)
        : 0;

    // 1-5 star rating histogram + missing ratings tracked separately
    const ratings = { "5": 0, "4": 0, "3": 0, "2": 0, "1": 0 };
    let ratedCount = 0;
    let missingRatingsCount = 0;

    if (reviewArr.length > 0 && usableIndices.length > 0) {
      usableIndices.forEach((idx) => {
        const rev = reviewArr[idx];
        const rawRating = rev ? rev.rating : null;
        if (
          rawRating !== null &&
          rawRating !== undefined &&
          typeof rawRating !== "boolean" &&
          String(rawRating).trim() !== ""
        ) {
          const num = Number(rawRating);
          if (Number.isFinite(num) && num >= 1 && num <= 5) {
            const star = String(Math.round(num));
            ratings[star] = (ratings[star] || 0) + 1;
            ratedCount += 1;
            return;
          }
        }
        missingRatingsCount += 1;
      });
    } else if (
      summary.signals &&
      summary.signals.rating_distribution &&
      summary.signals.rating_distribution.evidence &&
      summary.signals.rating_distribution.evidence.distribution
    ) {
      const dist = summary.signals.rating_distribution.evidence.distribution;
      ["5", "4", "3", "2", "1"].forEach((star) => {
        const cnt = Math.max(0, Number(dist[star] || 0));
        ratings[star] = cnt;
        ratedCount += cnt;
      });
      missingRatingsCount = Math.max(0, denominator - ratedCount);
    } else if (reviewArr.length > 0 && rawResults.length === 0) {
      // Summary-only with rawReviews fallback (dedup by id)
      const revSeen = new Set();
      reviewArr.forEach((rev) => {
        if (!rev || typeof rev !== "object") return;
        const rid = rev.id ? String(rev.id).trim() : null;
        if (rev.is_extraction_artifact) return;
        if (rid && revSeen.has(rid)) return;
        if (rid) revSeen.add(rid);
        if (rev.is_invalid) return;
        const rawRating = rev.rating;
        if (rawRating !== null && rawRating !== undefined && typeof rawRating !== "boolean") {
          const num = Number(rawRating);
          if (Number.isFinite(num) && num >= 1 && num <= 5) {
            ratings[String(Math.round(num))] += 1;
            ratedCount += 1;
            return;
          }
        }
        missingRatingsCount += 1;
      });
    } else {
      missingRatingsCount = denominator;
    }

    const ratingBars = ["5", "4", "3", "2", "1"].map((star) => {
      const count = ratings[star];
      return {
        star,
        count,
        pctOfAnalyzed: safePct(count, denominator),
        pctOfRated: safePct(count, ratedCount),
      };
    });

    return {
      denominator,
      isEmpty: denominator === 0,
      classification: {
        suspiciousCount,
        uncertainCount,
        genuineCount,
        suspiciousPct: safePct(suspiciousCount, denominator),
        uncertainPct: safePct(uncertainCount, denominator),
        genuinePct: safePct(genuineCount, denominator),
        deceptivePct,
      },
      ratings: {
        ratedCount,
        missingRatingsCount,
        missingRatingsPct: safePct(missingRatingsCount, denominator),
        bars: ratingBars,
      },
    };
  }

  /**
   * Convert API payload + extracted reviews into a clean presentation model.
   * Decouples UI rendering from API/storage transport structures.
   * @param {object} data
   * @param {Array<object>} rawReviews
   * @param {object} [productContext]
   * @param {object} [options]
   * @returns {object|null}
   */
  function buildDashboardViewModel(data, rawReviews = [], productContext = null, options = {}) {
    if (!data || !data.summary) return null;

    const { summary, results } = data;
    const reviewMap = buildReviewMetadataMap(rawReviews);
    const analyzedCount =
      summary.analyzed_count ?? summary.total ?? (Array.isArray(rawReviews) ? rawReviews.length : 0);
    const excludedCount = summary.excluded_count ?? 0;
    const availableTotal = summary.available_total ?? null;
    const breakdown = summary.product_score_breakdown || null;

    const rawScore = summary.product_genuineness_score;
    const isScoreUnavailable =
      rawScore === null ||
      rawScore === undefined ||
      Number.isNaN(Number(rawScore)) ||
      (breakdown && breakdown.availability === "unavailable") ||
      summary.product_genuineness_label === "Unavailable";

    const clampedScore = isScoreUnavailable
      ? null
      : Math.max(0, Math.min(100, Math.round(Number(rawScore))));

    const band = resolveScoreBand(
      clampedScore,
      summary.product_genuineness_label || (breakdown && breakdown.label) || null
    );

    let descText = band.description;
    if (isScoreUnavailable && breakdown && breakdown.unavailable_reason) {
      descText = breakdown.unavailable_reason;
    }

    const factorCoveragePct =
      breakdown && breakdown.coverage && breakdown.coverage.factor_coverage_pct != null
        ? Math.round(Number(breakdown.coverage.factor_coverage_pct))
        : null;
    const scoringVersion = (breakdown && breakdown.scoring_version) || null;
    const capsApplied = (breakdown && Array.isArray(breakdown.caps_applied) ? breakdown.caps_applied : []);
    const heuristicDisclaimer =
      (breakdown && breakdown.disclaimer) || DEFAULT_HEURISTIC_DISCLAIMER;

    const partialInfo = computePartialStatus(summary, {
      isScoreUnavailable,
      analyzedCount,
      availableTotal,
      excludedCount,
    });

    const mediaPct = Math.round(summary.media_review_pct ?? 0);
    const suspPct = Math.round(summary.suspicious_pct ?? 0);
    const sellerText =
      summary.seller_confidence != null ? `${(summary.seller_confidence / 20.0).toFixed(1)}/5.0` : "N/A";
    const sellerSubText =
      summary.seller_confidence != null
        ? `Seller Rating: ${(summary.seller_confidence / 20.0).toFixed(1)}/5.0`
        : "Seller Rating: Not available";

    return {
      productContext: productContext || deriveProductContext({}),
      totalCount: analyzedCount,
      analyzedCount,
      excludedCount,
      availableTotal,
      isScoreUnavailable,
      clampedScore,
      displayScoreText: isScoreUnavailable ? "N/A" : String(clampedScore),
      ariaValuetext: isScoreUnavailable
        ? "Unavailable — insufficient review evidence"
        : `${clampedScore} out of 100 — ${band.label}`,
      verdict: band.label,
      headlineText: band.headline,
      descText,
      themeClass: band.theme,
      heuristicDisclaimer,
      factorCoveragePct,
      scoringVersion,
      capsApplied,
      components: formatComponentRows(breakdown),
      isStale: Boolean(options.isStale),
      isPartial: partialInfo.isPartial,
      partialReason: partialInfo.reason,
      volumeRisk: summary.volume_risk || null,
      mediaPct,
      suspPct,
      sellerText,
      sellerSubText,
      suspiciousCount: summary.suspicious_count || 0,
      reliabilityScore: Math.round(summary.reliability_score ?? 0),
      reliabilityLabel: summary.reliability_label || "Moderate",
      insights: Array.isArray(summary.insights) ? summary.insights.slice(0, 3) : [],
      charts: buildChartData(data, rawReviews),
      results: Array.isArray(results) ? results : [],
      reviewMap,
    };
  }

  /**
   * Collect all popup DOM element handles once.
   * @param {Document} doc
   */
  function collectDomRefs(doc) {
    return {
      appContainer: doc.getElementById("app-container"),
      views: {
        idle: doc.getElementById("state-idle"),
        loading: doc.getElementById("state-loading"),
        error: doc.getElementById("state-error"),
        results: doc.getElementById("state-results"),
      },
      statusPill: doc.getElementById("analysis-status-pill"),
      productContextBar: doc.getElementById("product-context"),
      productSite: doc.getElementById("product-site"),
      productTitle: doc.getElementById("product-title"),
      productUrl: doc.getElementById("product-url"),
      analysisStatusText: doc.getElementById("analysis-status-text"),
      analyzeBtn: doc.getElementById("analyze-btn"),
      retryBtn: doc.getElementById("retry-btn"),
      highlightToggleBtn: doc.getElementById("highlight-toggle-btn"),
      highlightResetBtn: doc.getElementById("highlight-reset-btn"),
      highlightStatusText: doc.getElementById("highlight-status-text"),
      reanalyzeBtn: doc.getElementById("reanalyze-btn"),
      loadingText: doc.getElementById("loading-text"),
      errorTitle: doc.getElementById("error-title"),
      errorMessage: doc.getElementById("error-message"),
      errorHelp: doc.getElementById("error-help"),
      volumeRiskBanner: doc.getElementById("volume-risk-banner"),
      volumeRiskText: doc.getElementById("volume-risk-text"),
      staleCacheBanner: doc.getElementById("stale-cache-banner"),
      staleCacheText: doc.getElementById("stale-cache-text"),
      partialStateBanner: doc.getElementById("partial-state-banner"),
      partialStateText: doc.getElementById("partial-state-text"),
      genuinenessVerdict: doc.getElementById("genuineness-verdict"),
      genuinenessVerdictBadge: doc.getElementById("genuineness-verdict-badge"),
      genuinenessCircle: doc.getElementById("genuineness-circle"),
      productGenuinenessScore: doc.getElementById("product-genuineness-score"),
      scoreUnit: doc.getElementById("score-unit"),
      scoreProgressbar: doc.getElementById("score-progressbar"),
      scoreHeuristicNote: doc.getElementById("score-heuristic-note"),
      coverageAnalyzed: doc.getElementById("coverage-analyzed"),
      coverageSignal: doc.getElementById("coverage-signal"),
      coverageVersion: doc.getElementById("coverage-version"),
      scoreBreakdownSection: doc.getElementById("score-breakdown-section"),
      scoreComponentsList: doc.getElementById("score-components-list"),
      verdictHeadline: doc.getElementById("verdict-headline"),
      verdictDescription: doc.getElementById("verdict-description"),
      statMediaPct: doc.getElementById("stat-media-pct"),
      statMediaLabel: doc.getElementById("stat-media-label"),
      statSuspiciousPct: doc.getElementById("stat-suspicious-pct"),
      statSuspiciousLabel: doc.getElementById("stat-suspicious-label"),
      statSellerRating: doc.getElementById("stat-seller-rating"),
      statSellerLabel: doc.getElementById("stat-seller-label"),
      reliabilityScore: doc.getElementById("reliability-score"),
      reliabilityLabel: doc.getElementById("reliability-label"),
      gaugeFill: doc.getElementById("gauge-fill"),
      statTotal: doc.getElementById("stat-total"),
      statSuspicious: doc.getElementById("stat-suspicious"),
      insightsContainer: doc.getElementById("insights-container"),
      insightsList: doc.getElementById("insights-list"),
      chartsSection: doc.getElementById("charts-section"),
      deceptiveSharePill: doc.getElementById("deceptive-share-pill"),
      classificationChartSvg: doc.getElementById("classification-chart-svg"),
      clsChartTitle: doc.getElementById("cls-chart-title"),
      clsChartDesc: doc.getElementById("cls-chart-desc"),
      clsBarEmpty: doc.getElementById("cls-bar-empty"),
      clsBarSuspicious: doc.getElementById("cls-bar-suspicious"),
      clsBarUncertain: doc.getElementById("cls-bar-uncertain"),
      clsBarGenuine: doc.getElementById("cls-bar-genuine"),
      classificationChartLegend: doc.getElementById("classification-chart-legend"),
      classificationChartSummary: doc.getElementById("classification-chart-summary"),
      ratingChartBadge: doc.getElementById("rating-chart-badge"),
      ratingDistributionChart: doc.getElementById("rating-distribution-chart"),
      ratingMissingRow: doc.getElementById("rating-missing-row"),
      ratingChartSummary: doc.getElementById("rating-chart-summary"),
      reviewsHeaderCount: doc.getElementById("reviews-header-count"),
      reviewsList: doc.getElementById("reviews-list"),
      reviewsEmpty: doc.getElementById("reviews-empty"),
      reviewsEmptyActions: doc.getElementById("reviews-empty-actions"),
      emptyResetFiltersBtn: doc.getElementById("empty-reset-filters-btn"),
      filterChips: doc.querySelectorAll(".filter-chips .chip"),
      filterClassification: doc.getElementById("filter-classification"),
      filterVerified: doc.getElementById("filter-verified"),
      filterMedia: doc.getElementById("filter-media"),
      activeFiltersSummary: doc.getElementById("active-filters-summary"),
      resetFiltersBtn: doc.getElementById("reset-filters-btn"),
      sortToggleBtn: doc.getElementById("sort-toggle-btn"),
      sortToggleText: doc.getElementById("sort-toggle-text"),
      footerVersion: doc.getElementById("footer-version"),
    };
  }

  /**
   * Render product context banner safely via textContent.
   */
  function renderProductContext(dom, context) {
    if (!dom.productContextBar || !context) return;
    if (context.hasContext) {
      dom.productContextBar.classList.remove("hidden");
    } else {
      dom.productContextBar.classList.add("hidden");
    }
    if (dom.productSite) dom.productSite.textContent = context.siteLabel;
    if (dom.productTitle) dom.productTitle.textContent = context.title;
    if (dom.productUrl) dom.productUrl.textContent = context.displayUrl;
  }

  /**
   * Render analysis status pill & text across dashboard states.
   */
  function renderAnalysisStatus(dom, statusKind, statusMessage, pillLabel) {
    if (dom.statusPill) {
      dom.statusPill.className = `status-pill status-${statusKind}`;
      dom.statusPill.textContent = pillLabel;
    }
    if (dom.analysisStatusText && statusMessage) {
      dom.analysisStatusText.textContent = statusMessage;
    }
  }

  /**
   * Render accessible native SVG/CSS classification & rating distribution charts.
   */
  function renderCharts(doc, dom, chartData) {
    if (!chartData) return;

    const den = chartData.denominator;
    const cls = chartData.classification;
    const svgWidth = 300;

    if (dom.deceptiveSharePill) {
      dom.deceptiveSharePill.textContent =
        den > 0 ? `${cls.deceptivePct}% potentially deceptive` : "0% potentially deceptive";
      dom.deceptiveSharePill.className =
        den > 0 && cls.deceptivePct >= 30
          ? "deceptive-share-pill pill-risky"
          : "deceptive-share-pill";
    }

    const suspW = den > 0 ? (cls.suspiciousCount / den) * svgWidth : 0;
    const uncW = den > 0 ? (cls.uncertainCount / den) * svgWidth : 0;
    const genW = den > 0 ? Math.max(0, svgWidth - suspW - uncW) : 0;

    if (dom.clsBarEmpty) dom.clsBarEmpty.setAttribute("width", den > 0 ? "0" : String(svgWidth));
    if (dom.clsBarSuspicious) {
      dom.clsBarSuspicious.setAttribute("x", "0");
      dom.clsBarSuspicious.setAttribute("width", suspW.toFixed(2));
    }
    if (dom.clsBarUncertain) {
      dom.clsBarUncertain.setAttribute("x", suspW.toFixed(2));
      dom.clsBarUncertain.setAttribute("width", uncW.toFixed(2));
    }
    if (dom.clsBarGenuine) {
      dom.clsBarGenuine.setAttribute("x", (suspW + uncW).toFixed(2));
      dom.clsBarGenuine.setAttribute("width", genW.toFixed(2));
    }

    const clsTextSummary =
      den > 0
        ? `Across ${den} unique analyzed review(s): ${cls.suspiciousCount} suspicious (${cls.suspiciousPct}%), ${cls.uncertainCount} uncertain (${cls.uncertainPct}%), ${cls.genuineCount} genuine (${cls.genuinePct}%).`
        : "0 unique analyzed reviews — no classification chart data available.";

    if (dom.clsChartDesc) dom.clsChartDesc.textContent = clsTextSummary;
    if (dom.classificationChartSummary) dom.classificationChartSummary.textContent = clsTextSummary;

    if (dom.classificationChartLegend) {
      dom.classificationChartLegend.replaceChildren();
      const legendEntries = [
        { clsName: "dot-suspicious", label: `Suspicious: ${cls.suspiciousCount} (${cls.suspiciousPct}%)` },
        { clsName: "dot-uncertain", label: `Uncertain: ${cls.uncertainCount} (${cls.uncertainPct}%)` },
        { clsName: "dot-genuine", label: `Genuine: ${cls.genuineCount} (${cls.genuinePct}%)` },
      ];
      legendEntries.forEach((entry) => {
        const li = doc.createElement("li");
        li.className = "chart-legend-item";
        const dot = doc.createElement("span");
        dot.className = `legend-dot ${entry.clsName}`;
        dot.setAttribute("aria-hidden", "true");
        li.appendChild(dot);
        li.appendChild(doc.createTextNode(entry.label));
        dom.classificationChartLegend.appendChild(li);
      });
    }

    // 1-5 Star Rating Distribution & Separate Missing Ratings Row
    const rat = chartData.ratings;
    if (dom.ratingChartBadge) {
      dom.ratingChartBadge.textContent = `${rat.ratedCount} of ${den} rated`;
    }
    if (dom.ratingDistributionChart) {
      dom.ratingDistributionChart.replaceChildren();
      rat.bars.forEach((bar) => {
        const row = doc.createElement("div");
        row.className = "rating-bar-row";

        const starEl = doc.createElement("span");
        starEl.className = "rating-star-label";
        starEl.textContent = `${bar.star} ★`;

        const track = doc.createElement("div");
        track.className = "rating-bar-track";
        track.setAttribute("role", "img");
        track.setAttribute(
          "aria-label",
          `${bar.star} stars: ${bar.count} of ${den} unique analyzed reviews (${bar.pctOfAnalyzed}%)`
        );

        const fill = doc.createElement("div");
        fill.className = "rating-bar-fill";
        fill.style.width = `${bar.pctOfAnalyzed}%`;
        track.appendChild(fill);

        const countEl = doc.createElement("span");
        countEl.className = "rating-bar-count";
        countEl.textContent = `${bar.count} (${bar.pctOfAnalyzed}%)`;

        row.appendChild(starEl);
        row.appendChild(track);
        row.appendChild(countEl);
        dom.ratingDistributionChart.appendChild(row);
      });
    }

    if (dom.ratingMissingRow) {
      dom.ratingMissingRow.textContent = `Missing / unrated: ${rat.missingRatingsCount} of ${den} (${rat.missingRatingsPct}%)`;
    }

    if (dom.ratingChartSummary) {
      if (den === 0) {
        dom.ratingChartSummary.textContent = "No unique analyzed reviews available for rating distribution.";
      } else if (rat.ratedCount === 0) {
        dom.ratingChartSummary.textContent = `All ${den} unique analyzed reviews are missing star ratings.`;
      } else {
        dom.ratingChartSummary.textContent = `${rat.ratedCount} rated review(s) and ${rat.missingRatingsCount} missing rating(s) out of ${den} unique analyzed reviews.`;
      }
    }
  }

  /**
   * Render filtered & sorted review cards into dom.reviewsList strictly via textContent.
   */
  function renderReviewsList(doc, dom, results, reviewMap, uiState) {
    if (!dom.reviewsList) return;
    dom.reviewsList.replaceChildren();

    const filters = normalizeFilters(uiState && (uiState.filters || uiState.filter));
    const currentSort = (uiState && uiState.sort) || "suspicious";
    const totalCount = Array.isArray(results) ? results.length : 0;
    const filtered = filterAndSortResults(results, reviewMap, filters, currentSort);

    syncFilterControls(dom, { filters });

    if (dom.reviewsHeaderCount) {
      dom.reviewsHeaderCount.textContent = `Reviews (${filtered.length} of ${totalCount})`;
    }

    if (dom.reviewsEmpty) {
      if (filtered.length === 0) {
        if (totalCount === 0) {
          dom.reviewsEmpty.textContent = "No reviews are available to display.";
          if (dom.reviewsEmptyActions) dom.reviewsEmptyActions.classList.add("hidden");
        } else {
          const desc = describeActiveFilters(filters);
          const filterLabelText = desc.labels.length > 0 ? desc.labels.join(" + ") : "selected criteria";
          dom.reviewsEmpty.textContent = `No reviews match (${filterLabelText}) across ${totalCount} analyzed reviews. Try resetting or loosening a filter.`;
          if (dom.reviewsEmptyActions) dom.reviewsEmptyActions.classList.remove("hidden");
        }
        dom.reviewsEmpty.classList.remove("hidden");
      } else {
        dom.reviewsEmpty.classList.add("hidden");
        if (dom.reviewsEmptyActions) dom.reviewsEmptyActions.classList.add("hidden");
      }
    }

    filtered.forEach((r, idx) => {
      const indicator = resolvePopupClassification(r && r.label);
      const cardId = r && r.id != null ? String(r.id) : `r_${idx + 1}`;
      const item = doc.createElement("article");
      item.className = "review-item";
      item.classList.add(indicator.cardClass);
      item.setAttribute("data-review-id", cardId);

      // Strict ID matching so filtering/sorting never cross-wires metadata across cards
      const meta = (reviewMap && r && r.id != null && reviewMap.get(String(r.id))) || {};
      const metaDesc = describeReviewMetadata(meta);
      const hasMedia = metaDesc.media.state === "true";

      const header = doc.createElement("div");
      header.className = "review-item-header";

      const badgeGroup = doc.createElement("div");
      badgeGroup.className = "review-badge-group";

      const badge = doc.createElement("span");
      badge.className = `badge ${indicator.badgeClass}`;
      badge.setAttribute("role", "status");
      badge.setAttribute("aria-label", indicator.ariaLabel);

      const badgeIcon = doc.createElement("span");
      badgeIcon.className = "badge-symbol";
      badgeIcon.setAttribute("aria-hidden", "true");
      badgeIcon.textContent = indicator.icon;

      badge.appendChild(badgeIcon);
      badge.appendChild(doc.createTextNode(` ${indicator.label}`));
      badgeGroup.appendChild(badge);

      const mediaBadge = doc.createElement("span");
      mediaBadge.className = `badge ${metaDesc.media.badgeClass}`;
      mediaBadge.setAttribute("aria-label", metaDesc.media.ariaLabel);
      if (hasMedia) {
        const camSvg = doc.createElementNS("http://www.w3.org/2000/svg", "svg");
        camSvg.setAttribute("class", "badge-inline-icon");
        camSvg.setAttribute("aria-hidden", "true");
        camSvg.setAttribute("viewBox", "0 0 24 24");
        camSvg.setAttribute("fill", "none");
        camSvg.setAttribute("stroke", "currentColor");
        camSvg.setAttribute("stroke-width", "2");
        camSvg.setAttribute("stroke-linecap", "round");
        camSvg.setAttribute("stroke-linejoin", "round");
        const camPath = doc.createElementNS("http://www.w3.org/2000/svg", "path");
        camPath.setAttribute(
          "d",
          "M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"
        );
        const camCircle = doc.createElementNS("http://www.w3.org/2000/svg", "circle");
        camCircle.setAttribute("cx", "12");
        camCircle.setAttribute("cy", "13");
        camCircle.setAttribute("r", "4");
        camSvg.appendChild(camPath);
        camSvg.appendChild(camCircle);
        mediaBadge.appendChild(camSvg);
        mediaBadge.appendChild(doc.createTextNode(` ${metaDesc.media.text}`));
      } else {
        mediaBadge.textContent = metaDesc.media.text;
      }
      badgeGroup.appendChild(mediaBadge);

      const verifiedBadge = doc.createElement("span");
      verifiedBadge.className = `badge ${metaDesc.verified.badgeClass}`;
      verifiedBadge.setAttribute("aria-label", metaDesc.verified.ariaLabel);
      verifiedBadge.textContent = metaDesc.verified.text;
      badgeGroup.appendChild(verifiedBadge);

      header.appendChild(badgeGroup);

      const confSpan = doc.createElement("span");
      confSpan.className = "confidence-val";
      if (r && r.confidence != null && r.calibration_status !== "unavailable") {
        confSpan.textContent = `${Math.round(r.confidence * 100)}% confidence`;
      } else {
        confSpan.textContent = "Confidence unavailable";
      }
      header.appendChild(confSpan);
      item.appendChild(header);

      if (hasMedia) {
        const mediaHighlight = doc.createElement("div");
        mediaHighlight.className = "media-trust-highlight";

        const highlightIcon = doc.createElement("span");
        highlightIcon.className = "highlight-icon";
        highlightIcon.setAttribute("aria-hidden", "true");
        highlightIcon.textContent = "📷";

        const highlightBody = doc.createElement("div");
        highlightBody.className = "highlight-body";

        const highlightBold = doc.createElement("strong");
        highlightBold.textContent = "Media Verified: ";
        const highlightDesc = doc.createTextNode(
          "Customer photo/video evidence physically validates receipt. Media-backed reviews receive higher authenticity weight in the reliability model."
        );

        highlightBody.appendChild(highlightBold);
        highlightBody.appendChild(highlightDesc);
        mediaHighlight.appendChild(highlightIcon);
        mediaHighlight.appendChild(highlightBody);
        item.appendChild(mediaHighlight);
      }

      const fullCleanText = sanitizeReviewSnippet(meta.text || (r && r.text) || "", 0);
      const isLongText = fullCleanText.length > 120;
      const collapsedText = isLongText ? `${fullCleanText.substring(0, 120)}…` : fullCleanText;

      const textElId = `review-text-${idx}`;
      const snippetEl = doc.createElement("p");
      snippetEl.id = textElId;
      snippetEl.className = "review-snippet";
      snippetEl.textContent = collapsedText || "(Review text not available)";
      item.appendChild(snippetEl);

      const actionsRow = doc.createElement("div");
      actionsRow.className = "card-actions-row";

      if (isLongText) {
        const textToggleBtn = doc.createElement("button");
        textToggleBtn.type = "button";
        textToggleBtn.className = "text-expand-toggle";
        textToggleBtn.textContent = "Show full text ▾";
        textToggleBtn.setAttribute("aria-expanded", "false");
        textToggleBtn.setAttribute("aria-controls", textElId);
        textToggleBtn.addEventListener("click", () => {
          const expanded = textToggleBtn.getAttribute("aria-expanded") === "true";
          if (expanded) {
            snippetEl.textContent = collapsedText;
            textToggleBtn.textContent = "Show full text ▾";
            textToggleBtn.setAttribute("aria-expanded", "false");
          } else {
            snippetEl.textContent = fullCleanText;
            textToggleBtn.textContent = "Show less ▴";
            textToggleBtn.setAttribute("aria-expanded", "true");
          }
        });
        actionsRow.appendChild(textToggleBtn);
      }

      const reasonsBoxId = `reasons-box-${idx}`;
      const toggleBtn = doc.createElement("button");
      toggleBtn.type = "button";
      toggleBtn.className = "why-toggle";
      toggleBtn.textContent = "Why? ▾";
      toggleBtn.setAttribute("aria-expanded", "false");
      toggleBtn.setAttribute("aria-controls", reasonsBoxId);
      actionsRow.appendChild(toggleBtn);
      item.appendChild(actionsRow);

      const reasonsBox = doc.createElement("div");
      reasonsBox.id = reasonsBoxId;
      reasonsBox.className = "reasons-box hidden";

      if (r && Array.isArray(r.reasons) && r.reasons.length > 0) {
        const ul = doc.createElement("ul");
        ul.className = "reasons-list";
        r.reasons.forEach((reason) => {
          const li = doc.createElement("li");
          li.textContent = reason.text;
          ul.appendChild(li);
        });
        reasonsBox.appendChild(ul);
      } else {
        const emptyMsg = doc.createElement("p");
        emptyMsg.className = "reasons-empty";
        emptyMsg.textContent = "No specific flags triggered.";
        reasonsBox.appendChild(emptyMsg);
      }
      item.appendChild(reasonsBox);

      toggleBtn.addEventListener("click", () => {
        const isCollapsed = reasonsBox.classList.contains("hidden");
        if (isCollapsed) {
          reasonsBox.classList.remove("hidden");
          toggleBtn.textContent = "Hide reasons ▴";
          toggleBtn.setAttribute("aria-expanded", "true");
        } else {
          reasonsBox.classList.add("hidden");
          toggleBtn.textContent = "Why? ▾";
          toggleBtn.setAttribute("aria-expanded", "false");
        }
      });

      dom.reviewsList.appendChild(item);
    });
  }

  /**
   * Render a complete dashboard ViewModel into DOM elements without invoking APIs.
   */
  function renderDashboard(doc, dom, viewModel, uiState = { filter: "all", sort: "suspicious" }) {
    if (!viewModel) return;

    renderProductContext(dom, viewModel.productContext);
    const resolvedStatusKind = viewModel.isPartial ? "partial" : viewModel.isStale ? "ready" : "success";
    const resolvedPillLabel = viewModel.isStale
      ? "Cached"
      : viewModel.isPartial
      ? "Partial"
      : "Complete";
    const resolvedStatusMessage = viewModel.isStale
      ? `Showing cached analysis (${viewModel.analyzedCount} usable).`
      : viewModel.isPartial
      ? viewModel.partialReason || `Partial analysis (${viewModel.analyzedCount} usable).`
      : `Analyzed ${viewModel.analyzedCount} usable review(s).`;

    renderAnalysisStatus(dom, resolvedStatusKind, resolvedStatusMessage, resolvedPillLabel);
    if (dom.appContainer && dom.appContainer.setAttribute) {
      dom.appContainer.setAttribute("data-ui-state", viewModel.isPartial ? "partial" : "success");
    }

    if (dom.staleCacheBanner) {
      if (viewModel.isStale) {
        dom.staleCacheBanner.classList.remove("hidden");
      } else {
        dom.staleCacheBanner.classList.add("hidden");
      }
    }

    if (dom.partialStateBanner) {
      if (viewModel.isPartial) {
        if (dom.partialStateText) {
          dom.partialStateText.textContent = viewModel.partialReason || "Partial results shown.";
        }
        dom.partialStateBanner.classList.remove("hidden");
      } else {
        dom.partialStateBanner.classList.add("hidden");
      }
    }

    if (dom.genuinenessVerdict) {
      dom.genuinenessVerdict.textContent = viewModel.verdict;
      dom.genuinenessVerdict.className = `genuineness-verdict verdict-${viewModel.themeClass}`;
    }

    if (dom.genuinenessVerdictBadge) {
      dom.genuinenessVerdictBadge.textContent = viewModel.verdict;
      dom.genuinenessVerdictBadge.className = `verdict-pill pill-${viewModel.themeClass}`;
    }

    if (dom.productGenuinenessScore) {
      dom.productGenuinenessScore.textContent = viewModel.displayScoreText;
      dom.productGenuinenessScore.className = viewModel.isScoreUnavailable
        ? "score-large score-unavailable"
        : "score-large";
    }
    if (dom.scoreUnit) {
      dom.scoreUnit.className = viewModel.isScoreUnavailable ? "score-pct hidden" : "score-pct";
    }

    if (dom.verdictHeadline) dom.verdictHeadline.textContent = viewModel.headlineText;
    if (dom.verdictDescription) dom.verdictDescription.textContent = viewModel.descText;
    if (dom.scoreHeuristicNote) dom.scoreHeuristicNote.textContent = viewModel.heuristicDisclaimer;

    if (dom.coverageAnalyzed) {
      let analyzedMsg = `Analyzed: ${viewModel.analyzedCount} usable`;
      if (viewModel.excludedCount > 0) analyzedMsg += ` (${viewModel.excludedCount} excluded)`;
      if (viewModel.availableTotal != null) analyzedMsg += ` of ${viewModel.availableTotal}`;
      dom.coverageAnalyzed.textContent = analyzedMsg;
    }
    if (dom.coverageSignal) {
      dom.coverageSignal.textContent =
        viewModel.factorCoveragePct != null
          ? `Signal Coverage: ${viewModel.factorCoveragePct}%`
          : "Signal Coverage: --";
    }
    if (dom.coverageVersion) {
      if (viewModel.scoringVersion) {
        dom.coverageVersion.textContent = `Scoring v${viewModel.scoringVersion}`;
        dom.coverageVersion.classList.remove("hidden");
      } else {
        dom.coverageVersion.classList.add("hidden");
      }
    }

    const numericProgress = viewModel.isScoreUnavailable ? 0 : viewModel.clampedScore;

    if (dom.scoreProgressbar) {
      dom.scoreProgressbar.setAttribute("aria-valuetext", viewModel.ariaValuetext);
      if (viewModel.isScoreUnavailable) {
        if (typeof dom.scoreProgressbar.removeAttribute === "function") {
          dom.scoreProgressbar.removeAttribute("aria-valuenow");
        }
      } else {
        dom.scoreProgressbar.setAttribute("aria-valuenow", String(viewModel.clampedScore));
      }
    }

    if (dom.genuinenessCircle) {
      const circumference = 301.59;
      const strokeOffset = circumference * (1 - numericProgress / 100);
      dom.genuinenessCircle.style.strokeDasharray = `${circumference}`;
      dom.genuinenessCircle.style.strokeDashoffset = `${strokeOffset}`;
      const strokeColorClass =
        viewModel.themeClass === "unavailable"
          ? "stroke-muted"
          : viewModel.themeClass === "likely"
          ? "stroke-green"
          : viewModel.themeClass === "moderate"
          ? "stroke-amber"
          : "stroke-red";
      dom.genuinenessCircle.className = `gauge-circle-fill ${strokeColorClass}`;
    }

    if (dom.gaugeFill) {
      dom.gaugeFill.style.width = `${numericProgress}%`;
      dom.gaugeFill.className = "gauge-fill";
      if (viewModel.themeClass === "unavailable") {
        dom.gaugeFill.classList.add("gauge-muted");
      } else if (viewModel.themeClass === "likely") {
        dom.gaugeFill.classList.add("gauge-green");
      } else if (viewModel.themeClass === "moderate") {
        dom.gaugeFill.classList.add("gauge-amber");
      } else {
        dom.gaugeFill.classList.add("gauge-red");
      }
    }

    const volumeRisk = viewModel.volumeRisk;
    if (volumeRisk && volumeRisk.is_risky) {
      if (dom.volumeRiskBanner) {
        dom.volumeRiskBanner.classList.remove("hidden");
        dom.volumeRiskBanner.className =
          volumeRisk.level === "High"
            ? "volume-risk-banner volume-risk-high"
            : "volume-risk-banner volume-risk-moderate";
      }
      if (dom.volumeRiskText) {
        const displayCount = volumeRisk.analyzed_count ?? viewModel.totalCount;
        dom.volumeRiskText.textContent = volumeRisk.warning
          ? `⚠️ ${volumeRisk.warning}`
          : `⚠️ Risky to Invest: Only ${displayCount} reviews found. Sample size too small for full confidence.`;
      }
    } else if (dom.volumeRiskBanner) {
      dom.volumeRiskBanner.classList.add("hidden");
    }

    if (dom.statMediaPct) dom.statMediaPct.textContent = `${viewModel.mediaPct}%`;
    if (dom.statMediaLabel) dom.statMediaLabel.textContent = `${viewModel.mediaPct}% reviews with photos/videos`;

    if (dom.statSuspiciousPct) dom.statSuspiciousPct.textContent = `${viewModel.suspPct}%`;
    if (dom.statSuspiciousLabel) dom.statSuspiciousLabel.textContent = `${viewModel.suspPct}% flagged suspicious`;

    if (dom.statSellerRating) dom.statSellerRating.textContent = viewModel.sellerText;
    if (dom.statSellerLabel) dom.statSellerLabel.textContent = viewModel.sellerSubText;

    if (dom.statTotal) dom.statTotal.textContent = String(viewModel.totalCount);
    if (dom.statSuspicious) dom.statSuspicious.textContent = String(viewModel.suspiciousCount);
    if (dom.reliabilityScore) dom.reliabilityScore.textContent = String(viewModel.reliabilityScore);
    if (dom.reliabilityLabel) {
      dom.reliabilityLabel.textContent = viewModel.reliabilityLabel;
      dom.reliabilityLabel.className = "badge";
      if (viewModel.reliabilityScore >= 70) dom.reliabilityLabel.classList.add("badge-high");
      else if (viewModel.reliabilityScore >= 40) dom.reliabilityLabel.classList.add("badge-moderate");
      else dom.reliabilityLabel.classList.add("badge-low");
    }

    if (dom.scoreBreakdownSection && dom.scoreComponentsList) {
      dom.scoreComponentsList.replaceChildren();
      if (viewModel.components.length > 0) {
        viewModel.components.forEach((comp) => {
          const li = doc.createElement("li");
          li.className = "score-component-item";

          const rowHead = doc.createElement("div");
          rowHead.className = "score-component-header";

          const nameSpan = doc.createElement("span");
          nameSpan.className = "score-component-name";
          nameSpan.textContent = comp.name;

          const metaSpan = doc.createElement("span");
          metaSpan.className = "score-component-meta";
          metaSpan.textContent = comp.available
            ? `${comp.pctVal}% (weight ${comp.effWeightPct}%)`
            : "Unavailable (excluded)";

          rowHead.appendChild(nameSpan);
          rowHead.appendChild(metaSpan);
          li.appendChild(rowHead);

          const track = doc.createElement("div");
          track.className = "score-component-bar-track";
          const fill = doc.createElement("div");
          fill.className = "score-component-bar-fill";
          fill.style.width = comp.available ? `${comp.pctVal}%` : "0%";
          track.appendChild(fill);
          li.appendChild(track);

          dom.scoreComponentsList.appendChild(li);
        });
        dom.scoreBreakdownSection.classList.remove("hidden");
      } else {
        dom.scoreBreakdownSection.classList.add("hidden");
      }
    }

    if (dom.insightsContainer && dom.insightsList) {
      dom.insightsList.replaceChildren();
      if (viewModel.insights.length > 0) {
        viewModel.insights.forEach((ins) => {
          const li = doc.createElement("li");
          li.textContent = ins;
          dom.insightsList.appendChild(li);
        });
        dom.insightsContainer.classList.remove("hidden");
      } else {
        dom.insightsContainer.classList.add("hidden");
      }
    }

    renderCharts(doc, dom, viewModel.charts);
    renderReviewsList(doc, dom, viewModel.results, viewModel.reviewMap, uiState);
  }

  /**
   * Initialize interactive popup controller bound to DOM + Chrome runtime.
   */
  function initReviewLensPopup(doc = typeof document !== "undefined" ? document : null, initOptions = {}) {
    if (!doc) return null;

    const dom = collectDomRefs(doc);
    const swRetryDelayMs =
      typeof initOptions.swRetryDelayMs === "number" && initOptions.swRetryDelayMs >= 0
        ? initOptions.swRetryDelayMs
        : typeof EXT_CONFIG.SW_WAKEUP_RETRY_DELAY_MS === "number"
        ? EXT_CONFIG.SW_WAKEUP_RETRY_DELAY_MS
        : 200;
    const healthTimeoutMs =
      typeof initOptions.healthTimeoutMs === "number" && initOptions.healthTimeoutMs > 0
        ? initOptions.healthTimeoutMs
        : typeof EXT_CONFIG.HEALTH_TIMEOUT_MS === "number"
        ? EXT_CONFIG.HEALTH_TIMEOUT_MS
        : 3000;

    let currentTabId = null;
    let currentUrl = "";
    let currentTitle = "";
    let currentAnalysisData = null;
    let currentReviews = [];
    let requestCounter = 0;
    let activeRequestId = null;
    let inFlightRequest = null;

    const uiState = {
      status: "idle",
      filter: "all",
      filters: { ...DEFAULT_FILTERS },
      sort: "suspicious",
      highlightEnabled: false,
    };

    function setLifecycleStatus(nextStatus) {
      uiState.status = nextStatus;
      if (dom.appContainer && dom.appContainer.setAttribute) {
        dom.appContainer.setAttribute("data-ui-state", nextStatus);
      }
    }

    function setActionButtonsDisabled(disabled) {
      [dom.analyzeBtn, dom.reanalyzeBtn, dom.retryBtn].forEach((btn) => {
        if (btn) {
          btn.disabled = Boolean(disabled);
          if (btn.setAttribute) btn.setAttribute("aria-busy", disabled ? "true" : "false");
        }
      });
    }

    function nextRequestId() {
      requestCounter += 1;
      return `req_${requestCounter}`;
    }

    function isResponseStale(reqId, res) {
      if (reqId !== activeRequestId) return true;
      if (res && typeof res === "object") {
        if (res.tabId != null && currentTabId != null && res.tabId !== currentTabId) return true;
        if (res.url && currentUrl) {
          const expectedId = derivePageIdentity(currentUrl);
          const actualId = derivePageIdentity(res.url);
          if (expectedId && actualId && expectedId !== actualId) return true;
        }
      }
      return false;
    }

    function sendRuntimeMessageWithRecovery(payload, reqId, onComplete, attempt = 0) {
      if (typeof chrome === "undefined" || !chrome.runtime || !chrome.runtime.sendMessage) {
        onComplete({ __runtimeError: "Chrome runtime messaging is unavailable." });
        return;
      }

      chrome.runtime.sendMessage(payload, (response) => {
        if (reqId !== activeRequestId) return;

        const errMsg =
          chrome.runtime.lastError && chrome.runtime.lastError.message
            ? chrome.runtime.lastError.message
            : "";

        const shouldRetrySwWakeup =
          attempt < 1 && ((errMsg && isTransientRuntimeError(errMsg)) || (!errMsg && !response));

        if (shouldRetrySwWakeup) {
          setTimeout(() => {
            if (reqId !== activeRequestId) return;
            sendRuntimeMessageWithRecovery(payload, reqId, onComplete, attempt + 1);
          }, swRetryDelayMs);
          return;
        }

        if (errMsg) {
          onComplete({ __runtimeError: errMsg });
          return;
        }

        if (isResponseStale(reqId, response)) return;
        onComplete(response);
      });
    }

    function updateHighlightControls(enabled, statusMsg = "") {
      uiState.highlightEnabled = Boolean(enabled);
      if (dom.highlightToggleBtn) {
        dom.highlightToggleBtn.classList.toggle("active", uiState.highlightEnabled);
        dom.highlightToggleBtn.setAttribute("aria-pressed", uiState.highlightEnabled ? "true" : "false");
        dom.highlightToggleBtn.textContent = uiState.highlightEnabled ? "Highlights On" : "Highlight on Page";
      }
      if (dom.highlightResetBtn) {
        if (uiState.highlightEnabled) dom.highlightResetBtn.classList.remove("hidden");
        else dom.highlightResetBtn.classList.add("hidden");
      }
      if (dom.highlightStatusText) {
        if (statusMsg) {
          dom.highlightStatusText.textContent = statusMsg;
          dom.highlightStatusText.classList.remove("hidden");
        } else {
          dom.highlightStatusText.classList.add("hidden");
        }
      }
    }

    function clearPageHighlights(statusMsg = "") {
      updateHighlightControls(false, statusMsg);
      if (typeof chrome !== "undefined" && chrome.runtime && chrome.runtime.sendMessage) {
        chrome.runtime.sendMessage({ type: "CLEAR_HIGHLIGHTS" }, () => {
          void chrome.runtime.lastError;
        });
      }
    }

    function applyPageHighlights() {
      if (!currentAnalysisData || !Array.isArray(currentAnalysisData.results)) return;
      if (typeof chrome === "undefined" || !chrome.runtime || !chrome.runtime.sendMessage) {
        updateHighlightControls(false, "Extension runtime unavailable for page highlighting.");
        return;
      }

      chrome.runtime.sendMessage(
        {
          type: "HIGHLIGHT",
          results: currentAnalysisData.results,
          reviews: currentReviews,
          url: currentUrl,
        },
        (res) => {
          if (chrome.runtime.lastError || !res) {
            updateHighlightControls(false, "Unable to communicate with page highlighter.");
            return;
          }
          if (!res.success) {
            updateHighlightControls(false, res.message || "Could not highlight reviews on this page.");
            return;
          }
          const count = Number(res.highlightedCount || 0);
          updateHighlightControls(
            true,
            count > 0
              ? `Highlighted ${count} flagged review(s) on the page.`
              : "No matching flagged review cards found on this page."
          );
        }
      );
    }

    function showState(stateName) {
      Object.keys(dom.views).forEach((key) => {
        if (dom.views[key]) {
          if (key === stateName) {
            dom.views[key].classList.remove("hidden");
          } else {
            dom.views[key].classList.add("hidden");
          }
        }
      });
      if (stateName === "idle" || stateName === "loading" || stateName === "error") {
        setLifecycleStatus(stateName);
      }
    }

    function setLoadingMessage(msg) {
      setLifecycleStatus("loading");
      if (dom.loadingText) dom.loadingText.textContent = msg;
      renderAnalysisStatus(dom, "loading", msg, "Analyzing");
    }

    function showError(title, message, isServerOffline = false, keepRetryDisabled = false) {
      inFlightRequest = null;
      setActionButtonsDisabled(false);
      if (dom.retryBtn && keepRetryDisabled) {
        dom.retryBtn.disabled = true;
      }
      if (dom.errorTitle) dom.errorTitle.textContent = title;
      if (dom.errorMessage) dom.errorMessage.textContent = message;
      if (dom.errorHelp) {
        if (isServerOffline || (message && message.includes("make serve"))) {
          dom.errorHelp.classList.remove("hidden");
        } else {
          dom.errorHelp.classList.add("hidden");
        }
      }
      renderAnalysisStatus(dom, "error", `${title}: ${message}`, "Issue");
      showState("error");
    }

    function renderResults(data, rawReviews, options = {}) {
      const check = validateAnalyzePayload(data);
      if (!check.valid) {
        showError("Invalid Backend Response", check.message || "Analysis payload failed validation.");
        return;
      }
      const ctx = deriveProductContext({ url: currentUrl, title: currentTitle });
      const viewModel = buildDashboardViewModel(data, rawReviews, ctx, options);
      if (!viewModel) {
        showError("Invalid Data", "Analysis payload missing summary data.");
        return;
      }
      setLifecycleStatus(viewModel.isPartial ? "partial" : "success");
      renderDashboard(doc, dom, viewModel, uiState);
    }

    async function getActiveTab() {
      if (typeof chrome !== "undefined" && chrome.tabs && chrome.tabs.query) {
        const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
        return tabs && tabs[0] ? tabs[0] : null;
      }
      return null;
    }

    async function loadHealthInfo() {
      const apiBase =
        typeof CONFIG !== "undefined" && CONFIG.API_BASE_URL
          ? CONFIG.API_BASE_URL
          : "http://localhost:8000";

      const controller = typeof AbortController === "function" ? new AbortController() : null;
      const timer = controller ? setTimeout(() => controller.abort(), healthTimeoutMs) : null;
      try {
        const res = await fetch(`${apiBase}/health`, {
          signal: controller ? controller.signal : undefined,
        });
        if (res.ok) {
          const data = await res.json();
          if (data && data.model_version && dom.footerVersion) {
            dom.footerVersion.textContent = `Model v${data.model_version}`;
            return;
          }
        }
      } catch (_) {
        // Fallback to background worker
      } finally {
        if (timer) clearTimeout(timer);
      }

      if (typeof chrome !== "undefined" && chrome.runtime && chrome.runtime.sendMessage) {
        chrome.runtime.sendMessage({ type: "HEALTH", requestId: `health_${Date.now()}` }, (response) => {
          void chrome.runtime.lastError;
          if (
            response &&
            response.success &&
            response.data &&
            response.data.model_version &&
            dom.footerVersion
          ) {
            dom.footerVersion.textContent = `Model v${response.data.model_version}`;
          }
        });
      }
    }

    function getCacheKey(url) {
      return `rl_cache_${url}`;
    }

    function getReviewsKey(url) {
      return `rl_reviews_${url}`;
    }

    async function init() {
      loadHealthInfo();

      const tab = await getActiveTab();
      if (!tab || !tab.url) {
        if (!inFlightRequest) {
          renderProductContext(dom, deriveProductContext({}));
          renderAnalysisStatus(dom, "idle", "Ready to inspect reviews.", "Ready");
          showState("idle");
        }
        return;
      }

      currentTabId = tab.id != null ? tab.id : null;
      currentUrl = tab.url;
      currentTitle = tab.title || "";
      renderProductContext(dom, deriveProductContext({ url: currentUrl, title: currentTitle }));

      const urlCheck = classifyPopupUrl(currentUrl);
      if (urlCheck.unsupported) {
        showError(urlCheck.title, urlCheck.message, false, true);
        return;
      }

      if (typeof chrome !== "undefined" && chrome.storage && chrome.storage.session) {
        const cKey = getCacheKey(currentUrl);
        const rKey = getReviewsKey(currentUrl);
        const expectedIdentity = derivePageIdentity(currentUrl);

        chrome.storage.session.get([cKey, rKey], (items) => {
          if (inFlightRequest || activeRequestId !== null) return;
          if (derivePageIdentity(currentUrl) !== expectedIdentity) return;

          if (items && items[cKey]) {
            const rawEntry = items[cKey];
            const isWrapped = rawEntry && typeof rawEntry === "object" && "data" in rawEntry;
            const cachePayload = isWrapped ? rawEntry.data : rawEntry;
            const cachedReviews = (isWrapped && Array.isArray(rawEntry.reviews) ? rawEntry.reviews : items[rKey]) || [];

            if (isWrapped && rawEntry.url && derivePageIdentity(rawEntry.url) !== expectedIdentity) {
              renderAnalysisStatus(dom, "idle", "Ready to analyze visible reviews.", "Ready");
              showState("idle");
              return;
            }

            if (!validateAnalyzePayload(cachePayload).valid) {
              renderAnalysisStatus(dom, "idle", "Ready to analyze visible reviews.", "Ready");
              showState("idle");
              return;
            }

            const stale = isCachedResultStale(
              isWrapped ? rawEntry : { url: currentUrl, cachedAt: null },
              currentUrl
            );
            currentAnalysisData = cachePayload;
            currentReviews = cachedReviews;
            renderResults(currentAnalysisData, currentReviews, { isStale: stale });
            showState("results");
          } else {
            renderAnalysisStatus(dom, "idle", "Ready to analyze visible reviews.", "Ready");
            showState("idle");
          }
        });
      } else if (!inFlightRequest) {
        renderAnalysisStatus(dom, "idle", "Ready to analyze visible reviews.", "Ready");
        showState("idle");
      }
    }

    function startAnalysis() {
      if (inFlightRequest) {
        return { started: false, reason: "REQUEST_IN_FLIGHT", requestId: inFlightRequest.requestId };
      }

      if (currentUrl) {
        const urlCheck = classifyPopupUrl(currentUrl);
        if (urlCheck.unsupported) {
          showError(urlCheck.title, urlCheck.message, false, true);
          return { started: false, reason: urlCheck.errorCode };
        }
      }

      if (typeof chrome === "undefined" || !chrome.runtime || !chrome.runtime.sendMessage) {
        showError("Extension Error", "Chrome runtime messaging is unavailable.");
        return { started: false, reason: "RUNTIME_UNAVAILABLE" };
      }

      const reqId = nextRequestId();
      activeRequestId = reqId;
      inFlightRequest = {
        requestId: reqId,
        tabId: currentTabId,
        urlIdentity: derivePageIdentity(currentUrl),
      };

      setActionButtonsDisabled(true);
      showState("loading");
      setLoadingMessage("Extracting reviews from page...");

      sendRuntimeMessageWithRecovery(
        {
          type: "EXTRACT",
          requestId: reqId,
          tabId: currentTabId,
          url: currentUrl || undefined,
        },
        reqId,
        (extractRes) => {
          if (!extractRes || extractRes.__runtimeError) {
            showError(
              "Communication Error",
              (extractRes && extractRes.__runtimeError) ||
                "No response received from extension background service worker."
            );
            return;
          }

          if (!extractRes.success) {
            if (extractRes.error === "RESTRICTED_PAGE" || extractRes.error === "UNSUPPORTED_PAGE") {
              showError(
                extractRes.error === "RESTRICTED_PAGE" ? "Restricted Page" : "Unsupported Page",
                extractRes.message || "This page cannot be analyzed.",
                false,
                true
              );
            } else if (extractRes.error === "NO_REVIEWS_FOUND") {
              showError("No Reviews Found", "No product reviews were detected on this page.");
            } else if (extractRes.error === "STALE_PAGE_CONTEXT") {
              showError(
                "Page Changed",
                extractRes.message || "The active page changed before extraction completed."
              );
            } else {
              showError("Extraction Failed", extractRes.message || "Could not extract reviews from page.");
            }
            return;
          }

          const reviews = extractRes.reviews || [];
          const sellerInfo = extractRes.seller_info || null;
          const availableTotal = extractRes.available_total ?? null;
          if (reviews.length === 0) {
            showError(
              "No Reviews Found",
              "No product reviews were detected on this page. Open a supported product or reviews page."
            );
            return;
          }

          currentReviews = reviews;
          if (extractRes.tabId != null) currentTabId = extractRes.tabId;
          currentUrl = extractRes.url || currentUrl;
          renderProductContext(dom, deriveProductContext({ url: currentUrl, title: currentTitle }));

          setLoadingMessage(`Analyzing ${reviews.length} reviews...`);

          sendRuntimeMessageWithRecovery(
            {
              type: "ANALYZE",
              requestId: reqId,
              tabId: currentTabId,
              reviews: reviews,
              seller_info: sellerInfo,
              available_total: availableTotal,
              url: currentUrl,
            },
            reqId,
            (analyzeRes) => {
              if (!analyzeRes || analyzeRes.__runtimeError) {
                showError(
                  "Communication Error",
                  (analyzeRes && analyzeRes.__runtimeError) || "Failed to communicate with backend worker."
                );
                return;
              }

              if (!analyzeRes.success) {
                if (analyzeRes.error === "SERVER_OFFLINE") {
                  const defaultOfflineMsg =
                    typeof CONFIG !== "undefined" && CONFIG.ACTIVE_ENV === "production"
                      ? "ReviewLens cloud API is unreachable over HTTPS. Check your network and retry."
                      : "Start the ReviewLens server: make serve";
                  showError("Server Offline", analyzeRes.message || defaultOfflineMsg, true);
                } else if (analyzeRes.error === "REQUEST_TIMEOUT") {
                  showError(
                    "Request Timed Out",
                    analyzeRes.message || "Backend request timed out. Please retry."
                  );
                } else if (analyzeRes.error === "INVALID_API_RESPONSE") {
                  showError(
                    "Invalid Backend Response",
                    analyzeRes.message || "Backend returned a malformed analysis response."
                  );
                } else if (analyzeRes.error === "NO_REVIEWS_FOUND") {
                  showError("No Reviews Found", "No product reviews were detected on this page.");
                } else if (analyzeRes.error === "STALE_PAGE_CONTEXT") {
                  showError("Page Changed", analyzeRes.message || "Active page changed during analysis.");
                } else {
                  showError("Analysis Failed", analyzeRes.message || "An error occurred during analysis.");
                }
                return;
              }

              const payloadCheck = validateAnalyzePayload(analyzeRes.data);
              if (!payloadCheck.valid) {
                showError(
                  "Invalid Backend Response",
                  payloadCheck.message || "Backend response failed validation."
                );
                return;
              }

              inFlightRequest = null;
              setActionButtonsDisabled(false);
              currentAnalysisData = analyzeRes.data;

              if (typeof chrome !== "undefined" && chrome.storage && chrome.storage.session && currentUrl) {
                const saveObj = {};
                saveObj[getCacheKey(currentUrl)] = {
                  data: currentAnalysisData,
                  reviews: currentReviews,
                  url: currentUrl,
                  cachedAt: Date.now(),
                };
                saveObj[getReviewsKey(currentUrl)] = currentReviews;
                chrome.storage.session.set(saveObj);
              }

              renderResults(currentAnalysisData, currentReviews, { isStale: false });
              showState("results");
            }
          );
        }
      );

      return { started: true, requestId: reqId };
    }

    function applyFiltersUpdate(nextFilters) {
      const normalized = normalizeFilters(nextFilters);
      uiState.filters = normalized;
      uiState.filter = getPresetChipKey(normalized) || "custom";
      syncFilterControls(dom, uiState);

      if (currentAnalysisData && currentAnalysisData.results) {
        const reviewMap = buildReviewMetadataMap(currentReviews);
        renderReviewsList(doc, dom, currentAnalysisData.results, reviewMap, uiState);
      }
    }

    function resetFilters() {
      applyFiltersUpdate({ ...DEFAULT_FILTERS });
    }

    function applyFilterChip(targetChip) {
      const preset = targetChip.getAttribute("data-filter") || "all";
      applyFiltersUpdate(preset);
    }

    if (dom.analyzeBtn) {
      dom.analyzeBtn.addEventListener("click", () => startAnalysis());
    }

    if (dom.retryBtn) {
      dom.retryBtn.addEventListener("click", () => startAnalysis());
    }

    if (dom.highlightToggleBtn) {
      dom.highlightToggleBtn.addEventListener("click", () => {
        if (uiState.highlightEnabled) {
          clearPageHighlights("In-page highlights cleared.");
        } else {
          applyPageHighlights();
        }
      });
    }

    if (dom.highlightResetBtn) {
      dom.highlightResetBtn.addEventListener("click", () => {
        clearPageHighlights("In-page highlights cleared.");
      });
    }

    if (dom.reanalyzeBtn) {
      dom.reanalyzeBtn.addEventListener("click", () => {
        clearPageHighlights("");
        if (typeof chrome !== "undefined" && chrome.storage && chrome.storage.session && currentUrl) {
          chrome.storage.session.remove([getCacheKey(currentUrl), getReviewsKey(currentUrl)], () => {
            startAnalysis();
          });
        } else {
          startAnalysis();
        }
      });
    }

    if (dom.sortToggleBtn) {
      dom.sortToggleBtn.addEventListener("click", () => {
        if (uiState.sort === "suspicious") {
          uiState.sort = "media";
          if (dom.sortToggleText) dom.sortToggleText.textContent = "Media First";
          dom.sortToggleBtn.setAttribute("data-sort", "media");
        } else {
          uiState.sort = "suspicious";
          if (dom.sortToggleText) dom.sortToggleText.textContent = "Suspicious First";
          dom.sortToggleBtn.setAttribute("data-sort", "suspicious");
        }

        if (currentAnalysisData && currentAnalysisData.results) {
          const reviewMap = buildReviewMetadataMap(currentReviews);
          renderReviewsList(doc, dom, currentAnalysisData.results, reviewMap, uiState);
        }
      });
    }

    const chipArr = Array.from(dom.filterChips || []);
    chipArr.forEach((chip, index) => {
      chip.addEventListener("click", () => applyFilterChip(chip));
      chip.addEventListener("keydown", (evt) => {
        if (evt.key === "ArrowRight" || evt.key === "ArrowDown") {
          evt.preventDefault();
          const next = chipArr[(index + 1) % chipArr.length];
          if (next) next.focus();
        } else if (evt.key === "ArrowLeft" || evt.key === "ArrowUp") {
          evt.preventDefault();
          const prev = chipArr[(index - 1 + chipArr.length) % chipArr.length];
          if (prev) prev.focus();
        }
      });
    });

    if (dom.filterClassification) {
      dom.filterClassification.addEventListener("change", () => {
        applyFiltersUpdate({
          ...uiState.filters,
          classification: dom.filterClassification.value || "all",
        });
      });
    }

    if (dom.filterVerified) {
      dom.filterVerified.addEventListener("change", () => {
        applyFiltersUpdate({
          ...uiState.filters,
          verified: dom.filterVerified.value || "all",
        });
      });
    }

    if (dom.filterMedia) {
      dom.filterMedia.addEventListener("change", () => {
        applyFiltersUpdate({
          ...uiState.filters,
          media: dom.filterMedia.value || "all",
        });
      });
    }

    if (dom.resetFiltersBtn) {
      dom.resetFiltersBtn.addEventListener("click", () => resetFilters());
    }

    if (dom.emptyResetFiltersBtn) {
      dom.emptyResetFiltersBtn.addEventListener("click", () => resetFilters());
    }

    syncFilterControls(dom, uiState);
    init();

    return {
      renderResults,
      showState,
      startAnalysis,
      applyFilters: applyFiltersUpdate,
      resetFilters,
      setActiveTabContext(ctx = {}) {
        if (ctx.tabId !== undefined) currentTabId = ctx.tabId;
        if (ctx.url !== undefined) currentUrl = ctx.url;
        if (ctx.title !== undefined) currentTitle = ctx.title;
      },
      getActiveRequestId() {
        return activeRequestId;
      },
      isRequestInFlight() {
        return Boolean(inFlightRequest);
      },
      setStateData(data, reviews, context = {}) {
        inFlightRequest = null;
        setActionButtonsDisabled(false);
        if (context.tabId !== undefined) currentTabId = context.tabId;
        currentUrl = context.url || currentUrl;
        currentTitle = context.title || currentTitle;
        currentAnalysisData = data;
        currentReviews = reviews || [];
        renderResults(currentAnalysisData, currentReviews);
        if (uiState.status !== "error") {
          showState("results");
        }
      },
      getUiState() {
        return {
          ...uiState,
          filters: { ...uiState.filters },
        };
      },
    };
  }

  if (typeof document !== "undefined") {
    document.addEventListener("DOMContentLoaded", () => {
      initReviewLensPopup(document);
    });
  }

  const exportsObj = {
    DEFAULT_FILTERS,
    deriveProductContext,
    derivePageIdentity,
    classifyPopupUrl,
    validateAnalyzePayload,
    computePartialStatus,
    isTransientRuntimeError,
    scrubPersonalIdentifiers,
    sanitizeReviewSnippet,
    describeReviewMetadata,
    buildReviewMetadataMap,
    normalizeFilters,
    getPresetChipKey,
    describeActiveFilters,
    syncFilterControls,
    filterAndSortResults,
    resolveScoreBand,
    resolvePopupClassification,
    formatComponentRows,
    isCachedResultStale,
    buildChartData,
    buildDashboardViewModel,
    collectDomRefs,
    renderProductContext,
    renderAnalysisStatus,
    renderCharts,
    renderReviewsList,
    renderDashboard,
    initReviewLensPopup,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = exportsObj;
  }
  if (globalScope && typeof globalScope === "object") {
    globalScope.ReviewLensPopup = exportsObj;
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
