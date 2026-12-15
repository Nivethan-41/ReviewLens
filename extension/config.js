/**
 * ReviewLens Extension Configuration
 * Centralized settings for backend API connection, extraction limits,
 * documented score label bands, cache staleness thresholds, and shared
 * classification presentation mapping used by popup and page highlights.
 */

const CLASSIFICATION_PRESENTATION = {
  genuine: {
    key: "genuine",
    label: "Genuine-looking",
    pageLabel: "Pattern appears typical",
    icon: "✓",
    badgeClass: "badge-genuine",
    cardClass: "review-genuine",
    pageOutlineClass: "reviewlens-highlighted-genuine",
    pageBadgeClass: "reviewlens-badge-genuine",
    ariaLabel: "Classification: Genuine-looking pattern estimate (not definitive proof)",
    colors: {
      bg: "#dcfce7",
      text: "#14532d",
      border: "#86efac",
      accent: "#15803d",
    },
  },
  suspicious: {
    key: "suspicious",
    label: "Potentially Deceptive",
    pageLabel: "Potentially deceptive pattern",
    icon: "⚠",
    badgeClass: "badge-suspicious",
    cardClass: "review-suspicious",
    pageOutlineClass: "reviewlens-highlighted-suspicious",
    pageBadgeClass: "reviewlens-badge-suspicious",
    ariaLabel: "Classification: Potentially deceptive text pattern (statistical estimate, not proof)",
    colors: {
      bg: "#fee2e2",
      text: "#991b1b",
      border: "#fca5a5",
      accent: "#dc2626",
    },
  },
  uncertain: {
    key: "uncertain",
    label: "Uncertain",
    pageLabel: "Uncertain pattern",
    icon: "?",
    badgeClass: "badge-uncertain",
    cardClass: "review-uncertain",
    pageOutlineClass: "reviewlens-highlighted-uncertain",
    pageBadgeClass: "reviewlens-badge-uncertain",
    ariaLabel: "Classification: Uncertain due to mixed or limited signals (not proof)",
    colors: {
      bg: "#fef3c7",
      text: "#78350f",
      border: "#fcd34d",
      accent: "#d97706",
    },
  },
};

const CLASSIFICATION_ALIASES = {
  genuine: "genuine",
  "genuine-looking": "genuine",
  authentic: "genuine",
  real: "genuine",
  suspicious: "suspicious",
  deceptive: "suspicious",
  "potentially deceptive": "suspicious",
  fake: "suspicious",
  spam: "suspicious",
  flagged: "suspicious",
  uncertain: "uncertain",
  borderline: "uncertain",
  mixed: "uncertain",
  unknown: "uncertain",
};

/**
 * Resolve canonical classification indicator safely for current, legacy, or unknown labels.
 * @param {*} rawLabel
 * @returns {object}
 */
function getClassificationIndicator(rawLabel) {
  const norm =
    typeof rawLabel === "string" ? rawLabel.trim().toLowerCase().replace(/\s+/g, " ") : "";
  const canonicalKey = CLASSIFICATION_ALIASES[norm] || "uncertain";
  return CLASSIFICATION_PRESENTATION[canonicalKey] || CLASSIFICATION_PRESENTATION.uncertain;
}

const ENVIRONMENTS = {
  development: {
    API_BASE_URL: "http://localhost:8000",
  },
  production: {
    API_BASE_URL: "https://reviewlens-api.vercel.app",
  },
};

const ACTIVE_ENV = "production";

function getApiBaseUrl(envName = ACTIVE_ENV) {
  const selected = ENVIRONMENTS[envName] || ENVIRONMENTS.development;
  const url = selected.API_BASE_URL;
  if (envName === "production" && !url.startsWith("https://")) {
    throw new Error("Production API_BASE_URL must use HTTPS.");
  }
  return url;
}

const ACTIVE_API_BASE_URL = getApiBaseUrl(ACTIVE_ENV);

const CONFIG = {
  // Active runtime environment ('development' or 'production')
  ACTIVE_ENV,
  ENVIRONMENTS,
  getApiBaseUrl,

  // Base URL of the ReviewLens FastAPI backend
  API_BASE_URL: ACTIVE_API_BASE_URL,

  // Analysis endpoint path
  ANALYZE_ENDPOINT: `${ACTIVE_API_BASE_URL}/analyze`,

  // Maximum number of reviews to extract and submit in one batch
  MAX_REVIEWS: 100,

  // Cache staleness TTL (30 minutes)
  CACHE_TTL_MS: 30 * 60 * 1000,

  // Bounded request timeout and safe transient retry settings (tuned for Vercel serverless cold starts)
  REQUEST_TIMEOUT_MS: 20000,
  HEALTH_TIMEOUT_MS: 10000,
  MAX_TRANSIENT_RETRIES: 2,
  RETRY_BACKOFF_MS: 500,
  SW_WAKEUP_RETRY_DELAY_MS: 200,

  // Shared classification presentation mapping (W5.5)
  CLASSIFICATION_PRESENTATION,
  getClassificationIndicator,

  // Documented composite score label bands (mirrors ml/scoring.py thresholds)
  SCORE_LABEL_BANDS: [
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
  ],
};

// Export for Node.js / testing environments if available
if (typeof module !== "undefined" && module.exports) {
  module.exports = CONFIG;
}
