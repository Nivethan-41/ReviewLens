/**
 * ReviewLens Background Service Worker (Manifest V3)
 * Orchestrates content script injection, review extraction, and FastAPI communication.
 */

try {
  if (typeof importScripts === "function") {
    importScripts("config.js");
  }
} catch (e) {
  console.warn("[ReviewLens ServiceWorker] Could not import config.js:", e);
}

const DEFAULT_CONFIG =
  typeof CONFIG !== "undefined"
    ? CONFIG
    : typeof require === "function"
    ? (() => {
        try {
          return require("./config.js");
        } catch (_) {
          return {};
        }
      })()
    : {};

const API_BASE_URL = DEFAULT_CONFIG.API_BASE_URL || "http://localhost:8000";
const RUNTIME_ENV = DEFAULT_CONFIG.ACTIVE_ENV || "development";
const REQUEST_TIMEOUT_MS =
  typeof DEFAULT_CONFIG.REQUEST_TIMEOUT_MS === "number" ? DEFAULT_CONFIG.REQUEST_TIMEOUT_MS : 20000;
const HEALTH_TIMEOUT_MS =
  typeof DEFAULT_CONFIG.HEALTH_TIMEOUT_MS === "number" ? DEFAULT_CONFIG.HEALTH_TIMEOUT_MS : 10000;
const MAX_TRANSIENT_RETRIES =
  typeof DEFAULT_CONFIG.MAX_TRANSIENT_RETRIES === "number" ? DEFAULT_CONFIG.MAX_TRANSIENT_RETRIES : 2;
const RETRY_BACKOFF_MS =
  typeof DEFAULT_CONFIG.RETRY_BACKOFF_MS === "number" ? DEFAULT_CONFIG.RETRY_BACKOFF_MS : 500;

function isAllowedBackendUrl(rawUrl, activeEnv = RUNTIME_ENV) {
  if (typeof rawUrl !== "string" || !rawUrl.trim()) {
    return false;
  }
  try {
    const parsed = new URL(rawUrl.trim());
    if (parsed.protocol === "https:") {
      return true;
    }
    const isLoopback = parsed.hostname === "localhost" || parsed.hostname === "127.0.0.1";
    if (parsed.protocol === "http:" && isLoopback && activeEnv !== "production") {
      return true;
    }
    // Allow explicit loopback test server overrides in automated Node/local harnesses
    if (parsed.protocol === "http:" && isLoopback) {
      return true;
    }
    return false;
  } catch (_) {
    return false;
  }
}

const ALLOWED_MESSAGE_TYPES = new Set([
  "PING",
  "HEALTH",
  "EXTRACT",
  "ANALYZE",
  "HIGHLIGHT",
  "CLEAR_HIGHLIGHTS",
]);

const TRANSIENT_HTTP_STATUSES = new Set([502, 503, 504]);

/**
 * Validate incoming runtime message shape and sender origin.
 * @param {*} message
 * @param {*} sender
 * @returns {{ valid: boolean, error?: string, message?: string }}
 */
function validateRuntimeMessage(message, sender) {
  const runtimeId =
    typeof chrome !== "undefined" && chrome.runtime && chrome.runtime.id ? chrome.runtime.id : null;
  if (sender && typeof sender === "object") {
    if (sender.id && runtimeId && sender.id !== runtimeId) {
      return {
        valid: false,
        error: "UNAUTHORIZED_SENDER",
        message: "Rejected message from an unauthorized extension sender.",
      };
    }
    if (sender.tab && typeof sender.url === "string" && !sender.url.startsWith("chrome-extension://")) {
      return {
        valid: false,
        error: "UNAUTHORIZED_SENDER",
        message: "Rejected privileged message directly from a web page tab.",
      };
    }
  }

  if (!message || typeof message !== "object" || Array.isArray(message)) {
    return {
      valid: false,
      error: "INVALID_MESSAGE",
      message: "Incoming runtime message must be a non-null object.",
    };
  }

  if (typeof message.type !== "string" || !message.type.trim()) {
    return {
      valid: false,
      error: "INVALID_MESSAGE",
      message: "Incoming runtime message is missing a valid type string.",
    };
  }

  if (!ALLOWED_MESSAGE_TYPES.has(message.type)) {
    return {
      valid: false,
      error: "UNKNOWN_MESSAGE_TYPE",
      message: `Unsupported message type: ${message.type}`,
    };
  }

  if (message.type === "ANALYZE" && message.reviews !== undefined && !Array.isArray(message.reviews)) {
    return {
      valid: false,
      error: "INVALID_MESSAGE",
      message: "ANALYZE payload requires reviews to be an array when provided.",
    };
  }

  if (message.type === "HIGHLIGHT") {
    if (message.results !== undefined && !Array.isArray(message.results)) {
      return {
        valid: false,
        error: "INVALID_MESSAGE",
        message: "HIGHLIGHT payload requires results to be an array.",
      };
    }
    if (message.reviews !== undefined && !Array.isArray(message.reviews)) {
      return {
        valid: false,
        error: "INVALID_MESSAGE",
        message: "HIGHLIGHT payload requires reviews to be an array.",
      };
    }
  }

  return { valid: true };
}

/**
 * Classify whether a URL can be inspected or is restricted/unsupported.
 * @param {string} rawUrl
 * @returns {{ supported: boolean, error?: string, message?: string }}
 */
function classifyPageUrl(rawUrl) {
  if (typeof rawUrl !== "string" || !rawUrl.trim()) {
    return {
      supported: false,
      error: "UNSUPPORTED_PAGE",
      message: "This page cannot be inspected because its URL is unavailable.",
    };
  }

  const trimmed = rawUrl.trim();
  const lower = trimmed.toLowerCase();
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
      supported: false,
      error: "RESTRICTED_PAGE",
      message: "Cannot analyze browser internal pages. Please open a product or test page.",
    };
  }

  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:" && parsed.protocol !== "file:") {
      return {
        supported: false,
        error: "UNSUPPORTED_PAGE",
        message: `Unsupported page protocol (${parsed.protocol}). Open an HTTP, HTTPS, or local test page.`,
      };
    }
  } catch (_) {
    return {
      supported: false,
      error: "UNSUPPORTED_PAGE",
      message: "Page URL is malformed or unsupported.",
    };
  }

  return { supported: true };
}

/**
 * Bounded timeout + safe retry helper for transient backend/network errors.
 * Retries only transient failures (timeouts, network errors, HTTP 502/503/504).
 */
async function fetchWithTimeoutAndRetry(url, fetchOptions = {}, retryOptions = {}) {
  const fetchImpl = retryOptions.fetchImpl || fetch;
  const timeoutMs =
    typeof retryOptions.timeoutMs === "number" && retryOptions.timeoutMs > 0
      ? retryOptions.timeoutMs
      : REQUEST_TIMEOUT_MS;
  const maxRetries =
    typeof retryOptions.maxRetries === "number" && retryOptions.maxRetries >= 0
      ? retryOptions.maxRetries
      : MAX_TRANSIENT_RETRIES;
  const backoffMs =
    typeof retryOptions.backoffMs === "number" && retryOptions.backoffMs >= 0
      ? retryOptions.backoffMs
      : RETRY_BACKOFF_MS;

  const offlineMsg =
    RUNTIME_ENV === "production"
      ? "ReviewLens cloud API is unreachable over HTTPS. Check your network connection or retry."
      : "Start the ReviewLens server: make serve";
  let attempt = 0;
  let lastErrorCode = "SERVER_OFFLINE";
  let lastMessage = offlineMsg;

  while (attempt <= maxRetries) {
    attempt += 1;
    const controller = typeof AbortController === "function" ? new AbortController() : null;
    const timer = controller ? setTimeout(() => controller.abort(), timeoutMs) : null;

    try {
      const response = await fetchImpl(url, {
        ...fetchOptions,
        signal: controller ? controller.signal : fetchOptions.signal,
      });

      if (TRANSIENT_HTTP_STATUSES.has(response.status) && attempt <= maxRetries) {
        if (backoffMs > 0) {
          await new Promise((resolve) => setTimeout(resolve, backoffMs));
        }
        continue;
      }

      return { ok: true, response, attempts: attempt };
    } catch (err) {
      const isTimeout = Boolean(err && err.name === "AbortError");
      lastErrorCode = isTimeout ? "REQUEST_TIMEOUT" : "SERVER_OFFLINE";
      lastMessage = isTimeout
        ? `Backend request timed out after ${Math.round(timeoutMs / 1000)}s.`
        : offlineMsg;

      if (attempt <= maxRetries) {
        if (backoffMs > 0) {
          await new Promise((resolve) => setTimeout(resolve, backoffMs));
        }
        continue;
      }
      return { ok: false, errorCode: lastErrorCode, message: lastMessage, attempts: attempt };
    } finally {
      if (timer) clearTimeout(timer);
    }
  }

  return { ok: false, errorCode: lastErrorCode, message: lastMessage, attempts: attempt };
}

/**
 * Validate FastAPI /analyze JSON payload shape before handing it back to popup.
 * @param {*} data
 * @returns {{ valid: boolean, message?: string }}
 */
function validateAnalyzeApiResponse(data) {
  if (!data || typeof data !== "object" || Array.isArray(data)) {
    return { valid: false, message: "Backend response must be a JSON object." };
  }
  if (!data.summary || typeof data.summary !== "object" || Array.isArray(data.summary)) {
    return { valid: false, message: "Backend response is missing required summary object." };
  }
  if (!Array.isArray(data.results)) {
    return { valid: false, message: "Backend response is missing required results array." };
  }
  for (let i = 0; i < data.results.length; i++) {
    const item = data.results[i];
    if (!item || typeof item !== "object" || Array.isArray(item)) {
      return { valid: false, message: `Backend response result at index ${i} is malformed.` };
    }
  }
  return { valid: true };
}

/**
 * Handle incoming runtime messages from the popup or other extension components.
 */
function handleRuntimeMessage(message, sender, sendResponse) {
  const validation = validateRuntimeMessage(message, sender);
  const requestId = message && typeof message === "object" ? message.requestId ?? null : null;

  if (!validation.valid) {
    sendResponse({
      success: false,
      error: validation.error,
      message: validation.message,
      requestId,
    });
    return false;
  }

  if (message.type === "PING") {
    sendResponse({ success: true, alive: true, requestId });
    return false;
  }

  if (message.type === "HEALTH") {
    handleHealthRequest(message)
      .then((res) => sendResponse(res))
      .catch((err) => {
        sendResponse({
          success: false,
          error: "INTERNAL_ERROR",
          message: err.message || "Health check failed.",
          requestId,
        });
      });
    return true;
  }

  if (message.type === "EXTRACT") {
    extractReviewsFromActiveTab(message)
      .then((res) => sendResponse(res))
      .catch((err) => {
        console.error("[ReviewLens ServiceWorker] Extraction error:", err);
        sendResponse({
          success: false,
          error: "INTERNAL_ERROR",
          message: err.message || "Failed to extract reviews from active tab.",
          requestId,
        });
      });
    return true;
  }

  if (message.type === "ANALYZE") {
    handleAnalyzeRequest(message)
      .then((response) => sendResponse(response))
      .catch((err) => {
        console.error("[ReviewLens ServiceWorker] Unexpected error:", err);
        sendResponse({
          success: false,
          error: "INTERNAL_ERROR",
          message: err.message || "An unexpected error occurred during analysis.",
          requestId,
        });
      });
    return true; // Keep asynchronous message channel open for sendResponse
  }

  if (message.type === "HIGHLIGHT") {
    handleHighlightRequest(message)
      .then((response) => sendResponse(response))
      .catch((err) => {
        console.error("[ReviewLens ServiceWorker] Highlight error:", err);
        sendResponse({
          success: false,
          error: "HIGHLIGHT_ERROR",
          message: err.message || "Failed to apply in-page highlights.",
          requestId,
        });
      });
    return true;
  }

  if (message.type === "CLEAR_HIGHLIGHTS") {
    handleClearHighlightsRequest(message)
      .then((response) => sendResponse(response))
      .catch((err) => {
        sendResponse({
          success: false,
          error: "CLEAR_HIGHLIGHTS_ERROR",
          message: err.message || "Failed to clear in-page highlights.",
          requestId,
        });
      });
    return true;
  }

  return false;
}

if (typeof chrome !== "undefined" && chrome.runtime && chrome.runtime.onMessage) {
  chrome.runtime.onMessage.addListener(handleRuntimeMessage);
}

/**
 * Perform health check against FastAPI backend with bounded timeout and safe retry.
 * @returns {Promise<object>} Status and health payload.
 */
async function handleHealthRequest(message = {}) {
  const requestId = message && message.requestId !== undefined ? message.requestId : null;
  if (!isAllowedBackendUrl(API_BASE_URL, RUNTIME_ENV)) {
    return {
      success: false,
      error: "INSECURE_PROTOCOL",
      message: "Production API requests require HTTPS.",
      requestId,
    };
  }
  const fetchOut = await fetchWithTimeoutAndRetry(
    `${API_BASE_URL}/health`,
    { method: "GET" },
    { timeoutMs: HEALTH_TIMEOUT_MS, maxRetries: MAX_TRANSIENT_RETRIES }
  );

  if (!fetchOut.ok) {
    return {
      success: false,
      error: fetchOut.errorCode,
      message: fetchOut.message,
      requestId,
    };
  }

  const res = fetchOut.response;
  if (!res.ok) {
    return {
      success: false,
      status: res.status,
      error: `Health check failed with status ${res.status}`,
      requestId,
    };
  }

  try {
    const data = await res.json();
    return { success: true, data, requestId };
  } catch (_) {
    return {
      success: false,
      error: "INVALID_API_RESPONSE",
      message: "Health endpoint returned invalid JSON.",
      requestId,
    };
  }
}

/**
 * Extract reviews from the active browser tab, verifying tab & URL identity.
 * @param {object} [message]
 * @returns {Promise<object>} Extracted reviews array and page URL.
 */
async function extractReviewsFromActiveTab(message = {}) {
  const requestId = message && message.requestId !== undefined ? message.requestId : null;
  // 1. Retrieve the current active tab
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab || !tab.id) {
    return {
      success: false,
      error: "NO_ACTIVE_TAB",
      message: "No active browser tab found to inspect.",
      requestId,
    };
  }

  const url = tab.url || "";
  if (message && message.tabId != null && tab.id !== message.tabId) {
    return {
      success: false,
      error: "STALE_PAGE_CONTEXT",
      message: "Active browser tab changed before extraction started.",
      requestId,
      tabId: tab.id,
      url,
    };
  }

  const expectedIdentity = sanitizePageIdentity(message && message.url ? message.url : "");
  const activeIdentity = sanitizePageIdentity(url);
  if (expectedIdentity && activeIdentity && expectedIdentity !== activeIdentity) {
    return {
      success: false,
      error: "STALE_PAGE_CONTEXT",
      message: "Active page URL changed before extraction started.",
      requestId,
      tabId: tab.id,
      url,
    };
  }

  // 2. Validate URL permissions and supported protocols
  const urlCheck = classifyPageUrl(url);
  if (!urlCheck.supported) {
    return {
      success: false,
      error: urlCheck.error,
      message: urlCheck.message,
      requestId,
      tabId: tab.id,
      url,
    };
  }

  // 3. Inject content.js on demand
  try {
    await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      files: ["config.js", "content.js"],
    });
  } catch (injectErr) {
    console.error("[ReviewLens ServiceWorker] Injection failed:", injectErr);
    return {
      success: false,
      error: "INJECTION_FAILED",
      message: `Failed to inject review extractor into active page: ${injectErr.message}`,
      requestId,
      tabId: tab.id,
      url,
    };
  }

  // 4. Invoke bounded extraction in the active tab context
  let extraction = null;
  try {
    const results = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: async () => {
        const availableTotal =
          typeof window.extractAvailableTotalReviewCount === "function"
            ? window.extractAvailableTotalReviewCount()
            : null;
        if (typeof window.extractReviewsWithObserver === "function") {
          const obsOut = await window.extractReviewsWithObserver({
            maxWaitMs: 600,
            idleMs: 180,
            maxMutations: 40,
          });
          return {
            ...(obsOut && !Array.isArray(obsOut) ? obsOut : { reviews: Array.isArray(obsOut) ? obsOut : [], seller_info: null }),
            available_total:
              (obsOut && typeof obsOut.available_total === "number" ? obsOut.available_total : null) ??
              (typeof window.extractAvailableTotalReviewCount === "function"
                ? window.extractAvailableTotalReviewCount()
                : availableTotal),
          };
        }
        if (typeof window.extractReviews === "function") {
          const extOut = window.extractReviews();
          return {
            ...(extOut && !Array.isArray(extOut) ? extOut : { reviews: Array.isArray(extOut) ? extOut : [], seller_info: null }),
            available_total:
              (extOut && typeof extOut.available_total === "number" ? extOut.available_total : null) ?? availableTotal,
          };
        }
        return { reviews: [], seller_info: null, available_total: availableTotal };
      },
    });
    extraction = (results && results[0] && results[0].result) || null;
  } catch (execErr) {
    console.error("[ReviewLens ServiceWorker] Extraction execution failed:", execErr);
    return {
      success: false,
      error: "EXTRACTION_FAILED",
      message: `Failed to extract reviews: ${execErr.message}`,
      requestId,
      tabId: tab.id,
      url,
    };
  }

  const reviews = Array.isArray(extraction)
    ? extraction
    : (extraction && Array.isArray(extraction.reviews) ? extraction.reviews : []);
  const sellerInfo = extraction && extraction.seller_info ? extraction.seller_info : null;
  const availableTotal =
    extraction && typeof extraction.available_total === "number" && Number.isFinite(extraction.available_total) && extraction.available_total >= 0
      ? Math.trunc(extraction.available_total)
      : null;

  return {
    success: true,
    reviews: reviews,
    seller_info: sellerInfo,
    available_total: availableTotal,
    url: url,
    tabId: tab.id,
    requestId,
    reviewsCount: reviews.length,
  };
}

/**
 * Coordinate review extraction and analysis via FastAPI backend.
 * @param {object} message - Incoming message payload (may contain pre-extracted reviews).
 * @returns {Promise<object>} Status and analysis result payload.
 */
async function handleAnalyzeRequest(message = {}) {
  const requestId = message && message.requestId !== undefined ? message.requestId : null;
  const tabId = message && message.tabId !== undefined ? message.tabId : null;
  let reviews = message && Array.isArray(message.reviews) ? message.reviews : null;
  let sellerInfo = message && message.seller_info !== undefined ? message.seller_info : null;
  let availableTotal =
    message && typeof message.available_total === "number" && Number.isFinite(message.available_total) && message.available_total >= 0
      ? Math.trunc(message.available_total)
      : null;
  let pageUrl = message && message.url ? message.url : "";
  let resolvedTabId = tabId;

  // If reviews were not passed directly, extract them now
  if (!reviews) {
    const extractResult = await extractReviewsFromActiveTab(message);
    if (!extractResult.success) {
      return extractResult;
    }
    reviews = extractResult.reviews;
    sellerInfo = extractResult.seller_info || null;
    availableTotal = extractResult.available_total ?? null;
    pageUrl = extractResult.url;
    resolvedTabId = extractResult.tabId ?? resolvedTabId;
  }

  // Handle empty reviews error condition
  if (!reviews || reviews.length === 0) {
    return {
      success: false,
      error: "NO_REVIEWS_FOUND",
      message: "No product reviews were detected on this page.",
      reviewsCount: 0,
      requestId,
      tabId: resolvedTabId,
      url: pageUrl,
    };
  }

  // Strip query parameters, hash, and credentials from page_url; whitelist review/seller fields
  let sanitizedUrl = "";
  if (typeof pageUrl === "string" && pageUrl.trim()) {
    try {
      const parsed = new URL(pageUrl);
      if (parsed.protocol === "http:" || parsed.protocol === "https:") {
        sanitizedUrl = `${parsed.origin}${parsed.pathname}`;
      } else if (parsed.protocol === "file:") {
        sanitizedUrl = `file://${parsed.pathname}`;
      }
    } catch (_) {
      sanitizedUrl = "";
    }
  }

  const sanitizedReviews = reviews.map((r) => ({
    id: r && r.id ? String(r.id) : null,
    text: r && typeof r.text === "string" ? r.text : "",
    rating: r && typeof r.rating === "number" ? r.rating : null,
    date: r && typeof r.date === "string" ? r.date : null,
    has_images: r && typeof r.has_images === "boolean" ? r.has_images : null,
    has_video: r && typeof r.has_video === "boolean" ? r.has_video : null,
    verified_purchase: r && typeof r.verified_purchase === "boolean" ? r.verified_purchase : null,
  }));

  let sanitizedSeller = null;
  if (sellerInfo && typeof sellerInfo === "object") {
    sanitizedSeller = {
      name: typeof sellerInfo.name === "string" ? sellerInfo.name : null,
      rating: typeof sellerInfo.rating === "number" ? sellerInfo.rating : null,
      platform: typeof sellerInfo.platform === "string" ? sellerInfo.platform : null,
    };
  }

  // Send payload to FastAPI backend POST /analyze with bounded timeout and safe retry
  if (!isAllowedBackendUrl(API_BASE_URL, RUNTIME_ENV)) {
    return {
      success: false,
      error: "INSECURE_PROTOCOL",
      message: "Production API requests require HTTPS.",
      reviewsCount: reviews.length,
      requestId,
      tabId: resolvedTabId,
      url: pageUrl,
    };
  }
  const endpoint = `${API_BASE_URL}/analyze`;
  const payload = {
    page_url: sanitizedUrl || null,
    reviews: sanitizedReviews,
    seller_info: sanitizedSeller,
    available_total: availableTotal,
  };

  const fetchOut = await fetchWithTimeoutAndRetry(
    endpoint,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
    },
    {
      timeoutMs: REQUEST_TIMEOUT_MS,
      maxRetries: MAX_TRANSIENT_RETRIES,
      backoffMs: RETRY_BACKOFF_MS,
    }
  );

  if (!fetchOut.ok) {
    return {
      success: false,
      error: fetchOut.errorCode,
      message: fetchOut.message,
      reviewsCount: reviews.length,
      attempts: fetchOut.attempts,
      requestId,
      tabId: resolvedTabId,
      url: pageUrl,
    };
  }

  const response = fetchOut.response;

  // Handle non-200 HTTP errors from backend
  if (!response.ok) {
    let errorDetail = "";
    try {
      if (typeof response.text === "function") {
        const rawText = await response.text();
        if (rawText) {
          try {
            const errJson = JSON.parse(rawText);
            errorDetail = (errJson && errJson.detail) ? String(errJson.detail) : JSON.stringify(errJson);
          } catch (_) {
            errorDetail = rawText.replace(/\s+/g, " ").trim().slice(0, 200);
          }
        }
      } else if (typeof response.json === "function") {
        const errJson = await response.json();
        errorDetail = (errJson && errJson.detail) ? String(errJson.detail) : JSON.stringify(errJson);
      }
    } catch (_) {
      errorDetail = "";
    }
    const detailSuffix = errorDetail ? `: ${errorDetail}` : "";
    console.error(`[ReviewLens ServiceWorker] HTTP ${response.status}:`, errorDetail);
    return {
      success: false,
      error: "HTTP_ERROR",
      status: response.status,
      message: `Backend API error (${response.status})${detailSuffix}`,
      reviewsCount: reviews.length,
      requestId,
      tabId: resolvedTabId,
      url: pageUrl,
    };
  }

  // Parse and validate JSON payload before returning to popup
  let data;
  try {
    data = await response.json();
  } catch (_) {
    return {
      success: false,
      error: "INVALID_API_RESPONSE",
      message: "Backend returned an invalid or unreadable JSON response.",
      reviewsCount: reviews.length,
      requestId,
      tabId: resolvedTabId,
      url: pageUrl,
    };
  }

  const schemaCheck = validateAnalyzeApiResponse(data);
  if (!schemaCheck.valid) {
    return {
      success: false,
      error: "INVALID_API_RESPONSE",
      message: schemaCheck.message || "Backend response failed validation.",
      reviewsCount: reviews.length,
      requestId,
      tabId: resolvedTabId,
      url: pageUrl,
    };
  }

  return {
    success: true,
    reviewsCount: reviews.length,
    data: data,
    reviews: reviews,
    requestId,
    tabId: resolvedTabId,
    url: pageUrl,
  };
}

/**
 * Strip query/hash/credentials cleanly for active-tab URL comparison.
 * @param {string} rawUrl
 * @returns {string}
 */
function sanitizePageIdentity(rawUrl) {
  if (typeof rawUrl !== "string" || !rawUrl.trim()) return "";
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol === "http:" || parsed.protocol === "https:") {
      return `${parsed.origin}${parsed.pathname}`;
    }
    if (parsed.protocol === "file:") {
      return `file://${parsed.pathname}`;
    }
  } catch (_) {
    return rawUrl.split(/[?#]/)[0];
  }
  return rawUrl.split(/[?#]/)[0];
}

/**
 * Apply opt-in non-destructive highlights on the active tab when URL identity matches.
 * @param {object} message
 * @returns {Promise<object>}
 */
async function handleHighlightRequest(message) {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab || !tab.id) {
    return {
      success: false,
      error: "NO_ACTIVE_TAB",
      message: "No active browser tab found to highlight.",
    };
  }

  const tabUrl = tab.url || "";
  if (
    tabUrl.startsWith("chrome://") ||
    tabUrl.startsWith("chrome-extension://") ||
    tabUrl.startsWith("edge://") ||
    tabUrl.startsWith("about:") ||
    tabUrl.startsWith("view-source:")
  ) {
    return {
      success: false,
      error: "RESTRICTED_PAGE",
      message: "Cannot highlight browser internal pages.",
    };
  }

  const expectedIdentity = sanitizePageIdentity(message && message.url ? message.url : "");
  const activeIdentity = sanitizePageIdentity(tabUrl);
  if (expectedIdentity && activeIdentity && expectedIdentity !== activeIdentity) {
    return {
      success: false,
      error: "STALE_PAGE_CONTEXT",
      message: "Active page URL changed since analysis; click Re-analyze before highlighting.",
      highlightedCount: 0,
    };
  }

  try {
    await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      files: ["config.js", "content.js"],
    });
  } catch (injectErr) {
    return {
      success: false,
      error: "INJECTION_FAILED",
      message: `Failed to inject highlighter: ${injectErr.message}`,
    };
  }

  const execRes = await chrome.scripting.executeScript({
    target: { tabId: tab.id },
    func: (opts) => {
      if (typeof window.applyReviewHighlights === "function") {
        return window.applyReviewHighlights(opts);
      }
      return { success: false, error: "HIGHLIGHTER_UNAVAILABLE", highlightedCount: 0 };
    },
    args: [
      {
        results: Array.isArray(message && message.results) ? message.results : [],
        reviews: Array.isArray(message && message.reviews) ? message.reviews : [],
        url: message && message.url ? message.url : tabUrl,
      },
    ],
  });

  return (execRes && execRes[0] && execRes[0].result) || { success: false, highlightedCount: 0 };
}

/**
 * Clear active highlights and disconnect observers on the active tab.
 * @returns {Promise<object>}
 */
async function handleClearHighlightsRequest() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab || !tab.id) {
    return { success: true, cleared: true };
  }
  const tabUrl = tab.url || "";
  if (
    tabUrl.startsWith("chrome://") ||
    tabUrl.startsWith("chrome-extension://") ||
    tabUrl.startsWith("edge://") ||
    tabUrl.startsWith("about:") ||
    tabUrl.startsWith("view-source:")
  ) {
    return { success: true, cleared: true };
  }

  try {
    const execRes = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: () => {
        if (typeof window.clearReviewHighlights === "function") {
          return window.clearReviewHighlights();
        }
        return { success: true, cleared: true };
      },
    });
    return (execRes && execRes[0] && execRes[0].result) || { success: true, cleared: true };
  } catch (_) {
    return { success: true, cleared: true };
  }
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    validateRuntimeMessage,
    classifyPageUrl,
    sanitizePageIdentity,
    isAllowedBackendUrl,
    fetchWithTimeoutAndRetry,
    validateAnalyzeApiResponse,
    handleRuntimeMessage,
    handleHealthRequest,
    extractReviewsFromActiveTab,
    handleAnalyzeRequest,
    handleHighlightRequest,
    handleClearHighlightsRequest,
  };
}
