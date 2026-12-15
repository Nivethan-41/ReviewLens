"""Tests for W5.8: Explicit UI states, duplicate guard, stale response discard, timeouts, retries, SW restart, and local integration."""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest
import uvicorn

from api.main import app
from ml.config import PROJECT_ROOT

EXTENSION_DIR = PROJECT_ROOT / "extension"
CONFIG_JS = EXTENSION_DIR / "config.js"
BACKGROUND_JS = EXTENSION_DIR / "background.js"
POPUP_JS = EXTENSION_DIR / "popup.js"
POPUP_HTML = EXTENSION_DIR / "popup.html"
POPUP_CSS = EXTENSION_DIR / "popup.css"


def test_w5_8_markup_css_and_config_constants() -> None:
    """Verify explicit partial status banner, CSS state tokens, and config timeout/retry settings."""
    html = POPUP_HTML.read_text(encoding="utf-8")
    css = POPUP_CSS.read_text(encoding="utf-8")
    cfg = CONFIG_JS.read_text(encoding="utf-8")

    assert 'id="app-container"' in html
    assert 'data-ui-state="idle"' in html
    assert 'id="partial-state-banner"' in html
    assert ".status-success" in css
    assert ".status-partial" in css
    assert ".partial-state-banner" in css
    assert "#0284c7" not in css

    assert "REQUEST_TIMEOUT_MS" in cfg
    assert "HEALTH_TIMEOUT_MS" in cfg
    assert "MAX_TRANSIENT_RETRIES" in cfg
    assert "SW_WAKEUP_RETRY_DELAY_MS" in cfg


def test_w5_8_background_validation_timeouts_retries_and_errors_via_node() -> None:
    """Exercise background.js message/sender validation, URL checks, bounded timeouts, safe retry, and invalid API JSON."""
    if not shutil.which("node"):
        pytest.skip("Node.js is required to test background.js")

    node_script = f"""
const fs = require("fs");
const vm = require("vm");

const configCode = fs.readFileSync({json.dumps(str(CONFIG_JS))}, "utf8");
const bgCode = fs.readFileSync({json.dumps(str(BACKGROUND_JS))}, "utf8");

let mockActiveTab = {{ id: 10, url: "https://www.amazon.in/dp/B09TEST123" }};
let fetchCalls = [];
let mockFetchHandler = async () => ({{ ok: true, status: 200, json: async () => ({{ status: "ok", model_version: "0.1.0" }}) }});

const sandbox = {{
  console: {{ log: () => {{}}, warn: () => {{}}, error: () => {{}} }},
  URL,
  AbortController,
  setTimeout,
  clearTimeout,
  fetch: (url, opts) => {{
    fetchCalls.push({{ url, opts }});
    return mockFetchHandler(url, opts, fetchCalls.length);
  }},
  chrome: {{
    runtime: {{
      id: "ext_valid_id",
      onMessage: {{ addListener: () => {{}} }},
    }},
    tabs: {{
      query: async () => (mockActiveTab ? [mockActiveTab] : []),
    }},
    scripting: {{
      executeScript: async () => [{{ result: {{ reviews: [{{ id: "r1", text: "Good product" }}], available_total: 10 }} }}],
    }},
  }},
  importScripts: () => {{}},
  module: {{ exports: {{}} }},
  exports: {{}},
}};
sandbox.globalThis = sandbox;
vm.createContext(sandbox);
vm.runInContext(configCode, sandbox);
vm.runInContext(bgCode, sandbox);

const bg = sandbox.module.exports;

(async () => {{
  // 1. Message & sender validation
  const badSender = bg.validateRuntimeMessage({{ type: "HEALTH" }}, {{ id: "other_ext" }});
  const tabSender = bg.validateRuntimeMessage({{ type: "ANALYZE", reviews: [] }}, {{ id: "ext_valid_id", tab: {{ id: 1 }}, url: "https://evil.example" }});
  const badMsg = bg.validateRuntimeMessage({{ type: "UNKNOWN_OP" }}, {{ id: "ext_valid_id" }});
  const badAnalyze = bg.validateRuntimeMessage({{ type: "ANALYZE", reviews: "not-an-array" }}, {{ id: "ext_valid_id" }});
  const pingRes = await new Promise((resolve) => bg.handleRuntimeMessage({{ type: "PING", requestId: "req_ping" }}, {{ id: "ext_valid_id" }}, resolve));

  // 2. Restricted vs unsupported URLs
  const restricted = bg.classifyPageUrl("chrome://extensions");
  const unsupported = bg.classifyPageUrl("ftp://files.example.com/item");
  const supported = bg.classifyPageUrl("https://www.flipkart.com/product/p/itm123");

  // 3. Stale tab/URL mismatch rejected cleanly
  mockActiveTab = {{ id: 99, url: "https://www.amazon.in/dp/B09OTHER" }};
  const staleExtract = await bg.extractReviewsFromActiveTab({{ requestId: "req_1", tabId: 10, url: "https://www.amazon.in/dp/B09TEST123" }});
  mockActiveTab = {{ id: 10, url: "https://www.amazon.in/dp/B09TEST123" }};

  // 4. Transient 503 then 200 succeeds on bounded retry (1 retry)
  fetchCalls = [];
  mockFetchHandler = async (_url, _opts, callNum) => {{
    if (callNum === 1) return {{ ok: false, status: 503, json: async () => ({{ detail: "Warming up" }}) }};
    return {{
      ok: true,
      status: 200,
      json: async () => ({{
        summary: {{ total: 1, analyzed_count: 1, suspicious_count: 0, suspicious_pct: 0, reliability_score: 80, reliability_label: "High", insights: ["Ok"] }},
        results: [{{ id: "r1", label: "genuine", confidence: 0.9, reasons: [] }}],
      }}),
    }};
  }};
  const retry503Res = await bg.handleAnalyzeRequest({{
    requestId: "req_retry",
    tabId: 10,
    url: "https://www.amazon.in/dp/B09TEST123",
    reviews: [{{ id: "r1", text: "Solid steel bottle." }}],
  }});
  const retry503Calls = fetchCalls.length;

  // 5. Validation 422 does NOT retry
  fetchCalls = [];
  mockFetchHandler = async () => ({{ ok: false, status: 422, json: async () => ({{ detail: "Invalid payload" }}) }});
  const err422Res = await bg.handleAnalyzeRequest({{
    requestId: "req_422",
    tabId: 10,
    url: "https://www.amazon.in/dp/B09TEST123",
    reviews: [{{ id: "r1", text: "Solid steel bottle." }}],
  }});
  const err422Calls = fetchCalls.length;

  // 5b. Non-JSON 500 plain-text response preserves error detail without double-reading stream
  fetchCalls = [];
  mockFetchHandler = async () => ({{
    ok: false,
    status: 500,
    text: async () => "A server error has occurred\\n\\nFUNCTION_INVOCATION_FAILED",
    json: async () => {{ throw new Error("body stream already read"); }},
  }});
  const err500TextRes = await bg.handleAnalyzeRequest({{
    requestId: "req_500_text",
    tabId: 10,
    url: "https://www.amazon.in/dp/B09TEST123",
    reviews: [{{ id: "r1", text: "Solid steel bottle." }}],
  }});

  // 6. Timeout aborts cleanly and reports REQUEST_TIMEOUT
  fetchCalls = [];
  const timeoutRes = await bg.fetchWithTimeoutAndRetry(
    "http://localhost:8000/analyze",
    {{ method: "POST" }},
    {{
      timeoutMs: 20,
      maxRetries: 1,
      backoffMs: 5,
      fetchImpl: (_u, opts) => new Promise((_res, rej) => {{
        opts.signal.addEventListener("abort", () => {{
          const e = new Error("Aborted");
          e.name = "AbortError";
          rej(e);
        }});
      }}),
    }}
  );

  // 7. Invalid JSON / malformed schema returns INVALID_API_RESPONSE
  fetchCalls = [];
  mockFetchHandler = async () => ({{
    ok: true,
    status: 200,
    json: async () => ({{ summary: null, results: "bad" }}),
  }});
  const invalidSchemaRes = await bg.handleAnalyzeRequest({{
    requestId: "req_bad_schema",
    tabId: 10,
    url: "https://www.amazon.in/dp/B09TEST123",
    reviews: [{{ id: "r1", text: "Solid steel bottle." }}],
  }});

  // 8. Network offline returns SERVER_OFFLINE
  fetchCalls = [];
  mockFetchHandler = async () => {{ throw new TypeError("Failed to fetch"); }};
  const offlineRes = await bg.handleAnalyzeRequest({{
    requestId: "req_offline",
    tabId: 10,
    url: "https://www.amazon.in/dp/B09TEST123",
    reviews: [{{ id: "r1", text: "Solid steel bottle." }}],
  }});

  console.log(JSON.stringify({{
    badSender,
    tabSender,
    badMsg,
    badAnalyze,
    pingRes,
    restricted,
    unsupported,
    supported,
    staleExtract,
    retry503Success: retry503Res.success,
    retry503ReqId: retry503Res.requestId,
    retry503Calls,
    err422Error: err422Res.error,
    err422Status: err422Res.status,
    err422Calls,
    err500TextMessage: err500TextRes.message,
    timeoutRes,
    invalidSchemaError: invalidSchemaRes.error,
    offlineError: offlineRes.error,
  }}));
}})();
"""
    res = subprocess.run(
        ["node", "-"],
        input=node_script,
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
        timeout=15,
    )
    if res.returncode != 0:
        raise AssertionError(f"Node runner failed ({res.returncode}): {res.stderr}")
    out = json.loads(res.stdout.strip().splitlines()[-1])

    assert out["badSender"]["valid"] is False and out["badSender"]["error"] == "UNAUTHORIZED_SENDER"
    assert out["tabSender"]["valid"] is False and out["tabSender"]["error"] == "UNAUTHORIZED_SENDER"
    assert out["badMsg"]["valid"] is False and out["badMsg"]["error"] == "UNKNOWN_MESSAGE_TYPE"
    assert out["badAnalyze"]["valid"] is False and out["badAnalyze"]["error"] == "INVALID_MESSAGE"
    assert out["pingRes"] == {"success": True, "alive": True, "requestId": "req_ping"}

    assert out["restricted"]["supported"] is False and out["restricted"]["error"] == "RESTRICTED_PAGE"
    assert out["unsupported"]["supported"] is False and out["unsupported"]["error"] == "UNSUPPORTED_PAGE"
    assert out["supported"]["supported"] is True

    assert out["staleExtract"]["success"] is False and out["staleExtract"]["error"] == "STALE_PAGE_CONTEXT"
    assert out["retry503Success"] is True and out["retry503ReqId"] == "req_retry" and out["retry503Calls"] == 2
    assert out["err422Error"] == "HTTP_ERROR" and out["err422Status"] == 422 and out["err422Calls"] == 1
    assert "FUNCTION_INVOCATION_FAILED" in out["err500TextMessage"]
    assert out["timeoutRes"]["ok"] is False and out["timeoutRes"]["errorCode"] == "REQUEST_TIMEOUT" and out["timeoutRes"]["attempts"] == 2
    assert out["invalidSchemaError"] == "INVALID_API_RESPONSE"
    assert out["offlineError"] == "SERVER_OFFLINE"


def test_w5_8_popup_states_duplicate_guard_stale_discard_and_sw_restart_via_node() -> None:
    """Exercise popup.js lifecycle states, duplicate guard, stale-response rejection, SW wakeup recovery, and error modes."""
    if not shutil.which("node"):
        pytest.skip("Node.js is required to test popup.js")

    node_script = f"""
const fs = require("fs");
const vm = require("vm");

const configCode = fs.readFileSync({json.dumps(str(CONFIG_JS))}, "utf8");
const popupCode = fs.readFileSync({json.dumps(str(POPUP_JS))}, "utf8");

function makeEl(tag, id = "") {{
  const classSet = new Set();
  const attrs = {{}};
  const listeners = {{}};
  const el = {{
    tagName: tag.toUpperCase(),
    id,
    value: "all",
    disabled: false,
    children: [],
    style: {{}},
    attrs,
    listeners,
    get className() {{ return Array.from(classSet).join(" "); }},
    set className(v) {{
      classSet.clear();
      String(v || "").split(/\\s+/).filter(Boolean).forEach((c) => classSet.add(c));
    }},
    textContent: "",
    classList: {{
      add(...cs) {{ cs.forEach((c) => classSet.add(c)); }},
      remove(...cs) {{ cs.forEach((c) => classSet.delete(c)); }},
      toggle(c, f) {{ if (f) classSet.add(c); else classSet.delete(c); }},
      contains(c) {{ return classSet.has(c); }},
    }},
    setAttribute(k, v) {{ attrs[k] = String(v); }},
    getAttribute(k) {{ return attrs[k] ?? null; }},
    appendChild(ch) {{
      this.children.push(ch);
      if (ch.nodeType === 3) this.textContent += ch.textContent;
      else if (ch.textContent) this.textContent += ch.textContent;
      return ch;
    }},
    replaceChildren() {{ this.children = []; this.textContent = ""; }},
    addEventListener(ev, fn) {{ (listeners[ev] = listeners[ev] || []).push(fn); }},
    dispatchEvent(evName) {{ (listeners[evName] || []).forEach((fn) => fn({{ type: evName, target: el }})); }},
    click() {{ this.dispatchEvent("click"); }},
    focus() {{}},
  }};
  return el;
}}

const ids = [
  "app-container", "state-idle", "state-loading", "state-error", "state-results",
  "analysis-status-pill", "product-context", "product-site", "product-title", "product-url",
  "analysis-status-text", "analyze-btn", "retry-btn", "highlight-toggle-btn",
  "highlight-reset-btn", "highlight-status-text", "reanalyze-btn", "loading-text",
  "error-title", "error-message", "error-help", "volume-risk-banner", "volume-risk-text",
  "stale-cache-banner", "stale-cache-text", "partial-state-banner", "partial-state-text",
  "genuineness-verdict", "genuineness-verdict-badge", "genuineness-circle",
  "product-genuineness-score", "score-unit", "score-progressbar", "score-heuristic-note",
  "coverage-analyzed", "coverage-signal", "coverage-version", "score-breakdown-section",
  "score-components-list", "verdict-headline", "verdict-description", "stat-media-pct",
  "stat-media-label", "stat-suspicious-pct", "stat-suspicious-label", "stat-seller-rating",
  "stat-seller-label", "reliability-score", "reliability-label", "gauge-fill", "stat-total",
  "stat-suspicious", "insights-container", "insights-list", "charts-section",
  "deceptive-share-pill", "classification-chart-svg", "cls-chart-title", "cls-chart-desc",
  "cls-bar-empty", "cls-bar-suspicious", "cls-bar-uncertain", "cls-bar-genuine",
  "classification-chart-legend", "classification-chart-summary", "rating-chart-badge",
  "rating-distribution-chart", "rating-missing-row", "rating-chart-summary",
  "reviews-header-count", "reviews-list", "reviews-empty", "reviews-empty-actions",
  "empty-reset-filters-btn", "filter-classification", "filter-verified", "filter-media",
  "active-filters-summary", "reset-filters-btn", "sort-toggle-btn", "sort-toggle-text",
  "footer-version"
];

const byId = {{}};
ids.forEach((id) => {{ byId[id] = makeEl(id.endsWith("-btn") ? "button" : "div", id); }});

const doc = {{
  getElementById: (id) => byId[id] || null,
  querySelectorAll: () => [],
  createElement: (tag) => makeEl(tag),
  createElementNS: (_ns, tag) => makeEl(tag),
  createTextNode: (t) => ({{ nodeType: 3, textContent: String(t) }}),
  addEventListener: () => {{}},
}};

let activeTab = {{ id: 101, url: "https://www.amazon.in/dp/B01FIRST", title: "First Item" }};
let sentMessages = [];
let sendHandler = () => {{}};

const chromeMock = {{
  runtime: {{
    lastError: null,
    sendMessage: (msg, cb) => {{
      sentMessages.push(msg);
      sendHandler(msg, cb);
    }},
  }},
  tabs: {{
    query: async () => [activeTab],
  }},
  storage: {{
    session: {{
      get: (_keys, cb) => cb({{}}),
      set: () => {{}},
      remove: (_k, cb) => cb && cb(),
    }},
  }},
}};

const sandbox = {{
  console,
  document: doc,
  window: {{}},
  chrome: chromeMock,
  fetch: async () => ({{ ok: false, status: 503 }}),
  AbortController,
  setTimeout,
  clearTimeout,
  URL,
  module: {{ exports: {{}} }},
  exports: {{}},
}};
sandbox.globalThis = sandbox;
vm.createContext(sandbox);
vm.runInContext(configCode, sandbox);
vm.runInContext(popupCode, sandbox);

const popup = sandbox.ReviewLensPopup;

(async () => {{
  const ctrl = popup.initReviewLensPopup(doc, {{ swRetryDelayMs: 10 }});
  await new Promise((r) => setTimeout(r, 15));

  const idleStatus = ctrl.getUiState().status;

  // 1. Duplicate request guard + stale response rejection
  let deferredExtractCb = null;
  sendHandler = (msg, cb) => {{
    if (msg.type === "HEALTH") return;
    if (msg.type === "EXTRACT") deferredExtractCb = cb;
  }};

  const firstStart = ctrl.startAnalysis();
  const secondStart = ctrl.startAnalysis(); // must be ignored while in-flight
  const duringLoadingStatus = ctrl.getUiState().status;
  const analyzeDisabledDuringLoad = byId["analyze-btn"].disabled;

  // Simulate user switching tab/URL before stale EXTRACT response arrives
  ctrl.setActiveTabContext({{ tabId: 202, url: "https://www.amazon.in/dp/B02SECOND", title: "Second Item" }});
  deferredExtractCb({{
    success: true,
    requestId: firstStart.requestId,
    tabId: 101,
    url: "https://www.amazon.in/dp/B01FIRST",
    reviews: [{{ id: "r_stale", text: "Stale item" }}],
  }});

  // Still only 1 EXTRACT sent; stale callback did NOT advance to ANALYZE or results
  const analyzeSentForStale = sentMessages.filter((m) => m.type === "ANALYZE").length;

  // 2. Service worker restart (transient lastError on first EXTRACT, succeeds on automatic retry -> partial result)
  // Reset in-flight by rendering or setting state, or starting fresh controller for clean sequential checks
  const ctrl2 = popup.initReviewLensPopup(doc, {{ swRetryDelayMs: 10 }});
  await new Promise((r) => setTimeout(r, 15));

  let extractAttempts = 0;
  sendHandler = (msg, cb) => {{
    if (msg.type === "HEALTH") return;
    if (msg.type === "EXTRACT") {{
      extractAttempts += 1;
      if (extractAttempts === 1) {{
        chromeMock.runtime.lastError = {{ message: "The message port closed before a response was received." }};
        cb(undefined);
        chromeMock.runtime.lastError = null;
        return;
      }}
      cb({{
        success: true,
        requestId: msg.requestId,
        tabId: 101,
        url: "https://www.amazon.in/dp/B01FIRST",
        available_total: 25,
        reviews: [
          {{ id: "r1", text: "Works reliably in kitchen.", rating: 5, verified_purchase: true, has_images: false, has_video: false }},
          {{ id: "r2", text: "Decent build.", rating: 4, verified_purchase: true, has_images: false, has_video: false }},
          {{ id: "r3", text: "Good finish.", rating: 5, verified_purchase: true, has_images: false, has_video: false }},
        ],
      }});
      return;
    }}
    if (msg.type === "ANALYZE") {{
      cb({{
        success: true,
        requestId: msg.requestId,
        tabId: 101,
        url: "https://www.amazon.in/dp/B01FIRST",
        data: {{
          summary: {{
            total: 3,
            analyzed_count: 3,
            available_total: 25,
            excluded_count: 0,
            suspicious_count: 0,
            suspicious_pct: 0,
            product_genuineness_score: 78,
            product_genuineness_label: "Likely Genuine",
            warning_code: "partial_extraction",
            insights: ["Partial coverage"],
          }},
          results: [
            {{ id: "r1", label: "genuine", confidence: 0.9, reasons: [] }},
            {{ id: "r2", label: "genuine", confidence: 0.85, reasons: [] }},
            {{ id: "r3", label: "genuine", confidence: 0.88, reasons: [] }},
          ],
        }},
      }});
    }}
  }};

  ctrl2.startAnalysis();
  await new Promise((r) => setTimeout(r, 40));

  const partialStatus = ctrl2.getUiState().status;
  const partialBannerVisible = !byId["partial-state-banner"].classList.contains("hidden");
  const partialPillText = byId["analysis-status-pill"].textContent;

  // 3. Full success state (no partial flags)
  ctrl2.setStateData(
    {{
      summary: {{
        total: 4,
        analyzed_count: 4,
        available_total: 4,
        excluded_count: 0,
        suspicious_count: 0,
        suspicious_pct: 0,
        product_genuineness_score: 84,
        product_genuineness_label: "Likely Genuine",
        insights: ["Healthy"],
      }},
      results: [
        {{ id: "r1", label: "genuine", confidence: 0.9, reasons: [] }},
        {{ id: "r2", label: "genuine", confidence: 0.9, reasons: [] }},
        {{ id: "r3", label: "genuine", confidence: 0.9, reasons: [] }},
        {{ id: "r4", label: "genuine", confidence: 0.9, reasons: [] }},
      ],
    }},
    [
      {{ id: "r1", text: "A" }}, {{ id: "r2", text: "B" }},
      {{ id: "r3", text: "C" }}, {{ id: "r4", text: "D" }},
    ],
    {{ tabId: 101, url: "https://www.amazon.in/dp/B01FIRST" }}
  );
  const fullSuccessStatus = ctrl2.getUiState().status;
  const fullSuccessPill = byId["analysis-status-pill"].textContent;
  const partialBannerHiddenOnSuccess = byId["partial-state-banner"].classList.contains("hidden");

  // 4. Error modes: offline backend, invalid JSON payload, unsupported page
  sendHandler = (msg, cb) => {{
    if (msg.type === "EXTRACT") {{
      cb({{ success: true, requestId: msg.requestId, tabId: 101, url: "https://www.amazon.in/dp/B01FIRST", reviews: [{{ id: "r1", text: "Hi" }}] }});
    }} else if (msg.type === "ANALYZE") {{
      cb({{ success: false, requestId: msg.requestId, error: "SERVER_OFFLINE", message: "Start the ReviewLens server: make serve" }});
    }}
  }};
  ctrl2.startAnalysis();
  await new Promise((r) => setTimeout(r, 20));
  const offlineStatus = ctrl2.getUiState().status;
  const offlineTitle = byId["error-title"].textContent;
  const offlineHelpVisible = !byId["error-help"].classList.contains("hidden");

  // Invalid payload rejected
  ctrl2.setStateData({{ bad: true }}, [], {{ tabId: 101, url: "https://www.amazon.in/dp/B01FIRST" }});
  const invalidPayloadStatus = ctrl2.getUiState().status;
  const invalidPayloadTitle = byId["error-title"].textContent;

  // Unsupported/restricted page disables Retry
  ctrl2.setActiveTabContext({{ tabId: 101, url: "chrome://settings" }});
  const restrictedStart = ctrl2.startAnalysis();
  const restrictedStatus = ctrl2.getUiState().status;
  const restrictedRetryDisabled = byId["retry-btn"].disabled;

  console.log(JSON.stringify({{
    idleStatus,
    firstStart,
    secondStart,
    duringLoadingStatus,
    analyzeDisabledDuringLoad,
    analyzeSentForStale,
    extractAttempts,
    partialStatus,
    partialBannerVisible,
    partialPillText,
    fullSuccessStatus,
    fullSuccessPill,
    partialBannerHiddenOnSuccess,
    offlineStatus,
    offlineTitle,
    offlineHelpVisible,
    invalidPayloadStatus,
    invalidPayloadTitle,
    restrictedStart,
    restrictedStatus,
    restrictedRetryDisabled,
  }}));
}})();
"""
    res = subprocess.run(
        ["node", "-"],
        input=node_script,
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
        timeout=15,
    )
    if res.returncode != 0:
        raise AssertionError(f"Node runner failed ({res.returncode}): {res.stderr}")
    out = json.loads(res.stdout.strip().splitlines()[-1])

    assert out["idleStatus"] == "idle"
    assert out["firstStart"]["started"] is True
    assert out["secondStart"] == {
        "started": False,
        "reason": "REQUEST_IN_FLIGHT",
        "requestId": out["firstStart"]["requestId"],
    }
    assert out["duringLoadingStatus"] == "loading"
    assert out["analyzeDisabledDuringLoad"] is True
    assert out["analyzeSentForStale"] == 0

    assert out["extractAttempts"] == 2  # recovered automatically from transient SW port closed
    assert out["partialStatus"] == "partial"
    assert out["partialBannerVisible"] is True
    assert out["partialPillText"] == "Partial"

    assert out["fullSuccessStatus"] == "success"
    assert out["fullSuccessPill"] == "Complete"
    assert out["partialBannerHiddenOnSuccess"] is True

    assert out["offlineStatus"] == "error"
    assert out["offlineTitle"] == "Server Offline"
    assert out["offlineHelpVisible"] is True

    assert out["invalidPayloadStatus"] == "error"
    assert out["invalidPayloadTitle"] == "Invalid Backend Response"

    assert out["restrictedStart"]["started"] is False and out["restrictedStart"]["reason"] == "RESTRICTED_PAGE"
    assert out["restrictedStatus"] == "error"
    assert out["restrictedRetryDisabled"] is True


def test_w5_8_local_fastapi_background_worker_http_integration() -> None:
    """Exercise background.js real HTTP fetch against an ephemeral local FastAPI server (/health and /analyze)."""
    if not shutil.which("node"):
        pytest.skip("Node.js is required for background.js HTTP integration")

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    # Wait briefly for server readiness
    deadline = time.time() + 10.0
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started, "Ephemeral FastAPI uvicorn server failed to start"

    try:
        base_url = f"http://127.0.0.1:{port}"
        node_script = f"""
const fs = require("fs");
const vm = require("vm");

const configCode = fs.readFileSync({json.dumps(str(CONFIG_JS))}, "utf8");
const bgCode = fs.readFileSync({json.dumps(str(BACKGROUND_JS))}, "utf8");

const sandbox = {{
  console: {{ log: () => {{}}, warn: () => {{}}, error: () => {{}} }},
  URL,
  AbortController,
  fetch,
  setTimeout,
  clearTimeout,
  chrome: {{
    runtime: {{ id: "ext_local_test", onMessage: {{ addListener: () => {{}} }} }},
  }},
  importScripts: () => {{}},
  module: {{ exports: {{}} }},
  exports: {{}},
}};
sandbox.globalThis = sandbox;
vm.createContext(sandbox);
vm.runInContext(configCode, sandbox);
sandbox.module.exports.API_BASE_URL = {json.dumps(base_url)};
sandbox.module = {{ exports: {{}} }};
sandbox.exports = sandbox.module.exports;
vm.runInContext(bgCode, sandbox);

const bg = sandbox.module.exports;

(async () => {{
  const healthRes = await bg.handleHealthRequest({{ requestId: "req_h1" }});
  const analyzeRes = await bg.handleAnalyzeRequest({{
    requestId: "req_a1",
    tabId: 5,
    url: "https://www.amazon.in/dp/B09INTEG?utm_source=test",
    reviews: [
      {{ id: "r1", text: "Battery lasts around 8 hours in daily office work.", rating: 5, verified_purchase: true, has_images: true, has_video: false }},
      {{ id: "r2", text: "Decent build quality for the price point.", rating: 4, verified_purchase: true, has_images: false, has_video: false }},
      {{ id: "r3", text: "BEST EVER BUY NOW 100% GENUINE MUST BUY!!!", rating: 5, verified_purchase: false, has_images: false, has_video: false }},
    ],
    available_total: 12,
  }});
  console.log(JSON.stringify({{ healthRes, analyzeRes }}));
}})();
"""
        res = subprocess.run(
            ["node", "-"],
            input=node_script,
            capture_output=True,
            text=True,
            cwd=PROJECT_ROOT,
            timeout=20,
        )
        if res.returncode != 0:
            raise AssertionError(f"Node runner failed ({res.returncode}): {res.stderr}")
        out = json.loads(res.stdout.strip().splitlines()[-1])

        h = out["healthRes"]
        assert h["success"] is True
        assert h["requestId"] == "req_h1"
        assert h["data"]["status"] == "ok"

        a = out["analyzeRes"]
        assert a["success"] is True
        assert a["requestId"] == "req_a1"
        assert a["tabId"] == 5
        assert a["reviewsCount"] == 3
        assert a["data"]["summary"]["analyzed_count"] == 3
        assert len(a["data"]["results"]) == 3
    finally:
        server.should_exit = True
        thread.join(timeout=5)
