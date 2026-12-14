"""Tests for W6.1: Repeatable End-to-End Test Matrix across Amazon India, Flipkart, Meesho, and edge cases."""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Dict

import pytest
import uvicorn
from bs4 import BeautifulSoup

from api.main import app
from ml.config import PROJECT_ROOT
from tests.test_w4_1_extraction import _serialize_dom_node

EXTENSION_DIR = PROJECT_ROOT / "extension"
FIXTURES_DIR = EXTENSION_DIR / "test"
CONFIG_JS = EXTENSION_DIR / "config.js"
CONTENT_JS = EXTENSION_DIR / "content.js"
BACKGROUND_JS = EXTENSION_DIR / "background.js"
POPUP_JS = EXTENSION_DIR / "popup.js"
POPUP_HTML = EXTENSION_DIR / "popup.html"
CHROME_EXE = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")


def _load_serialized_fixture(filename: str) -> Dict[str, object]:
    raw_html = (FIXTURES_DIR / filename).read_text(encoding="utf-8")
    soup = BeautifulSoup(raw_html, "html.parser")
    return _serialize_dom_node(soup.find("html") or soup)


def _start_ephemeral_fastapi():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.time() + 10.0
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started, "Ephemeral FastAPI uvicorn server failed to start"
    return server, thread, port


def test_w6_1_repeatable_e2e_matrix_across_sites_and_failure_modes() -> None:
    """Execute full extraction -> background HTTP -> FastAPI /analyze -> popup (score/charts/cards/filters) -> highlighting matrix."""
    if not shutil.which("node"):
        pytest.skip("Node.js is required for E2E matrix execution")

    fixtures = {
        "amazon_in": _load_serialized_fixture("fixture_amazon_in.html"),
        "flipkart": _load_serialized_fixture("fixture_flipkart.html"),
        "meesho": _load_serialized_fixture("fixture_meesho.html"),
        "missing_dup": _load_serialized_fixture("fixture_missing_and_duplicates.html"),
        "unsupported": _load_serialized_fixture("fixture_unsupported.html"),
        "sample_reviews": _load_serialized_fixture("sample_reviews.html"),
    }

    server, thread, port = _start_ephemeral_fastapi()
    # Find an unused closed port for offline backend testing
    closed_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    closed_sock.bind(("127.0.0.1", 0))
    closed_port = closed_sock.getsockname()[1]
    closed_sock.close()

    try:
        base_url = f"http://127.0.0.1:{port}"
        offline_url = f"http://127.0.0.1:{closed_port}"

        node_script = f"""
const fs = require("fs");
const vm = require("vm");

const fixtures = {json.dumps(fixtures)};
const configCode = fs.readFileSync({json.dumps(str(CONFIG_JS))}, "utf8");
const contentCode = fs.readFileSync({json.dumps(str(CONTENT_JS))}, "utf8");
const bgCode = fs.readFileSync({json.dumps(str(BACKGROUND_JS))}, "utf8");
const popupCode = fs.readFileSync({json.dumps(str(POPUP_JS))}, "utf8");

function splitSelectors(selectorStr) {{
  const parts = [];
  let current = "";
  let inSingle = false;
  let inDouble = false;
  let bracketDepth = 0;
  let parenDepth = 0;
  for (let i = 0; i < selectorStr.length; i++) {{
    const ch = selectorStr[i];
    if (ch === "'" && !inDouble) inSingle = !inSingle;
    else if (ch === '"' && !inSingle) inDouble = !inDouble;
    else if (!inSingle && !inDouble) {{
      if (ch === "[") bracketDepth++;
      else if (ch === "]") bracketDepth = Math.max(0, bracketDepth - 1);
      else if (ch === "(") parenDepth++;
      else if (ch === ")") parenDepth = Math.max(0, parenDepth - 1);
      else if (ch === "," && bracketDepth === 0 && parenDepth === 0) {{
        if (current.trim()) parts.push(current.trim());
        current = "";
        continue;
      }}
    }}
    current += ch;
  }}
  if (current.trim()) parts.push(current.trim());
  return parts;
}}

function splitCombinators(sel) {{
  const tokens = [];
  let current = "";
  let inSingle = false;
  let inDouble = false;
  let bracketDepth = 0;
  let parenDepth = 0;
  for (let i = 0; i < sel.length; i++) {{
    const ch = sel[i];
    if (ch === "'" && !inDouble) inSingle = !inSingle;
    else if (ch === '"' && !inSingle) inDouble = !inDouble;
    else if (!inSingle && !inDouble) {{
      if (ch === "[") bracketDepth++;
      else if (ch === "]") bracketDepth = Math.max(0, bracketDepth - 1);
      else if (ch === "(") parenDepth++;
      else if (ch === ")") parenDepth = Math.max(0, parenDepth - 1);
      else if (ch === ">" && bracketDepth === 0 && parenDepth === 0) {{
        if (current.trim()) tokens.push({{ type: "sel", value: current.trim() }});
        tokens.push({{ type: "comb", value: ">" }});
        current = "";
        continue;
      }} else if (/\\s/.test(ch) && bracketDepth === 0 && parenDepth === 0) {{
        if (current.trim()) {{
          tokens.push({{ type: "sel", value: current.trim() }});
          tokens.push({{ type: "comb", value: " " }});
          current = "";
        }}
        continue;
      }}
    }}
    current += ch;
  }}
  if (current.trim()) tokens.push({{ type: "sel", value: current.trim() }});
  const cleaned = [];
  for (const t of tokens) {{
    if (t.type === "comb" && t.value === " ") {{
      if (cleaned.length && cleaned[cleaned.length - 1].type === "comb") continue;
    }} else if (t.type === "comb" && t.value === ">") {{
      if (cleaned.length && cleaned[cleaned.length - 1].type === "comb" && cleaned[cleaned.length - 1].value === " ") {{
        cleaned.pop();
      }}
    }}
    cleaned.push(t);
  }}
  if (cleaned.length && cleaned[cleaned.length - 1].type === "comb") cleaned.pop();
  return cleaned;
}}

function matchSimple(el, simple) {{
  if (!el || el.nodeType !== 1) return false;
  let s = simple.trim();
  if (!s) return false;

  const notMatches = [];
  s = s.replace(/:not\\(([^)]+)\\)/g, (_, inner) => {{
    notMatches.push(inner);
    return "";
  }});
  for (const inner of notMatches) {{
    if (matchSimple(el, inner)) return false;
  }}

  if (s.includes(":first-child")) {{
    s = s.replace(/:first-child/g, "");
    if (!el.parentElement || el.parentElement.children[0] !== el) return false;
  }}

  const tagMatch = s.match(/^[a-zA-Z0-9_-]+/);
  if (tagMatch) {{
    if (el.tagName.toLowerCase() !== tagMatch[0].toLowerCase()) return false;
    s = s.slice(tagMatch[0].length);
  }}

  const attrRegex = /\\[([^\\]=*~^$|]+)(?:([*^$|~]?=)(?:"([^"]*)"|'([^']*)'|([^\\]]*)))?(?:\\s+(i))?\\]/g;
  let remainingFailed = false;
  const remaining = s.replace(attrRegex, (_, attr, op, v1, v2, v3, flag) => {{
    const expected = v1 !== undefined ? v1 : (v2 !== undefined ? v2 : (v3 || ""));
    const actual = el.getAttribute(attr);
    if (!op) {{
      if (actual === null) remainingFailed = true;
    }} else if (actual === null) {{
      remainingFailed = true;
    }} else {{
      const a = flag === "i" ? actual.toLowerCase() : actual;
      const e = flag === "i" ? expected.toLowerCase() : expected;
      if (op === "=" && a !== e) remainingFailed = true;
      else if (op === "*=" && !a.includes(e)) remainingFailed = true;
      else if (op === "^=" && !a.startsWith(e)) remainingFailed = true;
      else if (op === "$=" && !a.endsWith(e)) remainingFailed = true;
      else if (op === "~=" && !a.split(/\\s+/).includes(e)) remainingFailed = true;
    }}
    return "";
  }});
  if (remainingFailed) return false;

  const idMatch = remaining.match(/#([a-zA-Z0-9_-]+)/g) || [];
  for (const idTok of idMatch) {{
    if (el.id !== idTok.slice(1)) return false;
  }}

  const clsMatch = remaining.match(/\\.([a-zA-Z0-9_-]+)/g) || [];
  for (const clsTok of clsMatch) {{
    if (!el.classList.contains(clsTok.slice(1))) return false;
  }}

  return true;
}}

function matchesCompound(el, selector) {{
  const tokens = splitCombinators(selector);
  if (!tokens.length) return false;
  if (!matchSimple(el, tokens[tokens.length - 1].value)) return false;
  let curr = el;
  for (let i = tokens.length - 2; i >= 0; i -= 2) {{
    const comb = tokens[i].value;
    const prevSel = tokens[i - 1].value;
    if (comb === ">") {{
      curr = curr.parentElement;
      if (!curr || !matchSimple(curr, prevSel)) return false;
    }} else {{
      let p = curr.parentElement;
      let found = false;
      while (p) {{
        if (matchSimple(p, prevSel)) {{
          curr = p;
          found = true;
          break;
        }}
        p = p.parentElement;
      }}
      if (!found) return false;
    }}
  }}
  return true;
}}

function matchesSelectorList(el, selectorStr) {{
  return splitSelectors(selectorStr).some((s) => matchesCompound(el, s));
}}

function createPageDom(tree, href) {{
  const listeners = {{}};
  let activeObserverCb = null;
  let observerDisconnected = true;

  class NodeEl {{
    constructor(raw, parent = null) {{
      this.nodeType = raw.nodeType || 1;
      this.tagName = (raw.tagName || "DIV").toUpperCase();
      this.attrs = Object.assign({{}}, raw.attrs || {{}});
      this._text = raw.textContent || "";
      this.parentElement = parent;
      this.isConnected = true;
      this._classes = new Set((this.attrs.class || "").split(/\\s+/).filter(Boolean));
      this.classList = {{
        add: (...cs) => {{ cs.forEach((c) => this._classes.add(c)); this.attrs.class = Array.from(this._classes).join(" "); }},
        remove: (...cs) => {{ cs.forEach((c) => this._classes.delete(c)); this.attrs.class = Array.from(this._classes).join(" "); }},
        toggle: (c, f) => {{ if (f) this._classes.add(c); else this._classes.delete(c); this.attrs.class = Array.from(this._classes).join(" "); }},
        contains: (c) => this._classes.has(c),
      }};
      this.style = {{}};
      const st = this.attrs.style || "";
      if (st.includes("display: none") || st.includes("display:none")) this.style.display = "none";
      this.childNodes = (raw.children || []).map((ch) => new NodeEl(ch, this));
      if (this.nodeType === 1 && this.childNodes.length === 0 && raw.textContent) {{
        this.childNodes.push(new NodeEl({{ nodeType: 3, textContent: String(raw.textContent) }}, this));
      }}
    }}
    get id() {{ return this.attrs.id || ""; }}
    set id(v) {{ this.attrs.id = String(v); }}
    get className() {{ return Array.from(this._classes).join(" "); }}
    set className(v) {{
      this._classes.clear();
      String(v || "").split(/\\s+/).filter(Boolean).forEach((c) => this._classes.add(c));
      this.attrs.class = Array.from(this._classes).join(" ");
    }}
    get firstChild() {{ return this.childNodes[0] || null; }}
    get children() {{ return this.childNodes.filter((c) => c.nodeType === 1); }}
    get textContent() {{
      if (this.nodeType === 3) return this._text;
      return this.childNodes.map((c) => c.textContent).join("");
    }}
    set textContent(v) {{
      this.childNodes = [];
      this._text = String(v);
      if (this.nodeType === 1) this.childNodes.push(new NodeEl({{ nodeType: 3, textContent: String(v) }}, this));
    }}
    getAttribute(k) {{ return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; }}
    hasAttribute(k) {{ return Object.prototype.hasOwnProperty.call(this.attrs, k); }}
    matches(sel) {{ return this.nodeType === 1 && matchesSelectorList(this, sel); }}
    setAttribute(k, v) {{
      this.attrs[k] = String(v);
      if (k === "class") this.className = v;
    }}
    removeAttribute(k) {{
      delete this.attrs[k];
      if (k === "class") this._classes.clear();
    }}
    after(...nodes) {{
      if (!this.parentElement) return;
      const idx = this.parentElement.childNodes.indexOf(this);
      const inserted = nodes.map((n) => {{
        const node = typeof n === "string" ? new NodeEl({{ nodeType: 3, textContent: n }}) : n;
        node.parentElement = this.parentElement;
        return node;
      }});
      this.parentElement.childNodes.splice(idx + 1, 0, ...inserted);
    }}
    cloneNode(deep = false) {{
      const clone = new NodeEl({{ nodeType: this.nodeType, tagName: this.tagName, attrs: this.attrs, textContent: this._text }}, null);
      if (deep) {{
        clone.childNodes = this.childNodes.map((ch) => {{
          const c = ch.cloneNode(true);
          c.parentElement = clone;
          return c;
        }});
      }}
      return clone;
    }}
    appendChild(ch) {{ ch.parentElement = this; this.childNodes.push(ch); return ch; }}
    insertBefore(ch, ref) {{
      ch.parentElement = this;
      const idx = this.childNodes.indexOf(ref);
      if (idx === -1) this.childNodes.push(ch);
      else this.childNodes.splice(idx, 0, ch);
      return ch;
    }}
    remove() {{
      if (this.parentElement) {{
        this.parentElement.childNodes = this.parentElement.childNodes.filter((c) => c !== this);
      }}
      this.isConnected = false;
    }}
    closest(sel) {{
      let cur = this;
      while (cur) {{ if (matchesSelectorList(cur, sel)) return cur; cur = cur.parentElement; }}
      return null;
    }}
    querySelectorAll(sel) {{
      const out = [];
      const walk = (n) => {{
        for (const ch of n.children) {{
          if (matchesSelectorList(ch, sel)) out.push(ch);
          walk(ch);
        }}
      }};
      walk(this);
      return out;
    }}
    querySelector(sel) {{ return this.querySelectorAll(sel)[0] || null; }}
  }}

  const root = new NodeEl(tree);
  const body = root.querySelector("body") || root;
  const pageDoc = {{
    body,
    documentElement: root,
    querySelectorAll: (sel) => root.querySelectorAll(sel),
    querySelector: (sel) => root.querySelector(sel),
    createElement: (tag) => new NodeEl({{ tagName: tag, nodeType: 1 }}),
    createTextNode: (t) => new NodeEl({{ nodeType: 3, textContent: String(t) }}),
  }};
  const loc = {{ href }};
  const win = {{
    location: loc,
    document: pageDoc,
    getComputedStyle: (el) => ({{
      display: (el && el.style && el.style.display) || "block",
      visibility: "visible",
    }}),
    addEventListener: (ev, fn) => {{ (listeners[ev] = listeners[ev] || []).push(fn); }},
    dispatchEvent: (evName) => {{ (listeners[evName] || []).forEach((fn) => fn()); }},
    MutationObserver: class {{
      constructor(cb) {{ activeObserverCb = cb; }}
      observe() {{ observerDisconnected = false; }}
      disconnect() {{ observerDisconnected = true; }}
    }},
    triggerLazyMutation(newRawNode, parentEl = body) {{
      const el = new NodeEl(newRawNode, parentEl);
      parentEl.appendChild(el);
      if (!observerDisconnected && activeObserverCb) activeObserverCb([{{ addedNodes: [el] }}]);
    }},
    setHref(nextHref) {{ loc.href = nextHref; }},
  }};
  return {{ pageDoc, win }};
}}

function createPopupDom() {{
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
  ids.forEach((id) => {{ byId[id] = makeEl(id.startsWith("filter-") ? "select" : id.endsWith("-btn") ? "button" : "div", id); }});
  const chips = ["all", "media", "suspicious", "genuine"].map((f, idx) => {{
    const c = makeEl("button");
    c.className = idx === 0 ? "chip active" : "chip";
    c.setAttribute("data-filter", f);
    c.setAttribute("aria-pressed", idx === 0 ? "true" : "false");
    return c;
  }});

  const doc = {{
    getElementById: (id) => byId[id] || null,
    querySelectorAll: (sel) => (sel === ".filter-chips .chip" ? chips : []),
    createElement: (tag) => makeEl(tag),
    createElementNS: (_ns, tag) => makeEl(tag),
    createTextNode: (t) => ({{ nodeType: 3, textContent: String(t) }}),
    addEventListener: () => {{}},
  }};
  return {{ doc, byId, chips }};
}}

function loadContentContext(tree, href) {{
  const {{ pageDoc, win }} = createPageDom(tree, href);
  const ctx = {{
    console: {{ log: () => {{}}, warn: () => {{}}, error: () => {{}} }},
    document: pageDoc,
    window: win,
    location: win.location,
    Node: {{ ELEMENT_NODE: 1, TEXT_NODE: 3 }},
    MutationObserver: win.MutationObserver,
    getComputedStyle: win.getComputedStyle,
    setTimeout,
    clearTimeout,
    URL,
    module: {{ exports: {{}} }},
    exports: {{}},
  }};
  ctx.window.document = pageDoc;
  ctx.globalThis = ctx;
  vm.createContext(ctx);
  vm.runInContext(configCode, ctx);
  vm.runInContext(contentCode, ctx);
  return {{ content: ctx.module.exports, win, pageDoc }};
}}

function loadBackgroundContext(apiBaseUrl, getActivePageState) {{
  const ctx = {{
    console: {{ log: () => {{}}, warn: () => {{}}, error: () => {{}} }},
    URL,
    AbortController,
    fetch,
    setTimeout,
    clearTimeout,
    chrome: {{
      runtime: {{ id: "ext_matrix_test", onMessage: {{ addListener: () => {{}} }} }},
      tabs: {{
        query: async () => {{
          const st = getActivePageState();
          return st ? [{{ id: st.tabId, url: st.url, title: st.title }}] : [];
        }},
      }},
      scripting: {{
        executeScript: async () => [],
      }},
    }},
    importScripts: () => {{}},
    module: {{ exports: {{}} }},
    exports: {{}},
  }};
  ctx.globalThis = ctx;
  vm.createContext(ctx);
  vm.runInContext(configCode, ctx);
  ctx.module.exports.API_BASE_URL = apiBaseUrl;
  ctx.module = {{ exports: {{}} }};
  ctx.exports = ctx.module.exports;
  vm.runInContext(bgCode, ctx);
  return ctx.module.exports;
}}

async function runSiteCase({{ name, tree, url, title, apiBaseUrl, testFilter = null, forceHighlightId = null }}) {{
  const {{ content, win }} = loadContentContext(tree, url);
  let activePage = {{ tabId: 1, url, title, content }};
  const bg = loadBackgroundContext(apiBaseUrl, () => activePage);

  // 1. Extraction
  const extracted = await content.extractReviewsWithObserver({{ maxWaitMs: 60, idleMs: 20, maxMutations: 10 }});
  const reviews = extracted.reviews || [];
  const sellerInfo = extracted.seller_info || null;

  // 2. Real FastAPI HTTP call via background worker
  const apiRes = await bg.handleAnalyzeRequest({{
    requestId: `mx_${{name}}`,
    tabId: 1,
    url,
    reviews,
    seller_info: sellerInfo,
    available_total: extracted.available_total ?? null,
  }});

  // 3. Popup render (Score, Charts, Cards, Filters)
  const {{ doc, byId }} = createPopupDom();
  const popupCtx = {{
    console,
    document: doc,
    window: {{}},
    URL,
    AbortController,
    fetch: async () => ({{ ok: false, status: 503 }}),
    setTimeout,
    clearTimeout,
    chrome: undefined,
    module: {{ exports: {{}} }},
    exports: {{}},
  }};
  popupCtx.globalThis = popupCtx;
  vm.createContext(popupCtx);
  vm.runInContext(configCode, popupCtx);
  popupCtx.module = {{ exports: {{}} }};
  popupCtx.exports = popupCtx.module.exports;
  vm.runInContext(popupCode, popupCtx);

  const popup = popupCtx.ReviewLensPopup;
  const ctrl = popup.initReviewLensPopup(doc, {{ swRetryDelayMs: 5 }});
  await new Promise((r) => setTimeout(r, 10));

  ctrl.setStateData(apiRes.data, reviews, {{ tabId: 1, url, title }});

  const renderedCards = byId["reviews-list"].children;
  const renderedCardIds = renderedCards.map((c) => c.getAttribute("data-review-id"));
  const initialHeader = byId["reviews-header-count"].textContent;

  let filteredCount = null;
  let resetCount = null;
  if (testFilter) {{
    ctrl.applyFilters(testFilter);
    filteredCount = byId["reviews-list"].children.length;
    ctrl.resetFilters();
    resetCount = byId["reviews-list"].children.length;
  }}

  // 4. In-page highlighting (uses real suspicious results or forced suspicious ID to verify DOM matching)
  const highlightTargets = forceHighlightId
    ? apiRes.data.results.map((r) => (r.id === forceHighlightId ? {{ ...r, label: "suspicious", reasons: [{{ type: "pattern", text: "Matrix highlight test" }}] }} : r))
    : apiRes.data.results;
  const hl1 = content.applyReviewHighlights({{ results: highlightTargets, reviews, url }});
  const hl2 = content.applyReviewHighlights({{ results: highlightTargets, reviews, url }}); // idempotence
  const cleared = content.clearReviewHighlights();

  return {{
    name,
    extractedCount: reviews.length,
    extractedIds: reviews.map((r) => r.id),
    sellerName: sellerInfo ? sellerInfo.name : null,
    apiSuccess: apiRes.success,
    analyzedCount: apiRes.data.summary.analyzed_count,
    excludedCount: apiRes.data.summary.excluded_count,
    scoreText: byId["product-genuineness-score"].textContent,
    verdictText: byId["genuineness-verdict"].textContent,
    uiStatus: ctrl.getUiState().status,
    partialBannerVisible: !byId["partial-state-banner"].classList.contains("hidden"),
    chartSummary: byId["classification-chart-summary"].textContent,
    ratingMissingText: byId["rating-missing-row"].textContent,
    renderedCardIds,
    allCardTextJoined: renderedCards.map((c) => c.textContent).join(" | "),
    initialHeader,
    filteredCount,
    resetCount,
    hl1Count: hl1.highlightedCount,
    hl2Count: hl2.highlightedCount,
    clearedOk: cleared.cleared,
  }};
}}

(async () => {{
  const mx01 = await runSiteCase({{
    name: "amazon_in",
    tree: fixtures.amazon_in,
    url: "https://www.amazon.in/dp/B09AMZTEST?ref=test",
    title: "Amazon India Fixture",
    apiBaseUrl: {json.dumps(base_url)},
    testFilter: {{ verified: "verified", media: "with_media" }},
    forceHighlightId: "amz-fix-1",
  }});

  const mx02 = await runSiteCase({{
    name: "flipkart",
    tree: fixtures.flipkart,
    url: "https://www.flipkart.com/kettle/p/itmFKTEST",
    title: "Flipkart Fixture",
    apiBaseUrl: {json.dumps(base_url)},
    testFilter: {{ verified: "unverified", media: "with_media" }},
    forceHighlightId: "fk-fix-2",
  }});

  const mx03 = await runSiteCase({{
    name: "meesho",
    tree: fixtures.meesho,
    url: "https://www.meesho.com/kurta/p/MSHTEST",
    title: "Meesho Fixture",
    apiBaseUrl: {json.dumps(base_url)},
    testFilter: {{ verified: "unverified", media: "no_media" }},
    forceHighlightId: "msh-fix-1",
  }});

  const mx04 = await runSiteCase({{
    name: "sample_reviews_scored",
    tree: fixtures.sample_reviews,
    url: "https://www.amazon.in/dp/B09SCORED",
    title: "Scored Sample Page",
    apiBaseUrl: {json.dumps(base_url)},
    testFilter: {{ classification: "suspicious" }},
  }});

  const mx05 = await runSiteCase({{
    name: "missing_dup",
    tree: fixtures.missing_dup,
    url: "https://www.amazon.in/dp/B09PARTIAL",
    title: "Partial & Duplicates Fixture",
    apiBaseUrl: {json.dumps(base_url)},
    testFilter: {{ media: "unknown" }},
  }});

  // MX-06: Unsupported & Missing reviews
  const unsupCtx = loadContentContext(fixtures.unsupported, "https://example.com/login");
  const unsupExtracted = await unsupCtx.content.extractReviewsWithObserver({{ maxWaitMs: 30, idleMs: 10, maxMutations: 5 }});
  const bgUnsup = loadBackgroundContext({json.dumps(base_url)}, () => ({{ tabId: 2, url: "https://example.com/login", title: "Login" }}));
  const unsupAnalyze = await bgUnsup.handleAnalyzeRequest({{
    requestId: "mx_unsup",
    tabId: 2,
    url: "https://example.com/login",
    reviews: unsupExtracted.reviews,
  }});
  const restrictedClassify = bgUnsup.classifyPageUrl("chrome://extensions");

  // MX-08: SPA Navigation + Lazy Loading + Stale Highlight Rejection
  const spaCtx = loadContentContext(fixtures.amazon_in, "https://www.amazon.in/dp/B01SPA_A");
  spaCtx.content.extractReviews();
  spaCtx.content.applyReviewHighlights({{
    results: [{{ id: "amz-fix-1", label: "suspicious", reasons: [{{ type: "pattern", text: "SPA test" }}] }}],
    reviews: [{{ id: "amz-fix-1", text: "Battery easily lasts 18 hours on a single charge. Contact support@example.com if needed." }}],
    url: "https://www.amazon.in/dp/B01SPA_A",
  }});
  const spaBadgesBeforeNav = spaCtx.pageDoc.querySelectorAll('[data-reviewlens-badge="true"]').length;
  spaCtx.win.setHref("https://www.amazon.in/dp/B02SPA_B");
  spaCtx.win.dispatchEvent("popstate");
  const spaBadgesAfterNav = spaCtx.pageDoc.querySelectorAll('[data-reviewlens-badge="true"]').length;
  const staleHlAfterNav = spaCtx.content.applyReviewHighlights({{
    results: [{{ id: "amz-fix-1", label: "suspicious", reasons: [] }}],
    reviews: [{{ id: "amz-fix-1", text: "Old" }}],
    url: "https://www.amazon.in/dp/B01SPA_A",
  }});
  // Lazy-loaded review appended after navigation via bounded observer
  const lazyPromise = spaCtx.content.extractReviewsWithObserver({{ maxWaitMs: 80, idleMs: 25, maxMutations: 10 }});
  const listEl = spaCtx.pageDoc.querySelector("#cm-cr-dp-review-list") || spaCtx.pageDoc.body;
  spaCtx.win.triggerLazyMutation({{
    nodeType: 1,
    tagName: "DIV",
    attrs: {{ "data-hook": "review", id: "amz-lazy-spa" }},
    children: [
      {{ nodeType: 1, tagName: "DIV", attrs: {{ "data-hook": "review-body" }}, children: [{{ nodeType: 3, textContent: "Lazy loaded review on navigated SPA route." }}] }}
    ],
  }}, listEl);
  const lazyOut = await lazyPromise;
  const spaLazyCaptured = lazyOut.reviews.some((r) => r.id === "amz-lazy-spa");

  // MX-09: Offline Backend -> SERVER_OFFLINE
  const bgOffline = loadBackgroundContext({json.dumps(offline_url)}, () => ({{ tabId: 3, url: "https://www.amazon.in/dp/B09OFF", title: "Offline" }}));
  const offlineRes = await bgOffline.handleAnalyzeRequest({{
    requestId: "mx_offline",
    tabId: 3,
    url: "https://www.amazon.in/dp/B09OFF",
    reviews: [{{ id: "r_off", text: "Sample text for offline test." }}],
  }});

  console.log(JSON.stringify({{
    mx01,
    mx02,
    mx03,
    mx04,
    mx05,
    mx06: {{
      unsupCount: unsupExtracted.reviews.length,
      unsupError: unsupAnalyze.error,
      restrictedError: restrictedClassify.error,
    }},
    mx08: {{
      spaBadgesBeforeNav,
      spaBadgesAfterNav,
      staleHlError: staleHlAfterNav.error,
      spaLazyCaptured,
    }},
    mx09: {{
      offlineSuccess: offlineRes.success,
      offlineError: offlineRes.error,
    }},
  }}));
}})();
"""
        res = subprocess.run(
            ["node", "-"],
            input=node_script,
            capture_output=True,
            text=True,
            cwd=PROJECT_ROOT,
            timeout=30,
        )
        if res.returncode != 0:
            raise AssertionError(f"E2E Matrix Node runner failed ({res.returncode}): {res.stderr}")
        out = json.loads(res.stdout.strip().splitlines()[-1])

        # MX-01: Amazon India
        m1 = out["mx01"]
        assert m1["extractedCount"] == 2
        assert m1["extractedIds"] == ["amz-fix-1", "amz-fix-2"]
        assert m1["sellerName"] == "Example Electronics Retail"
        assert m1["apiSuccess"] is True and m1["analyzedCount"] == 2
        assert m1["scoreText"] == "N/A" and m1["uiStatus"] == "partial" and m1["partialBannerVisible"] is True
        assert "support@example.com" not in m1["allCardTextJoined"]
        assert "Reviewer One" not in m1["allCardTextJoined"]
        assert m1["filteredCount"] == 1 and m1["resetCount"] == 2
        assert m1["hl1Count"] >= 1 and m1["hl2Count"] == m1["hl1Count"] and m1["clearedOk"] is True

        # MX-02: Flipkart
        m2 = out["mx02"]
        assert m2["extractedCount"] == 2
        assert m2["extractedIds"] == ["fk-fix-1", "fk-fix-2"]
        assert m2["sellerName"] == "ExampleMart Retail"
        assert m2["apiSuccess"] is True and m2["analyzedCount"] == 2
        assert m2["scoreText"] == "N/A" and m2["uiStatus"] == "partial"
        assert "Missing / unrated: 1 of 2" in m2["ratingMissingText"]
        assert m2["filteredCount"] == 1 and m2["resetCount"] == 2
        assert m2["hl1Count"] >= 1 and m2["hl2Count"] == m2["hl1Count"] and m2["clearedOk"] is True

        # MX-03: Meesho
        m3 = out["mx03"]
        assert m3["extractedCount"] == 2
        assert m3["extractedIds"] == ["msh-fix-1", "msh-fix-2"]
        assert m3["sellerName"] == "Example Apparel House"
        assert m3["apiSuccess"] is True and m3["analyzedCount"] == 2
        assert m3["scoreText"] == "N/A" and m3["uiStatus"] == "partial"
        assert "Missing / unrated: 1 of 2" in m3["ratingMissingText"]
        assert m3["filteredCount"] == 1 and m3["resetCount"] == 2
        assert m3["hl1Count"] >= 1 and m3["hl2Count"] == m3["hl1Count"] and m3["clearedOk"] is True

        # MX-04: Scored 12-review page (non-null score, charts, cards, filters, suspicious highlighting)
        m4 = out["mx04"]
        assert m4["extractedCount"] == 12
        assert m4["apiSuccess"] is True and m4["analyzedCount"] == 12
        assert m4["scoreText"].isdigit() and 0 <= int(m4["scoreText"]) <= 100
        assert m4["initialHeader"] == "Reviews (12 of 12)"
        assert m4["filteredCount"] >= 1 and m4["resetCount"] == 12
        assert m4["hl1Count"] >= 1 and m4["hl2Count"] == m4["hl1Count"] and m4["clearedOk"] is True

        # MX-05: Missing fields & duplicates fixture
        m5 = out["mx05"]
        assert m5["extractedCount"] == 2
        assert m5["apiSuccess"] is True and m5["analyzedCount"] == 2
        assert m5["scoreText"] == "N/A" and m5["uiStatus"] == "partial"
        assert "user@example.com" not in m5["allCardTextJoined"]

        # MX-06 / MX-07: Unsupported & Missing reviews
        assert out["mx06"]["unsupCount"] == 0
        assert out["mx06"]["unsupError"] == "NO_REVIEWS_FOUND"
        assert out["mx06"]["restrictedError"] == "RESTRICTED_PAGE"

        # MX-08: SPA navigation cleanup, lazy capture, & stale highlight rejection
        assert out["mx08"]["spaBadgesBeforeNav"] == 1
        assert out["mx08"]["spaBadgesAfterNav"] == 0
        assert out["mx08"]["staleHlError"] == "STALE_PAGE_CONTEXT"
        assert out["mx08"]["spaLazyCaptured"] is True

        # MX-09: Offline backend
        assert out["mx09"]["offlineSuccess"] is False
        assert out["mx09"]["offlineError"] == "SERVER_OFFLINE"
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def test_w6_1_headless_chrome_renders_popup_and_fixtures() -> None:
    """Verify real Chromium headless renders popup.html and sanitized fixtures cleanly when Chrome is installed."""
    if not CHROME_EXE.exists():
        pytest.skip("Google Chrome binary not found at standard Windows path")

    for target_path in [
        POPUP_HTML,
        FIXTURES_DIR / "fixture_amazon_in.html",
        FIXTURES_DIR / "fixture_flipkart.html",
        FIXTURES_DIR / "fixture_meesho.html",
        FIXTURES_DIR / "fixture_unsupported.html",
    ]:
        uri = target_path.resolve().as_uri()
        res = subprocess.run(
            [str(CHROME_EXE), "--headless", "--disable-gpu", "--dump-dom", uri],
            capture_output=True,
            text=True,
            timeout=25,
        )
        assert res.returncode == 0, f"Headless Chrome failed on {target_path.name}: {res.stderr}"
        assert "<body" in res.stdout.lower()
