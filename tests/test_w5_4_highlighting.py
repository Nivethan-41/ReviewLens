"""Tests for W5.4: Opt-in in-page highlighting, ID/DOM matching, bounded observer, SPA cleanup, and stale guards."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from bs4 import BeautifulSoup
import pytest

from ml.config import PROJECT_ROOT
from tests.test_w4_1_extraction import _serialize_dom_node

EXTENSION_DIR = PROJECT_ROOT / "extension"
CONTENT_JS = EXTENSION_DIR / "content.js"
BACKGROUND_JS = EXTENSION_DIR / "background.js"
POPUP_HTML = EXTENSION_DIR / "popup.html"
FIXTURES_DIR = EXTENSION_DIR / "test"


def test_w5_4_popup_opt_in_controls_and_background_handlers() -> None:
    """Verify popup has opt-in highlight toggle/reset controls and background.js handles HIGHLIGHT/CLEAR_HIGHLIGHTS."""
    html = POPUP_HTML.read_text(encoding="utf-8")
    soup = BeautifulSoup(html, "html.parser")

    toggle_btn = soup.select_one("#highlight-toggle-btn")
    assert toggle_btn is not None
    assert toggle_btn.get("aria-pressed") == "false"

    reset_btn = soup.select_one("#highlight-reset-btn")
    assert reset_btn is not None
    assert "hidden" in (reset_btn.get("class") or [])
    assert soup.select_one("#highlight-status-text") is not None

    bg_code = BACKGROUND_JS.read_text(encoding="utf-8")
    assert '"HIGHLIGHT"' in bg_code
    assert '"CLEAR_HIGHLIGHTS"' in bg_code
    assert "STALE_PAGE_CONTEXT" in bg_code
    assert "applyReviewHighlights" in bg_code
    assert "clearReviewHighlights" in bg_code


def test_w5_4_highlighting_matching_rerender_cleanup_lazy_spa_and_stale_via_node() -> None:
    """Verify stable ID matching, non-destructive badges, no duplicates, lazy observer, SPA reset, and stale rejection."""
    if not shutil.which("node"):
        pytest.skip("Node.js is required to test content.js highlighting")

    amz_html = (FIXTURES_DIR / "fixture_amazon_in.html").read_text(encoding="utf-8")
    unsup_html = (FIXTURES_DIR / "fixture_unsupported.html").read_text(encoding="utf-8")

    amz_soup = BeautifulSoup(amz_html, "html.parser")
    amz_dom = _serialize_dom_node(amz_soup.find("html") or amz_soup)

    unsup_soup = BeautifulSoup(unsup_html, "html.parser")
    unsup_dom = _serialize_dom_node(unsup_soup.find("html") or unsup_soup)

    node_script = f"""
const contentJsPath = {json.dumps(str(CONTENT_JS))};
const amzTree = {json.dumps(amz_dom)};
const unsupTree = {json.dumps(unsup_dom)};

function createDomEnv(tree, initialHref) {{
  let listeners = {{}};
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
        contains: (c) => this._classes.has(c),
      }};
      this.childNodes = (raw.children || []).map((ch) => new NodeEl(ch, this));
      if (this.nodeType === 1 && this.childNodes.length === 0 && raw.textContent) {{
        this.childNodes.push(new NodeEl({{ nodeType: 3, textContent: String(raw.textContent) }}, this));
      }}
    }}
    get id() {{ return this.attrs.id || ""; }}
    set id(v) {{ this.attrs.id = String(v); }}
    get className() {{ return Array.from(this._classes).join(" "); }}
    get firstChild() {{ return this.childNodes[0] || null; }}
    get children() {{ return this.childNodes.filter((c) => c.nodeType === 1); }}
    get textContent() {{
      if (this.nodeType === 3) return this._text;
      return this.childNodes.map((c) => c.textContent).join("");
    }}
    set textContent(v) {{
      this.childNodes = [];
      this._text = String(v);
      if (this.nodeType === 1) {{
        this.childNodes.push(new NodeEl({{ nodeType: 3, textContent: String(v) }}, this));
      }}
    }}
    getAttribute(k) {{ return k in this.attrs ? this.attrs[k] : null; }}
    setAttribute(k, v) {{
      this.attrs[k] = String(v);
      if (k === "class") this._classes = new Set(String(v).split(/\\s+/).filter(Boolean));
    }}
    removeAttribute(k) {{ delete this.attrs[k]; }}
    cloneNode(deep = false) {{
      const copy = new NodeEl({{
        nodeType: this.nodeType,
        tagName: this.tagName,
        attrs: Object.assign({{}}, this.attrs),
        textContent: this._text,
        children: [],
      }}, null);
      if (deep && this.childNodes) {{
        copy.childNodes = this.childNodes.map((c) => {{
          const cc = c.cloneNode(true);
          cc.parentElement = copy;
          return cc;
        }});
      }}
      return copy;
    }}
    prepend(node) {{
      node.parentElement = this;
      node.isConnected = true;
      this.childNodes.unshift(node);
    }}
    appendChild(node) {{
      node.parentElement = this;
      node.isConnected = true;
      this.childNodes.push(node);
      return node;
    }}
    insertBefore(newNode, refNode) {{
      const idx = this.childNodes.indexOf(refNode);
      newNode.parentElement = this;
      newNode.isConnected = true;
      if (idx === -1) this.childNodes.push(newNode);
      else this.childNodes.splice(idx, 0, newNode);
      return newNode;
    }}
    remove() {{
      this.isConnected = false;
      if (!this.parentElement) return;
      const idx = this.parentElement.childNodes.indexOf(this);
      if (idx !== -1) this.parentElement.childNodes.splice(idx, 1);
      this.parentElement = null;
    }}
    matches(sel) {{
      const parts = sel.split(",").map((s) => s.trim()).filter(Boolean);
      return parts.some((p) => {{
        if (p.includes("[data-hook=\\"review\\"]") || p.includes("[data-hook='review']")) {{
          return this.getAttribute("data-hook") === "review";
        }}
        if (p.includes("data-review-id=")) {{
          const m = p.match(/data-review-id="([^"]+)"/);
          return m && this.getAttribute("data-review-id") === m[1];
        }}
        if (p.includes("data-reviewlens-badge")) {{
          return this.getAttribute("data-reviewlens-badge") === "true";
        }}
        if (p.includes("reviewlens-highlighted-suspicious")) {{
          return this.classList.contains("reviewlens-highlighted-suspicious");
        }}
        if (p.startsWith("#")) return this.id === p.slice(1);
        if (p.startsWith(".")) return this.classList.contains(p.slice(1));
        return this.tagName.toLowerCase() === p.toLowerCase();
      }});
    }}
    closest(sel) {{
      let cur = this;
      while (cur) {{
        if (cur.matches(sel)) return cur;
        cur = cur.parentElement;
      }}
      return null;
    }}
    querySelectorAll(sel) {{
      const out = [];
      const visit = (node) => {{
        if (node.nodeType === 1) {{
          // Support common selectors used by content.js
          const terms = sel.split(",").map((s) => s.trim()).filter(Boolean);
          const hit = terms.some((t) => {{
            if (t === "[data-reviewlens-badge=\\"true\\"]" || t === "[data-reviewlens-badge='true']") {{
              return node.getAttribute("data-reviewlens-badge") === "true";
            }}
            if (t === ".reviewlens-highlighted-suspicious") {{
              return node.classList.contains("reviewlens-highlighted-suspicious");
            }}
            if (t === "[data-reviewlens-id]") {{
              return node.getAttribute("data-reviewlens-id") !== null;
            }}
            if (t === "script[type=\\"application/ld+json\\"]" || t === "script[type='application/ld+json']") {{
              return node.tagName === "SCRIPT" && node.getAttribute("type") === "application/ld+json";
            }}
            if (t === "[data-hook=\\"review\\"]" || t === "[data-hook='review']" || t.startsWith("div[data-hook='review']") || t.startsWith("div[data-hook=\\"review\\"]")) {{
              return node.getAttribute("data-hook") === "review";
            }}
            if (t.includes("data-hook=\\"review-body\\"") || t.includes("data-hook='review-body'")) {{
              return node.getAttribute("data-hook") === "review-body";
            }}
            if (t.includes("review-text-content")) {{
              return node.classList.contains("review-text-content");
            }}
            if (t.includes("data-review-id=")) {{
              const m = t.match(/data-review-id="([^"]+)"/);
              return m && node.getAttribute("data-review-id") === m[1];
            }}
            if (t.startsWith(".")) return node.classList.contains(t.slice(1));
            if (t.startsWith("#")) return node.id === t.slice(1);
            return false;
          }});
          if (hit) out.push(node);
        }}
        (node.childNodes || []).forEach(visit);
      }};
      visit(this);
      return out;
    }}
    querySelector(sel) {{ return this.querySelectorAll(sel)[0] || null; }}
  }}

  const root = new NodeEl(tree);
  const head = root.querySelector("head") || root;
  const body = root.querySelector("body") || root;

  global.document = {{
    documentElement: root,
    head,
    body,
    querySelectorAll: (s) => root.querySelectorAll(s),
    querySelector: (s) => root.querySelector(s),
    getElementById: (id) => {{
      let found = null;
      const walk = (n) => {{
        if (found || n.nodeType !== 1) return;
        if (n.id === id) {{ found = n; return; }}
        (n.childNodes || []).forEach(walk);
      }};
      walk(root);
      return found;
    }},
    createElement: (tag) => new NodeEl({{ nodeType: 1, tagName: tag }}),
  }};

  global.window = {{
    location: {{ href: initialHref, hostname: new URL(initialHref).hostname }},
    addEventListener: (ev, fn) => {{ (listeners[ev] = listeners[ev] || []).push(fn); }},
    removeEventListener: (ev, fn) => {{
      listeners[ev] = (listeners[ev] || []).filter((f) => f !== fn);
    }},
    getComputedStyle: () => ({{ display: "block", visibility: "visible", opacity: "1" }}),
  }};

  global.MutationObserver = class {{
    constructor(cb) {{ activeObserverCb = cb; observerDisconnected = false; }}
    observe() {{ observerDisconnected = false; }}
    disconnect() {{ observerDisconnected = true; }}
  }};

  delete require.cache[require.resolve(contentJsPath)];
  const mod = require(contentJsPath);
  return {{
    mod,
    NodeEl,
    body,
    triggerPopstate(newHref) {{
      global.window.location.href = newHref;
      (listeners.popstate || []).forEach((fn) => fn());
    }},
    triggerMutation(addedNodes) {{
      if (activeObserverCb && !observerDisconnected) {{
        activeObserverCb([{{ addedNodes }}]);
      }}
    }},
    isObserverDisconnected: () => observerDisconnected,
  }};
}}

// --- Scenario A: Amazon fixture extraction + out-of-order results matching + rerender + cleanup ---
const env1 = createDomEnv(amzTree, "https://www.amazon.in/dp/B0TEST?ref=abc");
const extracted = env1.mod.extractReviews();
const targetSusp = extracted.reviews[1];
const targetGen = extracted.reviews[0];
const targetNodeBefore = env1.mod.findMatchingReviewDomElement({{ id: targetSusp.id }}, targetSusp);
const origBodyEl = targetNodeBefore && targetNodeBefore.querySelector('[data-hook="review-body"]');
const origBodyTextBefore = origBodyEl ? origBodyEl.textContent : "";

// Reversed order relative to DOM to prove matching is by ID/text, not array index!
const reversedResults = [
  {{
    id: targetSusp.id,
    label: "suspicious",
    confidence: 0.94,
    reasons: [{{ type: "style", text: "Excessive hype words detected" }}],
  }},
  {{
    id: targetGen.id,
    label: "genuine",
    confidence: 0.91,
    reasons: [{{ type: "pattern", text: "No strong deceptive signals found" }}],
  }},
];

const firstApply = env1.mod.applyReviewHighlights({{
  results: reversedResults,
  reviews: extracted.reviews,
  url: "https://www.amazon.in/dp/B0TEST",
  observeMs: 5000,
}});
// Re-apply immediately to verify NO duplicate badges
const secondApply = env1.mod.applyReviewHighlights({{
  results: reversedResults,
  reviews: extracted.reviews,
  url: "https://www.amazon.in/dp/B0TEST",
  observeMs: 5000,
}});
const badgesAfterSecond = global.document.querySelectorAll('[data-reviewlens-badge="true"]');
const highlightedNodes = global.document.querySelectorAll(".reviewlens-highlighted-suspicious");
const badgeText = badgesAfterSecond[0] ? badgesAfterSecond[0].textContent : "";
const firstCardHasBadge = highlightedNodes.length === 1 && highlightedNodes[0].getAttribute("data-reviewlens-id") === targetSusp.id;
const bodyTextDuringHighlight = origBodyEl ? origBodyEl.textContent : "";

// Stale URL rejection check
const staleAttempt = env1.mod.applyReviewHighlights({{
  results: reversedResults,
  reviews: extracted.reviews,
  url: "https://www.amazon.in/dp/DIFFERENT_ASIN",
}});

// Re-apply then trigger SPA navigation popstate cleanup
env1.mod.applyReviewHighlights({{
  results: reversedResults,
  reviews: extracted.reviews,
  url: "https://www.amazon.in/dp/B0TEST",
  observeMs: 5000,
}});
env1.triggerPopstate("https://www.amazon.in/dp/B0NEW_SPA");
const badgesAfterSpa = global.document.querySelectorAll('[data-reviewlens-badge="true"]').length;
const observerClearedOnSpa = env1.isObserverDisconnected();

// Lazy-loaded card test (card arrives AFTER applyReviewHighlights is armed)
const envLazy = createDomEnv({{ nodeType: 1, tagName: "HTML", children: [{{ nodeType: 1, tagName: "BODY", children: [] }}] }}, "https://www.amazon.in/dp/B0LAZY");
const lazyArm = envLazy.mod.applyReviewHighlights({{
  results: [{{
    id: "lazy_rev_1",
    label: "suspicious",
    confidence: 0.89,
    reasons: [{{ type: "pattern", text: "Repeated promotional phrasing" }}],
  }}],
  reviews: [{{ id: "lazy_rev_1", text: "AMAZING BEST EVER MIRACLE PRODUCT BUY NOW WOW!!!" }}],
  url: "https://www.amazon.in/dp/B0LAZY",
  observeMs: 5000,
}});
const lazyCard = new envLazy.NodeEl({{
  nodeType: 1,
  tagName: "DIV",
  attrs: {{ id: "lazy_rev_1", "data-hook": "review" }},
  children: [{{
    nodeType: 1,
    tagName: "SPAN",
    attrs: {{ "data-hook": "review-body" }},
    textContent: "AMAZING BEST EVER MIRACLE PRODUCT BUY NOW WOW!!!",
  }}],
}});
envLazy.body.appendChild(lazyCard);
envLazy.triggerMutation([lazyCard]);

setTimeout(() => {{
  const lazyBadges = global.document.querySelectorAll('[data-reviewlens-badge="true"]').length;
  envLazy.mod.clearReviewHighlights();
  const badgesAfterDisable = global.document.querySelectorAll('[data-reviewlens-badge="true"]').length;
  const stylesAfterDisable = global.document.getElementById("reviewlens-highlight-styles") !== null;
  const lazyObserverStopped = envLazy.isObserverDisconnected();

  // Unsupported page test
  const envUnsup = createDomEnv(unsupTree, "https://example.com/news/article");
  const unsupOut = envUnsup.mod.applyReviewHighlights({{
    results: reversedResults,
    reviews: extracted.reviews,
    url: "https://example.com/news/article",
    observeMs: 0,
  }});

  console.log(JSON.stringify({{
    extractedCount: extracted.reviews.length,
    firstApplyCount: firstApply.highlightedCount,
    secondApplyBadgeCount: badgesAfterSecond.length,
    firstCardHasBadge,
    textUnalteredDuringHighlight: origBodyTextBefore.length > 0 && bodyTextDuringHighlight === origBodyTextBefore,
    badgeHasReason: badgeText.includes("Excessive hype words detected"),
    staleBlocked: staleAttempt.success === false && staleAttempt.error === "STALE_PAGE_CONTEXT",
    badgesAfterSpa,
    observerClearedOnSpa,
    lazyInitialCount: lazyArm.highlightedCount,
    lazyBadgesAfterMutation: lazyBadges,
    badgesAfterDisable,
    stylesAfterDisable,
    lazyObserverStopped,
    unsupOut,
  }}));
}}, 320);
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
    assert out["extractedCount"] >= 2
    assert out["firstApplyCount"] == 1
    assert out["secondApplyBadgeCount"] == 1
    assert out["firstCardHasBadge"] is True
    assert out["textUnalteredDuringHighlight"] is True
    assert out["badgeHasReason"] is True
    assert out["staleBlocked"] is True
    assert out["badgesAfterSpa"] == 0
    assert out["observerClearedOnSpa"] is True
    assert out["lazyInitialCount"] == 0
    assert out["lazyBadgesAfterMutation"] == 1
    assert out["badgesAfterDisable"] == 0
    assert out["stylesAfterDisable"] is False
    assert out["lazyObserverStopped"] is True
    assert out["unsupOut"]["success"] is True
    assert out["unsupOut"]["highlightedCount"] == 0
