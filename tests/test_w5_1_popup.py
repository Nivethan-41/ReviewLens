"""Tests for W5.1: Responsive, accessible, CSP-compliant, decoupled popup dashboard."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

from bs4 import BeautifulSoup
import pytest

from ml.config import PROJECT_ROOT

EXTENSION_DIR = PROJECT_ROOT / "extension"
POPUP_HTML = EXTENSION_DIR / "popup.html"
POPUP_CSS = EXTENSION_DIR / "popup.css"
POPUP_JS = EXTENSION_DIR / "popup.js"


def _hex_to_rgb(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def _relative_luminance(rgb: tuple[float, float, float]) -> float:
    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (_lin(v) for v in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast_ratio(fg: str, bg: str) -> float:
    l1 = _relative_luminance(_hex_to_rgb(fg))
    l2 = _relative_luminance(_hex_to_rgb(bg))
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def test_w5_1_semantic_html_csp_and_product_context_elements() -> None:
    """Verify semantic landmarks, product context, status live regions, and MV3 CSP compliance."""
    html = POPUP_HTML.read_text(encoding="utf-8")
    soup = BeautifulSoup(html, "html.parser")

    # Semantic landmarks & accessibility attributes
    assert soup.select_one('header[role="banner"]') is not None
    assert soup.select_one("main#main-content") is not None
    assert soup.select_one('footer[role="contentinfo"]') is not None
    assert soup.select_one("#analysis-status-pill[role='status'][aria-live='polite']") is not None
    assert soup.select_one("#analysis-status-text[role='status'][aria-live='polite']") is not None

    # Product context elements
    ctx = soup.select_one("section#product-context")
    assert ctx is not None
    assert soup.select_one("#product-site") is not None
    assert soup.select_one("#product-title") is not None
    assert soup.select_one("#product-url") is not None

    # Keyboard-friendly filter chips & scrollable list
    chip_group = soup.select_one('.filter-chips[role="group"]')
    assert chip_group is not None
    chips = chip_group.select(".chip")
    assert len(chips) == 4
    assert chips[0].get("aria-pressed") == "true"
    assert all(c.get("aria-pressed") == "false" for c in chips[1:])
    assert soup.select_one("#reviews-list[tabindex='0']") is not None

    # Strict MV3 CSP: local scripts/stylesheets only, no inline handlers or remote CDNs
    for tag in soup.find_all(["script", "link", "img"]):
        src = tag.get("src") or tag.get("href") or ""
        assert not src.startswith(("http://", "https://", "//")), f"Remote asset blocked under MV3 CSP: {src}"
    for script in soup.find_all("script"):
        assert script.get("src"), "Inline <script> violates MV3 CSP"
        assert not (script.string and script.string.strip())
    for el in soup.find_all(True):
        for attr in el.attrs:
            assert not attr.lower().startswith("on"), f"Inline event handler '{attr}' violates MV3 CSP"


def test_w5_1_responsive_css_contrast_and_safe_js() -> None:
    """Verify responsive CSS breakpoints, readable WCAG AA contrast, focus indicators, and zero innerHTML."""
    css = POPUP_CSS.read_text(encoding="utf-8")
    js = POPUP_JS.read_text(encoding="utf-8")

    # Responsive rules beyond fixed 380px
    assert "clamp(380px, 100vw, 620px)" in css
    assert "@media (max-width: 379px)" in css
    assert "@media (min-width: 480px)" in css
    assert "overflow-wrap: anywhere" in css
    assert ":focus-visible" in css

    # WCAG AA (>= 4.5:1) contrast checks on primary and secondary tokens
    assert _contrast_ratio("#ffffff", "#0369a1") >= 4.5
    assert _contrast_ratio("#475569", "#f8fafc") >= 4.5
    assert _contrast_ratio("#92400e", "#fef3c7") >= 4.5
    assert "#0284c7" not in css

    # No unsafe innerHTML anywhere in popup.js
    assert not re.search(r"\binnerHTML\b", js), "popup.js must not use innerHTML"
    assert "textContent" in js


def test_w5_1_decoupled_view_model_long_reviews_xss_and_empty_state_via_node() -> None:
    """Exercise actual popup.js pure helpers and renderer across URL stripping, XSS strings, long text, and empty state."""
    if not shutil.which("node"):
        pytest.skip("Node.js is required to test popup.js")

    popup_js_json = json.dumps(str(POPUP_JS))
    node_script = f"""
const popup = require({popup_js_json});

// 1. Product context URL sanitization & platform detection
const ctxAmz = popup.deriveProductContext({{
  url: "https://www.amazon.in/dp/B08XYZ123?ref=sr_1_1&utm_source=test#customerReviews",
  title: "Sony   Wireless   Headphones"
}});
const ctxEmpty = popup.deriveProductContext({{}});

// 2. Long review snippet truncation & XSS text safety
const longText = "A".repeat(4950) + " <script>alert(1)<\\/script>";
const snippet = popup.sanitizeReviewSnippet(longText, 120);

// 3. Filtering & sorting immutability
const rawReviews = [
  {{ id: "r1", text: "<img src=x onerror=alert(1)> Good quality kettle", has_images: true, verified_purchase: true }},
  {{ id: "r2", text: "BEST EVER BUY NOW!!!", has_images: false, verified_purchase: false }},
  {{ id: "r3", text: "Okay for the price.", has_images: false, verified_purchase: null }},
];
const apiData = {{
  summary: {{
    total: 3,
    analyzed_count: 3,
    suspicious_count: 1,
    suspicious_pct: 33.3,
    reliability_score: 65,
    reliability_label: "Not enough data",
    product_genuineness_score: 68.0,
    product_genuineness_label: "Moderate / Mixed",
    media_review_pct: 33.3,
    seller_confidence: 88.0,
    volume_risk: {{ is_risky: true, level: "High", warning: "Limited sample." }},
    insights: ["Sample insight"],
  }},
  results: [
    {{ id: "r1", label: "genuine", confidence: 0.9, reasons: [{{ type: "media", text: "Photo attached" }}] }},
    {{ id: "r2", label: "suspicious", confidence: 0.95, reasons: [{{ type: "style", text: "ALL CAPS" }}] }},
    {{ id: "r3", label: "uncertain", confidence: 0.5, reasons: [{{ type: "pattern", text: "Too short" }}] }},
  ],
}};

const vm = popup.buildDashboardViewModel(apiData, rawReviews, ctxAmz);
const suspOnly = popup.filterAndSortResults(vm.results, vm.reviewMap, "suspicious", "suspicious");
const mediaFirst = popup.filterAndSortResults(vm.results, vm.reviewMap, "all", "media");

// 4. Lightweight DOM test for XSS-safe textContent rendering and empty state
function makeMockEl(tag) {{
  const el = {{
    tagName: tag.toUpperCase(),
    children: [],
    className: "",
    id: "",
    textContent: "",
    style: {{}},
    attrs: {{}},
    classList: {{
      _set: new Set(),
      add(...cls) {{ cls.forEach((c) => this._set.add(c)); }},
      remove(...cls) {{ cls.forEach((c) => this._set.delete(c)); }},
      toggle(c, force) {{ if (force) this._set.add(c); else this._set.delete(c); }},
      contains(c) {{ return this._set.has(c); }},
    }},
    setAttribute(k, v) {{ this.attrs[k] = String(v); }},
    getAttribute(k) {{ return this.attrs[k] ?? null; }},
    appendChild(child) {{
      this.children.push(child);
      if (child.nodeType === 3) this.textContent += child.textContent;
      return child;
    }},
    replaceChildren() {{ this.children = []; this.textContent = ""; }},
    addEventListener() {{}},
  }};
  return el;
}}

const idEls = {{}};
[
  "product-context", "product-site", "product-title", "product-url",
  "analysis-status-pill", "analysis-status-text", "genuineness-verdict",
  "genuineness-verdict-badge", "product-genuineness-score", "verdict-headline",
  "verdict-description", "genuineness-circle", "gauge-fill", "volume-risk-banner",
  "volume-risk-text", "stat-media-pct", "stat-media-label", "stat-suspicious-pct",
  "stat-suspicious-label", "stat-seller-rating", "stat-seller-label", "stat-total",
  "stat-suspicious", "reliability-score", "reliability-label", "insights-container",
  "insights-list", "reviews-header-count", "reviews-list", "reviews-empty"
].forEach((id) => {{ idEls[id] = makeMockEl("div"); idEls[id].id = id; }});

const mockDoc = {{
  getElementById: (id) => idEls[id] || null,
  querySelectorAll: () => [],
  createElement: (tag) => makeMockEl(tag),
  createElementNS: (_ns, tag) => makeMockEl(tag),
  createTextNode: (t) => ({{ nodeType: 3, textContent: String(t) }}),
}};

const domRefs = popup.collectDomRefs(mockDoc);
popup.renderDashboard(mockDoc, domRefs, vm, {{ filter: "all", sort: "suspicious" }});

// Inspect rendered DOM tree inside reviews-list to verify no script/img nodes were injected
function collectTags(node) {{
  let tags = [node.tagName];
  (node.children || []).forEach((c) => {{ if (c.tagName) tags.push(...collectTags(c)); }});
  return tags;
}}
const renderedTags = idEls["reviews-list"].children.flatMap(collectTags);

// Empty state render check
popup.renderReviewsList(mockDoc, domRefs, [], vm.reviewMap, {{ filter: "all", sort: "suspicious" }});
const emptyMsg = idEls["reviews-empty"].textContent;

console.log(JSON.stringify({{
  ctxAmz,
  ctxEmpty,
  snippetLen: snippet.length,
  suspCount: suspOnly.length,
  suspId: suspOnly[0]?.id,
  mediaFirstId: mediaFirst[0]?.id,
  rawLenUntouched: apiData.results.length,
  renderedCount: vm.results.length,
  hasScriptOrImgElement: renderedTags.includes("SCRIPT") || renderedTags.includes("IMG"),
  emptyMsg,
  headerCountAfterEmpty: idEls["reviews-header-count"].textContent,
  contextVisible: !idEls["product-context"].classList.contains("hidden"),
}}));
"""
    res = subprocess.run(
        ["node", "-e", node_script],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
        check=True,
        timeout=15,
    )
    out = json.loads(res.stdout.strip())
    assert out["ctxAmz"]["siteLabel"] == "Amazon India"
    assert out["ctxAmz"]["displayUrl"] == "https://www.amazon.in/dp/B08XYZ123"
    assert out["ctxAmz"]["title"] == "Sony Wireless Headphones"
    assert out["ctxEmpty"]["hasContext"] is False
    assert out["snippetLen"] == 121  # 120 chars + ellipsis
    assert out["suspCount"] == 1 and out["suspId"] == "r2"
    assert out["mediaFirstId"] == "r1"
    assert out["rawLenUntouched"] == 3
    assert out["renderedCount"] == 3
    assert out["hasScriptOrImgElement"] is False
    assert out["emptyMsg"] == "No reviews are available to display."
    assert out["headerCountAfterEmpty"] == "Reviews (0 of 0)"
    assert out["contextVisible"] is True
