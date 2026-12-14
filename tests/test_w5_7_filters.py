"""Tests for W5.7: Combinable AND filter groups, unknown preservation, reset, empty state, and rerender."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from bs4 import BeautifulSoup

from ml.config import PROJECT_ROOT

POPUP_HTML = PROJECT_ROOT / "extension" / "popup.html"
POPUP_CSS = PROJECT_ROOT / "extension" / "popup.css"
POPUP_JS = PROJECT_ROOT / "extension" / "popup.js"


def test_w5_7_advanced_filter_markup_and_css() -> None:
    """Verify combinable filter selects, labels, reset buttons, and responsive CSS rules."""
    html = POPUP_HTML.read_text(encoding="utf-8")
    css = POPUP_CSS.read_text(encoding="utf-8")
    soup = BeautifulSoup(html, "html.parser")

    # Quick preset chips retained for backward compatibility
    chips = soup.select('.filter-chips[role="group"] .chip')
    assert [c.get("data-filter") for c in chips] == ["all", "media", "suspicious", "genuine"]

    # Combinable AND filter controls with explicit labels
    cls_sel = soup.select_one("select#filter-classification")
    ver_sel = soup.select_one("select#filter-verified")
    med_sel = soup.select_one("select#filter-media")
    assert cls_sel is not None and ver_sel is not None and med_sel is not None

    assert soup.select_one('label[for="filter-classification"]') is not None
    assert soup.select_one('label[for="filter-verified"]') is not None
    assert soup.select_one('label[for="filter-media"]') is not None

    assert [o.get("value") for o in cls_sel.select("option")] == ["all", "suspicious", "genuine", "uncertain"]
    assert [o.get("value") for o in ver_sel.select("option")] == ["all", "verified", "unverified", "unknown"]
    assert [o.get("value") for o in med_sel.select("option")] == ["all", "with_media", "no_media", "unknown"]

    assert soup.select_one("#active-filters-summary") is not None
    assert soup.select_one("#reset-filters-btn") is not None
    assert soup.select_one("#reviews-empty-actions #empty-reset-filters-btn") is not None

    # CSS styles and WCAG AA token check
    assert ".advanced-filters-grid" in css
    assert ".btn-reset-filters" in css
    assert ".btn-empty-reset" in css
    assert "#0284c7" not in css


def test_w5_7_combinable_and_filters_reset_unknowns_and_rerender_via_node() -> None:
    """Exercise AND filter combinations, false vs unknown distinction, immutability, empty state, reset, and rerender."""
    if not shutil.which("node"):
        pytest.skip("Node.js is required to test popup.js")

    node_script = f"""
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const configCode = fs.readFileSync({json.dumps(str(PROJECT_ROOT / "extension" / "config.js"))}, "utf8");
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
  "state-idle", "state-loading", "state-error", "state-results",
  "analysis-status-pill", "product-context", "product-site", "product-title", "product-url",
  "analysis-status-text", "analyze-btn", "retry-btn", "highlight-toggle-btn",
  "highlight-reset-btn", "highlight-status-text", "reanalyze-btn", "loading-text",
  "error-title", "error-message", "error-help", "volume-risk-banner", "volume-risk-text",
  "stale-cache-banner", "stale-cache-text", "genuineness-verdict", "genuineness-verdict-badge",
  "genuineness-circle", "product-genuineness-score", "score-unit", "score-progressbar",
  "score-heuristic-note", "coverage-analyzed", "coverage-signal", "coverage-version",
  "score-breakdown-section", "score-components-list", "verdict-headline", "verdict-description",
  "stat-media-pct", "stat-media-label", "stat-suspicious-pct", "stat-suspicious-label",
  "stat-seller-rating", "stat-seller-label", "reliability-score", "reliability-label",
  "gauge-fill", "stat-total", "stat-suspicious", "insights-container", "insights-list",
  "charts-section", "deceptive-share-pill", "classification-chart-svg", "cls-chart-title",
  "cls-chart-desc", "cls-bar-empty", "cls-bar-suspicious", "cls-bar-uncertain", "cls-bar-genuine",
  "classification-chart-legend", "classification-chart-summary", "rating-chart-badge",
  "rating-distribution-chart", "rating-missing-row", "rating-chart-summary",
  "reviews-header-count", "reviews-list", "reviews-empty", "reviews-empty-actions",
  "empty-reset-filters-btn", "filter-classification", "filter-verified", "filter-media",
  "active-filters-summary", "reset-filters-btn", "sort-toggle-btn", "sort-toggle-text",
  "footer-version"
];

const byId = {{}};
ids.forEach((id) => {{
  const tag = id.startsWith("filter-") ? "select" : id.endsWith("-btn") ? "button" : "div";
  byId[id] = makeEl(tag, id);
}});

const chipDefs = ["all", "media", "suspicious", "genuine"];
const chipEls = chipDefs.map((f, idx) => {{
  const c = makeEl("button");
  c.className = idx === 0 ? "chip active" : "chip";
  c.setAttribute("data-filter", f);
  c.setAttribute("aria-pressed", idx === 0 ? "true" : "false");
  return c;
}});

const doc = {{
  getElementById: (id) => byId[id] || null,
  querySelectorAll: (sel) => (sel === ".filter-chips .chip" ? chipEls : []),
  createElement: (tag) => makeEl(tag),
  createElementNS: (_ns, tag) => makeEl(tag),
  createTextNode: (t) => ({{ nodeType: 3, textContent: String(t) }}),
  addEventListener: () => {{}},
}};

const sandbox = {{
  console,
  document: doc,
  window: {{}},
  module: {{ exports: {{}} }},
  exports: {{}},
  chrome: undefined,
}};
sandbox.globalThis = sandbox;
vm.createContext(sandbox);
vm.runInContext(configCode, sandbox);
vm.runInContext(popupCode, sandbox);

const popup = sandbox.ReviewLensPopup;
const controller = popup.initReviewLensPopup(doc);

// Dataset with all classifications + distinct true/false/null metadata
const rawReviews1 = [
  {{ id: "r_susp_ver_photo", text: "Suspicious verified with photo.", verified_purchase: true, has_images: true, has_video: false, rating: 5 }},
  {{ id: "r_susp_unver_nomedia", text: "Suspicious unverified no media.", verified_purchase: false, has_images: false, has_video: false, rating: 5 }},
  {{ id: "r_gen_ver_nomedia", text: "Genuine verified no media.", verified_purchase: true, has_images: false, has_video: false, rating: 4 }},
  {{ id: "r_unc_unk_unk", text: "Uncertain with unknown metadata.", verified_purchase: null, has_images: null, has_video: null, rating: 3 }},
  {{ id: "r_gen_unk_video", text: "Genuine unknown verification with video.", verified_purchase: null, has_images: false, has_video: true, rating: 5 }},
];

const results1 = Object.freeze([
  Object.freeze({{ id: "r_susp_ver_photo", label: "suspicious", confidence: 0.92, reasons: [{{ type: "pattern", text: "Flag A" }}] }}),
  Object.freeze({{ id: "r_susp_unver_nomedia", label: "deceptive", confidence: 0.88, reasons: [{{ type: "pattern", text: "Flag B" }}] }}),
  Object.freeze({{ id: "r_gen_ver_nomedia", label: "genuine", confidence: 0.90, reasons: [] }}),
  Object.freeze({{ id: "r_unc_unk_unk", label: "uncertain", confidence: 0.50, reasons: [] }}),
  Object.freeze({{ id: "r_gen_unk_video", label: "genuine", confidence: 0.85, reasons: [] }}),
]);

const data1 = {{
  summary: {{
    total: 5,
    analyzed_count: 5,
    suspicious_count: 2,
    suspicious_pct: 40.0,
    reliability_score: 62,
    reliability_label: "Mixed Signals",
    product_genuineness_score: 60.0,
    product_genuineness_label: "Mixed",
    insights: ["Sample insight"],
  }},
  results: results1,
}};

// Snapshot order before filtering to confirm source results are not mutated
const beforeIds = results1.map((r) => r.id);
const reviewMap1 = popup.buildReviewMetadataMap(rawReviews1);

// 1. Unknown metadata kept strictly distinct from false
const verFalse = popup.filterAndSortResults(results1, reviewMap1, {{ verified: "unverified" }}, "suspicious").map((r) => r.id);
const verUnknown = popup.filterAndSortResults(results1, reviewMap1, {{ verified: "unknown" }}, "suspicious").map((r) => r.id);
const medFalse = popup.filterAndSortResults(results1, reviewMap1, {{ media: "no_media" }}, "suspicious").map((r) => r.id);
const medUnknown = popup.filterAndSortResults(results1, reviewMap1, {{ media: "unknown" }}, "suspicious").map((r) => r.id);
const uncOnly = popup.filterAndSortResults(results1, reviewMap1, {{ classification: "uncertain" }}, "suspicious").map((r) => r.id);

const afterIds = results1.map((r) => r.id);

// 2. Render full dataset via controller
controller.setStateData(data1, rawReviews1, {{ url: "https://www.amazon.in/dp/B001" }});
const initialHeader = byId["reviews-header-count"].textContent;
const initialResetDisabled = byId["reset-filters-btn"].disabled;

// 3. Click quick chip 'suspicious', then combine with verified='verified' via select change (AND logic)
chipEls[2].click();
const afterSuspChipIds = byId["reviews-list"].children.map((c) => c.getAttribute("data-review-id"));
const afterSuspChipSelectVal = byId["filter-classification"].value;

byId["filter-verified"].value = "verified";
byId["filter-verified"].dispatchEvent("change");
const combinedIds = byId["reviews-list"].children.map((c) => c.getAttribute("data-review-id"));
const combinedHeader = byId["reviews-header-count"].textContent;
const combinedSummary = byId["active-filters-summary"].textContent;
const anyChipActiveDuringCombo = chipEls.some((c) => c.getAttribute("aria-pressed") === "true");
const comboResetDisabled = byId["reset-filters-btn"].disabled;

// 4. Select a no-match combination: genuine + unverified + with_media
byId["filter-classification"].value = "genuine";
byId["filter-classification"].dispatchEvent("change");
byId["filter-verified"].value = "unverified";
byId["filter-verified"].dispatchEvent("change");
byId["filter-media"].value = "with_media";
byId["filter-media"].dispatchEvent("change");

const emptyMatchHeader = byId["reviews-header-count"].textContent;
const emptyMatchMsg = byId["reviews-empty"].textContent;
const emptyMsgVisible = !byId["reviews-empty"].classList.contains("hidden");
const emptyResetVisible = !byId["reviews-empty-actions"].classList.contains("hidden");

// 5. Click empty-state reset button -> restores all 5 reviews and resets controls
byId["empty-reset-filters-btn"].click();
const afterEmptyResetCount = byId["reviews-list"].children.length;
const afterEmptyResetHeader = byId["reviews-header-count"].textContent;
const afterEmptyResetDisabled = byId["reset-filters-btn"].disabled;
const allChipPressedAfterReset = chipEls[0].getAttribute("aria-pressed");
const emptyActionsHiddenAfterReset = byId["reviews-empty-actions"].classList.contains("hidden");

// 6. Apply filter (classification=uncertain), then trigger rerender with NEW analysis
byId["filter-classification"].value = "uncertain";
byId["filter-classification"].dispatchEvent("change");
const beforeNewAnalysisIds = byId["reviews-list"].children.map((c) => c.getAttribute("data-review-id"));

const rawReviews2 = [
  {{ id: "new_1", text: "New verified review.", verified_purchase: true, has_images: false, has_video: false, rating: 5 }},
  {{ id: "new_2", text: "New uncertain one.", verified_purchase: false, has_images: false, has_video: false, rating: 3 }},
  {{ id: "new_3", text: "New uncertain two.", verified_purchase: null, has_images: true, has_video: false, rating: 3 }},
];
const data2 = {{
  summary: {{
    total: 3,
    analyzed_count: 3,
    suspicious_count: 0,
    suspicious_pct: 0.0,
    reliability_score: 74,
    reliability_label: "Moderate",
    product_genuineness_score: 72.0,
    product_genuineness_label: "Mostly Genuine",
    insights: ["New insight"],
  }},
  results: [
    {{ id: "new_1", label: "genuine", confidence: 0.9, reasons: [] }},
    {{ id: "new_2", label: "uncertain", confidence: 0.55, reasons: [] }},
    {{ id: "new_3", label: "uncertain", confidence: 0.52, reasons: [] }},
  ],
}};

controller.setStateData(data2, rawReviews2, {{ url: "https://www.amazon.in/dp/B002" }});
const afterNewAnalysisIds = byId["reviews-list"].children.map((c) => c.getAttribute("data-review-id"));
const afterNewAnalysisHeader = byId["reviews-header-count"].textContent;

// Reset on new analysis shows all 3 new reviews
byId["reset-filters-btn"].click();
const afterNewResetIds = byId["reviews-list"].children.map((c) => c.getAttribute("data-review-id"));
const afterNewResetHeader = byId["reviews-header-count"].textContent;

console.log(JSON.stringify({{
  nonMutated: JSON.stringify(beforeIds) === JSON.stringify(afterIds),
  verFalse,
  verUnknown,
  medFalse,
  medUnknown,
  uncOnly,
  initialHeader,
  initialResetDisabled,
  afterSuspChipIds,
  afterSuspChipSelectVal,
  combinedIds,
  combinedHeader,
  combinedSummary,
  anyChipActiveDuringCombo,
  comboResetDisabled,
  emptyMatchHeader,
  emptyMatchMsg,
  emptyMsgVisible,
  emptyResetVisible,
  afterEmptyResetCount,
  afterEmptyResetHeader,
  afterEmptyResetDisabled,
  allChipPressedAfterReset,
  emptyActionsHiddenAfterReset,
  beforeNewAnalysisIds,
  afterNewAnalysisIds,
  afterNewAnalysisHeader,
  afterNewResetIds,
  afterNewResetHeader,
}}));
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

    # Non-mutation & false vs unknown separation
    assert out["nonMutated"] is True
    assert out["verFalse"] == ["r_susp_unver_nomedia"]
    assert set(out["verUnknown"]) == {"r_unc_unk_unk", "r_gen_unk_video"}
    assert set(out["medFalse"]) == {"r_susp_unver_nomedia", "r_gen_ver_nomedia"}
    assert out["medUnknown"] == ["r_unc_unk_unk"]
    assert out["uncOnly"] == ["r_unc_unk_unk"]

    # Initial state
    assert out["initialHeader"] == "Reviews (5 of 5)"
    assert out["initialResetDisabled"] is True

    # Quick chip + combinable AND select
    assert set(out["afterSuspChipIds"]) == {"r_susp_ver_photo", "r_susp_unver_nomedia"}
    assert out["afterSuspChipSelectVal"] == "suspicious"
    assert out["combinedIds"] == ["r_susp_ver_photo"]
    assert out["combinedHeader"] == "Reviews (1 of 5)"
    assert "Potentially Deceptive AND Verified Purchase" in out["combinedSummary"]
    assert out["anyChipActiveDuringCombo"] is False
    assert out["comboResetDisabled"] is False

    # Empty filter state with helpful message + reset action
    assert out["emptyMatchHeader"] == "Reviews (0 of 5)"
    assert "Genuine-looking + Unverified + With Photo/Video" in out["emptyMatchMsg"]
    assert "5 analyzed reviews" in out["emptyMatchMsg"]
    assert out["emptyMsgVisible"] is True
    assert out["emptyResetVisible"] is True

    # Reset restores all items & defaults
    assert out["afterEmptyResetCount"] == 5
    assert out["afterEmptyResetHeader"] == "Reviews (5 of 5)"
    assert out["afterEmptyResetDisabled"] is True
    assert out["allChipPressedAfterReset"] == "true"
    assert out["emptyActionsHiddenAfterReset"] is True

    # Rerender after new analysis applies active filter cleanly to new data, then reset restores new items
    assert out["beforeNewAnalysisIds"] == ["r_unc_unk_unk"]
    assert set(out["afterNewAnalysisIds"]) == {"new_2", "new_3"}
    assert out["afterNewAnalysisHeader"] == "Reviews (2 of 3)"
    assert set(out["afterNewResetIds"]) == {"new_1", "new_2", "new_3"}
    assert out["afterNewResetHeader"] == "Reviews (3 of 3)"
