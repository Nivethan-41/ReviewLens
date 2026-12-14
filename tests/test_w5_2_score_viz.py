"""Tests for W5.2: Accessible score visualization, label bands, unavailable/partial/stale states."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from bs4 import BeautifulSoup
import pytest

from ml.config import PROJECT_ROOT

EXTENSION_DIR = PROJECT_ROOT / "extension"
POPUP_HTML = EXTENSION_DIR / "popup.html"
POPUP_JS = EXTENSION_DIR / "popup.js"
CONFIG_JS = EXTENSION_DIR / "config.js"


def test_w5_2_aria_progressbar_disclaimer_and_configurable_bands() -> None:
    """Verify ARIA progressbar, heuristic disclaimer, coverage chips, breakdown DOM, and config bands."""
    html = POPUP_HTML.read_text(encoding="utf-8")
    soup = BeautifulSoup(html, "html.parser")

    pb = soup.select_one('#score-progressbar[role="progressbar"]')
    assert pb is not None
    assert pb.get("aria-valuemin") == "0"
    assert pb.get("aria-valuemax") == "100"
    assert pb.get("aria-label")

    disclaimer = soup.select_one("#score-heuristic-note")
    assert disclaimer is not None
    assert "not a probability of product authenticity" in disclaimer.get_text().lower()

    assert soup.select_one("#score-coverage-row") is not None
    assert soup.select_one("#coverage-analyzed") is not None
    assert soup.select_one("#coverage-signal") is not None
    assert soup.select_one("#coverage-version") is not None
    assert soup.select_one("#score-breakdown-section") is not None
    assert soup.select_one("#score-components-list") is not None
    assert soup.select_one("#stale-cache-banner") is not None

    cfg_text = CONFIG_JS.read_text(encoding="utf-8")
    assert "SCORE_LABEL_BANDS" in cfg_text
    assert "CACHE_TTL_MS" in cfg_text


def test_w5_2_score_boundaries_null_partial_and_stale_via_node() -> None:
    """Exercise popup.js score bands, null/unavailable, partial coverage, and stale cache states in Node."""
    if not shutil.which("node"):
        pytest.skip("Node.js is required to test popup.js")

    popup_js_json = json.dumps(str(POPUP_JS))
    config_js_json = json.dumps(str(CONFIG_JS))

    node_script = f"""
const cfg = require({config_js_json});
const popup = require({popup_js_json});

// 1. Score boundary checks
const b100 = popup.resolveScoreBand(100);
const b70 = popup.resolveScoreBand(70);
const b69 = popup.resolveScoreBand(69);
const b40 = popup.resolveScoreBand(40);
const b39 = popup.resolveScoreBand(39);
const b0 = popup.resolveScoreBand(0);
const bNull = popup.resolveScoreBand(null, "Unavailable");

// 2. Stale result checks
const now = 1_700_000_000_000;
const fresh = popup.isCachedResultStale({{ url: "https://amazon.in/dp/1", cachedAt: now - 5000 }}, "https://amazon.in/dp/1", now, cfg.CACHE_TTL_MS);
const expired = popup.isCachedResultStale({{ url: "https://amazon.in/dp/1", cachedAt: now - cfg.CACHE_TTL_MS - 1 }}, "https://amazon.in/dp/1", now, cfg.CACHE_TTL_MS);
const mismatch = popup.isCachedResultStale({{ url: "https://amazon.in/dp/OTHER", cachedAt: now - 1000 }}, "https://amazon.in/dp/1", now, cfg.CACHE_TTL_MS);
const legacyNoTs = popup.isCachedResultStale({{ url: "https://amazon.in/dp/1" }}, "https://amazon.in/dp/1", now, cfg.CACHE_TTL_MS);

function makeMockEl(tag) {{
  return {{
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
    removeAttribute(k) {{ delete this.attrs[k]; }},
    appendChild(child) {{
      this.children.push(child);
      if (child.nodeType === 3) this.textContent += child.textContent;
      return child;
    }},
    replaceChildren() {{ this.children = []; this.textContent = ""; }},
    addEventListener() {{}},
  }};
}}

function makeDoc() {{
  const idEls = {{}};
  [
    "product-context", "product-site", "product-title", "product-url",
    "analysis-status-pill", "analysis-status-text", "stale-cache-banner", "stale-cache-text",
    "genuineness-verdict", "genuineness-verdict-badge", "product-genuineness-score", "score-unit",
    "score-progressbar", "score-heuristic-note", "coverage-analyzed", "coverage-signal",
    "coverage-version", "score-breakdown-section", "score-components-list",
    "verdict-headline", "verdict-description", "genuineness-circle", "gauge-fill",
    "volume-risk-banner", "volume-risk-text", "stat-media-pct", "stat-media-label",
    "stat-suspicious-pct", "stat-suspicious-label", "stat-seller-rating", "stat-seller-label",
    "stat-total", "stat-suspicious", "reliability-score", "reliability-label",
    "insights-container", "insights-list", "reviews-header-count", "reviews-list", "reviews-empty"
  ].forEach((id) => {{ idEls[id] = makeMockEl("div"); idEls[id].id = id; }});
  return {{
    idEls,
    doc: {{
      getElementById: (id) => idEls[id] || null,
      querySelectorAll: () => [],
      createElement: (tag) => makeMockEl(tag),
      createElementNS: (_ns, tag) => makeMockEl(tag),
      createTextNode: (t) => ({{ nodeType: 3, textContent: String(t) }}),
    }},
  }};
}}

// 3. Render NULL / Unavailable score state (must NOT show 0%)
const ctx = popup.deriveProductContext({{ url: "https://www.amazon.in/dp/B0TINY", title: "Tiny Item" }});
const unavailPayload = {{
  summary: {{
    total: 1,
    analyzed_count: 1,
    excluded_count: 2,
    available_total: 1,
    suspicious_count: 0,
    suspicious_pct: 0.0,
    reliability_score: 0,
    reliability_label: "Not enough data",
    product_genuineness_score: null,
    product_genuineness_label: "Unavailable",
    media_review_pct: 0.0,
    seller_confidence: null,
    volume_risk: {{ is_risky: true, level: "High", warning: "Too few unique usable reviews." }},
    product_score_breakdown: {{
      score: null,
      label: "Unavailable",
      availability: "unavailable",
      unavailable_reason: "Inadequate evidence: 1 unique reviews provided; minimum 3 required.",
      scoring_version: "1.0.0-provisional",
      disclaimer: "Heuristic composite score summarizing observed review and metadata signals; not a probability of product authenticity.",
      coverage: {{ factor_coverage_pct: 70.0 }},
      components: {{
        model_authenticity: {{ availability: "available", raw_value: 0.9, weight_effective: 0.78 }},
        rating_distribution: {{ availability: "unavailable", raw_value: null, weight_effective: 0.0 }},
      }},
    }},
    insights: ["Insufficient review count."],
  }},
  results: [{{ id: "r1", label: "genuine", confidence: 0.9, reasons: [{{ type: "pattern", text: "Clean phrasing" }}] }}],
}};
const dNull = makeDoc();
const vmNull = popup.buildDashboardViewModel(unavailPayload, [{{ id: "r1", text: "Works okay for the room." }}], ctx);
popup.renderDashboard(dNull.doc, popup.collectDomRefs(dNull.doc), vmNull);

// 4. Render partial-coverage + stale-cache dashboard state
const partialPayload = {{
  summary: {{
    total: 4,
    analyzed_count: 4,
    excluded_count: 1,
    available_total: 40,
    suspicious_count: 1,
    suspicious_pct: 25.0,
    reliability_score: 62,
    reliability_label: "Not enough data",
    product_genuineness_score: 64.5,
    product_genuineness_label: "Moderate / Mixed",
    media_review_pct: 25.0,
    seller_confidence: 80.0,
    volume_risk: {{ is_risky: true, level: "High", warning: "Partial extraction: 4 of 40 advertised." }},
    product_score_breakdown: {{
      score: 64.5,
      label: "Moderate / Mixed",
      availability: "available",
      scoring_version: "1.0.0-provisional",
      disclaimer: "Heuristic composite score summarizing observed review and metadata signals; not a probability of product authenticity.",
      coverage: {{ factor_coverage_pct: 82.0 }},
      components: {{
        model_authenticity: {{ availability: "available", raw_value: 0.75, weight_effective: 0.67 }},
        near_duplicate_independence: {{ availability: "available", raw_value: 0.80, weight_effective: 0.18 }},
        review_specificity: {{ availability: "available", raw_value: 0.50, weight_effective: 0.15 }},
        rating_distribution: {{ availability: "unavailable", raw_value: null, weight_effective: 0.0 }},
        review_bursts: {{ availability: "unavailable", raw_value: null, weight_effective: 0.0 }},
      }},
    }},
    insights: ["Partial extraction note."],
  }},
  results: [],
}};
const dPartial = makeDoc();
const vmPartial = popup.buildDashboardViewModel(partialPayload, [], ctx, {{ isStale: true }});
popup.renderDashboard(dPartial.doc, popup.collectDomRefs(dPartial.doc), vmPartial);

console.log(JSON.stringify({{
  bands: {{
    b100: [b100.label, b100.theme],
    b70: [b70.label, b70.theme],
    b69: [b69.label, b69.theme],
    b40: [b40.label, b40.theme],
    b39: [b39.label, b39.theme],
    b0: [b0.label, b0.theme],
    bNull: [bNull.label, bNull.theme],
  }},
  staleChecks: {{ fresh, expired, mismatch, legacyNoTs }},
  nullDom: {{
    scoreText: dNull.idEls["product-genuineness-score"].textContent,
    unitHidden: dNull.idEls["score-unit"].className.includes("hidden"),
    verdictText: dNull.idEls["genuineness-verdict"].textContent,
    verdictClass: dNull.idEls["genuineness-verdict"].className,
    pbNow: dNull.idEls["score-progressbar"].getAttribute("aria-valuenow"),
    pbText: dNull.idEls["score-progressbar"].getAttribute("aria-valuetext"),
    circleClass: dNull.idEls["genuineness-circle"].className,
    analyzedText: dNull.idEls["coverage-analyzed"].textContent,
    descText: dNull.idEls["verdict-description"].textContent,
  }},
  partialDom: {{
    scoreText: dPartial.idEls["product-genuineness-score"].textContent,
    pbNow: dPartial.idEls["score-progressbar"].getAttribute("aria-valuenow"),
    staleVisible: !dPartial.idEls["stale-cache-banner"].classList.contains("hidden"),
    statusPill: dPartial.idEls["analysis-status-pill"].textContent,
    analyzedText: dPartial.idEls["coverage-analyzed"].textContent,
    signalText: dPartial.idEls["coverage-signal"].textContent,
    versionText: dPartial.idEls["coverage-version"].textContent,
    componentCount: dPartial.idEls["score-components-list"].children.length,
    disclaimer: dPartial.idEls["score-heuristic-note"].textContent,
  }},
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

    # Verify exact boundary bands
    assert out["bands"]["b100"] == ["Likely Genuine", "likely"]
    assert out["bands"]["b70"] == ["Likely Genuine", "likely"]
    assert out["bands"]["b69"] == ["Moderate / Mixed", "moderate"]
    assert out["bands"]["b40"] == ["Moderate / Mixed", "moderate"]
    assert out["bands"]["b39"] == ["Potentially Deceptive / Risky", "risky"]
    assert out["bands"]["b0"] == ["Potentially Deceptive / Risky", "risky"]
    assert out["bands"]["bNull"] == ["Unavailable", "unavailable"]

    # Verify stale cache detection
    assert out["staleChecks"]["fresh"] is False
    assert out["staleChecks"]["expired"] is True
    assert out["staleChecks"]["mismatch"] is True
    assert out["staleChecks"]["legacyNoTs"] is True

    # Verify null score never falls back to 0 and clears aria-valuenow
    null_dom = out["nullDom"]
    assert null_dom["scoreText"] == "N/A"
    assert null_dom["unitHidden"] is True
    assert null_dom["verdictText"] == "Unavailable"
    assert "verdict-unavailable" in null_dom["verdictClass"]
    assert null_dom["pbNow"] is None
    assert "unavailable" in null_dom["pbText"].lower()
    assert "stroke-muted" in null_dom["circleClass"]
    assert "1 usable (2 excluded) of 1" in null_dom["analyzedText"]
    assert "minimum 3 required" in null_dom["descText"].lower()

    # Verify partial data + stale cache banner + breakdown components
    partial_dom = out["partialDom"]
    assert partial_dom["scoreText"] == "65"
    assert partial_dom["pbNow"] == "65"
    assert partial_dom["staleVisible"] is True
    assert partial_dom["statusPill"] == "Cached"
    assert "4 usable (1 excluded) of 40" in partial_dom["analyzedText"]
    assert partial_dom["signalText"] == "Signal Coverage: 82%"
    assert partial_dom["versionText"] == "Scoring v1.0.0-provisional"
    assert partial_dom["componentCount"] == 5
    assert "not a probability" in partial_dom["disclaimer"].lower()
