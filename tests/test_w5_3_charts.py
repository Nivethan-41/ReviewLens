"""Tests for W5.3: Local native SVG/CSS charts, denominators, accessibility, and edge cases."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from bs4 import BeautifulSoup
from fastapi.testclient import TestClient
import pytest

from api.main import app
from ml.config import PROJECT_ROOT

EXTENSION_DIR = PROJECT_ROOT / "extension"
POPUP_HTML = EXTENSION_DIR / "popup.html"
POPUP_JS = EXTENSION_DIR / "popup.js"


def test_w5_3_chart_markup_accessible_and_no_remote_scripts() -> None:
    """Verify native SVG/CSS chart containers, text equivalents, and zero remote chart libraries."""
    html = POPUP_HTML.read_text(encoding="utf-8")
    soup = BeautifulSoup(html, "html.parser")

    assert soup.select_one("#charts-section") is not None
    svg = soup.select_one('#classification-chart-svg[role="img"]')
    assert svg is not None
    assert svg.select_one("title#cls-chart-title") is not None
    assert svg.select_one("desc#cls-chart-desc") is not None
    assert soup.select_one("#deceptive-share-pill") is not None
    assert soup.select_one("#classification-chart-legend") is not None
    assert soup.select_one("#classification-chart-summary") is not None

    assert soup.select_one("#rating-distribution-chart") is not None
    assert soup.select_one("#rating-missing-row") is not None
    assert soup.select_one("#rating-chart-summary") is not None

    # No remote scripts (e.g. Chart.js CDNs)
    for s in soup.find_all("script"):
        src = s.get("src") or ""
        assert not src.startswith(("http://", "https://", "//"))


def test_w5_3_charts_match_api_fixture_and_edge_cases_via_node() -> None:
    """Verify chart totals against live POST /analyze fixture plus empty, all-uncertain, and missing-rating cases."""
    if not shutil.which("node"):
        pytest.skip("Node.js is required to test popup.js")

    raw_reviews = [
        {
            "id": "c1",
            "text": "Sturdy metal blender jar with quiet motor and smooth daily grinding.",
            "rating": 5,
        },
        {
            "id": "c2",
            "text": "Handle plastic feels a bit thin but heating speed is good.",
            "rating": 4,
        },
        {
            "id": "c3",
            "text": "AMAZING BEST EVER INCREDIBLE 100% PERFECT MUST BUY NOW WOW!!!",
            "rating": 5,
        },
        {
            "id": "c4",
            "text": "Good item.",  # uncertain short text, missing rating
            "rating": None,
        },
        # Duplicate explicit-ID DOM artifact (must be excluded from denominator)
        {
            "id": "c1",
            "text": "Sturdy metal blender jar with quiet motor and smooth daily grinding.",
            "rating": 5,
        },
    ]

    with TestClient(app) as client:
        resp = client.post("/analyze", json={"reviews": raw_reviews})
    assert resp.status_code == 200
    api_payload = resp.json()
    expected_analyzed = api_payload["summary"]["analyzed_count"]
    assert expected_analyzed == 4  # 5 submitted minus 1 duplicate artifact
    expected_susp_pct = api_payload["summary"]["suspicious_pct"]

    popup_js_json = json.dumps(str(POPUP_JS))
    api_json = json.dumps(api_payload)
    raw_json = json.dumps(raw_reviews)

    node_script = f"""
const popup = require({popup_js_json});
const apiData = {api_json};
const rawRevs = {raw_json};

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
    appendChild(child) {{
      this.children.push(child);
      if (child.nodeType === 3) this.textContent += child.textContent;
      return child;
    }},
    replaceChildren() {{ this.children = []; this.textContent = ""; }},
  }};
}}

function makeChartDoc() {{
  const idEls = {{}};
  [
    "charts-section", "deceptive-share-pill", "classification-chart-svg",
    "cls-chart-title", "cls-chart-desc", "cls-bar-empty", "cls-bar-suspicious",
    "cls-bar-uncertain", "cls-bar-genuine", "classification-chart-legend",
    "classification-chart-summary", "rating-chart-badge",
    "rating-distribution-chart", "rating-missing-row", "rating-chart-summary"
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

// 1. Live API fixture chart computation + render
const apiCharts = popup.buildChartData(apiData, rawRevs);
const dApi = makeChartDoc();
popup.renderCharts(dApi.doc, popup.collectDomRefs(dApi.doc), apiCharts);

// 2. Empty batch (zero division safety)
const emptyCharts = popup.buildChartData({{ summary: {{ analyzed_count: 0, total: 0, suspicious_count: 0, suspicious_pct: 0 }}, results: [] }}, []);
const dEmpty = makeChartDoc();
popup.renderCharts(dEmpty.doc, popup.collectDomRefs(dEmpty.doc), emptyCharts);

// 3. All-uncertain batch with missing ratings
const allUncData = {{
  summary: {{ analyzed_count: 5, total: 5, suspicious_count: 0, suspicious_pct: 0.0 }},
  results: Array.from({{ length: 5 }}, (_, i) => ({{ id: `u${{i}}`, label: "uncertain", confidence: 0.5, reasons: [] }})),
}};
const allUncRaw = Array.from({{ length: 5 }}, (_, i) => ({{ id: `u${{i}}`, text: "Okay.", rating: null }}));
const uncCharts = popup.buildChartData(allUncData, allUncRaw);
const dUnc = makeChartDoc();
popup.renderCharts(dUnc.doc, popup.collectDomRefs(dUnc.doc), uncCharts);

console.log(JSON.stringify({{
  apiCharts,
  apiRendered: {{
    pill: dApi.idEls["deceptive-share-pill"].textContent,
    clsSum: dApi.idEls["classification-chart-summary"].textContent,
    missingRow: dApi.idEls["rating-missing-row"].textContent,
    ratingRows: dApi.idEls["rating-distribution-chart"].children.length,
    emptyBarW: dApi.idEls["cls-bar-empty"].getAttribute("width"),
    svgWidthsSum:
      Number(dApi.idEls["cls-bar-suspicious"].getAttribute("width")) +
      Number(dApi.idEls["cls-bar-uncertain"].getAttribute("width")) +
      Number(dApi.idEls["cls-bar-genuine"].getAttribute("width")),
  }},
  emptyCharts,
  emptyRendered: {{
    emptyBarW: dEmpty.idEls["cls-bar-empty"].getAttribute("width"),
    clsSum: dEmpty.idEls["classification-chart-summary"].textContent,
    pill: dEmpty.idEls["deceptive-share-pill"].textContent,
  }},
  uncCharts,
  uncRendered: {{
    uncBarW: dUnc.idEls["cls-bar-uncertain"].getAttribute("width"),
    missingRow: dUnc.idEls["rating-missing-row"].textContent,
    ratingSum: dUnc.idEls["rating-chart-summary"].textContent,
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

    # 1. Verify exact parity with live API fixture totals
    ac = out["apiCharts"]
    assert ac["denominator"] == expected_analyzed == 4
    cls = ac["classification"]
    assert cls["suspiciousCount"] + cls["uncertainCount"] + cls["genuineCount"] == 4
    assert cls["deceptivePct"] == expected_susp_pct
    assert ac["ratings"]["ratedCount"] == 3  # 5, 4, 5 (artifact excluded)
    assert ac["ratings"]["missingRatingsCount"] == 1
    assert ac["ratings"]["missingRatingsPct"] == 25.0
    bars_by_star = {b["star"]: b for b in ac["ratings"]["bars"]}
    assert bars_by_star["5"]["count"] == 2
    assert bars_by_star["4"]["count"] == 1
    assert bars_by_star["3"]["count"] == 0
    assert out["apiRendered"]["ratingRows"] == 5
    assert out["apiRendered"]["emptyBarW"] == "0"
    assert abs(out["apiRendered"]["svgWidthsSum"] - 300.0) < 0.1
    assert "Missing / unrated: 1 of 4 (25%)" in out["apiRendered"]["missingRow"]

    # 2. Verify empty batch handles zero denominator safely
    ec = out["emptyCharts"]
    assert ec["denominator"] == 0
    assert ec["isEmpty"] is True
    assert ec["classification"]["deceptivePct"] == 0
    assert ec["ratings"]["missingRatingsPct"] == 0
    assert out["emptyRendered"]["emptyBarW"] == "300"
    assert out["emptyRendered"]["pill"] == "0% potentially deceptive"
    assert "0 unique analyzed reviews" in out["emptyRendered"]["clsSum"]

    # 3. Verify all-uncertain & all-missing-ratings batch
    uc = out["uncCharts"]
    assert uc["denominator"] == 5
    assert uc["classification"]["uncertainCount"] == 5
    assert uc["classification"]["uncertainPct"] == 100.0
    assert uc["classification"]["deceptivePct"] == 0.0
    assert uc["ratings"]["ratedCount"] == 0
    assert uc["ratings"]["missingRatingsCount"] == 5
    assert uc["ratings"]["missingRatingsPct"] == 100.0
    assert out["uncRendered"]["uncBarW"] == "300.00"
    assert out["uncRendered"]["missingRow"] == "Missing / unrated: 5 of 5 (100%)"
    assert "missing star ratings" in out["uncRendered"]["ratingSum"].lower()
