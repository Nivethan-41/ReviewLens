"""Tests for W5.5: Shared classification presentation mapping, contrast, icons, focus, and ARIA labels."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from ml.config import PROJECT_ROOT
from tests.test_w5_1_popup import _contrast_ratio

EXTENSION_DIR = PROJECT_ROOT / "extension"
CONFIG_JS = EXTENSION_DIR / "config.js"
POPUP_JS = EXTENSION_DIR / "popup.js"
POPUP_CSS = EXTENSION_DIR / "popup.css"
CONTENT_JS = EXTENSION_DIR / "content.js"

ACCUSATORY_BANNED_TERMS = (
    "scammer",
    "fraudster",
    "liar",
    "proven fake",
    "definitely fake",
    "paid bot",
)


def test_w5_5_shared_presentation_contrast_and_keyboard_focus() -> None:
    """Verify shared mapping colors meet WCAG AA (>= 4.5:1) and focus styles exist."""
    assert _contrast_ratio("#14532d", "#dcfce7") >= 4.5
    assert _contrast_ratio("#991b1b", "#fee2e2") >= 4.5
    assert _contrast_ratio("#78350f", "#fef3c7") >= 4.5

    css = POPUP_CSS.read_text(encoding="utf-8")
    assert ".badge-suspicious" in css
    assert ".badge-genuine" in css
    assert ".badge-uncertain" in css
    assert ".badge-symbol" in css
    assert ":focus-visible" in css

    content_code = CONTENT_JS.read_text(encoding="utf-8")
    assert ".reviewlens-inline-badge:focus-visible" in content_code
    assert 'badge.setAttribute("tabindex", "0")' in content_code


def test_w5_5_shared_indicators_popup_and_page_badges_via_node() -> None:
    """Verify canonical, legacy, and unknown labels resolve identically across config, popup, and content scripts."""
    if not shutil.which("node"):
        pytest.skip("Node.js is required to test extension JS modules")

    node_script = f"""
const cfg = require({json.dumps(str(CONFIG_JS))});
const popup = require({json.dumps(str(POPUP_JS))});
const content = require({json.dumps(str(CONTENT_JS))});

const testLabels = [
  "genuine",
  "suspicious",
  "uncertain",
  "deceptive",
  "FAKE",
  "genuine-looking",
  "borderline",
  "unknown_legacy_v0",
  "",
  null,
  undefined,
  42,
];

const resolutionParity = testLabels.map((lbl) => {{
  const c = cfg.getClassificationIndicator(lbl);
  const p = popup.resolvePopupClassification(lbl);
  const g = content.resolveSharedClassificationIndicator(lbl);
  return {{
    input: lbl === undefined ? "__UNDEFINED__" : lbl,
    cfgKey: c.key,
    popupKey: p.key,
    contentKey: g.key,
    sameLabel: c.label === p.label && c.label === g.label,
    sameIcon: c.icon === p.icon && c.icon === g.icon,
    label: c.label,
    icon: c.icon,
    ariaLabel: c.ariaLabel,
  }};
}});

// Verify popup badge rendering across genuine, suspicious, uncertain, and unknown legacy labels
function makeEl(tag) {{
  return {{
    tagName: tag.toUpperCase(),
    children: [],
    className: "",
    textContent: "",
    attrs: {{}},
    classList: {{
      _s: new Set(),
      add(...cs) {{ cs.forEach((c) => this._s.add(c)); this.className = Array.from(this._s).join(" "); }},
      remove(...cs) {{ cs.forEach((c) => this._s.delete(c)); }},
      toggle(c, f) {{ if (f) this._s.add(c); else this._s.delete(c); }},
      contains(c) {{ return this._s.has(c); }},
    }},
    setAttribute(k, v) {{ this.attrs[k] = String(v); }},
    getAttribute(k) {{ return this.attrs[k] ?? null; }},
    appendChild(ch) {{
      this.children.push(ch);
      if (ch.nodeType === 3) this.textContent += ch.textContent;
      else if (ch.textContent) this.textContent += ch.textContent;
      return ch;
    }},
    prepend(ch) {{ this.children.unshift(ch); }},
    replaceChildren() {{ this.children = []; this.textContent = ""; }},
    addEventListener() {{}},
    querySelector() {{ return null; }},
  }};
}}

const reviewsListEl = makeEl("div");
const headerCountEl = makeEl("span");
const emptyEl = makeEl("div");
const mockDoc = {{
  createElement: (t) => makeEl(t),
  createElementNS: (_ns, t) => makeEl(t),
  createTextNode: (t) => ({{ nodeType: 3, textContent: String(t) }}),
}};

const results = [
  {{ id: "r1", label: "genuine", confidence: 0.9, reasons: [{{ type: "pattern", text: "Clean details" }}] }},
  {{ id: "r2", label: "suspicious", confidence: 0.92, reasons: [{{ type: "style", text: "Repeated hype" }}] }},
  {{ id: "r3", label: "uncertain", confidence: 0.51, reasons: [{{ type: "pattern", text: "Too short" }}] }},
  {{ id: "r4", label: "legacy_unknown_label", confidence: 0.5, reasons: [] }},
];
const raw = results.map((r) => ({{ id: r.id, text: "Review body text " + r.id }}));
const reviewMap = popup.buildReviewMetadataMap(raw);

popup.renderReviewsList(
  mockDoc,
  {{ reviewsList: reviewsListEl, reviewsHeaderCount: headerCountEl, reviewsEmpty: emptyEl }},
  results,
  reviewMap,
  {{ filter: "all", sort: "suspicious" }}
);

const popupBadges = reviewsListEl.children.map((card) => {{
  const header = card.children[0];
  const badgeGroup = header.children[0];
  const badge = badgeGroup.children[0];
  return {{
    cardClasses: Array.from(card.classList._s),
    badgeClasses: Array.from(badge.classList._s),
    role: badge.getAttribute("role"),
    ariaLabel: badge.getAttribute("aria-label"),
    text: badge.textContent,
    symbol: badge.children[0] ? badge.children[0].textContent : "",
  }};
}});

// Verify in-page highlight handles legacy "deceptive" label via shared mapping
const domCard = makeEl("div");
domCard.attrs.id = "legacy_dec_1";
domCard.attrs["data-hook"] = "review";
const domBody = makeEl("span");
domBody.appendChild(mockDoc.createTextNode("AMAZING PRODUCT BEST EVER WOW!!!"));
domCard.appendChild(domBody);

global.document = {{
  head: makeEl("head"),
  documentElement: makeEl("html"),
  body: domCard,
  getElementById: (id) => (id === "legacy_dec_1" ? domCard : null),
  querySelectorAll: () => [],
  querySelector: () => null,
  createElement: (t) => makeEl(t),
}};
global.window = {{
  location: {{ href: "https://www.amazon.in/dp/B0SHARED" }},
  addEventListener() {{}},
  removeEventListener() {{}},
  getComputedStyle: () => ({{ display: "block", visibility: "visible", opacity: "1" }}),
}};

const hlRes = content.applyReviewHighlights({{
  results: [{{ id: "legacy_dec_1", label: "deceptive", confidence: 0.91, reasons: [{{ type: "style", text: "Hype pattern" }}] }}],
  reviews: [{{ id: "legacy_dec_1", text: "AMAZING PRODUCT BEST EVER WOW!!!" }}],
  url: "https://www.amazon.in/dp/B0SHARED",
  observeMs: 0,
}});
const pageBadge = domCard.children[0];
const pageBadgeInfo = pageBadge
  ? {{
      role: pageBadge.getAttribute("role"),
      tabindex: pageBadge.getAttribute("tabindex"),
      ariaLabel: pageBadge.getAttribute("aria-label"),
      className: pageBadge.className,
      symbol: pageBadge.children[0] ? pageBadge.children[0].textContent : "",
      title: pageBadge.children[1] ? pageBadge.children[1].textContent : "",
    }}
  : null;

console.log(JSON.stringify({{ resolutionParity, popupBadges, hlCount: hlRes.highlightedCount, pageBadgeInfo }}));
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

    for entry in out["resolutionParity"]:
        assert entry["cfgKey"] == entry["popupKey"] == entry["contentKey"]
        assert entry["sameLabel"] is True
        assert entry["sameIcon"] is True
        assert entry["icon"] in {"✓", "⚠", "?"}
        assert len(entry["ariaLabel"]) > 10
        lower_text = f"{entry['label']} {entry['ariaLabel']}".lower()
        for banned in ACCUSATORY_BANNED_TERMS:
            assert banned not in lower_text

    # Expected mappings specifically for legacy & unknown inputs
    by_in = {str(e.get("input")): e for e in out["resolutionParity"]}
    assert by_in["deceptive"]["cfgKey"] == "suspicious"
    assert by_in["FAKE"]["cfgKey"] == "suspicious"
    assert by_in["genuine-looking"]["cfgKey"] == "genuine"
    assert by_in["unknown_legacy_v0"]["cfgKey"] == "uncertain"
    assert by_in["None"]["cfgKey"] == "uncertain"
    assert by_in["__UNDEFINED__"]["cfgKey"] == "uncertain"

    # Rendered popup badges include non-color symbol + text + ARIA label
    assert len(out["popupBadges"]) == 4
    for pb in out["popupBadges"]:
        assert pb["role"] == "status"
        assert pb["symbol"] in {"✓", "⚠", "?"}
        assert pb["ariaLabel"]

    # Rendered page badge for legacy "deceptive" uses shared symbol + probabilistic title + tabindex="0"
    assert out["hlCount"] == 1
    assert out["pageBadgeInfo"]["role"] == "note"
    assert out["pageBadgeInfo"]["tabindex"] == "0"
    assert out["pageBadgeInfo"]["symbol"] == "⚠"
    assert "Potentially deceptive pattern" in out["pageBadgeInfo"]["title"]
    assert "reviewlens-badge-suspicious" in out["pageBadgeInfo"]["className"]
    for banned in ACCUSATORY_BANNED_TERMS:
        assert banned not in out["pageBadgeInfo"]["title"].lower()
        assert banned not in out["pageBadgeInfo"]["ariaLabel"].lower()
