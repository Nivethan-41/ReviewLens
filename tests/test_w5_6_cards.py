"""Tests for W5.6: Review cards, tri-state metadata, PII scrubbing, XSS safety, expandable text, and ID matching."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from ml.config import PROJECT_ROOT

POPUP_JS = PROJECT_ROOT / "extension" / "popup.js"


def test_w5_6_review_cards_metadata_xss_expand_pii_and_id_matching_via_node() -> None:
    """Exercise popup.js review card rendering across false/unknown metadata, XSS, PII, long text, and ID matching."""
    if not shutil.which("node"):
        pytest.skip("Node.js is required to test popup.js")

    node_script = f"""
const popup = require({json.dumps(str(POPUP_JS))});

function makeEl(tag) {{
  const classSet = new Set();
  const el = {{
    tagName: tag.toUpperCase(),
    id: "",
    children: [],
    get className() {{ return Array.from(classSet).join(" "); }},
    set className(val) {{
      classSet.clear();
      String(val || "").split(/\\s+/).filter(Boolean).forEach((c) => classSet.add(c));
    }},
    textContent: "",
    attrs: {{}},
    listeners: {{}},
    classList: {{
      add(...cs) {{ cs.forEach((c) => classSet.add(c)); }},
      remove(...cs) {{ cs.forEach((c) => classSet.delete(c)); }},
      toggle(c, f) {{ if (f) classSet.add(c); else classSet.delete(c); }},
      contains(c) {{ return classSet.has(c); }},
    }},
    setAttribute(k, v) {{ this.attrs[k] = String(v); }},
    getAttribute(k) {{ return this.attrs[k] ?? null; }},
    appendChild(ch) {{
      this.children.push(ch);
      if (ch.nodeType === 3) this.textContent += ch.textContent;
      else if (ch.textContent) this.textContent += ch.textContent;
      return ch;
    }},
    replaceChildren() {{ this.children = []; this.textContent = ""; }},
    addEventListener(ev, fn) {{ (this.listeners[ev] = this.listeners[ev] || []).push(fn); }},
    click() {{ (this.listeners.click || []).forEach((fn) => fn()); }},
  }};
  return el;
}}

const reviewsListEl = makeEl("div");
const headerCountEl = makeEl("span");
const emptyEl = makeEl("div");
const mockDoc = {{
  createElement: (t) => makeEl(t),
  createElementNS: (_ns, t) => makeEl(t),
  createTextNode: (t) => ({{ nodeType: 3, textContent: String(t) }}),
}};

const longBody =
  "Detailed review after two months of daily kitchen use: " +
  "the stainless steel inner lining resists staining, lid hinge remains firm, " +
  "and auto shut-off triggers cleanly at boiling point without leaking steam around the handle.";

// Out-of-order raw reviews + PII fields that must NEVER be displayed
const rawReviews = [
  {{
    id: "api_gen_1",
    text: "<b>Sturdy</b> item <script>alert(1)<\\/script> contact me at john.doe@example.com or +91 9876543210.",
    author: "John Secret Doe",
    email: "john.doe@example.com",
    has_images: true,
    has_video: false,
    verified_purchase: true,
  }},
  {{
    id: "api_susp_2",
    text: longBody,
    has_images: false,
    has_video: false,
    verified_purchase: false,
  }},
  {{
    id: "api_unc_3",
    text: "Okay item.",
    has_images: null,
    has_video: null,
    verified_purchase: null,
  }},
];

const results = [
  {{
    id: "api_unc_3",
    label: "uncertain",
    confidence: null,
    calibration_status: "unavailable",
    reasons: [{{ type: "pattern", text: "Model calibration unavailable" }}],
  }},
  {{
    id: "api_gen_1",
    label: "genuine",
    confidence: 0.91,
    calibration_status: "calibrated",
    reasons: [{{ type: "media", text: "Customer photo attached" }}],
  }},
  {{
    id: "api_susp_2",
    label: "suspicious",
    confidence: 0.87,
    calibration_status: "calibrated",
    reasons: [{{ type: "pattern", text: "Promotional tone detected" }}],
  }},
];

const reviewMap = popup.buildReviewMetadataMap(rawReviews);
popup.renderReviewsList(
  mockDoc,
  {{ reviewsList: reviewsListEl, reviewsHeaderCount: headerCountEl, reviewsEmpty: emptyEl }},
  results,
  reviewMap,
  {{ filter: "all", sort: "suspicious" }}
);

function findNodes(root, pred, out = []) {{
  if (pred(root)) out.push(root);
  (root.children || []).forEach((c) => findNodes(c, pred, out));
  return out;
}}

const cards = reviewsListEl.children;
const byCardId = {{}};
cards.forEach((c) => {{ byCardId[c.getAttribute("data-review-id")] = c; }});

// Test expandable long text + Why? toggle on api_susp_2
const suspCard = byCardId["api_susp_2"];
const suspSnippet = findNodes(suspCard, (n) => n.classList && n.classList.contains("review-snippet"))[0];
const expandBtn = findNodes(suspCard, (n) => n.classList && n.classList.contains("text-expand-toggle"))[0];
const whyBtn = findNodes(suspCard, (n) => n.classList && n.classList.contains("why-toggle"))[0];
const reasonsBox = findNodes(suspCard, (n) => n.classList && n.classList.contains("reasons-box"))[0];

const collapsedSnippetLen = suspSnippet.textContent.length;
const collapsedAria = expandBtn.getAttribute("aria-expanded");
expandBtn.click();
const expandedSnippetText = suspSnippet.textContent;
const expandedAria = expandBtn.getAttribute("aria-expanded");
const expandedBtnText = expandBtn.textContent;
expandBtn.click();
const recollapsedLen = suspSnippet.textContent.length;

whyBtn.click();
const reasonsOpen = !reasonsBox.classList.contains("hidden");
const whyAria = whyBtn.getAttribute("aria-expanded");

// Check badges & confidence on all 3 categories
const extractCardSummary = (card) => ({{
  id: card.getAttribute("data-review-id"),
  badgeTexts: findNodes(card, (n) => n.classList && n.classList.contains("badge")).map((b) => b.textContent.trim()),
  badgeClasses: findNodes(card, (n) => n.classList && n.classList.contains("badge")).map((b) => b.className),
  confidence: findNodes(card, (n) => n.classList && n.classList.contains("confidence-val"))[0].textContent,
  snippetText: findNodes(card, (n) => n.classList && n.classList.contains("review-snippet"))[0].textContent,
  allText: JSON.stringify(card),
  injectedDangerousTags: findNodes(card, (n) => n.tagName === "SCRIPT" || n.tagName === "IMG" || n.tagName === "B").length,
}});

console.log(JSON.stringify({{
  renderedIds: cards.map((c) => c.getAttribute("data-review-id")),
  gen: extractCardSummary(byCardId["api_gen_1"]),
  susp: extractCardSummary(byCardId["api_susp_2"]),
  unc: extractCardSummary(byCardId["api_unc_3"]),
  longToggle: {{
    collapsedSnippetLen,
    collapsedAria,
    expandedFullMatches: expandedSnippetText === longBody,
    expandedAria,
    expandedBtnText,
    recollapsedLen,
    reasonsOpen,
    whyAria,
  }},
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

    # Suspicious-first sorting puts api_susp_2 first, then api_gen_1, then api_unc_3
    assert set(out["renderedIds"]) == {"api_gen_1", "api_susp_2", "api_unc_3"}

    # 1. Verified true + photo true + XSS + PII scrubbed
    gen = out["gen"]
    assert gen["id"] == "api_gen_1"
    assert gen["confidence"] == "91% confidence"
    assert gen["injectedDangerousTags"] == 0
    assert "john.doe@example.com" not in gen["snippetText"]
    assert "9876543210" not in gen["snippetText"]
    assert "John Secret Doe" not in gen["allText"]
    assert "[redacted]" in gen["snippetText"]
    assert any("Photo" in t for t in gen["badgeTexts"])
    assert any("Verified Purchase" in t for t in gen["badgeTexts"])

    # 2. Explicit false metadata clearly labeled Unverified & No photo/video
    susp = out["susp"]
    assert susp["id"] == "api_susp_2"
    assert susp["confidence"] == "87% confidence"
    assert any("No photo/video" in t for t in susp["badgeTexts"])
    assert any("Unverified purchase" in t for t in susp["badgeTexts"])
    assert any("badge-meta-false" in cls for cls in susp["badgeClasses"])

    # 3. Unknown metadata (null) distinctly labeled Media unknown & Verification unknown; unavailable confidence avoids 0%
    unc = out["unc"]
    assert unc["id"] == "api_unc_3"
    assert unc["confidence"] == "Confidence unavailable"
    assert any("Media unknown" in t for t in unc["badgeTexts"])
    assert any("Verification unknown" in t for t in unc["badgeTexts"])
    assert any("badge-meta-unknown" in cls for cls in unc["badgeClasses"])

    # 4. Long text expandable toggle + accessible Why? reasons
    lt = out["longToggle"]
    assert lt["collapsedSnippetLen"] == 121
    assert lt["collapsedAria"] == "false"
    assert lt["expandedFullMatches"] is True
    assert lt["expandedAria"] == "true"
    assert "Show less" in lt["expandedBtnText"]
    assert lt["recollapsedLen"] == 121
    assert lt["reasonsOpen"] is True
    assert lt["whyAria"] == "true"
