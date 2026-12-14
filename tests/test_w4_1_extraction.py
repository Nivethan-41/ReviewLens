"""Regression tests for W4.1 site-specific and structured-data-first extraction.

Executes the actual `extension/content.js` functions in Node.js against a
lightweight DOM built from sanitized HTML fixtures in `extension/test/`.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict

from bs4 import BeautifulSoup, NavigableString, Tag
import pytest

from ml.config import PROJECT_ROOT

EXTENSION_DIR = PROJECT_ROOT / "extension"
TEST_FIXTURES_DIR = EXTENSION_DIR / "test"
CONTENT_JS_PATH = EXTENSION_DIR / "content.js"
BACKGROUND_JS_PATH = EXTENSION_DIR / "background.js"


def _serialize_dom_node(node: Any) -> Dict[str, Any] | None:
    """Serialize a BeautifulSoup node into a JSON-serializable DOM tree."""
    if isinstance(node, NavigableString):
        text = str(node)
        if not text:
            return None
        return {"nodeType": 3, "textContent": text}
    if isinstance(node, Tag):
        attrs = {}
        for k, v in node.attrs.items():
            attrs[k] = " ".join(v) if isinstance(v, list) else str(v)
        children = []
        for child in node.children:
            ser = _serialize_dom_node(child)
            if ser is not None:
                children.append(ser)
        return {
            "nodeType": 1,
            "tagName": node.name.upper(),
            "attrs": attrs,
            "children": children,
        }
    return None


def _run_content_js_on_html(html_content: str, extra_js: str = "") -> Dict[str, Any]:
    """Run real `extension/content.js` extractReviews() on parsed HTML via Node."""
    if not shutil.which("node"):
        pytest.skip("Node.js is not installed on this system")

    soup = BeautifulSoup(html_content, "html.parser")
    root_el = soup.find("html") or soup
    dom_json = json.dumps(_serialize_dom_node(root_el))

    node_runner = f"""
const domTree = {dom_json};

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
  // Clean adjacent combinators (e.g. " " before/after ">")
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

  // Handle :not(...)
  const notMatches = [];
  s = s.replace(/:not\\(([^)]+)\\)/g, (_, inner) => {{
    notMatches.push(inner);
    return "";
  }});
  for (const inner of notMatches) {{
    if (matchSimple(el, inner)) return false;
  }}

  // Handle :first-child
  if (s.includes(":first-child")) {{
    s = s.replace(/:first-child/g, "");
    if (!el.parentElement || el.parentElement.children[0] !== el) return false;
  }}

  // Tag
  const tagMatch = s.match(/^[a-zA-Z0-9_-]+/);
  if (tagMatch) {{
    if (el.tagName.toLowerCase() !== tagMatch[0].toLowerCase()) return false;
    s = s.slice(tagMatch[0].length);
  }}

  // IDs, classes, attributes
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
  const elClasses = (el.className || "").split(/\\s+/).filter(Boolean);
  for (const clsTok of clsMatch) {{
    if (!elClasses.includes(clsTok.slice(1))) return false;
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

class DOMNode {{
  constructor(data, parent = null) {{
    this.nodeType = data.nodeType;
    this.parentElement = parent;
    if (this.nodeType === 3) {{
      this._text = data.textContent || "";
      this.childNodes = [];
    }} else {{
      this.tagName = data.tagName || "DIV";
      this.attrs = Object.assign({{}}, data.attrs || {{}});
      this.childNodes = (data.children || []).map((c) => new DOMNode(c, this));
    }}
  }}
  get id() {{ return this.attrs ? (this.attrs.id || "") : ""; }}
  get className() {{ return this.attrs ? (this.attrs.class || "") : ""; }}
  get children() {{ return this.childNodes.filter((c) => c.nodeType === 1); }}
  get textContent() {{
    if (this.nodeType === 3) return this._text;
    return this.childNodes.map((c) => c.textContent).join("");
  }}
  set textContent(v) {{
    this._text = String(v);
    this.childNodes = [];
  }}
  getAttribute(name) {{
    if (!this.attrs) return null;
    return Object.prototype.hasOwnProperty.call(this.attrs, name) ? this.attrs[name] : null;
  }}
  hasAttribute(name) {{
    return Boolean(this.attrs && Object.prototype.hasOwnProperty.call(this.attrs, name));
  }}
  matches(sel) {{
    return this.nodeType === 1 && matchesSelectorList(this, sel);
  }}
  closest(sel) {{
    let curr = this;
    while (curr && curr.nodeType === 1) {{
      if (curr.matches(sel)) return curr;
      curr = curr.parentElement;
    }}
    return null;
  }}
  querySelectorAll(sel) {{
    const out = [];
    const walk = (node) => {{
      for (const ch of node.children) {{
        if (matchesSelectorList(ch, sel)) out.push(ch);
        walk(ch);
      }}
    }};
    walk(this);
    return out;
  }}
  querySelector(sel) {{
    return this.querySelectorAll(sel)[0] || null;
  }}
  cloneNode(deep) {{
    const copy = new DOMNode({{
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
  remove() {{
    if (!this.parentElement) return;
    const idx = this.parentElement.childNodes.indexOf(this);
    if (idx !== -1) this.parentElement.childNodes.splice(idx, 1);
    this.parentElement = null;
  }}
  after(node) {{
    if (!this.parentElement) return;
    const idx = this.parentElement.childNodes.indexOf(this);
    if (idx !== -1) {{
      node.parentElement = this.parentElement;
      this.parentElement.childNodes.splice(idx + 1, 0, node);
    }}
  }}
  appendChild(node) {{
    node.parentElement = this;
    this.childNodes.push(node);
    return node;
  }}
}}

const rootNode = new DOMNode(domTree);
const bodyNode = rootNode.querySelector("body") || rootNode;

global.document = {{
  documentElement: rootNode,
  body: bodyNode,
  querySelector: (s) => rootNode.querySelector(s),
  querySelectorAll: (s) => rootNode.querySelectorAll(s),
  createTextNode: (t) => new DOMNode({{ nodeType: 3, textContent: t }}),
}};
global.window = {{ location: {{ hostname: "" }} }};

const c = require({json.dumps(str(CONTENT_JS_PATH))});
const result = c.extractReviews();
{extra_js}
console.log(JSON.stringify({{ result }}));
"""

    res = subprocess.run(
        ["node", "-"],
        input=node_runner,
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Node runner failed ({res.returncode}): {res.stderr}")
    return json.loads(res.stdout.strip().splitlines()[-1])["result"]


def test_w4_1_structured_data_first_on_sample_reviews() -> None:
    """Verify sample_reviews.html uses schema.org first and normalizes all 12 reviews."""
    html = (TEST_FIXTURES_DIR / "sample_reviews.html").read_text(encoding="utf-8")
    out = _run_content_js_on_html(html)
    reviews = out["reviews"]
    assert len(reviews) == 12
    assert out["seller_info"] is None
    for r in reviews:
        assert isinstance(r["id"], str) and r["id"]
        assert isinstance(r["text"], str) and len(r["text"]) >= 10
        assert 1.0 <= r["rating"] <= 5.0
        assert r["date"] is not None and r["date"].startswith("2026-10-")
        assert r["verified_purchase"] is None


def test_w4_1_amazon_india_fixture_extraction_and_pii_scrubbing() -> None:
    """Verify Amazon India adapter normalizes schema, dedups, hides hidden cards, and scrubs email PII."""
    html = (TEST_FIXTURES_DIR / "fixture_amazon_in.html").read_text(encoding="utf-8")
    out = _run_content_js_on_html(html)

    assert out["seller_info"] == {
        "name": "Example Electronics Retail",
        "rating": 4.6,
        "platform": "amazon",
    }

    reviews = out["reviews"]
    assert len(reviews) == 2  # duplicate and display:none cards excluded

    r1, r2 = reviews[0], reviews[1]
    assert r1["id"] == "amz-fix-1"
    assert r1["rating"] == 5.0
    assert r1["date"] == "2026-11-02"
    assert r1["has_images"] is True
    assert r1["has_video"] is False
    assert r1["verified_purchase"] is True
    assert "support@example.com" not in r1["text"]
    assert "[redacted]" in r1["text"]
    assert "Reviewer One" not in r1["text"]

    assert r2["id"] == "amz-fix-2"
    assert r2["rating"] == 3.0
    assert r2["date"] is None
    assert r2["has_images"] is False
    assert r2["has_video"] is True
    assert r2["verified_purchase"] is False


def test_w4_1_flipkart_fixture_extraction_and_wrapper_exclusion() -> None:
    """Verify Flipkart adapter handles nested cards, missing fields, duplicates, and ignores _1AtVbE wrappers."""
    html = (TEST_FIXTURES_DIR / "fixture_flipkart.html").read_text(encoding="utf-8")
    out = _run_content_js_on_html(html)

    assert out["seller_info"] == {
        "name": "ExampleMart Retail",
        "rating": 4.3,
        "platform": "flipkart",
    }

    reviews = out["reviews"]
    assert len(reviews) == 2  # duplicate excluded; _1AtVbE wrapper excluded

    r1, r2 = reviews[0], reviews[1]
    assert r1["rating"] == 5.0
    assert r1["date"] == "2026-10-25"
    assert r1["has_images"] is True
    assert r1["has_video"] is False
    assert r1["verified_purchase"] is True

    assert r2["rating"] is None
    assert r2["date"] is None
    assert r2["has_images"] is False
    assert r2["has_video"] is True
    assert r2["verified_purchase"] is False


def test_w4_1_meesho_fixture_extraction() -> None:
    """Verify Meesho adapter normalizes reviews, supplier info, missing fields, and duplicates."""
    html = (TEST_FIXTURES_DIR / "fixture_meesho.html").read_text(encoding="utf-8")
    out = _run_content_js_on_html(html)

    assert out["seller_info"] == {
        "name": "Example Apparel House",
        "rating": 4.1,
        "platform": "meesho",
    }

    reviews = out["reviews"]
    assert len(reviews) == 2

    r1, r2 = reviews[0], reviews[1]
    assert r1["id"] == "msh-fix-1"
    assert r1["rating"] == 4.0
    assert r1["date"] == "2026-10-19"
    assert r1["has_images"] is True
    assert r1["has_video"] is False
    assert r1["verified_purchase"] is True

    assert r2["id"] == "msh-fix-2"
    assert r2["rating"] is None
    assert r2["date"] is None
    assert r2["has_images"] is False
    assert r2["has_video"] is False
    assert r2["verified_purchase"] is False


def test_w4_1_sample_indian_ecom_combined_fixture() -> None:
    """Verify existing sample_indian_ecom.html extracts all 7 reviews across Amazon, Flipkart, and Meesho."""
    html = (TEST_FIXTURES_DIR / "sample_indian_ecom.html").read_text(encoding="utf-8")
    out = _run_content_js_on_html(html)
    assert len(out["reviews"]) == 7
    assert out["seller_info"] is not None
    assert out["seller_info"]["name"] == "Appario Retail Private Ltd"


def test_w4_1_missing_fields_and_jsonld_duplicates() -> None:
    """Verify JSON-LD structured-data-first sets null for unknown fields and deduplicates DOM overlap."""
    html = (TEST_FIXTURES_DIR / "fixture_missing_and_duplicates.html").read_text(encoding="utf-8")
    out = _run_content_js_on_html(html)

    assert out["seller_info"] is None
    reviews = out["reviews"]
    assert len(reviews) == 2

    r1, r2 = reviews[0], reviews[1]
    # @id contained URL + email -> replaced with safe deterministic ID
    assert "@" not in r1["id"]
    assert "http" not in r1["id"]
    assert r1["rating"] == 5.0
    assert r1["date"] == "2026-11-01"
    assert r1["has_images"] is None
    assert r1["has_video"] is None
    assert r1["verified_purchase"] is None

    assert r2["rating"] is None
    assert r2["date"] is None
    assert r2["has_images"] is None
    assert r2["has_video"] is None
    assert r2["verified_purchase"] is None


def test_w4_1_unsupported_page_returns_empty() -> None:
    """Verify unsupported non-review page returns empty list and null seller_info."""
    html = (TEST_FIXTURES_DIR / "fixture_unsupported.html").read_text(encoding="utf-8")
    out = _run_content_js_on_html(html)
    assert out == {"reviews": [], "seller_info": None}


def test_w4_1_bounded_observer_catches_lazy_loaded_reviews() -> None:
    """Verify extractReviewsWithObserver observes lazy-loaded reviews and disconnects cleanly."""
    if not shutil.which("node"):
        pytest.skip("Node.js is not installed on this system")

    node_script = f"""
let observerCallbacks = [];
let disconnected = false;
global.MutationObserver = class {{
  constructor(cb) {{ this.cb = cb; observerCallbacks.push(cb); }}
  observe() {{}}
  disconnect() {{ disconnected = true; }}
}};

let cards = [
  {{ id: "r1", text: "Initial visible review with solid battery life." }}
];
global.document = {{
  body: {{}},
  querySelectorAll: (sel) => {{
    if (sel.includes("[data-hook='review']")) {{
      return cards.map((item) => ({{
        nodeType: 1,
        id: item.id,
        tagName: "DIV",
        textContent: item.text,
        hasAttribute: () => false,
        getAttribute: () => null,
        closest: () => null,
        querySelector: (s) => s.includes("review-body") ? ({{
          cloneNode: () => ({{
            querySelectorAll: () => [],
            textContent: item.text
          }})
        }}) : null,
        querySelectorAll: () => [],
      }}));
    }}
    return [];
  }},
  querySelector: (sel) => sel.includes("review") ? {{}} : null,
  createTextNode: (t) => ({{ nodeType: 3, textContent: t }}),
}};
global.window = {{ location: {{ hostname: "www.amazon.in" }} }};

const c = require({json.dumps(str(CONTENT_JS_PATH))});
(async () => {{
  const promise = c.extractReviewsWithObserver({{ maxWaitMs: 300, idleMs: 80, maxMutations: 10 }});
  setTimeout(() => {{
    cards.push({{ id: "r2", text: "Lazy loaded review rendered shortly after scroll." }});
    observerCallbacks.forEach((cb) => cb([{{ type: "childList" }}]));
  }}, 30);
  const res = await promise;
  if (!disconnected || res.reviews.length !== 2) {{
    console.error("Observer test failed", {{ disconnected, count: res.reviews.length }});
    process.exit(1);
  }}
  console.log("OBSERVER_TEST_PASSED");
}})();
"""
    res = subprocess.run(
        ["node", "-e", node_script],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
        check=True,
    )
    assert "OBSERVER_TEST_PASSED" in res.stdout


def test_w4_1_background_js_uses_bounded_observer() -> None:
    """Verify background.js invokes extractReviewsWithObserver with fallback to extractReviews."""
    bg = BACKGROUND_JS_PATH.read_text(encoding="utf-8")
    assert "extractReviewsWithObserver" in bg
    assert "extractReviews" in bg
