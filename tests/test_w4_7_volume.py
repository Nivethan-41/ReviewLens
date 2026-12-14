"""Tests for W4.7: Configurable minimum review count, unique usable filtering, and coverage warnings."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app
from ml.config import (
    LOW_REVIEW_MODERATE_THRESHOLD,
    MIN_REVIEWS_FOR_RELIABILITY,
    PRODUCT_SCORE_LOW_SAMPLE_CAP,
    PRODUCT_SCORE_MIN_REVIEWS,
)
from ml.reliability import compute_reliability

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTENT_JS_PATH = REPO_ROOT / "extension" / "content.js"


def _make_reviews(count: int, prefix: str = "rev") -> list[dict]:
    return [
        {
            "id": f"{prefix}_{i}",
            "text": f"Product review number {i}: tested daily for {i + 2} days with solid battery and build.",
            "rating": 4 if i % 2 == 0 else 5,
            "date": f"2026-0{(i % 8) + 1}-12",
        }
        for i in range(count)
    ]


def _make_results(count: int, prefix: str = "rev") -> list[dict]:
    return [
        {
            "id": f"{prefix}_{i}",
            "label": "genuine",
            "confidence": 0.90,
            "p_deceptive": 0.10,
            "reasons": [],
        }
        for i in range(count)
    ]


def test_w4_7_zero_one_and_threshold_boundaries() -> None:
    """Verify 0, 1, score-threshold, reliability-threshold, moderate-threshold, and large batches."""
    # 0 reviews
    res_0 = compute_reliability([], [])
    vr_0 = res_0["volume_risk"]
    assert res_0["analyzed_count"] == 0
    assert res_0["excluded_count"] == 0
    assert res_0["available_total"] is None
    assert vr_0["warning_code"] == "NO_REVIEWS"
    assert vr_0["is_risky"] is True
    assert vr_0["level"] == "High"
    assert vr_0["score_status"] == "suppressed"
    assert res_0["product_genuineness_score"] is None
    assert res_0["product_genuineness_label"] == "Unavailable"
    assert isinstance(vr_0["warning"], str) and len(vr_0["warning"]) > 0

    # 1 review
    res_1 = compute_reliability(_make_reviews(1), _make_results(1))
    vr_1 = res_1["volume_risk"]
    assert res_1["analyzed_count"] == 1
    assert vr_1["warning_code"] == "INSUFFICIENT_REVIEWS"
    assert vr_1["level"] == "High"
    assert vr_1["score_status"] == "suppressed"
    assert res_1["product_genuineness_score"] is None

    # Score threshold boundary: min_score - 1 (2) vs min_score (3)
    below_score = compute_reliability(
        _make_reviews(PRODUCT_SCORE_MIN_REVIEWS - 1),
        _make_results(PRODUCT_SCORE_MIN_REVIEWS - 1),
    )
    assert below_score["volume_risk"]["score_status"] == "suppressed"
    assert below_score["product_genuineness_score"] is None

    at_score = compute_reliability(
        _make_reviews(PRODUCT_SCORE_MIN_REVIEWS),
        _make_results(PRODUCT_SCORE_MIN_REVIEWS),
    )
    assert at_score["volume_risk"]["score_status"] == "qualified"
    assert at_score["product_genuineness_score"] is not None
    assert at_score["product_genuineness_score"] <= PRODUCT_SCORE_LOW_SAMPLE_CAP

    # Reliability threshold boundary: min_reliability - 1 (4) vs min_reliability (5)
    below_rel = compute_reliability(
        _make_reviews(MIN_REVIEWS_FOR_RELIABILITY - 1),
        _make_results(MIN_REVIEWS_FOR_RELIABILITY - 1),
    )
    assert below_rel["volume_risk"]["level"] == "High"
    assert below_rel["volume_risk"]["score_status"] == "qualified"
    assert below_rel["reliability_label"] == "Not enough data"

    at_rel = compute_reliability(
        _make_reviews(MIN_REVIEWS_FOR_RELIABILITY),
        _make_results(MIN_REVIEWS_FOR_RELIABILITY),
    )
    assert at_rel["volume_risk"]["level"] == "Moderate"
    assert at_rel["volume_risk"]["score_status"] == "full"
    assert at_rel["reliability_label"] != "Not enough data"

    # Moderate threshold boundary: moderate - 1 (9) vs moderate (10)
    below_mod = compute_reliability(
        _make_reviews(LOW_REVIEW_MODERATE_THRESHOLD - 1),
        _make_results(LOW_REVIEW_MODERATE_THRESHOLD - 1),
    )
    assert below_mod["volume_risk"]["is_risky"] is True
    assert below_mod["volume_risk"]["level"] == "Moderate"
    assert below_mod["volume_risk"]["warning_code"] == "LOW_SAMPLE_SIZE"

    at_mod = compute_reliability(
        _make_reviews(LOW_REVIEW_MODERATE_THRESHOLD),
        _make_results(LOW_REVIEW_MODERATE_THRESHOLD),
    )
    assert at_mod["volume_risk"]["is_risky"] is False
    assert at_mod["volume_risk"]["level"] == "Low"
    assert at_mod["volume_risk"]["warning_code"] == "SUFFICIENT_SAMPLE"
    assert at_mod["volume_risk"]["warning"] is None

    # Large batch (100 unique usable reviews)
    large = compute_reliability(_make_reviews(100), _make_results(100))
    assert large["analyzed_count"] == 100
    assert large["excluded_count"] == 0
    assert large["volume_risk"]["is_risky"] is False
    assert large["volume_risk"]["level"] == "Low"
    assert large["volume_risk"]["warning_code"] == "SUFFICIENT_SAMPLE"
    assert large["volume_risk"]["score_status"] == "full"


def test_w4_7_excludes_duplicate_artifacts_and_invalid_reviews() -> None:
    """Usable sample thresholds apply after excluding duplicate artifacts and invalid entries."""
    mixed_reviews = [
        {
            "id": "u1",
            "text": "Solid stainless steel body and quiet heating element during morning use.",
            "rating": 5,
        },
        # Duplicate explicit ID extraction artifacts (should be excluded)
        {
            "id": "u1",
            "text": "Solid stainless steel body and quiet heating element during morning use.",
            "rating": 5,
        },
        {
            "id": "u1",
            "text": "Solid stainless steel body and quiet heating element during morning use.",
            "rating": 5,
        },
        # Invalid entries: blank text, symbol-only text, non-dict, explicit is_invalid
        {"id": "bad_blank", "text": "   \n  "},
        {"id": "bad_sym", "text": "!!! ??? --- 12345"},
        {"id": "bad_flag", "text": "Corrupted scrape placeholder", "is_invalid": True},
        "not-a-dict-record",
    ]
    mixed_results = [
        {"id": "u1", "label": "genuine", "confidence": 0.90, "p_deceptive": 0.10}
        for _ in mixed_reviews
    ]

    out = compute_reliability(mixed_reviews, mixed_results)  # type: ignore[arg-type]
    vr = out["volume_risk"]
    assert out["analyzed_count"] == 1
    assert out["excluded_count"] == 6
    assert vr["raw_count"] == 7
    assert vr["excluded_artifact_count"] == 2
    assert vr["excluded_invalid_count"] == 4
    assert vr["warning_code"] == "INSUFFICIENT_REVIEWS"
    assert "excluding 6 duplicate or invalid" in vr["warning"].lower()
    assert out["product_genuineness_score"] is None
    assert out["product_genuineness_label"] == "Unavailable"

    # All invalid/duplicates -> 0 usable
    all_bad = compute_reliability(mixed_reviews[3:], mixed_results[3:])  # type: ignore[arg-type]
    assert all_bad["analyzed_count"] == 0
    assert all_bad["excluded_count"] == 4
    assert all_bad["volume_risk"]["warning_code"] == "NO_USABLE_REVIEWS"
    assert all_bad["product_genuineness_score"] is None


def test_w4_7_distinguishes_partial_extraction_from_low_total() -> None:
    """Partial page extraction is flagged distinctly from products with genuinely few reviews."""
    # Case 1: Only 2 usable reviews extracted when page advertises 120 reviews -> partial extraction
    partial_low = compute_reliability(
        _make_reviews(2),
        _make_results(2),
        available_total=120,
    )
    vr_partial_low = partial_low["volume_risk"]
    assert vr_partial_low["is_partial_extraction"] is True
    assert vr_partial_low["warning_code"] == "PARTIAL_EXTRACTION_LOW_SAMPLE"
    assert vr_partial_low["available_total"] == 120
    assert vr_partial_low["coverage_ratio"] == round(2 / 120, 4)
    assert "partial extraction" in vr_partial_low["warning"].lower()
    assert "120" in vr_partial_low["warning"]
    assert partial_low["product_genuineness_score"] is None

    # Case 2: 7 usable reviews out of 250 advertised -> partial extraction qualification
    partial_mod = compute_reliability(
        _make_reviews(7),
        _make_results(7),
        available_total=250,
    )
    vr_partial_mod = partial_mod["volume_risk"]
    assert vr_partial_mod["is_partial_extraction"] is True
    assert vr_partial_mod["warning_code"] == "PARTIAL_EXTRACTION"
    assert vr_partial_mod["level"] == "Moderate"
    assert vr_partial_mod["score_status"] == "qualified"
    assert partial_mod["product_genuineness_score"] is not None
    assert any(
        "partial_extraction_qualification" in cap
        for cap in partial_mod["product_score_breakdown"]["caps_applied"]
    )

    # Case 3: Product genuinely only has 2 reviews total -> NOT partial extraction
    true_low = compute_reliability(
        _make_reviews(2),
        _make_results(2),
        available_total=2,
    )
    vr_true_low = true_low["volume_risk"]
    assert vr_true_low["is_partial_extraction"] is False
    assert vr_true_low["warning_code"] == "INSUFFICIENT_REVIEWS"
    assert "partial extraction" not in vr_true_low["warning"].lower()


def test_w4_7_api_returns_warning_counts_and_suppresses_insufficient_score() -> None:
    """POST /analyze surfaces analyzed_count, excluded_count, available_total, and warning_code."""
    with TestClient(app) as client:
        resp = client.post(
            "/analyze",
            json={
                "page_url": "https://www.amazon.in/dp/B09TEST123",
                "available_total": 85,
                "reviews": [
                    {
                        "id": "r1",
                        "text": "Good audio clarity and earcups feel soft during two hour calls.",
                        "rating": 5,
                    },
                    # Duplicate explicit ID (DOM artifact)
                    {
                        "id": "r1",
                        "text": "Good audio clarity and earcups feel soft during two hour calls.",
                        "rating": 5,
                    },
                    # Non-textual symbol-only entry (invalid for usable count)
                    {
                        "id": "sym_only",
                        "text": "!!! ??? ...",
                    },
                ],
            },
        )
    assert resp.status_code == 200
    data = resp.json()
    summary = data["summary"]
    vr = summary["volume_risk"]

    # Order-preserved raw results count still 3, while unique usable count is 1
    assert len(data["results"]) == 3
    assert summary["total"] == 1
    assert summary["analyzed_count"] == 1
    assert summary["excluded_count"] == 2
    assert summary["available_total"] == 85
    assert vr["analyzed_count"] == 1
    assert vr["excluded_count"] == 2
    assert vr["available_total"] == 85
    assert vr["is_partial_extraction"] is True
    assert vr["warning_code"] == "PARTIAL_EXTRACTION_LOW_SAMPLE"
    assert "partial extraction" in vr["warning"].lower()
    assert summary["product_genuineness_score"] is None
    assert summary["product_genuineness_label"] == "Unavailable"


def test_w4_7_content_js_available_total_extractor() -> None:
    """Verify content.js extractAvailableTotalReviewCount safely parses DOM totals when present."""
    node_bin = shutil.which("node")
    assert node_bin is not None, "Node.js is required to verify content.js DOM helpers"

    script = f"""
const contentMod = require({json.dumps(str(CONTENT_JS_PATH))});

function makeDoc(htmlSnippet, ldJsonObj) {{
  const fakeEl = (txt, attrs={{}}) => ({{
    textContent: txt,
    getAttribute: (k) => attrs[k] ?? null,
  }});
  return {{
    querySelectorAll: (sel) => {{
      if (sel.includes('ld+json') && ldJsonObj) {{
        return [{{ textContent: JSON.stringify(ldJsonObj) }}];
      }}
      return [];
    }},
    querySelector: (sel) => {{
      if (sel === '._2_R_DZ' && htmlSnippet) return fakeEl(htmlSnippet);
      return null;
    }},
  }};
}}

const fromFlipkart = contentMod.extractAvailableTotalReviewCount(makeDoc("1,234 Ratings & 150 Reviews", null));
const fromJsonLd = contentMod.extractAvailableTotalReviewCount(makeDoc(null, {{ "@type": "Product", aggregateRating: {{ reviewCount: "420" }} }}));
const unknownDoc = contentMod.extractAvailableTotalReviewCount(makeDoc(null, null));

console.log(JSON.stringify({{ fromFlipkart, fromJsonLd, unknownDoc }}));
"""
    proc = subprocess.run(
        [node_bin, "-e", script],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    parsed = json.loads(proc.stdout.strip())
    assert parsed["fromFlipkart"] == 150
    assert parsed["fromJsonLd"] == 420
    assert parsed["unknownDoc"] is None
