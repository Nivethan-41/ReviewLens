"""Tests for W4.8 explainability and Week 4 extraction-to-API-to-score integration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from api.main import app
from ml.config import MODEL_PATH, SCORING_VERSION
from ml.explain import explain_prediction
from ml.features import build_feature_pipeline
from ml.predict import ModelService
from ml.reliability import compute_reliability
from tests.test_w4_1_extraction import _run_content_js_on_html

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = REPO_ROOT / "extension" / "test"

DEFINITIVE_BANNED_PHRASES = (
    "definitely fake",
    "proven fake",
    "guaranteed fake",
    "100% fake",
    "definitely genuine",
    "proven authentic",
)


def _extract_fixture_via_node(fixture_filename: str) -> dict:
    """Run extension/content.js extraction on a sanitized HTML fixture via Node DOM harness."""
    html = (FIXTURES_DIR / fixture_filename).read_text(encoding="utf-8")
    return _run_content_js_on_html(
        html,
        extra_js="result.available_total = c.extractAvailableTotalReviewCount(document);",
    )


def test_w4_8_review_reason_codes_sources_and_non_definitive_wording() -> None:
    """Verify per-review explanations have stable codes, sources, uncertainty, and non-definitive wording."""
    service = ModelService(MODEL_PATH)
    out = service.analyze([
        {
            "id": "gen1",
            "text": "I bought this stainless steel kettle 3 months ago and it boils 1.5L water in 4 minutes.",
            "has_images": True,
            "verified_purchase": True,
        },
        {
            "id": "spam1",
            "text": "AMAZING BEST EVER INCREDIBLE 100% PERFECT MUST BUY NOW WOW!!!",
        },
        {
            "id": "short1",
            "text": "Good item.",
        },
        {
            "id": "sym1",
            "text": "!!! ??? ---",
        },
    ])

    by_id = {r["id"]: r for r in out["results"]}

    for res in out["results"]:
        assert res["feature_attribution_status"] == "available"
        assert len(res["reasons"]) >= 1
        for rsn in res["reasons"]:
            assert isinstance(rsn["reason_code"], str) and len(rsn["reason_code"]) > 0
            assert rsn["evidence_source"] in {
                "model_attribution",
                "observed_style_heuristic",
                "uncertainty_gate",
                "observed_metadata",
            }
            assert "__" not in rsn["text"]
            lower_text = rsn["text"].lower()
            for banned in DEFINITIVE_BANNED_PHRASES:
                assert banned not in lower_text

    # Uncertainty cases report explicit uncertainty codes
    assert by_id["short1"]["label"] == "uncertain"
    assert any(r["reason_code"] == "UNCERTAIN_SHORT_TEXT" for r in by_id["short1"]["reasons"])
    assert by_id["sym1"]["label"] == "uncertain"
    assert any(r["reason_code"] == "UNCERTAIN_EMPTY_OR_INVALID" for r in by_id["sym1"]["reasons"])


def test_w4_8_unavailable_feature_attribution_explicitly_reported() -> None:
    """Non-linear classifier without surrogate reports unavailable feature attribution clearly."""
    texts = [
        "Decent cotton shirt with neat stitching after three cold washes.",
        "Battery holds charge for around seven hours during video playback.",
        "AMAZING MIRACLE PRODUCT BEST EVER BUY NOW WOW!!!",
        "INCREDIBLE MUST BUY 100% PERFECT DO NOT WAIT!!",
    ]
    labels = np.array([0, 0, 1, 1])

    features = build_feature_pipeline()
    X_trans = features.fit_transform(texts)
    rf = RandomForestClassifier(n_estimators=10, random_state=42)
    rf.fit(X_trans, labels)
    pipe = Pipeline([("features", features), ("classifier", rf)])

    pred = explain_prediction("AMAZING BEST EVER INCREDIBLE WOW!!", pipe)
    assert pred["feature_attribution_status"] == "unavailable"
    assert any(
        r["reason_code"] == "MODEL_ATTRIBUTION_UNAVAILABLE"
        and "unavailable" in r["text"].lower()
        for r in pred["reasons"]
    )
    # Never emits fabricated language TF-IDF attribution reasons
    assert all(r["type"] != "language" for r in pred["reasons"])


def test_w4_8_summary_explanations_against_signals_and_missing_values() -> None:
    """Product summary explanations mirror observed signals and explicitly note missing values."""
    # 1. Batch with missing ratings, missing dates, missing verified/media, and name-only seller
    missing_reviews = [
        {
            "id": f"m{i}",
            "text": f"Solid practical build quality on day {i + 1} with normal daily usage and clean finish.",
        }
        for i in range(6)
    ]
    missing_results = [
        {
            "id": f"m{i}",
            "label": "uncertain" if i == 0 else "genuine",
            "confidence": 0.52 if i == 0 else 0.88,
            "p_deceptive": 0.48 if i == 0 else 0.12,
            "feature_attribution_status": "available",
        }
        for i in range(6)
    ]
    rel_missing = compute_reliability(
        missing_reviews,
        missing_results,
        seller_info={"name": "Genuine Brand Official Store"},
    )
    codes_missing = {e["reason_code"]: e for e in rel_missing["summary_explanations"]}

    assert "SUMMARY_MODEL_CLASSIFICATION" in codes_missing
    assert codes_missing["SUMMARY_MODEL_CLASSIFICATION"]["category"] == "model_prediction"
    assert "SUMMARY_MODEL_UNCERTAINTY" in codes_missing
    assert "SUMMARY_MISSING_RATINGS" in codes_missing
    assert "SUMMARY_MISSING_DATES" in codes_missing
    assert "SUMMARY_MISSING_SELLER_EVIDENCE" in codes_missing
    assert "SUMMARY_MISSING_VERIFIED_STATUS" in codes_missing
    assert "SUMMARY_MISSING_MEDIA_METADATA" in codes_missing
    assert all(
        codes_missing[c]["category"] == "missing_evidence"
        for c in (
            "SUMMARY_MISSING_RATINGS",
            "SUMMARY_MISSING_DATES",
            "SUMMARY_MISSING_SELLER_EVIDENCE",
            "SUMMARY_MISSING_VERIFIED_STATUS",
            "SUMMARY_MISSING_MEDIA_METADATA",
        )
    )

    # 2. Batch with actual duplicates, skew, bursts, and low seller dissonance
    dup_text = "BEST PRODUCT EVER AMAZING INCREDIBLE BUY IMMEDIATELY!"
    risky_reviews = [
        {
            "id": f"r{i}",
            "text": dup_text,
            "rating": 5,
            "date": "2026-10-01",
            "verified_purchase": False,
            "has_images": False,
        }
        for i in range(6)
    ]
    risky_results = [
        {
            "id": f"r{i}",
            "label": "suspicious",
            "confidence": 0.92,
            "p_deceptive": 0.92,
            "feature_attribution_status": "available",
        }
        for i in range(6)
    ]
    rel_risky = compute_reliability(risky_reviews, risky_results, seller_info={"rating": 1.5})
    codes_risky = {e["reason_code"]: e for e in rel_risky["summary_explanations"]}

    assert "SUMMARY_NEAR_DUPLICATES_DETECTED" in codes_risky
    assert codes_risky["SUMMARY_NEAR_DUPLICATES_DETECTED"]["category"] == "observed_signal"
    assert "SUMMARY_RATING_SKEW_OBSERVED" in codes_risky
    assert "SUMMARY_REVIEW_BURSTS_OBSERVED" in codes_risky
    assert "SUMMARY_SELLER_DISSONANCE" in codes_risky
    assert codes_risky["SUMMARY_SELLER_DISSONANCE"]["category"] == "metadata"
    assert "SUMMARY_MISSING_RATINGS" not in codes_risky
    assert "SUMMARY_MISSING_DATES" not in codes_risky


def test_week4_end_to_end_extraction_to_api_to_score_integration() -> None:
    """Run Week 4 E2E integration across fixture extraction -> POST /analyze -> score & explanations."""
    fixtures = [
        ("fixture_amazon_in.html", "https://www.amazon.in/dp/B0TESTAMZN"),
        ("fixture_flipkart.html", "https://www.flipkart.com/test-product/p/itm123"),
        ("fixture_meesho.html", "https://www.meesho.com/test-product/p/abc123"),
        ("fixture_missing_and_duplicates.html", "https://www.amazon.in/dp/B0TESTDUPS"),
    ]

    with TestClient(app) as client:
        for fname, url in fixtures:
            extracted = _extract_fixture_via_node(fname)
            reviews = extracted["reviews"]
            assert len(reviews) >= 1, f"Expected extracted reviews from {fname}"

            payload = {
                "page_url": url,
                "reviews": reviews,
                "seller_info": extracted.get("seller_info"),
                "available_total": extracted.get("available_total"),
            }
            resp = client.post("/analyze", json=payload)
            assert resp.status_code == 200
            data = resp.json()

            # W4.2 + W4.8 review results
            assert len(data["results"]) == len(reviews)
            for res in data["results"]:
                assert res["label"] in {"genuine", "suspicious", "uncertain"}
                assert res["calibration_status"] in {"calibrated", "uncalibrated", "unavailable"}
                assert res["model_version"]
                assert res["feature_attribution_status"] in {"available", "unavailable"}
                assert len(res["reasons"]) >= 1
                for rsn in res["reasons"]:
                    assert rsn["reason_code"]
                    assert rsn["evidence_source"]

            # W4.3–W4.8 summary fields
            summary = data["summary"]
            assert summary["analyzed_count"] == summary["total"]
            assert summary["excluded_count"] >= 0
            assert "warning_code" in summary["volume_risk"]
            assert "signals" in summary
            assert "metadata_summary" in summary
            assert summary["product_score_breakdown"]["scoring_version"] == SCORING_VERSION
            assert summary["product_score_breakdown"]["is_heuristic"] is True
            assert isinstance(summary["summary_explanations"], list)
            assert len(summary["summary_explanations"]) >= 1
            for exp in summary["summary_explanations"]:
                assert exp["reason_code"].startswith("SUMMARY_")
                assert exp["category"] in {
                    "model_prediction",
                    "observed_signal",
                    "missing_evidence",
                    "uncertainty",
                    "metadata",
                    "volume_coverage",
                }
                assert isinstance(exp["text"], str) and len(exp["text"]) > 0
