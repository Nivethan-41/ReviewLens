"""Regression tests for W4.5 supporting metadata, provenance, bounds, and privacy."""

from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient
import pytest

from api.main import app
from ml.config import MODEL_PATH
from ml.predict import ModelService
from ml.reliability import (
    compute_reliability,
    evaluate_seller_metadata,
    normalize_bool_metadata,
    summarize_supporting_metadata,
)


def test_w4_5_true_false_null_and_malformed_review_metadata() -> None:
    """Verify true, false, null, and malformed boolean metadata are distinguished and never penalized."""
    assert normalize_bool_metadata(True) is True
    assert normalize_bool_metadata(False) is False
    assert normalize_bool_metadata(None) is None
    assert normalize_bool_metadata("yes") is None
    assert normalize_bool_metadata(1) is None

    reviews = [
        {"id": "m1", "text": "Solid steel kettle that boils water in three minutes.", "has_images": True, "has_video": False, "verified_purchase": True},
        {"id": "m2", "text": "Good handle grip and easy lid opening for daily use.", "has_images": False, "has_video": False, "verified_purchase": False},
        {"id": "m3", "text": "Cord length works on our kitchen counter nicely.", "has_images": None, "has_video": None, "verified_purchase": None},
        {"id": "m4", "text": "Compact footprint and minimal noise during heating.", "has_images": "invalid", "has_video": 123, "verified_purchase": "true"},
    ]
    meta = summarize_supporting_metadata(reviews, seller_info=None)
    assert meta["media"]["true_count"] == 1
    assert meta["media"]["false_count"] == 1
    assert meta["media"]["unknown_count"] == 2
    assert meta["verified_purchase"]["true_count"] == 1
    assert meta["verified_purchase"]["false_count"] == 1
    assert meta["verified_purchase"]["unknown_count"] == 2
    assert meta["verified_purchase"]["verified_pct_of_known"] == 50.0
    assert "proof of deception" in meta["note"].lower()


def test_w4_5_absence_not_penalized_and_verified_bounded() -> None:
    """Verify false/null metadata get zero penalty and verified/media boosts are strictly bounded."""
    base_reviews = [
        {"id": f"r{i}", "text": f"Review {i}: Solid mouse with smooth scroll wheel.", "has_images": False, "has_video": False, "verified_purchase": False}
        for i in range(6)
    ]
    unknown_reviews = [
        {"id": f"r{i}", "text": f"Review {i}: Solid mouse with smooth scroll wheel.", "has_images": None, "has_video": None, "verified_purchase": None}
        for i in range(6)
    ]
    verified_reviews = [
        {"id": f"r{i}", "text": f"Review {i}: Solid mouse with smooth scroll wheel.", "has_images": False, "has_video": False, "verified_purchase": True}
        for i in range(6)
    ]
    results = [{"id": f"r{i}", "label": "genuine", "confidence": 0.75, "p_deceptive": 0.25} for i in range(6)]

    s_false = compute_reliability(base_reviews, results)
    s_null = compute_reliability(unknown_reviews, results)
    s_verified = compute_reliability(verified_reviews, results)

    # Absence (False) and unknown (None) receive identical neutral treatment
    assert s_false["product_genuineness_score"] == s_null["product_genuineness_score"]
    # Explicit verified_purchase=True provides a bounded weak positive boost
    assert s_verified["product_genuineness_score"] > s_false["product_genuineness_score"]
    assert s_verified["product_genuineness_score"] - s_false["product_genuineness_score"] < 10.0

    # Strongly deceptive review with media + verified remains suspicious in model output
    service = ModelService(MODEL_PATH)
    spam_out = service.analyze([
        {
            "id": "spam1",
            "text": "AMAZING PRODUCT!! BEST PURCHASE EVER!! 100% RECOMMEND BUY NOW WOW WOW WOW!!!",
            "has_images": True,
            "has_video": True,
            "verified_purchase": True,
        }
    ])
    assert spam_out["results"][0]["label"] == "suspicious"


def test_w4_5_seller_metadata_provenance_missing_name_only_and_malformed() -> None:
    """Verify seller trust is never inferred from name alone and malformed values stay unavailable."""
    # Name only -> unavailable
    name_only = evaluate_seller_metadata({"name": "Super Trusted Official Flagship Store"})
    assert name_only["availability"] == "unavailable"
    assert name_only["seller_confidence"] is None
    assert name_only["has_documented_evidence"] is False
    assert name_only["provenance"] == "unavailable_name_only"

    # Missing
    missing = evaluate_seller_metadata(None)
    assert missing["availability"] == "unavailable"
    assert missing["provenance"] == "unavailable_missing"

    # Malformed (including Python bool subclass of int!)
    for bad in [True, False, "five stars", {"rating": "not-a-num"}, {"rating": 7.5}, {"rating": -1}, {"rating": float("nan")}, ["bad"]]:
        res = evaluate_seller_metadata(bad)
        assert res["availability"] == "unavailable", f"Failed for malformed seller_info={bad!r}"
        assert res["seller_confidence"] is None
        assert res["provenance"] == "unavailable_malformed"

    # Valid documented seller rating
    valid = evaluate_seller_metadata({"name": "Example Retail", "rating": 4.2})
    assert valid["availability"] == "available"
    assert valid["seller_confidence"] == 84.0
    assert valid["has_documented_evidence"] is True
    assert valid["provenance"] == "documented_seller_rating"


def test_w4_5_api_and_background_privacy_and_metadata_provenance() -> None:
    """Verify API exposes metadata_summary provenance and background.js strips tracking URL params."""
    with TestClient(app) as client:
        resp = client.post(
            "/analyze",
            json={
                "page_url": "https://www.amazon.in/dp/B07X2T5Y8H",
                "seller_info": {"name": "Retailer Name Only"},
                "reviews": [
                    {
                        "id": "r1",
                        "text": "I bought this electric kettle 2 months ago and it boils water in 3 minutes.",
                        "rating": 5,
                        "verified_purchase": True,
                    },
                    {
                        "id": "r2",
                        "text": "Handle stays cool during normal cooking and cord fits our kitchen counter.",
                        "rating": 4,
                    },
                ],
            },
        )
    assert resp.status_code == 200
    data = resp.json()
    meta = data["summary"]["metadata_summary"]
    assert meta["seller"]["availability"] == "unavailable"
    assert meta["seller"]["provenance"] == "unavailable_name_only"
    assert meta["verified_purchase"]["true_count"] == 1
    assert meta["verified_purchase"]["unknown_count"] == 1
    assert data["summary"]["seller_confidence"] is None

    # Verify background.js strips query/hash from page_url and whitelists fields
    bg_code = (Path(__file__).resolve().parent.parent / "extension" / "background.js").read_text(encoding="utf-8")
    assert "parsed.origin" in bg_code and "parsed.pathname" in bg_code
    assert "sanitizedReviews" in bg_code and "sanitizedSeller" in bg_code
