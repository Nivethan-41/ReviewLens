"""Regression tests for W4.4 explainable batch reliability signals."""

from __future__ import annotations

from fastapi.testclient import TestClient
import pytest

from api.main import app
from ml.reliability import (
    analyze_rating_distribution,
    analyze_repeated_promotional_wording,
    analyze_review_bursts,
    analyze_review_specificity,
)


def test_w4_4_missing_and_sparse_ratings_unavailable() -> None:
    """Verify missing or below-minimum ratings return unavailable rather than negative evidence."""
    missing = [{"id": f"r{i}", "text": "Good durable item."} for i in range(6)]
    sig_missing = analyze_rating_distribution(missing)
    assert sig_missing["signal_name"] == "rating_distribution"
    assert sig_missing["availability"] == "unavailable"
    assert sig_missing["value"] is None

    sparse = [{"id": f"r{i}", "text": "Great.", "rating": 5} for i in range(4)]
    sig_sparse = analyze_rating_distribution(sparse, min_samples=5)
    assert sig_sparse["availability"] == "unavailable"
    assert sig_sparse["value"] is None
    assert sig_sparse["evidence"]["sample_size"] == 4


def test_w4_4_normal_versus_concentrated_rating_distributions() -> None:
    """Verify normal balanced ratings score high while concentrated 5-star or J-shaped score lower."""
    normal_reviews = [
        {"id": "n1", "rating": 5},
        {"id": "n2", "rating": 4},
        {"id": "n3", "rating": 4},
        {"id": "n4", "rating": 3},
        {"id": "n5", "rating": 5},
        {"id": "n6", "rating": 2},
    ]
    normal_sig = analyze_rating_distribution(normal_reviews)
    assert normal_sig["availability"] == "available"
    assert normal_sig["value"] == 1.0
    assert normal_sig["evidence"]["is_concentrated"] is False

    all_five = [{"id": f"f{i}", "rating": 5} for i in range(6)]
    conc_sig = analyze_rating_distribution(all_five)
    assert conc_sig["availability"] == "available"
    assert conc_sig["value"] < normal_sig["value"]
    assert conc_sig["evidence"]["is_concentrated"] is True
    assert "not proof of deception" in conc_sig["evidence"]["note"].lower()

    j_shaped = [
        {"id": "j1", "rating": 5},
        {"id": "j2", "rating": 5},
        {"id": "j3", "rating": 5},
        {"id": "j4", "rating": 5},
        {"id": "j5", "rating": 1},
        {"id": "j6", "rating": 1},
    ]
    j_sig = analyze_rating_distribution(j_shaped)
    assert j_sig["availability"] == "available"
    assert j_sig["value"] < 0.7
    assert j_sig["evidence"]["is_concentrated"] is True


def test_w4_4_sparse_dates_and_timezone_parsing() -> None:
    """Verify sparse/invalid dates are unavailable and mixed timezones normalize consistently to UTC."""
    sparse = [
        {"id": "d1", "date": "2026-10-01"},
        {"id": "d2", "date": "not-a-date"},
        {"id": "d3", "date": None},
        {"id": "d4", "date": "2026-10-05"},
    ]
    sparse_sig = analyze_review_bursts(sparse, min_samples=5)
    assert sparse_sig["signal_name"] == "review_bursts"
    assert sparse_sig["availability"] == "unavailable"
    assert sparse_sig["value"] is None

    # All 5 timestamps represent 2026-10-02 in UTC despite different offsets
    tz_reviews = [
        {"id": "t1", "text": "Works well in daily use.", "date": "2026-10-01T22:00:00-05:00"},
        {"id": "t2", "text": "Battery lasted 12 hours.", "date": "2026-10-02T03:00:00Z"},
        {"id": "t3", "text": "Good cable length overall.", "date": "2026-10-02T08:30:00+05:30"},
        {"id": "t4", "text": "Sturdy metal hinge.", "date": "2026-10-02"},
        {"id": "t5", "text": "Quiet operation on desk.", "date": "2026-10-15"},
    ]
    tz_sig = analyze_review_bursts(tz_reviews)
    assert tz_sig["availability"] == "available"
    assert tz_sig["evidence"]["peak_date"] == "2026-10-02"
    assert tz_sig["evidence"]["max_single_day_count"] == 4


def test_w4_4_legitimate_promotion_attenuates_burst_and_promo_wording() -> None:
    """Verify legitimate sale mentions attenuate burst penalty and aren't flagged as repeated hype."""
    sale_burst = [
        {"id": f"s{i}", "text": f"Picked this up during the Diwali sale with 20% bank discount, item #{i} works nicely.", "date": "2026-10-20"}
        for i in range(6)
    ]
    plain_burst = [
        {"id": f"p{i}", "text": f"Received item #{i} today and tested it briefly at home.", "date": "2026-10-20"}
        for i in range(6)
    ]
    sale_sig = analyze_review_bursts(sale_burst)
    plain_sig = analyze_review_bursts(plain_burst)
    assert sale_sig["evidence"]["legitimate_promotion_context"] is True
    assert sale_sig["value"] > plain_sig["value"]

    promo_sig_sale = analyze_repeated_promotional_wording(sale_burst)
    assert promo_sig_sale["availability"] == "available"
    assert promo_sig_sale["value"] == 1.0
    assert promo_sig_sale["evidence"]["legitimate_promotion_mentions"] == 6

    hype_spam = [
        {"id": "h1", "text": "Best ever purchase! Must buy immediately for everyone!"},
        {"id": "h2", "text": "Best ever quality! Must buy right now without thinking!"},
        {"id": "h3", "text": "Highly recommend this best ever product to all!"},
        {"id": "h4", "text": "Good sturdy handle and easy cleanup."},
    ]
    hype_sig = analyze_repeated_promotional_wording(hype_spam)
    assert hype_sig["availability"] == "available"
    assert hype_sig["value"] < 0.5
    assert "best ever" in hype_sig["evidence"]["repeated_phrases"]
    assert "must buy" in hype_sig["evidence"]["repeated_phrases"]


def test_w4_4_review_specificity_with_product_details() -> None:
    """Verify product-related details boost specificity and short reviews alone aren't proof of deception."""
    detailed = [
        {"id": "d1", "text": "Battery lasted 18 hours, though ear cushions feel warm."},
        {"id": "d2", "text": "700 watt motor blends frozen fruit smoothly in 30 seconds."},
        {"id": "d3", "text": "Stitching and cotton fabric fit size M nicely."},
    ]
    vague = [
        {"id": "v1", "text": "Nice one."},
        {"id": "v2", "text": "Good ok."},
        {"id": "v3", "text": "Very nice."},
    ]
    det_sig = analyze_review_specificity(detailed)
    vag_sig = analyze_review_specificity(vague)

    assert det_sig["availability"] == "available"
    assert vag_sig["availability"] == "available"
    assert det_sig["value"] > vag_sig["value"]
    assert det_sig["evidence"]["product_attribute_rate"] == 1.0
    assert "not proof of deception" in vag_sig["evidence"]["note"].lower()

    # Minimum sample size guard
    small_sig = analyze_review_specificity(detailed[:2], min_samples=3)
    assert small_sig["availability"] == "unavailable"
    assert small_sig["value"] is None


def test_w4_4_api_returns_structured_signals() -> None:
    """Verify POST /analyze surfaces structured W4.4 signals in summary."""
    reviews = [
        {"id": f"api_{i}", "text": f"Used this kettle for {i + 2} weeks; boils 1 liter cleanly.", "rating": 4, "date": f"2026-09-0{i + 1}"}
        for i in range(5)
    ]
    with TestClient(app) as client:
        resp = client.post("/analyze", json={"reviews": reviews})
    assert resp.status_code == 200
    signals = resp.json()["summary"]["signals"]
    assert set(signals.keys()) == {
        "rating_distribution",
        "review_bursts",
        "repeated_promotional_wording",
        "review_specificity",
    }
    for key, sig in signals.items():
        assert sig["signal_name"] == key
        assert sig["availability"] in {"available", "unavailable"}
        assert "evidence" in sig and "value" in sig
