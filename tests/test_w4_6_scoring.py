"""Tests for W4.6: Multi-factor deterministic product genuineness scoring."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.main import app
from ml.config import (
    MIN_REVIEWS_FOR_RELIABILITY,
    PRODUCT_SCORE_LOW_SAMPLE_CAP,
    PRODUCT_SCORE_MIN_REVIEWS,
    PRODUCT_SCORE_WEIGHTS,
    SCORING_VERSION,
)
from ml.scoring import (
    compute_product_genuineness_score,
    evaluate_weight_sensitivity,
)


def _avail(name: str, value: float, sample_size: int = 8) -> dict:
    return {
        "signal_name": name,
        "value": value,
        "evidence": {"sample_size": sample_size, "insights": []},
        "availability": "available",
    }


def _unavail(name: str, reason: str = "Insufficient data.") -> dict:
    return {
        "signal_name": name,
        "value": None,
        "evidence": {"sample_size": 0, "reason": reason, "insights": []},
        "availability": "unavailable",
    }


def test_bounds_and_provisional_metadata():
    """Score stays strictly within [0.0, 100.0] and exposes heuristic framing."""
    low = compute_product_genuineness_score(
        model_authenticity_score=-0.5,
        sample_size=10,
        near_duplicate_score=-0.2,
        specificity_signal=_avail("review_specificity", 0.0, 10),
        rating_distribution_signal=_avail("rating_distribution", 0.0, 10),
        review_bursts_signal=_avail("review_bursts", 0.0, 10),
    )
    assert low["score"] == 0.0
    assert 0.0 <= low["score"] <= 100.0
    assert low["label"] == "Potentially Deceptive / Risky"

    high = compute_product_genuineness_score(
        model_authenticity_score=1.4,
        sample_size=10,
        near_duplicate_score=1.2,
        specificity_signal=_avail("review_specificity", 1.0, 10),
        rating_distribution_signal=_avail("rating_distribution", 1.0, 10),
        review_bursts_signal=_avail("review_bursts", 1.0, 10),
        rating_coverage_pct=100.0,
        date_coverage_pct=100.0,
    )
    assert high["score"] == 100.0
    assert high["label"] == "Likely Genuine"
    assert high["availability"] == "available"
    assert high["scoring_version"] == SCORING_VERSION
    assert high["is_heuristic"] is True
    assert "not a probability" in high["disclaimer"].lower()
    assert high["aggregation"]["weights_status"] == "provisional_unvalidated"
    assert high["coverage"]["factor_coverage_pct"] == 100.0
    assert high["coverage"]["rating_coverage_pct"] == 100.0
    assert high["coverage"]["date_coverage_pct"] == 100.0
    assert "repeated_promotional_wording" in high["excluded_for_double_counting"]
    assert "verified_and_media_metadata" in high["excluded_for_double_counting"]
    assert "seller_confidence" in high["excluded_for_double_counting"]


def test_unavailable_when_evidence_inadequate():
    """Samples below minimum threshold or missing model predictions yield Unavailable."""
    for n in range(PRODUCT_SCORE_MIN_REVIEWS):
        res = compute_product_genuineness_score(
            model_authenticity_score=0.9 if n > 0 else None,
            sample_size=n,
            near_duplicate_score=1.0 if n > 0 else None,
        )
        assert res["score"] is None
        assert res["label"] == "Unavailable"
        assert res["availability"] == "unavailable"
        assert res["unavailable_reason"] is not None
        assert res["sample_size"] == n

    no_model = compute_product_genuineness_score(
        model_authenticity_score=None,
        sample_size=8,
        near_duplicate_score=1.0,
    )
    assert no_model["score"] is None
    assert no_model["label"] == "Unavailable"
    assert no_model["availability"] == "unavailable"


def test_low_sample_cap_applied():
    """Samples in [min_reviews, MIN_REVIEWS_FOR_RELIABILITY) are capped conservatively."""
    for n in range(PRODUCT_SCORE_MIN_REVIEWS, MIN_REVIEWS_FOR_RELIABILITY):
        res = compute_product_genuineness_score(
            model_authenticity_score=1.0,
            sample_size=n,
            near_duplicate_score=1.0,
            specificity_signal=_avail("review_specificity", 1.0, n),
        )
        assert res["score"] == PRODUCT_SCORE_LOW_SAMPLE_CAP
        assert res["aggregation"]["raw_score_before_caps"] == 100.0
        assert len(res["caps_applied"]) == 1

    uncapped = compute_product_genuineness_score(
        model_authenticity_score=1.0,
        sample_size=MIN_REVIEWS_FOR_RELIABILITY,
        near_duplicate_score=1.0,
        specificity_signal=_avail("review_specificity", 1.0, MIN_REVIEWS_FOR_RELIABILITY),
    )
    assert uncapped["score"] == 100.0
    assert uncapped["caps_applied"] == []


def test_monotonicity_across_all_components():
    """Improving any positive factor strictly increases or preserves composite score."""
    base_kwargs = dict(
        model_authenticity_score=0.60,
        sample_size=10,
        near_duplicate_score=0.60,
        specificity_signal=_avail("review_specificity", 0.50, 10),
        rating_distribution_signal=_avail("rating_distribution", 0.50, 10),
        review_bursts_signal=_avail("review_bursts", 0.50, 10),
    )
    base = compute_product_genuineness_score(**base_kwargs)["score"]

    s_model = compute_product_genuineness_score(
        **{**base_kwargs, "model_authenticity_score": 0.90}
    )["score"]
    s_dup = compute_product_genuineness_score(
        **{**base_kwargs, "near_duplicate_score": 0.95}
    )["score"]
    s_spec = compute_product_genuineness_score(
        **{**base_kwargs, "specificity_signal": _avail("review_specificity", 0.95, 10)}
    )["score"]
    s_rat = compute_product_genuineness_score(
        **{**base_kwargs, "rating_distribution_signal": _avail("rating_distribution", 0.95, 10)}
    )["score"]
    s_burst = compute_product_genuineness_score(
        **{**base_kwargs, "review_bursts_signal": _avail("review_bursts", 0.95, 10)}
    )["score"]

    assert s_model > base
    assert s_dup > base
    assert s_spec > base
    assert s_rat > base
    assert s_burst > base


def test_missing_optional_signals_renormalized_not_penalized():
    """Unavailable optional signals are excluded via weight renormalization, not zeroed."""
    res = compute_product_genuineness_score(
        model_authenticity_score=0.90,
        sample_size=8,
        near_duplicate_score=0.90,
        specificity_signal=_avail("review_specificity", 0.90, 8),
        rating_distribution_signal=_unavail("rating_distribution", "Missing ratings"),
        review_bursts_signal=_unavail("review_bursts", "Missing dates"),
    )
    assert res["availability"] == "available"
    assert res["score"] == 90.0
    assert res["components"]["rating_distribution"]["availability"] == "unavailable"
    assert res["components"]["rating_distribution"]["weight_effective"] == 0.0
    assert res["components"]["review_bursts"]["availability"] == "unavailable"
    assert res["components"]["review_bursts"]["weight_effective"] == 0.0

    expected_cov = round(
        (
            PRODUCT_SCORE_WEIGHTS["model_authenticity"]
            + PRODUCT_SCORE_WEIGHTS["near_duplicate_independence"]
            + PRODUCT_SCORE_WEIGHTS["review_specificity"]
        )
        * 100.0,
        1,
    )
    assert res["coverage"]["factor_coverage_pct"] == expected_cov
    eff_sum = sum(c["weight_effective"] for c in res["components"].values())
    assert abs(eff_sum - 1.0) < 1e-3


def test_repeatability_and_weight_validation():
    """Repeated evaluations are deterministic; invalid weights fail loudly."""
    kwargs = dict(
        model_authenticity_score=0.73,
        sample_size=7,
        near_duplicate_score=0.85,
        specificity_signal=_avail("review_specificity", 0.64, 7),
        rating_distribution_signal=_avail("rating_distribution", 0.80, 7),
        review_bursts_signal=_unavail("review_bursts"),
    )
    first = compute_product_genuineness_score(**kwargs)
    second = compute_product_genuineness_score(**kwargs)
    assert first == second

    try:
        compute_product_genuineness_score(
            model_authenticity_score=0.8,
            sample_size=5,
            weights={"model_authenticity": -0.1},
        )
        assert False, "Expected ValueError for negative weight"
    except ValueError:
        pass

    try:
        compute_product_genuineness_score(
            model_authenticity_score=0.8,
            sample_size=5,
            weights={"model_authenticity": 0.0},
        )
        assert False, "Expected ValueError for zero total weight"
    except ValueError:
        pass


def test_provisional_weight_sensitivity():
    """Weight sensitivity check yields bounded variations over plausible perturbations."""
    sens = evaluate_weight_sensitivity(
        model_authenticity_score=0.75,
        sample_size=10,
        near_duplicate_score=0.80,
        specificity_signal=_avail("review_specificity", 0.60, 10),
        rating_distribution_signal=_avail("rating_distribution", 0.70, 10),
        review_bursts_signal=_avail("review_bursts", 0.90, 10),
        delta=0.08,
    )
    assert sens["baseline_score"] is not None
    assert 0.0 <= sens["min_score"] <= sens["baseline_score"] <= sens["max_score"] <= 100.0
    assert sens["spread"] > 0.0
    assert len(sens["scenarios"]) == len(PRODUCT_SCORE_WEIGHTS) * 2


def test_analyze_endpoint_exposes_additive_scoring_breakdown():
    """POST /analyze exposes product_score_breakdown and returns Unavailable on tiny batches."""
    client = TestClient(app)

    small_resp = client.post(
        "/analyze",
        json={
            "reviews": [
                {"id": "s1", "text": "Good sound quality and sturdy hinge after two weeks.", "rating": 5},
                {"id": "s2", "text": "Battery backup easily lasts around 6 hours per charge.", "rating": 4},
            ]
        },
    )
    assert small_resp.status_code == 200
    small_summary = small_resp.json()["summary"]
    assert small_summary["product_genuineness_score"] is None
    assert small_summary["product_genuineness_label"] == "Unavailable"
    assert small_summary["product_score_breakdown"]["availability"] == "unavailable"
    assert small_summary["product_score_breakdown"]["sample_size"] == 2
    assert small_summary["product_score_breakdown"]["scoring_version"] == SCORING_VERSION

    full_resp = client.post(
        "/analyze",
        json={
            "reviews": [
                {"id": "f1", "text": "Solid stainless steel kettle boils 1.5L water in four minutes.", "rating": 5, "date": "2025-01-03", "verified_purchase": True},
                {"id": "f2", "text": "Lid latch feels slightly loose after one month of morning tea use.", "rating": 4, "date": "2025-01-10", "verified_purchase": True},
                {"id": "f3", "text": "Cord is 70cm which is short for my kitchen counter setup.", "rating": 3, "date": "2025-01-18", "verified_purchase": True},
                {"id": "f4", "text": "Auto shut-off works reliably and handle stays cool to touch.", "rating": 5, "date": "2025-02-02", "has_images": True},
                {"id": "f5", "text": "Scale builds up inside hard water areas so needs monthly vinegar rinse.", "rating": 4, "date": "2025-02-14"},
                {"id": "f6", "text": "Packaging arrived intact with warranty card inside the box.", "rating": 5, "date": "2025-02-22", "verified_purchase": True},
            ]
        },
    )
    assert full_resp.status_code == 200
    full_summary = full_resp.json()["summary"]
    breakdown = full_summary["product_score_breakdown"]
    assert full_summary["product_genuineness_score"] is not None
    assert 0.0 <= full_summary["product_genuineness_score"] <= 100.0
    assert breakdown["score"] == full_summary["product_genuineness_score"]
    assert breakdown["availability"] == "available"
    assert breakdown["sample_size"] == 6
    assert breakdown["scoring_version"] == SCORING_VERSION
    assert breakdown["is_heuristic"] is True
    assert "components" in breakdown
    assert "coverage" in breakdown
