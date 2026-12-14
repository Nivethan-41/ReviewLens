"""Deterministic, configurable multi-factor heuristic product genuineness scoring.

This module combines review-level model authenticity with orthogonal batch-level
signals into a bounded 0-100 heuristic score.

Design & Anti-Double-Counting Rationale:
- Direction: Higher values (component 0.0-1.0, total 0.0-100.0) always indicate
  stronger observed reliability across the analyzed reviews.
- Normalization: Every factor is normalized to [0.0, 1.0] before weighted
  averaging, then scaled to [0.0, 100.0] and rounded to 1 decimal place.
- Anti-double-counting:
  * `model_authenticity` (provisional default 0.55) already incorporates bounded weak indicators for
    `verified_purchase` and media (`has_images`/`has_video`), so metadata flags are
    not added as separate factors here.
  * `repeated_promotional_wording` strongly overlaps with n-gram features learned
    by the text classifier (`model_authenticity`), so it is kept in `signals` for
    explainability rather than weighted again.
  * `seller_confidence` describes the seller rather than review text patterns and
    remains a separate output with dissonance checks.
- Missing-signal handling: Optional batch signals (`review_specificity`,
  `rating_distribution`, `review_bursts`) that are unavailable due to missing
  fields or small sample size are omitted from both numerator and denominator
  (active weights are re-normalized) instead of being treated as 0.0.
- Inadequate evidence: When `sample_size < PRODUCT_SCORE_MIN_REVIEWS` or
  `model_authenticity` is unavailable, the score returns `None` (`Unavailable`).
- Low-sample cap: When `PRODUCT_SCORE_MIN_REVIEWS <= sample_size < MIN_REVIEWS_FOR_RELIABILITY`,
  the composite score is capped at `PRODUCT_SCORE_LOW_SAMPLE_CAP` (75.0).
- Provisional status: Weights are transparent provisional priors for heuristic
  aggregation, not empirically calibrated probabilities of product authenticity.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np

from ml.config import (
    MIN_REVIEWS_FOR_RELIABILITY,
    PRODUCT_SCORE_LOW_SAMPLE_CAP,
    PRODUCT_SCORE_MIN_REVIEWS,
    PRODUCT_SCORE_WEIGHTS,
    SCORING_VERSION,
)

PRODUCT_GENUINENESS_DISCLAIMER = (
    "Heuristic composite score summarizing observed review and metadata signals; "
    "not a probability of product authenticity."
)

FACTOR_DIRECTIONS: dict[str, str] = {
    "model_authenticity": "higher_is_more_reliable",
    "near_duplicate_independence": "higher_is_more_reliable",
    "review_specificity": "higher_is_more_reliable",
    "rating_distribution": "higher_is_more_reliable",
    "review_bursts": "higher_is_more_reliable",
}


def _clamp01(val: float) -> float:
    return float(max(0.0, min(1.0, float(val))))


def _label_from_score(score: Optional[float]) -> str:
    if score is None:
        return "Unavailable"
    if score >= 70.0:
        return "Likely Genuine"
    if score >= 40.0:
        return "Moderate / Mixed"
    return "Potentially Deceptive / Risky"


def _extract_signal_value(
    signal: Optional[Mapping[str, Any]],
    fallback_reason: str,
) -> tuple[Optional[float], str, str]:
    if not isinstance(signal, Mapping):
        return None, "unavailable", fallback_reason
    if signal.get("availability") != "available" or signal.get("value") is None:
        evidence = signal.get("evidence")
        reason = fallback_reason
        if isinstance(evidence, Mapping) and evidence.get("reason"):
            reason = str(evidence["reason"])
        return None, "unavailable", reason
    return _clamp01(float(signal["value"])), "available", "Signal met minimum sample requirements."


def compute_product_genuineness_score(
    *,
    model_authenticity_score: Optional[float],
    sample_size: int,
    near_duplicate_score: Optional[float] = None,
    specificity_signal: Optional[Mapping[str, Any]] = None,
    rating_distribution_signal: Optional[Mapping[str, Any]] = None,
    review_bursts_signal: Optional[Mapping[str, Any]] = None,
    rating_coverage_pct: Optional[float] = None,
    date_coverage_pct: Optional[float] = None,
    weights: Optional[Mapping[str, float]] = None,
    min_reviews: int = PRODUCT_SCORE_MIN_REVIEWS,
    low_sample_cap: float = PRODUCT_SCORE_LOW_SAMPLE_CAP,
    low_sample_threshold: int = MIN_REVIEWS_FOR_RELIABILITY,
    scoring_version: str = SCORING_VERSION,
    available_total: Optional[int] = None,
    is_partial_extraction: bool = False,
) -> dict[str, Any]:
    """Compute a deterministic 0-100 heuristic product genuineness score and breakdown.

    Args:
        model_authenticity_score: Weighted mean review authenticity in [0.0, 1.0].
        sample_size: Count of unique (non-artifact) reviews evaluated.
        near_duplicate_score: Batch duplicate independence score in [0.0, 1.0].
        specificity_signal: Output dict from `analyze_review_specificity`.
        rating_distribution_signal: Output dict from `analyze_rating_distribution`.
        review_bursts_signal: Output dict from `analyze_review_bursts`.
        rating_coverage_pct: Optional percentage of reviews with valid ratings.
        date_coverage_pct: Optional percentage of reviews with valid dates.
        weights: Provisional factor weights mapping; defaults to `PRODUCT_SCORE_WEIGHTS`.
        min_reviews: Minimum unique reviews required to produce a numeric score.
        low_sample_cap: Maximum score permitted when `min_reviews <= sample_size < low_sample_threshold`.
        low_sample_threshold: Sample count below which `low_sample_cap` applies.
        scoring_version: Version identifier recorded in the output breakdown.

    Returns:
        Dictionary containing `score`, `label`, `availability`, `unavailable_reason`,
        `scoring_version`, `is_heuristic`, `disclaimer`, `sample_size`, `caps_applied`,
        `coverage`, `aggregation`, `excluded_for_double_counting`, and `components`.
    """
    active_cfg_weights: dict[str, float] = {}
    source_weights = weights if weights is not None else PRODUCT_SCORE_WEIGHTS
    for key, val in source_weights.items():
        w = float(val)
        if w < 0.0:
            raise ValueError(f"Weight for '{key}' must be non-negative, got {w}.")
        active_cfg_weights[key] = w

    total_configured_weight = float(sum(active_cfg_weights.values()))
    if total_configured_weight <= 0.0:
        raise ValueError("Sum of configured scoring weights must be positive.")

    # Resolve normalized component scores and availability
    raw_factors: dict[str, tuple[Optional[float], str, str]] = {}

    if model_authenticity_score is not None and sample_size > 0:
        raw_factors["model_authenticity"] = (
            _clamp01(float(model_authenticity_score)),
            "available",
            "Weighted review authenticity from model predictions with bounded media/verified priors.",
        )
    else:
        raw_factors["model_authenticity"] = (
            None,
            "unavailable",
            "No valid review predictions available for model authenticity.",
        )

    if near_duplicate_score is not None and sample_size > 0:
        raw_factors["near_duplicate_independence"] = (
            _clamp01(float(near_duplicate_score)),
            "available",
            "Proportion of reviews independent of near-duplicate clusters (excluding DOM artifacts).",
        )
    else:
        raw_factors["near_duplicate_independence"] = (
            None,
            "unavailable",
            "No reviews available for near-duplicate independence check.",
        )

    raw_factors["review_specificity"] = _extract_signal_value(
        specificity_signal,
        "Review specificity signal unavailable for current batch.",
    )
    raw_factors["rating_distribution"] = _extract_signal_value(
        rating_distribution_signal,
        "Rating distribution signal unavailable due to missing or insufficient ratings.",
    )
    raw_factors["review_bursts"] = _extract_signal_value(
        review_bursts_signal,
        "Review burst signal unavailable due to missing or insufficient valid dates.",
    )

    available_weight = sum(
        w
        for name, w in active_cfg_weights.items()
        if w > 0.0 and raw_factors.get(name, (None, "unavailable", ""))[0] is not None
    )
    factor_coverage_pct = round((available_weight / total_configured_weight) * 100.0, 1)

    components: dict[str, dict[str, Any]] = {}
    for name, cfg_w in active_cfg_weights.items():
        val, avail, reason = raw_factors.get(name, (None, "unavailable", "Factor not provided."))
        eff_w = (cfg_w / available_weight) if (val is not None and available_weight > 0.0) else 0.0
        contrib_pct = round(val * eff_w * 100.0, 2) if val is not None else None
        components[name] = {
            "direction": FACTOR_DIRECTIONS.get(name, "higher_is_more_reliable"),
            "availability": avail,
            "raw_value": round(val, 4) if val is not None else None,
            "weight_configured": round(cfg_w, 4),
            "weight_effective": round(eff_w, 4),
            "contribution_points": contrib_pct,
            "reason": reason,
        }

    coverage_info = {
        "available_weight": round(available_weight, 4),
        "total_configured_weight": round(total_configured_weight, 4),
        "factor_coverage_pct": factor_coverage_pct,
        "rating_coverage_pct": round(float(rating_coverage_pct), 1) if rating_coverage_pct is not None else None,
        "date_coverage_pct": round(float(date_coverage_pct), 1) if date_coverage_pct is not None else None,
    }

    excluded_notes = {
        "repeated_promotional_wording": "Excluded from sum to avoid double-counting n-gram cues captured by model_authenticity; retained in signals.",
        "verified_and_media_metadata": "Folded into model_authenticity with bounded multipliers (min 0.70 combined floor) rather than added twice.",
        "seller_confidence": "Kept separate from product review score because seller identity/rating is orthogonal to review text genuineness.",
    }

    # Check minimum evidence gates
    if sample_size < min_reviews:
        unavailable_reason = (
            f"Inadequate evidence: {sample_size} unique reviews provided; "
            f"minimum {min_reviews} required for product genuineness scoring."
        )
        return {
            "score": None,
            "label": "Unavailable",
            "availability": "unavailable",
            "unavailable_reason": unavailable_reason,
            "scoring_version": scoring_version,
            "is_heuristic": True,
            "disclaimer": PRODUCT_GENUINENESS_DISCLAIMER,
            "sample_size": sample_size,
            "min_reviews_required": min_reviews,
            "caps_applied": [],
            "coverage": coverage_info,
            "aggregation": {
                "method": "normalized_weighted_mean_with_missing_signal_renormalization",
                "weights_status": "provisional_unvalidated",
                "raw_score_before_caps": None,
            },
            "excluded_for_double_counting": excluded_notes,
            "components": components,
        }

    if raw_factors["model_authenticity"][0] is None or available_weight <= 0.0:
        return {
            "score": None,
            "label": "Unavailable",
            "availability": "unavailable",
            "unavailable_reason": "Inadequate evidence: model authenticity predictions are unavailable.",
            "scoring_version": scoring_version,
            "is_heuristic": True,
            "disclaimer": PRODUCT_GENUINENESS_DISCLAIMER,
            "sample_size": sample_size,
            "min_reviews_required": min_reviews,
            "caps_applied": [],
            "coverage": coverage_info,
            "aggregation": {
                "method": "normalized_weighted_mean_with_missing_signal_renormalization",
                "weights_status": "provisional_unvalidated",
                "raw_score_before_caps": None,
            },
            "excluded_for_double_counting": excluded_notes,
            "components": components,
        }

    # Weighted average over available normalized components
    weighted_sum = sum(
        float(raw_factors[name][0]) * cfg_w
        for name, cfg_w in active_cfg_weights.items()
        if raw_factors.get(name, (None, "unavailable", ""))[0] is not None
    )
    normalized_score = float(weighted_sum / available_weight)
    raw_score_100 = round(float(np.clip(normalized_score * 100.0, 0.0, 100.0)), 1)

    capped_score = raw_score_100
    caps_applied: list[str] = []
    if sample_size < low_sample_threshold and capped_score > float(low_sample_cap):
        capped_score = round(float(low_sample_cap), 1)
        caps_applied.append(
            f"low_sample_cap ({capped_score:.1f}) applied because sample_size ({sample_size}) < {low_sample_threshold}"
        )
    if is_partial_extraction and available_total is not None and available_total > sample_size:
        caps_applied.append(
            f"partial_extraction_qualification: {sample_size} unique usable reviews analyzed out of {available_total} advertised"
        )

    final_score = round(float(np.clip(capped_score, 0.0, 100.0)), 1)

    return {
        "score": final_score,
        "label": _label_from_score(final_score),
        "availability": "available",
        "unavailable_reason": None,
        "scoring_version": scoring_version,
        "is_heuristic": True,
        "disclaimer": PRODUCT_GENUINENESS_DISCLAIMER,
        "sample_size": sample_size,
        "min_reviews_required": min_reviews,
        "caps_applied": caps_applied,
        "coverage": coverage_info,
        "aggregation": {
            "method": "normalized_weighted_mean_with_missing_signal_renormalization",
            "weights_status": "provisional_unvalidated",
            "raw_score_before_caps": raw_score_100,
        },
        "excluded_for_double_counting": excluded_notes,
        "components": components,
    }


def evaluate_weight_sensitivity(
    *,
    model_authenticity_score: Optional[float],
    sample_size: int,
    near_duplicate_score: Optional[float] = None,
    specificity_signal: Optional[Mapping[str, Any]] = None,
    rating_distribution_signal: Optional[Mapping[str, Any]] = None,
    review_bursts_signal: Optional[Mapping[str, Any]] = None,
    base_weights: Optional[Mapping[str, float]] = None,
    delta: float = 0.08,
) -> dict[str, Any]:
    """Perturb each provisional factor weight by +/- delta to measure score sensitivity.

    Useful for verifying robustness and documenting that provisional weights are
    not empirically calibrated constants.
    """
    base = dict(base_weights if base_weights is not None else PRODUCT_SCORE_WEIGHTS)
    baseline = compute_product_genuineness_score(
        model_authenticity_score=model_authenticity_score,
        sample_size=sample_size,
        near_duplicate_score=near_duplicate_score,
        specificity_signal=specificity_signal,
        rating_distribution_signal=rating_distribution_signal,
        review_bursts_signal=review_bursts_signal,
        weights=base,
    )
    if baseline["score"] is None:
        return {
            "baseline_score": None,
            "min_score": None,
            "max_score": None,
            "spread": 0.0,
            "scenarios": {},
        }

    scenarios: dict[str, Optional[float]] = {}
    scores: list[float] = [float(baseline["score"])]

    for factor, orig_w in base.items():
        for sign, tag in ((1.0, "plus"), (-1.0, "minus")):
            perturbed = dict(base)
            perturbed[factor] = max(0.01, round(float(orig_w) + sign * delta, 4))
            res = compute_product_genuineness_score(
                model_authenticity_score=model_authenticity_score,
                sample_size=sample_size,
                near_duplicate_score=near_duplicate_score,
                specificity_signal=specificity_signal,
                rating_distribution_signal=rating_distribution_signal,
                review_bursts_signal=review_bursts_signal,
                weights=perturbed,
            )
            scenarios[f"{factor}_{tag}"] = res["score"]
            if res["score"] is not None:
                scores.append(float(res["score"]))

    return {
        "baseline_score": baseline["score"],
        "min_score": min(scores),
        "max_score": max(scores),
        "spread": round(max(scores) - min(scores), 2),
        "scenarios": scenarios,
    }
