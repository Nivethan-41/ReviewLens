"""Reliability scoring module combining review-level and product-level signals.

Calculates an aggregate reliability score (0-100), categorical reliability label
(High, Moderate, Low, or Not enough data), and human-readable insights for a collection
of reviews based on confidence-weighted genuineness, near-duplicate text detection,
rating distribution skew, temporal review bursts, and length/specificity.
"""

from __future__ import annotations

from collections import Counter
from datetime import date, datetime, timezone
import logging
import re
from typing import Any, Dict, List, Optional

from dateutil import parser as dateutil_parser
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ml.config import (
    BURST_MAX_DAY_RATIO,
    BURST_WINDOW_DAYS,
    MEDIA_REVIEW_WEIGHT,
    MEDIA_TRUST_PROB_MULTIPLIER,
    METADATA_MIN_COMBINED_PROB_MULTIPLIER,
    MIN_DATES_FOR_SIGNAL,
    MIN_RATINGS_FOR_SIGNAL,
    MIN_REVIEWS_FOR_PROMO_SIGNAL,
    MIN_REVIEWS_FOR_RELIABILITY,
    MIN_REVIEWS_FOR_SPECIFICITY_SIGNAL,
    NEAR_DUPLICATE_MAX_BATCH_SIZE,
    NEAR_DUPLICATE_MIN_CHARS,
    NEAR_DUPLICATE_MIN_WORDS,
    NEAR_DUPLICATE_SIMILARITY_THRESHOLD,
    PROMO_PHRASE_REPEAT_MIN_REVIEWS,
    PROMO_WORDING_RATIO_THRESHOLD,
    RATING_J_SHAPED_THRESHOLD,
    RATING_SKEW_5STAR_THRESHOLD,
    RELIABILITY_HIGH_THRESHOLD,
    RELIABILITY_MODERATE_THRESHOLD,
    RELIABILITY_WEIGHT_LENGTH_SPECIFICITY,
    RELIABILITY_WEIGHT_NEAR_DUPLICATE,
    RELIABILITY_WEIGHT_NON_SUSPICIOUS,
    RELIABILITY_WEIGHT_RATING_SKEW,
    RELIABILITY_WEIGHT_REVIEW_BURST,
    SPECIFICITY_TARGET_WORD_COUNT,
    VERIFIED_PURCHASE_PROB_MULTIPLIER,
)
from ml.preprocess import clean_text
from ml.scoring import compute_product_genuineness_score

logger = logging.getLogger(__name__)


def _compute_non_suspicious_score(
    results: list[dict[str, Any]],
    reviews: Optional[list[dict[str, Any]]] = None,
) -> float:
    """Compute confidence-weighted share of non-suspicious reviews.

    Args:
        results: List of prediction dictionaries containing 'label' and 'confidence'.
        reviews: Optional list of review dictionaries to check for media presence.

    Returns:
        Score between 0.0 and 1.0 representing the share of non-suspicious reviews.
    """
    if not results:
        return 0.5

    non_suspicious_mass = 0.0
    suspicious_mass = 0.0

    media_map: dict[str, bool] = {}
    verified_map: dict[str, bool] = {}
    if reviews:
        for idx, r in enumerate(reviews):
            rid = str(r.get("id", f"r{idx + 1}"))
            hi = normalize_bool_metadata(r.get("has_images"))
            hv = normalize_bool_metadata(r.get("has_video"))
            vp = normalize_bool_metadata(r.get("verified_purchase"))
            media_map[rid] = (hi is True) or (hv is True)
            verified_map[rid] = vp is True

    for idx, res in enumerate(results):
        label = str(res.get("label", "")).lower()
        raw_conf = res.get("confidence")
        conf = float(raw_conf) if raw_conf is not None else 0.5
        # Ensure confidence is within [0.5, 1.0]
        conf = max(0.5, min(1.0, conf))

        rid = str(res.get("id", f"r{idx + 1}"))
        has_media = media_map.get(rid, False)
        is_verified = verified_map.get(rid, False)

        # Bounded weak supporting boost only when media or verification is explicitly True
        if has_media:
            if label not in ("suspicious", "deceptive"):
                conf = min(1.0, conf * 1.25)
            else:
                conf = max(0.5, conf * 0.75)
        elif is_verified:
            if label not in ("suspicious", "deceptive"):
                conf = min(1.0, conf * 1.10)
            else:
                conf = max(0.5, conf * 0.90)

        if label in ("suspicious", "deceptive"):
            suspicious_mass += conf
        elif label == "uncertain":
            non_suspicious_mass += 0.5 * conf
            suspicious_mass += 0.5 * conf
        else:
            # Genuine or any non-suspicious label
            non_suspicious_mass += conf

    total_mass = non_suspicious_mass + suspicious_mass
    if total_mass == 0.0:
        return 0.5

    return float(np.clip(non_suspicious_mass / total_mass, 0.0, 1.0))


_PUNCT_RE = re.compile(r"[^\w\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")


def normalize_for_duplicate_check(text: Any) -> str:
    """Normalize review text for exact/near-duplicate comparison."""
    cleaned = clean_text(text)
    if not cleaned:
        return ""
    no_punct = _PUNCT_RE.sub(" ", cleaned)
    return _MULTI_SPACE_RE.sub(" ", no_punct).strip()


def identify_extraction_artifacts(reviews: list[dict[str, Any]]) -> list[bool]:
    """Identify duplicate extraction artifacts (repeated explicit IDs or explicit artifact flags).

    Distinct review IDs with identical text are preserved as potential coordinated spam,
    whereas repeated explicit review IDs (e.g. from DOM re-scraping) are marked as artifacts.
    """
    seen_explicit_ids: set[str] = set()
    flags: list[bool] = []
    for rev in reviews:
        if not isinstance(rev, dict):
            flags.append(False)
            continue
        if bool(rev.get("is_extraction_artifact", False)):
            flags.append(True)
            continue
        raw_id = rev.get("id")
        if raw_id is not None and str(raw_id).strip():
            norm_id = str(raw_id).strip()
            if norm_id in seen_explicit_ids:
                flags.append(True)
                continue
            seen_explicit_ids.add(norm_id)
        flags.append(False)
    return flags


def detect_near_duplicates(
    reviews: list[dict[str, Any]] | list[str],
    threshold: float = NEAR_DUPLICATE_SIMILARITY_THRESHOLD,
    min_chars: int = NEAR_DUPLICATE_MIN_CHARS,
    min_words: int = NEAR_DUPLICATE_MIN_WORDS,
    max_batch_size: int = NEAR_DUPLICATE_MAX_BATCH_SIZE,
) -> dict[str, Any]:
    """Detect normalized exact and character n-gram near-duplicates in a bounded review batch.

    Excludes self-matches, skips duplicate extraction artifacts, and avoids flagging common
    short phrases below min_chars / min_words. Returns matched review IDs, similarities,
    and connected duplicate groups.
    """
    if not isinstance(reviews, list):
        raise TypeError(f"Expected list of reviews, got {type(reviews).__name__}")

    if len(reviews) > max_batch_size:
        raise ValueError(
            f"Batch size {len(reviews)} exceeds maximum supported duplicate-check batch size ({max_batch_size})."
        )

    if not reviews:
        return {
            "near_duplicate_score": 1.0,
            "duplicate_review_count": 0,
            "duplicate_group_count": 0,
            "matches": [],
            "groups": [],
            "excluded_short_count": 0,
            "excluded_artifact_count": 0,
            "insights": [],
        }

    normalized_items: list[dict[str, Any]] = []
    for idx, item in enumerate(reviews):
        if isinstance(item, str):
            normalized_items.append({"id": f"r{idx + 1}", "text": item, "is_extraction_artifact": False})
        elif isinstance(item, dict):
            raw_id = item.get("id")
            rid = str(raw_id).strip() if raw_id is not None and str(raw_id).strip() else f"r{idx + 1}"
            normalized_items.append({
                "id": rid,
                "text": str(item.get("text", "")),
                "is_extraction_artifact": bool(item.get("is_extraction_artifact", False)),
                "_raw_id": raw_id,
            })

    # Detect repeated explicit IDs on dict inputs
    seen_ids: set[str] = set()
    artifact_flags: list[bool] = []
    for it in normalized_items:
        if it["is_extraction_artifact"]:
            artifact_flags.append(True)
            continue
        raw_id = it.get("_raw_id")
        if raw_id is not None and str(raw_id).strip():
            sid = str(raw_id).strip()
            if sid in seen_ids:
                artifact_flags.append(True)
                continue
            seen_ids.add(sid)
        artifact_flags.append(False)

    excluded_artifact_count = sum(1 for f in artifact_flags if f)
    non_artifact_items = [it for it, is_art in zip(normalized_items, artifact_flags) if not is_art]

    eligible: list[dict[str, Any]] = []
    excluded_short_count = 0
    for it in non_artifact_items:
        norm_text = normalize_for_duplicate_check(it["text"])
        word_count = len(norm_text.split()) if norm_text else 0
        if len(norm_text) < min_chars or word_count < min_words:
            excluded_short_count += 1
            continue
        eligible.append({"id": it["id"], "norm_text": norm_text})

    n_elig = len(eligible)
    non_artifact_total = len(non_artifact_items)
    if n_elig < 2:
        return {
            "near_duplicate_score": 1.0,
            "duplicate_review_count": 0,
            "duplicate_group_count": 0,
            "matches": [],
            "groups": [],
            "excluded_short_count": excluded_short_count,
            "excluded_artifact_count": excluded_artifact_count,
            "insights": [],
        }

    elig_texts = [e["norm_text"] for e in eligible]
    try:
        vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=1,
            use_idf=False,
        )
        tfidf_matrix = vectorizer.fit_transform(elig_texts)
        sim_matrix = cosine_similarity(tfidf_matrix)
    except ValueError:
        sim_matrix = np.eye(n_elig)

    # Pairwise match collection (j > i strictly excludes self-matches)
    raw_pairs: list[tuple[int, int, float, str]] = []
    parent = list(range(n_elig))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for i in range(n_elig):
        for j in range(i + 1, n_elig):
            if eligible[i]["id"] == eligible[j]["id"]:
                continue
            is_exact = elig_texts[i] == elig_texts[j]
            sim_val = 1.0 if is_exact else float(np.clip(sim_matrix[i, j], 0.0, 1.0))
            if is_exact or sim_val >= threshold:
                match_type = "exact_normalized" if is_exact else "near_duplicate"
                raw_pairs.append((i, j, round(sim_val, 4), match_type))
                _union(i, j)

    if not raw_pairs:
        return {
            "near_duplicate_score": 1.0,
            "duplicate_review_count": 0,
            "duplicate_group_count": 0,
            "matches": [],
            "groups": [],
            "excluded_short_count": excluded_short_count,
            "excluded_artifact_count": excluded_artifact_count,
            "insights": [],
        }

    # Build deterministic 1-based group IDs for connected components of size >= 2
    comp_members: dict[int, list[int]] = {}
    matched_indices: set[int] = set()
    for i, j, _, _ in raw_pairs:
        matched_indices.add(i)
        matched_indices.add(j)

    for idx in sorted(matched_indices):
        root = _find(idx)
        comp_members.setdefault(root, []).append(idx)

    root_to_group_id: dict[int, int] = {}
    groups: list[dict[str, Any]] = []
    for group_num, (root, members) in enumerate(sorted(comp_members.items(), key=lambda kv: kv[1][0]), start=1):
        root_to_group_id[root] = group_num
        group_pairs = [p for p in raw_pairs if _find(p[0]) == root]
        max_sim = max(p[2] for p in group_pairs)
        g_type = (
            "exact_normalized"
            if all(p[3] == "exact_normalized" for p in group_pairs)
            else "near_duplicate"
        )
        groups.append({
            "group_id": group_num,
            "review_ids": [eligible[m]["id"] for m in members],
            "max_similarity": max_sim,
            "match_type": g_type,
        })

    matches = [
        {
            "review_id": eligible[i]["id"],
            "matched_review_id": eligible[j]["id"],
            "similarity": sim,
            "match_type": m_type,
            "duplicate_group": root_to_group_id[_find(i)],
        }
        for i, j, sim, m_type in raw_pairs
    ]

    dup_count = len(matched_indices)
    insights = [f"{dup_count} near-duplicate reviews found"] if dup_count > 0 else []
    denom = float(non_artifact_total) if non_artifact_total > 0 else float(n_elig)
    dup_share = dup_count / denom
    score = float(np.clip(1.0 - dup_share, 0.0, 1.0))

    return {
        "near_duplicate_score": score,
        "duplicate_review_count": dup_count,
        "duplicate_group_count": len(groups),
        "matches": matches,
        "groups": groups,
        "excluded_short_count": excluded_short_count,
        "excluded_artifact_count": excluded_artifact_count,
        "insights": insights,
    }


def _compute_near_duplicate_score(
    texts: list[str],
    threshold: float = NEAR_DUPLICATE_SIMILARITY_THRESHOLD,
) -> tuple[float, list[str]]:
    """Detect near-duplicate reviews using character n-gram similarity and normalized exact match."""
    report = detect_near_duplicates(texts, threshold=threshold)
    return report["near_duplicate_score"], report["insights"]


_PROMO_HYPE_PHRASES: tuple[str, ...] = (
    "must buy",
    "best ever",
    "best purchase",
    "highly recommend",
    "100% recommend",
    "buy now",
    "do not hesitate",
    "top notch",
    "changed my life",
    "miracle product",
    "five stars",
    "top quality",
    "amazing product",
    "incredible quality",
)

_LEGIT_PROMO_CONTEXT_RE = re.compile(
    r"\b(?:sale|prime day|big billion|diwali|festival|black friday|cyber monday|"
    r"discount|offer|coupon|cashback|flash deal|clearance)\b",
    re.IGNORECASE,
)

_PRODUCT_DETAIL_UNIT_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:hours?|hrs?|mins?|minutes?|days?|weeks?|months?|years?|"
    r"gb|mb|mah|hz|watts?|w|cm|mm|inch|inches|kg|g|ml|l|rs|%)\b",
    re.IGNORECASE,
)

_PRODUCT_ATTRIBUTE_TERMS: frozenset[str] = frozenset({
    "battery", "fit", "size", "fabric", "stitching", "screen", "display",
    "sound", "bass", "mic", "microphone", "motor", "lid", "zipper", "cable",
    "cord", "build", "quality", "weight", "heat", "heating", "charging",
    "speed", "color", "packaging", "warranty", "price", "comfortable", "sturdy",
    "durable", "handle", "button", "switch", "cushion", "noise", "airflow",
    "suction", "filter", "waterproof", "breathable", "temperature", "bluetooth",
})

_BALANCED_DETAIL_TERMS: frozenset[str] = frozenset({
    "though", "although", "however", "except", "drawback", "slightly", "minor", "downside",
})


def _parse_review_date_utc(d_val: Any) -> Optional[date]:
    """Parse an ISO/common date string or date/datetime into a normalized UTC calendar date."""
    if d_val is None or isinstance(d_val, bool):
        return None
    if isinstance(d_val, datetime):
        dt = d_val.astimezone(timezone.utc) if d_val.tzinfo is not None else d_val
        parsed = dt.date()
    elif isinstance(d_val, date):
        parsed = d_val
    elif isinstance(d_val, str):
        raw = d_val.strip()
        if not raw:
            return None
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except Exception:
            try:
                dt = dateutil_parser.isoparse(raw)
            except Exception:
                return None
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc)
        parsed = dt.date()
    else:
        return None

    if not (2000 <= parsed.year <= 2035):
        return None
    return parsed


def analyze_rating_distribution(
    reviews: list[dict[str, Any]],
    min_samples: int = MIN_RATINGS_FOR_SIGNAL,
    five_star_threshold: float = RATING_SKEW_5STAR_THRESHOLD,
    j_shaped_threshold: float = RATING_J_SHAPED_THRESHOLD,
) -> dict[str, Any]:
    """Evaluate rating distribution and skew with minimum sample-size guards.

    Distinguishes unavailable ratings from negative evidence and avoids treating
    positive ratings alone as proof of deception.
    """
    valid_ratings: list[float] = []
    for r in reviews:
        if not isinstance(r, dict):
            continue
        val = r.get("rating")
        if val is not None and not isinstance(val, bool):
            try:
                num = float(val)
                if np.isfinite(num) and 1.0 <= num <= 5.0:
                    valid_ratings.append(num)
            except (ValueError, TypeError):
                continue

    n_r = len(valid_ratings)
    if n_r < min_samples:
        return {
            "signal_name": "rating_distribution",
            "value": None,
            "evidence": {
                "sample_size": n_r,
                "min_samples": min_samples,
                "reason": "Insufficient valid ratings for distribution analysis.",
                "insights": [],
                "note": "Unavailable ratings are not treated as negative evidence.",
            },
            "availability": "unavailable",
        }

    histogram = {str(star): 0 for star in range(1, 6)}
    for r in valid_ratings:
        histogram[str(int(round(r)))] += 1

    count_5 = histogram["5"]
    count_1 = histogram["1"]
    count_mid = histogram["2"] + histogram["3"] + histogram["4"]

    share_5 = count_5 / float(n_r)
    share_1 = count_1 / float(n_r)
    share_mid = count_mid / float(n_r)
    mean_rating = float(np.mean(valid_ratings))

    insights: list[str] = []
    if count_5 == n_r:
        penalty_5 = 1.0
        insights.append("100% of reviews are 5 stars, higher than typical")
    elif share_5 >= five_star_threshold:
        penalty_5 = min(1.0, (share_5 - 0.50) / 0.50)
        pct_5 = int(round(share_5 * 100))
        insights.append(f"{pct_5}% of reviews are 5 stars, higher than typical")
    else:
        penalty_5 = 0.0

    if (
        share_5 + share_1 >= j_shaped_threshold
        and share_5 >= 0.40
        and share_1 >= 0.10
        and share_mid <= 0.20
    ):
        penalty_j = min(1.0, ((share_5 + share_1) - 0.70) / 0.30)
        insights.append("Polarized J-shaped rating distribution detected with few intermediate ratings")
    else:
        penalty_j = 0.0

    total_penalty = min(1.0, max(penalty_5, penalty_j))
    score = round(float(np.clip(1.0 - total_penalty, 0.0, 1.0)), 4)

    return {
        "signal_name": "rating_distribution",
        "value": score,
        "evidence": {
            "sample_size": n_r,
            "min_samples": min_samples,
            "mean_rating": round(mean_rating, 3),
            "distribution": histogram,
            "share_5_star": round(share_5, 4),
            "share_1_star": round(share_1, 4),
            "share_mid_star": round(share_mid, 4),
            "is_concentrated": total_penalty > 0.0,
            "insights": insights,
            "note": "Positive ratings or concentrated distributions alone are not proof of deception.",
        },
        "availability": "available",
    }


def _compute_rating_skew_score(reviews: list[dict[str, Any]]) -> tuple[Optional[float], list[str]]:
    """Analyze rating distribution skew (delegates to analyze_rating_distribution)."""
    sig = analyze_rating_distribution(reviews)
    if sig["availability"] != "available":
        return None, []
    return sig["value"], sig["evidence"]["insights"]


def analyze_review_bursts(
    reviews: list[dict[str, Any]],
    min_samples: int = MIN_DATES_FOR_SIGNAL,
    window_days: int = BURST_WINDOW_DAYS,
    max_day_ratio: float = BURST_MAX_DAY_RATIO,
) -> dict[str, Any]:
    """Analyze temporal clustering and bursts using valid timezone-normalized dates.

    Distinguishes sparse/missing dates from bursts and attenuates bursts that align
    with legitimate promotional events (e.g. festival sales or discounts).
    """
    parsed_records: list[tuple[date, dict[str, Any]]] = []
    for r in reviews:
        if not isinstance(r, dict):
            continue
        dt = _parse_review_date_utc(r.get("date"))
        if dt is not None:
            parsed_records.append((dt, r))

    n_d = len(parsed_records)
    if n_d < min_samples:
        return {
            "signal_name": "review_bursts",
            "value": None,
            "evidence": {
                "sample_size": n_d,
                "min_samples": min_samples,
                "reason": "Insufficient valid dates for burst analysis.",
                "insights": [],
                "note": "Sparse or unavailable dates are not treated as negative evidence.",
            },
            "availability": "unavailable",
        }

    parsed_dates = [dt for dt, _ in parsed_records]
    date_counts = Counter(parsed_dates)
    most_common_date, max_single_day_count = date_counts.most_common(1)[0]
    single_day_ratio = max_single_day_count / float(n_d)

    sorted_dates = sorted(parsed_dates)
    date_span_days = (sorted_dates[-1] - sorted_dates[0]).days

    # Check whether clustered reviews reflect a legitimate promotional sale event
    promo_context_count = sum(
        1 for _, r in parsed_records
        if _LEGIT_PROMO_CONTEXT_RE.search(str(r.get("text", "")))
    )
    legitimate_promo_context = promo_context_count >= max(2, int(np.ceil(0.30 * n_d)))

    insights: list[str] = []
    burst_penalty = 0.0

    if max_single_day_count >= 3 and single_day_ratio >= max_day_ratio:
        burst_penalty = min(1.0, (single_day_ratio - 0.25) / 0.50)
        pct_burst = int(round(single_day_ratio * 100))
        if legitimate_promo_context:
            burst_penalty *= 0.40
            insights.append(
                f"Date cluster noted ({max_single_day_count} reviews / {pct_burst}% on {most_common_date}) alongside sale/promotion mentions"
            )
        else:
            insights.append(
                f"Review burst detected: {max_single_day_count} reviews ({pct_burst}%) posted on the same day ({most_common_date})"
            )
    elif n_d >= 5 and date_span_days <= window_days:
        burst_penalty = 0.70
        if legitimate_promo_context:
            burst_penalty *= 0.40
            insights.append(
                f"Date cluster noted (all {n_d} reviews within {date_span_days + 1}-day window) alongside sale/promotion mentions"
            )
        else:
            insights.append(
                f"Review burst detected: all {n_d} reviews posted within a short {date_span_days + 1}-day window"
            )

    score = round(float(np.clip(1.0 - burst_penalty, 0.0, 1.0)), 4)

    return {
        "signal_name": "review_bursts",
        "value": score,
        "evidence": {
            "sample_size": n_d,
            "min_samples": min_samples,
            "peak_date": most_common_date.isoformat(),
            "max_single_day_count": max_single_day_count,
            "single_day_ratio": round(single_day_ratio, 4),
            "date_span_days": date_span_days,
            "legitimate_promotion_context": legitimate_promo_context,
            "insights": insights,
            "note": "Temporal bursts alone may reflect a legitimate sale or launch and are not proof of deception.",
        },
        "availability": "available",
    }


def _compute_review_burst_score(reviews: list[dict[str, Any]]) -> tuple[Optional[float], list[str]]:
    """Analyze temporal clustering and burstiness (delegates to analyze_review_bursts)."""
    sig = analyze_review_bursts(reviews)
    if sig["availability"] != "available":
        return None, []
    return sig["value"], sig["evidence"]["insights"]


def analyze_repeated_promotional_wording(
    reviews: list[dict[str, Any]],
    min_samples: int = MIN_REVIEWS_FOR_PROMO_SIGNAL,
    min_repeat_reviews: int = PROMO_PHRASE_REPEAT_MIN_REVIEWS,
    ratio_threshold: float = PROMO_WORDING_RATIO_THRESHOLD,
) -> dict[str, Any]:
    """Detect repeated promotional hype wording across multiple distinct reviews."""
    artifact_flags = identify_extraction_artifacts(reviews)
    unique_reviews = [r for r, is_art in zip(reviews, artifact_flags) if not is_art and isinstance(r, dict)]
    n = len(unique_reviews)
    if n < min_samples:
        return {
            "signal_name": "repeated_promotional_wording",
            "value": None,
            "evidence": {
                "sample_size": n,
                "min_samples": min_samples,
                "reason": "Insufficient reviews for batch promotional wording analysis.",
                "insights": [],
                "note": "Unavailable promotional wording signal is not negative evidence.",
            },
            "availability": "unavailable",
        }

    phrase_to_reviews: dict[str, set[int]] = {}
    legit_promo_mentions = 0
    for idx, rev in enumerate(unique_reviews):
        text_lower = clean_text(str(rev.get("text", "")))
        if _LEGIT_PROMO_CONTEXT_RE.search(text_lower):
            legit_promo_mentions += 1
        for phrase in _PROMO_HYPE_PHRASES:
            if phrase in text_lower:
                phrase_to_reviews.setdefault(phrase, set()).add(idx)

    repeated_phrases = {
        phrase: len(r_indices)
        for phrase, r_indices in sorted(phrase_to_reviews.items())
        if len(r_indices) >= min_repeat_reviews
    }

    flagged_indices: set[int] = set()
    for phrase in repeated_phrases:
        flagged_indices.update(phrase_to_reviews[phrase])

    flagged_count = len(flagged_indices)
    flagged_ratio = flagged_count / float(n)
    penalty = min(1.0, flagged_ratio / max(ratio_threshold, 1e-6)) if repeated_phrases else 0.0
    score = round(float(np.clip(1.0 - penalty, 0.0, 1.0)), 4)

    insights: list[str] = []
    if repeated_phrases:
        top_phrases = ", ".join(f"'{p}'" for p in list(repeated_phrases.keys())[:3])
        insights.append(
            f"Repeated promotional wording across {flagged_count} reviews ({top_phrases})"
        )

    return {
        "signal_name": "repeated_promotional_wording",
        "value": score,
        "evidence": {
            "sample_size": n,
            "min_samples": min_samples,
            "flagged_review_count": flagged_count,
            "flagged_ratio": round(flagged_ratio, 4),
            "repeated_phrases": repeated_phrases,
            "legitimate_promotion_mentions": legit_promo_mentions,
            "insights": insights,
            "note": "Promotional phrasing or enthusiasm alone is not proof of deception.",
        },
        "availability": "available",
    }


def analyze_review_specificity(
    reviews: list[dict[str, Any]] | list[str],
    min_samples: int = MIN_REVIEWS_FOR_SPECIFICITY_SIGNAL,
) -> dict[str, Any]:
    """Evaluate review length and concrete product-related details across a batch."""
    if not reviews:
        return {
            "signal_name": "review_specificity",
            "value": None,
            "evidence": {
                "sample_size": 0,
                "min_samples": min_samples,
                "reason": "No reviews available for specificity analysis.",
                "insights": [],
                "note": "Short or unavailable reviews alone are not proof of deception.",
            },
            "availability": "unavailable",
        }

    texts = [
        str(r.get("text", "")) if isinstance(r, dict) else str(r)
        for r in reviews
    ]
    n = len(texts)
    if n < min_samples:
        return {
            "signal_name": "review_specificity",
            "value": None,
            "evidence": {
                "sample_size": n,
                "min_samples": min_samples,
                "reason": "Insufficient reviews for batch specificity analysis.",
                "insights": [],
                "note": "Short or unavailable reviews alone are not proof of deception.",
            },
            "availability": "unavailable",
        }

    word_counts = [len(t.split()) for t in texts]
    avg_words = float(np.mean(word_counts))
    digit_ratio = sum(1 for t in texts if any(c.isdigit() for c in t)) / float(n)
    unit_ratio = sum(1 for t in texts if _PRODUCT_DETAIL_UNIT_RE.search(t)) / float(n)

    attr_hits = 0
    balanced_hits = 0
    for t in texts:
        tokens = set(re.findall(r"[a-z]+", t.lower()))
        if tokens & _PRODUCT_ATTRIBUTE_TERMS:
            attr_hits += 1
        if tokens & _BALANCED_DETAIL_TERMS:
            balanced_hits += 1

    product_attribute_rate = attr_hits / float(n)
    balanced_detail_rate = balanced_hits / float(n)

    if avg_words >= 15.0:
        length_ratio = 1.0
    elif avg_words >= 8.0:
        length_ratio = 0.88 + 0.12 * ((avg_words - 8.0) / 7.0)
    elif avg_words >= 4.0:
        length_ratio = 0.75 + 0.13 * ((avg_words - 4.0) / 4.0)
    else:
        length_ratio = max(0.40, avg_words / 4.0)

    detail_signal = min(
        1.0,
        0.45 * max(digit_ratio, unit_ratio) + 0.40 * product_attribute_rate + 0.15 * balanced_detail_rate,
    )
    combined = 0.65 * length_ratio + 0.35 * detail_signal
    score = round(float(np.clip(combined, 0.0, 1.0)), 4)

    insights: list[str] = []
    if avg_words < 4.0 and product_attribute_rate < 0.25:
        insights.append(
            f"Reviews are unusually short on average ({int(round(avg_words))} words) with few product details"
        )

    return {
        "signal_name": "review_specificity",
        "value": score,
        "evidence": {
            "sample_size": n,
            "min_samples": min_samples,
            "avg_word_count": round(avg_words, 2),
            "digit_rate": round(digit_ratio, 4),
            "unit_detail_rate": round(unit_ratio, 4),
            "product_attribute_rate": round(product_attribute_rate, 4),
            "balanced_detail_rate": round(balanced_detail_rate, 4),
            "insights": insights,
            "note": "Short or concise reviews alone are not proof of deception.",
        },
        "availability": "available",
    }


def _compute_length_specificity_score(texts: list[str]) -> tuple[float, list[str]]:
    """Evaluate average review length and informational specificity (backward-compatible helper)."""
    if not texts:
        return 0.5, []
    sig = analyze_review_specificity(texts, min_samples=1)
    if sig["availability"] != "available" or sig["value"] is None:
        return 0.5, []
    return sig["value"], sig["evidence"]["insights"]


def normalize_bool_metadata(val: Any) -> Optional[bool]:
    """Normalize optional boolean metadata preserving None for unknown or malformed values."""
    if isinstance(val, bool):
        return val
    return None


def evaluate_seller_metadata(seller_info: Any) -> dict[str, Any]:
    """Evaluate seller metadata using only documented rating evidence.

    Never infers trustworthiness from seller name alone, and treats missing,
    out-of-range, boolean, or malformed values as unavailable.
    """
    if seller_info is None:
        return {
            "availability": "unavailable",
            "seller_confidence": None,
            "rating": None,
            "has_documented_evidence": False,
            "provenance": "unavailable_missing",
            "note": "Seller metadata not provided.",
        }

    rating: Optional[float] = None
    has_name_only = False
    malformed = False

    if isinstance(seller_info, bool):
        malformed = True
    elif isinstance(seller_info, (int, float)):
        num = float(seller_info)
        if np.isfinite(num) and 0.0 <= num <= 5.0:
            rating = num
        else:
            malformed = True
    elif isinstance(seller_info, dict):
        raw_val = seller_info.get("rating")
        if raw_val is None:
            raw_val = seller_info.get("seller_rating")
        if raw_val is None:
            name_val = seller_info.get("name")
            if isinstance(name_val, str) and name_val.strip():
                has_name_only = True
        elif isinstance(raw_val, bool):
            malformed = True
        else:
            try:
                num = float(raw_val)
                if np.isfinite(num) and 0.0 <= num <= 5.0:
                    rating = num
                else:
                    malformed = True
            except (ValueError, TypeError):
                malformed = True
    else:
        malformed = True

    if rating is not None:
        conf = round((rating / 5.0) * 100.0, 1)
        return {
            "availability": "available",
            "seller_confidence": conf,
            "rating": round(rating, 2),
            "has_documented_evidence": True,
            "provenance": "documented_seller_rating",
            "note": "Computed strictly from documented seller rating out of 5.0.",
        }

    if has_name_only:
        return {
            "availability": "unavailable",
            "seller_confidence": None,
            "rating": None,
            "has_documented_evidence": False,
            "provenance": "unavailable_name_only",
            "note": "Seller name alone is never used to infer trustworthiness.",
        }

    if malformed:
        return {
            "availability": "unavailable",
            "seller_confidence": None,
            "rating": None,
            "has_documented_evidence": False,
            "provenance": "unavailable_malformed",
            "note": "Seller metadata is malformed or out of bounds [0, 5].",
        }

    return {
        "availability": "unavailable",
        "seller_confidence": None,
        "rating": None,
        "has_documented_evidence": False,
        "provenance": "unavailable_missing",
        "note": "No documented seller rating available.",
    }


def _extract_seller_confidence(seller_info: Any) -> Optional[float]:
    """Compute seller confidence score (0-100) from documented seller rating out of 5."""
    return evaluate_seller_metadata(seller_info)["seller_confidence"]


def summarize_supporting_metadata(
    reviews: list[dict[str, Any]],
    seller_info: Any = None,
) -> dict[str, Any]:
    """Summarize true, false, and unknown metadata counts and provenance without personal data."""
    media_true = 0
    media_false = 0
    media_unknown = 0
    verified_true = 0
    verified_false = 0
    verified_unknown = 0

    for rev in reviews:
        if not isinstance(rev, dict):
            media_unknown += 1
            verified_unknown += 1
            continue

        hi = normalize_bool_metadata(rev.get("has_images"))
        hv = normalize_bool_metadata(rev.get("has_video"))
        if hi is True or hv is True:
            media_true += 1
        elif hi is False and hv is False:
            media_false += 1
        else:
            media_unknown += 1

        vp = normalize_bool_metadata(rev.get("verified_purchase"))
        if vp is True:
            verified_true += 1
        elif vp is False:
            verified_false += 1
        else:
            verified_unknown += 1

    verified_known = verified_true + verified_false
    verified_pct_of_known = (
        round((verified_true / float(verified_known)) * 100.0, 1)
        if verified_known > 0
        else None
    )

    seller_meta = evaluate_seller_metadata(seller_info)
    return {
        "media": {
            "true_count": media_true,
            "false_count": media_false,
            "unknown_count": media_unknown,
            "provenance": "review_dom_or_schema_media",
            "prob_multiplier_when_true": MEDIA_TRUST_PROB_MULTIPLIER,
        },
        "verified_purchase": {
            "true_count": verified_true,
            "false_count": verified_false,
            "unknown_count": verified_unknown,
            "verified_pct_of_known": verified_pct_of_known,
            "provenance": "platform_verified_badge",
            "prob_multiplier_when_true": VERIFIED_PURCHASE_PROB_MULTIPLIER,
        },
        "seller": seller_meta,
        "combined_prob_multiplier_floor": METADATA_MIN_COMBINED_PROB_MULTIPLIER,
        "note": "Absence or unknown status of media/verification is never treated as proof of deception.",
    }


def _compute_volume_risk(total: int) -> dict[str, Any]:
    """Evaluate review volume risk based on sample size.

    Args:
        total: Total number of reviews.

    Returns:
        Dict with keys 'is_risky', 'level', 'warning'.
    """
    if total < 5:
        return {
            "is_risky": True,
            "level": "High",
            "warning": "Very few reviews. High risk of fabricated ratings or insufficient track record.",
        }
    elif total < 10:
        return {
            "is_risky": True,
            "level": "Moderate",
            "warning": "Limited review sample size.",
        }
    else:
        return {
            "is_risky": False,
            "level": "Low",
            "warning": None,
        }


def compute_reliability(
    reviews: list[dict[str, Any]],
    results: list[dict[str, Any]],
    seller_info: Optional[Any] = None,
) -> dict[str, Any]:
    """Compute aggregate reliability score, label, and insights for a collection of reviews.

    Combines:
    - 45% share of non-suspicious reviews (confidence-weighted, media-boosted)
    - 20% near-duplicate penalty: pairwise cosine similarity on TF-IDF above 0.85
    - 15% rating-distribution skew: penalize J-shaped or all-5-star distributions (skipped if missing)
    - 10% review-burst penalty: many reviews on same day / short window (skipped if missing)
    - 10% average length/specificity of reviews

    Also computes:
    - Product genuineness score (0-100) and categorical label
    - Media review count and percentage
    - Review volume risk penalty
    - Seller confidence factor and review dissonance check

    Args:
        reviews: List of review dictionaries (with 'id', 'text', optional 'rating', 'date', 'has_images', 'has_video').
        results: List of per-review prediction dictionaries (with 'id', 'label', 'confidence').
        seller_info: Optional seller information (rating out of 5 or dict containing seller details).

    Returns:
        Dictionary with:
        {
            "reliability_score": int (0-100),
            "reliability_label": "High" | "Moderate" | "Low" | "Not enough data",
            "insights": list[str],
            "product_genuineness_score": float (0.0-100.0),
            "product_genuineness_label": "Likely Genuine" | "Moderate / Mixed" | "Potentially Deceptive / Risky",
            "media_review_count": int,
            "media_review_pct": float,
            "volume_risk": {"is_risky": bool, "level": str, "warning": Optional[str]},
            "seller_confidence": Optional[float]
        }
    """
    artifact_flags = identify_extraction_artifacts(reviews)
    unique_reviews = [r for r, is_art in zip(reviews, artifact_flags) if not is_art]
    unique_results = [
        res for idx, res in enumerate(results)
        if idx >= len(artifact_flags) or not artifact_flags[idx]
    ]

    total = len(unique_reviews)
    seller_confidence = _extract_seller_confidence(seller_info)
    volume_risk = _compute_volume_risk(total)

    if total == 0:
        empty_rating_sig = analyze_rating_distribution([])
        empty_burst_sig = analyze_review_bursts([])
        empty_promo_sig = analyze_repeated_promotional_wording([])
        empty_spec_sig = analyze_review_specificity([])
        empty_score_breakdown = compute_product_genuineness_score(
            model_authenticity_score=None,
            sample_size=0,
            near_duplicate_score=None,
            specificity_signal=empty_spec_sig,
            rating_distribution_signal=empty_rating_sig,
            review_bursts_signal=empty_burst_sig,
            rating_coverage_pct=0.0,
            date_coverage_pct=0.0,
        )
        return {
            "reliability_score": 0,
            "reliability_label": "Not enough data",
            "insights": ["No reviews provided to evaluate reliability."],
            "product_genuineness_score": empty_score_breakdown["score"],
            "product_genuineness_label": empty_score_breakdown["label"],
            "media_review_count": 0,
            "media_review_pct": 0.0,
            "volume_risk": volume_risk,
            "seller_confidence": seller_confidence,
            "near_duplicate_count": 0,
            "near_duplicate_groups": [],
            "near_duplicate_matches": [],
            "signals": {
                "rating_distribution": empty_rating_sig,
                "review_bursts": empty_burst_sig,
                "repeated_promotional_wording": empty_promo_sig,
                "review_specificity": empty_spec_sig,
            },
            "metadata_summary": summarize_supporting_metadata([], seller_info=seller_info),
            "product_score_breakdown": empty_score_breakdown,
        }

    texts = [str(r.get("text", "")) for r in unique_reviews]
    all_insights: list[str] = []

    # 1. Non-suspicious confidence-weighted share (45%)
    score_non_suspicious = _compute_non_suspicious_score(unique_results, unique_reviews)

    # 2. Near-duplicate penalty (20%)
    dup_report = detect_near_duplicates(unique_reviews)
    score_near_dup = dup_report["near_duplicate_score"]
    all_insights.extend(dup_report["insights"])

    # 3. Rating distribution skew (15%, unavailable if < min_samples)
    rating_sig = analyze_rating_distribution(unique_reviews)
    score_rating = rating_sig["value"] if rating_sig["availability"] == "available" else None
    all_insights.extend(rating_sig["evidence"]["insights"])

    # 4. Review burst penalty (10%, unavailable if < min_samples valid dates)
    burst_sig = analyze_review_bursts(unique_reviews)
    score_burst = burst_sig["value"] if burst_sig["availability"] == "available" else None
    all_insights.extend(burst_sig["evidence"]["insights"])

    # 5. Repeated promotional wording signal
    promo_sig = analyze_repeated_promotional_wording(unique_reviews)
    all_insights.extend(promo_sig["evidence"]["insights"])

    # 6. Length and product-detail specificity (10%)
    spec_sig = analyze_review_specificity(unique_reviews)
    if spec_sig["availability"] == "available" and spec_sig["value"] is not None:
        score_length = spec_sig["value"]
        all_insights.extend(spec_sig["evidence"]["insights"])
    else:
        score_length, length_insights = _compute_length_specificity_score(texts)
        all_insights.extend(length_insights)

    # Assemble active weights and normalize
    active_weights: list[float] = [
        RELIABILITY_WEIGHT_NON_SUSPICIOUS,
        RELIABILITY_WEIGHT_NEAR_DUPLICATE,
        RELIABILITY_WEIGHT_LENGTH_SPECIFICITY,
    ]
    active_scores: list[float] = [
        score_non_suspicious,
        score_near_dup,
        score_length,
    ]

    if score_rating is not None:
        active_weights.append(RELIABILITY_WEIGHT_RATING_SKEW)
        active_scores.append(score_rating)

    if score_burst is not None:
        active_weights.append(RELIABILITY_WEIGHT_REVIEW_BURST)
        active_scores.append(score_burst)

    total_weight = sum(active_weights)
    if total_weight > 0:
        weighted_score = sum(s * w for s, w in zip(active_scores, active_weights)) / total_weight
    else:
        weighted_score = 0.5

    reliability_score = int(round(np.clip(weighted_score * 100.0, 0.0, 100.0)))

    # Compute media review statistics and product genuineness
    media_review_count = 0
    results_by_id = {str(res.get("id", "")): res for res in unique_results}
    review_genuineness_scores: list[float] = []
    review_weights: list[float] = []

    for idx, rev in enumerate(unique_reviews):
        rev_id = str(rev.get("id", f"r{idx + 1}"))
        res = results_by_id.get(rev_id, unique_results[idx] if idx < len(unique_results) else {})

        hi = normalize_bool_metadata(rev.get("has_images"))
        hv = normalize_bool_metadata(rev.get("has_video"))
        vp = normalize_bool_metadata(rev.get("verified_purchase"))
        has_media = (hi is True) or (hv is True)
        is_verified = vp is True
        if has_media:
            media_review_count += 1

        # Determine deceptive probability
        raw_conf = res.get("confidence")
        conf_val = float(raw_conf) if raw_conf is not None else 0.5
        if "p_deceptive" in res and res["p_deceptive"] is not None:
            p_dec = float(res["p_deceptive"])
        elif res.get("label") == "genuine":
            p_dec = 1.0 - conf_val
        elif res.get("label") in ("suspicious", "deceptive"):
            p_dec = conf_val
        else:
            p_dec = 0.5
        p_dec = max(0.0, min(1.0, p_dec))

        # Indian consumer pattern adjustment: concise, natural short reviews (2-25 words)
        # without bot spam or all-caps markers receive an authenticity trust boost
        rev_text = str(rev.get("text", "")).strip()
        word_count = len(rev_text.split())
        text_lower = rev_text.lower()
        has_hype_spam = any(
            spam in text_lower
            for spam in ["wow wow", "buy buy", "must buy must buy", "best ever best ever", "100% recommend"]
        )
        is_all_caps = len(rev_text) > 6 and rev_text.isupper()
        is_concise_sweet = (2 <= word_count <= 25) and not has_hype_spam and not is_all_caps

        if is_concise_sweet and res.get("label") != "suspicious":
            # Notch up trust level for short and sweet reviews (20% reduction in deceptive prob)
            p_dec = max(0.0, p_dec * 0.80)

        # Bounded weak metadata multipliers (only when explicitly True; False/None get 1.0)
        mult = 1.0
        if has_media:
            mult *= MEDIA_TRUST_PROB_MULTIPLIER
        if is_verified:
            mult *= VERIFIED_PURCHASE_PROB_MULTIPLIER
        mult = max(METADATA_MIN_COMBINED_PROB_MULTIPLIER, mult)

        p_dec_adj = p_dec * mult
        w = MEDIA_REVIEW_WEIGHT if has_media else 1.0

        genuineness = 1.0 - p_dec_adj
        review_genuineness_scores.append(genuineness)
        review_weights.append(w)

    media_review_pct = round((media_review_count / float(total)) * 100.0, 1)

    # Product Genuineness Score (0-100 multi-factor heuristic composite)
    total_weights = sum(review_weights)
    weighted_gen = (
        sum(w * g for w, g in zip(review_weights, review_genuineness_scores)) / total_weights
        if total_weights > 0
        else None
    )
    rating_coverage_pct = round(
        (rating_sig["evidence"].get("sample_size", 0) / float(total)) * 100.0,
        1,
    )
    date_coverage_pct = round(
        (burst_sig["evidence"].get("sample_size", 0) / float(total)) * 100.0,
        1,
    )
    product_score_breakdown = compute_product_genuineness_score(
        model_authenticity_score=weighted_gen,
        sample_size=total,
        near_duplicate_score=score_near_dup,
        specificity_signal=spec_sig,
        rating_distribution_signal=rating_sig,
        review_bursts_signal=burst_sig,
        rating_coverage_pct=rating_coverage_pct,
        date_coverage_pct=date_coverage_pct,
    )
    product_genuineness_score = product_score_breakdown["score"]
    product_genuineness_label = product_score_breakdown["label"]

    # Volume Risk Warning
    if volume_risk["warning"] and volume_risk["warning"] not in all_insights:
        all_insights.append(volume_risk["warning"])

    # Determine label
    if total < MIN_REVIEWS_FOR_RELIABILITY:
        reliability_label = "Not enough data"
        all_insights.append(
            f"Fewer than {MIN_REVIEWS_FOR_RELIABILITY} reviews analyzed (minimum {MIN_REVIEWS_FOR_RELIABILITY} required for reliability label)."
        )
    elif reliability_score >= RELIABILITY_HIGH_THRESHOLD:
        reliability_label = "High"
    elif reliability_score >= RELIABILITY_MODERATE_THRESHOLD:
        reliability_label = "Moderate"
    else:
        reliability_label = "Low"

    # Check seller confidence dissonance
    if seller_confidence is not None:
        valid_ratings = []
        for r in reviews:
            val = r.get("rating")
            if val is not None:
                try:
                    num = float(val)
                    if 1.0 <= num <= 5.0:
                        valid_ratings.append(num)
                except (ValueError, TypeError):
                    pass
        avg_rating = float(np.mean(valid_ratings)) if valid_ratings else None

        # Low seller rating (< 60.0 / 3.0 out of 5) contrasting with high praise
        if seller_confidence < 60.0:
            has_high_praise = (
                (avg_rating is not None and avg_rating >= 4.0)
                or (product_genuineness_score is not None and product_genuineness_score >= 70.0)
            )
            if has_high_praise:
                seller_stars = f"{seller_confidence / 20.0:.1f}"
                all_insights.append(
                    f"Seller dissonance detected: poor seller rating ({seller_stars}/5) "
                    f"conflicts sharply with high review praise."
                )

    metadata_summary = summarize_supporting_metadata(unique_reviews, seller_info=seller_info)

    return {
        "reliability_score": reliability_score,
        "reliability_label": reliability_label,
        "insights": all_insights,
        "product_genuineness_score": product_genuineness_score,
        "product_genuineness_label": product_genuineness_label,
        "media_review_count": media_review_count,
        "media_review_pct": media_review_pct,
        "volume_risk": volume_risk,
        "seller_confidence": seller_confidence,
        "near_duplicate_count": dup_report["duplicate_review_count"],
        "near_duplicate_groups": dup_report["groups"],
        "near_duplicate_matches": dup_report["matches"],
        "signals": {
            "rating_distribution": rating_sig,
            "review_bursts": burst_sig,
            "repeated_promotional_wording": promo_sig,
            "review_specificity": spec_sig,
        },
        "metadata_summary": metadata_summary,
        "product_score_breakdown": product_score_breakdown,
    }
