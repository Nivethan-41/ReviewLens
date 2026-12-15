"""Inference module for running end-to-end review predictions and reliability scoring.

Provides the ModelService class for thread-safe batch and individual review analysis,
producing API-compliant results and summaries according to the PRD specification.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional

import joblib
from sklearn.pipeline import Pipeline

from ml.config import (
    MAX_REVIEW_TEXT_LENGTH,
    MAX_REVIEWS_PER_CALL,
    MIN_CHARS_FOR_CONFIDENT_PREDICTION,
    MIN_WORDS_FOR_CONFIDENT_PREDICTION,
    MODEL_PATH,
    UNCERTAIN_LOWER,
    UNCERTAIN_UPPER,
)
from ml.explain import (
    _extract_word_vocabulary,
    check_feature_attribution_support,
    classify_probability,
    classify_with_uncertainty,
    explain_review,
    inspect_calibration_status,
    prepare_language_explain_context,
)
from ml.reliability import (
    compute_reliability,
    identify_extraction_artifacts,
    normalize_bool_metadata,
)

logger = logging.getLogger(__name__)

# 10 diverse sample reviews for demonstration and sanity checking
DEMO_REVIEWS: list[dict[str, Any]] = [
    {
        "id": "r1",
        "text": "I bought this coffee maker 3 months ago. It brews quickly in under 4 minutes and the temperature is consistently around 195 degrees. Solid construction and easy to clean.",
        "rating": 5,
        "date": "2026-08-15",
    },
    {
        "id": "r2",
        "text": "AMAZING PRODUCT!! BEST PURCHASE EVER!! 100% RECOMMEND TO EVERYONE DO NOT HESITATE BUY IT NOW WOW WOW WOW!!!",
        "rating": 5,
        "date": "2026-10-01",
    },
    {
        "id": "r3",
        "text": "AMAZING PRODUCT!! BEST PURCHASE EVER!! 100% RECOMMEND TO EVERYONE DO NOT HESITATE BUY IT NOW WOW WOW WOW!!!",
        "rating": 5,
        "date": "2026-10-01",
    },
    {
        "id": "r4",
        "text": "Good headphones for the price. The noise cancellation works fine in an office setting, though bass could be a bit punchier. Battery lasts around 18 hours.",
        "rating": 4,
        "date": "2026-09-02",
    },
    {
        "id": "r5",
        "text": "Terrible customer support. The package arrived with a dented box and the left earbud stopped charging after 2 days. Had to return it.",
        "rating": 1,
        "date": "2026-09-10",
    },
    {
        "id": "r6",
        "text": "AMAZING PRODUCT!! BEST PURCHASE EVER!! 100% RECOMMEND TO EVERYONE DO NOT HESITATE BUY IT NOW WOW WOW WOW!!!",
        "rating": 5,
        "date": "2026-10-01",
    },
    {
        "id": "r7",
        "text": "Decent fit for my 15-inch laptop. Zipper feels a bit stiff initially but loosened up after a week. Water resistance handled light rain without issues.",
        "rating": 4,
        "date": "2026-08-20",
    },
    {
        "id": "r8",
        "text": "INCREDIBLE QUALITY TOP NOTCH FIVE STARS BEST THING EVER BUY BUY BUY!!!",
        "rating": 5,
        "date": "2026-10-01",
    },
    {
        "id": "r9",
        "text": "Works as described. Nothing spectacular, just does the job properly. Good value for $25.",
        "rating": 3,
        "date": "2026-08-28",
    },
    {
        "id": "r10",
        "text": "The display is crisp with 144Hz refresh rate, but colors need calibration out of the box. Used for 2 weeks for both gaming and video editing.",
        "rating": 4,
        "date": "2026-09-14",
    },
]


def sort_for_user_inspection(
    results: list[dict[str, Any]],
    reviews: Optional[list[dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Sort review results for user inspection, prioritizing media-rich reviews.

    Media-rich reviews (with customer images or video) appear first, followed by text-only
    reviews. Within each group, suspicious reviews appear first, ordered by confidence descending.

    Args:
        results: List of prediction result dictionaries.
        reviews: Optional list of review dictionaries to check for media presence.

    Returns:
        New sorted list of result dictionaries.
    """
    media_ids: set[str] = set()
    if reviews:
        for r in reviews:
            if bool(r.get("has_images") or r.get("has_video")):
                media_ids.add(str(r.get("id", "")))

    def _sort_key(item: dict[str, Any]) -> tuple[int, int, float]:
        item_id = str(item.get("id", ""))
        has_media = item_id in media_ids or any(
            isinstance(rsn, dict) and rsn.get("type") == "media"
            for rsn in item.get("reasons", [])
        )
        is_suspicious = 1 if item.get("label") == "suspicious" else 0
        conf = float(item.get("confidence") or 0.0)
        return (1 if has_media else 0, is_suspicious, conf)

    return sorted(results, key=_sort_key, reverse=True)


class ModelService:
    """Thread-safe inference service for ReviewLens.

    Loads the trained model bundle artifact once upon instantiation and exposes
    the `analyze()` method for evaluating sets of reviews.
    """

    sort_for_inspection = staticmethod(sort_for_user_inspection)
    sort_for_user_inspection = staticmethod(sort_for_user_inspection)

    def __init__(self, model_path: Path | str = MODEL_PATH) -> None:
        """Initialize ModelService and load the trained pipeline artifact.

        Args:
            model_path: Path to serialized model artifact (.joblib). Defaults to MODEL_PATH.

        Raises:
            FileNotFoundError: If model artifact is missing from disk.
            RuntimeError: If model artifact fails to load.
        """
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at '{self.model_path}'. "
                "Please run model training first (e.g. `python -m ml.train` or `make train`)."
            )

        try:
            logger.info("Loading model artifact from %s", self.model_path)
            self.pipeline: Pipeline = joblib.load(self.model_path)
        except Exception as e:
            raise RuntimeError(f"Failed to load model artifact from '{self.model_path}': {e}") from e

        cal_info = inspect_calibration_status(self.pipeline)
        self._cal_info: dict[str, Any] = cal_info
        self.calibration_status: str = cal_info["calibration_status"]
        self.model_version: str = cal_info["model_version"]
        self._word_vocab: Optional[set[str]] = _extract_word_vocabulary(self.pipeline)
        self._attr_supported: bool = check_feature_attribution_support(self.pipeline)
        try:
            self._lang_explain_ctx: Optional[dict[str, Any]] = prepare_language_explain_context(self.pipeline)
        except Exception:
            self._lang_explain_ctx = None
        self._lock = threading.Lock()

    def analyze(
        self,
        reviews: list[dict[str, Any]],
        seller_info: Optional[Any] = None,
        sort_for_inspection: bool = False,
        threshold_lower: float = UNCERTAIN_LOWER,
        threshold_upper: float = UNCERTAIN_UPPER,
        min_words: int = MIN_WORDS_FOR_CONFIDENT_PREDICTION,
        min_chars: int = MIN_CHARS_FOR_CONFIDENT_PREDICTION,
        available_total: Optional[int] = None,
    ) -> dict[str, Any]:
        """Analyze a collection of reviews and produce prediction results with summary.

        Validates input reviews, generates missing IDs, truncates overly long texts,
        predicts deceptive probabilities, extracts explainability reasons,
        computes product-level reliability, and returns the response structure
        matching PRD.md Section 9 API contract.

        Args:
            reviews: List of review dictionaries containing 'text', and optional 'id',
                     'rating', 'date', 'has_images', and 'has_video'.
            seller_info: Optional seller information or rating out of 5 for seller confidence.
            sort_for_inspection: If True, prioritizes media-rich reviews in results ordering.

        Returns:
            Dictionary matching API contract:
            {
                "results": [
                    {
                        "id": str,
                        "label": "suspicious" | "genuine" | "uncertain",
                        "confidence": float,
                        "reasons": [{"type": str, "text": str}]
                    }
                ],
                "summary": {
                    "total": int,
                    "suspicious_count": int,
                    "suspicious_pct": float,
                    "reliability_score": int,
                    "reliability_label": str,
                    "insights": list[str],
                    "product_genuineness_score": float,
                    "product_genuineness_label": str,
                    "media_review_count": int,
                    "media_review_pct": float,
                    "volume_risk": dict,
                    "seller_confidence": Optional[float]
                }
            }

        Raises:
            TypeError: If input is not a list or an item is not a dictionary.
            ValueError: If reviews exceed max allowed limit or any review has empty text.
        """
        if not isinstance(reviews, list):
            raise TypeError(f"Input 'reviews' must be a list, got {type(reviews).__name__}")

        if len(reviews) > MAX_REVIEWS_PER_CALL:
            raise ValueError(
                f"Batch size of {len(reviews)} reviews exceeds the maximum limit of {MAX_REVIEWS_PER_CALL} reviews per call."
            )

        if not reviews:
            reliability = compute_reliability(
                [],
                [],
                seller_info=seller_info,
                available_total=available_total,
            )
            return {
                "results": [],
                "summary": {
                    "total": 0,
                    "analyzed_count": reliability["analyzed_count"],
                    "excluded_count": reliability["excluded_count"],
                    "available_total": reliability["available_total"],
                    "suspicious_count": 0,
                    "suspicious_pct": 0.0,
                    "reliability_score": reliability["reliability_score"],
                    "reliability_label": reliability["reliability_label"],
                    "insights": reliability["insights"],
                    "product_genuineness_score": reliability["product_genuineness_score"],
                    "product_genuineness_label": reliability["product_genuineness_label"],
                    "media_review_count": reliability["media_review_count"],
                    "media_review_pct": reliability["media_review_pct"],
                    "volume_risk": reliability["volume_risk"],
                    "seller_confidence": reliability["seller_confidence"],
                    "near_duplicate_count": reliability["near_duplicate_count"],
                    "near_duplicate_groups": reliability["near_duplicate_groups"],
                    "near_duplicate_matches": reliability["near_duplicate_matches"],
                    "signals": reliability["signals"],
                    "metadata_summary": reliability["metadata_summary"],
                    "product_score_breakdown": reliability["product_score_breakdown"],
                    "summary_explanations": reliability["summary_explanations"],
                },
            }

        artifact_flags = identify_extraction_artifacts(reviews)
        cleaned_reviews: list[dict[str, Any]] = []
        for idx, rev in enumerate(reviews):
            if not isinstance(rev, dict):
                raise TypeError(f"Review at index {idx} must be a dictionary, got {type(rev).__name__}")

            raw_id = rev.get("id")
            if raw_id is not None and str(raw_id).strip():
                review_id = str(raw_id).strip()
            else:
                review_id = f"r{idx + 1}"

            raw_text = rev.get("text")
            if raw_text is None or not isinstance(raw_text, str) or not raw_text.strip():
                raise ValueError(f"Review '{review_id}' contains empty or missing text.")

            clean_text = raw_text.strip()
            if len(clean_text) > MAX_REVIEW_TEXT_LENGTH:
                clean_text = clean_text[:MAX_REVIEW_TEXT_LENGTH]

            cleaned_item = dict(rev)
            cleaned_item["id"] = review_id
            cleaned_item["text"] = clean_text
            cleaned_item["has_images"] = normalize_bool_metadata(rev.get("has_images"))
            cleaned_item["has_video"] = normalize_bool_metadata(rev.get("has_video"))
            cleaned_item["verified_purchase"] = normalize_bool_metadata(rev.get("verified_purchase"))
            cleaned_item["is_extraction_artifact"] = bool(artifact_flags[idx])
            cleaned_reviews.append(cleaned_item)

        # Single-pass batch feature extraction + prediction (avoids re-vectorizing per review in explain_review)
        texts = [r["text"] for r in cleaned_reviews]
        X_batch: Optional[Any] = None
        with self._lock:
            named_steps = getattr(self.pipeline, "named_steps", None)
            feature_step = named_steps.get("features") if isinstance(named_steps, dict) else None
            clf_step = named_steps.get("classifier") if isinstance(named_steps, dict) else None
            if feature_step is not None and clf_step is not None:
                X_batch = feature_step.transform(texts)
                has_proba = hasattr(clf_step, "predict_proba")
                if has_proba:
                    probs = clf_step.predict_proba(X_batch)
                    raw_preds = None
                else:
                    probs = None
                    raw_preds = clf_step.predict(X_batch)
            else:
                has_proba = hasattr(self.pipeline, "predict_proba")
                if has_proba:
                    probs = self.pipeline.predict_proba(texts)
                    raw_preds = None
                else:
                    probs = None
                    raw_preds = self.pipeline.predict(texts)

        attr_supported = self._attr_supported
        feature_attribution_status = "available" if attr_supported else "unavailable"
        cal_info = self._cal_info
        word_vocab = self._word_vocab
        lang_ctx = self._lang_explain_ctx

        results: list[dict[str, Any]] = []
        for idx, cleaned_item in enumerate(cleaned_reviews):
            p_deceptive: Optional[float] = None
            predicted_raw: Optional[int] = None
            if probs is not None:
                p_deceptive = float(probs[idx][1]) if probs.shape[1] > 1 else float(probs[idx][0])
            elif raw_preds is not None:
                predicted_raw = int(raw_preds[idx])

            cls_info = classify_with_uncertainty(
                text=cleaned_item["text"],
                p_deceptive=p_deceptive,
                model_bundle=self.pipeline,
                predicted_raw=predicted_raw,
                threshold_lower=threshold_lower,
                threshold_upper=threshold_upper,
                deceptive_label="suspicious",
                genuine_label="genuine",
                uncertain_label="uncertain",
                min_words=min_words,
                min_chars=min_chars,
                precomputed_vocab=word_vocab,
                precomputed_cal_info=cal_info,
            )

            x_row = X_batch[idx] if X_batch is not None else None
            raw_reasons = explain_review(
                cleaned_item["text"],
                self.pipeline,
                top_k=3,
                has_images=cleaned_item["has_images"],
                has_video=cleaned_item["has_video"],
                verified_purchase=cleaned_item["verified_purchase"],
                precomputed_cls=cls_info,
                precomputed_x_row=x_row,
                precomputed_context=lang_ctx,
            )

            reasons = [
                {
                    "type": reas["type"],
                    "text": reas["text"],
                    "reason_code": reas.get("reason_code"),
                    "evidence_source": reas.get("evidence_source"),
                    "attribution_available": reas.get("attribution_available"),
                }
                for reas in raw_reasons
            ]

            results.append({
                "id": cleaned_item["id"],
                "label": cls_info["label"],
                "predicted_class": cls_info["predicted_class"],
                "confidence": cls_info["confidence"],
                "uncertainty_reason": cls_info["uncertainty_reason"],
                "calibration_status": cls_info["calibration_status"],
                "model_version": cls_info["model_version"],
                "feature_attribution_status": feature_attribution_status,
                "reasons": reasons,
            })

        reliability = compute_reliability(
            cleaned_reviews,
            results,
            seller_info=seller_info,
            available_total=available_total,
        )
        usable_results = [
            res
            for res, item, is_art in zip(results, cleaned_reviews, artifact_flags)
            if not is_art
            and not bool(item.get("is_invalid", False))
            and res.get("uncertainty_reason") != "empty_or_invalid_text"
        ]
        total = reliability["analyzed_count"]
        suspicious_count = sum(1 for res in usable_results if res["label"] == "suspicious")
        suspicious_pct = round((suspicious_count / float(total)) * 100.0, 1) if total > 0 else 0.0

        summary = {
            "total": total,
            "analyzed_count": reliability["analyzed_count"],
            "excluded_count": reliability["excluded_count"],
            "available_total": reliability["available_total"],
            "suspicious_count": suspicious_count,
            "suspicious_pct": suspicious_pct,
            "reliability_score": reliability["reliability_score"],
            "reliability_label": reliability["reliability_label"],
            "insights": reliability["insights"],
            "product_genuineness_score": reliability["product_genuineness_score"],
            "product_genuineness_label": reliability["product_genuineness_label"],
            "media_review_count": reliability["media_review_count"],
            "media_review_pct": reliability["media_review_pct"],
            "volume_risk": reliability["volume_risk"],
            "seller_confidence": reliability["seller_confidence"],
            "near_duplicate_count": reliability["near_duplicate_count"],
            "near_duplicate_groups": reliability["near_duplicate_groups"],
            "near_duplicate_matches": reliability["near_duplicate_matches"],
            "signals": reliability["signals"],
            "metadata_summary": reliability["metadata_summary"],
            "product_score_breakdown": reliability["product_score_breakdown"],
            "summary_explanations": reliability["summary_explanations"],
        }

        if sort_for_inspection:
            results = sort_for_user_inspection(results, cleaned_reviews)

        return {
            "results": results,
            "summary": summary,
        }


def main() -> None:
    """CLI entrypoint for running demo inference."""
    parser = argparse.ArgumentParser(description="ReviewLens Inference Service")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Analyze 10 hard-coded sample reviews and print the resulting JSON.",
    )
    args = parser.parse_args()

    if args.demo:
        service = ModelService()
        output = service.analyze(DEMO_REVIEWS)
        print(json.dumps(output, indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
