"""Pydantic data models and validation schemas for the ReviewLens REST API.

Defines request and response structures matching PRD.md Section 9 specification,
including review-level inputs/outputs, aggregate product reliability summaries,
and service health check payloads.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator


class ReviewIn(BaseModel):
    """Input payload schema for an individual product review."""

    id: Optional[str] = Field(
        default=None,
        max_length=128,
        description="Optional client-assigned review identifier. If omitted, the server generates one.",
    )
    text: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Review text body (must contain between 1 and 5000 characters).",
    )
    rating: Optional[float] = Field(
        default=None,
        ge=1.0,
        le=5.0,
        description="Optional star rating given by the reviewer (1 to 5).",
    )
    date: Optional[str] = Field(
        default=None,
        max_length=64,
        description="Optional ISO 8601 date string when review was posted (e.g. '2026-10-01').",
    )
    has_images: Optional[bool] = Field(
        default=None,
        description="Optional flag indicating whether review includes customer photos (null if unknown).",
    )
    has_video: Optional[bool] = Field(
        default=None,
        description="Optional flag indicating whether review includes customer video (null if unknown).",
    )
    verified_purchase: Optional[bool] = Field(
        default=None,
        description="Optional flag indicating whether review is from a verified/certified buyer (null if unknown).",
    )

    @field_validator("text")
    @classmethod
    def validate_non_empty_text(cls, v: str) -> str:
        """Ensure review text is not solely whitespace.

        Args:
            v: Input review text.

        Returns:
            Validated string.

        Raises:
            ValueError: If string is empty or contains only whitespace.
        """
        if not v.strip():
            raise ValueError("Review text cannot be empty or purely whitespace.")
        return v

    @field_validator("date")
    @classmethod
    def validate_iso_date(cls, v: Optional[str]) -> Optional[str]:
        """Validate that date is a valid ISO format string if provided.

        Args:
            v: Optional input date string.

        Returns:
            Validated ISO date string or None.

        Raises:
            ValueError: If date string cannot be parsed as ISO 8601 format.
        """
        if v is None:
            return None
        clean_v = v.strip()
        if not clean_v:
            return None
        try:
            datetime.fromisoformat(clean_v.replace("Z", "+00:00"))
        except Exception as exc:
            raise ValueError(
                f"Invalid date format: '{v}'. Expected ISO 8601 format (e.g. 'YYYY-MM-DD' or 'YYYY-MM-DDTHH:MM:SS')."
            ) from exc
        return clean_v


class AnalyzeRequest(BaseModel):
    """Request payload schema for review deception analysis."""

    page_url: Optional[str] = Field(
        default=None,
        max_length=2048,
        description="Optional URL of the product page being analyzed.",
    )
    reviews: List[ReviewIn] = Field(
        ...,
        min_length=1,
        max_length=200,
        description="List of 1 to 200 product reviews to analyze.",
    )
    seller_info: Optional[Any] = Field(
        default=None,
        description="Optional seller rating out of 5 or seller metadata dict.",
    )
    available_total: Optional[int] = Field(
        default=None,
        ge=0,
        le=10_000_000,
        description="Optional total number of reviews advertised on the product page, if known.",
    )

    @field_validator("seller_info")
    @classmethod
    def validate_seller_info_bounds(cls, v: Any) -> Any:
        """Bound seller_info size/type to prevent arbitrary oversized metadata payloads."""
        if v is None or isinstance(v, (int, float)):
            return v
        if isinstance(v, str):
            if len(v) > 512:
                raise ValueError("seller_info string exceeds maximum length of 512 characters.")
            return v
        if isinstance(v, dict):
            if len(v) > 20:
                raise ValueError("seller_info dictionary cannot exceed 20 keys.")
            for k, val in v.items():
                if not isinstance(k, str) or len(k) > 64:
                    raise ValueError("seller_info keys must be strings <= 64 characters.")
                if isinstance(val, str) and len(val) > 512:
                    raise ValueError("seller_info string values cannot exceed 512 characters.")
            return v
        raise ValueError("seller_info must be a number, string, object, or null.")


class ReasonOut(BaseModel):
    """Explainability rationale explaining why a review was classified or flagged."""

    type: str = Field(
        ...,
        description="Category of indicator: 'language', 'style', 'pattern', or 'media'.",
    )
    text: str = Field(
        ...,
        description="Human-readable explanation of the detected indicator.",
    )
    reason_code: Optional[str] = Field(
        default=None,
        description="Stable deterministic identifier for the explanation rationale.",
    )
    evidence_source: Optional[str] = Field(
        default=None,
        description="Provenance category: 'model_attribution', 'observed_style_heuristic', 'uncertainty_gate', or 'observed_metadata'.",
    )
    attribution_available: Optional[bool] = Field(
        default=None,
        description="Whether linear/surrogate feature attribution was available for model-based reasons.",
    )


class ReviewResult(BaseModel):
    """Prediction result and explainability metadata for an individual review."""

    id: str = Field(
        ...,
        description="Review identifier matching input or auto-generated by the server.",
    )
    label: str = Field(
        ...,
        description="Classification outcome: 'suspicious', 'genuine', or 'uncertain'.",
    )
    predicted_class: Optional[str] = Field(
        default=None,
        description="Underlying predicted class ('suspicious', 'genuine', or 'unknown') prior to uncertainty gating.",
    )
    confidence: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Confidence score between 0.0 and 1.0, or null when probability calibration is unavailable.",
    )
    uncertainty_reason: Optional[str] = Field(
        default=None,
        description="Reason code when label is 'uncertain' (e.g., 'borderline_probability', 'short_text', 'out_of_domain_text', 'empty_or_invalid_text', 'calibration_unavailable').",
    )
    calibration_status: Optional[str] = Field(
        default=None,
        description="Probability calibration status: 'calibrated', 'uncalibrated', or 'unavailable'.",
    )
    model_version: Optional[str] = Field(
        default=None,
        description="Model version used for the prediction.",
    )
    feature_attribution_status: Optional[str] = Field(
        default=None,
        description="Model feature attribution availability: 'available' or 'unavailable'.",
    )
    reasons: List[ReasonOut] = Field(
        default_factory=list,
        description="List of explainability rationale items for the classification.",
    )


class Summary(BaseModel):
    """Aggregate product-level reliability summary across all analyzed reviews."""

    total: int = Field(
        ...,
        ge=0,
        description="Total number of unique usable reviews analyzed.",
    )
    analyzed_count: int = Field(
        default=0,
        ge=0,
        description="Count of unique usable reviews included in scoring.",
    )
    excluded_count: int = Field(
        default=0,
        ge=0,
        description="Count of duplicate extraction artifacts and invalid review entries excluded.",
    )
    available_total: Optional[int] = Field(
        default=None,
        ge=0,
        description="Total advertised review count on the product page, if known.",
    )
    suspicious_count: int = Field(
        ...,
        ge=0,
        description="Number of reviews classified as suspicious.",
    )
    suspicious_pct: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Percentage of reviews classified as suspicious.",
    )
    reliability_score: int = Field(
        ...,
        ge=0,
        le=100,
        description="Product reliability score from 0 to 100.",
    )
    reliability_label: str = Field(
        ...,
        description="Categorical grade: 'High', 'Moderate', 'Low', or 'Not enough data'.",
    )
    insights: List[str] = Field(
        default_factory=list,
        description="List of human-readable insights explaining the reliability score.",
    )
    product_genuineness_score: Optional[float] = Field(
        default=None,
        description="Heuristic 0-100 composite score of observed review reliability (not a probability of product authenticity); None when unavailable.",
    )
    product_genuineness_label: Optional[str] = Field(
        default=None,
        description="Categorical genuineness grade: 'Likely Genuine', 'Moderate / Mixed', 'Potentially Deceptive / Risky', or 'Unavailable'.",
    )
    media_review_count: Optional[int] = Field(
        default=0,
        description="Count of reviews with attached customer images or video.",
    )
    media_review_pct: Optional[float] = Field(
        default=0.0,
        description="Percentage of reviews with attached customer images or video.",
    )
    volume_risk: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Review volume risk assessment dictionary.",
    )
    seller_confidence: Optional[float] = Field(
        default=None,
        description="Seller confidence score (0-100) if seller information was provided.",
    )
    near_duplicate_count: Optional[int] = Field(
        default=0,
        ge=0,
        description="Number of unique reviews involved in detected near-duplicate or exact-duplicate groups.",
    )
    near_duplicate_groups: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="Connected duplicate groups with group_id, review_ids, max_similarity, and match_type.",
    )
    near_duplicate_matches: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="Matched duplicate pairs with review_id, matched_review_id, similarity, match_type, and duplicate_group.",
    )
    signals: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Structured explainable batch signals (rating_distribution, review_bursts, repeated_promotional_wording, review_specificity).",
    )
    metadata_summary: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Supporting metadata summary and provenance (media, verified_purchase, seller).",
    )
    product_score_breakdown: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Multi-factor heuristic scoring breakdown including component values, weights, coverage, caps, sample_size, and scoring_version.",
    )
    summary_explanations: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="Structured deterministic product summary explanations with stable reason_code, category, evidence_source, and readable text.",
    )


class AnalyzeResponse(BaseModel):
    """Response payload schema for review deception analysis matching PRD Section 9."""

    results: List[ReviewResult] = Field(
        ...,
        description="Individual review evaluation results and explainability reasons.",
    )
    summary: Summary = Field(
        ...,
        description="Aggregate summary and reliability metrics.",
    )
    processing_ms: float = Field(
        default=0.0,
        ge=0.0,
        description="Server-side processing time in milliseconds.",
    )


class HealthResponse(BaseModel):
    """Response payload for the service health check endpoint."""

    status: str = Field(
        default="ok",
        description="Service health status indicator ('ok' when model is loaded, 'degraded' otherwise).",
    )
    model_version: str = Field(
        ...,
        description="Currently loaded model version string.",
    )
    model_loaded: bool = Field(
        default=True,
        description="Whether the ML pipeline artifact is loaded in memory.",
    )
    environment: str = Field(
        default="development",
        description="Active backend environment mode ('development' or 'production').",
    )
    model_artifact_bytes: Optional[int] = Field(
        default=None,
        description="Size in bytes of the loaded model artifact file on disk, if available.",
    )
