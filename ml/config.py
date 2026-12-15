"""Configuration module for ReviewLens.

Defines project-wide constants, filesystem paths, random seeds,
model hyperparameters, and helper utilities.
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import nltk

# Project Root and Directory Paths
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

TRAIN_DATA_PATH: Path = PROCESSED_DATA_DIR / "train.csv"
VAL_DATA_PATH: Path = PROCESSED_DATA_DIR / "val.csv"
TEST_DATA_PATH: Path = PROCESSED_DATA_DIR / "test.csv"

MODELS_DIR: Path = PROJECT_ROOT / "models"
_ENV_MODEL_PATH: str = os.getenv("REVIEWLENS_MODEL_PATH", "").strip()
MODEL_PATH: Path = Path(_ENV_MODEL_PATH) if _ENV_MODEL_PATH else (MODELS_DIR / "model.joblib")
FEATURES_PATH: Path = MODELS_DIR / "features.joblib"
METRICS_PATH: Path = MODELS_DIR / "metrics.json"
REPORTS_DIR: Path = MODELS_DIR / "reports"
CONFUSION_MATRIX_PATH: Path = REPORTS_DIR / "confusion_matrix.png"
ROC_CURVE_PATH: Path = REPORTS_DIR / "roc_curve.png"
CALIBRATION_CURVE_PATH: Path = REPORTS_DIR / "calibration_curve.png"
EVALUATION_REPORT_PATH: Path = REPORTS_DIR / "test_metrics.json"
EVALUATION_MARKDOWN_PATH: Path = REPORTS_DIR / "evaluation_report.md"
CROSS_PLATFORM_JSON_PATH: Path = REPORTS_DIR / "cross_platform_report.json"
CROSS_PLATFORM_MD_PATH: Path = REPORTS_DIR / "cross_platform_report.md"

NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"

# Global Random Seed & Train/Val/Test Split Ratios
RANDOM_SEED: int = 42
TEST_SIZE: float = 0.1
VAL_SIZE: float = 0.1

# Confidence and Uncertainty Band Thresholds
UNCERTAIN_LOWER: float = 0.45
UNCERTAIN_UPPER: float = 0.55
MIN_WORDS_FOR_CONFIDENT_PREDICTION: int = 3
MIN_CHARS_FOR_CONFIDENT_PREDICTION: int = 14
OOD_MIN_KNOWN_WORD_TOKENS: int = 1
OOD_MIN_VOCAB_COVERAGE: float = 0.10
OOD_MIN_NORM_TOKENS_FOR_CHECK: int = 3

# TF-IDF Feature Extraction Settings
TFIDF_WORD_NGRAM_RANGE: Tuple[int, int] = (1, 2)
TFIDF_CHAR_NGRAM_RANGE: Tuple[int, int] = (3, 5)
TFIDF_WORD_MAX_FEATURES: int = 10000
TFIDF_CHAR_MAX_FEATURES: int = 10000
TFIDF_MAX_FEATURES: int = 20000

# Model Version
MODEL_VERSION: str = "0.1.0"

# Reliability Scorer Weights (must sum to 1.0)
RELIABILITY_WEIGHT_NON_SUSPICIOUS: float = 0.45
RELIABILITY_WEIGHT_NEAR_DUPLICATE: float = 0.20
RELIABILITY_WEIGHT_RATING_SKEW: float = 0.15
RELIABILITY_WEIGHT_REVIEW_BURST: float = 0.10
RELIABILITY_WEIGHT_LENGTH_SPECIFICITY: float = 0.10

# Reliability Thresholds and Threshold Boundaries
NEAR_DUPLICATE_SIMILARITY_THRESHOLD: float = 0.85
NEAR_DUPLICATE_MIN_CHARS: int = 25
NEAR_DUPLICATE_MIN_WORDS: int = 5
NEAR_DUPLICATE_MAX_BATCH_SIZE: int = 200
RELIABILITY_HIGH_THRESHOLD: int = 70
RELIABILITY_MODERATE_THRESHOLD: int = 40
MIN_REVIEWS_FOR_RELIABILITY: int = 5
LOW_REVIEW_MODERATE_THRESHOLD: int = 10
PARTIAL_EXTRACTION_MIN_COVERAGE_RATIO: float = 0.50
PARTIAL_EXTRACTION_MIN_ADVERTISED_COUNT: int = 10

# Rating Distribution Skew Thresholds
RATING_SKEW_5STAR_THRESHOLD: float = 0.65
RATING_J_SHAPED_THRESHOLD: float = 0.80
MIN_RATINGS_FOR_SIGNAL: int = 5

# Review Burst Thresholds
BURST_WINDOW_DAYS: int = 3
BURST_MAX_DAY_RATIO: float = 0.35
MIN_DATES_FOR_SIGNAL: int = 5

# Repeated Promotional Wording Thresholds
MIN_REVIEWS_FOR_PROMO_SIGNAL: int = 3
PROMO_PHRASE_REPEAT_MIN_REVIEWS: int = 2
PROMO_WORDING_RATIO_THRESHOLD: float = 0.30

# Length and Specificity Thresholds
SPECIFICITY_TARGET_WORD_COUNT: int = 40
MIN_REVIEWS_FOR_SPECIFICITY_SIGNAL: int = 3
MAX_REVIEW_TEXT_LENGTH: int = 5000
MAX_REVIEWS_PER_CALL: int = 200

# Supporting Metadata Bounds (weak indicators; capped so text/model remain primary)
MEDIA_TRUST_PROB_MULTIPLIER: float = 0.75
VERIFIED_PURCHASE_PROB_MULTIPLIER: float = 0.90
METADATA_MIN_COMBINED_PROB_MULTIPLIER: float = 0.70
MEDIA_REVIEW_WEIGHT: float = 1.5

# Product Genuineness Multi-Factor Heuristic Scoring (provisional weights; sum = 1.0)
SCORING_VERSION: str = "1.0.0-provisional"
PRODUCT_SCORE_MIN_REVIEWS: int = 3
PRODUCT_SCORE_LOW_SAMPLE_CAP: float = 75.0
PRODUCT_SCORE_WEIGHTS: dict[str, float] = {
    "model_authenticity": 0.55,
    "near_duplicate_independence": 0.15,
    "review_specificity": 0.12,
    "rating_distribution": 0.10,
    "review_bursts": 0.08,
}

# Environment, API, CORS, Request Bounds, and Rate Limiting Configuration
_RAW_REVIEWLENS_ENV: str = os.getenv("REVIEWLENS_ENV", "").strip().lower()
if not _RAW_REVIEWLENS_ENV and os.getenv("VERCEL_ENV", "").strip().lower() == "production":
    _RAW_REVIEWLENS_ENV = "production"
APP_ENV: str = _RAW_REVIEWLENS_ENV or "development"
IS_PRODUCTION: bool = APP_ENV == "production"
IS_VERCEL: bool = os.getenv("VERCEL", "").strip() == "1"

API_HOST: str = os.getenv("REVIEWLENS_API_HOST", "0.0.0.0" if IS_PRODUCTION else "127.0.0.1")
API_PORT: int = int(os.getenv("PORT", os.getenv("REVIEWLENS_API_PORT", "8000")))

_DEFAULT_DEV_CORS_ORIGINS: List[str] = [
    "http://localhost",
    "http://localhost:8000",
    "http://127.0.0.1",
    "http://127.0.0.1:8000",
]


def resolve_cors_allowed_origins(
    app_env: str = APP_ENV,
    env_cors_raw: Optional[str] = None,
) -> List[str]:
    """Return allowed explicit CORS origins, omitting localhost defaults in production."""
    raw = env_cors_raw if env_cors_raw is not None else os.getenv("REVIEWLENS_CORS_ORIGINS", "")
    cleaned = raw.strip()
    if cleaned:
        return [o.strip() for o in cleaned.split(",") if o.strip()]
    if app_env.strip().lower() == "production":
        return []
    return list(_DEFAULT_DEV_CORS_ORIGINS)


CORS_ALLOWED_ORIGINS: List[str] = resolve_cors_allowed_origins(APP_ENV)
CORS_ALLOWED_ORIGIN_REGEX: str = os.getenv(
    "REVIEWLENS_CORS_ORIGIN_REGEX",
    r"^chrome-extension://[a-z]{32}$",
)
MAX_REQUEST_BODY_BYTES: int = int(os.getenv("REVIEWLENS_MAX_REQUEST_BODY_BYTES", str(1_500_000)))
RATE_LIMIT_MAX_REQUESTS: int = int(os.getenv("REVIEWLENS_RATE_LIMIT_MAX_REQUESTS", "120"))
RATE_LIMIT_WINDOW_SECONDS: int = int(os.getenv("REVIEWLENS_RATE_LIMIT_WINDOW_SECONDS", "60"))


def get_runtime_settings() -> Dict[str, Any]:
    """Return active non-secret runtime settings for diagnostics and dev/prod verification."""
    return {
        "environment": APP_ENV,
        "is_production": IS_PRODUCTION,
        "api_host": API_HOST,
        "api_port": API_PORT,
        "model_path": str(MODEL_PATH),
        "model_version": MODEL_VERSION,
        "cors_allowed_origins": list(CORS_ALLOWED_ORIGINS),
        "cors_allowed_origin_regex": CORS_ALLOWED_ORIGIN_REGEX,
        "rate_limit_max_requests": RATE_LIMIT_MAX_REQUESTS,
        "rate_limit_window_seconds": RATE_LIMIT_WINDOW_SECONDS,
        "max_request_body_bytes": MAX_REQUEST_BODY_BYTES,
    }

# Required NLTK resources
NLTK_PACKAGES: List[str] = ["stopwords", "punkt", "punkt_tab", "wordnet"]


def download_nltk_resources(packages: List[str] | None = None) -> None:
    """Download required NLTK datasets and tokenizers.

    Args:
        packages: Optional list of package names to download. Defaults to NLTK_PACKAGES.
    """
    targets = packages or NLTK_PACKAGES
    for pkg in targets:
        try:
            nltk.download(pkg, quiet=True)
        except Exception as e:
            print(f"Warning: Failed to download NLTK package '{pkg}': {e}")


if __name__ == "__main__":
    download_nltk_resources()
    print("NLTK resources downloaded successfully.")

