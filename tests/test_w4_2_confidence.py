"""Regression tests for W4.2 confidence calibration, uncertainty thresholds, and OOD/invalid text."""

from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from api.main import app
from ml.config import MODEL_PATH, MODEL_VERSION
from ml.explain import (
    classify_probability,
    classify_with_uncertainty,
    explain_prediction,
    inspect_calibration_status,
)
from ml.features import build_feature_pipeline
from ml.predict import ModelService


def test_w4_2_threshold_boundaries_and_invalid_threshold_config() -> None:
    """Verify exact uncertainty boundaries, clamping, and invalid threshold rejection."""
    assert classify_probability(0.449, 0.45, 0.55) == ("genuine", 0.551)
    assert classify_probability(0.45, 0.45, 0.55) == ("uncertain", 0.55)
    assert classify_probability(0.50, 0.45, 0.55) == ("uncertain", 0.50)
    assert classify_probability(0.55, 0.45, 0.55) == ("uncertain", 0.55)
    assert classify_probability(0.551, 0.45, 0.55) == ("deceptive", 0.551)

    # Out-of-bounds probabilities are clipped into [0.0, 1.0]
    assert classify_probability(-0.2) == ("genuine", 1.0)
    assert classify_probability(1.4) == ("deceptive", 1.0)

    # Custom configurable thresholds
    res = classify_with_uncertainty(
        text="Solid build quality and works well for daily office tasks.",
        p_deceptive=0.60,
        threshold_lower=0.35,
        threshold_upper=0.65,
    )
    assert res["label"] == "uncertain"
    assert res["uncertainty_reason"] == "borderline_probability"
    assert res["predicted_class"] == "suspicious"
    assert res["confidence"] == 0.60

    with pytest.raises(ValueError, match="Invalid uncertainty thresholds"):
        classify_with_uncertainty(
            text="Valid review text here.",
            p_deceptive=0.5,
            threshold_lower=0.7,
            threshold_upper=0.3,
        )


def test_w4_2_short_and_invalid_text_handling() -> None:
    """Verify empty, symbol-only, and short reviews are flagged uncertain with reasons."""
    service = ModelService(MODEL_PATH)

    # Non-textual symbols pass non-empty check but lack alphabetic tokens
    sym_out = service.analyze([{"id": "sym1", "text": "!!! ??? 12345"}])["results"][0]
    assert sym_out["label"] == "uncertain"
    assert sym_out["predicted_class"] == "unknown"
    assert sym_out["uncertainty_reason"] == "empty_or_invalid_text"
    assert sym_out["confidence"] == 0.5
    assert sym_out["model_version"] == MODEL_VERSION

    # Short text (< MIN_WORDS_FOR_CONFIDENT_PREDICTION=4 or < 15 chars)
    short_out = service.analyze([{"id": "short1", "text": "Good product."}])["results"][0]
    assert short_out["label"] == "uncertain"
    assert short_out["uncertainty_reason"] == "short_text"
    assert short_out["predicted_class"] in {"genuine", "suspicious"}
    assert 0.5 <= short_out["confidence"] <= 1.0

    # Configurable threshold override allows 2-word prediction when min_words=2, min_chars=5
    relaxed = service.analyze(
        [{"id": "short2", "text": "Good product."}],
        min_words=2,
        min_chars=5,
    )["results"][0]
    assert relaxed["uncertainty_reason"] != "short_text"

    # Direct explain_prediction handles empty/None safely without crashing
    empty_pred = explain_prediction("", service.pipeline)
    assert empty_pred["label"] == "uncertain"
    assert empty_pred["uncertainty_reason"] == "empty_or_invalid_text"
    assert len(empty_pred["reasons"]) >= 1


def test_w4_2_out_of_domain_text_handling() -> None:
    """Verify completely out-of-vocabulary / gibberish text triggers out_of_domain_text uncertainty."""
    service = ModelService(MODEL_PATH)
    ood_text = "zxqvbnm plmokn ijbuhv ygvtfc rdxesz waqplm"
    res = service.analyze([{"id": "ood1", "text": ood_text}])["results"][0]
    assert res["label"] == "uncertain"
    assert res["uncertainty_reason"] == "out_of_domain_text"
    assert res["predicted_class"] in {"genuine", "suspicious"}
    assert 0.5 <= res["confidence"] <= 1.0


def test_w4_2_calibration_status_detection_and_unavailable_scores(tmp_path: Path) -> None:
    """Verify calibrated vs uncalibrated vs unavailable probability handling and model loading."""
    texts = [
        "Bought this mouse last week, smooth scroll wheel and solid battery life.",
        "Electric kettle boils water in three minutes, cord is a bit short.",
        "AMAZING BEST EVER INCREDIBLE 100% PERFECT BUY NOW WOW!!!",
        "UNBELIEVABLE MIRACLE PRODUCT TOP RATED MUST BUY IMMEDIATELY!",
    ]
    labels = np.array([0, 0, 1, 1])

    # 1. Saved production model uses CalibratedClassifierCV from train_cv
    saved = joblib.load(MODEL_PATH)
    saved_cal = inspect_calibration_status(saved)
    assert saved_cal["calibration_status"] == "calibrated"
    assert saved_cal["model_version"] == MODEL_VERSION

    # 2. Uncalibrated LogisticRegression pipeline (no CalibratedClassifierCV)
    feat1 = build_feature_pipeline()
    lr = LogisticRegression(random_state=42, solver="liblinear")
    uncal_pipe = Pipeline([("features", feat1), ("classifier", lr)])
    uncal_pipe.fit(texts, labels)
    uncal_path = tmp_path / "uncalibrated.joblib"
    joblib.dump(uncal_pipe, uncal_path)

    uncal_service = ModelService(uncal_path)
    assert uncal_service.calibration_status == "uncalibrated"
    uncal_res = uncal_service.analyze([{"id": "u1", "text": "Smooth scroll wheel and good battery life."}])["results"][0]
    assert uncal_res["calibration_status"] == "uncalibrated"
    assert 0.5 <= uncal_res["confidence"] <= 1.0

    # 3. Non-probabilistic LinearSVC pipeline (calibration unavailable)
    feat2 = build_feature_pipeline()
    svc = LinearSVC(random_state=42, dual="auto")
    noprob_pipe = Pipeline([("features", feat2), ("classifier", svc)])
    noprob_pipe.fit(texts, labels)
    noprob_path = tmp_path / "no_proba.joblib"
    joblib.dump(noprob_pipe, noprob_path)

    noprob_service = ModelService(noprob_path)
    assert noprob_service.calibration_status == "unavailable"
    noprob_res = noprob_service.analyze([{"id": "n1", "text": "Smooth scroll wheel and good battery life."}])["results"][0]
    assert noprob_res["calibration_status"] == "unavailable"
    assert noprob_res["confidence"] is None
    assert noprob_res["label"] == "uncertain"
    assert noprob_res["uncertainty_reason"] == "calibration_unavailable"
    assert noprob_res["predicted_class"] in {"genuine", "suspicious"}

    # 4. Guard against calibration mistakenly tagged as fitted on held_out_test
    saved.bundle_["calibration_source"] = "held_out_test"
    try:
        leaked_cal = inspect_calibration_status(saved)
        assert leaked_cal["calibration_status"] == "uncalibrated"
    finally:
        saved.bundle_["calibration_source"] = "train_cv"


def test_w4_2_api_returns_predicted_class_uncertainty_and_model_version() -> None:
    """Verify POST /analyze preserves existing fields and returns new W4.2 fields."""
    with TestClient(app) as client:
        resp = client.post(
            "/analyze",
            json={
                "reviews": [
                    {
                        "id": "rev-valid",
                        "text": "I bought this coffee maker 3 months ago and it brews in under 4 minutes.",
                    },
                    {
                        "id": "rev-short",
                        "text": "Good item.",
                    },
                ]
            },
        )
    assert resp.status_code == 200
    data = resp.json()
    r_valid, r_short = data["results"][0], data["results"][1]

    assert r_valid["id"] == "rev-valid"
    assert r_valid["predicted_class"] in {"genuine", "suspicious"}
    assert r_valid["calibration_status"] == "calibrated"
    assert r_valid["model_version"] == MODEL_VERSION
    assert 0.5 <= r_valid["confidence"] <= 1.0

    assert r_short["id"] == "rev-short"
    assert r_short["label"] == "uncertain"
    assert r_short["uncertainty_reason"] == "short_text"
    assert r_short["predicted_class"] in {"genuine", "suspicious"}
    assert r_short["model_version"] == MODEL_VERSION
