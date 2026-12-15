"""Tests for W6.3: Cross-platform generalization harness, provenance gating, and qualitative smoke diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from ml.config import CROSS_PLATFORM_JSON_PATH, CROSS_PLATFORM_MD_PATH, MODEL_PATH, RANDOM_SEED
from ml.cross_platform import (
    is_credible_provenance,
    load_cross_platform_records,
    load_local_platform_sandbox_samples,
    profile_review_text,
    run_cross_platform_evaluation,
)


def test_w6_3_provenance_and_text_profiling() -> None:
    """Verify credible label provenance gating and short/non-ASCII text profiling."""
    assert is_credible_provenance("human_annotated") is True
    assert is_credible_provenance("verified_ground_truth") is True
    assert is_credible_provenance("heuristic") is False
    assert is_credible_provenance("model_predicted") is False
    assert is_credible_provenance("unlabeled") is False
    assert is_credible_provenance("human_annotated", explicit_credible=False) is False

    short_prof = profile_review_text("Ok")
    assert short_prof["is_short"] is True
    assert short_prof["script_category"] == "ascii_english_like"

    hi_prof = profile_review_text("बहुत अच्छा प्रोडक्ट है")
    assert hi_prof["script_category"] == "non_ascii_or_mixed"
    assert hi_prof["non_ascii_ratio"] > 0.0


def test_w6_3_unlabeled_local_sandbox_qualitative_smoke_only() -> None:
    """Verify unlabeled local fixtures run qualitative smoke diagnostics and refuse accuracy claims."""
    if not MODEL_PATH.exists():
        pytest.skip("Repository model.joblib not found")

    samples = load_local_platform_sandbox_samples()
    platforms = {s["platform"] for s in samples}
    assert {"amazon_in", "flipkart", "meesho"} <= platforms
    assert all(s["label"] is None for s in samples)

    report = run_cross_platform_evaluation(records=samples, random_seed=RANDOM_SEED)
    assert report["evaluation_mode"] == "qualitative_smoke_only_unlabeled"
    assert report["accuracy_measurable_platforms"] == []
    assert set(report["unmeasured_platforms"]) == {"amazon_in", "flipkart", "meesho"}

    for p in report["platforms"]:
        assert p["accuracy_measurable"] is False
        assert p["binary_metrics"] is None
        assert p["metrics_status"] == "unmeasured_no_credible_labels"
        assert "accuracy cannot be measured" in p["explicit_notice"].lower()
        assert p["training_isolation"]["is_disjoint"] is True
        assert p["sample_size"] >= 3


def test_w6_3_credible_vs_non_credible_labeled_cross_platform_csv(tmp_path: Path) -> None:
    """Verify credible labels yield per-platform metrics & failure modes while non-credible labels do not."""
    if not MODEL_PATH.exists():
        pytest.skip("Repository model.joblib not found")

    # Fake train file to verify isolation auditing
    train_csv = tmp_path / "train.csv"
    pd.DataFrame({
        "text": ["Training review used to fit the model cleanly and separately."],
        "label": [0],
    }).to_csv(train_csv, index=False)

    # Multi-platform CSV mixing credibly labeled platforms + one heuristic-labeled platform
    cp_csv = tmp_path / "cross_platform.csv"
    pd.DataFrame([
        {
            "id": "a1",
            "platform": "amazon_in",
            "text": "Solid steel electric kettle heats water cleanly for daily tea.",
            "label": "OR",
            "label_provenance": "human_annotated",
            "language": "en",
        },
        {
            "id": "a2",
            "platform": "amazon_in",
            "text": "AMAZING BEST EVER INCREDIBLE MUST BUY NOW FIVE STARS WOW!!!",
            "label": "CG",
            "label_provenance": "human_annotated",
            "language": "en",
        },
        {
            "id": "a3",
            "platform": "amazon_in",
            "text": "Ok.",  # short review -> uncertain
            "label": "OR",
            "label_provenance": "human_annotated",
            "language": "en",
        },
        {
            "id": "f1",
            "platform": "flipkart",
            "text": "Training review used to fit the model cleanly and separately.",  # overlaps train
            "label": "OR",
            "label_provenance": "verified_ground_truth",
            "language": "en",
        },
        {
            "id": "f2",
            "platform": "flipkart",
            "text": "बहुत बढ़िया प्रोडक्ट है जरूर खरीदें।",  # non-ASCII script -> uncertain/OOD
            "label": "CG",
            "label_provenance": "verified_ground_truth",
            "language": "hi",
        },
        {
            "id": "m1",
            "platform": "meesho",
            "text": "Fabric quality is soft and comfortable after washing.",
            "label": "OR",
            "label_provenance": "heuristic",  # non-credible -> must NOT measure accuracy
            "language": "en",
        },
    ]).to_csv(cp_csv, index=False)

    json_out = tmp_path / "cp_report.json"
    md_out = tmp_path / "cp_report.md"

    records = load_cross_platform_records(cp_csv)
    report = run_cross_platform_evaluation(
        records=records,
        source_description=str(cp_csv),
        train_path=train_csv,
        val_path=None,
        report_json_path=json_out,
        report_md_path=md_out,
        random_seed=42,
    )

    assert report["evaluation_mode"] == "mixed_labeled_and_smoke"
    by_plat = {p["platform"]: p for p in report["platforms"]}

    # Amazon India: credibly labeled, disjoint, short review flagged
    amz = by_plat["amazon_in"]
    assert amz["accuracy_measurable"] is True
    assert amz["training_isolation"]["is_disjoint"] is True
    assert amz["binary_metrics"]["accuracy"] >= 0.0
    assert amz["failure_modes"]["short_review_count"] == 1
    assert "short_text" in amz["failure_modes"]["uncertainty_reason_counts"]

    # Flipkart: credibly labeled, detects train overlap + non-ASCII script profile
    fk = by_plat["flipkart"]
    assert fk["accuracy_measurable"] is True
    assert fk["training_isolation"]["is_disjoint"] is False
    assert fk["training_isolation"]["exact_overlap_count"] == 1
    assert fk["failure_modes"]["non_ascii_or_mixed_count"] == 1
    assert fk["language_distribution"] == {"en": 1, "hi": 1}

    # Meesho: heuristic provenance rejected for accuracy measurement
    msh = by_plat["meesho"]
    assert msh["accuracy_measurable"] is False
    assert msh["binary_metrics"] is None
    assert msh["metrics_status"] == "unmeasured_no_credible_labels"

    assert json_out.exists() and md_out.exists()
    md_text = md_out.read_text(encoding="utf-8")
    assert "Platform Comparison Summary" in md_text
    assert "Accuracy cannot be measured" in md_text


def test_w6_3_disk_cross_platform_reports_present() -> None:
    """Verify disk cross-platform reports reflect unlabeled local sandbox smoke execution."""
    if not MODEL_PATH.exists():
        pytest.skip("Repository model.joblib not found")

    assert CROSS_PLATFORM_JSON_PATH.exists()
    assert CROSS_PLATFORM_MD_PATH.exists()
    data = json.loads(CROSS_PLATFORM_JSON_PATH.read_text(encoding="utf-8"))
    assert data["evaluation_mode"] == "qualitative_smoke_only_unlabeled"
    assert data["accuracy_measurable_platforms"] == []
    assert set(data["unmeasured_platforms"]) == {"amazon_in", "flipkart", "meesho"}
