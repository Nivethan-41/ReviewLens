"""Tests for W6.2: Leakage/duplicate audit, group-aware splits, held-out evaluation, uncertain coverage, and reports."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from ml.config import (
    EVALUATION_MARKDOWN_PATH,
    EVALUATION_REPORT_PATH,
    MODEL_PATH,
    RANDOM_SEED,
    TEST_DATA_PATH,
)
from ml.data import audit_dataset_and_splits, load_raw, split_dataset
from ml.evaluate import evaluate, evaluate_uncertain_coverage
from ml.features import build_feature_pipeline


def test_w6_2_group_aware_split_prevents_product_and_text_leakage(tmp_path: Path) -> None:
    """Verify split_dataset keeps product_id groups and normalized texts strictly disjoint across splits."""
    rows = []
    # 15 distinct product groups with 4 reviews each = 60 rows (balanced labels)
    for g_idx in range(15):
        label = "CG" if g_idx % 2 == 0 else "OR"
        for r_idx in range(4):
            rows.append(
                {
                    "text_": f"Product group {g_idx} review sample {r_idx} with plenty of distinct words.",
                    "label": label,
                    "product_id": f"PROD_{g_idx}",
                }
            )
    raw_csv = tmp_path / "grouped.csv"
    pd.DataFrame(rows).to_csv(raw_csv, index=False)

    loaded = load_raw(raw_csv)
    assert "product_id" in loaded.columns

    train_df, val_df, test_df = split_dataset(
        loaded,
        test_size=0.2,
        val_size=0.15,
        random_state=RANDOM_SEED,
        output_dir=tmp_path / "splits",
        group_col="product_id",
    )

    tr_g = set(train_df["product_id"])
    va_g = set(val_df["product_id"])
    te_g = set(test_df["product_id"])
    assert len(tr_g) > 0 and len(va_g) > 0 and len(te_g) > 0
    assert tr_g.isdisjoint(va_g)
    assert tr_g.isdisjoint(te_g)
    assert va_g.isdisjoint(te_g)

    audit = audit_dataset_and_splits(train_df, val_df, test_df, group_col="product_id")
    assert audit["group_columns_present"] == ["product_id"]
    assert audit["group_overlap"] == {
        "group_col": "product_id",
        "train_val": 0,
        "train_test": 0,
        "val_test": 0,
    }
    assert audit["exact_text_overlap"] == {"train_val": 0, "train_test": 0, "val_test": 0}
    assert audit["normalized_text_overlap"] == {"train_val": 0, "train_test": 0, "val_test": 0}


def test_w6_2_audit_detects_normalized_overlap_and_near_duplicates() -> None:
    """Verify audit_dataset_and_splits flags normalized text leaks and near-duplicate template matches."""
    train_df = pd.DataFrame(
        {
            "text": [
                "Great stainless steel kettle heats water rapidly for tea.",
                "AMAZING BEST PRODUCT EVER BUY IT RIGHT NOW FIVE STARS! Note 1.",
            ],
            "label": [0, 1],
        }
    )
    val_df = pd.DataFrame(
        {"text": ["Decent plastic bottle for office desk use."], "label": [0]}
    )
    test_df = pd.DataFrame(
        {
            "text": [
                "great stainless steel kettle   heats water rapidly for tea.",  # case/space dup
                "AMAZING BEST PRODUCT EVER BUY IT RIGHT NOW FIVE STARS! Note 99.",  # near-dup template
            ],
            "label": [0, 1],
        }
    )

    audit = audit_dataset_and_splits(train_df, val_df, test_df, near_dup_threshold=0.80)
    assert audit["normalized_text_overlap"]["train_test"] == 1
    assert audit["near_duplicate_test_matches"]["train_test"] == 2
    assert "cross_split_exact_or_normalized_leakage" in audit["leakage_risk_flags"]
    assert "near_duplicate_or_template_similarity_across_splits" in audit["leakage_risk_flags"]


def test_w6_2_reproducible_evaluation_uncertain_coverage_and_pending_mode(tmp_path: Path) -> None:
    """Verify evaluate() emits fixed-seed JSON/Markdown reports, uncertain coverage, and clean pending mode."""
    train_texts = [
        "Comfortable wireless mouse, battery lasted three weeks of office typing.",
        "Sturdy stainless steel electric kettle boils water in under four minutes.",
        "Good canvas backpack with padded sleeve for my fifteen inch laptop.",
        "Solid wooden desk stand, assembly took ten minutes and feels stable.",
        "Quiet mechanical keyboard with decent tactile switches for programming.",
        "BEST ITEM EVER IN THE WORLD MUST BUY NOW AMAZING MIRACLE!!!",
        "INCREDIBLE TOP NOTCH FIVE STARS BEST PURCHASE EVER WOW WOW!!!",
        "UNBELIEVABLE REVOLUTIONARY LUXURY PRODUCT BUY IMMEDIATELY NOW!!!",
        "GREATEST INVENTION OF OUR ERA DO NOT HESITATE BUY NOW FIVE STARS!!!",
        "SUPERLATIVE MASTERPIECE PERFECT IN EVERY SINGLE WAY BUY TODAY!!!",
    ]
    train_labels = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]

    feat = build_feature_pipeline()
    X_tr = feat.fit_transform(train_texts)
    cal = CalibratedClassifierCV(
        estimator=LogisticRegression(random_state=RANDOM_SEED, solver="liblinear"),
        method="sigmoid",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED),
    )
    cal.fit(X_tr, train_labels)
    pipe = Pipeline([("features", feat), ("classifier", cal)])
    pipe.bundle_ = {
        "pipeline": pipe,
        "calibration_method": "sigmoid",
        "calibration_source": "train_cv",
        "held_out_test_used_for_calibration": False,
        "chosen_model": "LogisticRegression",
        "model_version": "0.1.0-test",
    }

    model_path = tmp_path / "model.joblib"
    joblib.dump(pipe, model_path)

    split_dir = tmp_path / "processed"
    split_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"text": train_texts, "label": train_labels}).to_csv(split_dir / "train.csv", index=False)

    # Held-out test includes 1 short review ("Ok.") that must be routed to 'uncertain'
    test_df = pd.DataFrame(
        {
            "text": [
                "Practical desk lamp with steady warm light for evening reading.",
                "MIRACLE ITEM BUY IMMEDIATELY FIVE STARS BEST OF THE BEST WOW!!!",
                "Ok.",  # short_text -> uncertain
                "xyzzyx qqqq zzzz",  # out_of_domain_text -> uncertain
            ],
            "label": [0, 1, 0, 1],
        }
    )
    test_path = split_dir / "test.csv"
    test_df.to_csv(test_path, index=False)

    reports_dir = tmp_path / "reports"
    r1 = evaluate(
        model_path=model_path,
        test_path=test_path,
        train_path=split_dir / "train.csv",
        reports_dir=reports_dir,
        confusion_matrix_path=reports_dir / "cm.png",
        roc_curve_path=reports_dir / "roc.png",
        report_json_path=reports_dir / "test_metrics.json",
        report_md_path=reports_dir / "evaluation_report.md",
        random_seed=42,
    )
    r2 = evaluate(
        model_path=model_path,
        test_path=test_path,
        train_path=split_dir / "train.csv",
        reports_dir=reports_dir,
        confusion_matrix_path=reports_dir / "cm.png",
        roc_curve_path=reports_dir / "roc.png",
        report_json_path=reports_dir / "test_metrics.json",
        report_md_path=reports_dir / "evaluation_report.md",
        random_seed=42,
    )

    assert r1["status"] == "evaluated"
    assert r1["random_seed"] == 42
    assert r1["model_metadata"]["held_out_test_used_for_calibration"] is False
    assert r1["metrics"] == r2["metrics"]
    assert r1["uncertain_coverage"] == r2["uncertain_coverage"]
    assert r1["uncertain_coverage"]["uncertain_count"] >= 2
    assert r1["uncertain_coverage"]["uncertain_rate"] >= 0.5
    assert "short_text" in r1["uncertain_coverage"]["uncertainty_reason_counts"]
    assert (reports_dir / "evaluation_report.md").exists()
    md_text = (reports_dir / "evaluation_report.md").read_text(encoding="utf-8")
    assert "Uncertain-Category Coverage" in md_text
    assert "Duplicate & Leakage Audit" in md_text

    # Pending mode when artifacts are missing never invents metrics
    pending = evaluate(
        model_path=tmp_path / "missing_model.joblib",
        test_path=tmp_path / "missing_test.csv",
        reports_dir=tmp_path / "pending_reports",
        report_json_path=tmp_path / "pending_reports" / "pending.json",
        report_md_path=tmp_path / "pending_reports" / "pending.md",
        allow_pending=True,
    )
    assert pending["status"] == "pending"
    assert pending["metrics"] is None
    assert "Pending Reason" in (tmp_path / "pending_reports" / "pending.md").read_text(encoding="utf-8")


def test_w6_2_repository_evaluation_reports_match_disk_artifacts() -> None:
    """Verify generated repository reports exist and faithfully document leakage audit and uncertain coverage."""
    if not MODEL_PATH.exists() or not TEST_DATA_PATH.exists():
        pytest.skip("Repository model or test dataset not present")

    assert EVALUATION_REPORT_PATH.exists()
    assert EVALUATION_MARKDOWN_PATH.exists()

    report = json.loads(EVALUATION_REPORT_PATH.read_text(encoding="utf-8"))
    assert report["status"] == "evaluated"
    assert report["random_seed"] == RANDOM_SEED
    assert report["model_metadata"]["held_out_test_used_for_calibration"] is False
    assert report["split_sizes"] == {"train": 96, "val": 12, "test": 12}
    assert "uncertain_coverage" in report
    assert "leakage_audit" in report
    assert "near_duplicate_or_template_similarity_across_splits" in report["leakage_audit"]["leakage_risk_flags"]
