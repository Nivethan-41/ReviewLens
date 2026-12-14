"""Evaluation module for ReviewLens fake review detection model.

Evaluates the saved model pipeline on the untouched held-out test set
exactly once per run, computing:
- Accuracy, precision, recall, F1 per class, and macro-F1
- ROC-AUC score
- Confusion matrix visualization (saved to models/reports/confusion_matrix.png)
- ROC curve visualization (saved to models/reports/roc_curve.png)
- Structured evaluation metrics (saved to models/reports/test_metrics.json)
- Formatted summary report printed to stdout
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import joblib
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend safe for headless/CLI environments
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from ml.config import (
    CONFUSION_MATRIX_PATH,
    EVALUATION_MARKDOWN_PATH,
    EVALUATION_REPORT_PATH,
    MODEL_PATH,
    MODEL_VERSION,
    RANDOM_SEED,
    REPORTS_DIR,
    ROC_CURVE_PATH,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
    UNCERTAIN_LOWER,
    UNCERTAIN_UPPER,
    VAL_DATA_PATH,
)
from ml.data import audit_dataset_and_splits
from ml.explain import classify_with_uncertainty, inspect_calibration_status

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def load_model(model_path: Path | str = MODEL_PATH) -> Pipeline:
    """Load the trained model pipeline artifact.

    Args:
        model_path: Path to model.joblib file. Defaults to MODEL_PATH.

    Returns:
        Loaded scikit-learn Pipeline.

    Raises:
        FileNotFoundError: If model artifact does not exist.
    """
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model artifact not found at: {path}. "
            "Please run 'python -m ml.train' first."
        )
    model = joblib.load(path)
    logger.info("Loaded model artifact from: %s", path)
    return model


def load_test_dataset(test_path: Path | str = TEST_DATA_PATH) -> pd.DataFrame:
    """Load the untouched held-out test dataset.

    Args:
        test_path: Path to test.csv file. Defaults to TEST_DATA_PATH.

    Returns:
        Loaded pandas DataFrame.

    Raises:
        FileNotFoundError: If test dataset does not exist.
        ValueError: If required columns ('text', 'label') are missing.
    """
    path = Path(test_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Test dataset not found at: {path}. "
            "Please ensure data has been preprocessed and split."
        )
    df = pd.read_csv(path)
    required = {"text", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Test dataset at {path} missing required columns: {missing}")
    logger.info("Loaded untouched test dataset: %d samples from %s", len(df), path)
    return df


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> dict[str, Any]:
    """Compute comprehensive classification performance metrics.

    Args:
        y_true: Ground truth binary labels (0 = genuine, 1 = deceptive).
        y_pred: Predicted binary labels.
        y_score: Continuous prediction scores / probabilities for class 1.

    Returns:
        Dictionary of computed performance metrics.
    """
    accuracy = float(accuracy_score(y_true, y_pred))
    macro_precision = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_recall = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    precisions = precision_score(y_true, y_pred, average=None, labels=[0, 1], zero_division=0)
    recalls = recall_score(y_true, y_pred, average=None, labels=[0, 1], zero_division=0)
    f1s = f1_score(y_true, y_pred, average=None, labels=[0, 1], zero_division=0)
    counts = np.bincount(y_true, minlength=2)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    # ROC-AUC requires at least two classes present in y_true
    roc_auc: Optional[float] = None
    if len(np.unique(y_true)) > 1:
        try:
            roc_auc = float(roc_auc_score(y_true, y_score))
        except Exception as e:
            logger.warning("Could not compute ROC-AUC score: %s", e)

    metrics = {
        "accuracy": round(accuracy, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "macro_f1": round(macro_f1, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "per_class": {
            "genuine_0": {
                "precision": round(float(precisions[0]), 4),
                "recall": round(float(recalls[0]), 4),
                "f1": round(float(f1s[0]), 4),
                "support": int(counts[0]),
            },
            "deceptive_1": {
                "precision": round(float(precisions[1]), 4),
                "recall": round(float(recalls[1]), 4),
                "f1": round(float(f1s[1]), 4),
                "support": int(counts[1]),
            },
        },
        "confusion_matrix": {
            "matrix": cm.tolist(),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
    }

    return metrics


def plot_confusion_matrix(
    cm: np.ndarray,
    save_path: Path | str = CONFUSION_MATRIX_PATH,
) -> Path:
    """Plot and save confusion matrix heatmap.

    Args:
        cm: 2x2 confusion matrix array.
        save_path: Path where the PNG image will be saved.

    Returns:
        Path to saved PNG file.
    """
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    classes = ["Genuine (0)", "Deceptive (1)"]
    tick_marks = np.arange(len(classes))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(classes, fontsize=10)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(classes, fontsize=10)

    # Annotate counts and percentages
    total = np.sum(cm)
    thresh = cm.max() / 2.0 if cm.max() > 0 else 1.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            count = cm[i, j]
            pct = (count / total * 100.0) if total > 0 else 0.0
            color = "white" if count > thresh else "black"
            ax.text(
                j,
                i,
                f"{count}\n({pct:.1f}%)",
                horizontalalignment="center",
                verticalalignment="center",
                color=color,
                fontsize=11,
                fontweight="bold",
            )

    ax.set_ylabel("True Label", fontsize=11, labelpad=8)
    ax.set_xlabel("Predicted Label", fontsize=11, labelpad=8)
    ax.set_title("ReviewLens Confusion Matrix (Held-Out Test Set)", fontsize=12, pad=12)
    fig.tight_layout()

    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved confusion matrix plot to: %s", path)
    return path


def plot_roc_curve(
    y_true: np.ndarray,
    y_score: np.ndarray,
    roc_auc: Optional[float],
    save_path: Path | str = ROC_CURVE_PATH,
) -> Optional[Path]:
    """Plot and save ROC curve.

    Args:
        y_true: Ground truth binary labels.
        y_score: Continuous prediction scores / probabilities.
        roc_auc: Computed ROC-AUC score.
        save_path: Path where the PNG image will be saved.

    Returns:
        Path to saved PNG file, or None if curve could not be plotted.
    """
    if len(np.unique(y_true)) < 2:
        logger.warning("Single-class ground truth; skipping ROC curve generation.")
        return None

    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc_label = f"ROC Curve (AUC = {roc_auc:.4f})" if roc_auc is not None else "ROC Curve"

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#1f77b4", lw=2, label=auc_label)
    ax.plot([0, 1], [0, 1], color="#7f7f7f", lw=1.5, linestyle="--", label="Chance (AUC = 0.5000)")

    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11, labelpad=8)
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11, labelpad=8)
    ax.set_title("ReviewLens ROC Curve (Held-Out Test Set)", fontsize=12, pad=12)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3, linestyle=":")
    fig.tight_layout()

    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved ROC curve plot to: %s", path)
    return path


def print_summary_table(
    metrics: dict[str, Any],
    sample_count: int,
    model_name: str = "Trained Pipeline",
) -> None:
    """Print a clean, professional summary table of test set evaluation results.

    Args:
        metrics: Dictionary of computed performance metrics.
        sample_count: Number of test samples evaluated.
        model_name: Descriptive name or identifier of evaluated model.
    """
    c0 = metrics["per_class"]["genuine_0"]
    c1 = metrics["per_class"]["deceptive_1"]
    cm = metrics["confusion_matrix"]
    roc_auc_str = (
        f"{metrics['roc_auc']:.4f}" if metrics["roc_auc"] is not None else "N/A"
    )

    print("\n" + "=" * 70)
    print("                 REVIEWLENS HELD-OUT TEST EVALUATION")
    print("=" * 70)
    print(f"Model: {model_name} (v{MODEL_VERSION})")
    print(f"Untouched Test Samples: {sample_count} (Genuine: {c0['support']}, Deceptive: {c1['support']})")
    print("-" * 70)
    print(f"{'Class / Metric':<24} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'Support'}")
    print("-" * 70)
    print(f"{'Genuine (0)':<24} | {c0['precision']:<10.4f} | {c0['recall']:<10.4f} | {c0['f1']:<10.4f} | {c0['support']}")
    print(f"{'Deceptive (1)':<24} | {c1['precision']:<10.4f} | {c1['recall']:<10.4f} | {c1['f1']:<10.4f} | {c1['support']}")
    print("-" * 70)
    print(f"{'Macro Average':<24} | {'-':<10} | {'-':<10} | {metrics['macro_f1']:<10.4f} | {sample_count}")
    print(f"{'Overall Accuracy':<24} | {metrics['accuracy']:<10.4f}")
    print(f"{'ROC-AUC Score':<24} | {roc_auc_str}")
    print("=" * 70)

    print("\nConfusion Matrix Breakdown:")
    print(f"  True Negatives  (Genuine correctly classified):   {cm['tn']}")
    print(f"  False Positives (Genuine misclassified as fake):  {cm['fp']}")
    print(f"  False Negatives (Deceptive missed as genuine):    {cm['fn']}")
    print(f"  True Positives  (Deceptive correctly detected):   {cm['tp']}")
    print("=" * 70 + "\n")


def evaluate_uncertain_coverage(
    model: Any,
    texts: pd.Series | list[str],
    y_true: np.ndarray,
    threshold_lower: float = UNCERTAIN_LOWER,
    threshold_upper: float = UNCERTAIN_UPPER,
) -> dict[str, Any]:
    """Evaluate how often the uncertainty-gated classifier abstains to 'uncertain' on held-out test samples."""
    text_list = [str(t) if t is not None else "" for t in texts]
    total = len(text_list)
    if total == 0:
        return {
            "total_evaluated": 0,
            "threshold_lower": threshold_lower,
            "threshold_upper": threshold_upper,
            "uncertain_count": 0,
            "uncertain_rate": 0.0,
            "confident_count": 0,
            "confident_coverage": 0.0,
            "uncertainty_reason_counts": {},
            "uncertain_ground_truth_breakdown": {"genuine_0": 0, "deceptive_1": 0},
            "confident_subset_metrics": None,
        }

    probs: Optional[np.ndarray] = None
    if hasattr(model, "predict_proba"):
        try:
            probs = np.asarray(model.predict_proba(text_list)[:, 1], dtype=float)
        except Exception:
            probs = None

    raw_preds: Optional[np.ndarray] = None
    if probs is None:
        try:
            raw_preds = np.asarray(model.predict(text_list), dtype=int)
        except Exception:
            raw_preds = None

    uncertain_indices: list[int] = []
    confident_indices: list[int] = []
    confident_preds: list[int] = []
    confident_scores: list[float] = []
    reason_counts: dict[str, int] = {}

    for idx, txt in enumerate(text_list):
        p_val = float(probs[idx]) if probs is not None else None
        raw_val = int(raw_preds[idx]) if raw_preds is not None else None
        res = classify_with_uncertainty(
            text=txt,
            p_deceptive=p_val,
            model_bundle=model,
            predicted_raw=raw_val,
            threshold_lower=threshold_lower,
            threshold_upper=threshold_upper,
        )
        if res["label"] == "uncertain":
            uncertain_indices.append(idx)
            rsn = res.get("uncertainty_reason") or "uncertain"
            reason_counts[rsn] = reason_counts.get(rsn, 0) + 1
        else:
            confident_indices.append(idx)
            confident_preds.append(1 if res["label"] == "suspicious" else 0)
            confident_scores.append(float(p_val if p_val is not None else (1 if res["label"] == "suspicious" else 0)))

    uncertain_gt_0 = int(sum(1 for i in uncertain_indices if int(y_true[i]) == 0))
    uncertain_gt_1 = int(sum(1 for i in uncertain_indices if int(y_true[i]) == 1))

    confident_metrics: Optional[dict[str, Any]] = None
    if confident_indices:
        y_conf_true = np.asarray([y_true[i] for i in confident_indices], dtype=int)
        y_conf_pred = np.asarray(confident_preds, dtype=int)
        y_conf_score = np.asarray(confident_scores, dtype=float)
        confident_metrics = compute_metrics(y_conf_true, y_conf_pred, y_conf_score)

    uncertain_count = len(uncertain_indices)
    confident_count = len(confident_indices)
    return {
        "total_evaluated": total,
        "threshold_lower": threshold_lower,
        "threshold_upper": threshold_upper,
        "uncertain_count": uncertain_count,
        "uncertain_rate": round(uncertain_count / total, 4),
        "confident_count": confident_count,
        "confident_coverage": round(confident_count / total, 4),
        "uncertainty_reason_counts": reason_counts,
        "uncertain_ground_truth_breakdown": {
            "genuine_0": uncertain_gt_0,
            "deceptive_1": uncertain_gt_1,
        },
        "confident_subset_metrics": confident_metrics,
    }


def write_markdown_evaluation_report(
    report_data: dict[str, Any],
    save_path: Path | str = EVALUATION_MARKDOWN_PATH,
) -> Path:
    """Write a human-readable Markdown held-out evaluation and leakage-audit report."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    status_val = report_data.get("status", "evaluated")
    lines: list[str] = [
        "# ReviewLens Held-Out Model Evaluation Report",
        "",
        f"- **Status:** `{status_val}`",
        f"- **Evaluation Timestamp (UTC):** `{report_data.get('evaluation_timestamp')}`",
        f"- **Model Version:** `{report_data.get('model_version')}`",
        f"- **Fixed Random Seed:** `{report_data.get('random_seed')}`",
    ]

    ds = report_data.get("dataset_source") or {}
    lines.extend([
        f"- **Test Dataset Path:** `{ds.get('test_path')}`",
        f"- **Raw Dataset Reference:** `{ds.get('raw_source') or 'N/A'}`",
    ])

    if status_val == "pending":
        lines.extend([
            "",
            "## Pending Reason",
            f"{report_data.get('pending_reason', 'Dataset or model artifact missing.')}",
            "",
            "Run `python -m ml.data --input <dataset.csv>`, `python -m ml.train`, and `python -m ml.evaluate` once artifacts are present.",
        ])
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    mm = report_data.get("model_metadata") or {}
    lines.extend([
        f"- **Classifier:** `{mm.get('classifier_name')}`",
        f"- **Calibration Status / Method / Source:** `{mm.get('calibration_status')}` / `{mm.get('calibration_method')}` / `{mm.get('calibration_source')}`",
        f"- **Held-Out Test Used for Tuning/Calibration:** `{mm.get('held_out_test_used_for_calibration')}`",
        f"- **ROC Score Source:** `{report_data.get('roc_score_source')}`",
        "",
        "## Dataset Splits & Class Distribution",
        "",
        "| Split | Total Rows | Genuine (0) | Deceptive (1) | Deceptive % |",
        "|---|---:|---:|---:|---:|",
    ])
    class_dist = report_data.get("class_distribution") or {}
    for split_name in ("train", "val", "test"):
        info = class_dist.get(split_name)
        if info:
            lines.append(
                f"| `{split_name}` | {info['total']} | {info['genuine_0']} | {info['deceptive_1']} | {info['deceptive_pct']}% |"
            )
        else:
            lines.append(f"| `{split_name}` | N/A | N/A | N/A | N/A |")

    audit = report_data.get("leakage_audit") or {}
    lines.extend([
        "",
        "## Duplicate & Leakage Audit",
        "",
        f"- **Group Columns Present:** `{audit.get('group_columns_present')}`",
        f"- **Group Overlap:** `{audit.get('group_overlap')}`",
        f"- **Exact Text Overlap (train-val / train-test / val-test):** `{audit.get('exact_text_overlap')}`",
        f"- **Normalized Text Overlap:** `{audit.get('normalized_text_overlap')}`",
        f"- **Near-Duplicate Cross-Split Matches (`>= {audit.get('near_duplicate_threshold')}`):** `{audit.get('near_duplicate_test_matches')}`",
        f"- **Within-Split Normalized Duplicates:** `{audit.get('within_split_normalized_duplicates')}`",
        f"- **Leakage Risk Flags:** `{audit.get('leakage_risk_flags')}`",
    ])

    metrics = report_data["metrics"]
    c0 = metrics["per_class"]["genuine_0"]
    c1 = metrics["per_class"]["deceptive_1"]
    cm = metrics["confusion_matrix"]
    roc_str = f"{metrics['roc_auc']:.4f}" if metrics.get("roc_auc") is not None else "N/A"
    lines.extend([
        "",
        "## Held-Out Binary Evaluation Metrics",
        "",
        "| Class / Aggregate | Precision | Recall | F1-Score | Support |",
        "|---|---:|---:|---:|---:|",
        f"| Genuine (0) | {c0['precision']:.4f} | {c0['recall']:.4f} | {c0['f1']:.4f} | {c0['support']} |",
        f"| Deceptive (1) | {c1['precision']:.4f} | {c1['recall']:.4f} | {c1['f1']:.4f} | {c1['support']} |",
        f"| Macro Average | {metrics.get('macro_precision', 0.0):.4f} | {metrics.get('macro_recall', 0.0):.4f} | {metrics['macro_f1']:.4f} | {report_data['test_sample_count']} |",
        "",
        f"- **Accuracy:** `{metrics['accuracy']:.4f}`",
        f"- **ROC-AUC:** `{roc_str}`",
        f"- **Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `{cm['matrix']}` (`TN={cm['tn']}`, `FP={cm['fp']}`, `FN={cm['fn']}`, `TP={cm['tp']}`)",
    ])

    uc = report_data.get("uncertain_coverage") or {}
    lines.extend([
        "",
        "## Uncertain-Category Coverage (Confidence-Gated Evaluation)",
        "",
        f"- **Uncertainty Band:** `[{uc.get('threshold_lower')}, {uc.get('threshold_upper')}]`",
        f"- **Total Evaluated:** `{uc.get('total_evaluated')}`",
        f"- **Uncertain Count / Rate:** `{uc.get('uncertain_count')}` ({round((uc.get('uncertain_rate', 0.0)) * 100.0, 2)}%)",
        f"- **Confident Count / Coverage:** `{uc.get('confident_count')}` ({round((uc.get('confident_coverage', 0.0)) * 100.0, 2)}%)",
        f"- **Uncertainty Reason Counts:** `{uc.get('uncertainty_reason_counts')}`",
        f"- **Ground Truth Breakdown Among Uncertain:** `{uc.get('uncertain_ground_truth_breakdown')}`",
    ])
    conf_metrics = uc.get("confident_subset_metrics")
    if conf_metrics:
        lines.append(
            f"- **Confident-Only Subset Metrics:** Accuracy=`{conf_metrics['accuracy']:.4f}`, Macro-F1=`{conf_metrics['macro_f1']:.4f}`, ROC-AUC=`{conf_metrics.get('roc_auc')}`"
        )

    risk_flags = audit.get("leakage_risk_flags") or []
    if risk_flags:
        lines.extend([
            "",
            "## Scope & Limitations",
            "",
            "- Warning flags detected during split audit: " + ", ".join(f"`{f}`" for f in risk_flags) + ".",
            "- Metrics on small or template-similar sample splits must not be interpreted as real-world cross-platform generalization until evaluated on a large independent labeled dataset with disjoint product/reviewer groups.",
        ])

    lines.extend([
        "",
        "## Artifacts",
        "",
        f"- Confusion Matrix PNG: `{report_data.get('artifacts', {}).get('confusion_matrix_png')}`",
        f"- ROC Curve PNG: `{report_data.get('artifacts', {}).get('roc_curve_png')}`",
    ])

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Saved readable Markdown evaluation report to: %s", path)
    return path


def evaluate(
    model_path: Path | str = MODEL_PATH,
    test_path: Path | str = TEST_DATA_PATH,
    reports_dir: Path | str = REPORTS_DIR,
    confusion_matrix_path: Path | str = CONFUSION_MATRIX_PATH,
    roc_curve_path: Path | str = ROC_CURVE_PATH,
    report_json_path: Path | str = EVALUATION_REPORT_PATH,
    report_md_path: Optional[Path | str] = None,
    train_path: Optional[Path | str] = None,
    val_path: Optional[Path | str] = None,
    raw_source: Optional[str] = None,
    random_seed: int = RANDOM_SEED,
    allow_pending: bool = False,
) -> dict[str, Any]:
    """Execute reproducible evaluation on the untouched held-out test set with leakage audit."""
    np.random.seed(random_seed)
    logger.info("Starting ReviewLens test evaluation (seed=%d)...", random_seed)

    reports_dir_path = Path(reports_dir)
    reports_dir_path.mkdir(parents=True, exist_ok=True)
    resolved_md_path = (
        Path(report_md_path)
        if report_md_path is not None
        else reports_dir_path / EVALUATION_MARKDOWN_PATH.name
    )

    resolved_model_path = Path(model_path)
    resolved_test_path = Path(test_path)

    # Handle missing model or test data gracefully when allow_pending=True
    if allow_pending and (not resolved_model_path.exists() or not resolved_test_path.exists()):
        missing_parts = []
        if not resolved_model_path.exists():
            missing_parts.append(f"model artifact missing at '{resolved_model_path}'")
        if not resolved_test_path.exists():
            missing_parts.append(f"held-out test dataset missing at '{resolved_test_path}'")
        pending_data: dict[str, Any] = {
            "status": "pending",
            "evaluation_timestamp": datetime.now(timezone.utc).isoformat(),
            "random_seed": random_seed,
            "model_version": MODEL_VERSION,
            "dataset_source": {
                "test_path": str(resolved_test_path),
                "train_path": str(train_path) if train_path else None,
                "val_path": str(val_path) if val_path else None,
                "raw_source": raw_source,
            },
            "pending_reason": "; ".join(missing_parts),
            "test_sample_count": 0,
            "metrics": None,
            "artifacts": {"confusion_matrix_png": None, "roc_curve_png": None},
        }
        with open(report_json_path, "w", encoding="utf-8") as f:
            json.dump(pending_data, f, indent=2)
        write_markdown_evaluation_report(pending_data, resolved_md_path)
        return pending_data

    # 1. Load model and untouched test dataset
    model = load_model(resolved_model_path)
    test_df = load_test_dataset(resolved_test_path)

    # Resolve sibling/specified train & val splits without leaking real splits into synthetic tmp_path tests
    resolved_train_path = Path(train_path) if train_path is not None else (resolved_test_path.parent / "train.csv")
    resolved_val_path = Path(val_path) if val_path is not None else (resolved_test_path.parent / "val.csv")
    if not resolved_train_path.exists() and resolved_test_path.resolve() == TEST_DATA_PATH.resolve():
        resolved_train_path = TRAIN_DATA_PATH
    if not resolved_val_path.exists() and resolved_test_path.resolve() == TEST_DATA_PATH.resolve():
        resolved_val_path = VAL_DATA_PATH

    train_df = pd.read_csv(resolved_train_path) if resolved_train_path.exists() and {"text", "label"}.issubset(pd.read_csv(resolved_train_path, nrows=1).columns) else None
    val_df = pd.read_csv(resolved_val_path) if resolved_val_path.exists() and {"text", "label"}.issubset(pd.read_csv(resolved_val_path, nrows=1).columns) else None

    if raw_source is None and resolved_test_path.resolve() == TEST_DATA_PATH.resolve():
        default_raw = Path(__file__).resolve().parent.parent / "data" / "raw" / "sample_reviews.csv"
        raw_source_str: Optional[str] = str(default_raw) if default_raw.exists() else None
    else:
        raw_source_str = raw_source

    leakage_audit = audit_dataset_and_splits(train_df, val_df, test_df)

    X_test = test_df["text"]
    y_test = np.array(test_df["label"].values, dtype=int)

    # 2. Evaluate model on untouched test set exactly once per run
    logger.info("Predicting on %d test samples...", len(test_df))
    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
        roc_score_source = "predict_proba"
    elif hasattr(model, "decision_function"):
        y_score = model.decision_function(X_test)
        roc_score_source = "decision_function"
    else:
        y_score = y_pred
        roc_score_source = "hard_prediction"

    # 3. Compute binary metrics & separate uncertain-category coverage
    metrics = compute_metrics(y_test, y_pred, y_score)
    uncertain_coverage = evaluate_uncertain_coverage(model, X_test, y_test)
    cal_info = inspect_calibration_status(model)
    bundle_meta = getattr(model, "bundle_", {}) if hasattr(model, "bundle_") and isinstance(model.bundle_, dict) else {}

    clf_step = (
        model.named_steps["classifier"].__class__.__name__
        if hasattr(model, "named_steps") and "classifier" in model.named_steps
        else model.__class__.__name__
    )

    # 4. Generate and save visualizations
    cm_array = np.array(metrics["confusion_matrix"]["matrix"])
    cm_plot_path = plot_confusion_matrix(cm_array, save_path=confusion_matrix_path)
    roc_plot_path = plot_roc_curve(y_test, y_score, metrics["roc_auc"], save_path=roc_curve_path)

    # 5. Save structured evaluation report JSON & readable Markdown report
    report_data: dict[str, Any] = {
        "status": "evaluated",
        "evaluation_timestamp": datetime.now(timezone.utc).isoformat(),
        "random_seed": random_seed,
        "model_version": cal_info.get("model_version", MODEL_VERSION),
        "model_metadata": {
            "classifier_name": clf_step,
            "chosen_model": bundle_meta.get("chosen_model"),
            "calibration_status": cal_info.get("calibration_status"),
            "calibration_method": cal_info.get("calibration_method"),
            "calibration_source": cal_info.get("calibration_source"),
            "held_out_test_used_for_calibration": bundle_meta.get("held_out_test_used_for_calibration", False),
        },
        "dataset_source": {
            "test_path": str(resolved_test_path),
            "train_path": str(resolved_train_path) if train_df is not None else None,
            "val_path": str(resolved_val_path) if val_df is not None else None,
            "raw_source": raw_source_str,
        },
        "split_sizes": leakage_audit["split_sizes"],
        "class_distribution": leakage_audit["class_distribution"],
        "leakage_audit": leakage_audit,
        "roc_score_source": roc_score_source,
        "test_sample_count": len(test_df),
        "metrics": metrics,
        "uncertain_coverage": uncertain_coverage,
        "artifacts": {
            "confusion_matrix_png": str(cm_plot_path),
            "roc_curve_png": str(roc_plot_path) if roc_plot_path else None,
            "evaluation_report_md": str(resolved_md_path),
        },
    }
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)
    logger.info("Saved evaluation report JSON to: %s", report_json_path)

    write_markdown_evaluation_report(report_data, resolved_md_path)

    # 6. Print clean summary table
    print_summary_table(metrics, len(test_df), model_name=clf_step)

    logger.info("Evaluation finished successfully.")
    return report_data


def main() -> None:
    """CLI entrypoint for ml/evaluate.py."""
    parser = argparse.ArgumentParser(
        description="Evaluate the saved ReviewLens model on the held-out test set."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=MODEL_PATH,
        help="Path to trained model.joblib (default: models/model.joblib)",
    )
    parser.add_argument(
        "--test-path",
        type=Path,
        default=TEST_DATA_PATH,
        help="Path to test CSV file (default: data/processed/test.csv)",
    )
    parser.add_argument(
        "--train-path",
        type=Path,
        default=None,
        help="Optional path to train CSV for leakage audit",
    )
    parser.add_argument(
        "--val-path",
        type=Path,
        default=None,
        help="Optional path to val CSV for leakage audit",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=REPORTS_DIR,
        help="Directory to save evaluation reports and plots (default: models/reports/)",
    )
    parser.add_argument(
        "--report-md-path",
        type=Path,
        default=None,
        help="Optional path for readable Markdown report",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help=f"Random seed for reproducible evaluation (default: {RANDOM_SEED})",
    )
    parser.add_argument(
        "--allow-pending",
        action="store_true",
        help="Write a pending report instead of raising if model or test dataset is missing",
    )
    args = parser.parse_args()

    evaluate(
        model_path=args.model_path,
        test_path=args.test_path,
        reports_dir=args.reports_dir,
        report_md_path=args.report_md_path,
        train_path=args.train_path,
        val_path=args.val_path,
        random_seed=args.seed,
        allow_pending=args.allow_pending,
    )


if __name__ == "__main__":
    main()
