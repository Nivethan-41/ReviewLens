"""Cross-platform evaluation and qualitative smoke harness for ReviewLens (W6.3).

Evaluates independent platform-specific review samples kept strictly separate from
training data:
- When credible ground-truth labels are supplied, computes per-platform binary metrics,
  uncertainty rates, short-review rates, language/script distributions, and failure modes.
- When credible labels are unavailable (e.g., unlabeled local sandbox fixtures), performs
  qualitative smoke testing across platforms and explicitly states that accuracy cannot
  be measured and generalization cannot be claimed from unlabeled reviews.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Optional

from bs4 import BeautifulSoup
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ml.config import (
    CROSS_PLATFORM_JSON_PATH,
    CROSS_PLATFORM_MD_PATH,
    MIN_CHARS_FOR_CONFIDENT_PREDICTION,
    MIN_WORDS_FOR_CONFIDENT_PREDICTION,
    MODEL_PATH,
    MODEL_VERSION,
    PROJECT_ROOT,
    RANDOM_SEED,
    TRAIN_DATA_PATH,
    UNCERTAIN_LOWER,
    UNCERTAIN_UPPER,
    VAL_DATA_PATH,
)
from ml.data import _normalize_label, COLUMN_MAPPING, normalize_text_for_audit
from ml.evaluate import compute_metrics, evaluate_uncertain_coverage, load_model
from ml.explain import classify_with_uncertainty, inspect_calibration_status

logger = logging.getLogger(__name__)

CREDIBLE_LABEL_PROVENANCES: frozenset[str] = frozenset({
    "human_annotated",
    "verified_ground_truth",
    "audited_benchmark",
    "public_labeled_dataset",
    "adjudicated",
})

NON_CREDIBLE_LABEL_PROVENANCES: frozenset[str] = frozenset({
    "",
    "none",
    "unknown",
    "unlabeled",
    "unlabeled_local_sandbox_fixture",
    "heuristic",
    "model_predicted",
    "weak_rule",
    "synthetic_guess",
    "auto_pseudo_label",
})


def is_credible_provenance(provenance: Any, explicit_credible: Optional[bool] = None) -> bool:
    """Return True only when label provenance is explicitly verified as credible."""
    if explicit_credible is False:
        return False
    norm = str(provenance or "").strip().lower()
    if norm in NON_CREDIBLE_LABEL_PROVENANCES:
        return False
    if norm in CREDIBLE_LABEL_PROVENANCES:
        return True
    return bool(explicit_credible is True and norm != "")


def profile_review_text(text: Any, explicit_language: Optional[str] = None) -> dict[str, Any]:
    """Compute length, short-review flag, and script/language hints for failure-mode analysis."""
    s = text.strip() if isinstance(text, str) else ""
    words = s.split()
    word_count = len(words)
    char_count = len(s)
    is_short = (
        word_count < MIN_WORDS_FOR_CONFIDENT_PREDICTION
        or char_count < MIN_CHARS_FOR_CONFIDENT_PREDICTION
    )

    non_ascii_chars = sum(1 for ch in s if ord(ch) > 127)
    alpha_chars = sum(1 for ch in s if ch.isalpha())
    non_ascii_ratio = round(non_ascii_chars / char_count, 4) if char_count > 0 else 0.0

    if alpha_chars == 0:
        script_category = "non_lexical"
    elif non_ascii_chars > 0:
        script_category = "non_ascii_or_mixed"
    else:
        script_category = "ascii_english_like"

    lang_hint = (
        str(explicit_language).strip()
        if explicit_language and str(explicit_language).strip()
        else script_category
    )
    return {
        "word_count": word_count,
        "char_count": char_count,
        "is_short": is_short,
        "non_ascii_ratio": non_ascii_ratio,
        "script_category": script_category,
        "language_hint": lang_hint,
    }


def check_disjoint_from_training(
    sample_texts: list[str],
    train_path: Optional[Path | str] = TRAIN_DATA_PATH,
    val_path: Optional[Path | str] = VAL_DATA_PATH,
    near_dup_threshold: float = 0.85,
) -> dict[str, Any]:
    """Verify cross-platform evaluation samples are kept separate from training/val splits."""
    ref_texts: list[str] = []
    loaded_sources: list[str] = []
    for p in (train_path, val_path):
        if p is not None and Path(p).exists():
            df = pd.read_csv(p)
            if "text" in df.columns:
                ref_texts.extend(df["text"].dropna().astype(str).tolist())
                loaded_sources.append(str(p))

    if not ref_texts or not sample_texts:
        return {
            "checked_against_sources": loaded_sources,
            "exact_overlap_count": 0,
            "normalized_overlap_count": 0,
            "near_duplicate_count": 0,
            "is_disjoint": True,
        }

    ref_raw = set(ref_texts)
    ref_norm = {normalize_text_for_audit(t) for t in ref_texts}

    exact_overlap = sum(1 for t in sample_texts if t in ref_raw)
    norm_samples = [normalize_text_for_audit(t) for t in sample_texts]
    norm_overlap = sum(1 for nt in norm_samples if nt in ref_norm)

    near_dup = 0
    if len(ref_texts) <= 5000 and len(sample_texts) <= 2000:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        ref_mat = vec.fit_transform(list(ref_norm))
        samp_mat = vec.transform(norm_samples)
        sim = cosine_similarity(samp_mat, ref_mat)
        near_dup = int((sim.max(axis=1) >= near_dup_threshold).sum())

    return {
        "checked_against_sources": loaded_sources,
        "exact_overlap_count": exact_overlap,
        "normalized_overlap_count": norm_overlap,
        "near_duplicate_count": near_dup,
        "is_disjoint": exact_overlap == 0 and norm_overlap == 0 and near_dup == 0,
    }


def load_cross_platform_records(
    input_path: Path | str,
    credible_labels: Optional[bool] = None,
    default_provenance: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Load platform-tagged review records from CSV or JSONL."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Cross-platform dataset not found at: {path}")

    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        df = pd.DataFrame(rows)
    elif path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        df = pd.DataFrame(payload if isinstance(payload, list) else payload.get("reviews", []))
    else:
        df = pd.read_csv(path)

    text_col = next((c for c in ("text", "text_", "review", "review_text") if c in df.columns), None)
    if text_col is None:
        raise ValueError(f"Dataset at {path} missing a text column (columns={list(df.columns)})")

    platform_col = next((c for c in ("platform", "site", "source_platform") if c in df.columns), None)
    label_col = next((c for c in ("label", "deceptive", "target") if c in df.columns), None)
    prov_col = next((c for c in ("label_provenance", "label_source", "provenance") if c in df.columns), None)
    lang_col = next((c for c in ("language", "lang") if c in df.columns), None)
    id_col = next((c for c in ("id", "review_id") if c in df.columns), None)

    records: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        raw_text = row[text_col]
        text_str = "" if pd.isna(raw_text) else str(raw_text).strip()
        platform = str(row[platform_col]).strip() if platform_col and not pd.isna(row[platform_col]) else "unspecified"
        prov = (
            str(row[prov_col]).strip()
            if prov_col and not pd.isna(row[prov_col])
            else (default_provenance or ("unspecified" if label_col else "unlabeled"))
        )

        parsed_label: Optional[int] = None
        if label_col and not pd.isna(row[label_col]) and str(row[label_col]).strip() != "":
            try:
                parsed_label = _normalize_label(row[label_col], COLUMN_MAPPING["label_map"])
            except ValueError:
                parsed_label = None

        records.append({
            "id": str(row[id_col]) if id_col and not pd.isna(row[id_col]) else f"cp_{idx + 1}",
            "platform": platform,
            "text": text_str,
            "label": parsed_label,
            "label_provenance": prov,
            "explicit_credible": credible_labels,
            "language": str(row[lang_col]).strip() if lang_col and not pd.isna(row[lang_col]) else None,
        })
    return records


def load_local_platform_sandbox_samples(
    fixtures_dir: Path | str = PROJECT_ROOT / "extension" / "test",
) -> list[dict[str, Any]]:
    """Load lawful, unlabeled cross-platform review texts from local sanitized HTML fixtures."""
    fdir = Path(fixtures_dir)
    records: list[dict[str, Any]] = []

    def _add(platform: str, rec_id: str, text: str, source_file: str) -> None:
        cleaned = " ".join(text.split()).strip()
        if cleaned:
            records.append({
                "id": rec_id,
                "platform": platform,
                "text": cleaned,
                "label": None,
                "label_provenance": "unlabeled_local_sandbox_fixture",
                "explicit_credible": False,
                "language": None,
                "source_file": source_file,
            })

    # 1. Sanitized per-platform fixtures (Amazon India, Flipkart, Meesho)
    amz_fix = fdir / "fixture_amazon_in.html"
    if amz_fix.exists():
        soup = BeautifulSoup(amz_fix.read_text(encoding="utf-8"), "html.parser")
        seen: set[str] = set()
        for el in soup.select("#cm-cr-dp-review-list [data-hook='review']"):
            if "display:none" in (el.get("style") or "").replace(" ", "").lower():
                continue
            body = el.select_one("[data-hook='review-body']")
            if body:
                txt = " ".join(body.get_text(" ", strip=True).split())
                if txt and txt not in seen:
                    seen.add(txt)
                    _add("amazon_in", el.get("id") or f"amz_{len(seen)}", txt, amz_fix.name)

    fk_fix = fdir / "fixture_flipkart.html"
    if fk_fix.exists():
        soup = BeautifulSoup(fk_fix.read_text(encoding="utf-8"), "html.parser")
        seen = set()
        for el in soup.select("._27M-vq"):
            body = el.select_one(".t-ZTKy, .ZmyHeo")
            if body:
                txt = " ".join(body.get_text(" ", strip=True).split())
                if txt and txt not in seen:
                    seen.add(txt)
                    _add("flipkart", el.get("id") or f"fk_{len(seen)}", txt, fk_fix.name)

    msh_fix = fdir / "fixture_meesho.html"
    if msh_fix.exists():
        soup = BeautifulSoup(msh_fix.read_text(encoding="utf-8"), "html.parser")
        seen = set()
        for el in soup.select(".ReviewCard"):
            body = el.select_one(".ReviewText")
            if body:
                txt = " ".join(body.get_text(" ", strip=True).split())
                if txt and txt not in seen:
                    seen.add(txt)
                    _add("meesho", el.get("id") or f"msh_{len(seen)}", txt, msh_fix.name)

    # 2. Local Indian e-commerce sandbox (sample_indian_ecom.html)
    sandbox = fdir / "sample_indian_ecom.html"
    if sandbox.exists():
        soup = BeautifulSoup(sandbox.read_text(encoding="utf-8"), "html.parser")
        for el in soup.select("#amazon-sandbox [data-hook='review']"):
            body = el.select_one("[data-hook='review-body']")
            if body:
                _add("amazon_in", el.get("id") or "amz_sb", body.get_text(" ", strip=True), sandbox.name)
        for el in soup.select("#flipkart-sandbox ._27M-vq"):
            body = el.select_one(".t-ZTKy")
            if body:
                _add("flipkart", el.get("id") or "fk_sb", body.get_text(" ", strip=True), sandbox.name)
        for el in soup.select("#meesho-sandbox .ReviewCard"):
            body = el.select_one(".ReviewText")
            if body:
                _add("meesho", el.get("id") or "msh_sb", body.get_text(" ", strip=True), sandbox.name)

    return records


def _evaluate_single_platform(
    platform: str,
    records: list[dict[str, Any]],
    model: Any,
    train_path: Optional[Path | str],
    val_path: Optional[Path | str],
    threshold_lower: float,
    threshold_upper: float,
) -> dict[str, Any]:
    texts = [r["text"] for r in records]
    provenances = sorted({str(r.get("label_provenance") or "unknown") for r in records})
    profiles = [profile_review_text(r["text"], r.get("language")) for r in records]

    # Check whether ALL samples have valid binary labels AND credible provenance
    has_all_labels = all(r.get("label") in (0, 1) for r in records) and len(records) > 0
    credible_flags = [
        is_credible_provenance(r.get("label_provenance"), r.get("explicit_credible"))
        for r in records
    ]
    accuracy_measurable = bool(has_all_labels and all(credible_flags))

    # Disjointness check against training/val sets
    training_audit = check_disjoint_from_training(texts, train_path=train_path, val_path=val_path)

    # Model predictions & uncertainty gating
    probs: Optional[np.ndarray] = None
    if hasattr(model, "predict_proba") and len(texts) > 0:
        try:
            probs = np.asarray(model.predict_proba(texts)[:, 1], dtype=float)
        except Exception:
            probs = None

    raw_preds: Optional[np.ndarray] = None
    if len(texts) > 0:
        try:
            raw_preds = np.asarray(model.predict(texts), dtype=int)
        except Exception:
            raw_preds = None

    pred_counts = {"genuine": 0, "suspicious": 0, "uncertain": 0}
    reason_counts: dict[str, int] = {}
    sample_diagnostics: list[dict[str, Any]] = []
    short_errors = 0
    non_ascii_errors = 0

    for idx, rec in enumerate(records):
        p_val = float(probs[idx]) if probs is not None else None
        raw_val = int(raw_preds[idx]) if raw_preds is not None else None
        gated = classify_with_uncertainty(
            text=rec["text"],
            p_deceptive=p_val,
            model_bundle=model,
            predicted_raw=raw_val,
            threshold_lower=threshold_lower,
            threshold_upper=threshold_upper,
        )
        lbl = gated["label"]
        pred_counts[lbl] = pred_counts.get(lbl, 0) + 1
        rsn = gated.get("uncertainty_reason")
        if rsn:
            reason_counts[rsn] = reason_counts.get(rsn, 0) + 1

        prof = profiles[idx]
        if accuracy_measurable and raw_val is not None and raw_val != rec["label"]:
            if prof["is_short"]:
                short_errors += 1
            if prof["script_category"] == "non_ascii_or_mixed":
                non_ascii_errors += 1

        if len(sample_diagnostics) < 10:
            sample_diagnostics.append({
                "id": rec["id"],
                "predicted_label": lbl,
                "confidence": round(float(gated["confidence"]), 4) if gated.get("confidence") is not None else None,
                "uncertainty_reason": rsn,
                "word_count": prof["word_count"],
                "is_short": prof["is_short"],
                "script_category": prof["script_category"],
            })

    total = len(records)
    short_count = sum(1 for p in profiles if p["is_short"])
    non_ascii_count = sum(1 for p in profiles if p["script_category"] == "non_ascii_or_mixed")
    lang_dist: dict[str, int] = {}
    for p in profiles:
        lh = p["language_hint"]
        lang_dist[lh] = lang_dist.get(lh, 0) + 1

    uncertain_count = pred_counts["uncertain"]
    uncertainty_rate = round(uncertain_count / total, 4) if total > 0 else 0.0
    short_rate = round(short_count / total, 4) if total > 0 else 0.0
    non_ascii_rate = round(non_ascii_count / total, 4) if total > 0 else 0.0

    binary_metrics: Optional[dict[str, Any]] = None
    uncertain_cov: Optional[dict[str, Any]] = None
    failure_modes: dict[str, Any] = {
        "short_review_count": short_count,
        "short_review_rate": short_rate,
        "non_ascii_or_mixed_count": non_ascii_count,
        "non_ascii_or_mixed_rate": non_ascii_rate,
        "uncertainty_reason_counts": reason_counts,
        "short_review_errors": None,
        "non_ascii_errors": None,
        "false_positives": None,
        "false_negatives": None,
    }

    if accuracy_measurable:
        y_true = np.asarray([int(r["label"]) for r in records], dtype=int)
        y_pred = np.asarray(raw_preds if raw_preds is not None else [0] * total, dtype=int)
        y_score = np.asarray(probs if probs is not None else y_pred, dtype=float)
        binary_metrics = compute_metrics(y_true, y_pred, y_score)
        uncertain_cov = evaluate_uncertain_coverage(
            model, texts, y_true, threshold_lower=threshold_lower, threshold_upper=threshold_upper
        )
        cm = binary_metrics["confusion_matrix"]
        failure_modes["false_positives"] = cm["fp"]
        failure_modes["false_negatives"] = cm["fn"]
        failure_modes["short_review_errors"] = short_errors
        failure_modes["non_ascii_errors"] = non_ascii_errors
        metrics_status = "measured_credible_labels"
        notice = None
    else:
        metrics_status = "unmeasured_no_credible_labels"
        notice = (
            "Accuracy cannot be measured because credible ground-truth labels are unavailable; "
            "results represent qualitative smoke diagnostics only and do not measure generalization."
        )

    return {
        "platform": platform,
        "sample_size": total,
        "label_provenance": provenances,
        "accuracy_measurable": accuracy_measurable,
        "metrics_status": metrics_status,
        "explicit_notice": notice,
        "training_isolation": training_audit,
        "predicted_distribution": pred_counts,
        "uncertainty_rate": uncertainty_rate,
        "language_distribution": lang_dist,
        "binary_metrics": binary_metrics,
        "uncertain_coverage": uncertain_cov,
        "failure_modes": failure_modes,
        "sample_diagnostics": sample_diagnostics,
    }


def write_cross_platform_markdown_report(
    report: dict[str, Any],
    save_path: Path | str = CROSS_PLATFORM_MD_PATH,
) -> Path:
    """Write a readable Markdown summary of cross-platform evaluation / qualitative smoke results."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [
        "# ReviewLens Cross-Platform Evaluation & Smoke Report (W6.3)",
        "",
        f"- **Evaluation Timestamp (UTC):** `{report.get('evaluation_timestamp')}`",
        f"- **Model Version:** `{report.get('model_version')}`",
        f"- **Fixed Random Seed:** `{report.get('random_seed')}`",
        f"- **Evaluation Mode:** `{report.get('evaluation_mode')}`",
        f"- **Data Source:** `{report.get('source_description')}`",
        f"- **Total Samples Evaluated:** `{report.get('total_samples')}`",
        "",
        "## Platform Comparison Summary",
        "",
        "| Platform | Samples | Provenance | Accuracy Measurable | Predictions (G / S / U) | Uncertainty Rate | Short Review Rate | Non-ASCII Rate | Disjoint From Train |",
        "|---|---:|---|---|---|---:|---:|---:|---|",
    ]

    for p in report.get("platforms", []):
        pd_cnt = p["predicted_distribution"]
        pred_str = f"{pd_cnt['genuine']} / {pd_cnt['suspicious']} / {pd_cnt['uncertain']}"
        fm = p["failure_modes"]
        lines.append(
            f"| `{p['platform']}` | {p['sample_size']} | `{', '.join(p['label_provenance'])}` | "
            f"`{p['accuracy_measurable']}` | {pred_str} | "
            f"{round(p['uncertainty_rate'] * 100, 1)}% | {round(fm['short_review_rate'] * 100, 1)}% | "
            f"{round(fm['non_ascii_or_mixed_rate'] * 100, 1)}% | `{p['training_isolation']['is_disjoint']}` |"
        )

    for p in report.get("platforms", []):
        lines.extend([
            "",
            f"### Platform: `{p['platform']}`",
            "",
            f"- **Sample Size:** `{p['sample_size']}`",
            f"- **Label Provenance:** `{p['label_provenance']}`",
            f"- **Metrics Status:** `{p['metrics_status']}`",
        ])
        if p.get("explicit_notice"):
            lines.append(f"- **Important Notice:** {p['explicit_notice']}")
        if p.get("binary_metrics"):
            bm = p["binary_metrics"]
            lines.append(
                f"- **Measured Metrics:** Accuracy=`{bm['accuracy']:.4f}`, Macro-F1=`{bm['macro_f1']:.4f}`, ROC-AUC=`{bm.get('roc_auc')}`, Confusion=`{bm['confusion_matrix']['matrix']}`"
            )
        fm = p["failure_modes"]
        lines.extend([
            f"- **Language Distribution:** `{p['language_distribution']}`",
            f"- **Uncertainty Reason Counts:** `{fm['uncertainty_reason_counts']}`",
            f"- **Training Isolation (exact / normalized / near-dup):** `{p['training_isolation']['exact_overlap_count']}` / `{p['training_isolation']['normalized_overlap_count']}` / `{p['training_isolation']['near_duplicate_count']}`",
        ])

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Saved cross-platform Markdown report to: %s", path)
    return path


def run_cross_platform_evaluation(
    records: Optional[list[dict[str, Any]]] = None,
    input_path: Optional[Path | str] = None,
    credible_labels: Optional[bool] = None,
    source_description: Optional[str] = None,
    model_path: Path | str = MODEL_PATH,
    train_path: Optional[Path | str] = TRAIN_DATA_PATH,
    val_path: Optional[Path | str] = VAL_DATA_PATH,
    report_json_path: Path | str = CROSS_PLATFORM_JSON_PATH,
    report_md_path: Path | str = CROSS_PLATFORM_MD_PATH,
    random_seed: int = RANDOM_SEED,
    threshold_lower: float = UNCERTAIN_LOWER,
    threshold_upper: float = UNCERTAIN_UPPER,
) -> dict[str, Any]:
    """Run cross-platform evaluation (credible labeled metrics or unlabeled qualitative smoke test)."""
    np.random.seed(random_seed)
    model = load_model(model_path)
    cal_info = inspect_calibration_status(model)

    if records is None:
        if input_path is not None:
            records = load_cross_platform_records(input_path, credible_labels=credible_labels)
            resolved_source = str(input_path)
        else:
            records = load_local_platform_sandbox_samples()
            resolved_source = "extension/test/{fixture_amazon_in,fixture_flipkart,fixture_meesho,sample_indian_ecom}.html (unlabeled local fixtures)"
    else:
        resolved_source = source_description or "in_memory_cross_platform_records"

    if source_description:
        resolved_source = source_description

    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        plat = str(r.get("platform") or "unspecified")
        grouped.setdefault(plat, []).append(r)

    platform_results = [
        _evaluate_single_platform(
            platform=plat,
            records=plat_records,
            model=model,
            train_path=train_path,
            val_path=val_path,
            threshold_lower=threshold_lower,
            threshold_upper=threshold_upper,
        )
        for plat, plat_records in sorted(grouped.items())
    ]

    any_measurable = any(p["accuracy_measurable"] for p in platform_results)
    all_measurable = bool(platform_results) and all(p["accuracy_measurable"] for p in platform_results)
    eval_mode = (
        "credible_labeled_cross_platform_evaluation"
        if all_measurable
        else ("mixed_labeled_and_smoke" if any_measurable else "qualitative_smoke_only_unlabeled")
    )

    report: dict[str, Any] = {
        "evaluation_timestamp": datetime.now(timezone.utc).isoformat(),
        "random_seed": random_seed,
        "model_version": cal_info.get("model_version", MODEL_VERSION),
        "evaluation_mode": eval_mode,
        "source_description": resolved_source,
        "total_samples": len(records),
        "accuracy_measurable_platforms": [p["platform"] for p in platform_results if p["accuracy_measurable"]],
        "unmeasured_platforms": [p["platform"] for p in platform_results if not p["accuracy_measurable"]],
        "platforms": platform_results,
    }

    Path(report_json_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_json_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_cross_platform_markdown_report(report, save_path=report_md_path)
    return report


def main() -> None:
    """CLI entrypoint for cross-platform evaluation / qualitative smoke harness."""
    parser = argparse.ArgumentParser(
        description="Run ReviewLens cross-platform evaluation or qualitative smoke testing."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional labeled/unlabeled cross-platform CSV/JSONL path. Defaults to local unlabeled HTML sandbox fixtures.",
    )
    parser.add_argument(
        "--credible-labels",
        action="store_true",
        help="Confirm that provided dataset labels come from credible human/audited provenance.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=MODEL_PATH,
        help="Path to trained model.joblib",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=CROSS_PLATFORM_JSON_PATH,
        help="Destination path for JSON report",
    )
    parser.add_argument(
        "--report-md",
        type=Path,
        default=CROSS_PLATFORM_MD_PATH,
        help="Destination path for Markdown report",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help="Fixed random seed",
    )
    args = parser.parse_args()

    report = run_cross_platform_evaluation(
        input_path=args.input,
        credible_labels=True if args.credible_labels else None,
        model_path=args.model_path,
        report_json_path=args.report_json,
        report_md_path=args.report_md,
        random_seed=args.seed,
    )
    print(f"Cross-platform run complete ({report['evaluation_mode']}), total_samples={report['total_samples']}")
    for p in report["platforms"]:
        print(
            f"  - {p['platform']}: n={p['sample_size']}, accuracy_measurable={p['accuracy_measurable']}, "
            f"preds={p['predicted_distribution']}, uncertainty_rate={p['uncertainty_rate']}, "
            f"disjoint_from_train={p['training_isolation']['is_disjoint']}"
        )


if __name__ == "__main__":
    main()
