"""Tests for W6.4: Reproducible /analyze benchmarks, before/after artifacts, and batch-explain equivalence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ml.config import MAX_REVIEWS_PER_CALL, MODEL_PATH, REPORTS_DIR
from ml.explain import explain_review
from ml.predict import ModelService
from scripts.benchmark_analyze import (
    DEFAULT_BATCH_SIZES,
    build_benchmark_reviews,
    get_hardware_metadata,
    run_benchmark,
    summarize_latencies,
    write_benchmark_markdown,
)


def test_w6_4_benchmark_helpers_and_equivalence() -> None:
    """Verify deterministic batches, hardware metadata, summary math, and batch-explain equivalence."""
    assert DEFAULT_BATCH_SIZES == (1, 10, 25, 50, MAX_REVIEWS_PER_CALL)
    batch = build_benchmark_reviews(12)
    assert len(batch) == 12
    assert batch[0]["id"] == "bench_12_1"

    hw = get_hardware_metadata()
    assert hw["python_version"]
    assert hw["cpu_logical_cores"] >= 1

    summ = summarize_latencies([10.0, 20.0, 30.0, 40.0], batch_size=5, errors=0)
    assert summ["repetitions"] == 4
    assert summ["p50_ms"] == 25.0
    assert summ["throughput_reviews_per_sec"] == 200.0

    if not MODEL_PATH.exists():
        pytest.skip("Repository model.joblib not found")

    svc = ModelService(MODEL_PATH)
    sample = build_benchmark_reviews(5)
    out = svc.analyze(sample)
    assert len(out["results"]) == 5

    # Verify sparse-batch precomputed explanations match standalone explain_review() exactly
    for rev, res in zip(sample, out["results"]):
        standalone_reasons = explain_review(
            rev["text"],
            svc.pipeline,
            top_k=3,
            has_images=rev["has_images"],
            has_video=rev["has_video"],
            verified_purchase=rev["verified_purchase"],
        )
        assert [r["text"] for r in res["reasons"]] == [r["text"] for r in standalone_reasons]
        assert [r["reason_code"] for r in res["reasons"]] == [r["reason_code"] for r in standalone_reasons]


def test_w6_4_mini_benchmark_execution_and_reports(tmp_path: Path) -> None:
    """Run a fast reproducible mini benchmark verifying cold, warm, HTTP separation, and concurrency."""
    if not MODEL_PATH.exists():
        pytest.skip("Repository model.joblib not found")

    res = run_benchmark(batch_sizes=(1, 10, 50), repetitions=2, concurrency=2)
    assert res["model_version"]
    assert res["cold_start"]["model_load_ms"] > 0
    assert len(res["warm_backend_inference"]) == 3
    assert len(res["warm_http_sequential"]) == 3
    assert all(r["errors"] == 0 for r in res["warm_backend_inference"])
    assert all(r["errors"] == 0 for r in res["warm_http_sequential"])
    assert all(r["errors"] == 0 for r in res["warm_http_concurrent"])

    md_path = write_benchmark_markdown(res, tmp_path / "mini_bench.md")
    assert md_path.exists()
    assert "Warm HTTP `POST /analyze`" in md_path.read_text(encoding="utf-8")


def test_w6_4_saved_before_and_after_benchmark_artifacts() -> None:
    """Verify saved before/after benchmark JSONs and Markdown comparison report on disk."""
    before_path = REPORTS_DIR / "benchmark_before.json"
    after_path = REPORTS_DIR / "benchmark_after.json"
    report_md = REPORTS_DIR / "benchmark_report.md"

    assert before_path.exists()
    assert after_path.exists()
    assert report_md.exists()

    before = json.loads(before_path.read_text(encoding="utf-8"))
    after = json.loads(after_path.read_text(encoding="utf-8"))

    assert [r["batch_size"] for r in before["warm_backend_inference"]] == [1, 10, 25, 50, MAX_REVIEWS_PER_CALL]
    assert [r["batch_size"] for r in after["warm_backend_inference"]] == [1, 10, 25, 50, MAX_REVIEWS_PER_CALL]
    assert all(r["errors"] == 0 for r in after["warm_http_sequential"])
    assert "Before vs After Optimization Comparison" in report_md.read_text(encoding="utf-8")
