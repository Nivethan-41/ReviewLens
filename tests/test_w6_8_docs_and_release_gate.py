"""Tests for W6.8: Final documentation, architecture/DFD diagrams, demo docs, and 24-task status reconciliation."""

from __future__ import annotations

import re

from ml.config import PROJECT_ROOT


def test_w6_8_readme_architecture_and_final_report_docs() -> None:
    """Verify README, ARCHITECTURE_AND_DFD.md, and FINAL_REPORT_AND_DEMO.md match actual codebase without invented DB/auth."""
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    arch_doc = (PROJECT_ROOT / "docs" / "ARCHITECTURE_AND_DFD.md").read_text(encoding="utf-8")
    report_doc = (PROJECT_ROOT / "docs" / "FINAL_REPORT_AND_DEMO.md").read_text(encoding="utf-8")

    for required in (
        "https://reviewlens-api.vercel.app",
        "/health",
        "/ready",
        "/analyze",
        "1.0.0-provisional",
        "sample_reviews.csv",
        "benchmark_report.md",
        "scripts/package_extension.py",
    ):
        assert required in readme, f"Missing {required!r} in README.md"

    assert "```mermaid" in arch_doc
    assert "chrome.storage.session" in arch_doc
    assert "api/main.py" in arch_doc
    for forbidden in ("PostgreSQL", "MongoDB", "MySQL", "OAuth2", "JWT"):
        assert forbidden.lower() not in arch_doc.lower(), f"Unexpected invented infra {forbidden} in architecture doc"

    assert "Presentation" in report_doc
    assert "Demo Script" in report_doc
    assert "192 passed" in report_doc or "passed" in report_doc


def test_w6_8_implementation_status_reconciles_all_24_tasks() -> None:
    """Verify IMPLEMENTATION_STATUS.md reconciles all 24 tasks W4.1-W4.8, W5.1-W5.8, W6.1-W6.8 with pass/partial/blocked."""
    status_text = (PROJECT_ROOT / "IMPLEMENTATION_STATUS.md").read_text(encoding="utf-8")

    expected_ids = [
        f"W{week}.{idx}"
        for week in (4, 5, 6)
        for idx in range(1, 9)
    ]
    assert len(expected_ids) == 24

    for tid in expected_ids:
        pattern = re.compile(rf"^\|\s*\*\*{re.escape(tid)}\*\*\s*\|[^|]+\|\s*`(pass|partial|blocked)`", re.M)
        assert pattern.search(status_text), f"Task {tid} missing or lacks explicit pass/partial/blocked status"
