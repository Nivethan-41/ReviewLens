"""Regression tests and max-batch benchmark for W4.3 near-duplicate detection."""

from __future__ import annotations

import time
from fastapi.testclient import TestClient
import pytest

from api.main import app
from ml.config import MODEL_PATH, NEAR_DUPLICATE_MAX_BATCH_SIZE
from ml.predict import ModelService
from ml.reliability import detect_near_duplicates


def test_w4_3_normalized_exact_copies_and_groups() -> None:
    """Verify normalized exact copies (case/HTML/URL/punctuation) are matched with group metadata."""
    reviews = [
        {
            "id": "r_a",
            "text": "<p>This wireless mouse works smoothly for office work and battery lasts three weeks!</p>",
        },
        {
            "id": "r_b",
            "text": "this wireless mouse works smoothly for office work and battery lasts three weeks https://spam.example.com",
        },
        {
            "id": "r_c",
            "text": "The stainless steel kettle boils water quickly and has a sturdy lid.",
        },
    ]
    report = detect_near_duplicates(reviews)
    assert report["duplicate_review_count"] == 2
    assert report["duplicate_group_count"] == 1
    assert report["near_duplicate_score"] == pytest.approx(1.0 - 2 / 3, abs=1e-4)

    assert len(report["matches"]) == 1
    match = report["matches"][0]
    assert match["review_id"] == "r_a"
    assert match["matched_review_id"] == "r_b"
    assert match["similarity"] == 1.0
    assert match["match_type"] == "exact_normalized"
    assert match["duplicate_group"] == 1

    assert report["groups"] == [
        {
            "group_id": 1,
            "review_ids": ["r_a", "r_b"],
            "max_similarity": 1.0,
            "match_type": "exact_normalized",
        }
    ]


def test_w4_3_paraphrase_like_overlap_and_unrelated_text() -> None:
    """Verify paraphrase-like overlap is detected while unrelated reviews are not flagged."""
    reviews = [
        {
            "id": "p1",
            "text": "Great wireless headphones, battery lasts 20 hours and sound quality is very crisp.",
        },
        {
            "id": "p2",
            "text": "Great wireless headphone, the battery lasts 20 hours and sound quality is super crisp.",
        },
        {
            "id": "u1",
            "text": "Running shoes offer firm cushioning around the arch and fit slightly narrow.",
        },
        {
            "id": "u2",
            "text": "Ceramic mug retains heat for thirty minutes and washes easily in the dishwasher.",
        },
    ]
    report = detect_near_duplicates(reviews)
    assert report["duplicate_review_count"] == 2
    assert report["duplicate_group_count"] == 1
    match = report["matches"][0]
    assert {match["review_id"], match["matched_review_id"]} == {"p1", "p2"}
    assert match["match_type"] == "near_duplicate"
    assert 0.85 <= match["similarity"] < 1.0


def test_w4_3_common_short_phrases_not_flagged() -> None:
    """Verify common short phrases below min length are excluded and not flagged."""
    reviews = [
        {"id": "s1", "text": "Good product."},
        {"id": "s2", "text": "Good product!"},
        {"id": "s3", "text": "Value for money"},
        {"id": "s4", "text": "Value for money."},
        {"id": "s5", "text": "Nice quality"},
    ]
    report = detect_near_duplicates(reviews)
    assert report["duplicate_review_count"] == 0
    assert report["duplicate_group_count"] == 0
    assert report["matches"] == []
    assert report["excluded_short_count"] == 5
    assert report["near_duplicate_score"] == 1.0


def test_w4_3_empty_single_self_match_and_bounded_batch() -> None:
    """Verify empty batch, single review, self-match guard, and batch upper bound."""
    empty_rep = detect_near_duplicates([])
    assert empty_rep["near_duplicate_score"] == 1.0
    assert empty_rep["duplicate_review_count"] == 0
    assert empty_rep["matches"] == []

    single_rep = detect_near_duplicates([{"id": "only", "text": "Detailed single review with concrete battery metrics."}])
    assert single_rep["near_duplicate_score"] == 1.0
    assert single_rep["duplicate_review_count"] == 0

    too_large = [
        {"id": f"x{i}", "text": f"Long enough review number {i} for duplicate batch limit check."}
        for i in range(NEAR_DUPLICATE_MAX_BATCH_SIZE + 1)
    ]
    with pytest.raises(ValueError, match="exceeds maximum supported"):
        detect_near_duplicates(too_large)


def test_w4_3_extraction_artifacts_not_counted_as_suspicious() -> None:
    """Verify repeated explicit IDs (extraction artifacts) do not inflate suspicious_count or near-duplicates."""
    service = ModelService(MODEL_PATH)
    reviews = [
        {
            "id": "amz-dup-id",
            "text": "AMAZING PRODUCT!! BEST PURCHASE EVER!! 100% RECOMMEND TO EVERYONE BUY NOW WOW!!!",
            "rating": 5,
        },
        {
            "id": "amz-dup-id",  # Duplicate extraction artifact of same ID
            "text": "AMAZING PRODUCT!! BEST PURCHASE EVER!! 100% RECOMMEND TO EVERYONE BUY NOW WOW!!!",
            "rating": 5,
        },
        {
            "id": "amz-gen-1",
            "text": "I bought this blender 3 months ago and it blends frozen fruits smoothly every morning.",
            "rating": 4,
        },
    ]

    out = service.analyze(reviews)
    assert out["summary"]["total"] == 2
    assert out["summary"]["suspicious_count"] == 1
    assert out["summary"]["suspicious_pct"] == 50.0
    assert out["summary"]["near_duplicate_count"] == 0
    assert out["summary"]["near_duplicate_matches"] == []

    # Same contract via FastAPI POST /analyze
    with TestClient(app) as client:
        resp = client.post("/analyze", json={"reviews": reviews})
    assert resp.status_code == 200
    data = resp.json()
    assert data["summary"]["total"] == 2
    assert data["summary"]["suspicious_count"] == 1
    assert data["summary"]["near_duplicate_count"] == 0


def test_w4_3_benchmark_maximum_supported_batch() -> None:
    """Benchmark detect_near_duplicates on the maximum supported batch size (200 reviews)."""
    import random

    rng = random.Random(42)
    vocab = [
        "battery", "keyboard", "kettle", "zipper", "cushion", "speaker", "router", "ceramic",
        "stainless", "aluminum", "fabric", "stitching", "handle", "screen", "charger", "adapter",
        "motor", "filter", "sensor", "hinge", "coating", "strap", "buckle", "display",
        "brightness", "contrast", "latency", "bluetooth", "ethernet", "firmware", "warranty", "manual",
        "commute", "kitchen", "office", "travel", "camping", "bedroom", "studio", "workshop",
        "smooth", "quiet", "durable", "compact", "sturdy", "narrow", "warm", "crisp",
        "reliable", "responsive", "breathable", "waterproof", "portable", "heavy", "lightweight", "rigid",
        "morning", "evening", "weekend", "winter", "summer", "monsoon", "flight", "meeting",
        "three", "four", "seven", "twelve", "twenty", "thirty", "forty", "ninety",
        "minutes", "hours", "weeks", "months", "ounces", "grams", "inches", "degrees",
        "arrived", "installed", "packed", "washed", "paired", "tested", "charged", "replaced",
        "cleanly", "evenly", "quickly", "steadily", "comfortably", "securely", "silently", "accurately",
    ]

    batch = []
    for i in range(NEAR_DUPLICATE_MAX_BATCH_SIZE):
        words = rng.sample(vocab, 14)
        batch.append({
            "id": f"b_{i}",
            "text": f"Observation {i}: " + " ".join(words) + ".",
        })

    # Include one exact duplicate pair inside the 200-item batch
    batch[50]["text"] = batch[10]["text"]

    start = time.perf_counter()
    report = detect_near_duplicates(batch)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    assert report["duplicate_review_count"] == 2
    assert report["duplicate_group_count"] == 1
    assert elapsed_ms < 2000.0, f"200-review duplicate check took {elapsed_ms:.2f} ms"
    print(f"\n[W4.3 Benchmark] batch={NEAR_DUPLICATE_MAX_BATCH_SIZE} elapsed_ms={elapsed_ms:.2f}")
