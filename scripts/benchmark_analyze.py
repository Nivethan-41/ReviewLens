"""Reproducible benchmark & profiler for ReviewLens /analyze (W6.4).

Measures:
- Cold model load and cold first-request latency
- Warm pure backend inference (ModelService.analyze) across batch sizes [1, 10, 25, 50, MAX_REVIEWS_PER_CALL]
- Warm HTTP /analyze latency separating client HTTP/serialization overhead from backend processing_ms
- Concurrent HTTP /analyze throughput (e.g., concurrency=4)
- cProfile hotspot breakdown for batch size 200 to guide measured optimizations
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import cProfile
import ctypes
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import platform
import pstats
import socket
import threading
import time
from typing import Any, Optional
import urllib.request

import numpy as np
import uvicorn

from api.main import app
from ml.config import (
    MAX_REVIEWS_PER_CALL,
    MODEL_PATH,
    MODEL_VERSION,
    REPORTS_DIR,
)
from ml.predict import ModelService

DEFAULT_BATCH_SIZES: tuple[int, ...] = (1, 10, 25, 50, MAX_REVIEWS_PER_CALL)

SAMPLE_REVIEW_TEMPLATES: list[dict[str, Any]] = [
    {
        "text": "I purchased this wireless mouse three weeks ago for daily office work. Battery lasts around two weeks and clicks are quiet.",
        "rating": 5,
        "date": "2026-10-02",
        "has_images": True,
        "has_video": False,
        "verified_purchase": True,
    },
    {
        "text": "AMAZING PRODUCT!! BEST PURCHASE EVER!! 100% RECOMMEND TO EVERYONE DO NOT HESITATE BUY NOW WOW!!!",
        "rating": 5,
        "date": "2026-10-15",
        "has_images": False,
        "has_video": False,
        "verified_purchase": False,
    },
    {
        "text": "Decent stainless kettle for boiling tea water. Cord could be a little longer for our counter.",
        "rating": 4,
        "date": "2026-10-08",
        "has_images": False,
        "has_video": True,
        "verified_purchase": True,
    },
    {
        "text": "INCREDIBLE QUALITY TOP NOTCH FIVE STARS BEST ITEM ON MARKET BUY TODAY MUST HAVE!!!",
        "rating": 5,
        "date": "2026-10-15",
        "has_images": False,
        "has_video": False,
        "verified_purchase": None,
    },
    {
        "text": "Stopped charging after four days of normal use. Customer replacement took one week.",
        "rating": 2,
        "date": "2026-10-11",
        "has_images": True,
        "has_video": False,
        "verified_purchase": True,
    },
]


def build_benchmark_reviews(batch_size: int) -> list[dict[str, Any]]:
    """Build deterministic representative review batches of any valid size."""
    reviews: list[dict[str, Any]] = []
    for i in range(batch_size):
        tpl = SAMPLE_REVIEW_TEMPLATES[i % len(SAMPLE_REVIEW_TEMPLATES)]
        reviews.append({
            "id": f"bench_{batch_size}_{i + 1}",
            "text": f"{tpl['text']} Sample variant {i + 1}.",
            "rating": tpl["rating"],
            "date": tpl["date"],
            "has_images": tpl["has_images"],
            "has_video": tpl["has_video"],
            "verified_purchase": tpl["verified_purchase"],
        })
    return reviews


def get_hardware_metadata() -> dict[str, Any]:
    """Collect real host hardware and runtime metadata without guessing values."""
    total_ram_gb: Optional[float] = None
    if os.name == "nt":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                total_ram_gb = round(stat.ullTotalPhys / (1024**3), 2)
        except Exception:
            total_ram_gb = None
    elif hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            total_ram_gb = round((pages * page_size) / (1024**3), 2)
        except Exception:
            total_ram_gb = None

    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "python_version": platform.python_version(),
        "cpu_logical_cores": os.cpu_count(),
        "total_ram_gb": total_ram_gb,
    }


def summarize_latencies(latencies_ms: list[float], batch_size: int, errors: int = 0) -> dict[str, Any]:
    """Compute p50, p95, mean, min, max, and throughput from measured latency samples."""
    if not latencies_ms:
        return {
            "batch_size": batch_size,
            "repetitions": 0,
            "errors": errors,
            "p50_ms": None,
            "p95_ms": None,
            "mean_ms": None,
            "min_ms": None,
            "max_ms": None,
            "throughput_reviews_per_sec": 0.0,
        }
    arr = np.asarray(latencies_ms, dtype=float)
    mean_ms = float(np.mean(arr))
    total_sec = float(np.sum(arr)) / 1000.0
    total_reviews = batch_size * len(latencies_ms)
    return {
        "batch_size": batch_size,
        "repetitions": len(latencies_ms),
        "errors": errors,
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "mean_ms": round(mean_ms, 2),
        "min_ms": round(float(np.min(arr)), 2),
        "max_ms": round(float(np.max(arr)), 2),
        "throughput_reviews_per_sec": round(total_reviews / total_sec, 2) if total_sec > 0 else 0.0,
    }


def _start_local_uvicorn():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(cfg)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.perf_counter() + 15.0
    while not server.started and time.perf_counter() < deadline:
        time.sleep(0.05)
    if not server.started:
        raise RuntimeError("Local uvicorn benchmark server failed to start")
    return server, thread, f"http://127.0.0.1:{port}"


def _post_analyze_http(url: str, payload_bytes: bytes, timeout: float = 30.0) -> tuple[float, float, int]:
    """Perform a raw HTTP POST /analyze returning (client_total_ms, server_processing_ms, status_code)."""
    req = urllib.request.Request(
        f"{url}/analyze",
        data=payload_bytes,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read()
        client_ms = (time.perf_counter() - t0) * 1000.0
        parsed = json.loads(body.decode("utf-8"))
        return client_ms, float(parsed.get("processing_ms", 0.0)), resp.status


def profile_max_batch_hotspots(service: ModelService, batch_size: int = MAX_REVIEWS_PER_CALL) -> list[dict[str, Any]]:
    """Run cProfile on a single warm ModelService.analyze call and extract top cumulative hotspots."""
    reviews = build_benchmark_reviews(batch_size)
    service.analyze(reviews[:5])  # warmup

    profiler = cProfile.Profile()
    profiler.enable()
    service.analyze(reviews)
    profiler.disable()

    stream = io.StringIO()
    stats = pstats.Stats(profiler, stream=stream).sort_stats("cumtime")
    hotspots: list[dict[str, Any]] = []
    # stats.stats maps (filename, line, funcname) -> (cc, nc, tt, ct, callers)
    sorted_entries = sorted(stats.stats.items(), key=lambda kv: kv[1][3], reverse=True)
    for (fname, lineno, funcname), (cc, nc, tt, ct, _callers) in sorted_entries[:12]:
        hotspots.append({
            "function": f"{Path(fname).name}:{lineno}:{funcname}",
            "calls": nc,
            "tottime_ms": round(tt * 1000.0, 2),
            "cumtime_ms": round(ct * 1000.0, 2),
        })
    return hotspots


def run_benchmark(
    batch_sizes: tuple[int, ...] = DEFAULT_BATCH_SIZES,
    repetitions: int = 8,
    concurrency: int = 4,
    model_path: Path | str = MODEL_PATH,
) -> dict[str, Any]:
    """Execute cold, warm pure-inference, warm HTTP, and concurrent /analyze benchmarks."""
    hardware = get_hardware_metadata()

    # 1. Cold start: load ModelService once and run first batch=1 and batch=50
    t_load0 = time.perf_counter()
    service = ModelService(model_path)
    cold_model_load_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)

    t_cold1 = time.perf_counter()
    service.analyze(build_benchmark_reviews(1))
    cold_first_1_ms = round((time.perf_counter() - t_cold1) * 1000.0, 2)

    t_cold50 = time.perf_counter()
    service.analyze(build_benchmark_reviews(50))
    cold_first_50_ms = round((time.perf_counter() - t_cold50) * 1000.0, 2)

    # 2. Warm pure backend inference (excludes HTTP/extraction)
    warm_inference_results: list[dict[str, Any]] = []
    for bsize in batch_sizes:
        reviews = build_benchmark_reviews(bsize)
        service.analyze(reviews)  # warmup
        times_ms: list[float] = []
        errors = 0
        for _ in range(repetitions):
            t0 = time.perf_counter()
            try:
                service.analyze(reviews)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
            except Exception:
                errors += 1
        warm_inference_results.append(summarize_latencies(times_ms, bsize, errors=errors))

    # 3. Profile bottlenecks on max supported batch
    max_batch = max(batch_sizes)
    hotspots = profile_max_batch_hotspots(service, batch_size=max_batch)

    # 4. Warm HTTP /analyze via live ephemeral uvicorn (separating HTTP overhead vs backend inference)
    server, thread, base_url = _start_local_uvicorn()
    http_sequential_results: list[dict[str, Any]] = []
    http_concurrent_results: list[dict[str, Any]] = []

    try:
        # Cold HTTP first request timing
        cold_payload = json.dumps({"reviews": build_benchmark_reviews(10)}).encode("utf-8")
        cold_http_ms, cold_http_proc_ms, _ = _post_analyze_http(base_url, cold_payload)

        for bsize in batch_sizes:
            payload_bytes = json.dumps({"reviews": build_benchmark_reviews(bsize)}).encode("utf-8")
            _post_analyze_http(base_url, payload_bytes)  # warmup
            client_times: list[float] = []
            server_times: list[float] = []
            overhead_times: list[float] = []
            errors = 0
            for _ in range(repetitions):
                try:
                    c_ms, s_ms, status_code = _post_analyze_http(base_url, payload_bytes)
                    if status_code != 200:
                        errors += 1
                        continue
                    client_times.append(c_ms)
                    server_times.append(s_ms)
                    overhead_times.append(max(0.0, c_ms - s_ms))
                except Exception:
                    errors += 1

            client_summary = summarize_latencies(client_times, bsize, errors=errors)
            server_summary = summarize_latencies(server_times, bsize, errors=errors)
            overhead_summary = summarize_latencies(overhead_times, bsize, errors=errors)
            http_sequential_results.append({
                "batch_size": bsize,
                "repetitions": repetitions,
                "errors": errors,
                "client_total_p50_ms": client_summary["p50_ms"],
                "client_total_p95_ms": client_summary["p95_ms"],
                "backend_processing_p50_ms": server_summary["p50_ms"],
                "backend_processing_p95_ms": server_summary["p95_ms"],
                "network_serialization_overhead_p50_ms": overhead_summary["p50_ms"],
                "http_throughput_reviews_per_sec": client_summary["throughput_reviews_per_sec"],
            })

        # Concurrent HTTP requests (batch sizes 50 and max batch)
        for bsize in (50, max_batch):
            if bsize not in batch_sizes and bsize != max_batch:
                continue
            payload_bytes = json.dumps({"reviews": build_benchmark_reviews(bsize)}).encode("utf-8")
            total_reqs = concurrency * max(2, repetitions // 2)
            conc_client_times: list[float] = []
            conc_server_times: list[float] = []
            conc_errors = 0
            t_wall0 = time.perf_counter()

            def _worker(_idx: int) -> tuple[Optional[float], Optional[float], bool]:
                try:
                    c_ms, s_ms, sc = _post_analyze_http(base_url, payload_bytes)
                    return c_ms, s_ms, sc == 200
                except Exception:
                    return None, None, False

            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                for c_ms, s_ms, ok in pool.map(_worker, range(total_reqs)):
                    if ok and c_ms is not None and s_ms is not None:
                        conc_client_times.append(c_ms)
                        conc_server_times.append(s_ms)
                    else:
                        conc_errors += 1

            wall_sec = time.perf_counter() - t_wall0
            cs = summarize_latencies(conc_client_times, bsize, errors=conc_errors)
            ss = summarize_latencies(conc_server_times, bsize, errors=conc_errors)
            http_concurrent_results.append({
                "batch_size": bsize,
                "concurrency": concurrency,
                "total_requests": total_reqs,
                "errors": conc_errors,
                "client_p50_ms": cs["p50_ms"],
                "client_p95_ms": cs["p95_ms"],
                "backend_p50_ms": ss["p50_ms"],
                "backend_p95_ms": ss["p95_ms"],
                "wall_throughput_reviews_per_sec": round((len(conc_client_times) * bsize) / wall_sec, 2)
                if wall_sec > 0
                else 0.0,
            })
    finally:
        server.should_exit = True
        thread.join(timeout=5)

    return {
        "benchmark_timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": MODEL_VERSION,
        "max_reviews_per_call": MAX_REVIEWS_PER_CALL,
        "repetitions_per_batch": repetitions,
        "concurrency": concurrency,
        "hardware": hardware,
        "cold_start": {
            "model_load_ms": cold_model_load_ms,
            "first_analyze_1_ms": cold_first_1_ms,
            "first_analyze_50_ms": cold_first_50_ms,
            "first_http_10_total_ms": round(cold_http_ms, 2),
            "first_http_10_backend_ms": round(cold_http_proc_ms, 2),
        },
        "warm_backend_inference": warm_inference_results,
        "warm_http_sequential": http_sequential_results,
        "warm_http_concurrent": http_concurrent_results,
        "max_batch_profile_hotspots": hotspots,
    }


def write_benchmark_markdown(
    after_data: dict[str, Any],
    save_path: Path | str,
    before_data: Optional[dict[str, Any]] = None,
) -> Path:
    """Write a readable Markdown benchmark report (with optional before/after table)."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    hw = after_data["hardware"]
    cs = after_data["cold_start"]

    lines: list[str] = [
        "# ReviewLens `/analyze` Performance Benchmark Report (W6.4)",
        "",
        f"- **Timestamp (UTC):** `{after_data['benchmark_timestamp']}`",
        f"- **Model Version:** `{after_data['model_version']}`",
        f"- **Max Supported Batch:** `{after_data['max_reviews_per_call']}` reviews",
        f"- **Repetitions per Batch:** `{after_data['repetitions_per_batch']}` (plus 1 warmup)",
        f"- **Concurrency Tested:** `{after_data['concurrency']}` workers",
        f"- **Hardware:** `{hw['os']}`, CPU `{hw['processor']}` ({hw['cpu_logical_cores']} logical cores), RAM `{hw['total_ram_gb']} GB`, Python `{hw['python_version']}`",
        "",
        "## Cold-Start Conditions (Measured)",
        "",
        f"- Model load once (`ModelService`): `{cs['model_load_ms']} ms`",
        f"- First `ModelService.analyze(1)`: `{cs['first_analyze_1_ms']} ms`",
        f"- First `ModelService.analyze(50)`: `{cs['first_analyze_50_ms']} ms`",
        f"- First HTTP `POST /analyze(10)` client total vs backend: `{cs['first_http_10_total_ms']} ms` (backend `{cs['first_http_10_backend_ms']} ms`)",
        "",
        "## Warm Pure Backend Inference (`ModelService.analyze`, excludes HTTP/DOM extraction)",
        "",
        "| Batch Size | Reps | Errors | p50 (ms) | p95 (ms) | Mean (ms) | Throughput (reviews/s) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in after_data["warm_backend_inference"]:
        lines.append(
            f"| {row['batch_size']} | {row['repetitions']} | {row['errors']} | "
            f"{row['p50_ms']} | {row['p95_ms']} | {row['mean_ms']} | {row['throughput_reviews_per_sec']} |"
        )

    lines.extend([
        "",
        "## Warm HTTP `POST /analyze` (Separates Client Network/JSON Time from Backend Inference)",
        "",
        "| Batch Size | Client Total p50 (ms) | Client Total p95 (ms) | Backend `processing_ms` p50 (ms) | HTTP/JSON Overhead p50 (ms) | HTTP Throughput (reviews/s) | Errors |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in after_data["warm_http_sequential"]:
        lines.append(
            f"| {row['batch_size']} | {row['client_total_p50_ms']} | {row['client_total_p95_ms']} | "
            f"{row['backend_processing_p50_ms']} | {row['network_serialization_overhead_p50_ms']} | "
            f"{row['http_throughput_reviews_per_sec']} | {row['errors']} |"
        )

    lines.extend([
        "",
        "## Concurrent HTTP `POST /analyze`",
        "",
        "| Batch Size | Concurrency | Requests | Errors | Client p50 (ms) | Client p95 (ms) | Backend p50 (ms) | Wall Throughput (reviews/s) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in after_data["warm_http_concurrent"]:
        lines.append(
            f"| {row['batch_size']} | {row['concurrency']} | {row['total_requests']} | {row['errors']} | "
            f"{row['client_p50_ms']} | {row['client_p95_ms']} | {row['backend_p50_ms']} | {row['wall_throughput_reviews_per_sec']} |"
        )

    if before_data is not None:
        before_inf = {r["batch_size"]: r for r in before_data.get("warm_backend_inference", [])}
        before_http = {r["batch_size"]: r for r in before_data.get("warm_http_sequential", [])}
        lines.extend([
            "",
            "## Before vs After Optimization Comparison (Identical Benchmark)",
            "",
            "| Batch Size | Before Inference p50 (ms) | After Inference p50 (ms) | Speedup | Before HTTP p50 (ms) | After HTTP p50 (ms) |",
            "|---:|---:|---:|---:|---:|---:|",
        ])
        for row in after_data["warm_backend_inference"]:
            bsize = row["batch_size"]
            b_inf = before_inf.get(bsize)
            b_h = before_http.get(bsize)
            a_h = next((x for x in after_data["warm_http_sequential"] if x["batch_size"] == bsize), None)
            if b_inf and b_inf["p50_ms"] and row["p50_ms"]:
                speedup = f"{round(b_inf['p50_ms'] / row['p50_ms'], 2)}x"
            else:
                speedup = "N/A"
            lines.append(
                f"| {bsize} | {b_inf['p50_ms'] if b_inf else 'N/A'} | {row['p50_ms']} | {speedup} | "
                f"{b_h['client_total_p50_ms'] if b_h else 'N/A'} | {a_h['client_total_p50_ms'] if a_h else 'N/A'} |"
            )

    lines.extend([
        "",
        f"## Top Profile Hotspots (`batch={after_data['max_reviews_per_call']}`)",
        "",
        "| Function | Calls | Self Time (ms) | Cumulative Time (ms) |",
        "|---|---:|---:|---:|",
    ])
    for h in after_data.get("max_batch_profile_hotspots", []):
        lines.append(f"| `{h['function']}` | {h['calls']} | {h['tottime_ms']} | {h['cumtime_ms']} |")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ReviewLens /analyze across batch sizes.")
    parser.add_argument("--reps", type=int, default=8, help="Repetitions per batch size (default: 8)")
    parser.add_argument("--concurrency", type=int, default=4, help="Concurrent HTTP workers (default: 4)")
    parser.add_argument(
        "--save-json",
        type=Path,
        default=REPORTS_DIR / "benchmark_results.json",
        help="Output JSON path",
    )
    parser.add_argument(
        "--save-md",
        type=Path,
        default=REPORTS_DIR / "benchmark_report.md",
        help="Output Markdown path",
    )
    parser.add_argument(
        "--before-json",
        type=Path,
        default=None,
        help="Optional baseline JSON to include before/after comparison table",
    )
    args = parser.parse_args()

    result = run_benchmark(repetitions=args.reps, concurrency=args.concurrency)
    args.save_json.parent.mkdir(parents=True, exist_ok=True)
    args.save_json.write_text(json.dumps(result, indent=2), encoding="utf-8")

    before_data = None
    if args.before_json and args.before_json.exists():
        before_data = json.loads(args.before_json.read_text(encoding="utf-8"))

    write_benchmark_markdown(result, save_path=args.save_md, before_data=before_data)

    print(f"Benchmark saved to {args.save_json} and {args.save_md}")
    for r in result["warm_backend_inference"]:
        print(f"  backend batch={r['batch_size']}: p50={r['p50_ms']}ms, p95={r['p95_ms']}ms, thr={r['throughput_reviews_per_sec']} rev/s")
    for h in result["max_batch_profile_hotspots"][:6]:
        print(f"  hotspot: {h['function']} calls={h['calls']} cum={h['cumtime_ms']}ms")


if __name__ == "__main__":
    main()
