# ReviewLens `/analyze` Performance Benchmark Report (W6.4)

- **Timestamp (UTC):** `2026-12-15T00:47:46.859513+00:00`
- **Model Version:** `0.1.0`
- **Max Supported Batch:** `200` reviews
- **Repetitions per Batch:** `8` (plus 1 warmup)
- **Concurrency Tested:** `4` workers
- **Hardware:** `Windows-10-10.0.19045-SP0`, CPU `Intel64 Family 6 Model 140 Stepping 1, GenuineIntel` (8 logical cores), RAM `15.74 GB`, Python `3.13.13`

## Cold-Start Conditions (Measured)

- Model load once (`ModelService`): `68.72 ms`
- First `ModelService.analyze(1)`: `165.81 ms`
- First `ModelService.analyze(50)`: `54.69 ms`
- First HTTP `POST /analyze(10)` client total vs backend: `105.22 ms` (backend `24.2 ms`)

## Warm Pure Backend Inference (`ModelService.analyze`, excludes HTTP/DOM extraction)

| Batch Size | Reps | Errors | p50 (ms) | p95 (ms) | Mean (ms) | Throughput (reviews/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 0 | 5.72 | 6.58 | 5.85 | 170.83 |
| 10 | 8 | 0 | 16.52 | 17.45 | 16.47 | 607.17 |
| 25 | 8 | 0 | 29.92 | 32.04 | 30.49 | 819.98 |
| 50 | 8 | 0 | 55.65 | 57.56 | 55.7 | 897.7 |
| 200 | 8 | 0 | 271.84 | 296.72 | 274.33 | 729.04 |

## Warm HTTP `POST /analyze` (Separates Client Network/JSON Time from Backend Inference)

| Batch Size | Client Total p50 (ms) | Client Total p95 (ms) | Backend `processing_ms` p50 (ms) | HTTP/JSON Overhead p50 (ms) | HTTP Throughput (reviews/s) | Errors |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 28.31 | 35.69 | 7.69 | 20.49 | 36.95 | 0 |
| 10 | 39.06 | 66.32 | 29.41 | 4.61 | 229.53 | 0 |
| 25 | 62.69 | 107.98 | 51.49 | 7.09 | 359.41 | 0 |
| 50 | 95.73 | 124.39 | 77.84 | 15.17 | 507.11 | 0 |
| 200 | 346.9 | 399.27 | 314.83 | 29.69 | 577.31 | 0 |

## Concurrent HTTP `POST /analyze`

| Batch Size | Concurrency | Requests | Errors | Client p50 (ms) | Client p95 (ms) | Backend p50 (ms) | Wall Throughput (reviews/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 4 | 16 | 0 | 329.29 | 386.29 | 312.72 | 598.91 |
| 200 | 4 | 16 | 0 | 1520.28 | 1714.2 | 1468.19 | 516.14 |

## Before vs After Optimization Comparison (Identical Benchmark)

| Batch Size | Before Inference p50 (ms) | After Inference p50 (ms) | Speedup | Before HTTP p50 (ms) | After HTTP p50 (ms) |
|---:|---:|---:|---:|---:|---:|
| 1 | 38.86 | 5.72 | 6.79x | 50.05 | 28.31 |
| 10 | 298.98 | 16.52 | 18.1x | 332.74 | 39.06 |
| 25 | 733.67 | 29.92 | 24.52x | 816.2 | 62.69 |
| 50 | 1543.3 | 55.65 | 27.73x | 1664.63 | 95.73 |
| 200 | 6069.06 | 271.84 | 22.33x | 6792.0 | 346.9 |

## Top Profile Hotspots (`batch=200`)

| Function | Calls | Self Time (ms) | Cumulative Time (ms) |
|---|---:|---:|---:|
| `predict.py:190:analyze` | 1 | 3.33 | 541.04 |
| `reliability.py:1498:compute_reliability` | 1 | 1.91 | 210.06 |
| `reliability.py:171:detect_near_duplicates` | 1 | 38.58 | 182.24 |
| `pipeline.py:1002:transform` | 2 | 0.07 | 140.56 |
| `_set_output.py:314:wrapped` | 4 | 0.06 | 140.16 |
| `pipeline.py:1942:transform` | 1 | 0.02 | 140.09 |
| `parallel.py:54:__call__` | 1 | 0.01 | 138.19 |
| `parallel.py:1969:__call__` | 1 | 0.02 | 138.18 |
| `parallel.py:1888:_get_sequential_output` | 5 | 0.03 | 138.12 |
| `parallel.py:140:__call__` | 3 | 0.16 | 137.95 |
| `pipeline.py:1442:_transform_one` | 3 | 0.01 | 137.54 |
| `features.py:127:_compute_single` | 400 | 7.53 | 112.33 |
