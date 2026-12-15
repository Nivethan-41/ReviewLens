# ReviewLens `/analyze` Performance Benchmark Report (W6.4)

- **Timestamp (UTC):** `2026-12-15T00:46:03.700941+00:00`
- **Model Version:** `0.1.0`
- **Max Supported Batch:** `200` reviews
- **Repetitions per Batch:** `8` (plus 1 warmup)
- **Concurrency Tested:** `4` workers
- **Hardware:** `Windows-10-10.0.19045-SP0`, CPU `Intel64 Family 6 Model 140 Stepping 1, GenuineIntel` (8 logical cores), RAM `15.74 GB`, Python `3.13.13`

## Cold-Start Conditions (Measured)

- Model load once (`ModelService`): `133.22 ms`
- First `ModelService.analyze(1)`: `349.59 ms`
- First `ModelService.analyze(50)`: `1651.14 ms`
- First HTTP `POST /analyze(10)` client total vs backend: `557.91 ms` (backend `299.1 ms`)

## Warm Pure Backend Inference (`ModelService.analyze`, excludes HTTP/DOM extraction)

| Batch Size | Reps | Errors | p50 (ms) | p95 (ms) | Mean (ms) | Throughput (reviews/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 0 | 38.86 | 49.57 | 40.71 | 24.56 |
| 10 | 8 | 0 | 298.98 | 309.3 | 298.48 | 33.5 |
| 25 | 8 | 0 | 733.67 | 820.23 | 753.15 | 33.19 |
| 50 | 8 | 0 | 1543.3 | 1576.83 | 1536.64 | 32.54 |
| 200 | 8 | 0 | 6069.06 | 6332.61 | 6098.14 | 32.8 |

## Warm HTTP `POST /analyze` (Separates Client Network/JSON Time from Backend Inference)

| Batch Size | Client Total p50 (ms) | Client Total p95 (ms) | Backend `processing_ms` p50 (ms) | HTTP/JSON Overhead p50 (ms) | HTTP Throughput (reviews/s) | Errors |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 50.05 | 73.63 | 40.84 | 6.33 | 17.84 | 0 |
| 10 | 332.74 | 364.14 | 321.77 | 8.44 | 29.72 | 0 |
| 25 | 816.2 | 915.94 | 788.21 | 29.62 | 30.28 | 0 |
| 50 | 1664.63 | 1914.22 | 1644.56 | 12.44 | 29.68 | 0 |
| 200 | 6792.0 | 6908.59 | 6749.79 | 44.59 | 29.6 | 0 |

## Concurrent HTTP `POST /analyze`

| Batch Size | Concurrency | Requests | Errors | Client p50 (ms) | Client p95 (ms) | Backend p50 (ms) | Wall Throughput (reviews/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 4 | 16 | 0 | 5423.15 | 6729.1 | 5378.58 | 36.81 |
| 200 | 4 | 16 | 0 | 17081.75 | 17586.53 | 16953.56 | 46.43 |

## Top Profile Hotspots (`batch=200`)

| Function | Calls | Self Time (ms) | Cumulative Time (ms) |
|---|---:|---:|---:|
| `predict.py:181:analyze` | 1 | 13.01 | 10082.65 |
| `explain.py:694:explain_review` | 200 | 95.18 | 8966.79 |
| `explain.py:451:_extract_language_reason` | 200 | 966.5 | 8572.36 |
| `pipeline.py:1192:get_feature_names_out` | 400 | 29.22 | 5148.31 |
| `pipeline.py:1739:get_feature_names_out` | 200 | 50.55 | 5119.26 |
| `text.py:1469:get_feature_names_out` | 400 | 792.92 | 2838.99 |
| `pipeline.py:1002:transform` | 402 | 13.36 | 2736.49 |
| `_set_output.py:314:wrapped` | 804 | 7.87 | 2556.47 |
| `pipeline.py:1942:transform` | 201 | 6.22 | 2540.86 |
| `pipeline.py:1767:_add_prefix_for_feature_names_out` | 200 | 800.63 | 2199.47 |
| `parallel.py:54:__call__` | 201 | 2.12 | 1993.18 |
| `parallel.py:1969:__call__` | 201 | 4.97 | 1989.87 |
