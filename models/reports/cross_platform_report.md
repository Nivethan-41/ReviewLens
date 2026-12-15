# ReviewLens Cross-Platform Evaluation & Smoke Report (W6.3)

- **Evaluation Timestamp (UTC):** `2026-12-15T02:50:24.792437+00:00`
- **Model Version:** `0.1.0`
- **Fixed Random Seed:** `42`
- **Evaluation Mode:** `qualitative_smoke_only_unlabeled`
- **Data Source:** `in_memory_cross_platform_records`
- **Total Samples Evaluated:** `13`

## Platform Comparison Summary

| Platform | Samples | Provenance | Accuracy Measurable | Predictions (G / S / U) | Uncertainty Rate | Short Review Rate | Non-ASCII Rate | Disjoint From Train |
|---|---:|---|---|---|---:|---:|---:|---|
| `amazon_in` | 5 | `unlabeled_local_sandbox_fixture` | `False` | 0 / 4 / 1 | 20.0% | 0.0% | 0.0% | `True` |
| `flipkart` | 5 | `unlabeled_local_sandbox_fixture` | `False` | 0 / 4 / 1 | 20.0% | 0.0% | 0.0% | `True` |
| `meesho` | 3 | `unlabeled_local_sandbox_fixture` | `False` | 1 / 1 / 1 | 33.3% | 0.0% | 0.0% | `True` |

### Platform: `amazon_in`

- **Sample Size:** `5`
- **Label Provenance:** `['unlabeled_local_sandbox_fixture']`
- **Metrics Status:** `unmeasured_no_credible_labels`
- **Important Notice:** Accuracy cannot be measured because credible ground-truth labels are unavailable; results represent qualitative smoke diagnostics only and do not measure generalization.
- **Language Distribution:** `{'ascii_english_like': 5}`
- **Uncertainty Reason Counts:** `{'borderline_probability': 1}`
- **Training Isolation (exact / normalized / near-dup):** `0` / `0` / `0`

### Platform: `flipkart`

- **Sample Size:** `5`
- **Label Provenance:** `['unlabeled_local_sandbox_fixture']`
- **Metrics Status:** `unmeasured_no_credible_labels`
- **Important Notice:** Accuracy cannot be measured because credible ground-truth labels are unavailable; results represent qualitative smoke diagnostics only and do not measure generalization.
- **Language Distribution:** `{'ascii_english_like': 5}`
- **Uncertainty Reason Counts:** `{'borderline_probability': 1}`
- **Training Isolation (exact / normalized / near-dup):** `0` / `0` / `0`

### Platform: `meesho`

- **Sample Size:** `3`
- **Label Provenance:** `['unlabeled_local_sandbox_fixture']`
- **Metrics Status:** `unmeasured_no_credible_labels`
- **Important Notice:** Accuracy cannot be measured because credible ground-truth labels are unavailable; results represent qualitative smoke diagnostics only and do not measure generalization.
- **Language Distribution:** `{'ascii_english_like': 3}`
- **Uncertainty Reason Counts:** `{'borderline_probability': 1}`
- **Training Isolation (exact / normalized / near-dup):** `0` / `0` / `0`
