# ReviewLens Held-Out Model Evaluation Report

- **Status:** `evaluated`
- **Evaluation Timestamp (UTC):** `2026-12-14T18:08:55.116767+00:00`
- **Model Version:** `0.1.0`
- **Fixed Random Seed:** `42`
- **Test Dataset Path:** `E:\Programming\MINIPROJECT-GRP2\ReviewLens\data\processed\test.csv`
- **Raw Dataset Reference:** `E:\Programming\MINIPROJECT-GRP2\ReviewLens\data\raw\sample_reviews.csv`
- **Classifier:** `CalibratedClassifierCV`
- **Calibration Status / Method / Source:** `calibrated` / `isotonic` / `None`
- **Held-Out Test Used for Tuning/Calibration:** `False`
- **ROC Score Source:** `predict_proba`

## Dataset Splits & Class Distribution

| Split | Total Rows | Genuine (0) | Deceptive (1) | Deceptive % |
|---|---:|---:|---:|---:|
| `train` | 96 | 48 | 48 | 50.0% |
| `val` | 12 | 6 | 6 | 50.0% |
| `test` | 12 | 6 | 6 | 50.0% |

## Duplicate & Leakage Audit

- **Group Columns Present:** `[]`
- **Group Overlap:** `unavailable_no_group_column`
- **Exact Text Overlap (train-val / train-test / val-test):** `{'train_val': 0, 'train_test': 0, 'val_test': 0}`
- **Normalized Text Overlap:** `{'train_val': 0, 'train_test': 0, 'val_test': 0}`
- **Near-Duplicate Cross-Split Matches (`>= 0.85`):** `{'train_test': 12, 'val_test': 2}`
- **Within-Split Normalized Duplicates:** `{'train': 0, 'val': 0, 'test': 0}`
- **Leakage Risk Flags:** `['small_held_out_test_set', 'no_product_or_reviewer_group_column', 'near_duplicate_or_template_similarity_across_splits']`

## Held-Out Binary Evaluation Metrics

| Class / Aggregate | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Genuine (0) | 1.0000 | 1.0000 | 1.0000 | 6 |
| Deceptive (1) | 1.0000 | 1.0000 | 1.0000 | 6 |
| Macro Average | 1.0000 | 1.0000 | 1.0000 | 12 |

- **Accuracy:** `1.0000`
- **ROC-AUC:** `1.0000`
- **Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `[[6, 0], [0, 6]]` (`TN=6`, `FP=0`, `FN=0`, `TP=6`)

## Uncertain-Category Coverage (Confidence-Gated Evaluation)

- **Uncertainty Band:** `[0.45, 0.55]`
- **Total Evaluated:** `12`
- **Uncertain Count / Rate:** `0` (0.0%)
- **Confident Count / Coverage:** `12` (100.0%)
- **Uncertainty Reason Counts:** `{}`
- **Ground Truth Breakdown Among Uncertain:** `{'genuine_0': 0, 'deceptive_1': 0}`
- **Confident-Only Subset Metrics:** Accuracy=`1.0000`, Macro-F1=`1.0000`, ROC-AUC=`1.0`

## Scope & Limitations

- Warning flags detected during split audit: `small_held_out_test_set`, `no_product_or_reviewer_group_column`, `near_duplicate_or_template_similarity_across_splits`.
- Metrics on small or template-similar sample splits must not be interpreted as real-world cross-platform generalization until evaluated on a large independent labeled dataset with disjoint product/reviewer groups.

## Artifacts

- Confusion Matrix PNG: `E:\Programming\MINIPROJECT-GRP2\ReviewLens\models\reports\confusion_matrix.png`
- ROC Curve PNG: `E:\Programming\MINIPROJECT-GRP2\ReviewLens\models\reports\roc_curve.png`
