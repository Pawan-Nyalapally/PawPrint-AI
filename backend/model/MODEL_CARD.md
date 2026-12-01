# PawPrint AI — Model Card (Active Model)

**File:** `backend/model/footprint_cnn_final.keras`
**SHA-256:** `b3ce189035ffd2df86fbee71d178393b86e67677235de16bd099ca64b9b9eb38`
**Saved:** 2026-12-01 18:42 UTC (Colab T4, Keras 3.13.2)
**Status:** Active — verified 2026-12-02 on the held-out test split.

---

## 1. Purpose

Classifies an animal-footprint image into one of ten North-American species.
The backend pairs the prediction with a footprint pre-filter, contour-based
age heuristic, and species risk metadata.

## 2. Architecture

| Item | Value |
|---|---|
| Backbone | EfficientNetV2-S (ImageNet weights, `include_top=false`) |
| Input | 224 × 224 × 3 |
| Head | GlobalAveragePooling → Dense 512 → Dropout → Dense 256 → Dropout → Dense 10 (softmax) |
| Parameters | 21,126,250 |
| Training | Two-phase transfer learning (frozen head, then top 200 layers unfrozen) |

## 3. Classes (alphabetical, matches `class_indices.json`)

| Index | Class |
|---:|---|
| 0 | black_bear |
| 1 | bob_cat |
| 2 | coyote |
| 3 | goose |
| 4 | gray_fox |
| 5 | horse |
| 6 | mink |
| 7 | muledeer |
| 8 | raccoon |
| 9 | western_grey_squirrel |

## 4. Data

| Split | Images |
|---|---:|
| Train | 1,719 |
| Validation | 229 |
| Test | 482 |
| **Total** | **2,430** |

Class imbalance is ~4.5× (horse 71 train images vs raccoon 317). 125 images are
below 64 px; they are downscaled/upscaled by the pipeline and accepted with a
warning by `scripts/validate_dataset.py`.

## 5. Verified metrics (test split, 482 images)

| Metric | Value |
|---|---:|
| Top-1 accuracy | **71.99%** (single view) / **71.78%** (backend TTA) |
| Top-3 accuracy | **89.21%** |
| Macro F1 | **71.5%** |
| Weighted F1 | 72.0% |

Per-class F1: black_bear 0.75, bob_cat 0.68, coyote 0.71, goose 0.87,
gray_fox 0.71, horse 0.57, mink 0.72, muledeer 0.76, raccoon 0.68,
western_grey_squirrel 0.72.

Known weaknesses: horse has only 14 test images; raccoon and coyote were the
hardest classes in the previous run and improved substantially here
(raccoon recall 0.38 → 0.62).

## 6. Inference contract (backend)

- **Resize:** NEAREST-neighbour to 224×224 — **must match training**
  (`ImageDataGenerator`). Bilinear resizing drops accuracy to ~67.8%.
- **TTA:** mean of 5 views (original, h-flip, v-flip, 90°, 270°).
- **Confidence gate:** temperature 1.0; returns "Unknown" only when
  confidence < 25%, entropy > 2.2, or top-2 gap < 3 points.
  Thresholds live in `backend/app_config.json → inference`.
- On the test split this gate classifies ~96.5% of images; accepted predictions
  are ~73% correct.

## 7. Provenance & reproducibility

- Trained in `notebooks/PawPrintAI_Colab.ipynb` on a free Colab T4.
- Config used: `config.json` (20 frozen epochs + up to 45 fine-tune epochs,
  `fine_tune_layers=200`, `fine_tune_learning_rate_factor=5`,
  label smoothing 0.03, dropout 0.3/0.2).
- Training history: `backend/model/training_history_20261201_180134.json`.
- Run metadata: `backend/model/training_metadata_20261201_180134.json`.
- Metrics: `backend/model/metrics_20261201_180134.json`.
- Full report: `reports/model_performance_report.md`.

## 8. Previous model (rollback)

The 65.35% run is preserved at
`backend/model/archive/v1_65/footprint_cnn_v1_6535.keras` (SHA-256
`5351c6ee…`). It is also 10-class, so `class_indices.json` remains compatible.
To roll back, copy it over `footprint_cnn_final.keras` and restart the server.

## 9. Limitations

- Small, imbalanced dataset (482 test images); ±2% test noise is expected.
- Age estimation is a contour-area heuristic and returns "Unknown" when
  segmentation is inconclusive — it is not a calibrated age predictor.
- The ImageNet footprint pre-filter is best-effort; it may accept unusual
  non-footprint images and reject very small images (<50 px).
- Not for wildlife-safety or emergency decisions.
