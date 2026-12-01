# 🐾 PawPrint AI — Model Performance Report

_Generated: 2026-12-01 18:44_

---

## Summary

| Metric | Value |
|---|---|
| Test Accuracy | **71.78%** |
| Test Top-3 Accuracy | 89.21% |
| Test Loss | 1.0402 |
| Macro F1 | 71.33% |
| Weighted F1 | 71.74% |

---

## Per-Class Metrics

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Black Bear | 0.765 | 0.736 | 0.750 | 53 |
| Bob Cat | 0.686 | 0.660 | 0.673 | 53 |
| Coyote | 0.667 | 0.750 | 0.706 | 32 |
| Goose  ✅ | 0.935 | 0.806 | 0.866 | 36 |
| Gray Fox | 0.652 | 0.769 | 0.706 | 39 |
| Horse ⚠️ | 0.571 | 0.571 | 0.571 | 14 |
| Mink | 0.679 | 0.760 | 0.717 | 50 |
| Muledeer | 0.667 | 0.880 | 0.759 | 50 |
| Raccoon | 0.742 | 0.620 | 0.676 | 79 |
| Western Grey Squirrel | 0.769 | 0.658 | 0.709 | 76 |
| **Macro Avg** | 0.713 | 0.721 | 0.713 | 482 |
| **Weighted Avg** | 0.726 | 0.718 | 0.717 | 482 |

---

## Confusion Matrix

```
                 black_be   bob_cat    coyote     goose  gray_fox     horse      mink  muledeer   raccoon  western_
     black_bear        39         3         2         0         0         2         0         1         4         2
        bob_cat         4        35         3         0         3         2         0         1         4         1
         coyote         2         2        24         0         0         0         0         4         0         0
          goose         0         1         0        29         0         0         2         3         0         1
       gray_fox         3         1         1         2        30         0         1         0         0         1
          horse         1         0         0         0         0         8         0         5         0         0
           mink         0         0         1         0         2         0        38         0         4         5
       muledeer         1         0         2         0         1         2         0        44         0         0
        raccoon         0         6         1         0         4         0         8         6        49         5
western_grey_sq         1         3         2         0         6         0         7         2         5        50
```

---

## Failure Analysis

- **Bob Cat**: 34% error rate — confused with: raccoon (4), black_bear (4), gray_fox (3)
- **Horse**: 43% error rate — confused with: muledeer (5), black_bear (1)
- **Raccoon**: 38% error rate — confused with: mink (8), bob_cat (6), muledeer (6)
- **Western Grey Squirrel**: 34% error rate — confused with: mink (7), gray_fox (6), raccoon (5)

---

## Recommendations to Exceed 85% Accuracy

1. **Balance the dataset** — run `python scripts/balance_dataset.py` to ensure ≥300 images/class in train.
2. **Retrain with upgraded config** — `config.json` now uses 100 fine-tune layers vs 50 previously.
3. **Address high-confusion class pairs** — add more diverse images for the underperforming classes.
4. **Apply test-time augmentation (TTA)** — average predictions over flipped/rotated variants at inference.
5. **Use a larger backbone** — upgrade to `EfficientNetV2M` if memory allows (224→240px input).
6. **Increase training set** — target ≥400 images/class with diverse lighting and soil backgrounds.
