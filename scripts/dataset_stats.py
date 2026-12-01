"""
dataset_stats.py — Audit class image counts across train/val/test splits.

Usage:
    cd /Users/nyalapallypavankumar/PawPrintAI
    python scripts/dataset_stats.py
"""

import os
import sys
from collections import defaultdict

BASE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "dataset", "classification")
SPLITS = ["train", "val", "test"]
VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".gif")


def count_images(split: str) -> dict:
    split_dir = os.path.join(BASE, split)
    if not os.path.isdir(split_dir):
        return {}
    counts = {}
    for cls in sorted(os.listdir(split_dir)):
        cls_dir = os.path.join(split_dir, cls)
        if not os.path.isdir(cls_dir):
            continue
        imgs = [f for f in os.listdir(cls_dir) if f.lower().endswith(VALID_EXT)]
        counts[cls] = len(imgs)
    return counts


def main():
    print("\n" + "=" * 65)
    print("  PawPrint AI — Dataset Statistics")
    print("=" * 65)

    all_classes = set()
    split_data = {}
    for split in SPLITS:
        d = count_images(split)
        split_data[split] = d
        all_classes.update(d.keys())

    if not all_classes:
        print("❌  No data found. Make sure you run from the project root.")
        print(f"    Looking in: {BASE}")
        sys.exit(1)

    all_classes = sorted(all_classes)
    col = 14
    # Header
    print(f"\n{'Class':<20}", end="")
    for s in SPLITS:
        print(f"{s.upper():>{col}}", end="")
    print(f"{'TOTAL':>{col}}")
    print("-" * (20 + col * (len(SPLITS) + 1)))

    totals = defaultdict(int)
    split_totals = defaultdict(int)

    for cls in all_classes:
        row_total = 0
        print(f"{cls:<20}", end="")
        for s in SPLITS:
            n = split_data[s].get(cls, 0)
            row_total += n
            split_totals[s] += n
            totals["total"] += n
            flag = " ⚠️" if s == "train" and n < 100 else ""
            print(f"{str(n) + flag:>{col}}", end="")
        print(f"{row_total:>{col}}")

    print("-" * (20 + col * (len(SPLITS) + 1)))
    print(f"{'TOTAL':<20}", end="")
    grand = 0
    for s in SPLITS:
        t = split_totals[s]
        grand += t
        print(f"{t:>{col}}", end="")
    print(f"{grand:>{col}}")

    # Imbalance warning
    train_counts = list(split_data["train"].values())
    if train_counts:
        max_c, min_c = max(train_counts), min(train_counts)
        ratio = max_c / max(min_c, 1)
        print(f"\n📊 Train imbalance ratio  : {ratio:.1f}x  (max={max_c}, min={min_c})")
        if ratio > 2:
            print("⚠️  Significant imbalance detected! Run: python scripts/balance_dataset.py")
        else:
            print("✅  Dataset is reasonably balanced.")

    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
