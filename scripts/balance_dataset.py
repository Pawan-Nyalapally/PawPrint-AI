"""
Dataset Balancing Utility for PawPrint AI.

Balances dataset splits by generating augmented images for underrepresented species classes.

Target defaults: >= 300 images per class in 'train', >= 50 in 'val' or 'test'.

Usage:
    python scripts/balance_dataset.py               # Live run on train split
    python scripts/balance_dataset.py --dry-run     # Preview planned augmentations
"""

import os
import sys
import random
import argparse
import uuid
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

TARGET_COUNT = 300
VALID_EXT = (".jpg", ".jpeg", ".png")
AUG_PREFIX = "aug_bal_"
IMAGE_SIZE = (224, 224)
RNG = random.Random(42)

BASE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "dataset", "classification")


def random_crop_resize(img: Image.Image) -> Image.Image:
    """Apply random crop and resize back to 224x224."""
    w, h = img.size
    scale = RNG.uniform(0.75, 1.0)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    left = RNG.randint(0, max(0, w - nw))
    top = RNG.randint(0, max(0, h - nh))
    img = img.crop((left, top, left + nw, top + nh))
    return img.resize(IMAGE_SIZE, Image.BILINEAR)


def augment_image(path: str) -> Image.Image:
    """Apply stochastic image transformations for synthetic footprint generation."""
    img = Image.open(path).convert("RGB")
    img = random_crop_resize(img)

    if RNG.random() < 0.6:
        angle = RNG.uniform(-20, 20)
        img = img.rotate(angle, expand=True, fillcolor=(0, 0, 0))
        img = img.resize(IMAGE_SIZE, Image.BILINEAR)

    if RNG.random() < 0.5:
        img = ImageOps.mirror(img)
    if RNG.random() < 0.3:
        img = ImageOps.flip(img)

    if RNG.random() < 0.7:
        img = ImageEnhance.Brightness(img).enhance(RNG.uniform(0.75, 1.3))

    if RNG.random() < 0.6:
        img = ImageEnhance.Contrast(img).enhance(RNG.uniform(0.8, 1.25))

    if RNG.random() < 0.4:
        img = ImageEnhance.Color(img).enhance(RNG.uniform(0.7, 1.4))

    if RNG.random() < 0.2:
        img = img.filter(ImageFilter.GaussianBlur(RNG.uniform(0.5, 1.5)))

    if RNG.random() < 0.25:
        w, h = img.size
        cw = int(RNG.uniform(0.08, 0.18) * w)
        ch = int(RNG.uniform(0.08, 0.18) * h)
        x = RNG.randint(0, max(0, w - cw))
        y = RNG.randint(0, max(0, h - ch))
        patch = Image.new("RGB", (cw, ch), (0, 0, 0))
        img.paste(patch, (x, y))

    return img


def validate_image(path: str) -> bool:
    """Verify generated image file integrity."""
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def balance_class(cls_dir: str, cls_name: str, dry_run: bool) -> dict:
    """Balance image count for a single species class directory."""
    all_files = [
        f for f in os.listdir(cls_dir)
        if f.lower().endswith(VALID_EXT)
    ]
    original_files = [f for f in all_files if not f.startswith(AUG_PREFIX)]

    n_current = len(all_files)
    n_original = len(original_files)
    n_needed = max(0, TARGET_COUNT - n_current)

    status = {
        "class":     cls_name,
        "current":   n_current,
        "original":  n_original,
        "needed":    n_needed,
        "generated": 0,
        "errors":    0,
    }

    if n_needed == 0:
        print(f"  [OK]     {cls_name:<15} {n_current:>4} images — already at target count")
        return status

    if n_original == 0:
        print(f"  [WARN]   {cls_name:<15} no original images found — skipping class")
        return status

    print(f"  [AUG]    {cls_name:<15} {n_current:>4} -> {TARGET_COUNT} (generating {n_needed})")

    if dry_run:
        status["generated"] = n_needed
        return status

    src_paths = [os.path.join(cls_dir, f) for f in original_files]
    generated = 0
    attempts = 0
    max_attempts = n_needed * 3

    while generated < n_needed and attempts < max_attempts:
        attempts += 1
        src = RNG.choice(src_paths)

        try:
            aug_img = augment_image(src)
        except Exception:
            status["errors"] += 1
            continue

        uid = uuid.uuid4().hex[:10]
        ext = os.path.splitext(src)[1].lower() or ".jpg"
        fname = f"{AUG_PREFIX}{cls_name}_{uid}{ext}"
        dst = os.path.join(cls_dir, fname)

        try:
            aug_img.save(dst, quality=92)
            if not validate_image(dst):
                os.remove(dst)
                status["errors"] += 1
                continue
            generated += 1
            status["generated"] += 1

            if generated % 50 == 0:
                print(f"       {cls_name}: {generated}/{n_needed} images generated...")

        except Exception:
            status["errors"] += 1
            if os.path.exists(dst):
                os.remove(dst)

    return status


def main():
    global TARGET_COUNT

    parser = argparse.ArgumentParser(
        description="Balance a PawPrint AI dataset split by augmenting underrepresented classes."
    )
    parser.add_argument(
        "--split", choices=["train", "val", "test"], default="train",
        help="Target split directory (default: train). WARNING: Only 'train' should be augmented. Val/test must remain pristine for unbiased evaluation."
    )
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview balance actions without writing files")
    parser.add_argument("--target", type=int, default=None,
                        help="Target image count per class")
    parser.add_argument("--force", action="store_true",
                        help="Required to confirm augmentation on val/test splits (not recommended)")
    args = parser.parse_args()

    if args.split != "train" and not args.force:
        print(f"ERROR: Augmenting '{args.split}' split is not recommended.")
        print("Validation and test splits must remain unchanged for unbiased evaluation.")
        print("If you are certain, re-run with --force flag.")
        sys.exit(1)

    if args.target is not None:
        TARGET_COUNT = args.target
    elif args.split == "train":
        TARGET_COUNT = 300
    else:
        TARGET_COUNT = 50

    split_dir = os.path.join(BASE, args.split)

    if not os.path.isdir(split_dir):
        print(f"Error: Split directory not found: {split_dir}")
        sys.exit(1)

    classes = sorted([
        d for d in os.listdir(split_dir)
        if os.path.isdir(os.path.join(split_dir, d))
    ])

    if not classes:
        print(f"Error: No class directories found in {split_dir}")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("  PawPrint AI — Dataset Balancer")
    print(f"  Split            : {args.split.upper()}")
    print(f"  Target per class : {TARGET_COUNT}")
    print(f"  Mode             : {'DRY RUN' if args.dry_run else 'LIVE'}")
    print("=" * 60 + "\n")

    results = []
    for cls in classes:
        cls_dir = os.path.join(split_dir, cls)
        result = balance_class(cls_dir, cls, args.dry_run)
        results.append(result)

    print("\n" + "-" * 60)
    total_gen = sum(r["generated"] for r in results)
    total_err = sum(r["errors"] for r in results)

    print(f"  Total images generated : {total_gen}")
    if total_err:
        print(f"  Errors / skipped       : {total_err}")
    if args.dry_run:
        print("\n  DRY RUN complete — no files written.")
    else:
        print(f"\n  {args.split.upper()} split balanced successfully.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
