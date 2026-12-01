"""Validate PawPrint AI's configured image classification dataset.

Hard failures (exit code 1):
  - missing or unexpected class folders
  - a class with no supported images
  - unreadable / corrupt images
  - exact duplicate files within a split, or leaking across splits

Warnings (do not block training by default):
  - images smaller than ``validation.minimum_image_side``. They are still
    usable (upscaled at load time) but may add noise. Set
    ``validation.fail_on_small_images = true`` to make them fatal.
"""

import hashlib
import json
from pathlib import Path

from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    config = json.loads((ROOT / "config.json").read_text())
    expected = set(config["species"])
    extensions = {ext.lower() for ext in config["validation"]["supported_formats"]}
    min_side = config["validation"].get("minimum_image_side", 64)
    fail_small = config["validation"].get("fail_on_small_images", False)
    manifest = []
    hashes_by_split = {split: {} for split in ("train", "val", "test")}
    failures = []
    warnings = []

    for split in ("train", "val", "test"):
        root = ROOT / config["data"][f"{split}_dir"]
        found = {p.name for p in root.iterdir() if p.is_dir()} if root.exists() else set()
        if found != expected:
            failures.append(f"{split}: expected classes {sorted(expected)}, found {sorted(found)}")
        for cls in sorted(expected):
            folder = root / cls
            files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in extensions] if folder.exists() else []
            if not files:
                failures.append(f"{split}/{cls}: no supported images")
            for path in sorted(files):
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest in hashes_by_split[split]:
                    failures.append(f"duplicate within {split}: {path} and {hashes_by_split[split][digest]}")
                else:
                    hashes_by_split[split][digest] = str(path.relative_to(ROOT))
                try:
                    with Image.open(path) as image:
                        width, height = image.size
                        image.verify()
                    if min(width, height) < min_side:
                        message = f"small image ({width}x{height} < {min_side}px): {path.relative_to(ROOT)}"
                        (failures if fail_small else warnings).append(message)
                    manifest.append({"split": split, "species": cls, "path": str(path.relative_to(ROOT)),
                                     "width": width, "height": height, "sha256": digest})
                except (OSError, UnidentifiedImageError) as exc:
                    failures.append(f"unreadable image {path.relative_to(ROOT)}: {exc}")

    overlap = set(hashes_by_split["train"]) & set(hashes_by_split["val"])
    overlap |= set(hashes_by_split["train"]) & set(hashes_by_split["test"])
    overlap |= set(hashes_by_split["val"]) & set(hashes_by_split["test"])
    if overlap:
        failures.append(f"{len(overlap)} exact duplicate image(s) occur across splits")

    if warnings:
        print(f"Dataset warnings ({len(warnings)}):")
        preview = warnings[:10]
        print("\n".join(f"- {warning}" for warning in preview))
        if len(warnings) > len(preview):
            print(f"- ... and {len(warnings) - len(preview)} more small images")
        print(
            "These images are below the recommended minimum and will be upscaled. "
            "Set validation.fail_on_small_images=true to make this fatal."
        )

    if failures:
        print("Dataset validation failed:")
        print("\n".join(f"- {failure}" for failure in failures))
        return 1

    output = ROOT / "reports" / "dataset_manifest.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Validated {len(manifest)} images across {len(expected)} species. Manifest: {output}")
    if warnings:
        print(f"Note: {len(warnings)} image(s) below {min_side}px were accepted with a warning.")
    print("Note: Exact SHA-256 matching detects byte-identical duplicates only.")
    print("Visually similar near-duplicates (e.g., augmented copies) are NOT detected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
