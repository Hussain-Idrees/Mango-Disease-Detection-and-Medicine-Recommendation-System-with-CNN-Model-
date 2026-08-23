"""
fix_corrupted_images.py
────────────────────────────────────────────────────────────────
Scans every image in your dataset folders, finds corrupted /
truncated files, and deletes them automatically.

Run BEFORE training:
    python fix_corrupted_images.py

It checks:
  - dataset/train/       (all class subfolders)
  - dataset/invalid/
  - dataset/mango/
  - dataset/validation/
  - dataset/test/
"""

import os
import struct
from pathlib import Path
from PIL import Image, ImageFile

# Allow PIL to try loading truncated images so we can detect them
ImageFile.LOAD_TRUNCATED_IMAGES = True

PROJECT = Path(__file__).resolve().parent

# All dataset folders to scan
SCAN_DIRS = [
    PROJECT / "dataset" / "train",
    PROJECT / "dataset" / "invalid",
    PROJECT / "dataset" / "mango",
    PROJECT / "dataset" / "validation",
    PROJECT / "dataset" / "test",
]

VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def is_image_corrupted(path: Path) -> tuple[bool, str]:
    """
    Returns (True, reason) if the image is corrupted, (False, '') if OK.
    Checks:
      1. File size (empty or too small)
      2. PIL can open and fully load it
      3. Image has valid dimensions
    """
    try:
        # Check file size
        size = path.stat().st_size
        if size == 0:
            return True, "empty file (0 bytes)"
        if size < 100:
            return True, f"file too small ({size} bytes)"

        # Try to open and fully verify the image
        with Image.open(path) as img:
            img.verify()          # catches truncated / header-only files

        # Re-open (verify() closes the file) and load pixel data
        with Image.open(path) as img:
            img.load()            # forces full decompression
            w, h = img.size
            if w == 0 or h == 0:
                return True, f"zero dimension ({w}x{h})"

        return False, ""

    except Exception as e:
        return True, str(e)


def scan_and_fix():
    total_checked = 0
    total_removed = 0
    total_skipped = 0

    print("=" * 60)
    print("SCANNING FOR CORRUPTED IMAGES")
    print("=" * 60)

    for scan_dir in SCAN_DIRS:
        if not scan_dir.exists():
            continue

        dir_checked = 0
        dir_removed = 0

        all_images = [
            p for p in scan_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in VALID_EXT
        ]

        if not all_images:
            continue

        print(f"\n[{scan_dir.relative_to(PROJECT)}]  {len(all_images)} images found")

        for img_path in all_images:
            dir_checked += 1
            total_checked += 1

            corrupted, reason = is_image_corrupted(img_path)

            if corrupted:
                print(f"  ✗ REMOVING: {img_path.name}  ({reason})")
                try:
                    img_path.unlink()
                    dir_removed += 1
                    total_removed += 1
                except Exception as e:
                    print(f"    Could not delete: {e}")
                    total_skipped += 1
            else:
                # Progress dot every 100 images
                if dir_checked % 100 == 0:
                    print(f"  ... checked {dir_checked}/{len(all_images)}", end="\r")

        print(f"  Checked: {dir_checked}  |  Removed: {dir_removed}  |  OK: {dir_checked - dir_removed}")

    print("\n" + "=" * 60)
    print(f"SCAN COMPLETE")
    print(f"  Total checked : {total_checked}")
    print(f"  Corrupted removed : {total_removed}")
    print(f"  Could not delete  : {total_skipped}")
    print("=" * 60)

    if total_removed > 0:
        print(f"""
✓ {total_removed} corrupted image(s) removed.

Now retrain your models:
    python prepare_and_retrain.py
""")
    else:
        print("""
✓ No corrupted images found.

If you are still seeing the truncation error, also run:
    python fix_corrupted_images.py --aggressive

This enables a stricter pixel-level check.
""")
        # Check if --aggressive flag was passed
        import sys
        if "--aggressive" in sys.argv:
            print("Aggressive mode is already on (all images were pixel-checked).")


if __name__ == "__main__":
    import sys

    # In aggressive mode, disable LOAD_TRUNCATED_IMAGES so PIL raises on any truncation
    if "--aggressive" in sys.argv:
        print("Running in AGGRESSIVE mode — any truncation will be flagged.\n")
        ImageFile.LOAD_TRUNCATED_IMAGES = False

    scan_and_fix()
