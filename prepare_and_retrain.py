"""
prepare_and_retrain.py
──────────────────────────────────────────────────────────────────────────────
Run this ONE command to fully retrain your system:

    python prepare_and_retrain.py

It will:
  1. Copy invalid images from dataset/train/Invalid/ → dataset/invalid/
  2. Scan and remove ALL corrupted / truncated images across the dataset
  3. Retrain the validator model  (mango vs. not-mango)
  4. Retrain the disease model    (which specific disease)

Total time: ~15-40 minutes depending on your hardware.
"""

import shutil
import subprocess
import sys
import struct
from pathlib import Path
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True   # needed so PIL can open files to test them

PROJECT   = Path(__file__).resolve().parent
VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

TRAIN_INVALID  = PROJECT / "dataset" / "train" / "Invalid"
DATASET_INVALID = PROJECT / "dataset" / "invalid"

SCAN_DIRS = [
    PROJECT / "dataset" / "train",
    PROJECT / "dataset" / "invalid",
    PROJECT / "dataset" / "mango",
]

# ══════════════════════════════════════════════════════════════════════════════
def banner(title):
    print("\n" + "=" * 64)
    print(f"  {title}")
    print("=" * 64)


# ══════════════════════════════════════════════════════════════════════════════
def step1_copy_invalid():
    banner("STEP 1 — Copy invalid images to dataset/invalid/")
    DATASET_INVALID.mkdir(parents=True, exist_ok=True)

    if not TRAIN_INVALID.exists():
        print("  ⚠  dataset/train/Invalid/ not found — skipping copy.")
        return

    copied = skipped = 0
    for img in TRAIN_INVALID.rglob("*"):
        if img.is_file() and img.suffix.lower() in VALID_EXT:
            dest = DATASET_INVALID / img.name
            if not dest.exists():
                shutil.copy2(img, dest)
                copied += 1
            else:
                skipped += 1

    total = sum(1 for f in DATASET_INVALID.rglob("*")
                if f.is_file() and f.suffix.lower() in VALID_EXT)
    print(f"  Copied : {copied}  |  Already existed: {skipped}")
    print(f"  Total in dataset/invalid/ : {total}")

    if total < 100:
        print(f"\n  ⚠  WARNING: Only {total} invalid images.")
        print("  For good results you need 500+ diverse images (flowers,")
        print("  peach, potato, papaya, other fruits, animals, objects).")


# ══════════════════════════════════════════════════════════════════════════════
def is_bad_image(path: Path):
    """Return (True, reason) if the image is corrupted, else (False, '')."""
    try:
        size = path.stat().st_size
        if size == 0:
            return True, "empty file"
        if size < 100:
            return True, f"too small ({size} bytes)"

        # verify() catches truncated files
        with Image.open(path) as img:
            img.verify()

        # load() forces full pixel decode — catches partially-written files
        ImageFile.LOAD_TRUNCATED_IMAGES = False
        try:
            with Image.open(path) as img:
                img.load()
                if img.size[0] == 0 or img.size[1] == 0:
                    return True, "zero dimensions"
        except Exception as e:
            return True, str(e)
        finally:
            ImageFile.LOAD_TRUNCATED_IMAGES = True

        return False, ""
    except Exception as e:
        return True, str(e)


def step2_remove_corrupted():
    banner("STEP 2 — Scan and remove corrupted images")
    total_checked = total_removed = 0

    for scan_dir in SCAN_DIRS:
        if not scan_dir.exists():
            continue
        images = [p for p in scan_dir.rglob("*")
                  if p.is_file() and p.suffix.lower() in VALID_EXT]
        if not images:
            continue

        removed = 0
        print(f"\n  [{scan_dir.relative_to(PROJECT)}]  {len(images)} images")
        for img_path in images:
            total_checked += 1
            bad, reason = is_bad_image(img_path)
            if bad:
                print(f"    ✗ REMOVING {img_path.name}  ({reason})")
                try:
                    img_path.unlink()
                    removed += 1
                    total_removed += 1
                except Exception as e:
                    print(f"      Could not delete: {e}")
            elif total_checked % 200 == 0:
                print(f"    ... {total_checked} checked", end="\r")

        print(f"    Removed: {removed}  |  OK: {len(images) - removed}")

    print(f"\n  Total checked: {total_checked}  |  Total removed: {total_removed}")


# ══════════════════════════════════════════════════════════════════════════════
def run_script(script_path: Path, label: str):
    banner(label)
    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(PROJECT),
    )
    if result.returncode != 0:
        print(f"\n  ✗ ERROR in {script_path.name}. Fix the error above and re-run.")
        sys.exit(1)
    print(f"\n  ✓ {script_path.name} completed successfully.")


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    step1_copy_invalid()
    step2_remove_corrupted()
    run_script(PROJECT / "models" / "train_validation.py",
               "STEP 3 — Retrain validator model  (mango vs. not-mango)")
    run_script(PROJECT / "models" / "train_model.py",
               "STEP 4 — Retrain disease model  (which specific disease)")

    banner("ALL DONE")
    print("""
  Both models have been retrained. Start your app:

      python app.py

  Then test these cases:
    ✓ Mango fruit photo        → should show disease/healthy + medicine
    ✓ Mango leaf photo         → should show leaf disease + medicine
    ✗ Peach / potato / flower  → should show "Invalid image"
    ✗ Random photo             → should show "Invalid image"

  If an invalid image still slips through:
    • Add more images of THAT specific type to dataset/train/Invalid/
    • Run this script again
""")
