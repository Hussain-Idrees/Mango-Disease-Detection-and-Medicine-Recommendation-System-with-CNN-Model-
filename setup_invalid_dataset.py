"""
setup_invalid_dataset.py
─────────────────────────────────────────────────────────────────────────────
This script helps you build a strong invalid (non-mango) dataset so the
validator model can correctly reject peach, potato, papaya, and any other
non-mango image.

HOW TO USE
──────────
1.  Install required packages (one-time):
        pip install kaggle --break-system-packages

2.  Set up Kaggle API key (one-time):
    - Go to https://www.kaggle.com → Account → Create API Token
    - Download kaggle.json
    - Place it at: C:\\Users\\<YourName>\\.kaggle\\kaggle.json

3.  Run this script:
        python setup_invalid_dataset.py

    It will download images from Kaggle and organize them into:
        dataset/invalid/

4.  After running, retrain the validator:
        python models/train_validation.py

─────────────────────────────────────────────────────────────────────────────
MANUAL OPTION (no Kaggle needed)
─────────────────────────────────────────────────────────────────────────────
If you do not want to use Kaggle, manually collect and place images in:
    dataset/invalid/

You need at least 600 images. Include ALL of these categories:
  ✓ Peach / nectarine / apricot (look very similar to mango — CRITICAL)
  ✓ Papaya / pawpaw (oval fruit, similar color — CRITICAL)
  ✓ Potato / sweet potato (oval shape)
  ✓ Apple / orange / banana / pear
  ✓ Other tropical fruits (guava, jackfruit, lychee)
  ✓ Other plant leaves (NOT mango)
  ✓ Animals (cats, dogs, birds)
  ✓ Indoor objects (chair, laptop, cup)
  ✓ People / faces
  ✓ Random outdoor scenes

Use Google Images or https://www.pexels.com (free) to download them manually.
"""

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
INVALID_DIR = PROJECT_ROOT / "dataset" / "invalid"
INVALID_DIR.mkdir(parents=True, exist_ok=True)

VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def count_images(directory: Path) -> int:
    if not directory.exists():
        return 0
    return sum(
        1 for f in directory.rglob("*")
        if f.is_file() and f.suffix.lower() in VALID_EXT
    )


def flatten_images_to_dir(source_dir: Path, dest_dir: Path, prefix: str = ""):
    """Copy all images from source (recursively) into dest_dir (flat)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for img_path in source_dir.rglob("*"):
        if img_path.is_file() and img_path.suffix.lower() in VALID_EXT:
            dest_name = f"{prefix}_{count:05d}{img_path.suffix.lower()}"
            dest_path = dest_dir / dest_name
            if not dest_path.exists():
                shutil.copy2(img_path, dest_path)
                count += 1
    return count


def try_download_kaggle(dataset_slug: str, dest_dir: Path, prefix: str) -> int:
    """Download a Kaggle dataset and copy images to dest_dir. Returns image count added."""
    tmp_dir = PROJECT_ROOT / "dataset" / "_kaggle_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        print(f"  Downloading {dataset_slug} ...")
        result = subprocess.run(
            ["kaggle", "datasets", "download", "-d", dataset_slug,
             "--path", str(tmp_dir), "--unzip"],
            capture_output=True, text=True, timeout=300
        )
        if result.returncode != 0:
            print(f"  ✗ Failed: {result.stderr.strip()}")
            return 0
        added = flatten_images_to_dir(tmp_dir, dest_dir, prefix=prefix)
        print(f"  ✓ Added {added} images from {dataset_slug}")
        return added
    except FileNotFoundError:
        print("  ✗ kaggle CLI not found. Run: pip install kaggle --break-system-packages")
        return 0
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return 0
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)


print("=" * 60)
print("INVALID DATASET SETUP")
print("=" * 60)

current_count = count_images(INVALID_DIR)
print(f"\nCurrent images in dataset/invalid/: {current_count}")

if current_count >= 600:
    print("\n✓ You already have enough invalid images (≥600).")
    print("  Run: python models/train_validation.py")
    sys.exit(0)

print(f"\nNeed at least 600 images. Will try to download via Kaggle.\n")

# ── Kaggle datasets to download ──────────────────────────────────────────────
# Each tuple: (kaggle_slug, file_prefix_for_naming)
KAGGLE_DATASETS = [
    # Fruits (peach, papaya, apple, banana, etc.) — CRITICAL for your use case
    ("kritikseth/fruit-and-vegetable-image-recognition", "fruit_veg"),
    # Vegetables (potato, carrot, etc.)
    ("misrakassahun/vegetables-images", "vegetable"),
    # Animals
    ("alessiocorrado99/animal10", "animal"),
]

for slug, prefix in KAGGLE_DATASETS:
    added = try_download_kaggle(slug, INVALID_DIR, prefix)
    current_count = count_images(INVALID_DIR)
    print(f"  Running total: {current_count} images")
    if current_count >= 600:
        break

print("\n" + "=" * 60)
final_count = count_images(INVALID_DIR)
print(f"Final image count in dataset/invalid/: {final_count}")

if final_count < 600:
    print(f"""
⚠  Only {final_count} images downloaded. You need at least 600.

MANUAL STEPS:
1. Go to any of these free sources:
   - https://www.pexels.com (search: peach, potato, papaya, apple)
   - https://unsplash.com
   - https://www.kaggle.com/datasets (search: fruits vegetables)

2. Download images and place them in:
   {INVALID_DIR}

3. Aim for this mix (at least 50 of each):
   - Peach / apricot / nectarine
   - Papaya
   - Potato / sweet potato
   - Apple / pear / banana / orange
   - Other plant leaves (not mango)
   - Random objects / animals / people

4. Once you have ≥600 images, run:
   python models/train_validation.py
""")
else:
    print(f"""
✓ Dataset ready with {final_count} images!

Next step — retrain the validator model:
    python models/train_validation.py

This will:
 - Learn to distinguish mangoes from peach, potato, papaya, etc.
 - Automatically compute the best threshold
 - Save the new model and validation_config.json
""")
