"""Test validator scores on images in static/uploads/ to diagnose rejection issue."""
import os
import numpy as np
import tensorflow as tf
from pathlib import Path
from PIL import Image
from models.validation_model import load_validation_model, predict_validator_score, validate_image


def _load_rgb_image(image_path):
    try:
        with Image.open(image_path) as image:
            return np.array(image.convert("RGB"))
    except (FileNotFoundError, OSError):
        return None

BASE_DIR = Path(__file__).resolve().parent
model = load_validation_model()

uploads_dir = BASE_DIR / "static" / "uploads"
train_dir = BASE_DIR / "dataset" / "train"
mango_dir = BASE_DIR / "dataset" / "mango"

print("=" * 70)
print("VALIDATOR SCORE DIAGNOSTICS")
print("=" * 70)

# Test on uploaded images
if uploads_dir.exists():
    uploaded_images = list(uploads_dir.glob("*.jpg")) + list(uploads_dir.glob("*.png"))
    if uploaded_images:
        print(f"\nTesting {len(uploaded_images)} uploaded images:")
        for img_path in uploaded_images[:10]:  # Test first 10
            img = _load_rgb_image(img_path)
            if img is None:
                continue
            score = predict_validator_score(img, model)
            is_valid, _ = validate_image(img, model, threshold=0.15, invert_output=False)
            print(f"  {img_path.name}: score={score:.4f}, valid(0.15)={is_valid}")
    else:
        print("\nNo uploaded images found yet.")

# Test on training dataset images
if train_dir.exists():
    print(f"\nSample scores from training dataset:")
    count = 0
    for class_dir in sorted(train_dir.iterdir())[:3]:  # First 3 classes
        if not class_dir.is_dir():
            continue
        img_files = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png"))
        if img_files:
            img_path = img_files[0]
            img = _load_rgb_image(img_path)
            if img is not None:
                score = predict_validator_score(img, model)
                print(f"  {class_dir.name}: score={score:.4f}")
                count += 1
        if count >= 3:
            break

# Test on mango folder
if mango_dir.exists():
    print(f"\nSample scores from dataset/mango folder:")
    img_files = list(mango_dir.glob("*/*.jpg")) + list(mango_dir.glob("*/*.png"))
    if img_files:
        for img_path in img_files[:5]:
            img = _load_rgb_image(img_path)
            if img is not None:
                score = predict_validator_score(img, model)
                print(f"  {img_path.parent.name}/{img_path.name}: score={score:.4f}")

print("\n" + "=" * 70)
print("RECOMMENDATION:")
print("If uploaded image scores are < 0.15 but are clearly valid mangos:")
print("  - Lower validator_threshold in app.py or disable strict validation")
print("=" * 70)
