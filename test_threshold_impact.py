"""Test how the current thresholds affect image acceptance."""
import numpy as np
import tensorflow as tf
from pathlib import Path
from PIL import Image
from models.validation_model import load_validation_model, predict_validator_score, validate_image
from app import (
    _val_threshold as validator_threshold,
    SZ_MIN_CONF as HIGH_CONFIDENCE_FALLBACK,
    SZ_MIN_MARGIN as VALIDATOR_MARGIN_FALLBACK,
    SZ_MIN_CONF as MIN_DISEASE_CONFIDENCE,
    SZ_MIN_MANGO as MIN_FINAL_CLASS_CONFIDENCE,
    DM_ONLY_MIN_MARGIN as MIN_FINAL_MARGIN,
    class_names,
    disease_model as model,
)


def _load_rgb_image(image_path):
    try:
        with Image.open(image_path) as image:
            return np.array(image.convert("RGB"))
    except (FileNotFoundError, OSError):
        return None

BASE_DIR = Path(__file__).resolve().parent
validator_model = load_validation_model()

uploads_dir = BASE_DIR / "static" / "uploads"

print("=" * 80)
print("TESTING IMPACT OF NEW THRESHOLDS ON PREVIOUSLY REJECTED IMAGES")
print("=" * 80)

# Previously rejected images from diagnostic
test_images = [
    "034e0f31c3ba41ec8e12d713e4480c5e_WhatsApp_Image_2026-02-27_at_2.58.38_PM_11zon.jpg",
    "05a21ea0ff79459fbc6d6f1fa3c06354_WhatsApp_Image_2026-02-27_at_2.58.31_PM_11zon.jpg",
    "06e2976dde674daaa3b7765f379186de_download.jpg",
    "091f6976ff6549c8acd2b1e1a981eb42_healthy_002.jpg",
]

print(f"\nNew thresholds:")
print(f"  validator_threshold: {validator_threshold:.2f}")
print(f"  HIGH_CONFIDENCE_FALLBACK: {HIGH_CONFIDENCE_FALLBACK:.2f}")
print(f"  VALIDATOR_MARGIN_FALLBACK: 0.08")
print(f"  MIN_DISEASE_CONFIDENCE: {MIN_DISEASE_CONFIDENCE:.2f}")
print(f"  MIN_FINAL_MARGIN: {MIN_FINAL_MARGIN:.2f}")

print("\n" + "=" * 80)
print("TESTING PREVIOUSLY REJECTED IMAGES:")
print("=" * 80)

for img_name in test_images:
    img_path = uploads_dir / img_name
    if not img_path.exists():
        continue
    
    img_cv = _load_rgb_image(img_path)
    if img_cv is None:
        continue
    
    # Validator check
    validator_score = predict_validator_score(img_cv, validator_model)
    is_valid, _ = validate_image(img_cv, validator_model, threshold=validator_threshold, invert_output=False)
    
    # Disease check
    img = tf.keras.utils.load_img(str(img_path), target_size=(224, 224))
    img_array = tf.keras.utils.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    prediction = model.predict(img_array, verbose=0)
    max_conf = float(np.max(prediction))
    predicted_idx = int(np.argmax(prediction[0]))
    second_conf = float(np.partition(prediction[0], -2)[-2]) if prediction[0].size > 1 else 0.0
    margin = max_conf - second_conf
    
    predicted_class = class_names[predicted_idx]
    
    # Check decision path
    if is_valid:
        decision = "VALIDATOR PASS"
    elif max_conf >= HIGH_CONFIDENCE_FALLBACK and margin >= VALIDATOR_MARGIN_FALLBACK:
        decision = "FALLBACK ACCEPTED (disease model confident)"
    else:
        decision = "REJECTED"
    
    print(f"\nImage: {img_name[:50]}...")
    print(f"  Validator score: {validator_score:.4f} | Pass: {is_valid}")
    print(f"  Disease confidence: {max_conf:.4f} | Class: {predicted_class}")
    print(f"  Margin: {margin:.4f}")
    print(f"  DECISION: {decision}")

print("\n" + "=" * 80)
print("SUMMARY:")
print("=" * 80)
print("Images that were rejected with threshold 0.15 are now:")
print("  - ACCEPTED if validator score >= 0.05, OR")
print("  - ACCEPTED via fallback if disease confidence >= 0.65")
print("\nThis allows real-world mango images with poor lighting/backgrounds")
print("to be processed by the disease classifier while still rejecting")
print("images that are clearly not mangoes.")
print("=" * 80)
