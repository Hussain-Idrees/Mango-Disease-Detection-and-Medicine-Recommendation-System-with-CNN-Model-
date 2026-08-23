"""
Diagnostic script — run this to understand exactly why your images are being rejected.
Usage:
    python diagnose.py path/to/your/image.jpg
    python diagnose.py  (runs on 3 sample images from dataset automatically)
"""

import sitecustomize  # noqa: F401

import sys
import os
import json
import numpy as np
from pathlib import Path
from PIL import Image

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

try:
    import tensorflow as tf
except ModuleNotFoundError:
    tf = None

BASE_DIR = Path(__file__).resolve().parent
from models.model_loader import load_class_names, load_disease_model


def _load_rgb_image(image_path):
    try:
        with Image.open(image_path) as image:
            return np.array(image.convert("RGB"))
    except (FileNotFoundError, OSError):
        return None

def load_models():
    print("Loading disease model...")
    disease_model = load_disease_model()
    if disease_model is None:
        print("  ✗ Disease model not available in this Python environment")
    else:
        print("  ✓ Disease model loaded")

    validator_path = BASE_DIR / "models" / "validation_model.h5"
    validator_model = None
    if validator_path.exists():
        try:
            validator_model = tf.keras.models.load_model(str(validator_path))
            print("  ✓ Validator model loaded")
        except Exception as e:
            print(f"  ✗ Validator model FAILED to load: {e}")
            print("    → This means EVERY image will be rejected. Retrain the validator!")
    else:
        print(f"  ✗ Validator model NOT FOUND at {validator_path}")
        print("    → Run: python models/train_validation.py")

    return disease_model, validator_model

def load_config(expected_count=None):
    class_names = load_class_names(expected_count)

    config = {}
    config_path = BASE_DIR / "models" / "validation_config.json"
    if config_path.exists():
        with open(config_path) as f:
            config = json.load(f)

    return class_names, config

def predict_disease(image_path, model, class_names):
    img = tf.keras.utils.load_img(str(image_path), target_size=(224, 224))
    base = tf.keras.utils.img_to_array(img) / 255.0
    variants = np.stack([
        base,
        np.fliplr(base),
        np.clip(base * 1.10, 0.0, 1.0),
        np.clip((base - 0.5) * 1.10 + 0.5, 0.0, 1.0),
    ], axis=0)
    preds = model.predict(variants, verbose=0)
    avg = np.mean(preds, axis=0)

    sorted_idx = np.argsort(avg)[::-1]
    return avg, sorted_idx, class_names if len(class_names) == len(avg) else class_names[:len(avg)]

def predict_validator(image_path, model):
    img = _load_rgb_image(image_path)
    if img is None:
        return 0.0
    base = np.asarray(Image.fromarray(img).resize((224, 224)), dtype=np.float32) / 255.0
    variants = np.stack([
        base,
        np.fliplr(base),
        np.clip(base * 1.08, 0.0, 1.0),
        np.clip((base - 0.5) * 1.08 + 0.5, 0.0, 1.0),
    ], axis=0)
    preds = model.predict(variants, verbose=0).ravel()
    return float(np.mean(preds))

def diagnose_image(image_path, disease_model, validator_model, class_names, config):
    print(f"\n{'='*60}")
    print(f"IMAGE: {image_path}")
    print(f"{'='*60}")

    # 1. Disease model
    avg, sorted_idx, eff_classes = predict_disease(image_path, disease_model, class_names)
    top_class = eff_classes[sorted_idx[0]]
    top_conf = float(avg[sorted_idx[0]])
    second_conf = float(avg[sorted_idx[1]])
    margin = top_conf - second_conf

    print(f"\n[DISEASE MODEL] Top-5 predictions:")
    for i in range(min(5, len(sorted_idx))):
        idx = sorted_idx[i]
        name = eff_classes[idx]
        conf = float(avg[idx])
        marker = " ← TOP" if i == 0 else ""
        print(f"  {i+1}. {name:<30} {conf*100:.1f}%{marker}")

    print(f"\n  Top class:    {top_class} ({top_conf*100:.1f}%)")
    print(f"  Second class: {eff_classes[sorted_idx[1]]} ({second_conf*100:.1f}%)")
    print(f"  Margin:       {margin*100:.1f}%")

    # Check what the disease model decision would be
    invalid_classes = [cn for cn in eff_classes if cn.startswith("Invalid")]
    best_leaf_conf = max((float(avg[i]) for i, cn in enumerate(eff_classes) if cn.startswith("Leaf_")), default=0)
    best_fruit_conf = max((float(avg[i]) for i, cn in enumerate(eff_classes) if cn.startswith("Fruit_")), default=0)

    print(f"\n  Best leaf class confidence:  {best_leaf_conf*100:.1f}%")
    print(f"  Best fruit class confidence: {best_fruit_conf*100:.1f}%")

    if top_class in invalid_classes:
        print(f"\n  ⚠ Disease model predicts INVALID class!")
        if best_leaf_conf >= 0.35 and (best_leaf_conf - top_conf) >= -0.20:
            print(f"  ✓ Leaf override WOULD kick in (conf={best_leaf_conf*100:.1f}% is ≥35%, gap≥-20%)")
        elif best_fruit_conf >= 0.35 and (best_fruit_conf - top_conf) >= -0.20:
            print(f"  ✓ Fruit override WOULD kick in (conf={best_fruit_conf*100:.1f}% is ≥35%, gap≥-20%)")
        else:
            print(f"  ✗ NO override! Leaf best={best_leaf_conf*100:.1f}%, Fruit best={best_fruit_conf*100:.1f}%")
            print(f"    → WILL BE REJECTED (this is the bug)")

    # Early rejection checks
    print(f"\n[EARLY REJECTION CHECKS]")
    if top_class == "Invalid" and top_conf >= 0.60 and margin >= 0.20:
        print(f"  ✗ Rejected at line 305 (Invalid class with high conf+margin)")
    else:
        print(f"  ✓ Passes early Invalid check (line 305)")

    # Runner-up check
    for ic in invalid_classes:
        if ic in eff_classes:
            ic_idx = eff_classes.index(ic)
            ic_conf = float(avg[ic_idx])
            if ic_conf >= 0.70 and (top_conf - ic_conf) < 0.05:
                print(f"  ✗ Rejected: {ic} is strong runner-up ({ic_conf*100:.1f}%)")

    # 2. Validator model
    print(f"\n[VALIDATOR MODEL]")
    if validator_model is not None:
        raw_score = predict_validator(image_path, validator_model)
        invert_output = bool(config.get("invert_output", False))
        mango_prob = 1.0 - raw_score if invert_output else raw_score
        threshold = float(config.get("mango_threshold", 0.05))
        is_valid = mango_prob > threshold

        print(f"  Raw score:    {raw_score:.4f}")
        print(f"  Mango prob:   {mango_prob:.4f} (invert_output={invert_output})")
        print(f"  Threshold:    {threshold:.4f}")
        print(f"  Result:       {'✓ VALID (mango detected)' if is_valid else '✗ INVALID (not recognized as mango)'}")

        if not is_valid:
            print(f"\n  Fallback check: top_conf ({top_conf*100:.1f}%) >= 45%? {top_conf >= 0.45}")
            print(f"  Fallback check: margin ({margin*100:.1f}%) >= 4%?    {margin >= 0.04}")
            if top_conf >= 0.45 and margin >= 0.04:
                print(f"  → Fallback would SAVE this image ✓")
            else:
                print(f"  → Fallback FAILS → image REJECTED ✗")
    else:
        print(f"  ✗ Validator model not loaded — using disease model only")

    # 3. Final gate
    print(f"\n[FINAL CONFIDENCE GATE]")
    final_conf = top_conf
    print(f"  Disease confidence: {final_conf*100:.1f}% (need ≥45%): {'✓' if final_conf >= 0.45 else '✗ FAIL'}")
    print(f"  Margin:             {margin*100:.1f}% (need ≥5%):  {'✓' if margin >= 0.05 else '✗ FAIL'}")

    # 4. Overall verdict
    print(f"\n[OVERALL VERDICT]")
    if top_class in invalid_classes:
        best_mango_conf = max(best_leaf_conf, best_fruit_conf)
        if best_mango_conf >= 0.35 and (best_mango_conf - top_conf) >= -0.20:
            print(f"  → ACCEPTED (after mango class override)")
        else:
            print(f"  → REJECTED (disease model predicts Invalid and no strong mango class to override)")
    elif top_conf < 0.45 or margin < 0.05:
        print(f"  → REJECTED (insufficient confidence or margin)")
    else:
        print(f"  → ACCEPTED → Predicted: {top_class} ({top_conf*100:.1f}%)")


def find_sample_images(n=3):
    """Find n sample images from the dataset for testing."""
    samples = []
    train_dir = BASE_DIR / "dataset" / "train"
    for class_dir in sorted(train_dir.iterdir()):
        if class_dir.is_dir() and not class_dir.name.startswith("Invalid"):
            for img in class_dir.glob("*"):
                if img.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    samples.append(img)
                    break
        if len(samples) >= n:
            break
    return samples


if __name__ == "__main__":
    disease_model, validator_model = load_models()
    class_names, config = load_config(
        int(disease_model.output_shape[-1]) if disease_model is not None else None
    )

    if len(sys.argv) > 1:
        image_paths = [Path(sys.argv[1])]
    else:
        print("\nNo image provided — testing on 3 sample images from dataset...")
        image_paths = find_sample_images(3)
        if not image_paths:
            print("No sample images found in dataset/train/")
            sys.exit(1)

    for img_path in image_paths:
        diagnose_image(img_path, disease_model, validator_model, class_names, config)

    print(f"\n{'='*60}")
    print("DIAGNOSTIC COMPLETE")
    print(f"{'='*60}")
    print("\nIf images are being rejected, the most common causes are:")
    print("  1. Disease model predicts 'Invalid' — retrain with FEWER Invalid images")
    print("     or REMOVE Invalid class from disease model (use validator only)")
    print("  2. Validator model fails to load — retrain: python models/train_validation.py")
    print("  3. Low disease confidence — collect more diverse mango training images")
