import json
import tensorflow as tf
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True   # prevent crash on partially-downloaded images

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR  = PROJECT_ROOT / "dataset"
MANGO_DIR    = DATASET_DIR  / "mango"
MODEL_SAVE_PATH  = PROJECT_ROOT / "models" / "validation_model.h5"
CONFIG_SAVE_PATH = PROJECT_ROOT / "models" / "validation_config.json"
VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ── Target recall ──────────────────────────────────────────────────────────────
# 0.93 means: the threshold must accept ≥93% of real mango images.
# Slightly reduced from 0.95 — lets the optimiser choose a higher decision
# threshold, giving more separation between dataset mangoes and internet photos.
# Do not go below 0.90 or too many real mango images will be rejected.
TARGET_MANGO_RECALL = 0.93


def has_images(d: Path) -> bool:
    return d.exists() and any(
        p.is_file() and p.suffix.lower() in VALID_EXT for p in d.rglob("*")
    )


def collect_image_paths(d: Path):
    return [p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in VALID_EXT]


def get_invalid_dirs(dataset_dir: Path):
    return [p for p in dataset_dir.iterdir()
            if p.is_dir() and p.name.lower().startswith("invalid")]


# ── Validate folders ───────────────────────────────────────────────────────────
if not MANGO_DIR.exists():
    print("ERROR: Create 'dataset/mango' folder with mango images.")
    exit(1)
if not has_images(MANGO_DIR):
    print("ERROR: dataset/mango is empty.")
    exit(1)

invalid_dirs = get_invalid_dirs(DATASET_DIR)
if not invalid_dirs or not any(has_images(d) for d in invalid_dirs):
    print("ERROR: No invalid images found. Add non-mango images to dataset/invalid/")
    exit(1)

# ── Collect paths ──────────────────────────────────────────────────────────────
mango_images   = collect_image_paths(MANGO_DIR)
invalid_images = [p for d in invalid_dirs for p in collect_image_paths(d)]

print(f"Mango images   : {len(mango_images)}")
print(f"Invalid images : {len(invalid_images)}")
print(f"Invalid folders: {[str(d.name) for d in invalid_dirs]}")

records = (
    [{"filepath": str(p), "label": "mango"}   for p in mango_images] +
    [{"filepath": str(p), "label": "invalid"} for p in invalid_images]
)
df = pd.DataFrame(records)

train_df, val_df = train_test_split(
    df, test_size=0.20, random_state=42, stratify=df["label"]
)
print(f"Train: {len(train_df)}  |  Val: {len(val_df)}")

# ── Data generators ────────────────────────────────────────────────────────────
# Aggressive augmentation so the model learns mango-ness regardless of
# lighting, background, zoom level, color temperature, and camera style.
#
# Key additions vs. previous version:
#   channel_shift_range  — simulates different white-balance / color temperatures
#                          (indoor tungsten, outdoor daylight, phone cameras, etc.)
#   zoom_range 0.35      — wider crop range: close-up vs far-away photos, and
#                          simulates the center-crop TTA used at inference time
#   rotation_range 40    — wider rotation range for varied photo orientations
#   brightness_range     — unchanged but kept wide [0.50, 1.50]
#
train_gen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=40,
    width_shift_range=0.20,
    height_shift_range=0.20,
    shear_range=0.15,
    zoom_range=0.35,              # wider zoom = handles different distances/crops
    horizontal_flip=True,
    vertical_flip=False,
    brightness_range=[0.50, 1.50],   # handles very dark / very bright photos
    channel_shift_range=20.0,        # ← NEW: varies colour temperature (0–255 scale)
    fill_mode="nearest",
).flow_from_dataframe(
    train_df, x_col="filepath", y_col="label",
    target_size=(224, 224), batch_size=32,
    class_mode="binary", classes=["invalid", "mango"], shuffle=True,
)

val_gen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1.0 / 255,
).flow_from_dataframe(
    val_df, x_col="filepath", y_col="label",
    target_size=(224, 224), batch_size=32,
    class_mode="binary", classes=["invalid", "mango"], shuffle=False,
)

# ── Class weights (compensate for mango >> invalid imbalance) ──────────────────
n_invalid = int((pd.Series(train_gen.classes) == 0).sum())
n_mango   = int((pd.Series(train_gen.classes) == 1).sum())
n_total   = n_invalid + n_mango
class_weight = {
    0: n_total / (2 * n_invalid) if n_invalid > 0 else 1.0,
    1: n_total / (2 * n_mango)   if n_mango   > 0 else 1.0,
}
print(f"Class weights → invalid: {class_weight[0]:.2f}  mango: {class_weight[1]:.2f}")

# ── Model: MobileNetV2 backbone ────────────────────────────────────────────────
# MobileNetV2 pre-trained on ImageNet gives strong generic visual features.
# The enlarged head (128 → 64) gives the model more capacity to learn the
# distinction between "mango research photo" and "diverse internet photo".
base = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3), include_top=False, weights="imagenet"
)
base.trainable = False

validator = tf.keras.Sequential([
    base,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(128, activation="relu"),   # enlarged: was 64
    tf.keras.layers.BatchNormalization(),              # NEW: stabilises training
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(1, activation="sigmoid"),
])

validator.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7
    ),
]

# ── Phase 1: Train head only ───────────────────────────────────────────────────
print("\n── Phase 1: Training classification head ──")
validator.fit(
    train_gen, validation_data=val_gen,
    epochs=8, class_weight=class_weight, callbacks=callbacks,
)

# ── Phase 2: Fine-tune top layers of backbone ─────────────────────────────────
# Unfreeze the top 50 layers (was 30) — gives the model more freedom to adapt
# to the visual style of diverse mango photos vs. the narrow research-dataset style.
print("\n── Phase 2: Fine-tuning top 50 backbone layers ──")
base.trainable = True
for layer in base.layers[:-50]:
    layer.trainable = False

validator.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=5e-6),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

validator.fit(
    train_gen, validation_data=val_gen,
    epochs=8, class_weight=class_weight, callbacks=callbacks,
)

# ── Compute optimal threshold on validation set ────────────────────────────────
print("\nComputing optimal threshold ...")

def _center_crop_arr(arr: np.ndarray, scale: float) -> np.ndarray:
    """Center-crop arr (H×W×C float32) at the given scale and resize back."""
    h, w = arr.shape[:2]
    ch, cw = int(h * scale), int(w * scale)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    cropped = arr[y0: y0 + ch, x0: x0 + cw]
    # Use PIL-style resize via numpy (bilinear via OpenCV would be ideal,
    # but keeping pure numpy/tf here for simplicity in training context)
    import cv2 as _cv2
    return _cv2.resize(cropped, (w, h), interpolation=_cv2.INTER_LINEAR)


def tta_score(path: Path, mdl) -> float:
    """Compute TTA score using the same rich variant set used at inference time."""
    img      = tf.keras.utils.load_img(str(path), target_size=(224, 224))
    base_arr = tf.keras.utils.img_to_array(img).astype(np.float32) / 255.0

    crop90 = _center_crop_arr(base_arr, 0.90)
    crop80 = _center_crop_arr(base_arr, 0.80)
    crop70 = _center_crop_arr(base_arr, 0.70)

    variants = np.stack([
        base_arr,
        np.fliplr(base_arr),
        crop90,
        np.fliplr(crop90),
        crop80,
        crop70,
        np.clip(base_arr * 1.15, 0.0, 1.0),
        np.clip(base_arr * 0.85, 0.0, 1.0),
        np.clip((base_arr - 0.5) * 1.12 + 0.5, 0.0, 1.0),
    ], axis=0)

    preds  = mdl.predict(variants, verbose=0).ravel()
    top_k  = max(1, int(len(preds) * 0.6))
    return float(np.mean(np.sort(preds)[-top_k:]))

val_scores = np.array(
    [tta_score(Path(fp), validator) for fp in val_df["filepath"]],
    dtype=np.float32,
)
val_labels = val_df["label"].map({"invalid": 0, "mango": 1}).to_numpy(dtype=int)

inv_scores   = val_scores[val_labels == 0]
mango_scores = val_scores[val_labels == 1]

invert_output = float(mango_scores.mean()) < float(inv_scores.mean())
eff_scores    = 1.0 - val_scores if invert_output else val_scores

print(f"  Mango  mean score : {mango_scores.mean():.4f}")
print(f"  Invalid mean score: {inv_scores.mean():.4f}")
print(f"  Invert output     : {invert_output}")

best_thr = 0.50
best_acc = best_f1 = best_recall = best_spec = -1.0

for thr in np.linspace(0.05, 0.95, 181):
    pred = (eff_scores >= thr).astype(int)
    tp = int(((pred == 1) & (val_labels == 1)).sum())
    tn = int(((pred == 0) & (val_labels == 0)).sum())
    fp = int(((pred == 1) & (val_labels == 0)).sum())
    fn = int(((pred == 0) & (val_labels == 1)).sum())

    n       = len(val_labels)
    acc     = (tp + tn) / n if n else 0.0
    prec    = tp / (tp + fp) if (tp + fp) else 0.0
    recall  = tp / (tp + fn) if (tp + fn) else 0.0
    spec    = tn / (tn + fp) if (tn + fp) else 0.0
    f1      = 2 * prec * recall / (prec + recall) if (prec + recall) else 0.0

    if recall >= TARGET_MANGO_RECALL:
        better = (
            spec > best_spec
            or (np.isclose(spec, best_spec) and recall > best_recall)
            or (np.isclose(spec, best_spec) and np.isclose(recall, best_recall)
                and acc > best_acc)
        )
    else:
        better = best_recall < TARGET_MANGO_RECALL and (
            recall > best_recall
            or (np.isclose(recall, best_recall) and acc > best_acc)
        )

    if better:
        best_thr, best_acc, best_f1, best_recall, best_spec = (
            float(thr), float(acc), float(f1), float(recall), float(spec)
        )

# Safety floor: never let the threshold drop below 0.30
# (a very low threshold means the model is poorly calibrated — fail loudly)
if best_thr < 0.30:
    print(f"  WARNING: computed threshold {best_thr:.4f} is suspiciously low.")
    print("  Overriding to 0.30. Consider adding more diverse invalid images.")
    best_thr = 0.30

print(f"\n  Best threshold : {best_thr:.4f}")
print(f"  Mango recall   : {best_recall:.4f}  (target ≥ {TARGET_MANGO_RECALL})")
print(f"  Specificity    : {best_spec:.4f}  (invalid rejection rate)")
print(f"  Accuracy       : {best_acc:.4f}")
print(f"  F1             : {best_f1:.4f}")

# ── Save config ────────────────────────────────────────────────────────────────
config = {
    "mango_threshold"     : best_thr,
    "invert_output"       : bool(invert_output),
    "validation_accuracy" : best_acc,
    "validation_f1"       : best_f1,
    "validation_recall"   : best_recall,
    "validation_specificity": best_spec,
    "target_mango_recall" : TARGET_MANGO_RECALL,
    "mango_mean_score"    : float(mango_scores.mean()),
    "invalid_mean_score"  : float(inv_scores.mean()),
    "gray_zone_max"       : round(min(best_thr + 0.25, 0.85), 4),
    "class_order"         : ["invalid", "mango"],
}

with open(CONFIG_SAVE_PATH, "w", encoding="utf-8") as f:
    json.dump(config, f, indent=2)

validator.save(str(MODEL_SAVE_PATH))
print(f"\n✓ Validator model saved  → {MODEL_SAVE_PATH}")
print(f"✓ Config saved           → {CONFIG_SAVE_PATH}")
