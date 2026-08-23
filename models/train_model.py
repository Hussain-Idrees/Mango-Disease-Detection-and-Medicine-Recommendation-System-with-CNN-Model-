import json
import tensorflow as tf
ImageDataGenerator = tf.keras.preprocessing.image.ImageDataGenerator
import os
import numpy as np
from pathlib import Path
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True   # prevent crash on partially-downloaded images

try:
    from models.cnn_architecture import build_model
except ModuleNotFoundError:
    from cnn_architecture import build_model

# ── CONFIGURATION ──────────────────────────────────────────────────────────────
#
# Why these values?
#
# HEAD_EPOCHS  = 15   EarlyStopping fires before this if val_accuracy plateaus,
#                     but 15 gives the head enough attempts to converge. The old
#                     value of 4 was far too few for 14 fine-grained classes.
#
# FINETUNE_EPOCHS = 10  Same reasoning — the old value of 2 meant almost no
#                     backbone adaptation, leaving the model unable to distinguish
#                     visually similar diseases (e.g. Anthracnose vs Black Mould).
#
# BATCH_SIZE = 16     Kept small so each batch contains examples from more classes
#                     despite the class imbalance.
#
IMAGE_SIZE      = (224, 224)
BATCH_SIZE      = 16
HEAD_EPOCHS     = 15
FINETUNE_EPOCHS = 10
VALIDATION_SPLIT = 0.20
VALID_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

PROJECT_ROOT    = Path(__file__).resolve().parents[1]
TRAIN_DIR       = PROJECT_ROOT / "dataset" / "train"
MODEL_SAVE_PATH = PROJECT_ROOT / "models" / "saved_model" / "mango_disease_model.keras"
CLASS_NAMES_PATH = PROJECT_ROOT / "models" / "class_names.json"


def has_image_files(directory: Path) -> bool:
    return any(
        f.is_file() and f.suffix.lower() in VALID_EXTENSIONS
        for f in directory.rglob("*")
    )


if not TRAIN_DIR.exists():
    raise FileNotFoundError(f"Training directory not found: {TRAIN_DIR}")

# Discover classes from the actual folder names (alphabetical = stable ordering).
class_names = sorted(
    d.name
    for d in TRAIN_DIR.iterdir()
    if d.is_dir() and has_image_files(d)
)

if not class_names:
    raise RuntimeError(
        f"No image classes found in {TRAIN_DIR}. Add images before training."
    )

NUM_CLASSES = len(class_names)
print(f"\nClasses found ({NUM_CLASSES}): {class_names}\n")

os.makedirs(CLASS_NAMES_PATH.parent, exist_ok=True)
with open(CLASS_NAMES_PATH, "w", encoding="utf-8") as f:
    json.dump(class_names, f, indent=2)
print(f"Saved class order → {CLASS_NAMES_PATH}")

# Print per-class image counts so the user can see the imbalance
print("\nImages per class:")
counts_for_log = {}
for name in class_names:
    n = sum(1 for p in (TRAIN_DIR / name).rglob("*")
            if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS)
    counts_for_log[name] = n
    bar = "█" * (n // 50)
    print(f"  {name:<28} {n:4d}  {bar}")
print()

# ── DATA GENERATORS ────────────────────────────────────────────────────────────
#
# Augmentation strategy for a dataset with class imbalance:
#   • Fruit disease classes (258–491 images) need more diversity to prevent the
#     model from relying on narrow texture cues.
#   • channel_shift_range simulates different camera colour temperatures.
#   • zoom_range=0.25 handles varied photo distances.
#   • brightness_range covers poorly-lit or overexposed field photos.
#
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=25,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.15,
    zoom_range=0.25,
    horizontal_flip=True,
    vertical_flip=False,
    brightness_range=[0.65, 1.35],
    channel_shift_range=15.0,       # vary colour temperature
    fill_mode="nearest",
    validation_split=VALIDATION_SPLIT,
)

# Validation images: rescale only (no augmentation for an unbiased accuracy signal).
val_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=VALIDATION_SPLIT,
)

train_data = train_datagen.flow_from_directory(
    str(TRAIN_DIR),
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    classes=class_names,
    shuffle=True,
)

val_data = val_datagen.flow_from_directory(
    str(TRAIN_DIR),
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    classes=class_names,
    shuffle=False,
)

# ── CLASS WEIGHTS ──────────────────────────────────────────────────────────────
# Standard inverse-frequency weighting so the fruit disease classes (fewer images)
# are penalised as heavily as the larger leaf disease classes when missed.
class_counts = train_data.classes
total        = len(class_counts)
class_weight = {}
for idx in range(NUM_CLASSES):
    count = int((class_counts == idx).sum())
    class_weight[idx] = (total / (NUM_CLASSES * count)) if count > 0 else 1.0

print("\nClass weights (higher = penalised more when missed):")
for idx, name in enumerate(class_names):
    print(f"  {name:<28} {class_weight[idx]:.3f}")
print()

# ── BUILD & COMPILE (PHASE 1: head only) ───────────────────────────────────────
model = build_model(NUM_CLASSES)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=["accuracy"],
)

# label_smoothing=0.05: prevents the model from becoming overconfident on training
# examples, which significantly improves generalisation on unseen disease images.

callbacks_head = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=5,                 # was 3; more patience for the larger model
        restore_best_weights=True,
        verbose=1,
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.4,
        patience=3,
        min_lr=1e-7,
        verbose=1,
    ),
]

print("══ Phase 1: Training classification head (backbone frozen) ══")
model.fit(
    train_data,
    validation_data=val_data,
    epochs=HEAD_EPOCHS,
    class_weight=class_weight,
    callbacks=callbacks_head,
)

# ── FINE-TUNE (PHASE 2: unfreeze top backbone layers) ─────────────────────────
# Finding the MobileNetV2 sub-model robustly:
base_model = None
for layer in model.layers:
    if isinstance(layer, tf.keras.Model) and len(getattr(layer, "layers", [])) > 50:
        base_model = layer
        break
if base_model is None:
    base_model = next(
        (l for l in model.layers if isinstance(l, tf.keras.Model)), None
    )
if base_model is None:
    for layer in model.layers:
        if "mobilenet" in layer.name.lower():
            base_model = layer
            break

if base_model is not None:
    base_model.trainable = True
    # Unfreeze top 50 layers — gives the backbone room to adapt its high-level
    # features to mango-specific disease textures (was only 40 layers before).
    for layer in base_model.layers[:-50]:
        layer.trainable = False
    n_trainable = sum(1 for l in base_model.layers if l.trainable)
    print(f"\nUnfroze top {n_trainable} backbone layers for fine-tuning.")
else:
    print("Warning: MobileNetV2 backbone not found. Fine-tuning all layers.")
    for layer in model.layers:
        layer.trainable = True

model.compile(
    # Very low learning rate to make small, careful adjustments to the backbone
    # without destroying the ImageNet features that were already learned.
    optimizer=tf.keras.optimizers.Adam(learning_rate=5e-6),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=["accuracy"],
)

callbacks_finetune = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=5,
        restore_best_weights=True,
        verbose=1,
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.4,
        patience=3,
        min_lr=1e-8,
        verbose=1,
    ),
]

print("\n══ Phase 2: Fine-tuning top backbone layers ══")
model.fit(
    train_data,
    validation_data=val_data,
    epochs=FINETUNE_EPOCHS,
    class_weight=class_weight,
    callbacks=callbacks_finetune,
)

# ── SAVE ───────────────────────────────────────────────────────────────────────
os.makedirs(MODEL_SAVE_PATH.parent, exist_ok=True)
model.save(str(MODEL_SAVE_PATH))
model.save(str(MODEL_SAVE_PATH.with_suffix(".h5")))
print(f"\n✓ Disease model saved → {MODEL_SAVE_PATH}")
print(f"✓ Legacy H5 copy saved → {MODEL_SAVE_PATH.with_suffix('.h5')}")

# ── QUICK VALIDATION SUMMARY ───────────────────────────────────────────────────
print("\nEvaluating on validation set ...")
loss, acc = model.evaluate(val_data, verbose=0)
print(f"  Val loss     : {loss:.4f}")
print(f"  Val accuracy : {acc*100:.1f}%")
if acc < 0.70:
    print("\n  ⚠  Accuracy is below 70%. Consider:")
    print("     • Adding more images for under-represented classes")
    print("     • Running prepare_and_retrain.py again")
else:
    print(f"\n  ✓ Model trained successfully with {acc*100:.1f}% validation accuracy.")
