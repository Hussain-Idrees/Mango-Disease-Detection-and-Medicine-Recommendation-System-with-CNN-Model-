import tensorflow as tf
import os
from pathlib import Path

ImageDataGenerator = tf.keras.preprocessing.image.ImageDataGenerator

# =============================
# CONFIGURATION
# =============================
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 10

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = PROJECT_ROOT / "dataset" / "train"
VAL_DIR = PROJECT_ROOT / "dataset" / "validation"
MODEL_SAVE_PATH = PROJECT_ROOT / "models" / "saved_model" / "mango_disease_model.keras"

if not TRAIN_DIR.exists():
    raise FileNotFoundError(f"Training directory not found: {TRAIN_DIR}")


def _has_images(directory: Path) -> bool:
    valid_ext = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}
    if not directory.exists():
        return False
    for file_path in directory.rglob("*"):
        if file_path.is_file() and file_path.suffix.lower() in valid_ext:
            return True
    return False


use_val_split_from_train = not _has_images(VAL_DIR)

# =============================
# DATA AUGMENTATION
# =============================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2 if use_val_split_from_train else 0.0,
)

val_datagen = ImageDataGenerator(
    rescale=1./255
)

train_data = train_datagen.flow_from_directory(
    str(TRAIN_DIR),
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training' if use_val_split_from_train else None,
)

if use_val_split_from_train:
    print("Validation folder is empty or missing images. Using 20% split from training folder.")
    val_data = train_datagen.flow_from_directory(
        str(TRAIN_DIR),
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
    )
else:
    val_data = val_datagen.flow_from_directory(
        str(VAL_DIR),
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
    )

# Automatically detect number of classes.
NUM_CLASSES = len(train_data.class_indices)

# =============================
# MODEL ARCHITECTURE
# =============================
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

x = base_model.output
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dense(128, activation='relu')(x)
x = tf.keras.layers.Dropout(0.5)(x)
output = tf.keras.layers.Dense(NUM_CLASSES, activation='softmax')(x)

model = tf.keras.models.Model(inputs=base_model.input, outputs=output)

# =============================
# COMPILE MODEL
# =============================
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# =============================
# TRAIN MODEL
# =============================
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS
)

# =============================
# SAVE MODEL
# =============================
os.makedirs(MODEL_SAVE_PATH.parent, exist_ok=True)
model.save(str(MODEL_SAVE_PATH))
model.save(str(MODEL_SAVE_PATH.with_suffix(".h5")))

print("Model training completed and saved successfully!")