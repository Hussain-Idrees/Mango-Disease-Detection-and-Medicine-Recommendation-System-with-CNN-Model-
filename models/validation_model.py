import sitecustomize  # noqa: F401

import numpy as np
from pathlib import Path
from PIL import Image

try:
    import tensorflow as tf
except ModuleNotFoundError:
    tf = None

MODEL_PATH = Path(__file__).resolve().parent / "validation_model.h5"

def load_validation_model():
    if tf is None:
        print("Validation model unavailable: TensorFlow is not installed in this environment.")
        return None
    try:
        model = tf.keras.models.load_model(str(MODEL_PATH), compile=False)
    except Exception:
        print("Validation model not found. Train it first using train_validation.py")
        return None
    return model


def _center_crop(arr: np.ndarray, scale: float) -> np.ndarray:
    """Return a center-cropped version of arr (H×W×C, float32) resized to its original size."""
    h, w = arr.shape[:2]
    ch = int(h * scale)
    cw = int(w * scale)
    y0 = (h - ch) // 2
    x0 = (w - cw) // 2
    cropped = arr[y0: y0 + ch, x0: x0 + cw]
    image = Image.fromarray(np.clip(cropped * 255.0, 0.0, 255.0).astype(np.uint8))
    resize_filter = getattr(Image, "Resampling", Image).BILINEAR
    return np.asarray(image.resize((w, h), resize_filter), dtype=np.float32) / 255.0


def predict_validator_score(image, model):
    """
    Return the averaged validator score over a rich set of TTA variants.

    Using center crops dramatically reduces sensitivity to backgrounds —
    the model focuses on the mango/leaf itself rather than the surrounding scene.
    This is the main fix for internet photos being scored low.
    """
    if model is None:
        return 0.0

    rgb = np.asarray(image)
    if rgb.ndim == 2:
        rgb = np.stack([rgb, rgb, rgb], axis=-1)
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0.0, 1.0)
        rgb = (rgb * 255.0).astype(np.uint8)
    image = Image.fromarray(rgb, mode="RGB")
    resize_filter = getattr(Image, "Resampling", Image).BILINEAR
    base = np.asarray(image.resize((224, 224), resize_filter), dtype=np.float32) / 255.0

    # Crop variants — focus on the object, not the background
    crop90 = _center_crop(base, 0.90)   # 90 % center crop
    crop80 = _center_crop(base, 0.80)   # 80 % center crop
    crop70 = _center_crop(base, 0.70)   # 70 % center crop (tight around subject)

    # Brightness/contrast variants — handle different camera exposures
    bright  = np.clip(base * 1.15, 0.0, 1.0)
    dark    = np.clip(base * 0.85, 0.0, 1.0)
    contrast = np.clip((base - 0.5) * 1.12 + 0.5, 0.0, 1.0)

    variants = np.stack([
        base,               # original
        np.fliplr(base),    # horizontal flip
        crop90,             # slight center crop
        np.fliplr(crop90),  # flipped center crop
        crop80,             # tighter crop
        crop70,             # tightest crop — background almost gone
        bright,
        dark,
        contrast,
    ], axis=0)

    predictions = model.predict(variants, verbose=0).ravel()

    # Use the median of the top-60 % scores rather than plain mean.
    # This discards the lowest outliers (e.g. a single dark variant that confuses
    # the model) while not being swayed by the top outliers either.
    top_k = max(1, int(len(predictions) * 0.6))
    top_scores = np.sort(predictions)[-top_k:]
    return float(np.mean(top_scores))


def validate_image(image, model, threshold=0.5, invert_output=False):
    # If validator model is unavailable, caller should apply fallback logic.
    if model is None:
        return None, 0.0

    raw_score = predict_validator_score(image, model)
    # Some legacy validators were trained with opposite target mapping.
    mango_prob = 1.0 - raw_score if invert_output else raw_score
    return mango_prob > threshold, mango_prob
