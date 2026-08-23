from __future__ import annotations

import json
from pathlib import Path


def load_disease_model():
    try:
        import tensorflow as tf
    except Exception:
        return None

    base_dir = Path(__file__).resolve().parent
    model_paths = [
        base_dir / "saved_model" / "mango_disease_model.keras",
        base_dir / "saved_model" / "mango_disease_model.h5",
    ]

    last_error = None
    for model_path in model_paths:
        if not model_path.exists():
            continue
        try:
            return tf.keras.models.load_model(str(model_path), compile=False)
        except Exception as exc:
            last_error = exc

    if last_error is not None:
        raise last_error
    return None


def load_class_names(expected_count=None):
    base_dir = Path(__file__).resolve().parent
    class_names_path = base_dir / "class_names.json"
    names = []

    if class_names_path.exists():
        try:
            with open(class_names_path, "r", encoding="utf-8") as handle:
                loaded = json.load(handle)
            if isinstance(loaded, list):
                names = [str(name) for name in loaded if str(name).strip()]
        except Exception:
            names = []

    if not names:
        train_dir = base_dir.parent / "dataset" / "train"
        if train_dir.exists():
            names = sorted(
                directory.name
                for directory in train_dir.iterdir()
                if directory.is_dir()
            )

    if expected_count is not None and len(names) != expected_count:
        filtered = [name for name in names if not name.lower().startswith("invalid")]
        if len(filtered) == expected_count:
            return filtered
        if len(names) > expected_count:
            return names[:expected_count]

    return names