import sitecustomize  # noqa: F401

from pathlib import Path
from PIL import Image
import numpy as np
from models.validation_model import load_validation_model, predict_validator_score


def _load_rgb_image(image_path):
    try:
        with Image.open(image_path) as image:
            return np.array(image.convert("RGB"))
    except (FileNotFoundError, OSError):
        return None

base = Path(r'd:/FYP/mango_disease_project')
model = load_validation_model()
print('model_loaded', model is not None)

samples = []
for root in [base / 'dataset' / 'mango', base / 'dataset' / 'invalid']:
    for p in root.rglob('*'):
        if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}:
            samples.append(p)
            break

for p in samples:
    img = _load_rgb_image(p)
    print(p.parent.name, p.name, predict_validator_score(img, model) if model is not None else None)
