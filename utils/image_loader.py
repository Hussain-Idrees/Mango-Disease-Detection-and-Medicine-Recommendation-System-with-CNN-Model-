from __future__ import annotations

import numpy as np
from PIL import Image, UnidentifiedImageError


def load_rgb_image(image_path):
    try:
        with Image.open(image_path) as image:
            return np.array(image.convert("RGB"))
    except (FileNotFoundError, UnidentifiedImageError, OSError):
        return None