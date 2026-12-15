"""Image loading: bytes -> RGB numpy array (respecting EXIF rotation)."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageOps


def load_rgb(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as img:
        img = ImageOps.exif_transpose(img)  # phone photos are often stored rotated
        return np.array(img.convert("RGB"))
