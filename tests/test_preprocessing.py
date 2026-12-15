import io

import numpy as np
from PIL import Image

from analysis.scoring import FAKE, INCONCLUSIVE, REAL, interpret_score
from preprocessing.face_detector import FaceBox, pad_box
from preprocessing.image_processor import load_rgb

import pytest


def _bytes(img: Image.Image, fmt="PNG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_load_rgb_converts_rgba_and_grayscale():
    assert load_rgb(_bytes(Image.new("RGBA", (10, 8), (1, 2, 3, 255)))).shape == (8, 10, 3)
    assert load_rgb(_bytes(Image.new("L", (10, 8), 100))).shape == (8, 10, 3)


def test_load_rgb_applies_exif_rotation():
    img = Image.new("RGB", (20, 10), "red")
    exif = Image.Exif()
    exif[0x0112] = 6  # "rotate 90 degrees"
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    assert load_rgb(buf.getvalue()).shape == (20, 10, 3)  # width/height swapped


def test_pad_box_grows_and_clips_to_image():
    b = FaceBox(10, 10, 60, 60, None, "t")
    p = pad_box(b, (100, 100, 3), 0.2)
    assert (p.x1, p.y1, p.x2, p.y2) == (0, 0, 70, 70)
    corner = pad_box(FaceBox(80, 80, 100, 100, None, "t"), (100, 100, 3), 0.5)
    assert corner.x2 == 100 and corner.y2 == 100


@pytest.mark.parametrize("p,expected", [(0.05, REAL), (0.35, REAL), (0.5, INCONCLUSIVE), (0.65, FAKE), (0.99, FAKE)])
def test_interpret_score_bands(p, expected):
    assert interpret_score(p) == expected


def test_interpret_score_rejects_bad_band():
    with pytest.raises(ValueError):
        interpret_score(0.5, low=0.8, high=0.2)
