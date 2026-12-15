"""Input validation: check uploads BEFORE any heavy processing."""
from __future__ import annotations

import io
from dataclasses import dataclass

from PIL import Image, UnidentifiedImageError

from config.settings import SETTINGS


@dataclass
class ValidationResult:
    ok: bool
    message: str = ""


def _ext(filename: str) -> str:
    return "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


def validate_image(filename: str, data: bytes) -> ValidationResult:
    if _ext(filename) not in SETTINGS.image_extensions:
        return ValidationResult(False, "Unsupported image type. Allowed: " + ", ".join(SETTINGS.image_extensions))
    if len(data) == 0:
        return ValidationResult(False, "The file is empty.")
    if len(data) > SETTINGS.max_image_mb * 1024 * 1024:
        return ValidationResult(False, f"Image is larger than {SETTINGS.max_image_mb} MB.")
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()  # confirms it really is an image, not just named like one
    except (UnidentifiedImageError, OSError, SyntaxError):
        return ValidationResult(False, "The file is not a valid image or is corrupted.")
    return ValidationResult(True)


def validate_video_file(filename: str, size_bytes: int) -> ValidationResult:
    """Cheap checks only. Duration is checked later with OpenCV."""
    if _ext(filename) not in SETTINGS.video_extensions:
        return ValidationResult(False, "Unsupported video type. Allowed: " + ", ".join(SETTINGS.video_extensions))
    if size_bytes == 0:
        return ValidationResult(False, "The file is empty.")
    if size_bytes > SETTINGS.max_video_mb * 1024 * 1024:
        return ValidationResult(False, f"Video is larger than {SETTINGS.max_video_mb} MB.")
    return ValidationResult(True)
