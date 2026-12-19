"""Face detection and extraction.

Detection answers ONLY "where is a face?". It says nothing about real vs fake; that is the
classifier's job (models/classifier.py).

Two interchangeable backends:
  * MediaPipeFaceDetector - preferred (BlazeFace, MediaPipe Tasks API; needs a .tflite file)
  * OpenCVHaarDetector    - fallback (classic Haar cascade; ships as a small XML file)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol

import cv2
import numpy as np

from config.settings import SETTINGS
from utils.logging_config import get_logger

log = get_logger(__name__)

MODELS_DIR = Path(__file__).resolve().parent.parent / "assets" / "models"
BLAZEFACE_FILE = MODELS_DIR / "blaze_face_short_range.tflite"          # official Tasks-API bundle (preferred)
BLAZEFACE_LEGACY_FILE = MODELS_DIR / "face_detection_short_range_legacy.tflite"  # same family, from the mediapipe 0.10.18 wheel
HAAR_FILE = MODELS_DIR / "haarcascade_frontalface_default.xml"


@dataclass(frozen=True)
class FaceBox:
    """Pixel box on the ORIGINAL image. x2/y2 are exclusive (numpy slicing style)."""
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: Optional[float]  # None for Haar (it gives no usable score)
    detector: str

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1


@dataclass(frozen=True)
class DetectedFace:
    face_id: int          # 1-based, left to right
    box: FaceBox          # padded, clipped box actually used for the crop
    crop: np.ndarray      # RGB uint8


class FaceDetector(Protocol):
    name: str

    def detect(self, rgb: np.ndarray) -> list[FaceBox]: ...


def pad_box(box: FaceBox, image_shape: tuple, padding: float) -> FaceBox:
    """Grow a box by `padding` (fraction of its size) on each side, then clip to the image."""
    h, w = image_shape[:2]
    dx, dy = int(round(box.width * padding)), int(round(box.height * padding))
    return FaceBox(max(0, box.x1 - dx), max(0, box.y1 - dy), min(w, box.x2 + dx), min(h, box.y2 + dy),
                   box.confidence, box.detector)


class OpenCVHaarDetector:
    name = "opencv-haar"

    def __init__(self, cascade_path: Path | None = None) -> None:
        path = cascade_path or HAAR_FILE
        if not Path(path).exists() and hasattr(cv2, "data"):
            path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if not Path(path).exists():
            raise FileNotFoundError(f"Haar cascade not found at {path}. Run: python scripts/download_assets.py")
        self._cascade = cv2.CascadeClassifier(str(path))
        if self._cascade.empty():
            raise RuntimeError(f"Could not load Haar cascade from {path}")

    def detect(self, rgb: np.ndarray) -> list[FaceBox]:
        # minNeighbors=9 is deliberately strict: at the default 5, hands and background were flagged
        # as faces on our sample images. Tuned on a tiny set, so it may miss hard faces. Hence MediaPipe is preferred.
        gray = cv2.equalizeHist(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        found = self._cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=9, minSize=(30, 30))
        return [FaceBox(int(x), int(y), int(x + w), int(y + h), None, self.name) for x, y, w, h in found]


def find_blazeface_model() -> Path | None:
    """First existing BlazeFace file, official bundle preferred, or None."""
    for candidate in (BLAZEFACE_FILE, BLAZEFACE_LEGACY_FILE):
        if candidate.exists() and candidate.stat().st_size > 1000:
            return candidate
    return None


class MediaPipeFaceDetector:
    name = "mediapipe-blazeface"

    def __init__(self, model_path: Path | None = None, min_confidence: float | None = None) -> None:
        # 1) Check the model asset FIRST, so a missing file is always reported as FileNotFoundError,
        #    whether or not the mediapipe package happens to be installed.
        path = Path(model_path) if model_path else find_blazeface_model()
        if path is None or not Path(path).exists():
            raise FileNotFoundError("BlazeFace model not found in assets/models/. Run: python scripts/download_assets.py")
        self.model_file = Path(path).name

        # 2) Only then import mediapipe (lazily, so the OpenCV path works without it).
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
        except ImportError as exc:
            raise ImportError("MediaPipe is not installed. Run: pip install -r requirements.txt "
                              "(or use the OpenCV fallback: --detector opencv)") from exc
        options = vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(path)),
            min_detection_confidence=min_confidence or SETTINGS.face_min_confidence,
        )
        self._mp = mp
        self._detector = vision.FaceDetector.create_from_options(options)

    def close(self) -> None:
        """Release the native detector now (avoids a harmless noisy error at interpreter exit)."""
        if self._detector is not None:
            self._detector.close()
            self._detector = None

    def _detect_once(self, rgb: np.ndarray, dx: int = 0, dy: int = 0) -> list[FaceBox]:
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self._detector.detect(image)
        h, w = rgb.shape[:2]
        boxes = []
        for det in result.detections:
            bb = det.bounding_box  # origin_x, origin_y, width, height in pixels
            x1, y1 = max(0, bb.origin_x), max(0, bb.origin_y)
            x2, y2 = min(w, bb.origin_x + bb.width), min(h, bb.origin_y + bb.height)
            score = float(det.categories[0].score) if det.categories else None
            if x2 > x1 and y2 > y1:
                boxes.append(FaceBox(x1 + dx, y1 + dy, x2 + dx, y2 + dy, score, self.name))
        return boxes

    def detect(self, rgb: np.ndarray) -> list[FaceBox]:
        """BlazeFace short-range shrinks its input to ~128x128 internally, so in a wide group photo
        each face becomes tiny and is missed (we measured 1 of 3 faces on a 3-face composite).
        For wide/tall images we therefore ALSO scan overlapping square tiles and merge duplicates."""
        h, w = rgb.shape[:2]
        boxes = self._detect_once(rgb)
        long_side, short_side = max(h, w), min(h, w)
        if long_side / short_side > 1.3:
            step = max(1, short_side // 2)
            for off in range(0, long_side - short_side + step, step):
                off = min(off, long_side - short_side)
                tile = rgb[:, off:off + short_side] if w >= h else rgb[off:off + short_side, :]
                boxes += self._detect_once(tile, dx=off if w >= h else 0, dy=0 if w >= h else off)
        return _merge_duplicates(boxes)


def _iou(a: FaceBox, b: FaceBox) -> float:
    ix = max(0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = ix * iy
    union = a.width * a.height + b.width * b.height - inter
    return inter / union if union else 0.0


def _merge_duplicates(boxes: list[FaceBox], iou_threshold: float = 0.3) -> list[FaceBox]:
    """Non-maximum suppression: when boxes overlap, keep the more confident one."""
    kept: list[FaceBox] = []
    for b in sorted(boxes, key=lambda b: b.confidence or 0.0, reverse=True):
        if all(_iou(b, k) < iou_threshold for k in kept):
            kept.append(b)
    return kept


def build_face_detector(backend: str = "auto") -> FaceDetector:
    """backend: 'auto' (MediaPipe if usable, else OpenCV), 'mediapipe', or 'opencv'."""
    if backend in ("auto", "mediapipe"):
        try:
            return MediaPipeFaceDetector()
        except Exception as exc:  # noqa: BLE001
            if backend == "mediapipe":
                raise
            log.warning("MediaPipe unavailable (%s); using OpenCV Haar fallback", exc)
            fallback = OpenCVHaarDetector()
            fallback.fallback_reason = f"{type(exc).__name__}: {exc}"      # shown in the UI so a host problem is visible
            return fallback
    return OpenCVHaarDetector()


def detect_faces(rgb: np.ndarray, detector: FaceDetector, padding: float | None = None,
                 min_size_px: int | None = None) -> list[DetectedFace]:
    """Detect faces and return padded crops, sorted left to right.

    Large images are shrunk for detection only (speed), then boxes are mapped back to the full-size
    image so crops keep full quality.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected an RGB uint8 image of shape (H, W, 3)")
    padding = SETTINGS.face_padding if padding is None else padding
    min_size = SETTINGS.face_min_size_px if min_size_px is None else min_size_px

    h, w = rgb.shape[:2]
    scale = min(1.0, SETTINGS.detect_max_side / max(h, w))
    small = rgb if scale == 1.0 else cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)

    boxes = []
    for b in detector.detect(small):
        full = FaceBox(round(b.x1 / scale), round(b.y1 / scale), round(b.x2 / scale), round(b.y2 / scale),
                       b.confidence, b.detector)
        if min(full.width, full.height) >= min_size:
            boxes.append(pad_box(full, rgb.shape, padding))

    boxes.sort(key=lambda b: b.x1)
    return [DetectedFace(i + 1, b, rgb[b.y1:b.y2, b.x1:b.x2].copy()) for i, b in enumerate(boxes)]


def draw_boxes(rgb: np.ndarray, faces: list[DetectedFace]) -> np.ndarray:
    """Return a copy of the image with numbered boxes drawn on it."""
    out = rgb.copy()
    thickness = max(2, round(max(out.shape[:2]) / 400))
    for f in faces:
        b = f.box
        cv2.rectangle(out, (b.x1, b.y1), (b.x2, b.y2), (0, 220, 120), thickness)
        label_y = b.y1 - 6 if b.y1 > 24 * thickness else b.y1 + 22 * thickness
        cv2.putText(out, f"Face {f.face_id}", (b.x1 + 2, label_y), cv2.FONT_HERSHEY_SIMPLEX,
                    thickness / 3 + 0.5, (0, 220, 120), thickness, cv2.LINE_AA)
    return out
