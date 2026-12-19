"""Fetch the small MediaPipe face-detector file on first start when it is missing (e.g. a fresh clone or a cloud host).

The .tflite file is git-ignored (we do not commit model files), so a hosted app has to download it. If the download
fails, face detection falls back to the OpenCV Haar cascade (kept in git) and the UI shows which detector was used.
"""
from __future__ import annotations

import logging
import urllib.request

from preprocessing.face_detector import BLAZEFACE_FILE, MODELS_DIR, find_blazeface_model

log = logging.getLogger(__name__)
BLAZEFACE_URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/"
                 "float16/latest/blaze_face_short_range.tflite")
LAST_ERROR: str | None = None      # why the last download attempt failed (shown in the UI)
MIN_BYTES = 100_000          # the real file is about 230 KB; anything much smaller is an error page


def ensure_blazeface(timeout: float = 20.0) -> bool:
    """True if a BlazeFace model file is available afterwards. Never raises."""
    global LAST_ERROR
    if find_blazeface_model() is not None:
        return True
    try:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(BLAZEFACE_URL, timeout=timeout) as resp:
            data = resp.read()
        if len(data) < MIN_BYTES:
            raise ValueError(f"downloaded file too small ({len(data)} bytes)")
        tmp = BLAZEFACE_FILE.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(BLAZEFACE_FILE)
        log.info("Downloaded BlazeFace model (%d bytes)", len(data))
        LAST_ERROR = None
        return True
    except Exception as exc:  # noqa: BLE001  (offline host etc.: fall back to OpenCV)
        LAST_ERROR = f"{type(exc).__name__}: {exc}"
        log.warning("Could not fetch the BlazeFace model (%s); face detection will use the OpenCV fallback", exc)
        return False
