"""Central configuration. Every tunable number lives here, not scattered in code."""
from __future__ import annotations

import os
from dataclasses import dataclass

# Ops that Apple's MPS backend lacks fall back to CPU instead of crashing.
# Must be set BEFORE torch is imported anywhere, which is why it lives in this early-imported module.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

try:  # .env is optional
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


@dataclass(frozen=True)
class Settings:
    # --- Models. Pinned to the exact Hub commits whose config files we inspected. ---
    primary_model_id: str = os.getenv("PRIMARY_MODEL_ID", "prithivMLmods/Deep-Fake-Detector-v2-Model")
    primary_revision: str = os.getenv("PRIMARY_REVISION", "3a99ae26f52c7ac7c3a53103b6cf3a8b617f7093")
    secondary_model_id: str = os.getenv("SECONDARY_MODEL_ID", "dima806/deepfake_vs_real_image_detection")
    secondary_revision: str = os.getenv("SECONDARY_REVISION", "29e4cf9efc543845610045f6ba7e88e5cf9d9301")

    # --- Upload limits ---
    max_image_mb: int = int(os.getenv("MAX_IMAGE_MB", "10"))
    max_video_mb: int = int(os.getenv("MAX_VIDEO_MB", "50"))
    max_video_seconds: int = int(os.getenv("MAX_VIDEO_SECONDS", "30"))
    image_extensions: tuple = (".jpg", ".jpeg", ".png", ".webp")
    video_extensions: tuple = (".mp4", ".avi", ".mov", ".mkv")

    # --- Face detection ---
    face_min_confidence: float = 0.5
    face_padding: float = 0.20        # fraction of box size added on every side
    face_min_size_px: int = 24        # ignore detections smaller than this (too little detail to classify)
    detect_max_side: int = 1280       # big images are shrunk for detection only (speed); boxes are scaled back

    # --- Reporting band on the model's softmax score for "fake" ---
    # PROVISIONAL UI PLACEHOLDERS, not scientifically derived. Softmax scores of a fine-tuned
    # network are not calibrated probabilities. These numbers only decide which words the UI shows
    # ("Real-looking" / "Inconclusive" / "AI-manipulated"). In Week 3 we replace them with values
    # chosen on a labelled validation split, and report calibration alongside.
    uncertain_low: float = 0.35
    uncertain_high: float = 0.65

    # --- Video sampling ---
    sample_every_n_seconds: float = 1.0
    max_sampled_frames: int = 30
    min_frames_for_verdict: int = 3   # fewer frames with faces than this -> "Insufficient evidence"


SETTINGS = Settings()
