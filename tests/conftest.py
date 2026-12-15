"""Shared pytest helpers.

Three different reasons a test may not run, and they are reported differently:
  MISSING DEPENDENCY  - an optional Python package is not installed (e.g. transformers, mediapipe)
  MISSING ASSET       - a data/model file is absent (BlazeFace .tflite, sample photos, real HF weights)
  (a FAILED test is never a skip: it is an implementation problem or a wrong environment you must look at)
See docs/testing.md.
"""
from importlib import metadata
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def require_module(name: str, purpose: str) -> None:
    """Skip the calling test (clearly labelled) when an optional package is not installed."""
    try:
        __import__(name)
    except ImportError:
        pytest.skip(f"MISSING DEPENDENCY: '{name}' is not installed ({purpose}). Install: pip install -r requirements.txt")


def _version(dist: str) -> str:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return "NOT INSTALLED"


def pytest_report_header(config):
    """Print what is available, so a skip/fail pattern can be read at a glance."""
    from preprocessing.face_detector import HAAR_FILE, find_blazeface_model

    blaze = find_blazeface_model()
    samples = len(list((ROOT / "sample_data").glob("*.[jp][pn]g")))
    return [
        "optional dependencies: " + ", ".join(f"{d}={_version(d)}" for d in
                                              ("transformers", "mediapipe", "huggingface_hub", "torch")),
        f"assets: blazeface={blaze.name if blaze else 'MISSING'}, haar={'present' if HAAR_FILE.exists() else 'MISSING'}, "
        f"sample images={samples}",
    ]
