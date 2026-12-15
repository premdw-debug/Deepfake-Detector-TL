"""Image pipeline as one function: bytes -> validated -> faces -> classifier(s) -> structured result.

This module has NO Streamlit code, so it can be unit-tested with a fake classifier and reused by the
video pipeline later. Uploaded bytes are processed in memory only; nothing is written to disk.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Mapping, Protocol, Sequence

from PIL import Image

from analysis.scoring import interpret_score
from preprocessing.face_detector import DetectedFace, FaceDetector, detect_faces
from preprocessing.image_processor import load_rgb
from utils.validators import validate_image


class AnalysisError(Exception):
    """A problem the user can understand (bad file etc.). The message is safe to show in the UI."""


class ClassifierLike(Protocol):
    model_id: str
    revision: str | None
    device: object

    def predict(self, images: Sequence[Image.Image], batch_size: int = 8) -> list: ...


@dataclass(frozen=True)
class ModelInfo:
    label: str            # "Primary" / "Secondary"
    model_id: str
    revision: str | None
    device: str
    seconds: float        # inference time for all faces in this image


@dataclass(frozen=True)
class ModelScore:
    p_fake: float         # raw softmax score for the model's fake class (NOT a calibrated probability)
    p_real: float
    top_label: str        # raw label name from the model config
    verdict: str          # Real-looking / Inconclusive / AI-manipulated (provisional bands)


@dataclass(frozen=True)
class FaceAnalysis:
    face: DetectedFace
    scores: Mapping[str, ModelScore]   # key = model label

    @property
    def models_disagree(self) -> bool:
        return len({s.verdict for s in self.scores.values()}) > 1


@dataclass(frozen=True)
class ImageAnalysis:
    filename: str
    width: int
    height: int
    detector_name: str
    faces: list[FaceAnalysis]
    models: list[ModelInfo]
    total_seconds: float
    created_utc: str


def analyze_image(filename: str, data: bytes, detector: FaceDetector,
                  classifiers: Mapping[str, ClassifierLike]) -> ImageAnalysis:
    """Run the full image pipeline. An image with no faces returns a result with faces == []."""
    t0 = time.perf_counter()
    check = validate_image(filename, data)
    if not check.ok:
        raise AnalysisError(check.message)
    if not classifiers:
        raise AnalysisError("No model selected.")

    rgb = load_rgb(data)
    detected = detect_faces(rgb, detector)

    per_face: list[dict[str, ModelScore]] = [{} for _ in detected]
    infos: list[ModelInfo] = []
    if detected:
        crops = [Image.fromarray(f.crop) for f in detected]
        for label, clf in classifiers.items():
            t1 = time.perf_counter()
            preds = clf.predict(crops)
            infos.append(ModelInfo(label, clf.model_id, clf.revision, str(getattr(clf.device, "type", clf.device)),
                                   time.perf_counter() - t1))
            for scores, p in zip(per_face, preds):
                scores[label] = ModelScore(p.p_fake, p.p_real, p.top_label, interpret_score(p.p_fake))

    return ImageAnalysis(
        filename=filename, width=rgb.shape[1], height=rgb.shape[0], detector_name=detector.name,
        faces=[FaceAnalysis(f, s) for f, s in zip(detected, per_face)], models=infos,
        total_seconds=time.perf_counter() - t0,
        created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    )
