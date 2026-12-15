"""Video pipeline: validate -> probe -> sample frames -> faces -> classifiers -> per-frame records -> aggregate.

No Streamlit code here. A `progress(done, total)` callback lets the UI show a progress bar.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Mapping

import pandas as pd
from PIL import Image

from analysis.aggregation import VideoSummary, aggregate
from analysis.image_analysis import AnalysisError, ClassifierLike, ModelInfo, ModelScore
from analysis.scoring import interpret_score
from config.settings import SETTINGS
from preprocessing.face_detector import FaceDetector, detect_faces
from preprocessing.video_processor import (VideoError, VideoInfo, choose_frame_indices, iter_sampled_frames,
                                           probe_video, temporary_video_file)
from utils.validators import validate_video_file


@dataclass(frozen=True)
class FrameFace:
    face_id: int                       # position within the frame; faces are NOT tracked across frames
    scores: Mapping[str, ModelScore]


@dataclass(frozen=True)
class FrameRecord:
    frame_index: int
    timestamp_s: float
    n_faces: int
    faces: list[FrameFace]
    seconds: float                     # processing time for this frame
    decoded: bool = True


@dataclass(frozen=True)
class VideoAnalysis:
    filename: str
    info: VideoInfo
    detector_name: str
    frames: list[FrameRecord]
    frames_requested: int
    summaries: Mapping[str, VideoSummary]   # key = model label
    models: list[ModelInfo]
    total_seconds: float
    every_n_seconds: float
    max_frames: int
    created_utc: str

    @property
    def frames_analysed(self) -> int:
        return sum(f.decoded for f in self.frames)

    @property
    def frames_missing(self) -> int:
        return self.frames_requested - self.frames_analysed

    @property
    def faces_detected(self) -> int:
        return sum(f.n_faces for f in self.frames)

    def frame_scores(self, label: str) -> list[tuple[float, float]]:
        """(timestamp_s, highest fake score in that frame) for frames that had faces, for one model."""
        return [(f.timestamp_s, max(face.scores[label].p_fake for face in f.faces)) for f in self.frames if f.faces]


def analyze_video(filename: str, data: bytes, detector: FaceDetector, classifiers: Mapping[str, ClassifierLike],
                  every_n_seconds: float | None = None, max_frames: int | None = None,
                  progress: Callable[[int, int], None] | None = None) -> VideoAnalysis:
    t0 = time.perf_counter()
    check = validate_video_file(filename, len(data))
    if not check.ok:
        raise AnalysisError(check.message)
    if not classifiers:
        raise AnalysisError("No model selected.")

    suffix = os.path.splitext(filename)[1].lower() or ".mp4"
    frames: list[FrameRecord] = []
    infer_time = {label: 0.0 for label in classifiers}
    with temporary_video_file(data, suffix) as path:
        try:
            info = probe_video(path)
            indices = choose_frame_indices(info, every_n_seconds, max_frames)
        except (VideoError, ValueError) as exc:
            raise AnalysisError(str(exc)) from exc
        every = every_n_seconds if every_n_seconds is not None else SETTINGS.sample_every_n_seconds
        cap_n = max_frames if max_frames is not None else SETTINGS.max_sampled_frames

        for done, (idx, ts, rgb) in enumerate(iter_sampled_frames(path, indices, info.fps), start=1):
            t1 = time.perf_counter()
            if rgb is None:
                frames.append(FrameRecord(idx, ts, 0, [], time.perf_counter() - t1, decoded=False))
            else:
                detected = detect_faces(rgb, detector)
                per_face: list[dict[str, ModelScore]] = [{} for _ in detected]
                if detected:
                    crops = [Image.fromarray(f.crop) for f in detected]
                    for label, clf in classifiers.items():
                        t2 = time.perf_counter()
                        preds = clf.predict(crops)
                        infer_time[label] += time.perf_counter() - t2
                        for scores, p in zip(per_face, preds):
                            scores[label] = ModelScore(p.p_fake, p.p_real, p.top_label, interpret_score(p.p_fake))
                frames.append(FrameRecord(idx, ts, len(detected),
                                          [FrameFace(i + 1, s) for i, s in enumerate(per_face)],
                                          time.perf_counter() - t1))
            if progress:
                progress(done, len(indices))

    summaries = {}
    for label in classifiers:
        scores = [max(face.scores[label].p_fake for face in f.faces) for f in frames if f.faces]
        n_faces = sum(f.n_faces for f in frames)
        summaries[label] = aggregate(scores, n_faces)
    models = [ModelInfo(label, c.model_id, c.revision, str(getattr(c.device, "type", c.device)), infer_time[label])
              for label, c in classifiers.items()]
    return VideoAnalysis(
        filename=filename, info=info, detector_name=detector.name, frames=frames, frames_requested=len(indices),
        summaries=summaries, models=models, total_seconds=time.perf_counter() - t0, every_n_seconds=every,
        max_frames=cap_n, created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"))


def frames_table(a: VideoAnalysis) -> pd.DataFrame:
    """One row per face per frame (frames without faces or undecodable frames get one row with a status)."""
    rows = []
    for f in a.frames:
        base = {"frame": f.frame_index, "time_s": round(f.timestamp_s, 2), "faces_in_frame": f.n_faces,
                "frame_seconds": round(f.seconds, 3)}
        if not f.decoded:
            rows.append({**base, "face": None, "status": "frame could not be decoded"})
        elif not f.faces:
            rows.append({**base, "face": None, "status": "no face detected"})
        for face in f.faces:
            row = {**base, "face": face.face_id, "status": "analysed"}
            for label, s in face.scores.items():
                row[f"{label} fake score"] = round(s.p_fake, 3)
                row[f"{label} assessment"] = s.verdict
            rows.append(row)
    return pd.DataFrame(rows)
