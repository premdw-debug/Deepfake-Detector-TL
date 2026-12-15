"""Turn many frame scores into one video-level assessment.

Method (primary): the MEDIAN of the per-frame scores, where a frame's score is the highest fake score
among its faces. The median is robust to a few odd frames (blur, odd angle). We also report the mean,
the maximum and the share of frames at or above the "fake" band edge, so a reader can see when they disagree.

Limitations (also shown in the UI and the reports):
- Frames of one video are strongly correlated, they are not independent evidence.
- Faces are not tracked between frames: "face 1" in two frames may be different people.
- Scores are uncalibrated softmax outputs and the band edges are provisional.
- Compression, lighting and face angle change scores from frame to frame.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Sequence

from analysis.scoring import interpret_score
from config.settings import SETTINGS

NO_FACES = "No faces detected"
INSUFFICIENT = "Insufficient evidence"


@dataclass(frozen=True)
class VideoSummary:
    n_frames_with_faces: int
    n_faces: int
    mean: float | None
    median: float | None
    max: float | None
    share_fake_frames: float | None   # share of frames whose score >= the fake band edge
    verdict: str                      # NO_FACES / INSUFFICIENT / Real-looking / Inconclusive / AI-manipulated
    method: str = "median of per-frame maximum face score"


def aggregate(frame_scores: Sequence[float], n_faces: int, low: float | None = None, high: float | None = None,
              min_frames: int | None = None) -> VideoSummary:
    """frame_scores: one number per frame that had at least one face (that frame's highest fake score)."""
    hi = SETTINGS.uncertain_high if high is None else high
    need = SETTINGS.min_frames_for_verdict if min_frames is None else min_frames
    n = len(frame_scores)
    if n == 0:
        return VideoSummary(0, n_faces, None, None, None, None, NO_FACES)
    med = statistics.median(frame_scores)
    share = sum(s >= hi for s in frame_scores) / n
    verdict = INSUFFICIENT if n < need else interpret_score(med, low, high)
    return VideoSummary(n, n_faces, statistics.fmean(frame_scores), med, max(frame_scores), share, verdict)
