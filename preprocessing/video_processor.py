"""Video handling with OpenCV: probe, choose which frames to sample, decode only those frames.

Uploaded video bytes are written to a temporary file (OpenCV needs a path), and that file is deleted
as soon as the analysis finishes, even if it fails.
"""
from __future__ import annotations

import math
import os
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import cv2
import numpy as np

from config.settings import SETTINGS


class VideoError(Exception):
    """A video problem the user can understand. The message is safe to show in the UI."""


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    frame_count: int
    width: int
    height: int

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps


@contextmanager
def temporary_video_file(data: bytes, suffix: str) -> Iterator[str]:
    """Write bytes to a temp file, yield its path, always delete it afterwards."""
    fd, path = tempfile.mkstemp(suffix=suffix, prefix="dg_")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        yield path
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def probe_video(path: str, max_seconds: float | None = None) -> VideoInfo:
    """Open the video and read its properties. Raises VideoError for unreadable or too-long videos."""
    limit = SETTINGS.max_video_seconds if max_seconds is None else max_seconds
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise VideoError("This video could not be opened. It may be corrupted or use an unsupported codec.")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()
    if not math.isfinite(fps) or fps <= 0 or count <= 0 or width <= 0 or height <= 0:
        raise VideoError("This video has no readable frames or an invalid frame rate.")
    info = VideoInfo(fps, count, width, height)
    if info.duration_s > limit:
        raise VideoError(f"The video is {info.duration_s:.0f}s long; the limit is {limit:g}s.")
    return info


def choose_frame_indices(info: VideoInfo, every_n_seconds: float | None = None,
                         max_frames: int | None = None) -> list[int]:
    """Pick which frame numbers to analyse: one every N seconds, never more than max_frames (spread evenly)."""
    every = SETTINGS.sample_every_n_seconds if every_n_seconds is None else every_n_seconds
    cap_n = SETTINGS.max_sampled_frames if max_frames is None else max_frames
    if every <= 0 or cap_n < 1:
        raise ValueError("every_n_seconds must be > 0 and max_frames >= 1")
    wanted = max(1, math.ceil(info.duration_s / every))
    if wanted <= cap_n:
        step = max(1, round(info.fps * every))
        return list(range(0, info.frame_count, step))
    return sorted({int(i) for i in np.linspace(0, info.frame_count - 1, cap_n)})


def iter_sampled_frames(path: str, indices: list[int], fps: float) -> Iterator[tuple[int, float, np.ndarray | None]]:
    """Yield (frame_index, timestamp_s, RGB array) for the requested indices, reading the file once.

    A frame that cannot be decoded is yielded with None. Indices after the point where the file
    stops delivering frames are simply not yielded (the caller counts them as missing).
    """
    cap = cv2.VideoCapture(path)
    try:
        targets = iter(sorted(set(indices)))
        want = next(targets, None)
        i = 0
        while want is not None:
            if not cap.grab():
                break
            if i == want:
                ok, bgr = cap.retrieve()
                yield i, i / fps, (cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if ok and bgr is not None else None)
                want = next(targets, None)
            i += 1
    finally:
        cap.release()
