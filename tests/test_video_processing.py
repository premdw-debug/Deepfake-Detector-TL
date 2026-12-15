"""Video pipeline tests. Videos are generated on the fly (no big files in the repo); the model is faked."""
import json
import os
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from analysis.aggregation import INSUFFICIENT, NO_FACES, aggregate
from analysis.image_analysis import AnalysisError
from analysis.report import DISCLAIMER, video_to_json, video_to_markdown
from analysis.video_analysis import analyze_video, frames_table
from models.classifier import Prediction
from preprocessing.face_detector import FaceBox
from preprocessing.video_processor import (VideoError, VideoInfo, choose_frame_indices, iter_sampled_frames,
                                           probe_video, temporary_video_file)
from tests.conftest import ROOT


def write_video(path, n_frames=30, fps=10, size=(160, 120), frame_fn=None):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(n_frames):
        w.write(frame_fn(i) if frame_fn else np.full((size[1], size[0], 3), (i * 7) % 255, np.uint8))
    w.release()
    return path.read_bytes()


class FakeDetector:
    name = "fake-detector"

    def __init__(self, faces_per_frame=1):
        self.n = faces_per_frame

    def detect(self, rgb):
        return [FaceBox(10 + 50 * i, 10, 60 + 50 * i, 70, 0.9, "fake") for i in range(self.n)]


class FakeClassifier:
    revision = "abcdef1234"
    device = SimpleNamespace(type="cpu")

    def __init__(self, model_id, p_fake):
        self.model_id, self.p_fake = model_id, p_fake

    def predict(self, images, batch_size=8):
        return [Prediction(self.p_fake, 1 - self.p_fake, "Fake") for _ in images]


# ------------------------------------------------------------- probing / sampling
def test_probe_reads_properties(tmp_path):
    p = tmp_path / "a.mp4"
    write_video(p, n_frames=30, fps=10)
    info = probe_video(str(p))
    assert info.frame_count == 30 and info.fps == 10 and (info.width, info.height) == (160, 120)
    assert info.duration_s == pytest.approx(3.0)


def test_probe_rejects_garbage_and_too_long(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"this is not a video" * 100)
    with pytest.raises(VideoError):
        probe_video(str(bad))
    p = tmp_path / "long.mp4"
    write_video(p, n_frames=50, fps=10)
    with pytest.raises(VideoError, match="limit"):
        probe_video(str(p), max_seconds=2)


def test_choose_indices_interval_and_cap():
    info = VideoInfo(fps=10, frame_count=100, width=1, height=1)   # 10 s
    assert choose_frame_indices(info, every_n_seconds=1, max_frames=30) == list(range(0, 100, 10))
    capped = choose_frame_indices(info, every_n_seconds=0.1, max_frames=5)
    assert len(capped) == 5 and capped[0] == 0 and capped[-1] == 99 and capped == sorted(capped)
    with pytest.raises(ValueError):
        choose_frame_indices(info, every_n_seconds=0)


def test_iter_sampled_frames_returns_requested_frames(tmp_path):
    p = tmp_path / "a.mp4"
    write_video(p, n_frames=30, fps=10)
    got = list(iter_sampled_frames(str(p), [0, 10, 20], fps=10))
    assert [g[0] for g in got] == [0, 10, 20] and [g[1] for g in got] == [0.0, 1.0, 2.0]
    assert all(g[2].shape == (120, 160, 3) for g in got)


def test_iter_stops_cleanly_when_file_has_fewer_frames(tmp_path):
    p = tmp_path / "a.mp4"
    write_video(p, n_frames=10, fps=10)
    got = list(iter_sampled_frames(str(p), [0, 5, 500], fps=10))
    assert [g[0] for g in got] == [0, 5]


def test_temp_file_is_deleted_even_on_error():
    seen = {}
    with pytest.raises(RuntimeError):
        with temporary_video_file(b"abc", ".mp4") as path:
            seen["p"] = path
            assert os.path.exists(path)
            raise RuntimeError("boom")
    assert not os.path.exists(seen["p"])


# ------------------------------------------------------------- aggregation
def test_aggregate_basic_numbers():
    s = aggregate([0.1, 0.2, 0.9, 0.8, 0.3], n_faces=5)
    assert s.n_frames_with_faces == 5 and s.median == 0.3 and s.max == 0.9
    assert s.mean == pytest.approx(0.46) and s.share_fake_frames == pytest.approx(0.4)
    assert s.verdict == "Real-looking"          # median 0.3 <= 0.35


def test_aggregate_median_resists_outliers():
    assert aggregate([0.05] * 9 + [0.99], 10).verdict == "Real-looking"
    assert aggregate([0.95] * 9 + [0.01], 10).verdict == "AI-manipulated"


def test_aggregate_no_faces_and_too_few_frames():
    assert aggregate([], 0).verdict == NO_FACES
    assert aggregate([0.99, 0.99], 2).verdict == INSUFFICIENT


# ------------------------------------------------------------- full analysis (fake model)
def test_analyze_video_end_to_end(tmp_path):
    data = write_video(tmp_path / "a.mp4", n_frames=40, fps=10)           # 4 s -> 4 sampled frames at 1 s
    a = analyze_video("a.mp4", data, FakeDetector(2), {"Primary": FakeClassifier("m/p", 0.9)})
    assert a.frames_requested == 4 and a.frames_analysed == 4 and a.frames_missing == 0
    assert a.faces_detected == 8 and a.summaries["Primary"].verdict == "AI-manipulated"
    assert a.frames[0].faces[0].face_id == 1 and a.frames[0].faces[1].face_id == 2
    t = frames_table(a)
    assert len(t) == 8 and "Primary fake score" in t.columns


def test_two_models_each_get_a_summary(tmp_path):
    data = write_video(tmp_path / "a.mp4", n_frames=40, fps=10)
    a = analyze_video("a.mp4", data, FakeDetector(1),
                      {"Primary": FakeClassifier("m/p", 0.05), "Secondary": FakeClassifier("m/s", 0.99)})
    assert a.summaries["Primary"].verdict == "Real-looking" and a.summaries["Secondary"].verdict == "AI-manipulated"


def test_video_without_faces_is_handled(tmp_path):
    data = write_video(tmp_path / "a.mp4", n_frames=40, fps=10)
    a = analyze_video("a.mp4", data, FakeDetector(0), {"Primary": FakeClassifier("m/p", 0.9)})
    assert a.faces_detected == 0 and a.summaries["Primary"].verdict == NO_FACES
    assert (frames_table(a)["status"] == "no face detected").all()
    assert "No faces detected" in video_to_markdown(a)


def test_progress_callback_and_frame_cap(tmp_path):
    data = write_video(tmp_path / "a.mp4", n_frames=100, fps=10)           # 10 s
    calls = []
    a = analyze_video("a.mp4", data, FakeDetector(1), {"Primary": FakeClassifier("m/p", 0.5)},
                      every_n_seconds=0.1, max_frames=6, progress=lambda d, t: calls.append((d, t)))
    assert a.frames_analysed == 6 and calls[-1] == (6, 6)


@pytest.mark.parametrize("name,data", [("a.txt", b"hello"), ("a.mp4", b""), ("a.mp4", b"not a video" * 50)])
def test_invalid_video_uploads_raise_friendly_error(name, data):
    with pytest.raises(AnalysisError):
        analyze_video(name, data, FakeDetector(1), {"Primary": FakeClassifier("m/p", 0.5)})


def test_too_long_video_rejected(tmp_path):
    data = write_video(tmp_path / "a.mp4", n_frames=400, fps=10)          # 40 s > 30 s limit
    with pytest.raises(AnalysisError, match="limit"):
        analyze_video("a.mp4", data, FakeDetector(1), {"Primary": FakeClassifier("m/p", 0.5)})


def test_temp_files_do_not_pile_up(tmp_path):
    import tempfile
    before = {f for f in os.listdir(tempfile.gettempdir()) if f.startswith("dg_")}
    data = write_video(tmp_path / "a.mp4", n_frames=20, fps=10)
    analyze_video("a.mp4", data, FakeDetector(1), {"Primary": FakeClassifier("m/p", 0.5)})
    with pytest.raises(AnalysisError):
        analyze_video("a.mp4", b"junk" * 100, FakeDetector(1), {"Primary": FakeClassifier("m/p", 0.5)})
    assert {f for f in os.listdir(tempfile.gettempdir()) if f.startswith("dg_")} == before


def test_video_reports(tmp_path):
    data = write_video(tmp_path / "a.mp4", n_frames=40, fps=10)
    a = analyze_video("a.mp4", data, FakeDetector(1), {"Primary": FakeClassifier("m/p", 0.9)})
    md, js = video_to_markdown(a), video_to_json(a)
    assert DISCLAIMER in md and DISCLAIMER in js and "not independent evidence" in md
    d = json.loads(js)
    assert d["sampling"]["frames_analysed"] == 4 and d["overall"]["Primary"]["verdict"] == "AI-manipulated"
    assert "/tmp" not in js and "/home" not in js


# ------------------------------------------------------------- real face detector on a real photo
def test_real_detector_on_video_made_from_a_photo(tmp_path):
    photo = ROOT / "sample_data" / "single_a.jpg"
    if not photo.exists():
        pytest.skip("MISSING ASSET: sample_data/single_a.jpg (local test photos are not in the repo)")
    from preprocessing.face_detector import build_face_detector
    img = cv2.resize(cv2.imread(str(photo)), (320, 400))
    data = write_video(tmp_path / "face.mp4", n_frames=40, fps=10, size=(320, 400), frame_fn=lambda i: img)
    a = analyze_video("face.mp4", data, build_face_detector("auto"), {"Primary": FakeClassifier("m/p", 0.2)})
    assert a.faces_detected >= 3 and a.summaries["Primary"].verdict == "Real-looking"
