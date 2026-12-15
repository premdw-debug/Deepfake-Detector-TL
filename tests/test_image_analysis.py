"""Image pipeline tests with a fake detector/classifier (no weights needed)."""
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from analysis.image_analysis import AnalysisError, analyze_image
from analysis.report import DISCLAIMER, to_dict, to_json, to_markdown
from models.classifier import Prediction
from preprocessing.face_detector import FaceBox


class FakeDetector:
    name = "fake-detector"

    def __init__(self, boxes):
        self.boxes = boxes

    def detect(self, rgb):
        return self.boxes


class FakeClassifier:
    revision = "abcdef1234"
    device = SimpleNamespace(type="cpu")

    def __init__(self, model_id, p_fake):
        self.model_id, self.p_fake = model_id, p_fake
        self.calls = 0

    def predict(self, images, batch_size=8):
        self.calls += 1
        return [Prediction(self.p_fake, 1 - self.p_fake, "Fake") for _ in images]


def png_bytes(w=300, h=200):
    buf = io.BytesIO()
    Image.fromarray(np.full((h, w, 3), 120, np.uint8)).save(buf, "PNG")
    return buf.getvalue()


BOX = FaceBox(40, 40, 140, 140, 0.9, "fake")


def test_single_face_single_model():
    a = analyze_image("a.png", png_bytes(), FakeDetector([BOX]), {"Primary": FakeClassifier("m/p", 0.9)})
    assert len(a.faces) == 1 and a.faces[0].scores["Primary"].verdict == "AI-manipulated"
    assert a.models[0].model_id == "m/p" and (a.width, a.height) == (300, 200)


def test_two_faces_get_separate_scores():
    boxes = [BOX, FaceBox(160, 40, 260, 140, 0.9, "fake")]
    a = analyze_image("a.png", png_bytes(), FakeDetector(boxes), {"Primary": FakeClassifier("m/p", 0.1)})
    assert [f.face.face_id for f in a.faces] == [1, 2]
    assert all(f.scores["Primary"].verdict == "Real-looking" for f in a.faces)


def test_no_face_skips_classifier():
    clf = FakeClassifier("m/p", 0.9)
    a = analyze_image("a.png", png_bytes(), FakeDetector([]), {"Primary": clf})
    assert a.faces == [] and clf.calls == 0
    assert "No face was detected" in to_markdown(a)


def test_models_disagree_flag_and_uncertain_band():
    a = analyze_image("a.png", png_bytes(), FakeDetector([BOX]),
                      {"Primary": FakeClassifier("m/p", 0.05), "Secondary": FakeClassifier("m/s", 0.99)})
    assert a.faces[0].models_disagree
    b = analyze_image("a.png", png_bytes(), FakeDetector([BOX]), {"Primary": FakeClassifier("m/p", 0.5)})
    assert b.faces[0].scores["Primary"].verdict == "Inconclusive"


@pytest.mark.parametrize("name,data", [("a.txt", b"hello"), ("a.png", b""), ("a.png", b"not an image")])
def test_invalid_uploads_raise_friendly_error(name, data):
    with pytest.raises(AnalysisError):
        analyze_image(name, data, FakeDetector([BOX]), {"Primary": FakeClassifier("m/p", 0.5)})


def test_no_classifier_selected_raises():
    with pytest.raises(AnalysisError):
        analyze_image("a.png", png_bytes(), FakeDetector([BOX]), {})


def test_reports_contain_disclaimer_no_pixels_no_paths():
    a = analyze_image("a.png", png_bytes(), FakeDetector([BOX]), {"Primary": FakeClassifier("m/p", 0.9)})
    md, js = to_markdown(a), to_json(a)
    assert DISCLAIMER in md and DISCLAIMER in js
    d = json.loads(js)
    assert d["faces"][0]["scores"]["Primary"]["verdict"] == "AI-manipulated"
    assert d["bands"]["status"].startswith("provisional")
    assert "/home" not in js and "/mnt" not in js           # no local filesystem paths leak
    x1, y1, x2, y2 = d["faces"][0]["box_xyxy"]
    assert 0 <= x1 < x2 <= 300 and 0 <= y1 < y2 <= 200       # padded box stays inside the image
    assert to_dict(a)["faces"][0]["face_id"] == 1
