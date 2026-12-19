"""Streamlit AppTest smoke tests: every page renders without an exception (no model weights needed)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def _page(fn_name: str) -> AppTest:
    script = f"import config.settings\nfrom ui import views\nviews.{fn_name}({{}})\n"
    return AppTest.from_string(script, default_timeout=60).run()


def test_full_app_default_page_renders():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("DEEPGUARD AI" in m.value for m in at.markdown)


@pytest.mark.parametrize("fn", ["render_image", "render_video", "render_performance", "render_about"])
def test_each_page_renders_with_disclaimer(fn):
    at = _page(fn)
    assert not at.exception, at.exception
    assert any("should not be treated as definitive proof" in m.value for m in at.markdown)


def test_performance_page_makes_no_metric_claims(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPGUARD_RESULTS_DIR", str(tmp_path / "empty"))
    at = _page("render_performance")
    assert any("No benchmark evaluation has been run" in w.value for w in at.warning)
    assert len(at.metric) == 0


def test_video_result_component_renders(tmp_path):
    """Run the real video pipeline with a fake classifier and render the result component."""
    script = f'''
import config.settings
import cv2, numpy as np
from types import SimpleNamespace
from analysis.video_analysis import analyze_video
from models.classifier import Prediction
from preprocessing.face_detector import FaceBox
from ui.components import render_video_result
w = cv2.VideoWriter(r"{tmp_path / 'v.mp4'}", cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
for i in range(40): w.write(np.full((120, 160, 3), i * 5, np.uint8))
w.release()
class D:
    name = "fake"
    def detect(self, rgb): return [FaceBox(10, 10, 80, 90, 0.9, "fake")]
class C:
    revision = "abc12345"; device = SimpleNamespace(type="cpu")
    def __init__(s, m, p): s.model_id, s.p = m, p
    def predict(s, imgs, batch_size=8): return [Prediction(s.p, 1 - s.p, "Fake") for _ in imgs]
a = analyze_video("v.mp4", open(r"{tmp_path / 'v.mp4'}", "rb").read(), D(), {{"Primary": C("m/p", 0.05), "Secondary": C("m/s", 0.99)}})
render_video_result(a)
'''
    at = AppTest.from_string(script, default_timeout=120).run()
    assert not at.exception, at.exception
    assert any("disagree" in w.value for w in at.warning)
    assert len(at.get("download_button")) == 3


def test_performance_page_shows_only_what_the_results_file_says(tmp_path, monkeypatch):
    import json
    d = tmp_path / "results" / "primary"
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(json.dumps({
        "generated_utc": "2026-01-01 00:00:00 UTC", "threshold_mode": "fixed 0.5 (no tuning)", "groups_in_test": 7,
        "dataset": {"name": "ToyData", "source": "local", "license": "CC0", "notes": "", "images_in_manifest": 8},
        "model": {"label": "primary", "model_id": "x/y", "revision": "abc", "device": "cpu", "face_detector": "none"},
        "test_metrics": {"n": 8, "n_real": 4, "n_fake": 4, "threshold": 0.5, "accuracy": 0.75, "precision": 0.8,
                         "recall": 0.5, "f1": 0.6153, "specificity": 0.9, "false_positive_rate": 0.1, "roc_auc": 0.82,
                         "confusion_matrix": {"tn": 4, "fp": 0, "fn": 2, "tp": 2}},
        "provisional_bands": {"low": 0.35, "high": 0.65, "share_inconclusive": 0.25, "accuracy_on_decided": 0.9, "n_decided": 6},
        "test_images_total": 9, "test_images_skipped": 1, "skipped_reasons": {"no_face": 1},
        "caveats": ["Scores are uncalibrated softmax outputs; calibration was not evaluated."]}))
    monkeypatch.setenv("DEEPGUARD_RESULTS_DIR", str(tmp_path / "results"))
    at = _page("render_performance")
    assert not at.exception, at.exception
    vals = {m.label: m.value for m in at.metric}
    assert vals["Accuracy"] == "75.0%" and vals["Recall"] == "50.0%" and vals["ROC-AUC"] == "0.820"
    assert not any("No benchmark evaluation has been run" in w.value for w in at.warning)


def test_low_memory_mode_hides_compare_and_shows_note(monkeypatch):
    monkeypatch.setenv("DEEPGUARD_LOW_MEMORY", "1")
    for fn in ("render_image", "render_video"):
        at = _page(fn)
        assert not at.exception, at.exception
        assert "Compare both" not in at.radio[0].options and at.radio[0].options == ["Primary", "Secondary"]
        assert any("one model at a time" in i.value for i in at.info)
    monkeypatch.setenv("DEEPGUARD_LOW_MEMORY", "0")
    assert "Compare both" in _page("render_image").radio[0].options


def test_low_memory_mode_evicts_previous_model_only_when_switching(monkeypatch):
    import types, sys
    from ui import views
    calls = []
    monkeypatch.setattr(views, "_evict_models", lambda: calls.append("evict"))
    fake = types.SimpleNamespace(load_primary=lambda: "P", load_secondary=lambda: "S")
    monkeypatch.setitem(sys.modules, "models.model_loader", fake)
    monkeypatch.setenv("DEEPGUARD_LOW_MEMORY", "1")
    monkeypatch.setitem(views._LAST_MODEL, "choice", None)
    assert views._load_models("Primary") == {"Primary": "P"}
    views._load_models("Primary")
    assert calls == []                                   # same model again: keep it
    assert views._load_models("Secondary") == {"Secondary": "S"}
    assert calls == ["evict"]                            # switched: drop the old one first
    monkeypatch.setenv("DEEPGUARD_LOW_MEMORY", "0")
    views._load_models("Primary")
    assert calls == ["evict"]                            # normal mode never evicts


def test_fallback_note_shows_reason(monkeypatch):
    script = '''
import config.settings
from types import SimpleNamespace
from ui import views
views._detector = lambda: SimpleNamespace(fallback_reason="FileNotFoundError: model missing")
views._detector_note()
'''
    at = AppTest.from_string(script, default_timeout=60).run()
    assert not at.exception, at.exception
    assert any("FileNotFoundError: model missing" in c.value for c in at.caption)
