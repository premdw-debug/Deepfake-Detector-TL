"""Evaluation tests: metrics checked against hand-computed numbers, leakage guard, end-to-end with a fake model."""
import json
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest

from analysis.evaluation import build_results, load_manifest, run_evaluation, save_results
from analysis.metrics import band_coverage, check_no_leakage, compute_metrics, youden_threshold
from models.classifier import Prediction
from preprocessing.face_detector import FaceBox
from tests.conftest import ROOT


def test_metrics_hand_computed():
    #           real real real real fake fake fake fake
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    p = [0.1, 0.2, 0.6, 0.4, 0.9, 0.8, 0.3, 0.7]
    m = compute_metrics(y, p, 0.5)
    assert m["confusion_matrix"] == {"tn": 3, "fp": 1, "fn": 1, "tp": 3}
    assert m["accuracy"] == 0.75 and m["precision"] == 0.75 and m["recall"] == 0.75 and m["f1"] == 0.75
    assert m["specificity"] == 0.75 and m["false_positive_rate"] == 0.25
    assert m["roc_auc"] == pytest.approx(0.875)        # 14 of 16 fake/real pairs ranked correctly


def test_metrics_edge_cases():
    assert compute_metrics([1, 1], [0.9, 0.8])["roc_auc"] is None           # one class only
    m = compute_metrics([0, 0], [0.1, 0.2])                                  # model never says fake
    assert m["precision"] is None and m["recall"] is None and m["f1"] is None and m["accuracy"] == 1.0
    with pytest.raises(ValueError):
        compute_metrics([], [])


def test_band_coverage_counts_inconclusive():
    b = band_coverage([0, 1, 0, 1], [0.1, 0.9, 0.5, 0.5])
    assert b["share_inconclusive"] == 0.5 and b["accuracy_on_decided"] == 1.0 and b["n_decided"] == 2


def test_youden_threshold_separates_clean_data():
    t = youden_threshold([0, 0, 1, 1], [0.2, 0.3, 0.7, 0.8])
    assert 0.3 < t <= 0.7
    with pytest.raises(ValueError):
        youden_threshold([1, 1], [0.5, 0.6])


def test_leakage_guard():
    ok = pd.DataFrame({"group": ["a", "a", "b"], "split": ["val", "val", "test"]})
    check_no_leakage(ok)
    bad = pd.DataFrame({"group": ["a", "a", "b"], "split": ["val", "test", "test"]})
    with pytest.raises(ValueError, match="leakage"):
        check_no_leakage(bad)


def test_manifest_validation(tmp_path):
    (tmp_path / "m.csv").write_text("path,label\na.jpg,REAL\nb.jpg, fake\n")
    df = load_manifest(tmp_path / "m.csv")
    assert list(df["y"]) == [0, 1] and list(df["split"]) == ["test", "test"]
    (tmp_path / "bad.csv").write_text("path,label\na.jpg,maybe\n")
    with pytest.raises(ValueError, match="real"):
        load_manifest(tmp_path / "bad.csv")
    (tmp_path / "bad2.csv").write_text("path\na.jpg\n")
    with pytest.raises(ValueError, match="label"):
        load_manifest(tmp_path / "bad2.csv")


class ScoreByBrightness:
    """Fake model: brighter image -> higher fake score. Lets us predict the exact outcome."""
    model_id, revision, device = "fake/model", "abc", SimpleNamespace(type="cpu")

    def predict(self, images, batch_size=8):
        return [Prediction(float(np.asarray(im).mean() / 255), 0.0, "Fake") for im in images]


class OneFace:
    name = "one-face"

    def detect(self, rgb):
        return [FaceBox(0, 0, rgb.shape[1], rgb.shape[0], 0.9, "fake")]


class NoFace:
    name = "no-face"

    def detect(self, rgb):
        return []


def make_dataset(tmp_path):
    rows = []
    for i, (label, level, split) in enumerate([("real", 30, "val"), ("fake", 220, "val"), ("real", 40, "test"),
                                               ("real", 60, "test"), ("fake", 200, "test"), ("fake", 240, "test")]):
        name = f"img{i}.png"
        cv2.imwrite(str(tmp_path / name), np.full((64, 64, 3), level, np.uint8))
        rows.append({"path": name, "label": label, "group": f"g{i}", "split": split})
    (tmp_path / "bad.png").write_bytes(b"not an image")
    rows.append({"path": "bad.png", "label": "real", "group": "gbad", "split": "test"})
    pd.DataFrame(rows).to_csv(tmp_path / "manifest.csv", index=False)
    return load_manifest(tmp_path / "manifest.csv")


def test_run_evaluation_and_results(tmp_path):
    man = make_dataset(tmp_path)
    preds = run_evaluation(man, tmp_path, ScoreByBrightness(), OneFace())
    assert (preds["status"] == "ok").sum() == 6 and preds.loc[preds["path"] == "bad.png", "status"].iloc[0].startswith("error")
    res = build_results(preds, tune_threshold=True, dataset={"name": "toy"}, model={"label": "m"})
    m = res["test_metrics"]
    assert m["n"] == 4 and m["accuracy"] == 1.0 and m["roc_auc"] == 1.0           # separable toy data
    assert res["test_images_skipped"] == 1 and "error:" in list(res["skipped_reasons"])[0]
    assert res["n_val_used_for_threshold"] == 2 and "val split" in res["threshold_mode"]
    save_results(tmp_path / "out", preds, res)
    for f in ("metrics.json", "predictions.csv", "confusion_matrix.png", "roc_curve.png"):
        assert (tmp_path / "out" / f).exists()
    assert json.loads((tmp_path / "out" / "metrics.json").read_text())["dataset"]["name"] == "toy"


def test_no_face_images_are_excluded_but_counted(tmp_path):
    man = make_dataset(tmp_path)
    preds = run_evaluation(man, tmp_path, ScoreByBrightness(), NoFace())
    assert (preds["status"] == "no_face").sum() == 6
    with pytest.raises(ValueError, match="No usable"):
        build_results(preds, tune_threshold=False, dataset={}, model={})


def test_no_detector_means_pre_cropped_images(tmp_path):
    man = make_dataset(tmp_path)
    preds = run_evaluation(man, tmp_path, ScoreByBrightness(), None)
    assert preds.loc[preds["path"] == "img0.png", "p_fake"].iloc[0] == pytest.approx(30 / 255)


def test_tune_requires_val_rows(tmp_path):
    man = make_dataset(tmp_path)
    preds = run_evaluation(man[man["split"] == "test"], tmp_path, ScoreByBrightness(), OneFace())
    with pytest.raises(ValueError, match="val"):
        build_results(preds, tune_threshold=True, dataset={}, model={})


def test_extract_frames_script_keeps_videos_in_one_split(tmp_path):
    for label in ("real", "fake"):
        (tmp_path / "videos" / label).mkdir(parents=True)
        for k in range(3):
            w = cv2.VideoWriter(str(tmp_path / "videos" / label / f"c{k}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
            for i in range(30):
                w.write(np.full((48, 64, 3), i * 8, np.uint8))
            w.release()
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "extract_frames.py"), "--videos", str(tmp_path / "videos"),
                        "--out", str(tmp_path / "data"), "--frames-per-video", "4", "--val-fraction", "0.34"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    df = pd.read_csv(tmp_path / "data" / "manifest.csv")
    assert len(df) == 24 and df["group"].nunique() == 6
    check_no_leakage(df)                                   # frames of one video never straddle splits
    assert set(df["split"]) == {"val", "test"}
