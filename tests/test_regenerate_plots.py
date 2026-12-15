import hashlib
import subprocess
import sys

import cv2

from analysis.evaluation import build_results, run_evaluation, save_results
from tests.conftest import ROOT
from tests.test_evaluation import OneFace, ScoreByBrightness, make_dataset


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_regenerate_redraws_pictures_without_touching_data(tmp_path):
    man = make_dataset(tmp_path)
    preds = run_evaluation(man, tmp_path, ScoreByBrightness(), OneFace())
    res = build_results(preds, tune_threshold=False, dataset={"name": "toy"}, model={"label": "m"})
    out = tmp_path / "results" / "toy_m"
    save_results(out, preds, res)
    (out / "confusion_matrix.png").unlink()
    before = (digest(out / "predictions.csv"), digest(out / "metrics.json"))
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "regenerate_plots.py"), str(tmp_path / "results")],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert (digest(out / "predictions.csv"), digest(out / "metrics.json")) == before
    assert cv2.imread(str(out / "confusion_matrix.png")) is not None and (out / "roc_curve.png").exists()
