import json
import subprocess
import sys

from tests.conftest import ROOT


def fake_result(tmp, name, ds, acc):
    d = tmp / "results" / name
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(json.dumps({
        "generated_utc": "2026-12-15 09:00:00 UTC", "dataset": {"name": ds},
        "model": {"label": name.split("_")[1]},
        "test_metrics": {"n": 10, "n_real": 5, "n_fake": 5, "threshold": 0.5, "accuracy": acc, "precision": None,
                         "recall": 0.5, "f1": None, "roc_auc": 0.7, "confusion_matrix": {"tn": 3, "fp": 2, "fn": 1, "tp": 4}}}))


def test_docs_are_generated_from_json_and_rerun_is_idempotent(tmp_path):
    fake_result(tmp_path, "toy_primary", "ToyData", 0.731)
    (tmp_path / "README.md").write_text("# T\n| Benchmark evaluation | Not done |\n\n## Run the app\nx\n")
    (tmp_path / "evaluation.md").write_text("# Eval\n\n## Rules\nr\n\n## Status\nNo benchmark yet.\n")
    cmd = [sys.executable, str(ROOT / "scripts" / "update_docs_from_results.py"), "--results", str(tmp_path / "results"),
           "--readme", str(tmp_path / "README.md"), "--docs", str(tmp_path / "evaluation.md")]
    assert subprocess.run(cmd, capture_output=True, text=True).returncode == 0
    r, e = (tmp_path / "README.md").read_text(), (tmp_path / "evaluation.md").read_text()
    assert "73.1%" in r and "ToyData" in r and r.index("## Evaluation results") < r.index("## Run the app")
    assert "Done on two small datasets" in r and "No benchmark yet" not in e and "73.1%" in e
    subprocess.run(cmd, capture_output=True, text=True)
    assert (tmp_path / "README.md").read_text() == r and (tmp_path / "evaluation.md").read_text() == e
