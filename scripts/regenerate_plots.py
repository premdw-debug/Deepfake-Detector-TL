"""Redraw confusion_matrix.png and roc_curve.png for every results folder from the SAVED predictions.csv and
metrics.json. No model is run and predictions.csv / metrics.json are not touched.
    python scripts/regenerate_plots.py            # results/ and results_tuned/
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd  # noqa: E402

from analysis.evaluation import save_results  # noqa: E402


def main(roots=("results", "results_tuned")) -> int:
    n = 0
    for root in roots:
        for mj in sorted(Path(root).glob("*/metrics.json")):
            d = mj.parent
            save_results(d, pd.read_csv(d / "predictions.csv"), json.loads(mj.read_text()), write_data=False)
            print("redrawn:", d)
            n += 1
    print(f"{n} folder(s) done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(tuple(sys.argv[1:]) or ("results", "results_tuned")))
