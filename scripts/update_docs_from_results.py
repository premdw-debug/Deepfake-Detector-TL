"""Write the evaluation results table into README.md and docs/evaluation.md straight from results/*/metrics.json.

Numbers are never typed by hand: re-run this after any new evaluation.  python scripts/update_docs_from_results.py
"""
import argparse
import json
import re
import sys
from pathlib import Path

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"

INTERPRETATION = """\
**What these numbers do and do not show** (as of the run date above)

- The primary model separates StyleGAN2 portraits from Unsplash faces moderately well, but is close to chance on
  InsightFace face-swaps. The secondary model is at or below chance on both sets.
- A ROC-AUC below 0.5 means the model scored the real photos as *more* fake than the fakes on that dataset. Labels are
  mapped by name from each model's config (and unit-tested), and flipping them would not rescue the second dataset,
  so this looks like poor generalisation (the secondary model's card itself warns about concept drift), not a mapping bug.
- Tuning the threshold on a validation split did not rescue either model (see `results_tuned/` if present).
- Each dataset contains ONE generator family, so these numbers do not describe deepfake detection in general.
- hardfakevsrealfaces: real faces are tight OpenCV crops while fakes are full portraits, so a model may partly use
  framing rather than manipulation traces. Sowaiba01/Deepfake: the source of its real photos is not stated and looks
  like FFHQ; the primary model's training data is not named, so overlap cannot be excluded.
- Test sets have roughly 1,300-1,400 images, so accuracy is uncertain by about 2-3 percentage points.
- Conclusion: pretrained Hub detectors should not be trusted outside the data they were trained on. In this app a
  score is weak evidence, never proof."""


def pct(v):
    return "n/a" if v is None else f"{v:.1%}"


def build_block(results_dir: Path) -> str:
    rows = []
    for f in sorted(results_dir.glob("*/metrics.json")):
        r = json.loads(f.read_text())
        m, d, mod = r["test_metrics"], r["dataset"], r["model"]
        cm = m["confusion_matrix"]
        auc = "n/a" if m["roc_auc"] is None else f"{m['roc_auc']:.3f}"
        rows.append(f"| {d['name']} | {mod['label']} | {m['n']} ({m['n_real']}R/{m['n_fake']}F) | {m['threshold']:.2f} | "
                    f"{pct(m['accuracy'])} | {pct(m['precision'])} | {pct(m['recall'])} | {pct(m['f1'])} | {auc} | "
                    f"{cm['tn']}/{cm['fp']}/{cm['fn']}/{cm['tp']} | {r['generated_utc'][:10]} |")
    if not rows:
        return "No evaluation results found in `results/` yet."
    head = ("| Dataset | Model | Test images | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | TN/FP/FN/TP | Run date |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|")
    return "\n".join([head, *rows]) + "\n\nPositive class = fake. Fixed threshold 0.5, no tuning. Scores are uncalibrated.\n\n" + INTERPRETATION


def put_block(text: str, block: str, fallback_heading: str, before: str | None) -> str:
    wrapped = f"{START}\n{block}\n{END}"
    if START in text and END in text:
        return re.sub(re.escape(START) + r".*?" + re.escape(END), lambda _: wrapped, text, flags=re.S)
    section = f"{fallback_heading}\n{wrapped}\n\n"
    if before and before in text:
        return text.replace(before, section + before, 1)
    return text.rstrip() + "\n\n" + section


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--readme", default="README.md")
    ap.add_argument("--docs", default="docs/evaluation.md")
    a = ap.parse_args()
    block = build_block(Path(a.results))

    readme = Path(a.readme).read_text()
    readme = put_block(readme, block, "## Evaluation results", "## Run the app")
    readme = re.sub(r"\| Benchmark evaluation[^\n]*\n",
                    "| Benchmark evaluation (accuracy, precision, recall, F1, confusion matrix) | Done on two small datasets; see Evaluation results below (weak generalisation found) |\n",
                    readme, count=1)
    Path(a.readme).write_text(readme)

    docs = Path(a.docs).read_text()
    docs = re.sub(r"\n## Status\n.*?(?=\n## |\Z)", "", docs, flags=re.S)       # drop the old "no benchmark yet" status
    Path(a.docs).write_text(put_block(docs, block, "## Results", None))
    print(f"Updated {a.readme} and {a.docs} from {a.results}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
