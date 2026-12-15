"""Run a classifier over a labelled manifest and return one row per image.

Manifest CSV columns: path, label (real|fake), and optionally group, split (val|test).
`group` = the source of the image (a video, a person). Frames from one video MUST share a group so that
they cannot end up in both validation and test (that would leak and inflate the scores).
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd
from PIL import Image

from preprocessing.face_detector import FaceDetector, detect_faces
from preprocessing.image_processor import load_rgb

LABELS = {"real": 0, "fake": 1}


def load_manifest(csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    missing = {"path", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"Manifest is missing column(s): {sorted(missing)}")
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    unknown = sorted(set(df["label"]) - set(LABELS))
    if unknown:
        raise ValueError(f"Labels must be 'real' or 'fake', found: {unknown}")
    if "group" not in df:
        df["group"] = df["path"]            # each image is its own group (only valid if images are independent)
    if "split" not in df:
        df["split"] = "test"
    df["y"] = df["label"].map(LABELS)
    return df


def run_evaluation(manifest: pd.DataFrame, root: str | Path, classifier, detector: FaceDetector | None,
                   progress: Callable[[int, int], None] | None = None) -> pd.DataFrame:
    """detector=None means the images are already face crops and go to the model as they are.

    With a detector, the LARGEST face is classified. Images with no face are kept in the output with
    status 'no_face' (and are excluded from the metrics, but counted and reported).
    """
    root = Path(root)
    rows = []
    for i, r in enumerate(manifest.itertuples(index=False), start=1):
        out = {"path": r.path, "label": r.label, "y": r.y, "group": r.group, "split": r.split,
               "status": "ok", "n_faces": None, "p_fake": None}
        try:
            rgb = load_rgb((root / r.path).read_bytes())
            if detector is None:
                crop = Image.fromarray(rgb)
                out["n_faces"] = 1
            else:
                faces = detect_faces(rgb, detector)
                out["n_faces"] = len(faces)
                if not faces:
                    out["status"] = "no_face"
                    crop = None
                else:
                    big = max(faces, key=lambda f: f.box.width * f.box.height)
                    crop = Image.fromarray(big.crop)
            if crop is not None:
                out["p_fake"] = float(classifier.predict([crop])[0].p_fake)
        except Exception as exc:                      # unreadable file: record and continue
            out["status"] = f"error:{type(exc).__name__}"
        rows.append(out)
        if progress:
            progress(i, len(manifest))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- turning predictions into saved results
def build_results(preds: pd.DataFrame, *, tune_threshold: bool, dataset: dict, model: dict) -> dict:
    """Metrics on the TEST split only. If tune_threshold, the threshold is picked on the VAL split first.

    Images with no detected face or a read error are excluded from the metrics but counted.
    """
    from analysis.metrics import band_coverage, check_no_leakage, compute_metrics, youden_threshold
    from datetime import datetime, timezone

    check_no_leakage(preds)
    ok = preds[preds["status"] == "ok"]
    test, val = ok[ok["split"] == "test"], ok[ok["split"] == "val"]
    if test.empty:
        raise ValueError("No usable images in the test split.")
    threshold, mode = 0.5, "fixed 0.5 (no tuning)"
    if tune_threshold:
        if val.empty:
            raise ValueError("--tune-threshold needs rows with split=val.")
        threshold, mode = youden_threshold(val["y"], val["p_fake"]), "tuned on the val split (Youden J), applied to test"
    skipped = preds[(preds["status"] != "ok") & (preds["split"] == "test")]
    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "dataset": dataset, "model": model, "threshold_mode": mode,
        "test_metrics": compute_metrics(test["y"], test["p_fake"], threshold),
        "provisional_bands": band_coverage(test["y"], test["p_fake"]),
        "n_val_used_for_threshold": int(len(val)) if tune_threshold else 0,
        "test_images_total": int((preds["split"] == "test").sum()),
        "test_images_skipped": int(len(skipped)),
        "skipped_reasons": skipped["status"].value_counts().to_dict(),
        "groups_in_test": int(test["group"].nunique()),
        "caveats": ["Scores are uncalibrated softmax outputs; calibration was not evaluated.",
                    "Results apply to this dataset only; other generators, compression and faces may behave differently.",
                    "Images where no face was found are excluded, which can flatter the metrics."],
    }


def save_results(out_dir: str | Path, preds: pd.DataFrame, results: dict, write_data: bool = True) -> None:
    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if write_data:                                   # False when only redrawing the pictures from saved files
        preds.to_csv(out / "predictions.csv", index=False)
        (out / "metrics.json").write_text(json.dumps(results, indent=2))

    cm = results["test_metrics"]["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(4, 3.6))
    grid = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    top = max(map(max, grid)) or 1
    ax.imshow(grid, cmap="Blues", vmin=0, vmax=top)      # fixed 0..max scale so text colour always matches the cell
    for i in range(2):
        for j in range(2):
            ax.text(j, i, grid[i][j], ha="center", va="center", fontsize=14,
                    color="white" if grid[i][j] > top / 2 else "black")
    ax.set_xticks([0, 1], ["pred real", "pred fake"])
    ax.set_yticks([0, 1], ["true real", "true fake"])
    ax.set_title(f"Confusion matrix (threshold {results['test_metrics']['threshold']:.2f})")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    test = preds[(preds["status"] == "ok") & (preds["split"] == "test")]
    if test["y"].nunique() == 2:
        fpr, tpr, _ = roc_curve(test["y"], test["p_fake"])
        fig, ax = plt.subplots(figsize=(4, 3.6))
        ax.plot(fpr, tpr, label=f"AUC = {results['test_metrics']['roc_auc']:.3f}")
        ax.plot([0, 1], [0, 1], "--", color="grey")
        ax.set_xlabel("false positive rate")
        ax.set_ylabel("true positive rate")
        ax.set_title("ROC curve")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(out / "roc_curve.png", dpi=150)
        plt.close(fig)
