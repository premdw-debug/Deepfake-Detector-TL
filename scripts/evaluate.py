"""Evaluate a model on a labelled image set and save REAL metrics to results/<model>/.

Example:
  python scripts/evaluate.py --manifest data/manifest.csv --root data --model primary \\
      --dataset-name "FaceForensics++ c23 subset" --dataset-source "<url>" --dataset-license "<licence>"
Use --no-detect when the images are already cropped faces. Use --tune-threshold only with a val split.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config.settings  # noqa: E402,F401  (before torch)

from analysis.evaluation import build_results, load_manifest, run_evaluation, save_results  # noqa: E402
from analysis.metrics import check_no_leakage  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", required=True, help="folder the manifest paths are relative to")
    ap.add_argument("--model", choices=["primary", "secondary"], required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--run-name", default=None, help="results sub-folder name (default: the model name)")
    ap.add_argument("--no-detect", action="store_true", help="images are already face crops")
    ap.add_argument("--tune-threshold", action="store_true", help="pick threshold on split=val, evaluate on split=test")
    ap.add_argument("--dataset-name", required=True)
    ap.add_argument("--dataset-source", required=True)
    ap.add_argument("--dataset-license", required=True)
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    manifest = load_manifest(args.manifest)
    check_no_leakage(manifest)                      # fail early, before any slow inference
    from models.model_loader import load_primary, load_secondary
    clf = (load_primary if args.model == "primary" else load_secondary)()
    detector = None
    if not args.no_detect:
        from preprocessing.face_detector import build_face_detector
        detector = build_face_detector("auto")

    print(f"{len(manifest)} images | model {clf.model_id} on {clf.device} | detector {'none (crops)' if detector is None else detector.name}")
    preds = run_evaluation(manifest, args.root, clf, detector,
                           progress=lambda d, t: print(f"\r{d}/{t}", end="", flush=True) if d % 25 == 0 or d == t else None)
    print()
    results = build_results(
        preds, tune_threshold=args.tune_threshold,
        dataset={"name": args.dataset_name, "source": args.dataset_source, "license": args.dataset_license,
                 "notes": args.notes, "images_in_manifest": int(len(manifest))},
        model={"label": args.model, "model_id": clf.model_id, "revision": clf.revision, "device": str(clf.device),
               "face_detector": "none (pre-cropped)" if detector is None else detector.name})
    out = Path(args.out) / (args.run_name or args.model)
    save_results(out, preds, results)
    m = results["test_metrics"]
    fmt = lambda v: "n/a" if v is None else f"{v:.3f}"
    print(f"TEST n={m['n']} (real {m['n_real']}, fake {m['n_fake']}) threshold={m['threshold']:.3f} [{results['threshold_mode']}]")
    print(f"accuracy={fmt(m['accuracy'])} precision={fmt(m['precision'])} recall={fmt(m['recall'])} "
          f"f1={fmt(m['f1'])} roc_auc={fmt(m['roc_auc'])}")
    print(f"confusion matrix: {m['confusion_matrix']} | skipped test images: {results['test_images_skipped']}")
    print(f"Saved to {out}/ (metrics.json, predictions.csv, confusion_matrix.png, roc_curve.png)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
