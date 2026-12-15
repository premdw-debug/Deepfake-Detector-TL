"""Run on YOUR machine. Checks the pinned Hub revisions against the configs I inspected, then (optionally) runs the models.

    python scripts/verify_model.py             # configs only (tiny download) -> PASS/FAIL per check
    python scripts/verify_model.py --weights   # also downloads ~343 MB per model and runs REAL inference

Real-weights output is a "does it run, are labels sane" check. A handful of photos says nothing about accuracy.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.settings import SETTINGS  # noqa: E402
from models.classifier import resolve_label_indices  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--weights", action="store_true")
args = ap.parse_args()

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    sys.exit("huggingface_hub is not installed. Run: pip install -r requirements.txt")

FIX = ROOT / "tests" / "fixtures"
expected_pre = json.loads((FIX / "preprocessor_config.json").read_text())
MODELS = [(SETTINGS.primary_model_id, SETTINGS.primary_revision, "primary_config.json"),
          (SETTINGS.secondary_model_id, SETTINGS.secondary_revision, "secondary_config.json")]
failures = 0


def check(label: str, ok: bool) -> None:
    global failures
    failures += (not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")


for model_id, rev, fixture in MODELS:
    print(f"\n== {model_id} @ {rev[:8]}")
    try:
        cfg = json.load(open(hf_hub_download(model_id, "config.json", revision=rev)))
        pre = json.load(open(hf_hub_download(model_id, "preprocessor_config.json", revision=rev)))
    except Exception as exc:  # noqa: BLE001
        sys.exit(f"Could not reach the Hugging Face Hub ({type(exc).__name__}). Check your internet connection / VPN, then retry.")
    expected_cfg = json.loads((FIX / fixture).read_text())
    real_i, fake_i = resolve_label_indices(cfg["id2label"])
    print(f"  id2label={cfg['id2label']} -> real index {real_i}, fake index {fake_i}")
    check("architecture is ViTForImageClassification", cfg["architectures"] == ["ViTForImageClassification"])
    check("id2label matches the config I inspected", cfg["id2label"] == expected_cfg["id2label"])
    check("image_size is 224", cfg["image_size"] == 224 and pre["size"] == {"height": 224, "width": 224})
    check("preprocessing: mean/std 0.5, rescale 1/255, bilinear (resample=2)",
          pre["image_mean"] == [0.5] * 3 and pre["image_std"] == [0.5] * 3
          and pre["rescale_factor"] == expected_pre["rescale_factor"] and pre["resample"] == 2)

if args.weights:
    from PIL import Image

    from analysis.scoring import interpret_score
    from models.model_loader import load_primary, load_secondary
    from preprocessing.face_detector import build_face_detector, detect_faces
    from preprocessing.image_processor import load_rgb

    detector = build_face_detector("auto")
    samples = [p for p in sorted((ROOT / "sample_data").glob("single_*")) if p.suffix.lower() in {".jpg", ".png"}][:4]
    for loader in (load_primary, load_secondary):
        clf = loader()
        print(f"\n== REAL WEIGHTS: {clf.model_id} on {clf.device} | processor {type(clf.processor).__name__}")
        gray = clf.predict([Image.new("RGB", (256, 256), (128, 128, 128))])[0]
        print(f"  gray square      p_fake={gray.p_fake:.3f} (shape/runs check only)")
        for path in samples:
            faces = detect_faces(load_rgb(path.read_bytes()), detector)
            if faces:
                pr = clf.predict([Image.fromarray(faces[0].crop)])[0]
                print(f"  {path.name:20s} p_fake={pr.p_fake:.3f} top={pr.top_label:9s} -> {interpret_score(pr.p_fake)}")
    print("\nNOTE: these photos are genuine, so they are NOT evidence of accuracy either way.")

print("\nAll checks passed." if not failures else f"\n{failures} check(s) FAILED. Paste this output to me.")
sys.exit(1 if failures else 0)
