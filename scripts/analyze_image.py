"""End-to-end CLI: image -> face detection -> classifier -> printed result.

    python scripts/analyze_image.py path/to/photo.jpg [--model primary|secondary] [--detector auto|mediapipe|opencv]
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image  # noqa: E402

from analysis.scoring import interpret_score  # noqa: E402
from models.model_loader import load_primary, load_secondary  # noqa: E402
from preprocessing.face_detector import build_face_detector, detect_faces, draw_boxes  # noqa: E402
from preprocessing.image_processor import load_rgb  # noqa: E402
from utils.validators import validate_image  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("image")
p.add_argument("--model", choices=["primary", "secondary"], default="primary")
p.add_argument("--detector", choices=["auto", "mediapipe", "opencv"], default="auto")
p.add_argument("--save-annotated", default=None)
a = p.parse_args()

data = Path(a.image).read_bytes()
check = validate_image(Path(a.image).name, data)
if not check.ok:
    sys.exit(f"Invalid image: {check.message}")

rgb = load_rgb(data)
detector = build_face_detector(a.detector)
faces = detect_faces(rgb, detector)
print(f"Detector: {detector.name} | image {rgb.shape[1]}x{rgb.shape[0]} | faces found: {len(faces)}")
if not faces:
    sys.exit("No face detected. Try a clearer, front-facing photo.")

clf = (load_primary if a.model == "primary" else load_secondary)()
t0 = time.perf_counter()
preds = clf.predict([Image.fromarray(f.crop) for f in faces])
print(f"Classifier: {clf.model_id} on {clf.device} ({time.perf_counter() - t0:.2f}s)")
for f, pr in zip(faces, preds):
    print(f"  Face {f.face_id}: model score for fake = {pr.p_fake:.3f} (uncalibrated) -> {interpret_score(pr.p_fake)}")
print("Reminder: a model score is not proof of authenticity or manipulation.")
if a.save_annotated:
    Image.fromarray(draw_boxes(rgb, faces)).save(a.save_annotated)
