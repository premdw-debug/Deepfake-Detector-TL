"""Run MediaPipe and OpenCV Haar on every image in a folder and print a comparison table.

    python scripts/compare_detectors.py [folder] [--save-dir out/]
Counts are what each detector found; whether they are RIGHT must be judged by looking at the saved images.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from preprocessing.face_detector import (MediaPipeFaceDetector, OpenCVHaarDetector, detect_faces,  # noqa: E402
                                         draw_boxes)

ap = argparse.ArgumentParser()
ap.add_argument("folder", nargs="?", default="sample_data")
ap.add_argument("--save-dir", default=None)
a = ap.parse_args()

mp_det, haar = MediaPipeFaceDetector(), OpenCVHaarDetector()
print(f"MediaPipe model file: {mp_det.model_file}")
print(f"{'image':26s}{'size':>11s}{'mediapipe':>11s}{'haar':>6s}")
if a.save_dir:
    Path(a.save_dir).mkdir(parents=True, exist_ok=True)
for p in sorted(Path(a.folder).glob("*")):
    if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        continue
    rgb = np.array(Image.open(p).convert("RGB"))
    f_mp, f_haar = detect_faces(rgb, mp_det), detect_faces(rgb, haar)
    print(f"{p.name:26s}{rgb.shape[1]:>6d}x{rgb.shape[0]:<4d}{len(f_mp):>11d}{len(f_haar):>6d}")
    if a.save_dir:
        Image.fromarray(draw_boxes(rgb, f_mp)).save(Path(a.save_dir) / f"{p.stem}_mediapipe.jpg")
        Image.fromarray(draw_boxes(rgb, f_haar)).save(Path(a.save_dir) / f"{p.stem}_haar.jpg")
mp_det.close()
