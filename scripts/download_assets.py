"""Download the small face-detector files into assets/models/.   Run once:  python scripts/download_assets.py

1. Haar cascade XML (OpenCV, Apache-2.0) from GitHub.
2. BlazeFace for MediaPipe. First choice: the official Tasks bundle from Google's storage bucket.
   Fallback (if the bucket is unreachable): extract the older 'face_detection_short_range.tflite' from the official
   mediapipe 0.10.18 wheel on PyPI and check its SHA-256. That file loads in the current Tasks API (verified).
"""
import hashlib
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

MODELS = Path(__file__).resolve().parent.parent / "assets" / "models"
HAAR_URL = "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/haarcascade_frontalface_default.xml"
BLAZE_URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/"
             "float16/latest/blaze_face_short_range.tflite")
LEGACY_WHEEL_MEMBER = "mediapipe/modules/face_detection/face_detection_short_range.tflite"
LEGACY_SHA256 = "bbff11cebd1eb27a1e004cae0b0e63ec8c551cbf34a4451148b4908b8db3eca8"  # from mediapipe==0.10.18 wheel


def have(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 1000


def fetch(url: str, dest: Path) -> bool:
    try:
        urllib.request.urlretrieve(url, dest)
        print(f"downloaded: {dest.name} ({dest.stat().st_size} bytes)")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"could not download {dest.name}: {exc}")
        dest.unlink(missing_ok=True)
        return False


def legacy_from_wheel(dest: Path) -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [sys.executable, "-m", "pip", "download", "mediapipe==0.10.18", "--no-deps", "--only-binary=:all:",
               "--python-version", "3.12", "--implementation", "cp", "--platform", "manylinux2014_x86_64",
               "-d", tmp, "-q"]
        if subprocess.run(cmd).returncode != 0:
            return False
        wheel = next(Path(tmp).glob("mediapipe-0.10.18*.whl"))
        with zipfile.ZipFile(wheel) as z:
            data = z.read(LEGACY_WHEEL_MEMBER)
    if hashlib.sha256(data).hexdigest() != LEGACY_SHA256:
        print("SHA-256 mismatch for the extracted BlazeFace file; not saving it.")
        return False
    dest.write_bytes(data)
    print(f"extracted from wheel: {dest.name} ({len(data)} bytes, SHA-256 verified)")
    return True


MODELS.mkdir(parents=True, exist_ok=True)
ok = True

haar = MODELS / "haarcascade_frontalface_default.xml"
if have(haar):
    print(f"already present: {haar.name}")
else:
    ok &= fetch(HAAR_URL, haar)

official, legacy = MODELS / "blaze_face_short_range.tflite", MODELS / "face_detection_short_range_legacy.tflite"
if have(official) or have(legacy):
    print("already present: a BlazeFace model")
elif not fetch(BLAZE_URL, official):
    print("trying fallback: official mediapipe 0.10.18 wheel on PyPI ...")
    ok &= legacy_from_wheel(legacy)

print("\nAssets ready." if ok else "\nSome assets are missing; face detection will use the OpenCV fallback.")
sys.exit(0 if ok else 1)
