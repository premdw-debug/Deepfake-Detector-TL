"""Face detection tests on REAL photos in sample_data/ (not mocks).

Expected counts were checked by eye on annotated outputs for the OpenCV Haar detector.
Tests skip (not fail) if a sample file is missing. MediaPipe tests need the .tflite file.
"""
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

import sys

from tests.conftest import require_module
from preprocessing.face_detector import (HAAR_FILE, FaceBox, MediaPipeFaceDetector, OpenCVHaarDetector, _merge_duplicates,
                                         build_face_detector, detect_faces, draw_boxes, find_blazeface_model)

SAMPLES = Path(__file__).resolve().parent.parent / "sample_data"


def _img(name: str) -> np.ndarray:
    p = SAMPLES / name
    if not p.exists():
        pytest.skip(f"MISSING ASSET: sample image {name} (sample_data/ is not in git; use the ZIP or add your own photos)")
    return np.array(Image.open(p).convert("RGB"))


@pytest.fixture(scope="module", params=["opencv-haar", "mediapipe"])
def haar(request):
    """Every behavioural test below runs on BOTH detectors. (Fixture keeps its old name 'haar' to limit churn.)
    A detector whose dependency or asset is missing is SKIPPED with a labelled reason, never reported as an error."""
    if request.param == "opencv-haar":
        if not HAAR_FILE.exists():
            pytest.skip("MISSING ASSET: Haar cascade XML (python scripts/download_assets.py)")
        yield OpenCVHaarDetector()
        return
    require_module("mediapipe", "the MediaPipe detector half of these tests")
    if find_blazeface_model() is None:
        pytest.skip("MISSING ASSET: BlazeFace model (python scripts/download_assets.py)")
    det = MediaPipeFaceDetector()
    yield det
    det.close()


@pytest.mark.parametrize("name", ["single_a.jpg", "single_b.jpg", "single_lena.jpg", "single_astronaut.png",
                                  "single_c.png", "single_d.png"])
def test_single_face_images(haar, name):
    faces = detect_faces(_img(name), haar)
    assert len(faces) == 1


@pytest.mark.parametrize("name", ["noface_coffee.png", "noface_noise.png", "noface_cat.png"])
def test_no_face_images_return_empty_list(haar, name):
    assert detect_faces(_img(name), haar) == []


def test_two_people_photo_finds_two_faces_left_to_right(haar):
    faces = detect_faces(_img("two_people.jpg"), haar)
    assert [f.face_id for f in faces] == [1, 2]
    assert faces[0].box.x1 < faces[1].box.x1


def test_multi_face_composite(haar):
    # Several different real faces placed side by side on one canvas (a synthetic composite)
    tiles = [cv2.resize(_img(n), (400, 400)) for n in ("single_lena.jpg", "single_astronaut.png", "single_c.png")]
    faces = detect_faces(np.hstack(tiles), haar)
    assert len(faces) == 3


@pytest.mark.parametrize("width", [160, 320, 640, 1280, 2400])
def test_different_resolutions_of_same_photo(haar, width):
    rgb = _img("single_lena.jpg")
    scaled = cv2.resize(rgb, (width, width), interpolation=cv2.INTER_AREA if width < 512 else cv2.INTER_CUBIC)
    faces = detect_faces(scaled, haar)
    assert len(faces) == 1
    b = faces[0].box
    assert 0 <= b.x1 < b.x2 <= width and 0 <= b.y1 < b.y2 <= width  # box stays inside the image


def test_crops_match_boxes_and_are_rgb_uint8(haar):
    rgb = _img("single_b.jpg")
    for f in detect_faces(rgb, haar):
        assert f.crop.shape == (f.box.height, f.box.width, 3) and f.crop.dtype == np.uint8


def test_padding_makes_crop_larger(haar):
    rgb = _img("single_lena.jpg")
    tight = detect_faces(rgb, haar, padding=0.0)[0].box
    padded = detect_faces(rgb, haar, padding=0.3)[0].box
    assert padded.width > tight.width and padded.height > tight.height


def test_low_quality_blurred_jpeg_does_not_crash(haar):
    rgb = cv2.GaussianBlur(cv2.resize(_img("single_lena.jpg"), (128, 128)), (7, 7), 0)
    ok, enc = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 10])
    degraded = cv2.imdecode(enc, cv2.IMREAD_COLOR)[:, :, ::-1].copy()
    assert isinstance(detect_faces(degraded, haar), list)  # we only require "no crash" here


def test_rejects_non_rgb_input(haar):
    with pytest.raises(ValueError):
        detect_faces(np.zeros((10, 10), dtype=np.uint8), haar)


def test_draw_boxes_returns_same_shape_copy(haar):
    rgb = _img("two_people.jpg")
    out = draw_boxes(rgb, detect_faces(rgb, haar))
    assert out.shape == rgb.shape and not np.array_equal(out, rgb)


# ---- Error-handling tests. These must NEVER be skipped: they check behaviour when things are missing,
# ---- and they pass whether or not mediapipe / the BlazeFace file are present on the machine.
def _no_blazeface_files(monkeypatch, tmp_path):
    import preprocessing.face_detector as fd
    monkeypatch.setattr(fd, "BLAZEFACE_FILE", tmp_path / "does_not_exist.tflite")
    monkeypatch.setattr(fd, "BLAZEFACE_LEGACY_FILE", tmp_path / "also_missing.tflite")


def _fake_blazeface_file(monkeypatch, tmp_path):
    """A dummy file so the 'asset exists' check passes; never actually loaded by these tests."""
    import preprocessing.face_detector as fd
    dummy = tmp_path / "dummy_blazeface.tflite"
    dummy.write_bytes(b"x" * 2000)
    monkeypatch.setattr(fd, "BLAZEFACE_FILE", dummy)
    return dummy


def test_auto_backend_falls_back_to_opencv_when_mediapipe_model_missing(monkeypatch, tmp_path):
    _no_blazeface_files(monkeypatch, tmp_path)
    assert build_face_detector("auto").name == "opencv-haar"


def test_explicit_mediapipe_without_model_raises_file_not_found(monkeypatch, tmp_path):
    _no_blazeface_files(monkeypatch, tmp_path)
    with pytest.raises(FileNotFoundError):
        build_face_detector("mediapipe")


def test_missing_asset_is_reported_even_if_mediapipe_package_is_missing(monkeypatch, tmp_path):
    """Asset is checked BEFORE importing mediapipe, so the error is FileNotFoundError, not ModuleNotFoundError."""
    _no_blazeface_files(monkeypatch, tmp_path)
    monkeypatch.setitem(sys.modules, "mediapipe", None)  # pretend the package is not installed
    with pytest.raises(FileNotFoundError):
        MediaPipeFaceDetector()


def test_mediapipe_package_missing_gives_clear_import_error(monkeypatch, tmp_path):
    dummy = _fake_blazeface_file(monkeypatch, tmp_path)
    monkeypatch.setitem(sys.modules, "mediapipe", None)
    with pytest.raises(ImportError, match="MediaPipe is not installed"):
        MediaPipeFaceDetector(dummy)


def test_auto_backend_falls_back_to_opencv_when_mediapipe_package_missing(monkeypatch, tmp_path):
    if not HAAR_FILE.exists():
        pytest.skip("MISSING ASSET: Haar cascade XML (python scripts/download_assets.py)")
    _fake_blazeface_file(monkeypatch, tmp_path)
    monkeypatch.setitem(sys.modules, "mediapipe", None)
    assert build_face_detector("auto").name == "opencv-haar"


def test_explicit_mediapipe_with_package_missing_raises_import_error(monkeypatch, tmp_path):
    _fake_blazeface_file(monkeypatch, tmp_path)
    monkeypatch.setitem(sys.modules, "mediapipe", None)
    with pytest.raises(ImportError):
        build_face_detector("mediapipe")


def test_merge_duplicates_keeps_most_confident_of_overlapping_boxes():
    a = FaceBox(10, 10, 110, 110, 0.9, "t")
    b = FaceBox(15, 12, 112, 108, 0.6, "t")      # almost the same face
    c = FaceBox(300, 10, 400, 110, 0.7, "t")     # a different face
    kept = _merge_duplicates([b, c, a])
    assert a in kept and c in kept and b not in kept


# --- Documented limitations: these tests pin down CURRENT behaviour so docs and code cannot drift apart.
def test_limitation_small_profile_face_messi(haar):
    """messi5.jpg: a ~54px face looking down. Haar finds it; BlazeFace short-range misses it (also at low confidence,
    where it only adds false boxes). If this test starts failing, a detector got better: update docs/methodology.md."""
    det = haar
    n = len(detect_faces(_img("messi5.jpg"), det))
    assert n == (0 if det.name.startswith("mediapipe") else 1)


def test_limitation_heavily_degraded_tiny_face(haar):
    """128px, blurred, JPEG quality 10: Haar still finds the face, MediaPipe does not."""
    det = haar
    rgb = cv2.GaussianBlur(cv2.resize(_img("single_lena.jpg"), (128, 128)), (7, 7), 0)
    ok, enc = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 10])
    degraded = cv2.imdecode(enc, cv2.IMREAD_COLOR)[:, :, ::-1].copy()
    assert len(detect_faces(degraded, det)) == (0 if det.name.startswith("mediapipe") else 1)
