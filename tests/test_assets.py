import io

import pytest

import utils.assets as assets


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture()
def empty_models_dir(tmp_path, monkeypatch):
    target = tmp_path / "blaze_face_short_range.tflite"
    monkeypatch.setattr(assets, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(assets, "BLAZEFACE_FILE", target)
    monkeypatch.setattr(assets, "find_blazeface_model", lambda: target if target.exists() else None)
    return target


def test_existing_file_means_no_network_call(empty_models_dir, monkeypatch):
    empty_models_dir.write_bytes(b"x" * 200_000)
    monkeypatch.setattr(assets.urllib.request, "urlopen", lambda *a, **k: pytest.fail("must not download"))
    assert assets.ensure_blazeface() is True


def test_downloads_when_missing(empty_models_dir, monkeypatch):
    monkeypatch.setattr(assets.urllib.request, "urlopen", lambda *a, **k: FakeResponse(b"y" * 200_000))
    assert assets.ensure_blazeface() is True and empty_models_dir.stat().st_size == 200_000
    assert not list(empty_models_dir.parent.glob("*.part"))


def test_failure_returns_false_and_never_raises(empty_models_dir, monkeypatch):
    def boom(*a, **k):
        raise OSError("offline")
    monkeypatch.setattr(assets.urllib.request, "urlopen", boom)
    assert assets.ensure_blazeface() is False and not empty_models_dir.exists()


def test_tiny_download_is_rejected(empty_models_dir, monkeypatch):
    monkeypatch.setattr(assets.urllib.request, "urlopen", lambda *a, **k: FakeResponse(b"<html>error</html>"))
    assert assets.ensure_blazeface() is False and not empty_models_dir.exists()


def test_failure_reason_is_recorded(empty_models_dir, monkeypatch):
    def boom(*a, **k):
        raise OSError("network blocked")
    monkeypatch.setattr(assets.urllib.request, "urlopen", boom)
    assets.ensure_blazeface()
    assert "network blocked" in assets.LAST_ERROR
    monkeypatch.setattr(assets.urllib.request, "urlopen", lambda *a, **k: FakeResponse(b"y" * 200_000))
    assert assets.ensure_blazeface() is True and assets.LAST_ERROR is None


def test_fallback_detector_carries_the_reason(monkeypatch):
    import preprocessing.face_detector as fd

    class Broken:
        def __init__(self, *a, **k):
            raise RuntimeError("libGL missing")
    monkeypatch.setattr(fd, "MediaPipeFaceDetector", Broken)
    det = fd.build_face_detector("auto")
    assert det.name.startswith("opencv") and "libGL missing" in det.fallback_reason
    with pytest.raises(RuntimeError):
        fd.build_face_detector("mediapipe")
