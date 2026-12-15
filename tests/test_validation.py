import io

from PIL import Image

from utils.validators import validate_image, validate_video_file


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), "red").save(buf, format="PNG")
    return buf.getvalue()


def test_valid_image():
    assert validate_image("a.png", _png_bytes()).ok


def test_wrong_extension():
    assert not validate_image("a.exe", _png_bytes()).ok


def test_fake_image_content():
    assert not validate_image("a.png", b"not an image").ok


def test_empty_file():
    assert not validate_image("a.jpg", b"").ok


def test_video_extension_and_size():
    assert validate_video_file("clip.mp4", 1000).ok
    assert not validate_video_file("clip.txt", 1000).ok
    assert not validate_video_file("clip.mp4", 10**9).ok
