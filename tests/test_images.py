"""The ``image`` parameter type and the shared decoder in :mod:`hitool.images`."""

import base64
import io

import numpy as np
import pytest

pytest.importorskip("PIL")
from PIL import Image

from hitool import images
from hitool.families.base import Family
from hitool.images import (
    EMBED_MAX_BYTES,
    ImageError,
    decode_image,
    downscale_png,
    embed_image,
    encode_png,
    is_png,
)
from hitool.result import ToolResult
from hitool.spec import ParamSpec, ToolSpec


def png_bytes(mode="RGB", size=(6, 4), color=(10, 20, 30), fmt="PNG", **save):
    img = Image.new(mode, size, color)
    buf = io.BytesIO()
    img.save(buf, format=fmt, **save)
    return buf.getvalue()


def test_schema_is_string_with_note():
    p = ParamSpec("image", "image", description="Camera image.")
    schema = p.json_schema()
    assert schema["type"] == "string"
    assert schema["format"] == "image"
    assert "base64" in schema["description"] and "data:image/" in schema["description"]
    assert schema["description"].startswith("Camera image.")
    assert ParamSpec.from_dict(p.to_dict()) == p


def test_three_input_forms_decode_the_same(tmp_path):
    raw = png_bytes()
    path = tmp_path / "a.png"
    path.write_bytes(raw)
    b64 = base64.b64encode(raw).decode()
    for value in (str(path), b64, "data:image/png;base64," + b64):
        arr = decode_image(value)
        assert arr.shape == (4, 6, 3) and arr.dtype == np.uint8
        assert tuple(arr[0, 0]) == (10, 20, 30)


def test_jpeg_path_and_uppercase_suffix(tmp_path):
    path = tmp_path / "a.JPG"
    path.write_bytes(png_bytes(fmt="JPEG", size=(16, 8)))
    assert decode_image(str(path)).shape == (8, 16, 3)


def test_modes_become_rgb():
    gray = decode_image(base64.b64encode(png_bytes("L", color=128)).decode())
    assert gray.shape == (4, 6, 3) and (gray == 128).all()
    rgba = decode_image(base64.b64encode(png_bytes("RGBA", color=(1, 2, 3, 255))).decode())
    assert rgba.shape == (4, 6, 3) and tuple(rgba[0, 0]) == (1, 2, 3)
    clear = decode_image(base64.b64encode(png_bytes("RGBA", color=(0, 0, 0, 0))).decode())
    assert tuple(clear[0, 0]) == (255, 255, 255)  # transparent -> white
    pal = Image.new("RGB", (5, 5), (204, 0, 0)).convert("P")
    buf = io.BytesIO()
    pal.save(buf, format="PNG")
    arr = decode_image(base64.b64encode(buf.getvalue()).decode())
    assert arr.shape == (5, 5, 3) and tuple(arr[0, 0]) == (204, 0, 0)


@pytest.mark.parametrize("value, match", [
    ("not base64 at all!", "not valid base64"),
    (base64.b64encode(b"hello world, not an image").decode(), "cannot decode"),
    ("/no/such/file.png", "file not found"),
    ("/etc/hosts.txt", "unsupported file type"),
    ("relative/a.png", "absolute"),
    ("data:text/plain;base64,aGk=", "data URI"),
    ("", "empty"),
    (42, "expected a string"),
])
def test_bad_inputs(value, match):
    with pytest.raises(ImageError, match=match):
        decode_image(value)


def test_non_png_jpeg_format_rejected():
    raw = png_bytes(fmt="GIF")
    with pytest.raises(ImageError, match="unsupported image format"):
        decode_image(base64.b64encode(raw).decode())


def test_size_limits(tmp_path, monkeypatch):
    monkeypatch.setattr(images, "MAX_IMAGE_BYTES", 100)
    raw = png_bytes(size=(64, 64), color=(1, 2, 3)) + b"\0" * 200
    with pytest.raises(ImageError, match="over 100"):
        decode_image(base64.b64encode(raw).decode())
    path = tmp_path / "big.png"
    path.write_bytes(raw)
    with pytest.raises(ImageError, match="limit"):
        decode_image(str(path))


def test_downscale_and_encode():
    big = encode_png(np.zeros((300, 2048, 3), np.uint8))
    assert is_png(big)
    small = downscale_png(big, 1024)
    with Image.open(io.BytesIO(small)) as img:
        assert img.size == (1024, 150)
    tiny = encode_png(np.zeros((10, 10), np.uint8))
    assert downscale_png(tiny) is tiny
    jpeg = png_bytes(fmt="JPEG")
    assert is_png(downscale_png(jpeg))


def test_embed_noise_photo_fits_budget():
    # random noise is the worst case for compression: its PNG is ~2.7 MB at 1280x720
    noise = np.random.default_rng(0).integers(0, 256, (720, 1280, 3), np.uint8)
    raw = encode_png(noise)
    assert len(raw) > 5 * EMBED_MAX_BYTES
    data, mime = embed_image(raw)
    assert mime == "image/jpeg" and data[:3] == b"\xff\xd8\xff"
    assert len(data) <= EMBED_MAX_BYTES
    with Image.open(io.BytesIO(data)) as img:
        assert max(img.size) <= 1024
        assert img.width / img.height == pytest.approx(16 / 9, rel=0.02)


def test_embed_very_large_noise_fits_budget():
    noise = np.random.default_rng(1).integers(0, 256, (3000, 4000, 3), np.uint8)
    data, mime = embed_image(encode_png(noise))
    assert mime == "image/jpeg" and len(data) <= EMBED_MAX_BYTES


def test_embed_small_or_flat_image_stays_png():
    tiny = encode_png(np.zeros((10, 10, 3), np.uint8))
    assert embed_image(tiny) == (tiny, "image/png")  # unchanged, same bytes
    mask = np.zeros((720, 1280, 3), np.uint8)
    mask[100:400, 200:900] = (0, 255, 0)
    data, mime = embed_image(encode_png(mask))
    assert mime == "image/png"
    with Image.open(io.BytesIO(data)) as img:
        assert img.size == (1024, 576)
    jpeg = png_bytes(fmt="JPEG")
    data, mime = embed_image(jpeg)
    assert mime == "image/png" and is_png(data)


def test_embed_budget_is_a_parameter():
    noise = np.random.default_rng(2).integers(0, 256, (200, 300, 3), np.uint8)
    data, mime = embed_image(encode_png(noise), max_bytes=5_000)
    assert mime == "image/jpeg" and len(data) <= 5_000


class _ImageFamily(Family):
    spec = ToolSpec(
        name="img", description="", category="perception",
        params=(ParamSpec("image", "image"),),
    )

    def run(self, image):
        return ToolResult.success(data={"shape": list(image.shape)})


def test_prepare_decodes_and_reports_value_error():
    fam = _ImageFamily()
    b64 = base64.b64encode(png_bytes()).decode()
    assert fam.prepare({"image": b64})["image"].shape == (4, 6, 3)
    with pytest.raises(ValueError, match="image"):
        fam.prepare({"image": "%%%"})
