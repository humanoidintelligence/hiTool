"""``detect`` with a fake backend: no torch, transformers, GPU or weights."""

import base64
import io

import numpy as np
import pytest

pytest.importorskip("PIL")
from PIL import Image

from hitool.families.base import get_family
from hitool.families.detect.family_detect import Detect, match_label, postprocess
from hitool.images import is_png
from hitool.worker.server import WorkerServer

W, H = 64, 48


class FakeBackend:
    def __init__(self, raw):
        self.raw = raw
        self.calls = []

    def __call__(self, image, labels, box_threshold, text_threshold):
        self.calls.append((image.shape, list(labels), box_threshold, text_threshold))
        return list(self.raw)


def make_image():
    img = np.zeros((H, W, 3), np.uint8)
    img[:, : W // 2] = (0, 100, 0)
    return img


def png_b64(img):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.fixture
def worker():
    servers = []

    def make(raw):
        fam = Detect(backend=FakeBackend(raw))
        fam.load()
        server = WorkerServer(fam, port=0)
        servers.append(server)
        return server, fam

    yield make
    for s in servers:
        s.server_close()


def test_registered_and_spec():
    assert get_family("detect") is Detect
    schema = Detect.spec.input_schema()
    assert schema["required"] == ["image", "labels"]
    assert schema["properties"]["image"]["type"] == "string"
    assert schema["properties"]["image"]["format"] == "image"
    assert "format" not in schema["properties"]["labels"]
    assert Detect.spec.category == "perception"
    assert Detect.spec.annotations()["readOnlyHint"] is True


@pytest.mark.parametrize("phrase, want", [
    ("cat", "cat"),
    ("red cup", "red cup"),
    ("cup", "red cup"),              # part of a label
    ("red", "red cup"),
    ("remote control", "remote control"),
    ("remote", "remote control"),
    ("cat remote control", "remote control"),  # merged: remote control is fully covered
    ("cat remote", "cat"),           # cat fully covered (1/1) beats remote control (1/2)
    ("Cat.", "cat"),
    ("dog", None),
    ("", None),
])
def test_match_label(phrase, want):
    assert match_label(phrase, ["cat", "red cup", "remote control"]) == want


def test_match_label_tie_prefers_earlier_label():
    assert match_label("cup", ["red cup", "blue cup"]) == "red cup"


def test_postprocess_sorts_truncates_and_clips():
    raw = [
        ("cat", 0.4, [10, 10, 20, 20]),
        ("remote", 0.9, [-5, -3, 30, 100]),     # clipped to the image
        ("dog", 0.99, [0, 0, 5, 5]),            # no matching label: dropped
        ("cat", 0.7, [70, 50, 90, 60]),         # entirely outside: dropped
        ("cat", 0.6, [40, 5, 30, 25]),          # x0 > x1: reordered
    ]
    dets = postprocess(raw, ["cat", "remote control"], W, H, max_results=10)
    assert [d["score"] for d in dets] == [0.9, 0.6, 0.4]
    assert dets[0] == {"label": "remote control", "score": 0.9, "box": [0.0, 0.0, 30.0, 48.0]}
    assert dets[1]["box"] == [30.0, 5.0, 40.0, 25.0]
    top = postprocess(raw, ["cat", "remote control"], W, H, max_results=2)
    assert [d["score"] for d in top] == [0.9, 0.6]  # truncated after sorting


def test_run_returns_detections_and_annotated_png(worker):
    server, fam = worker([("cat", 0.5, [1, 2, 30, 40]), ("remote", 0.8, [35, 5, 60, 20])])
    img = make_image()
    result = server.run_tool({"image": png_b64(img), "labels": ["cat", "remote control"]})
    assert result.ok, result.message
    assert result.data["count"] == 2
    assert result.data["image_size"] == [W, H]
    assert [d["label"] for d in result.data["detections"]] == ["remote control", "cat"]
    assert result.frames["detections"] == "image"
    png = result.images["annotated"]
    assert is_png(png)
    with Image.open(io.BytesIO(png)) as out:
        assert out.size == (W, H)
        assert not np.array_equal(np.asarray(out.convert("RGB")), img)  # boxes drawn
    shape, labels, bt, tt = fam.backend.calls[0]
    assert shape == (H, W, 3) and labels == ["cat", "remote control"]
    assert (bt, tt) == (0.35, 0.25)  # defaults from the spec


def test_zero_detections_returns_original_image(worker):
    server, _ = worker([])
    img = make_image()
    result = server.run_tool({"image": png_b64(img), "labels": ["cat"]})
    assert result.ok and result.data["count"] == 0 and result.data["detections"] == []
    with Image.open(io.BytesIO(result.images["annotated"])) as out:
        assert np.array_equal(np.asarray(out.convert("RGB")), img)


def test_image_in_all_three_forms(worker, tmp_path):
    server, fam = worker([("cat", 0.5, [1, 2, 30, 40])])
    img = make_image()
    b64 = png_b64(img)
    path = tmp_path / "frame.png"
    path.write_bytes(base64.b64decode(b64))
    jpg = tmp_path / "frame.jpg"
    Image.fromarray(img).save(jpg, format="JPEG")
    for value in (b64, "data:image/png;base64," + b64, str(path), str(jpg)):
        result = server.run_tool({"image": value, "labels": ["cat"]})
        assert result.ok, (value[:40], result.message)
        assert result.data["image_size"] == [W, H]
    assert len(fam.backend.calls) == 4


@pytest.mark.parametrize("extra, match", [
    ({"labels": []}, "non-empty list"),
    ({"labels": "cat"}, "non-empty list"),
    ({"labels": ["cat", ""]}, "non-empty strings"),
    ({"labels": ["cat", 3]}, "non-empty strings"),
    ({"labels": ["..."]}, "no letters"),
    ({"box_threshold": 0}, "box_threshold"),
    ({"box_threshold": 1.5}, "box_threshold"),
    ({"text_threshold": -0.1}, "text_threshold"),
    ({"text_threshold": True}, "text_threshold"),
    ({"max_results": 0}, "max_results"),
    ({"max_results": 2.5}, "max_results"),
    ({"image": "/no/such/file.png"}, "file not found"),
    ({"image": "@@@not base64@@@"}, "base64"),
])
def test_invalid_input(worker, extra, match):
    server, fam = worker([("cat", 0.5, [1, 2, 3, 4])])
    inputs = {"image": png_b64(make_image()), "labels": ["cat"], **extra}
    result = server.run_tool(inputs)
    assert not result.ok
    assert result.code.value == "INVALID_INPUT"
    assert match in result.message
    assert fam.backend.calls == []


@pytest.mark.parametrize("w, h", [(1, 1), (3, 3), (1, 64), (64, 2)])
def test_tiny_image_is_invalid_input(worker, w, h):
    server, fam = worker([("cat", 0.5, [0, 0, 1, 1])])
    img = np.zeros((h, w, 3), np.uint8)
    result = server.run_tool({"image": png_b64(img), "labels": ["cat"]})
    assert not result.ok
    assert result.code.value == "INVALID_INPUT"
    assert "px" in result.message
    assert fam.backend.calls == []


def test_threshold_one_is_allowed(worker):
    server, _ = worker([])
    inputs = {"image": png_b64(make_image()), "labels": ["cat"], "box_threshold": 1}
    assert server.run_tool(inputs).ok
