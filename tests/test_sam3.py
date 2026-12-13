"""``segment`` (SAM3) with a fake backend: no torch, sam3, GPU or weights."""

import base64
import io

import numpy as np
import pytest

pytest.importorskip("PIL")
from PIL import Image

from hitool.families.base import get_family
from hitool.families.sam3.family_sam3 import Sam3, postprocess
from hitool.images import is_png
from hitool.worker.server import WorkerServer

W, H = 64, 48


def box_mask(x0, y0, x1, y1):
    m = np.zeros((H, W), bool)
    m[int(max(y0, 0)):int(min(y1, H)), int(max(x0, 0)):int(min(x1, W))] = True
    return m


class FakeBackend:
    def __init__(self, raw):
        self.raw = raw
        self.calls = []

    def __call__(self, image, prompt, score_threshold):
        self.calls.append((image.shape, prompt, score_threshold))
        return [(s, list(b), np.asarray(m, bool)) for s, b, m in self.raw]


def make_image():
    img = np.zeros((H, W, 3), np.uint8)
    img[:, : W // 2] = (0, 100, 0)
    return img


def png_b64(img):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.fixture
def worker(tmp_path):
    servers = []

    def make(raw):
        fam = Sam3(backend=FakeBackend(raw))
        fam.output_dir = tmp_path
        fam.load()
        server = WorkerServer(fam, port=0)
        servers.append(server)
        return server, fam

    yield make
    for s in servers:
        s.server_close()


def test_registered_and_spec():
    assert get_family("sam3") is Sam3
    assert Sam3.spec.name == "segment"
    schema = Sam3.spec.input_schema()
    assert schema["required"] == ["image", "prompt"]
    assert schema["properties"]["image"]["type"] == "string"
    assert schema["properties"]["image"]["format"] == "image"
    assert "format" not in schema["properties"]["prompt"]
    assert Sam3.spec.category == "perception"
    assert Sam3.spec.annotations()["readOnlyHint"] is True


def test_postprocess_filters_sorts_truncates_and_clips():
    raw = [
        (0.6, [10, 10, 20, 20], box_mask(10, 10, 20, 20)),
        (0.9, [-5, -3, 30, 100], box_mask(0, 0, 30, H)),   # clipped to the image
        (0.3, [0, 0, 5, 5], box_mask(0, 0, 5, 5)),         # below threshold: dropped
        (0.7, [70, 50, 90, 60], box_mask(70, 50, 90, 60)),  # entirely outside: dropped
        (0.55, [40, 5, 30, 25], box_mask(30, 5, 40, 25)),  # x0 > x1: reordered
    ]
    instances, masks = postprocess(raw, W, H, score_threshold=0.5, max_results=10)
    assert [d["score"] for d in instances] == [0.9, 0.6, 0.55]
    assert instances[0]["box"] == [0.0, 0.0, 30.0, 48.0]
    assert instances[2]["box"] == [30.0, 5.0, 40.0, 25.0]
    assert masks.shape == (3, H, W) and masks.dtype == bool
    top_inst, top_masks = postprocess(raw, W, H, score_threshold=0.5, max_results=2)
    assert [d["score"] for d in top_inst] == [0.9, 0.6]  # truncated after sorting
    assert top_masks.shape == (2, H, W)


def test_run_saves_masks_and_returns_annotated_png(worker, tmp_path):
    server, fam = worker([
        (0.6, [1, 2, 30, 40], box_mask(1, 2, 30, 40)),
        (0.85, [35, 5, 60, 20], box_mask(35, 5, 60, 20)),
    ])
    img = make_image()
    result = server.run_tool({"image": png_b64(img), "prompt": "mug"})
    assert result.ok, result.message
    assert result.data["count"] == 2
    assert result.data["image_size"] == [W, H]
    assert [d["score"] for d in result.data["instances"]] == [0.85, 0.6]
    assert "mug" in result.message and "0.85" in result.message  # scores in the text summary
    assert result.frames["instances"] == "image"
    assert result.frames["masks"] == "image"
    # masks saved to a .npy file whose path is in files, loadable, right shape and dtype
    path = result.files["masks"]
    assert path.endswith(".npy")
    arr = np.load(path)
    assert arr.shape == (2, H, W) and arr.dtype == bool
    # annotated image is a valid PNG the size of the input, with pixels changed
    png = result.images["annotated"]
    assert is_png(png)
    with Image.open(io.BytesIO(png)) as out:
        assert out.size == (W, H)
        assert not np.array_equal(np.asarray(out.convert("RGB")), img)
    shape, prompt, thr = fam.backend.calls[0]
    assert shape == (H, W, 3) and prompt == "mug" and thr == 0.5  # default threshold


def test_zero_instances_returns_original_image(worker):
    server, _ = worker([])
    img = make_image()
    result = server.run_tool({"image": png_b64(img), "prompt": "mug"})
    assert result.ok and result.data["count"] == 0 and result.data["instances"] == []
    arr = np.load(result.files["masks"])
    assert arr.shape == (0, H, W) and arr.dtype == bool
    with Image.open(io.BytesIO(result.images["annotated"])) as out:
        assert np.array_equal(np.asarray(out.convert("RGB")), img)  # unchanged


def test_image_in_all_three_forms(worker, tmp_path):
    server, fam = worker([(0.6, [1, 2, 30, 40], box_mask(1, 2, 30, 40))])
    img = make_image()
    b64 = png_b64(img)
    path = tmp_path / "frame.png"
    path.write_bytes(base64.b64decode(b64))
    for value in (b64, "data:image/png;base64," + b64, str(path)):
        result = server.run_tool({"image": value, "prompt": "mug"})
        assert result.ok, (value[:40], result.message)
        assert result.data["image_size"] == [W, H]
    assert len(fam.backend.calls) == 3


def test_score_threshold_passed_and_filters(worker):
    server, fam = worker([
        (0.9, [1, 2, 30, 40], box_mask(1, 2, 30, 40)),
        (0.4, [35, 5, 60, 20], box_mask(35, 5, 60, 20)),
    ])
    result = server.run_tool({"image": png_b64(make_image()), "prompt": "mug",
                              "score_threshold": 0.5})
    assert result.data["count"] == 1  # the 0.4 instance is filtered out
    assert fam.backend.calls[0][2] == 0.5


@pytest.mark.parametrize("extra, match", [
    ({"prompt": ""}, "non-empty string"),
    ({"prompt": "   "}, "non-empty string"),
    ({"prompt": 3}, "non-empty string"),
    ({"score_threshold": 0}, "score_threshold"),
    ({"score_threshold": 1.5}, "score_threshold"),
    ({"score_threshold": True}, "score_threshold"),
    ({"max_results": 0}, "max_results"),
    ({"max_results": 2.5}, "max_results"),
    ({"image": "/no/such/file.png"}, "file not found"),
    ({"image": "@@@not base64@@@"}, "base64"),
])
def test_invalid_input(worker, extra, match):
    server, fam = worker([(0.6, [1, 2, 3, 4], box_mask(1, 2, 3, 4))])
    inputs = {"image": png_b64(make_image()), "prompt": "mug", **extra}
    result = server.run_tool(inputs)
    assert not result.ok
    assert result.code.value == "INVALID_INPUT"
    assert match in result.message
    assert fam.backend.calls == []


@pytest.mark.parametrize("w, h", [(1, 1), (3, 3), (1, 64), (64, 2)])
def test_tiny_image_is_invalid_input(worker, w, h):
    server, fam = worker([])
    img = np.zeros((h, w, 3), np.uint8)
    result = server.run_tool({"image": png_b64(img), "prompt": "mug"})
    assert not result.ok
    assert result.code.value == "INVALID_INPUT"
    assert "px" in result.message
    assert fam.backend.calls == []


def test_threshold_one_is_allowed(worker):
    server, _ = worker([])
    inputs = {"image": png_b64(make_image()), "prompt": "mug", "score_threshold": 1}
    assert server.run_tool(inputs).ok
