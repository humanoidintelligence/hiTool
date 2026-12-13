"""``segment_points`` (SAM3 point prompts) with a fake backend: no torch, sam3, GPU or weights."""

import base64
import io

import numpy as np
import pytest

pytest.importorskip("PIL")
from PIL import Image

from hitool.families.base import get_family
from hitool.families.sam3.family_sam3_points import Sam3Points, check_points, mask_box, postprocess
from hitool.images import is_png
from hitool.result import ErrorCode
from hitool.worker.server import WorkerServer

W, H = 64, 48


def box_mask(x0, y0, x1, y1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


class FakeBackend:
    def __init__(self, raw):
        self.raw = raw
        self.calls = []
        self.boxes = []

    def __call__(self, image, points, labels, multimask_output, box=None):
        self.calls.append((image.shape, None if points is None else points.copy(),
                           None if labels is None else labels.copy(), multimask_output))
        self.boxes.append(None if box is None else box.copy())
        raw = self.raw if multimask_output else self.raw[:1]
        return [(s, np.asarray(m, bool)) for s, m in raw]


def make_image():
    img = np.zeros((H, W, 3), np.uint8)
    img[:, : W // 2] = (0, 100, 0)
    return img


def png_b64(img):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


THREE = [
    (0.4, box_mask(5, 5, 40, 40)),
    (0.9, box_mask(10, 10, 20, 20)),
    (0.6, box_mask(8, 8, 30, 30)),
]


@pytest.fixture
def worker(tmp_path):
    servers = []

    def make(raw):
        fam = Sam3Points(backend=FakeBackend(raw))
        fam.output_dir = tmp_path
        fam.load()
        server = WorkerServer(fam, port=0)
        servers.append(server)
        return server, fam

    yield make
    for s in servers:
        s.server_close()


def test_registered_and_spec():
    assert get_family("sam3_points") is Sam3Points
    assert Sam3Points.spec.name == "segment_points"
    schema = Sam3Points.spec.input_schema()
    # points or box (or both) is checked in run(); only the image is required by the schema
    assert schema["required"] == ["image"]
    assert {"points", "labels", "box"} <= set(schema["properties"])
    assert schema["properties"]["image"]["format"] == "image"
    assert Sam3Points.spec.category == "perception"
    assert Sam3Points.spec.annotations()["readOnlyHint"] is True
    outputs = {p.name for p in Sam3Points.spec.outputs}
    assert outputs == {"instances", "count", "image_size", "masks", "annotated"}  # as segment


def test_mask_box_is_half_open():
    assert mask_box(box_mask(3, 4, 10, 12)) == [3.0, 4.0, 10.0, 12.0]


def test_postprocess_sorts_and_drops_empty_and_nan():
    raw = THREE + [(0.99, np.zeros((H, W), bool)), (float("nan"), box_mask(0, 0, 4, 4))]
    instances, masks = postprocess(raw, W, H)
    assert [d["score"] for d in instances] == [0.9, 0.6, 0.4]
    assert instances[0] == {"score": 0.9, "box": [10.0, 10.0, 20.0, 20.0], "area": 100}
    assert masks.shape == (3, H, W) and masks.dtype == bool
    assert masks[0].sum() == 100
    with pytest.raises(ValueError, match="does not match"):
        postprocess([(0.5, np.ones((H + 1, W), bool))], W, H)


@pytest.mark.parametrize("points, labels, match", [
    (np.zeros((0, 2)), np.zeros(0), "1 to 64"),
    (np.full((65, 2), 5.0), np.ones(65), "1 to 64"),
    ([[5, 5]], [1, 0], "one entry per point"),
    ([[5, float("nan")]], [1], "finite"),
    ([[5, 5]], [2], "1 \\(on the object\\) or 0"),
    ([[5, 5], [6, 6]], [0, 0], "at least one point needs label 1"),
    ([[W, 5]], [1], "outside"),   # x == width is outside (pixels are [0, W))
    ([[5, -1]], [1], "outside"),
])
def test_check_points_rejects(points, labels, match):
    with pytest.raises(ValueError, match=match):
        check_points(np.asarray(points, float), np.asarray(labels), W, H)


def test_run_returns_candidates_masks_and_annotated(worker):
    server, fam = worker(THREE)
    img = make_image()
    result = server.run_tool({"image": png_b64(img), "points": [[15, 15], [50, 40]],
                              "labels": [1, 0]})
    assert result.ok, result.message
    assert result.data["count"] == 3
    assert result.data["image_size"] == [W, H]
    assert [d["score"] for d in result.data["instances"]] == [0.9, 0.6, 0.4]
    assert "1 positive and 1 negative" in result.message and "0.90" in result.message
    assert result.frames["instances"] == "image" and result.frames["masks"] == "image"
    arr = np.load(result.files["masks"])
    assert arr.shape == (3, H, W) and arr.dtype == bool
    assert arr[0].sum() == 100   # same order as instances
    png = result.images["annotated"]
    assert is_png(png)
    with Image.open(io.BytesIO(png)) as out:
        assert out.size == (W, H)
        assert not np.array_equal(np.asarray(out.convert("RGB")), img)
    shape, pts, labs, multi = fam.backend.calls[0]
    assert shape == (H, W, 3) and multi is True   # default: three candidates
    assert pts.dtype == np.float32 and pts.tolist() == [[15, 15], [50, 40]]
    assert labs.dtype == np.int32 and labs.tolist() == [1, 0]


def test_single_mask_and_npy_points(worker, tmp_path):
    server, fam = worker(THREE)
    np.save(tmp_path / "pts.npy", np.array([[15.5, 15.5]]))
    result = server.run_tool({"image": png_b64(make_image()), "points": str(tmp_path / "pts.npy"),
                              "labels": [1], "multimask_output": False})
    assert result.ok, result.message
    assert result.data["count"] == 1
    assert fam.backend.calls[0][3] is False


def test_bad_points_are_invalid_input_and_skip_the_model(worker):
    server, fam = worker(THREE)
    b64 = png_b64(make_image())
    for args in (
        {"points": [[500, 5]], "labels": [1]},          # out of bounds
        {"points": [[5, 5]], "labels": [0]},            # no positive point
        {"points": [5, 5], "labels": [1]},              # not [N, 2]
        {"points": [[5, 5]], "labels": [1], "multimask_output": 1},
    ):
        result = server.run_tool({"image": b64, **args})
        assert not result.ok and result.code == ErrorCode.INVALID_INPUT, args
    assert fam.backend.calls == []


def test_tiny_image_rejected(worker):
    server, fam = worker(THREE)
    result = server.run_tool({"image": png_b64(np.zeros((3, 3, 3), np.uint8)),
                              "points": [[1, 1]], "labels": [1]})
    assert not result.ok and result.code == ErrorCode.INVALID_INPUT
    assert fam.backend.calls == []


def test_box_only_reaches_the_backend(worker):
    server, fam = worker(THREE)
    result = server.run_tool({"image": png_b64(make_image()), "box": [8, 8, 30, 30]})
    assert result.ok, result.message
    assert "a box" in result.message
    _, pts, labs, _ = fam.backend.calls[0]
    assert pts is None and labs is None
    box = fam.backend.boxes[0]
    assert box.dtype == np.float32 and box.shape == (4,) and box.tolist() == [8, 8, 30, 30]
    assert is_png(result.images["annotated"])


def test_box_with_points(worker):
    server, fam = worker(THREE)
    result = server.run_tool({"image": png_b64(make_image()), "box": [8.5, 8, 30, 30.5],
                              "points": [[15, 15]], "labels": [1]})
    assert result.ok, result.message
    assert "1 positive and 0 negative point(s) and a box" in result.message
    assert fam.backend.calls[0][1].tolist() == [[15, 15]]
    assert fam.backend.boxes[0].tolist() == [8.5, 8, 30, 30.5]


def test_points_only_sends_no_box(worker):
    server, fam = worker(THREE)
    server.run_tool({"image": png_b64(make_image()), "points": [[15, 15]], "labels": [1]})
    assert fam.backend.boxes == [None]


def test_bad_box_and_missing_prompt_are_invalid_input(worker):
    server, fam = worker(THREE)
    b64 = png_b64(make_image())
    for args in (
        {},                                              # neither points nor box
        {"labels": [1]},                                 # labels without points
        {"points": [[5, 5]]},                            # points without labels
        {"box": [10, 10, 5, 20]},                        # x1 < x0
        {"box": [0, 0, W + 1, H]},                       # outside the image
        {"box": [0, 0, 5]},                              # not 4 numbers
        {"box": [0, float("nan"), 5, 5]},
    ):
        result = server.run_tool({"image": b64, **args})
        assert not result.ok and result.code == ErrorCode.INVALID_INPUT, args
    assert fam.backend.calls == []


def test_unloaded_backend_is_unavailable():
    fam = Sam3Points()
    result = fam.run(make_image(), np.array([[5.0, 5.0]]), np.array([1]))
    assert not result.ok and result.code == ErrorCode.BACKEND_UNAVAILABLE
