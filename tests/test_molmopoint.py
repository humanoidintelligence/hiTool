"""``point_image`` (MolmoPoint) with a fake backend: no torch, transformers, GPU or weights."""

import base64
import io

import numpy as np
import pytest

pytest.importorskip("PIL")
from PIL import Image

from hitool.families.base import get_family
from hitool.families.molmopoint.family_molmopoint import MolmoPoint, build_prompt, postprocess
from hitool.images import is_png
from hitool.worker.server import WorkerServer

W, H = 64, 48


class FakeBackend:
    def __init__(self, raw):
        self.raw = raw
        self.calls = []

    def __call__(self, images, prompt):
        self.calls.append(([im.shape for im in images], prompt))
        return list(self.raw)


def make_image(w=W, h=H):
    img = np.zeros((h, w, 3), np.uint8)
    img[:, : w // 2] = (0, 100, 0)
    return img


def png_b64(img):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.fixture
def worker(tmp_path):
    servers = []

    def make(raw):
        fam = MolmoPoint(backend=FakeBackend(raw))
        fam.output_dir = tmp_path
        fam.load()
        server = WorkerServer(fam, port=0)
        servers.append(server)
        return server, fam

    yield make
    for s in servers:
        s.server_close()


def test_registered_and_spec():
    assert get_family("molmopoint") is MolmoPoint
    assert MolmoPoint.spec.name == "point_image"
    schema = MolmoPoint.spec.input_schema()
    assert schema["required"] == ["image", "prompt"]
    assert schema["properties"]["image"]["format"] == "image"
    assert schema["properties"]["reference_image"]["format"] == "image"
    assert MolmoPoint.spec.category == "perception"
    assert MolmoPoint.spec.annotations()["readOnlyHint"] is True


@pytest.mark.parametrize("prompt, ref, expected", [
    ("the red mug", False, "Point to the red mug."),
    ("  every   apple. ", False, "Point to every apple."),
    ("Point to the mug.", False, "Point to the mug."),
    ("locate the handle", False, "locate the handle"),
    ("the mug", True, "Look at the object in Image 1. In Image 2, point to the mug."),
])
def test_build_prompt(prompt, ref, expected):
    assert build_prompt(prompt, ref) == expected


@pytest.mark.parametrize("bad", ["", "   ", None, 3, "x" * 2000])
def test_build_prompt_rejects(bad):
    with pytest.raises(ValueError):
        build_prompt(bad, False)


def test_postprocess_keeps_target_image_in_bounds_and_truncates():
    raw = [
        (0, 1, 10.04, 20.06),
        (1, 0, 5.0, 5.0),              # other image: dropped
        (2, 1, -1.0, 5.0),             # out of bounds: dropped
        (3, 1, W, 5.0),                # x == width: dropped
        (4, 1, float("nan"), 5.0),     # not finite: dropped
        (5, 1, 30.0, 40.0),
        (6, 1, 31.0, 41.0),
    ]
    assert postprocess(raw, 1, W, H, 10) == [[10.0, 20.1], [30.0, 40.0], [31.0, 41.0]]
    assert postprocess(raw, 1, W, H, 2) == [[10.0, 20.1], [30.0, 40.0]]
    with pytest.raises(ValueError):
        postprocess([(1, 2, 3)], 0, W, H, 5)


def test_run_success_and_annotated(worker):
    server, fam = worker([(0, 0, 12.0, 30.0), (1, 0, 50.0, 10.0)])
    img = make_image()
    res = server.run_tool({"image": png_b64(img), "prompt": "the mug"})
    assert res.ok, res.message
    assert res.data["points"] == [[12.0, 30.0], [50.0, 10.0]]
    assert res.data["count"] == 2
    assert res.data["image_size"] == [W, H]
    assert res.frames["points"] == "image"
    assert fam.backend.calls == [([(H, W, 3)], "Point to the mug.")]
    png = res.images["annotated"]
    assert is_png(png)
    with Image.open(io.BytesIO(png)) as out:
        assert out.size == (W, H)
        assert not np.array_equal(np.asarray(out.convert("RGB")), img)


def test_reference_image_order_and_filter(worker):
    # the reference is image 0, the scene image 1; only image-1 points come back
    server, fam = worker([(0, 0, 3.0, 3.0), (1, 1, 7.0, 8.0)])
    ref = make_image(20, 16)
    res = server.run_tool({"image": png_b64(make_image()), "prompt": "the mug",
                           "reference_image": png_b64(ref)})
    assert res.ok, res.message
    assert res.data["points"] == [[7.0, 8.0]]
    shapes, prompt = fam.backend.calls[0]
    assert shapes == [(16, 20, 3), (H, W, 3)]
    assert prompt.startswith("Look at the object in Image 1")


def test_nothing_found_is_not_an_error(worker):
    server, _ = worker([])
    img = make_image()
    res = server.run_tool({"image": png_b64(img), "prompt": "a giraffe"})
    assert res.ok, res.message
    assert res.data["count"] == 0
    assert res.data["points"] == []
    with Image.open(io.BytesIO(res.images["annotated"])) as out:
        assert np.array_equal(np.asarray(out.convert("RGB")), img)  # unchanged


@pytest.mark.parametrize("args, needle", [
    ({"prompt": ""}, "prompt"),
    ({"prompt": "mug", "max_results": 0}, "max_results"),
    ({"prompt": "mug", "max_results": True}, "max_results"),
])
def test_invalid_input(worker, args, needle):
    server, fam = worker([(0, 0, 1.0, 1.0)])
    res = server.run_tool({"image": png_b64(make_image()), **args})
    assert not res.ok
    assert res.code == "INVALID_INPUT"
    assert needle in res.message
    assert fam.backend.calls == []


def test_tiny_image_rejected(worker):
    server, _ = worker([])
    res = server.run_tool({"image": png_b64(make_image(3, 3)), "prompt": "mug"})
    assert res.code == "INVALID_INPUT"


def test_not_loaded():
    fam = MolmoPoint()
    res = fam.run(image=make_image(), prompt="mug")
    assert res.code == "BACKEND_UNAVAILABLE"
