"""``estimate_depth`` (MoGe-2) with a fake backend: no torch, moge, GPU or weights."""

import base64
import io
import math

import numpy as np
import pytest

pytest.importorskip("PIL")
from PIL import Image

from hitool.families.base import get_family
from hitool.families.moge.family_moge import (
    K_from_normalized,
    MoGe,
    colorize,
    fov_x_from_K,
    postprocess,
)
from hitool.images import is_png
from hitool.worker.server import WorkerServer

W, H = 64, 48
K_GIVEN = [[50.0, 0.0, 31.0], [0.0, 51.0, 23.0], [0.0, 0.0, 1.0]]
K_EST = [[40.0, 0.0, 32.0], [0.0, 40.0, 24.0], [0.0, 0.0, 1.0]]


def ramp_depth():
    d = np.tile(np.linspace(0.5, 2.5, W, dtype=np.float32), (H, 1))
    d[:4, :] = np.inf  # "sky": the model marks it invalid
    return d


class FakeBackend:
    def __init__(self, depth=None, mask=True, confidence=None, K=K_EST):
        self.depth = ramp_depth() if depth is None else depth
        self.mask = mask
        self.confidence = confidence
        self.K = K
        self.calls = []

    def __call__(self, image, fov_x, resolution_level):
        self.calls.append((image.shape, fov_x, resolution_level))
        out = {"depth": self.depth, "K": None if self.K is None else np.array(self.K)}
        if self.mask:
            out["mask"] = np.isfinite(self.depth)
        if self.confidence is not None:
            out["confidence"] = self.confidence
        return out


def png_b64(img):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def make_image(w=W, h=H):
    img = np.zeros((h, w, 3), np.uint8)
    img[:, : w // 2] = (0, 100, 0)
    return img


@pytest.fixture
def worker(tmp_path):
    servers = []

    def make(backend=None, **args):
        fam = MoGe(backend=backend or FakeBackend(), **args)
        fam.output_dir = tmp_path
        fam.load()
        server = WorkerServer(fam, port=0)
        servers.append(server)
        return server, fam

    yield make
    for s in servers:
        s.server_close()


def test_registered_and_spec():
    assert get_family("moge") is MoGe
    spec = MoGe.spec
    assert spec.name == "estimate_depth"
    assert spec.category == "perception"
    schema = spec.input_schema()
    assert "required" not in schema  # image or rgb, checked in run()
    assert schema["properties"]["image"]["format"] == "image"
    assert {"K", "intrinsics", "rgb", "resolution_level"} <= set(schema["properties"])
    out = spec.output_schema()["properties"]["data"]["properties"]
    assert "depth" not in out and "K" in out and "image_size" in out  # depth goes in files
    assert spec.annotations()["readOnlyHint"] is True


def test_fov_and_normalized_K():
    K = np.array(K_GIVEN)
    assert math.isclose(fov_x_from_K(K, W), math.degrees(2 * math.atan(W / 100.0)))
    Kn = np.array([[0.625, 0, 0.5], [0, 0.8333, 0.5], [0, 0, 1]])
    Kp = K_from_normalized(Kn, W, H)
    assert np.allclose(Kp, [[40, 0, 32], [0, 0.8333 * H, 24], [0, 0, 1]])


def test_postprocess_zeroes_invalid_and_checks_shapes():
    d = ramp_depth()
    d[10, 10] = np.nan
    d[11, 11] = -1.0
    mask = np.ones((H, W), bool)
    mask[20, 20] = False
    depth, valid, conf = postprocess({"depth": d, "mask": mask}, W, H)
    assert depth.dtype == np.float32 and depth.shape == (H, W)
    assert conf is None
    for y, x in [(0, 0), (10, 10), (11, 11), (20, 20)]:
        assert not valid[y, x] and depth[y, x] == 0.0
    assert np.all(np.isfinite(depth)) and valid[30, 30] and depth[30, 30] > 0
    with pytest.raises(ValueError, match="does not match"):
        postprocess({"depth": d[:-1]}, W, H)
    with pytest.raises(ValueError, match="confidence"):
        postprocess({"depth": d, "confidence": np.ones((2, 2))}, W, H)


def test_colorize_near_bright_far_dark_invalid_black():
    depth, valid, _ = postprocess({"depth": ramp_depth()}, W, H)
    rgb, lo, hi = colorize(depth, valid)
    assert rgb.shape == (H, W, 3) and rgb.dtype == np.uint8
    assert lo < hi
    assert rgb[0, 0].sum() == 0  # invalid
    assert rgb[30, 0].sum() > rgb[30, -1].sum()  # near brighter than far
    empty, lo, hi = colorize(np.zeros((H, W), np.float32), np.zeros((H, W), bool))
    assert empty.sum() == 0 and lo == hi == 0.0


def test_run_with_K_saves_depth_and_preview(worker):
    server, fam = worker()
    result = server.run_tool({"image": png_b64(make_image()), "K": K_GIVEN})
    assert result.ok, result.message
    d = result.data
    assert d["K_source"] == "given" and d["K"] == K_GIVEN
    assert d["intrinsics"] == {"fx": 50.0, "fy": 51.0, "cx": 31.0, "cy": 23.0}
    assert d["image_size"] == [W, H] and d["depth_units"] == "metres"
    assert d["valid_depth_ratio"] == round((H - 4) / H, 4)
    assert d["confidence_semantics"] == "none" and "confidence" not in result.files
    assert d["depth_stats"]["min"] == 0.5 and d["depth_stats"]["max"] == 2.5
    assert d["metadata"]["used_calibrated_camera"] is True
    depth = np.load(result.files["depth"])
    valid = np.load(result.files["valid_mask"])
    assert depth.dtype == np.float32 and depth.shape == (H, W)
    assert valid.dtype == bool and valid.shape == (H, W)
    assert np.all(depth[~valid] == 0) and np.all(depth[valid] > 0)
    assert result.frames["depth"] == "camera" and result.frames["K"] == "camera"
    assert is_png(result.images["preview"])
    shape, fov_x, level = fam.backend.calls[0]
    assert shape == (H, W, 3) and level == 9
    assert math.isclose(fov_x, fov_x_from_K(np.array(K_GIVEN), W))


def test_run_without_K_returns_estimate(worker):
    server, fam = worker()
    result = server.run_tool({"image": png_b64(make_image())})
    assert result.ok, result.message
    assert result.data["K_source"] == "estimated" and result.data["K"] == K_EST
    assert result.data["metadata"]["used_calibrated_camera"] is False
    assert fam.backend.calls[0][1] is None  # no fov given: the model estimates it


def test_openeta_style_inputs(worker):
    server, fam = worker()
    result = server.run_tool({
        "rgb": {"format": "png", "base64": png_b64(make_image())},
        "intrinsics": {"fx": 50, "fy": 51, "cx": 31, "cy": 23},
        "camera_id": "wrist", "resolution_level": 4, "bundle_id": "b1",
    })
    assert result.ok, result.message
    assert result.data["K"] == K_GIVEN
    assert result.data["metadata"]["camera_id"] == "wrist"
    assert result.data["metadata"]["bundle_id"] == "b1"
    assert fam.backend.calls[0][2] == 4


def test_confidence_saved_when_given(worker):
    conf = np.random.default_rng(0).random((H, W)).astype(np.float32)
    server, _ = worker(FakeBackend(confidence=conf))
    result = server.run_tool({"image": png_b64(make_image())})
    assert result.data["confidence_semantics"] == "higher_is_better"
    assert np.allclose(np.load(result.files["confidence"]), conf)


def test_resolution_level_arg_default(worker):
    server, fam = worker(resolution_level=2)
    assert server.run_tool({"image": png_b64(make_image())}).ok
    assert fam.backend.calls[0][2] == 2


def test_no_valid_depth_is_internal_error(worker):
    server, _ = worker(FakeBackend(depth=np.full((H, W), np.inf, np.float32)))
    result = server.run_tool({"image": png_b64(make_image())})
    assert not result.ok and result.code.value == "INTERNAL"


@pytest.mark.parametrize("extra, match", [
    ({"image": None}, "missing image"),
    ({"rgb": {"format": "png", "base64": "x"}}, "image or rgb"),
    ({"image": None, "rgb": {"format": "png"}}, "rgb must be"),
    ({"K": [[0, 0, 1], [0, 1, 1], [0, 0, 1]]}, "positive focal"),
    ({"K": [[1, 0], [0, 1]]}, "(3, 3)"),
    ({"K": K_GIVEN, "intrinsics": {"fx": 1, "fy": 1, "cx": 0, "cy": 0}}, "not both"),
    ({"intrinsics": {"fx": 1, "fy": 1}}, "fx, fy, cx, cy"),
    ({"intrinsics": {"fx": -1, "fy": 1, "cx": 0, "cy": 0}}, "positive focal"),
    ({"resolution_level": 10}, "resolution_level"),
    ({"resolution_level": True}, "resolution_level"),
    ({"camera_model": "fisheye"}, "pinhole"),
])
def test_invalid_input(worker, extra, match):
    server, fam = worker()
    inputs = {"image": png_b64(make_image()), **extra}
    inputs = {k: v for k, v in inputs.items() if v is not None}
    result = server.run_tool(inputs)
    assert not result.ok
    assert result.code.value == "INVALID_INPUT", result.message
    assert match in result.message
    assert fam.backend.calls == []


def test_tiny_image_is_invalid_input(worker):
    server, fam = worker()
    result = server.run_tool({"image": png_b64(make_image(8, 8))})
    assert not result.ok and result.code.value == "INVALID_INPUT" and "px" in result.message
    assert fam.backend.calls == []


def test_bad_resolution_level_arg_rejected():
    with pytest.raises(ValueError, match="resolution_level"):
        MoGe(backend=FakeBackend(), resolution_level=11)
