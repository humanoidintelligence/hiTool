"""``detect_grasps`` with a fake backend: no torch, gsnet, GPU or weights."""

import numpy as np
import pytest

from hitool.families._grasp import build_point_cloud, postprocess
from hitool.families.anygrasp.family_anygrasp import AnyGrasp
from hitool.families.base import get_family
from hitool.geometry import resolve_region
from hitool.worker.server import WorkerServer

H, W = 48, 64
K = np.array([[100.0, 0, 32.0], [0, 100.0, 24.0], [0, 0, 1.0]])


def make_depth(value=0.5):
    return np.full((H, W), value, dtype=np.float32)


class FakeBackend:
    """Returns a fixed grasp list and records how it was called."""

    def __init__(self, raw):
        self.raw = raw
        self.calls = []

    def __call__(self, points, colors, region, collision_detection):
        self.calls.append((points.shape, None if colors is None else colors.shape,
                           None if region is None else int(region.sum()), collision_detection))
        return list(self.raw)


def grasp(score, tz=0.5):
    return (score, [0.0, 0.0, tz], np.eye(3).tolist(), 0.05, 0.02, 0.03)


@pytest.fixture
def worker():
    servers = []

    def make(raw, **args):
        fam = AnyGrasp(backend=FakeBackend(raw), **args)
        fam.load()
        server = WorkerServer(fam, port=0)
        servers.append(server)
        return server, fam

    yield make
    for s in servers:
        s.server_close()


def test_registered_and_spec():
    assert get_family("anygrasp") is AnyGrasp
    schema = AnyGrasp.spec.input_schema()
    assert schema["required"] == ["depth", "K"]
    assert AnyGrasp.spec.category == "planning"
    assert AnyGrasp.spec.annotations()["readOnlyHint"] is True
    # the grasps' frame depends on camera_pose, so the result says it, not the spec
    assert "grasps" not in AnyGrasp.spec.frames
    assert AnyGrasp.spec.frames["depth"] == "camera"


def test_build_point_cloud_backprojects_and_filters():
    depth = make_depth(0.5)
    depth[0, 0] = 0.0          # z == 0 dropped
    depth[0, 1] = 5.0          # beyond depth_trunc dropped
    pts, colors, region = build_point_cloud(depth, K, None, 1.0, None, None)
    assert pts.shape == (H * W - 2, 3)
    assert colors is None and region is None
    # a pixel at (cx, cy) back-projects to x=y=0, z=depth
    center = np.full((H, W), 0.4, np.float32)
    pc, _, _ = build_point_cloud(center, K, None, 1.0, None, None)
    at_center = pc[(24 * W) + 32]
    assert np.allclose(at_center, [0.0, 0.0, 0.4], atol=1e-5)


def test_build_point_cloud_colors_and_region_follow_filtering():
    depth = make_depth(0.5)
    depth[0, 0] = 0.0
    image = np.zeros((H, W, 3), np.uint8)
    image[:, :, 0] = 255
    region = np.zeros((H, W), bool)
    region[10:20, 10:20] = True
    pts, colors, reg = build_point_cloud(depth, K, image, 1.0, None, region)
    assert colors.shape == pts.shape
    assert np.allclose(colors[:, 0], 1.0)       # red channel normalised to 1.0
    assert reg.shape == (pts.shape[0],)
    assert reg.sum() == 100                      # the 10x10 block survived (no dropped pixel in it)


def test_build_point_cloud_workspace_crop():
    depth = make_depth(0.5)
    lims = (-0.01, 0.01, -0.01, 0.01, 0.0, 1.0)  # keep near the optical axis only
    pts, _, _ = build_point_cloud(depth, K, None, 1.0, lims, None)
    assert 0 < pts.shape[0] < H * W
    assert np.all(np.abs(pts[:, 0]) <= 0.01) and np.all(np.abs(pts[:, 1]) <= 0.01)


def test_resolve_region_object_id_and_any():
    mask = np.zeros((H, W), np.int32)
    mask[5:10, 5:10] = 1
    mask[20:22, 20:22] = 2
    assert resolve_region(mask, (H, W), 1).sum() == 25
    assert resolve_region(mask, (H, W), None).sum() == 25 + 4
    with pytest.raises(ValueError):
        resolve_region(np.zeros((2, 2)), (H, W), None)


def test_postprocess_sorts_truncates_and_shapes():
    raw = [grasp(0.3), grasp(0.9), grasp(0.6)]
    grasps, array = postprocess(raw, max_results=10)
    assert [g["score"] for g in grasps] == [0.9, 0.6, 0.3]
    assert array.shape == (3, 16)
    assert array[0, 0] == pytest.approx(0.9)
    assert grasps[0]["rotation"] == np.eye(3).tolist()
    top = postprocess(raw, max_results=1)[0]
    assert [g["score"] for g in top] == [0.9]
    empty, arr = postprocess([], max_results=10)
    assert empty == [] and arr.shape == (0, 16)


def test_run_returns_grasps_and_saves_array(tmp_path, worker):
    server, fam = worker([grasp(0.4), grasp(0.8)])
    fam.output_dir = tmp_path
    result = server.run_tool({"depth": make_depth().tolist(), "K": K.tolist()})
    assert result.ok, result.message
    assert result.data["count"] == 2
    assert [g["score"] for g in result.data["grasps"]] == [0.8, 0.4]
    assert result.frames["grasps"] == "camera"
    saved = result.files["grasp_array"]
    loaded = np.load(saved)
    assert loaded.shape == (2, 16)


def test_run_region_steering_passed_to_backend(tmp_path, worker):
    mask = np.zeros((H, W), np.int32)
    mask[10:20, 10:20] = 3
    np.save(tmp_path / "m.npy", mask)
    server, fam = worker([grasp(0.5)])
    fam.output_dir = tmp_path
    result = server.run_tool({
        "depth": make_depth().tolist(), "K": K.tolist(),
        "mask": str(tmp_path / "m.npy"), "object_id": 3,
    })
    assert result.ok, result.message
    _, _, region_count, _ = fam.backend.calls[0]
    assert region_count == 100   # the 10x10 steered block


def test_run_rejects_bad_depth_and_K(tmp_path, worker):
    server, fam = worker([grasp(0.5)])
    fam.output_dir = tmp_path
    bad_depth = server.run_tool({"depth": [[0.1, 0.2]], "K": K.tolist()})
    assert not bad_depth.ok and bad_depth.code.value == "INVALID_INPUT"
    bad_K = server.run_tool({"depth": make_depth().tolist(), "K": [[1.0, 0.0]]})
    assert not bad_K.ok and bad_K.code.value == "INVALID_INPUT"


def test_run_no_points_in_range_is_success(tmp_path, worker):
    server, fam = worker([grasp(0.5)])
    fam.output_dir = tmp_path
    zeros = np.zeros((H, W), np.float32)
    result = server.run_tool({"depth": zeros.tolist(), "K": K.tolist()})
    assert result.ok
    assert result.data["count"] == 0
    assert fam.backend.calls == []   # backend never called when the cloud is empty


# --------------------------------------------------------------------------- sdk_dir


def make_sdk(tmp_path, license=True):
    d = tmp_path / "sdk"
    d.mkdir()
    (d / "gsnet.so").write_bytes(b"")
    if license:
        (d / "license").mkdir()
        (d / "license" / "licenseCfg.json").write_text("{}")
    return d


def test_use_sdk_dir_puts_it_first_on_sys_path(tmp_path, monkeypatch):
    import sys

    from hitool.families.anygrasp import family_anygrasp as anygrasp

    d = make_sdk(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, "gsnet", raising=False)
    assert anygrasp.use_sdk_dir(str(d)) == d.resolve()
    assert sys.path[0] == str(d.resolve())
    anygrasp.use_sdk_dir(d)
    assert sys.path.count(str(d.resolve())) == 1


def test_use_sdk_dir_names_what_is_missing(tmp_path, monkeypatch):
    import sys
    import types

    from hitool.families.anygrasp import family_anygrasp as anygrasp

    monkeypatch.setattr(sys, "path", list(sys.path))
    with pytest.raises(RuntimeError, match="gsnet.so not found"):
        anygrasp.use_sdk_dir(tmp_path)
    d = make_sdk(tmp_path, license=False)
    with pytest.raises(RuntimeError, match="licenseCfg.json not found"):
        anygrasp.use_sdk_dir(d)
    (d / "license").mkdir()
    (d / "license" / "licenseCfg.json").write_text("{}")
    other = types.ModuleType("gsnet")
    other.__file__ = str(tmp_path / "elsewhere" / "gsnet" / "__init__.py")
    monkeypatch.setitem(sys.modules, "gsnet", other)
    with pytest.raises(RuntimeError, match="already imported"):
        anygrasp.use_sdk_dir(d)
    other.__file__ = str(d / "gsnet" / "__init__.py")  # what gsnet.so reports
    anygrasp.use_sdk_dir(d)


def test_backend_imports_gsnet_from_sdk_dir(tmp_path, monkeypatch):
    """The backend imports gsnet only after sdk_dir is on sys.path, whatever the cwd."""
    import sys
    import types


    d = make_sdk(tmp_path)
    ckpt = tmp_path / "checkpoint_detection.tar"
    ckpt.write_bytes(b"x")
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.chdir(tmp_path)
    seen = {}

    def create_detector(cfgs):
        seen["path0"] = sys.path[0]
        seen["cfgs"] = cfgs
        return object()

    fake = types.ModuleType("gsnet")
    fake.__file__ = str(d / "gsnet" / "__init__.py")
    fake.create_detector = create_detector
    monkeypatch.setitem(sys.modules, "gsnet", fake)
    fam = AnyGrasp(checkpoint=str(ckpt), sdk_dir=str(d), gripper_height=0.04)
    assert fam.args["sdk_dir"] == str(d)
    fam.device = "cuda:0"
    fam.load()
    assert seen["path0"] == str(d.resolve())
    assert seen["cfgs"].checkpoint_path == str(ckpt) and seen["cfgs"].gripper_height == 0.04


def test_backend_without_sdk_dir_keeps_sys_path(tmp_path, monkeypatch):
    import sys
    import types

    from hitool.families.anygrasp import family_anygrasp as anygrasp

    ckpt = tmp_path / "c.tar"
    ckpt.write_bytes(b"x")
    monkeypatch.setattr(sys, "path", list(sys.path))
    before = list(sys.path)
    fake = types.ModuleType("gsnet")
    fake.create_detector = lambda cfgs: None  # license failed
    monkeypatch.setitem(sys.modules, "gsnet", fake)
    with pytest.raises(RuntimeError, match="working directory unless args.sdk_dir"):
        anygrasp.AnyGraspBackend(device="cuda:0", checkpoint=str(ckpt))
    assert sys.path == before
