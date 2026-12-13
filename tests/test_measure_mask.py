"""``measure_mask``: mask + depth -> point cloud, centroid and 3D boxes (CPU, numpy)."""

import json
import math

import numpy as np
import pytest

from hitool import geometry as geo
from hitool.families.base import get_family
from hitool.families.measure_mask.family_measure_mask import (
    MeasureMask,
    drop_outliers,
    oriented_box,
)
from hitool.result import ErrorCode
from hitool.worker.server import WorkerServer

W, H = 320, 240
F = 300.0
K = np.array([[F, 0.0, (W - 1) / 2], [0.0, F, (H - 1) / 2], [0.0, 0.0, 1.0]])
CAM_HEIGHT = 1.0
LOOK_DOWN = [0.0, 0.0, CAM_HEIGHT, 1.0, 0.0, 0.0, 0.0]   # 1 m above base, looking down


def box_scene(size=(0.20, 0.10, 0.08), centre=(0.05, -0.03), yaw=0.0):
    """Depth and mask of a box standing on a table (z = 0 in base), seen from above.

    The box top is at z = size[2]; the camera sees only the top face, rotated by ``yaw``.
    """
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    # camera looking down: base x = cam x, base y = -cam y
    bx = (u - K[0, 2]) / F
    by = -(v - K[1, 2]) / F
    depth = np.full((H, W), CAM_HEIGHT)            # the table
    top_z = CAM_HEIGHT - size[2]
    x, y = bx * top_z - centre[0], by * top_z - centre[1]
    c, s = math.cos(yaw), math.sin(yaw)
    lx, ly = c * x + s * y, -s * x + c * y
    on_top = (np.abs(lx) <= size[0] / 2) & (np.abs(ly) <= size[1] / 2)
    depth[on_top] = top_z
    mask = np.zeros((H, W), np.uint8)
    mask[on_top] = 3
    return depth, mask


@pytest.fixture
def fam(tmp_path):
    f = MeasureMask()
    f.output_dir = tmp_path
    return f


@pytest.fixture
def server(fam):
    srv = WorkerServer(fam, port=0)
    yield srv
    srv.server_close()


def test_registered_and_spec():
    assert get_family("measure_mask") is MeasureMask
    spec = MeasureMask.spec
    assert spec.name == "measure_mask" and spec.category == "geometry"
    assert spec.input_schema()["required"] == ["mask", "depth", "K"]
    outs = {p.name for p in spec.outputs}
    assert outs == {"count", "centroid", "aabb_min", "aabb_max", "obb_center", "obb_extents",
                    "obb_rotation", "points"}
    assert [p.name for p in spec.outputs if p.in_files] == ["points"]


@pytest.mark.parametrize("yaw", [0.0, 0.6])
def test_box_of_known_size_within_1cm(fam, yaw):
    depth, mask = box_scene(yaw=yaw)
    res = fam.run(mask=mask, depth=depth, K=K, object_id=3, camera_pose=LOOK_DOWN)
    assert res.ok, res.message
    d = res.data
    # the visible top face: 0.20 x 0.10, flat (third extent ~0)
    assert np.allclose(d["obb_extents"], [0.20, 0.10, 0.0], atol=0.01)
    assert np.allclose(d["centroid"], [0.05, -0.03, 0.08], atol=0.01)
    assert np.allclose(d["obb_center"], [0.05, -0.03, 0.08], atol=0.01)
    R = d["obb_rotation"]
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-9) and np.linalg.det(R) == pytest.approx(1)
    # the long axis is along the box yaw (up to sign)
    assert abs(R[:, 0] @ [math.cos(yaw), math.sin(yaw), 0]) > 0.99
    assert abs(R[:, 2][2]) > 0.99                     # thinnest axis is vertical
    assert d["aabb_min"][2] == pytest.approx(0.08, abs=1e-6)
    assert res.frames["centroid"] == "base" and res.frames["points"] == "base"
    cloud = np.load(res.files["points"])
    assert cloud.dtype == np.float32 and cloud.shape == (d["count"], 3)


def test_camera_frame_without_pose(fam):
    depth, mask = box_scene()
    res = fam.run(mask=mask, depth=depth, K=K)
    assert res.frames["centroid"] == "camera"
    # camera frame: the top face is 0.92 m in front of the camera
    assert res.data["centroid"][2] == pytest.approx(0.92, abs=1e-6)
    assert np.allclose(res.data["centroid"][:2], [0.05, 0.03], atol=0.01)


def test_object_id_and_any_label(fam):
    depth, mask = box_scene()
    other = mask.copy()
    other[:5, :5] = 7                                  # another object on the table
    with_id = fam.run(mask=other, depth=depth, K=K, object_id=3, outlier_std=0)
    any_label = fam.run(mask=other, depth=depth, K=K, outlier_std=0)
    assert any_label.data["count"] == with_id.data["count"] + 25


def test_outlier_drop(fam):
    depth, mask = box_scene()
    # a few mask pixels bleed onto the table (1 m away from the top face, so 8 cm deeper)
    ys, xs = np.nonzero(mask)
    for dx in range(1, 4):
        mask[ys.min() - 2, xs.min() + dx * 3] = 3
    kept = fam.run(mask=mask, depth=depth, K=K, object_id=3, camera_pose=LOOK_DOWN)
    allp = fam.run(mask=mask, depth=depth, K=K, object_id=3, camera_pose=LOOK_DOWN,
                   outlier_std=0)
    # the 3 bled pixels go (the default rule also trims a few far corners of the face)
    assert allp.data["count"] - kept.data["count"] >= 3
    assert allp.data["aabb_min"][2] == pytest.approx(0.0, abs=1e-6)     # reached the table
    assert kept.data["aabb_min"][2] == pytest.approx(0.08, abs=1e-6)
    assert "outlier(s) dropped" in kept.message


def test_drop_outliers_helper():
    pts = np.zeros((100, 3))
    pts[:, 0] = np.linspace(-0.01, 0.01, 100)
    pts[0] = [1.0, 0, 0]
    assert len(drop_outliers(pts, 2.0)) == 99
    assert len(drop_outliers(pts, 0.0)) == 100


def test_oriented_box_axis_aligned():
    g = np.stack(np.meshgrid(np.linspace(0, 0.3, 7), np.linspace(0, 0.1, 5),
                             np.linspace(0, 0.05, 3)), -1).reshape(-1, 3)
    c, ext, R = oriented_box(g)
    assert np.allclose(ext, [0.3, 0.1, 0.05]) and np.allclose(c, [0.15, 0.05, 0.025])
    assert np.allclose(np.abs(R), np.eye(3)) and np.linalg.det(R) == pytest.approx(1)


def test_too_few_points(fam):
    depth = np.ones((H, W))
    mask = np.zeros((H, W), bool)
    mask[10, 10] = mask[10, 11] = True
    res = fam.run(mask=mask, depth=depth, K=K)
    assert res.ok and res.data["count"] == 2
    assert res.data["centroid"] is None and res.data["obb_rotation"] is None
    assert res.files == {} and res.message == "too few depth readings in the mask (2)"


def test_depth_range_filters(fam):
    depth, mask = box_scene()
    res = fam.run(mask=mask, depth=depth, K=K, object_id=3, depth_max=0.9)
    assert res.data["count"] == 0 and "too few" in res.message


def test_max_points_subsample_is_deterministic(fam):
    depth, mask = box_scene()
    a = fam.run(mask=mask, depth=depth, K=K, object_id=3, max_points=100)
    b = fam.run(mask=mask, depth=depth, K=K, object_id=3, max_points=100)
    ca, cb = np.load(a.files["points"]), np.load(b.files["points"])
    assert ca.shape == (100, 3) and np.array_equal(ca, cb)
    assert a.data["count"] > 100              # the summary uses every point


def test_shape_mismatch_and_bad_args(server, tmp_path):
    depth, mask = box_scene()
    np.save(tmp_path / "mask.npy", mask[:-1])
    np.save(tmp_path / "depth.npy", depth)
    base = {"mask": str(tmp_path / "mask.npy"), "depth": str(tmp_path / "depth.npy"),
            "K": K.tolist()}
    res = server.run_tool(base)
    assert res.code == ErrorCode.INVALID_INPUT and "does not match" in res.message
    np.save(tmp_path / "mask.npy", mask)
    for extra in ({"depth_min": -1}, {"depth_max": 0.01}, {"outlier_std": -1},
                  {"max_points": 0}, {"camera_pose": [0, 0, 0]}):
        res = server.run_tool({**base, **extra})
        assert res.code == ErrorCode.INVALID_INPUT, extra


def test_distortion_is_used(fam):
    depth, mask = box_scene()
    d = {"model": "brown_conrady", "coeffs": [0.1, -0.25, 0.001, -0.0005, 0.1]}
    plain = fam.run(mask=mask, depth=depth, K=K, object_id=3)
    dist = fam.run(mask=mask, depth=depth, K=K, object_id=3, distortion=d)
    assert not np.allclose(plain.data["obb_extents"], dist.data["obb_extents"])
    assert geo.check_distortion(d).model == "brown_conrady"


def test_result_is_json_after_tolist(fam):
    depth, mask = box_scene()
    res = fam.run(mask=mask, depth=depth, K=K, object_id=3)
    json.dumps({k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in res.data.items()})
