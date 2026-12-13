"""``detect_grasps`` (GraspGenX) with a fake backend: no torch, GPU or weights."""

import numpy as np
import pytest

from hitool.families.anygrasp.family_anygrasp import AnyGrasp
from hitool.families.base import get_family
from hitool.families.graspgenx.family_graspgenx import (
    GRIPPERS,
    MIN_OBJECT_POINTS,
    GraspGenX,
    GripperGeometry,
    rotation_up_to_z,
    to_graspnet,
)
from hitool.result import ErrorCode

H, W = 48, 64
K = np.array([[100.0, 0, 32.0], [0, 100.0, 24.0], [0, 0, 1.0]])
PANDA = GripperGeometry.from_config("franka_panda", {
    "sweep_volume": {"extents": [0.08, 0.018, 0.018], "offset": [0.0, 0.0, 0.1034]}})


def make_depth(value=0.5):
    return np.full((H, W), value, dtype=np.float32)


def native_pose(tz=0.4):
    """A native pose approaching along +z, closing along +x of whatever frame it is in."""
    pose = np.eye(4)
    pose[:3, 3] = [0.0, 0.0, tz]
    return pose


class FakeBackend:
    geometry = PANDA

    def __init__(self, poses, scores, free=None):
        self.poses = np.asarray(poses, dtype=np.float64).reshape(-1, 4, 4)
        self.scores = np.asarray(scores, dtype=np.float64)
        self.free = np.ones(len(self.scores), bool) if free is None else np.asarray(free)
        self.calls = []

    def __call__(self, obj, scene, limit):
        self.calls.append((obj.shape, None if scene is None else scene.shape, limit, obj))
        return self.poses, self.scores, self.free


def make(poses=None, scores=None, free=None, **args):
    if poses is None:
        poses, scores = [native_pose()], [0.7]
    fam = GraspGenX(backend=FakeBackend(poses, scores, free), **args)
    fam.load()
    return fam


def test_registered_and_spec_matches_anygrasp_outputs():
    assert get_family("graspgenx") is GraspGenX
    spec = GraspGenX.spec
    assert spec.name == "detect_grasps"
    assert spec.input_schema()["required"] == ["depth", "K"]
    assert spec.category == "planning"
    assert spec.annotations()["readOnlyHint"] is True
    assert [p.name for p in spec.outputs] == [p.name for p in AnyGrasp.spec.outputs]
    assert spec.frames == AnyGrasp.spec.frames
    assert all(g in spec.description for g in GRIPPERS)


def test_gripper_geometry_from_config():
    assert (PANDA.center, PANDA.width, PANDA.height, PANDA.depth) == (0.1034, 0.08, 0.018, 0.009)
    with pytest.raises(ValueError):
        GripperGeometry.from_config("x", {"sweep_volume": {"extents": [0, 1, 1],
                                                           "offset": [0, 0, 0.1]}})


@pytest.mark.parametrize("up", [[0, -1, 0], [0, 0, -1], [0, 0, 1], [1, 2, 3], [0, -1e-3, -5]])
def test_rotation_up_to_z(up):
    R = rotation_up_to_z(up)
    assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1.0)
    assert np.allclose(R @ (np.asarray(up) / np.linalg.norm(up)), [0, 0, 1])


def test_rotation_up_to_z_rejects_bad_vectors():
    for bad in ([0, 0, 0], [1, 2], [np.nan, 0, 1]):
        with pytest.raises(ValueError):
            rotation_up_to_z(bad)


def test_to_graspnet_reaxes_and_moves_origin_to_grasp_centre():
    (score, t, R, width, height, depth), = to_graspnet([native_pose(0.4)], [0.7], PANDA)
    R = np.asarray(R)
    # GraspNet x (approach) = native z = camera +z; y (closing) = native x = camera +x
    assert np.allclose(R[:, 0], [0, 0, 1]) and np.allclose(R[:, 1], [1, 0, 0])
    assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1.0)
    assert np.allclose(t, [0, 0, 0.4 + 0.1034])
    assert (score, width, height, depth) == (0.7, 0.08, 0.018, 0.009)


def test_to_graspnet_rotates_back_from_aligned_frame():
    align = rotation_up_to_z([0, -1, 0])          # camera -y (up) -> aligned +z
    pose = native_pose(0.0)
    pose[:3, :3] = np.diag([1.0, -1.0, -1.0])     # aligned top-down: approach -z
    pose[:3, 3] = [0.0, 0.0, 0.3]
    (_, t, R, *_), = to_graspnet([pose], [0.5], PANDA, align)
    R = np.asarray(R)
    # approach is down in the world = camera +y; origin moved 0.1034 m along it
    assert np.allclose(R[:, 0], [0, 1, 0])
    assert np.allclose(t, align.T @ [0, 0, 0.3] + 0.1034 * np.array([0, 1, 0]))


def test_to_graspnet_drops_non_finite_and_rejects_length_mismatch():
    bad = native_pose()
    bad[0, 3] = np.nan
    assert len(to_graspnet([native_pose(), bad], [0.5, 0.9], PANDA)) == 1
    with pytest.raises(ValueError):
        to_graspnet([native_pose()], [0.5, 0.6], PANDA)


def test_run_sorts_truncates_and_saves(tmp_path):
    poses = [native_pose(0.3), native_pose(0.4), native_pose(0.5)]
    fam = make(poses, [0.2, 0.9, 0.5], up=[0, 0, 1])
    fam.output_dir = tmp_path
    res = fam.run(depth=make_depth(), K=K, max_results=2)
    assert res.ok
    gs = res.data["grasps"]
    assert res.data["count"] == 2 and [g["score"] for g in gs] == [0.9, 0.5]
    assert set(gs[0]) == {"score", "translation", "rotation", "width", "height", "depth"}
    assert "franka_panda" in res.message
    arr = np.load(res.files["grasp_array"])
    assert arr.shape == (2, 16) and arr.dtype == np.float32
    assert np.isclose(arr[0, 0], 0.9) and np.isclose(arr[0, 13], 0.08)
    # no mask: whole cloud is the object and there is no scene to collide with
    shape, scene, limit, _ = fam.backend.calls[0]
    assert shape == (H * W, 3) and scene is None and limit == 2


def test_run_aligns_object_cloud_with_up():
    fam = make()                                   # default up [0, -1, 0]
    fam.run(depth=make_depth(), K=K)
    obj = fam.backend.calls[0][3]
    # flat wall at z = 0.5 in the camera; the rotation taking camera -y to +z takes
    # camera +z to aligned +y
    assert np.allclose(obj[:, 1], 0.5, atol=1e-6)
    fam.run(depth=make_depth(), K=K, up=[0, 0, -1])
    # looking straight down: the table 0.5 m ahead of the camera is 0.5 m below it
    assert np.allclose(fam.backend.calls[1][3][:, 2], -0.5, atol=1e-6)


def test_run_object_region_and_scene():
    mask = np.zeros((H, W), dtype=np.int32)
    mask[10:30, 10:30] = 3
    mask[40:42, 40:42] = 5
    fam = make()
    assert fam.run(depth=make_depth(), K=K, mask=mask, object_id=3).ok
    assert fam.run(depth=make_depth(), K=K, mask=mask).ok
    assert fam.run(depth=make_depth(), K=K, mask=mask, object_id=3,
                   collision_detection=False).ok
    calls = [(c[0][0], c[1]) for c in fam.backend.calls]
    assert calls == [(400, (H * W - 400, 3)), (404, (H * W - 404, 3)), (400, None)]


def test_run_drops_colliding_grasps():
    poses = [native_pose(0.3), native_pose(0.4)]
    mask = np.zeros((H, W), dtype=np.int32)
    mask[10:30, 10:30] = 1
    fam = make(poses, [0.9, 0.5], free=[False, True])
    res = fam.run(depth=make_depth(), K=K, mask=mask, object_id=1)
    assert res.ok and [g["score"] for g in res.data["grasps"]] == [0.5]
    fam = make(poses, [0.9, 0.5], free=[False, False])
    res = fam.run(depth=make_depth(), K=K, mask=mask, object_id=1)
    assert res.ok and res.data["count"] == 0 and "collide" in res.message
    # without a scene the flags are ignored
    res = fam.run(depth=make_depth(), K=K)
    assert res.data["count"] == 2


def test_run_too_few_points_is_not_an_error():
    fam = make()
    mask = np.zeros((H, W), dtype=np.int32)
    mask[0:5, 0:5] = 1                              # 25 < MIN_OBJECT_POINTS
    assert 25 < MIN_OBJECT_POINTS
    res = fam.run(depth=make_depth(), K=K, mask=mask, object_id=1)
    assert res.ok and res.data["count"] == 0 and "at least" in res.message
    res = fam.run(depth=make_depth(5.0), K=K)        # beyond depth_trunc
    assert res.ok and res.data["count"] == 0
    assert fam.backend.calls == []


def test_run_no_grasps(tmp_path):
    fam = make(np.zeros((0, 4, 4)), np.zeros(0))
    fam.output_dir = tmp_path
    res = fam.run(depth=make_depth(), K=K)
    assert res.ok and res.data["count"] == 0
    assert np.load(res.files["grasp_array"]).shape == (0, 16)


@pytest.mark.parametrize("kwargs", [
    {"depth": np.zeros((H, W, 3))},
    {"K": np.eye(2)},
    {"mask": np.zeros((H + 1, W))},
    {"max_results": 0},
    {"workspace": [0, -1, 0, 1, 0, 1]},
    {"up": [0, 0, 0]},
])
def test_run_invalid_input(kwargs):
    args = {"depth": make_depth(), "K": K, **kwargs}
    res = make().run(**args)
    assert not res.ok and res.code == ErrorCode.INVALID_INPUT


def test_bad_args_fail_at_construction():
    with pytest.raises(ValueError):
        GraspGenX(up=[0, 0, 0])
    with pytest.raises(ValueError):
        GraspGenX(gripper="")


def test_bad_model_output_is_internal():
    fam = make([native_pose()], [0.5, 0.6], free=[True, True])
    res = fam.run(depth=make_depth(), K=K)
    assert not res.ok and res.code == ErrorCode.INTERNAL


def test_not_loaded():
    fam = GraspGenX()
    res = fam.run(depth=make_depth(), K=K)
    assert not res.ok and res.code == ErrorCode.BACKEND_UNAVAILABLE


def test_prepare_loads_mask_and_up(tmp_path):
    mask = np.zeros((H, W), dtype=np.uint8)
    mask[5:20, 5:20] = 1
    path = tmp_path / "mask.npy"
    np.save(path, mask)
    fam = make()
    inp = fam.prepare({"depth": make_depth(), "K": K, "mask": str(path), "object_id": 1,
                       "up": [0, 0, -1]})
    assert fam.run(**inp).ok
    assert fam.backend.calls[-1][0] == (225, 3)
