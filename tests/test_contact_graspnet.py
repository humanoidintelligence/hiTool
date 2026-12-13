"""``detect_grasps`` (Contact-GraspNet) with a fake backend: no torch, GPU or weights."""

import numpy as np
import pytest

from hitool.families.anygrasp.family_anygrasp import AnyGrasp
from hitool.families.base import get_family
from hitool.families.contact_graspnet.family_contact_graspnet import (
    PANDA_BASE_TO_CENTER,
    PANDA_CENTER_TO_TIP,
    PANDA_FINGER_HEIGHT,
    ContactGraspNet,
    to_graspnet,
)
from hitool.result import ErrorCode

H, W = 48, 64
K = np.array([[100.0, 0, 32.0], [0, 100.0, 24.0], [0, 0, 1.0]])


def make_depth(value=0.5):
    return np.full((H, W), value, dtype=np.float32)


def native_pose(tz=0.4):
    """A native Panda pose approaching along camera +z, closing along camera +x."""
    pose = np.eye(4)
    pose[:3, 3] = [0.0, 0.0, tz]
    return pose


class FakeBackend:
    def __init__(self, poses, scores, openings):
        self.out = (np.asarray(poses), np.asarray(scores), np.asarray(openings))
        self.calls = []

    def __call__(self, points, region):
        self.calls.append((points.shape, None if region is None else int(region.sum())))
        return self.out


def make(poses=None, scores=None, openings=None, **args):
    if poses is None:
        poses, scores, openings = [native_pose()], [0.7], [0.04]
    fam = ContactGraspNet(backend=FakeBackend(poses, scores, openings), **args)
    fam.load()
    return fam


def test_registered_and_spec_matches_anygrasp_outputs():
    assert get_family("contact_graspnet") is ContactGraspNet
    spec = ContactGraspNet.spec
    assert spec.name == "detect_grasps"
    assert spec.input_schema()["required"] == ["depth", "K"]
    assert spec.category == "planning"
    assert spec.annotations()["readOnlyHint"] is True
    assert [p.name for p in spec.outputs] == [p.name for p in AnyGrasp.spec.outputs]
    assert spec.frames == AnyGrasp.spec.frames


def test_to_graspnet_reaxes_and_moves_origin_to_grasp_centre():
    (score, t, R, width, height, depth), = to_graspnet([native_pose(0.4)], [0.7], [0.04])
    R = np.asarray(R)
    # GraspNet x (approach) = native z = camera +z; y (closing) = native x = camera +x
    assert np.allclose(R[:, 0], [0, 0, 1]) and np.allclose(R[:, 1], [1, 0, 0])
    assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1.0)
    assert np.allclose(t, [0, 0, 0.4 + PANDA_BASE_TO_CENTER])
    assert (score, width) == (0.7, 0.04)
    assert (height, depth) == (PANDA_FINGER_HEIGHT, PANDA_CENTER_TO_TIP)


def test_to_graspnet_drops_non_finite_and_rejects_length_mismatch():
    bad = native_pose()
    bad[0, 3] = np.nan
    assert len(to_graspnet([native_pose(), bad], [0.5, 0.9], [0.03, 0.03])) == 1
    with pytest.raises(ValueError):
        to_graspnet([native_pose()], [0.5, 0.6], [0.03])


def test_run_sorts_truncates_and_saves(tmp_path):
    poses = [native_pose(0.3), native_pose(0.4), native_pose(0.5)]
    fam = make(poses, [0.2, 0.9, 0.5], [0.01, 0.02, 0.03])
    fam.output_dir = tmp_path
    res = fam.run(depth=make_depth(), K=K, max_results=2)
    assert res.ok
    gs = res.data["grasps"]
    assert res.data["count"] == 2 and [g["score"] for g in gs] == [0.9, 0.5]
    assert set(gs[0]) == {"score", "translation", "rotation", "width", "height", "depth"}
    arr = np.load(res.files["grasp_array"])
    assert arr.shape == (2, 16) and arr.dtype == np.float32
    assert np.isclose(arr[0, 0], 0.9) and np.isclose(arr[0, 13], 0.02)
    assert fam.backend.calls == [((H * W, 3), None)]


def test_run_passes_object_region():
    mask = np.zeros((H, W), dtype=np.int32)
    mask[10:20, 10:20] = 3
    mask[30:32, 30:32] = 5
    fam = make()
    assert fam.run(depth=make_depth(), K=K, mask=mask, object_id=3).ok
    assert fam.run(depth=make_depth(), K=K, mask=mask).ok
    assert [c[1] for c in fam.backend.calls] == [100, 104]


def test_run_empty_object_or_cloud_is_not_an_error():
    fam = make()
    mask = np.zeros((H, W), dtype=np.int32)
    res = fam.run(depth=make_depth(), K=K, mask=mask, object_id=7)
    assert res.ok and res.data["count"] == 0
    res = fam.run(depth=make_depth(5.0), K=K)          # beyond depth_trunc
    assert res.ok and res.data["count"] == 0
    assert fam.backend.calls == []


def test_run_no_grasps(tmp_path):
    fam = make(np.zeros((0, 4, 4)), np.zeros(0), np.zeros(0))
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
])
def test_run_invalid_input(kwargs):
    args = {"depth": make_depth(), "K": K, **kwargs}
    res = make().run(**args)
    assert not res.ok and res.code == ErrorCode.INVALID_INPUT


def test_bad_model_output_is_internal():
    fam = make([native_pose()], [0.5, 0.6], [0.03])
    res = fam.run(depth=make_depth(), K=K)
    assert not res.ok and res.code == ErrorCode.INTERNAL


def test_not_loaded():
    fam = ContactGraspNet()
    res = fam.run(depth=make_depth(), K=K)
    assert not res.ok and res.code == ErrorCode.BACKEND_UNAVAILABLE


def test_prepare_loads_mask_path(tmp_path):
    mask = np.zeros((H, W), dtype=np.uint8)
    mask[5:10, 5:10] = 1
    path = tmp_path / "mask.npy"
    np.save(path, mask)
    fam = make()
    inp = fam.prepare({"depth": make_depth(), "K": K, "mask": str(path), "object_id": 1})
    assert fam.run(**inp).ok
    assert fam.backend.calls[-1][1] == 25
