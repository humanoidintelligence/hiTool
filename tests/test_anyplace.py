"""``predict_placement`` (AnyPlace) with a fake backend: no torch, anyplace, GPU or weights."""

import io

import numpy as np
import pytest

from hitool.families.anyplace.family_anyplace import (
    MIN_POINTS,
    AnyPlace,
    check_grasp,
    masked_points,
    postprocess,
)
from hitool.families.base import get_family

H, W = 60, 80
K = np.array([[100.0, 0, 40.0], [0, 100.0, 30.0], [0, 0, 1.0]])


def rot_z(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def tf(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


class FakeBackend:
    def __init__(self, transforms=None):
        self.transforms = transforms
        self.calls = []

    def __call__(self, object_points, region_points, num_candidates, seed):
        self.calls.append((object_points.shape, region_points.shape, num_candidates, seed))
        if self.transforms is not None:
            return self.transforms
        return np.stack([tf(rot_z(10 * i), [0.0, 0.0, 0.1 * i]) for i in range(num_candidates)])


def cloud(n=MIN_POINTS + 10, z=1.0, seed=0):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-0.05, 0.05, (n, 3)).astype(np.float32)
    pts[:, 2] += z
    return pts


def depth_scene():
    depth = np.full((H, W), 1.0, np.float32)
    mask = np.zeros((H, W), np.uint8)
    mask[:, : W // 2] = 1       # object: left half (2400 px)
    mask[:, W // 2:] = 2        # region: right half
    depth[0, 0] = 0.0           # invalid depth: dropped
    return depth, mask


@pytest.fixture
def fam(tmp_path):
    f = AnyPlace(backend=FakeBackend())
    f.output_dir = tmp_path
    f.load()
    return f


def test_registered_and_spec():
    assert get_family("anyplace") is AnyPlace
    spec = AnyPlace.spec
    assert spec.name == "predict_placement"
    assert spec.input_schema().get("required", []) == []
    assert spec.category == "planning"
    assert spec.annotations()["readOnlyHint"] is True


def test_masked_points_backprojects():
    depth = np.zeros((4, 4), np.float32)
    depth[2, 3] = 2.0
    depth[1, 1] = 5.0          # beyond depth_trunc
    Kd = np.array([[2.0, 0, 1.0], [0, 4.0, 2.0], [0, 0, 1]])
    pts = masked_points(depth, Kd, depth > 0, depth_trunc=3.0)
    np.testing.assert_allclose(pts, [[(3 - 1) / 2 * 2, (2 - 2) / 4 * 2, 2.0]])


def test_postprocess_place_grasp_math():
    T = tf(rot_z(90), [1.0, 2.0, 3.0])
    gt, gR = np.array([0.1, 0.0, 0.0]), rot_z(0)
    cands, arr = postprocess(T[None], 1, (gt, gR))
    assert arr.shape == (1, 4, 4)
    c = cands[0]
    np.testing.assert_allclose(c["translation"], [1, 2, 3])
    np.testing.assert_allclose(c["place_grasp"]["translation"], [1.0, 2.1, 3.0], atol=1e-6)
    np.testing.assert_allclose(c["place_grasp"]["rotation"], rot_z(90), atol=1e-6)
    assert "place_grasp" not in postprocess(T[None], 1, None)[0][0]


@pytest.mark.parametrize("raw", [
    np.eye(4)[None].repeat(2, 0),                         # wrong count
    np.full((1, 4, 4), np.nan),                           # not finite
    tf(np.diag([2.0, 1, 1]), [0, 0, 0])[None],            # not a rotation
    tf(np.diag([1.0, 1, -1]), [0, 0, 0])[None],           # reflection
])
def test_postprocess_rejects_bad_model_output(raw):
    with pytest.raises(RuntimeError):
        postprocess(raw, 1, None)


@pytest.mark.parametrize("bad", [
    [1, 2, 3],
    {"translation": [0, 0, 0]},
    {"translation": [0, 0], "rotation": np.eye(3).tolist()},
    {"translation": [0, 0, 0], "rotation": (2 * np.eye(3)).tolist()},
    {"translation": ["a", 0, 0], "rotation": np.eye(3).tolist()},
])
def test_check_grasp_rejects(bad):
    with pytest.raises(ValueError):
        check_grasp(bad)


def test_run_with_point_clouds(fam, tmp_path):
    obj, region = cloud(), cloud(5000, z=1.5, seed=1)
    grasp = {"translation": [0, 0, 1.0], "rotation": np.eye(3).tolist()}
    res = fam.run(object_points=obj, region_points=region, grasp=grasp, num_candidates=3)
    assert res.ok, res.message
    assert res.data["count"] == 3
    assert res.data["object_points"] == obj.shape[0]
    assert res.data["region_points"] == 5000
    assert all("place_grasp" in c for c in res.data["candidates"])
    arr = np.load(res.files["transforms"])
    assert arr.shape == (3, 4, 4) and arr.dtype == np.float64
    assert res.frames["candidates"] == "camera"
    assert fam.backend.calls == [(obj.shape, (5000, 3), 3, 0)]


def test_run_with_depth_and_masks(fam):
    depth, mask = depth_scene()
    res = fam.run(depth=depth, K=K, object_mask=mask, object_id=1, region_mask=mask,
                  region_id=2)
    assert res.ok, res.message
    assert res.data["object_points"] == H * W // 2 - 1      # one zero-depth pixel dropped
    assert res.data["region_points"] == H * W // 2
    assert res.data["count"] == 5                            # default


def test_annotated_image(fam):
    pytest.importorskip("PIL")
    from PIL import Image

    depth, mask = depth_scene()
    img = np.zeros((H, W, 3), np.uint8)
    res = fam.run(depth=depth, K=K, object_mask=mask == 1, region_mask=mask == 2, image=img,
                  num_candidates=2)
    assert res.ok, res.message
    with Image.open(io.BytesIO(res.images["annotated"])) as out:
        assert out.size == (W, H)
        assert np.asarray(out.convert("RGB")).any()


@pytest.mark.parametrize("kwargs, needle", [
    ({}, "give"),
    ({"object_points": cloud()}, "together"),
    ({"object_points": cloud(), "region_points": cloud(10)}, "at least"),
    ({"object_points": cloud()[:, :2], "region_points": cloud()}, "(N, 3)"),
    ({"object_points": cloud(), "region_points": cloud(), "num_candidates": 0},
     "num_candidates"),
    ({"object_points": cloud(), "region_points": cloud(), "num_candidates": 99},
     "num_candidates"),
    ({"object_points": cloud(), "region_points": cloud(), "grasp": {"translation": [0, 0, 0]}},
     "grasp"),
    ({"object_points": cloud(), "region_points": cloud(),
      "image": np.zeros((4, 4, 3), np.uint8)}, "needs K"),
    ({"object_points": cloud(), "region_points": cloud(), "depth": np.ones((H, W))}, "not both"),
    ({"depth": np.ones((H, W)), "K": np.eye(2), "object_mask": np.ones((H, W)),
      "region_mask": np.ones((H, W))}, "3x3"),
    ({"depth": np.ones((H, W)), "K": K, "object_mask": np.ones((H, 3)),
      "region_mask": np.ones((H, W))}, "does not match"),
    ({"depth": np.ones((H, W)), "K": K, "object_mask": np.zeros((H, W)),
      "region_mask": np.ones((H, W))}, "at least"),
])
def test_invalid_input(fam, kwargs, needle):
    res = fam.run(**kwargs)
    assert not res.ok
    assert res.code == "INVALID_INPUT"
    assert needle in res.message
    assert fam.backend.calls == []


def test_not_loaded():
    res = AnyPlace().run(object_points=cloud(), region_points=cloud())
    assert res.code == "BACKEND_UNAVAILABLE"


def test_real_backend_needs_checkpoint():
    f = AnyPlace(checkpoint="/no/such/model.pth", source_dir="/tmp")
    f.device = "cuda:0"
    with pytest.raises(RuntimeError, match="checkpoint"):
        f.load()
