"""Grasp and placement tools: shared back-projection, distortion and ``camera_pose`` frames.

Fake backends only (numpy): no torch, GPU or weights. The ``_old_*`` functions are verbatim
copies of the pinhole back-projection the tools used before they moved to
:mod:`hitool.geometry`; without a distortion the new code must give the same bits.
"""

import numpy as np
import pytest

from hitool import geometry as geo
from hitool.families._grasp import build_point_cloud, to_frame
from hitool.families.anygrasp.family_anygrasp import AnyGrasp
from hitool.families.anyplace.family_anyplace import AnyPlace, masked_points
from hitool.families.anyplace.family_anyplace import to_frame as place_to_frame
from hitool.families.contact_graspnet.family_contact_graspnet import ContactGraspNet
from hitool.families.graspgenx.family_graspgenx import GraspGenX, GripperGeometry

H, W = 48, 64
K = np.array([[90.0, 0, 31.3], [0, 95.0, 23.7], [0, 0, 1.0]])
BROWN = {"model": "brown_conrady", "coeffs": [-0.12, 0.05, 0.001, -0.002, 0.0]}


def _old_build_point_cloud(depth, K, image, depth_trunc, workspace, region_mask):
    h, w = depth.shape
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    xmap, ymap = np.meshgrid(np.arange(w), np.arange(h))
    z = depth
    x = (xmap - cx) / fx * z
    y = (ymap - cy) / fy * z
    points = np.stack([x, y, z], axis=-1).astype(np.float32)
    keep = (z > 0) & (z < depth_trunc)
    if workspace is not None:
        xmin, xmax, ymin, ymax, zmin, zmax = workspace
        keep &= ((points[..., 0] >= xmin) & (points[..., 0] <= xmax)
                 & (points[..., 1] >= ymin) & (points[..., 1] <= ymax)
                 & (points[..., 2] >= zmin) & (points[..., 2] <= zmax))
    pts = points[keep]
    colors = None
    if image is not None:
        colors = (image.astype(np.float32) / 255.0)[keep]
    region = region_mask[keep] if region_mask is not None else None
    return pts, colors, region


def _old_masked_points(depth, K, mask, depth_trunc):
    v, u = np.nonzero(mask)
    z = depth[v, u].astype(np.float64)
    keep = np.isfinite(z) & (z > 0) & (z < depth_trunc)
    u, v, z = u[keep], v[keep], z[keep]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    x = (u - cx) / fx * z
    y = (v - cy) / fy * z
    return np.stack([x, y, z], axis=1).astype(np.float32)


def scene(seed=0):
    """A noisy depth image with holes, NaNs, far points and an image and region mask."""
    rng = np.random.default_rng(seed)
    depth = rng.uniform(0.2, 1.4, (H, W)).astype(np.float32)
    depth[rng.random((H, W)) < 0.05] = 0.0
    depth[rng.random((H, W)) < 0.02] = np.nan
    image = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
    region = rng.random((H, W)) < 0.3
    return depth, image, region


def rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


def pose_of(R, t):
    """``[x, y, z, qx, qy, qz, qw]`` of a rotation matrix (trace > -1) and translation."""
    w = np.sqrt(1.0 + np.trace(R)) / 2
    x = (R[2, 1] - R[1, 2]) / (4 * w)
    y = (R[0, 2] - R[2, 0]) / (4 * w)
    z = (R[1, 0] - R[0, 1]) / (4 * w)
    return [*t, x, y, z, w]


# 90 degrees about z, then a translation: the "known pose" of the task
R90 = rot("z", 90)
T90 = np.array([0.4, -0.2, 1.1])
POSE90 = pose_of(R90, T90)
# a camera looking down at a table: 120 degrees about x, then up 0.8 m
RDOWN = rot("x", 120)
TDOWN = np.array([0.5, 0.0, 0.8])
POSEDOWN = pose_of(RDOWN, TDOWN)


def test_pose_helper_roundtrips():
    for R, t, p in ((R90, T90, POSE90), (RDOWN, TDOWN, POSEDOWN)):
        M = geo.pose_matrix(p)
        assert np.allclose(M[:3, :3], R) and np.allclose(M[:3, 3], t)


# --- back-projection: bit-identical without distortion ------------------------------------

@pytest.mark.parametrize("workspace", [None, (-0.3, 0.3, -0.2, 0.25, 0.3, 1.2)])
@pytest.mark.parametrize("with_image", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_build_point_cloud_matches_old_pinhole_bit_for_bit(workspace, with_image, seed):
    depth, image, region = scene(seed)
    img = image if with_image else None
    old = _old_build_point_cloud(depth, K, img, 1.0, workspace, region)
    new = build_point_cloud(depth, K, img, 1.0, workspace, region)
    assert new[0].dtype == old[0].dtype == np.float32
    assert np.array_equal(new[0], old[0])
    assert (new[1] is None) == (old[1] is None)
    if with_image:
        assert np.array_equal(new[1], old[1])
    assert np.array_equal(new[2], old[2])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_masked_points_matches_old_pinhole_bit_for_bit(seed):
    depth, _, region = scene(seed)
    old = _old_masked_points(depth, K, region, 1.0)
    new = masked_points(depth, K, region, 1.0)
    assert new.dtype == np.float32 and np.array_equal(new, old)


def test_explicit_none_distortion_and_zero_coeffs_are_pinhole():
    depth, _, _ = scene()
    base = build_point_cloud(depth, K, None, 1.0, None, None)[0]
    for d in ({"model": "none", "coeffs": []}, {"model": "brown_conrady", "coeffs": [0] * 5}):
        dist = geo.check_distortion(d)
        assert np.array_equal(build_point_cloud(depth, K, None, 1.0, None, None, dist)[0], base)


# --- back-projection: distortion is undone ------------------------------------------------

@pytest.mark.parametrize("dist", [
    BROWN,
    {"model": "inverse_brown_conrady", "coeffs": [0.08, -0.03, 0.001, 0.0005, 0.0]},
    {"model": "kannala_brandt", "coeffs": [0.02, -0.01, 0.003, -0.001]},
])
def test_build_point_cloud_undoes_distortion(dist):
    """Points seen through a distorting lens back-project to where they are."""
    d = geo.check_distortion(dist)
    # ground-truth points on a slanted plane, projected through the distorting lens
    rng = np.random.default_rng(3)
    truth = np.column_stack([rng.uniform(-0.25, 0.25, 400), rng.uniform(-0.18, 0.18, 400),
                             np.zeros(400)])
    truth[:, 2] = 0.7 + 0.3 * truth[:, 0]
    uv, _ = geo.project(truth, K, d)
    # render: put each point's z at its (rounded) pixel; then back-project that pixel and
    # compare with the true ray through the pixel centre (rounding moves the point, so the
    # reference is the ray of the integer pixel, undistorted exactly by the geometry module)
    ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    ok = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    depth = np.zeros((H, W), np.float32)
    depth[vi[ok], ui[ok]] = truth[ok, 2]
    pts, _, _ = build_point_cloud(depth, K, None, 2.0, None, None, d)
    rows, cols = np.nonzero(depth > 0)
    ref = geo.pixel_to_ray(np.column_stack([cols, rows]), K, d) * depth[rows, cols][:, None]
    assert np.allclose(pts, ref, atol=1e-6)
    # and it is not the pinhole answer: the distortion moved the points
    pin, _, _ = build_point_cloud(depth, K, None, 2.0, None, None)
    assert np.max(np.abs(pin - pts)) > 1e-3


def test_undistorted_pixel_of_a_true_point_comes_back_to_it():
    """Exact pixel (not rounded): forward-project a point, back-project at that depth."""
    d = geo.check_distortion(BROWN)
    p = np.array([[0.21, -0.13, 0.9]])
    uv, _ = geo.project(p, K, d)
    back = geo.pixel_to_ray(uv, K, d) * p[:, 2:]
    assert np.allclose(back, p, atol=1e-9)


# --- to_frame ------------------------------------------------------------------------------

def test_grasp_to_frame_identity_and_known_pose():
    raw = [(0.8, [0.1, -0.05, 0.6], rot("x", 30).tolist(), 0.05, 0.02, 0.03)]
    assert to_frame(raw, None) is raw
    same = to_frame(raw, np.eye(4))
    assert np.allclose(same[0][1], raw[0][1]) and np.allclose(same[0][2], raw[0][2])
    out = to_frame(raw, geo.pose_matrix(POSE90))[0]
    # hand computed: Rz(90) maps (x, y, z) -> (-y, x, z)
    assert np.allclose(out[1], [0.05 + 0.4, 0.1 - 0.2, 0.6 + 1.1])
    assert np.allclose(out[2], R90 @ rot("x", 30))
    assert out[0] == 0.8 and out[3:] == (0.05, 0.02, 0.03)


def test_placement_to_frame_conjugates():
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rot("z", 20), [0.1, 0.0, -0.05]
    P = geo.pose_matrix(POSEDOWN)
    TF = place_to_frame(T[None], P)[0]
    p_cam = np.array([0.05, 0.02, 0.7])
    # moving a point in the camera frame then expressing it in `frame` == the reverse order
    lhs = geo.transform(geo.transform(p_cam, T), P)
    rhs = geo.transform(geo.transform(p_cam, P), TF)
    assert np.allclose(lhs, rhs)
    assert place_to_frame(T[None], None) is not None


# --- the tools -----------------------------------------------------------------------------

class GraspBackend:
    """Fake detect_grasps backend for any of the three families (camera-frame output)."""

    def __init__(self, family):
        self.family = family
        self.calls = []

    def __call__(self, *args):
        self.calls.append(args)
        if self.family == "anygrasp":
            return [(0.9, [0.1, -0.05, 0.6], rot("x", 30).tolist(), 0.05, 0.02, 0.03)]
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = rot("x", 30), [0.1, -0.05, 0.6]
        if self.family == "contact_graspnet":
            return pose[None], np.array([0.9]), np.array([0.04])
        return pose[None], np.array([0.9]), np.array([True])


def make_grasp_family(name, tmp_path):
    if name == "anygrasp":
        fam = AnyGrasp(backend=GraspBackend(name))
    elif name == "contact_graspnet":
        fam = ContactGraspNet(backend=GraspBackend(name))
    else:
        fam = GraspGenX(backend=GraspBackend(name), up=[0, -1, 0])
        fam.backend.geometry = GripperGeometry.from_config("franka_panda", {
            "sweep_volume": {"extents": [0.08, 0.018, 0.018], "offset": [0.0, 0.0, 0.1034]}})
    fam.output_dir = tmp_path
    fam.load()
    return fam


GRASP_FAMILIES = ["anygrasp", "contact_graspnet", "graspgenx"]


@pytest.fixture
def depth():
    return np.full((H, W), 0.6, np.float32)


@pytest.mark.parametrize("name", GRASP_FAMILIES)
def test_grasp_tool_declares_camera_params(name):
    cls = {"anygrasp": AnyGrasp, "contact_graspnet": ContactGraspNet,
           "graspgenx": GraspGenX}[name]
    props = cls.spec.input_schema()["properties"]
    assert {"distortion", "camera_pose", "frame"} <= set(props)
    assert cls.spec.input_schema()["required"] == ["depth", "K"]
    assert "grasps" not in cls.spec.frames          # given per call in the result
    assert "camera_pose" in cls.spec.description


@pytest.mark.parametrize("name", GRASP_FAMILIES)
def test_grasp_tool_frames_without_and_with_pose(name, tmp_path, depth):
    fam = make_grasp_family(name, tmp_path)
    cam = fam.run(depth=depth, K=K)
    assert cam.ok, cam.message
    assert cam.frames == {"grasps": "camera", "grasp_array": "camera"}
    g = cam.data["grasps"][0]

    same = fam.run(depth=depth, K=K, camera_pose=[0, 0, 0, 0, 0, 0, 1])
    assert same.frames["grasps"] == "base"
    assert np.allclose(same.data["grasps"][0]["translation"], g["translation"], atol=1e-5)
    assert np.allclose(same.data["grasps"][0]["rotation"], g["rotation"], atol=1e-5)

    res = fam.run(depth=depth, K=K, camera_pose=POSE90, frame="world")
    assert res.ok and res.frames == {"grasps": "world", "grasp_array": "world"}
    out = res.data["grasps"][0]
    t_cam, R_cam = np.array(g["translation"]), np.array(g["rotation"])
    assert np.allclose(out["translation"], R90 @ t_cam + T90, atol=1e-5)
    assert np.allclose(out["rotation"], R90 @ R_cam, atol=1e-5)
    for k in ("score", "width", "height", "depth"):
        assert out[k] == g[k]
    arr = np.load(res.files["grasp_array"])
    assert np.allclose(arr[0, 1:4], out["translation"], atol=1e-5)
    assert np.allclose(arr[0, 4:13].reshape(3, 3), out["rotation"], atol=1e-5)


@pytest.mark.parametrize("name", GRASP_FAMILIES)
def test_grasp_tool_workspace_is_in_the_output_frame(name, tmp_path, depth):
    fam = make_grasp_family(name, tmp_path)
    # camera at z=0.8 looking along base -x... any pose; the depth plane z_cam = 0.6 maps to
    # points whose base z lies in a known band; a workspace around that band keeps them
    P = geo.pose_matrix(POSEDOWN)
    pts = build_point_cloud(depth, K, None, 2.0, None, None)[0]
    zb = geo.transform(pts, P)[:, 2]
    lo, hi = float(zb.min()), float(zb.max())
    keep = fam.run(depth=depth, K=K, camera_pose=POSEDOWN,
                   workspace=[-9, 9, -9, 9, lo - 1e-3, hi + 1e-3])
    drop = fam.run(depth=depth, K=K, camera_pose=POSEDOWN,
                   workspace=[-9, 9, -9, 9, hi + 0.1, hi + 0.2])
    assert keep.ok and keep.data["count"] == 1
    assert drop.ok and drop.data["count"] == 0
    assert drop.frames["grasps"] == "base"


@pytest.mark.parametrize("name", GRASP_FAMILIES)
def test_grasp_tool_distortion_reaches_the_cloud(name, tmp_path, depth):
    fam = make_grasp_family(name, tmp_path)
    fam.run(depth=depth, K=K)
    fam.run(depth=depth, K=K, distortion=BROWN)
    first, second = fam.backend.calls
    pin, dis = first[0], second[0]
    assert pin.shape == dis.shape and not np.allclose(pin, dis)
    d = geo.check_distortion(BROWN)
    if name == "graspgenx":       # the object cloud is rotated by `up`; compare raw clouds
        return
    assert np.allclose(dis, build_point_cloud(depth, K, None, fam.depth_trunc, None, None, d)[0])


@pytest.mark.parametrize("name", GRASP_FAMILIES)
def test_grasp_tool_K_object_distortion(name, tmp_path, depth):
    fam = make_grasp_family(name, tmp_path)
    obj = {"width": W, "height": H, "fx": 90.0, "fy": 95.0, "cx": 31.3, "cy": 23.7, **BROWN}
    inp = fam.prepare({"depth": depth, "K": obj})
    assert np.array_equal(inp["K"], K) and inp["distortion"] == BROWN
    res = fam.run(**inp)
    assert res.ok
    with pytest.raises(ValueError, match="not both"):
        fam.prepare({"depth": depth, "K": obj, "distortion": BROWN})


@pytest.mark.parametrize("name", GRASP_FAMILIES)
@pytest.mark.parametrize("kwargs", [
    {"camera_pose": [0, 0, 0]},
    {"camera_pose": [0, 0, 0, 0, 0, 0, 0]},
    {"camera_pose": [0, 0, 0, 0, 0, 0, 1], "frame": ""},
    {"distortion": {"model": "fisheye9", "coeffs": []}},
])
def test_grasp_tool_rejects_bad_camera_inputs(name, kwargs, tmp_path, depth):
    fam = make_grasp_family(name, tmp_path)
    res = fam.run(depth=depth, K=K, **kwargs)
    assert not res.ok and res.code.value == "INVALID_INPUT"


class PlaceBackend:
    def __init__(self):
        self.calls = []

    def __call__(self, obj, region, n, seed):
        self.calls.append((obj.copy(), region.copy()))
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = rot("z", 20), [0.1, 0.0, -0.05]
        return np.repeat(T[None], n, axis=0)


def place_inputs():
    depth = np.full((H, W), 0.9, np.float32)
    mask = np.zeros((H, W), np.uint8)
    mask[:, : W // 2] = 1
    mask[:, W // 2:] = 2
    return depth, mask


@pytest.fixture
def place(tmp_path):
    f = AnyPlace(backend=PlaceBackend())
    f.output_dir = tmp_path
    f.load()
    return f


def test_placement_declares_camera_params():
    props = AnyPlace.spec.input_schema()["properties"]
    assert {"distortion", "camera_pose", "frame"} <= set(props)
    assert "candidates" not in AnyPlace.spec.frames


def test_placement_frames_without_and_with_pose(place):
    depth, mask = place_inputs()
    common = {"depth": depth, "K": K, "object_mask": mask, "object_id": 1, "region_mask": mask,
                  "region_id": 2, "num_candidates": 2}
    gcam = {"translation": [0.0, 0.0, 0.9], "rotation": rot("x", 30).tolist()}
    cam = place.run(**common, grasp=gcam)
    assert cam.ok and cam.frames == {"candidates": "camera", "transforms": "camera"}

    P = geo.pose_matrix(POSE90)
    gb = {"translation": (R90 @ np.array(gcam["translation"]) + T90).tolist(),
          "rotation": (R90 @ np.array(gcam["rotation"])).tolist()}
    res = place.run(**common, grasp=gb, camera_pose=POSE90)
    assert res.ok and res.frames == {"candidates": "base", "transforms": "base"}
    # the model saw the same camera-frame clouds both times
    (o1, r1), (o2, r2) = place.backend.calls
    assert np.array_equal(o1, o2) and np.array_equal(r1, r2)
    c_cam, c_base = cam.data["candidates"][0], res.data["candidates"][0]
    Tc = np.array(c_cam["transform"])
    assert np.allclose(c_base["transform"], P @ Tc @ geo.invert(P), atol=1e-5)
    # place_grasp: the camera-frame answer moved by P
    pg_cam, pg_base = c_cam["place_grasp"], c_base["place_grasp"]
    assert np.allclose(pg_base["translation"], R90 @ np.array(pg_cam["translation"]) + T90,
                       atol=1e-5)
    assert np.allclose(pg_base["rotation"], R90 @ np.array(pg_cam["rotation"]), atol=1e-5)
    arr = np.load(res.files["transforms"])
    assert np.allclose(arr[0], c_base["transform"], atol=1e-6)


def test_placement_point_clouds_in_frame(place):
    rng = np.random.default_rng(0)
    obj_cam = rng.uniform(-0.05, 0.05, (1100, 3)) + [0, 0, 0.8]
    reg_cam = rng.uniform(-0.2, 0.2, (2000, 3)) + [0, 0.1, 1.0]
    P = geo.pose_matrix(POSEDOWN)
    res = place.run(object_points=geo.transform(obj_cam, P).astype(np.float32),
                    region_points=geo.transform(reg_cam, P).astype(np.float32),
                    camera_pose=POSEDOWN, num_candidates=1)
    assert res.ok and res.frames["candidates"] == "base"
    seen_obj, seen_reg = place.backend.calls[0]
    assert np.allclose(seen_obj, obj_cam, atol=1e-5)
    assert np.allclose(seen_reg, reg_cam, atol=1e-5)


def test_placement_distortion(place):
    depth, mask = place_inputs()
    common = {"depth": depth, "K": K, "object_mask": mask, "object_id": 1, "region_mask": mask,
                  "region_id": 2, "num_candidates": 1}
    place.run(**common)
    place.run(**common, distortion=BROWN)
    (o1, _), (o2, _) = place.backend.calls
    d = geo.check_distortion(BROWN)
    assert not np.allclose(o1, o2)
    assert np.allclose(o2, masked_points(depth, K, mask == 1, 3.0, d))
    assert np.array_equal(o1, masked_points(depth, K, mask == 1, 3.0))
