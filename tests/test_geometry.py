"""``hitool.geometry``: camera models, poses and depth back-projection (numpy only)."""

import math

import numpy as np
import pytest

from hitool import geometry as geo

K = np.array([[600.0, 0.0, 319.5], [0.0, 580.0, 239.5], [0.0, 0.0, 1.0]])
W, H = 640, 480
MODELS = {
    "none": [],
    "brown_conrady": [0.1, -0.25, 0.001, -0.0005, 0.1],
    "plumb_bob": [0.1, -0.25, 0.001, -0.0005, 0.1],
    "inverse_brown_conrady": [0.1, -0.25, 0.001, -0.0005, 0.1],
    "kannala_brandt": [0.05, -0.01, 0.002, -0.0005],
}


def grid_pixels(n=21):
    u, v = np.meshgrid(np.linspace(0, W - 1, n), np.linspace(0, H - 1, n))
    return np.stack([u.ravel(), v.ravel()], axis=1)


@pytest.mark.parametrize("model", list(MODELS))
def test_pixel_ray_pixel_round_trip(model):
    d = geo.check_distortion({"model": model, "coeffs": MODELS[model]})
    uv = grid_pixels()
    rays = geo.pixel_to_ray(uv, K, d)
    assert np.all(np.isfinite(rays)) and np.allclose(rays[:, 2], 1.0)
    back, in_front = geo.project(rays * 1.7, K, d)
    assert in_front.all()
    assert np.abs(back - uv).max() < 1e-4


@pytest.mark.parametrize("model", list(MODELS))
def test_point_pixel_point_round_trip(model):
    d = geo.check_distortion({"model": model, "coeffs": MODELS[model]})
    pts = np.random.default_rng(1).uniform([-0.5, -0.4, 0.5], [0.5, 0.4, 2.0], (500, 3))
    uv, _ = geo.project(pts, K, d)
    back = geo.pixel_to_ray(uv, K, d) * pts[:, 2:3]
    assert np.abs(back - pts).max() < 1e-6


def test_distortion_moves_pixels():
    # a sanity check that the models are not silently pinhole
    p = np.array([[0.3, 0.2, 1.0]])
    pin, _ = geo.project(p, K)
    for model in ("brown_conrady", "inverse_brown_conrady", "kannala_brandt"):
        d = geo.check_distortion({"model": model, "coeffs": MODELS[model]})
        uv, _ = geo.project(p, K, d)
        assert np.abs(uv - pin).max() > 1.0, model


def test_inverse_brown_conrady_matches_librealsense_formula():
    # rs2_project_point_to_pixel: tangential terms on the radially scaled x, y, unscaled r2
    k1, k2, p1, p2, k3 = MODELS["inverse_brown_conrady"]
    X, Y, Z = 0.3, -0.2, 1.5
    x, y = X / Z, Y / Z
    r2 = x * x + y * y
    f = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    x, y = x * f, y * f
    dx = x + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    dy = y + 2 * p2 * x * y + p1 * (r2 + 2 * y * y)
    d = geo.check_distortion({"model": "inverse_brown_conrady", "coeffs": [k1, k2, p1, p2, k3]})
    uv, _ = geo.project([[X, Y, Z]], K, d)
    assert np.allclose(uv[0], [dx * K[0, 0] + K[0, 2], dy * K[1, 1] + K[1, 2]], atol=1e-9)


def test_pinhole_known_pixel_to_known_point():
    d = geo.check_distortion(None)
    # pixel (cx + fx * 0.25, cy - fy * 0.1) at depth 2 m is (0.5, -0.2, 2.0)
    ray = geo.pixel_to_ray([[319.5 + 150.0, 239.5 - 58.0]], K, d)
    assert np.allclose(ray[0] * 2.0, [0.5, -0.2, 2.0])
    uv, front = geo.project([[0.5, -0.2, 2.0]], K, d)
    assert np.allclose(uv[0], [469.5, 181.5]) and front[0]


@pytest.mark.parametrize("model", ["brown_conrady", "inverse_brown_conrady", "kannala_brandt"])
def test_all_zero_coeffs_equal_none(model):
    n = geo.DISTORTION_MODELS[model]
    d = geo.check_distortion({"model": model, "coeffs": [0.0] * n})
    uv = grid_pixels(7)
    assert np.allclose(geo.pixel_to_ray(uv, K, d), geo.pixel_to_ray(uv, K, geo.NO_DISTORTION))
    pts = np.array([[0.1, 0.2, 1.0], [-0.3, 0.1, 2.0]])
    assert np.allclose(geo.project(pts, K, d)[0], geo.project(pts, K)[0])


def test_behind_camera_is_nan_and_not_in_front():
    uv, front = geo.project([[0.0, 0.0, -1.0], [0.0, 0.0, 0.0], [0.1, 0.1, 1.0]], K)
    assert front.tolist() == [False, False, True]
    assert np.isnan(uv[:2]).all() and np.isfinite(uv[2]).all()


def test_kannala_brandt_far_outside_valid_range_is_nan():
    # a fisheye with a strongly negative k1: rd(theta) turns over, so a pixel past the
    # maximum has no inverse; it must come back NaN, not a wrong ray
    d = geo.check_distortion({"model": "kannala_brandt", "coeffs": [-0.5, 0, 0, 0]})
    ray = geo.pixel_to_ray([[319.5 + 600 * 5.0, 239.5]], K, d)
    assert np.isnan(ray).all()


@pytest.mark.parametrize("bad, match", [
    ({"model": "fisheye", "coeffs": [0] * 4}, "unknown model"),
    ({"model": "brown_conrady", "coeffs": [0.1] * 4}, "takes 5"),
    ({"model": "kannala_brandt", "coeffs": [0.1] * 5}, "takes 4"),
    ({"model": "none", "coeffs": [0.1]}, "no coefficients"),
    ({"model": "brown_conrady", "coeffs": [0.1, 0, 0, 0, float("nan")]}, "finite"),
    ({"model": "none", "extra": 1}, "unknown key"),
    ([0.1, 0.2], "object"),
])
def test_check_distortion_rejects(bad, match):
    with pytest.raises(ValueError, match=match):
        geo.check_distortion(bad)


def test_check_distortion_none_forms():
    assert geo.check_distortion(None).is_none
    assert geo.check_distortion({"model": "none"}).is_none
    assert geo.check_distortion({"model": "none", "coeffs": [0, 0, 0, 0, 0]}).is_none


@pytest.mark.parametrize("bad, match", [
    (np.eye(2), "3x3"),
    (K.T, "transposed"),
    ([[0, 0, 1], [0, 1, 1], [0, 0, 1]], "positive focal"),
    ([[1, 0, float("nan")], [0, 1, 1], [0, 0, 1]], "finite"),
])
def test_check_K_rejects(bad, match):
    with pytest.raises(ValueError, match=match):
        geo.check_K(bad)


def test_check_depth():
    d = geo.check_depth([[1.0, float("nan")], [0.0, 2.0]])
    assert d.tolist() == [[1.0, 0.0], [0.0, 2.0]]
    for bad, match in (([1.0, 2.0], "2D"), ([[float("inf")]], "infinite"),
                       ([[-1.0]], "negative")):
        with pytest.raises(ValueError, match=match):
            geo.check_depth(bad)


def test_pose_matrix_90_degree_yaw():
    s = math.sqrt(0.5)
    T = geo.pose_matrix([1.0, 2.0, 3.0, 0.0, 0.0, s, s])   # +90 deg about z
    R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.allclose(T[:3, :3], R) and np.allclose(T[:3, 3], [1, 2, 3])
    assert np.allclose(geo.transform([[1.0, 0.0, 0.0]], T), [[1.0, 3.0, 3.0]])


def test_pose_matrix_normalises_and_rejects():
    assert np.allclose(geo.pose_matrix([0, 0, 0, 0, 0, 0, 5.0]), np.eye(4))
    for bad, match in (([0] * 6, "got 6 values"), ([0, 0, 0, 0, 0, 0, 1e-9], "zero norm"),
                       ([0, 0, float("nan"), 0, 0, 0, 1], "finite")):
        with pytest.raises(ValueError, match=match):
            geo.pose_matrix(bad)


def test_transform_inverse_round_trip():
    T = geo.pose_matrix([0.3, -0.2, 1.1, 0.1, 0.7, -0.2, 0.6])
    pts = np.random.default_rng(2).normal(size=(50, 3))
    back = geo.transform(geo.transform(pts, T), geo.invert(T))
    assert np.allclose(back, pts)
    assert np.allclose(geo.invert(T) @ T, np.eye(4))


def test_depth_to_points_filters_and_indexes():
    depth = np.zeros((4, 5))
    depth[1, 2] = 1.0
    depth[3, 4] = 20.0                       # beyond depth_max
    depth[0, 0] = 0.01                       # nearer than depth_min
    mask = np.ones((4, 5), bool)
    pts, uv = geo.depth_to_points(depth, np.array([[2.0, 0, 2], [0, 2.0, 1.5], [0, 0, 1]]),
                                  mask=mask, depth_min=0.05, depth_max=10.0)
    assert uv.tolist() == [[2, 1]]
    assert np.allclose(pts, [[0.0, -0.25, 1.0]])
    mask[1, 2] = False
    pts, _ = geo.depth_to_points(depth, K, mask=mask, depth_min=0.05, depth_max=10.0)
    assert pts.shape == (0, 3)


K_OBJ = {"width": W, "height": H, "fx": 600.0, "fy": 580.0, "cx": 319.5, "cy": 239.5}


def test_intrinsics_from_matrix_and_object():
    Km, dm = geo.intrinsics_from(K.tolist())
    Ko, do = geo.intrinsics_from(K_OBJ, image_size=(W, H))
    assert np.array_equal(Km, K) and np.array_equal(Ko, K)
    assert dm.is_none and do.is_none
    coeffs = MODELS["brown_conrady"]
    _, d = geo.intrinsics_from({**K_OBJ, "model": "brown_conrady", "coeffs": coeffs})
    assert d == geo.Distortion("brown_conrady", tuple(coeffs))
    # with a matrix, the distortion comes from the separate argument
    _, d = geo.intrinsics_from(K, distortion={"model": "kannala_brandt",
                                              "coeffs": MODELS["kannala_brandt"]})
    assert d.model == "kannala_brandt"


@pytest.mark.parametrize("value, kwargs, match", [
    (K_OBJ, {"distortion": {"model": "none"}}, "not both"),
    (K_OBJ, {"image_size": (320, 240)}, "640x480 image but the image is 320x240"),
    ({**K_OBJ, "skew": 0}, {}, "unknown key"),
    ({k: v for k, v in K_OBJ.items() if k != "fx"}, {}, "needs"),
    ({**K_OBJ, "width": 6.5}, {}, "integer width"),
    ({**K_OBJ, "fx": -1.0}, {}, "positive focal"),
    ({**K_OBJ, "model": "brown_conrady", "coeffs": [0.1]}, {}, "takes 5 coefficients"),
])
def test_intrinsics_from_rejects(value, kwargs, match):
    with pytest.raises(ValueError, match=match):
        geo.intrinsics_from(value, **kwargs)


def test_K_param_accepts_matrix_or_object():
    schema = geo.k_param().json_schema()
    assert [s["type"] for s in schema["anyOf"]] == ["array", "string", "object"]
    assert schema["anyOf"][2]["required"] == ["width", "height", "fx", "fy", "cx", "cy"]
