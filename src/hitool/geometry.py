"""Camera geometry shared by the geometry tools: pixels <-> rays, poses, depth -> points.

Only numpy. Conventions (the same as the camera intrinsics a robot driver publishes):

- Camera frame: the OpenCV optical frame, x right, y down, z forward, metres.
- Pixels ``(u, v)``: origin at the top-left corner of the image, ``u`` right, ``v`` down,
  pixel centres at integer coordinates. ``K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]``.
- Depth: metres along the optical axis (the point's ``z``), not the range along the ray;
  0 or NaN means no reading.
- Poses ``[x, y, z, qx, qy, qz, qw]``: a translation and a unit quaternion (scalar last)
  giving ``target <- source``, so ``p_target = R @ p_source + t``.

Distortion models and their coefficients (the order of OpenCV and librealsense):

- ``none``: no coefficients.
- ``brown_conrady`` / ``plumb_bob``: OpenCV ``[k1, k2, p1, p2, k3]``. Projection is the
  OpenCV forward model; the inverse iterates to convergence (see :func:`pixel_to_ray`).
- ``inverse_brown_conrady``: RealSense; the same 5 coefficients describe the *undistort*
  direction. Projection and deprojection replicate librealsense 2.55.1
  (``rs2_project_point_to_pixel`` / ``rs2_deproject_pixel_to_point``), which are inverses of
  each other only approximately.
- ``kannala_brandt``: OpenCV fisheye ``[k1, k2, k3, k4]``.

All-zero coefficients behave as ``none``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

#: Distortion model name -> number of coefficients.
DISTORTION_MODELS: dict[str, int] = {
    "none": 0,
    "brown_conrady": 5,
    "plumb_bob": 5,
    "inverse_brown_conrady": 5,
    "kannala_brandt": 4,
}

#: Iteration cap and step tolerance (normalised image units) of the Brown-Conrady and
#: Kannala-Brandt inverses. A pixel that has not converged (residual above
#: :data:`MAX_RESIDUAL` after the cap) gets a NaN ray instead of a wrong one.
MAX_ITERATIONS = 100
STEP_TOL = 1e-14
MAX_RESIDUAL = 1e-9

#: librealsense runs a fixed 10 iterations for ``inverse_brown_conrady``; replicated as is.
RS_ITERATIONS = 10


@dataclass(frozen=True)
class Distortion:
    """A lens distortion model and its coefficients (see the module docstring)."""

    model: str = "none"
    coeffs: tuple[float, ...] = ()

    @property
    def is_none(self) -> bool:
        return self.model == "none" or not any(self.coeffs)


NO_DISTORTION = Distortion()


# --- validation ---------------------------------------------------------------------------


def _numeric(value: Any, name: str) -> np.ndarray:
    try:
        arr = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}: not an array: {exc}") from None
    if arr.dtype.kind not in "biuf":
        raise ValueError(f"{name} must be numeric, got dtype {arr.dtype}")
    return arr.astype(np.float64)


def check_K(value: Any) -> np.ndarray:
    """``K`` as a float64 3x3 ``[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]``; raises ``ValueError``.

    The zero entries and the bottom row are checked, so a transposed ``K`` (``cx, cy`` in
    the bottom row) is rejected instead of silently giving wrong points.
    """
    K = _numeric(value, "K")
    if K.shape != (3, 3):
        raise ValueError(f"K must be a 3x3 intrinsics matrix, got shape {tuple(K.shape)}")
    if not np.all(np.isfinite(K)):
        raise ValueError("K must hold finite numbers")
    if K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError("K must have positive focal lengths fx=K[0,0], fy=K[1,1]")
    if K[0, 1] != 0 or K[1, 0] != 0 or K[2, 0] != 0 or K[2, 1] != 0 or K[2, 2] != 1:
        raise ValueError("K must be [[fx, 0, cx], [0, fy, cy], [0, 0, 1]] (no skew; is it "
                         "transposed?)")
    return K


#: Keys of a camera intrinsics object (hiRobot ``CameraIntrinsics``).
INTRINSICS_KEYS = ("width", "height", "fx", "fy", "cx", "cy", "model", "coeffs")


def intrinsics_from(value: Any, image_size: tuple[int, int] | None = None,
                    distortion: Any = None) -> tuple[np.ndarray, Distortion]:
    """``(K, distortion)`` from a ``K`` argument and the separate ``distortion`` argument.

    ``value`` is a 3x3 ``K`` (checked by :func:`check_K`; the distortion then comes from
    ``distortion``) or an intrinsics object ``{width, height, fx, fy, cx, cy, model?,
    coeffs?}`` (the hiRobot ``CameraIntrinsics`` fields; ``model``/``coeffs`` give the
    distortion). An object together with a ``distortion`` argument is rejected (two sources).
    ``image_size`` is ``(width, height)`` of the image the intrinsics are used with; an
    object whose ``width``/``height`` differ is rejected. Raises ``ValueError``.
    """
    if not isinstance(value, dict):
        return check_K(value), check_distortion(distortion)
    extra = sorted(set(value) - set(INTRINSICS_KEYS))
    if extra:
        raise ValueError(f"K: unknown key(s) {extra} in the intrinsics object; give "
                         "{width, height, fx, fy, cx, cy, model?, coeffs?}")
    missing = [k for k in INTRINSICS_KEYS[:6] if value.get(k) is None]
    if missing:
        raise ValueError(f"K: the intrinsics object needs {missing}")
    if distortion is not None:
        raise ValueError("give the distortion either in the K object (model, coeffs) or as "
                         "the distortion parameter, not both")
    try:
        w, h = value["width"], value["height"]
        if isinstance(w, bool) or isinstance(h, bool) or int(w) != w or int(h) != h:
            raise ValueError
        w, h = int(w), int(h)
        fx, fy, cx, cy = (float(value[k]) for k in ("fx", "fy", "cx", "cy"))
    except (TypeError, ValueError):
        raise ValueError("K: the intrinsics object needs integer width, height and numbers "
                         "fx, fy, cx, cy") from None
    if w <= 0 or h <= 0:
        raise ValueError(f"K: width and height must be positive, got {w}x{h}")
    if image_size is not None and (int(image_size[0]), int(image_size[1])) != (w, h):
        raise ValueError(f"K is for a {w}x{h} image but the image is "
                         f"{int(image_size[0])}x{int(image_size[1])}")
    K = check_K([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    dist = check_distortion({"model": value.get("model") or "none",
                             "coeffs": value.get("coeffs") or ()})
    return K, dist


def check_distortion(value: Any) -> Distortion:
    """A :class:`Distortion` from ``{model, coeffs}`` (or ``None`` for no distortion).

    Raises ``ValueError`` for an unknown model, a wrong coefficient count or non-finite
    coefficients. ``none`` accepts no coefficients or all zeros.
    """
    if value is None:
        return NO_DISTORTION
    if isinstance(value, Distortion):
        model, coeffs = value.model, value.coeffs
    elif isinstance(value, dict):
        extra = sorted(set(value) - {"model", "coeffs"})
        if extra:
            raise ValueError(f"distortion: unknown key(s) {extra}; give {{model, coeffs}}")
        model, coeffs = value.get("model", "none"), value.get("coeffs") or ()
    else:
        raise ValueError(f"distortion must be an object {{model, coeffs}}, got {value!r}")  # noqa: TRY004
    if model not in DISTORTION_MODELS:
        raise ValueError(f"distortion: unknown model {model!r}; use one of "
                         f"{list(DISTORTION_MODELS)}")
    c = _numeric(coeffs, "distortion coeffs").ravel()
    if not np.all(np.isfinite(c)):
        raise ValueError("distortion coeffs must be finite numbers")
    n = DISTORTION_MODELS[model]
    if model == "none":
        if np.any(c != 0):
            raise ValueError("distortion model 'none' takes no coefficients")
        return NO_DISTORTION
    if c.size != n:
        raise ValueError(f"distortion model {model!r} takes {n} coefficients, got {c.size}")
    return Distortion(model, tuple(float(x) for x in c))


def check_depth(value: Any) -> np.ndarray:
    """Depth as float64 ``HxW`` metres with 0 for no reading (NaN becomes 0).

    Raises ``ValueError`` for a non-2D or empty array, infinite or negative values.
    """
    depth = _numeric(value, "depth")
    if depth.ndim != 2 or depth.size == 0:
        raise ValueError(f"depth must be a 2D HxW array in metres, got shape {tuple(depth.shape)}")
    if np.any(np.isinf(depth)):
        raise ValueError("depth holds infinite values; use 0 or NaN for no reading")
    depth = np.nan_to_num(depth, nan=0.0)
    if np.any(depth < 0):
        raise ValueError("depth holds negative values; depth is metres along z, 0 = no reading")
    return depth


def resolve_region(mask: np.ndarray, depth_shape: tuple[int, int], object_id: int | None
                   ) -> np.ndarray:
    """A per-pixel bool mask the size of the depth image, from a segmentation ``mask``.

    With ``object_id`` the region is ``mask == object_id``; otherwise every labelled (nonzero,
    or ``True``) pixel. Raises ``ValueError`` if the mask shape does not match the depth image.
    """
    m = np.asarray(mask)
    if m.shape != depth_shape:
        raise ValueError(
            f"mask shape {tuple(m.shape)} does not match depth {depth_shape}")
    if object_id is not None:
        return m == object_id
    return m.astype(bool) if m.dtype == bool else m != 0


# --- poses --------------------------------------------------------------------------------


def pose_matrix(pose: Any) -> np.ndarray:
    """The 4x4 transform of a pose ``[x, y, z, qx, qy, qz, qw]`` (``target <- source``).

    The quaternion is normalised; one with norm below 1e-6 is rejected (``ValueError``).
    """
    p = _numeric(pose, "pose").ravel()
    if p.shape != (7,):
        raise ValueError(f"pose must be [x, y, z, qx, qy, qz, qw], got {p.size} values")
    if not np.all(np.isfinite(p)):
        raise ValueError("pose must hold finite numbers")
    norm = float(np.linalg.norm(p[3:]))
    if norm < 1e-6:
        raise ValueError("pose quaternion [qx, qy, qz, qw] has (near) zero norm")
    x, y, z, w = p[3:] / norm
    T = np.eye(4)
    T[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    T[:3, 3] = p[:3]
    return T


def invert(T: np.ndarray) -> np.ndarray:
    """Inverse of a rigid 4x4 transform."""
    R, t = T[:3, :3], T[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def transform(points: Any, T: np.ndarray) -> np.ndarray:
    """Apply the 4x4 transform ``T`` to ``(N, 3)`` points (NaN rows stay NaN)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return pts @ T[:3, :3].T + T[:3, 3]


# --- distortion ---------------------------------------------------------------------------


def _distort(x: np.ndarray, y: np.ndarray, d: Distortion) -> tuple[np.ndarray, np.ndarray]:
    """Normalised undistorted ``(x, y)`` (``X/Z, Y/Z``) to normalised distorted coordinates."""
    if d.is_none:
        return x, y
    c = d.coeffs
    if d.model in ("brown_conrady", "plumb_bob"):
        k1, k2, p1, p2, k3 = c
        r2 = x * x + y * y
        f = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        return (x * f + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
                y * f + 2 * p2 * x * y + p1 * (r2 + 2 * y * y))
    if d.model == "inverse_brown_conrady":
        # librealsense: the tangential terms use the radially scaled x, y but the unscaled r2
        k1, k2, p1, p2, k3 = c
        r2 = x * x + y * y
        f = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        xs, ys = x * f, y * f
        return (xs + 2 * p1 * xs * ys + p2 * (r2 + 2 * xs * xs),
                ys + 2 * p2 * xs * ys + p1 * (r2 + 2 * ys * ys))
    if d.model == "kannala_brandt":
        k1, k2, k3, k4 = c
        r = np.maximum(np.hypot(x, y), np.finfo(np.float64).eps)
        theta = np.arctan(r)
        t2 = theta * theta
        rd = theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
        s = rd / r
        return x * s, y * s
    raise ValueError(f"unknown distortion model {d.model!r}")


def _undistort(xd: np.ndarray, yd: np.ndarray, d: Distortion
               ) -> tuple[np.ndarray, np.ndarray]:
    """Normalised distorted coordinates to undistorted ``(x, y)``; NaN where it fails."""
    if d.is_none:
        return xd, yd
    c = d.coeffs
    with np.errstate(all="ignore"):
        if d.model == "inverse_brown_conrady":
            # librealsense rs2_deproject_pixel_to_point, 10 fixed iterations
            k1, k2, p1, p2, k3 = c
            x, y = xd.copy(), yd.copy()
            for _ in range(RS_ITERATIONS):
                r2 = x * x + y * y
                icdist = 1 / (1 + ((k3 * r2 + k2) * r2 + k1) * r2)
                xq, yq = x / icdist, y / icdist
                dx = 2 * p1 * xq * yq + p2 * (r2 + 2 * xq * xq)
                dy = 2 * p2 * xq * yq + p1 * (r2 + 2 * yq * yq)
                x, y = (xd - dx) * icdist, (yd - dy) * icdist
            return x, y
        if d.model in ("brown_conrady", "plumb_bob"):
            # the OpenCV / librealsense fixed-point inverse, run to convergence
            k1, k2, p1, p2, k3 = c
            x, y = xd.copy(), yd.copy()
            for _ in range(MAX_ITERATIONS):
                r2 = x * x + y * y
                icdist = 1 / (1 + ((k3 * r2 + k2) * r2 + k1) * r2)
                dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
                dy = 2 * p2 * x * y + p1 * (r2 + 2 * y * y)
                xn, yn = (xd - dx) * icdist, (yd - dy) * icdist
                step = np.nanmax(np.abs(np.concatenate([xn - x, yn - y]))) if xn.size else 0.0
                x, y = xn, yn
                if not step > STEP_TOL:
                    break
            return _check_inverse(x, y, xd, yd, d)
        if d.model == "kannala_brandt":
            # Newton on theta for rd = theta * (1 + k1 t^2 + k2 t^4 + k3 t^6 + k4 t^8)
            k1, k2, k3, k4 = c
            rd = np.maximum(np.hypot(xd, yd), np.finfo(np.float64).eps)
            theta = rd.copy()
            for _ in range(MAX_ITERATIONS):
                t2 = theta * theta
                f = theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - rd
                df = 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + 9 * t2 * k4)))
                step = f / df
                theta = theta - step
                worst = np.nanmax(np.abs(step)) if step.size else 0.0
                if not worst > STEP_TOL:
                    break
            theta = np.where((theta >= 0) & (theta < math.pi / 2), theta, np.nan)
            s = np.tan(theta) / rd
            return _check_inverse(xd * s, yd * s, xd, yd, d)
    raise ValueError(f"unknown distortion model {d.model!r}")


def _check_inverse(x: np.ndarray, y: np.ndarray, xd: np.ndarray, yd: np.ndarray,
                   d: Distortion) -> tuple[np.ndarray, np.ndarray]:
    """NaN out the points whose undistorted ``(x, y)`` does not distort back to ``(xd, yd)``."""
    rx, ry = _distort(x, y, d)
    bad = ~(np.hypot(rx - xd, ry - yd) <= MAX_RESIDUAL)
    return np.where(bad, np.nan, x), np.where(bad, np.nan, y)


def pixel_to_ray(uv: Any, K: np.ndarray, distortion: Distortion = NO_DISTORTION) -> np.ndarray:
    """Undistorted camera-frame directions ``(N, 3)`` with ``z = 1`` for pixels ``(N, 2)``.

    A pixel whose undistortion does not converge (outside the model's valid range) gets a
    NaN row. ``inverse_brown_conrady`` runs librealsense's fixed 10 iterations and is never
    NaN. The Brown-Conrady and Kannala-Brandt inverses iterate until the step falls below
    :data:`STEP_TOL` (at most :data:`MAX_ITERATIONS` times) and are then checked by
    distorting back (residual at most :data:`MAX_RESIDUAL` in normalised units).
    """
    p = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    xd = (p[:, 0] - K[0, 2]) / K[0, 0]
    yd = (p[:, 1] - K[1, 2]) / K[1, 1]
    x, y = _undistort(xd, yd, distortion)
    return np.stack([x, y, np.where(np.isnan(x), np.nan, 1.0)], axis=1)


def project(points: Any, K: np.ndarray, distortion: Distortion = NO_DISTORTION
            ) -> tuple[np.ndarray, np.ndarray]:
    """Pixels ``(N, 2)`` of camera-frame points ``(N, 3)``, and ``in_front`` (``z > 0``).

    A point with ``z <= 0`` is behind the camera: its pixel row is NaN.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    z = pts[:, 2]
    in_front = z > 0
    with np.errstate(all="ignore"):
        zs = np.where(in_front, z, np.nan)
        x, y = _distort(pts[:, 0] / zs, pts[:, 1] / zs, distortion)
    uv = np.stack([x * K[0, 0] + K[0, 2], y * K[1, 1] + K[1, 2]], axis=1)
    return uv, in_front


def depth_to_points(depth: np.ndarray, K: np.ndarray, distortion: Distortion = NO_DISTORTION,
                    mask: np.ndarray | None = None, depth_min: float = 0.0,
                    depth_max: float = math.inf) -> tuple[np.ndarray, np.ndarray]:
    """Back-project every depth pixel (optionally only those in ``mask``) to camera points.

    Keeps pixels with a reading (``z > 0``) and ``depth_min <= z <= depth_max`` whose ray is
    finite. Returns the points ``(N, 3)`` (camera frame, metres) and their pixels ``(N, 2)``
    as integer ``[u, v]`` (column, row).
    """
    keep = (depth > 0) & (depth >= depth_min) & (depth <= depth_max)
    if mask is not None:
        keep &= mask
    rows, cols = np.nonzero(keep)
    uv = np.stack([cols, rows], axis=1)
    rays = pixel_to_ray(uv, K, distortion)
    pts = rays * depth[rows, cols][:, None]
    ok = np.all(np.isfinite(pts), axis=1)
    return pts[ok], uv[ok]


# --- shared tool parameters ---------------------------------------------------------------

#: The camera conventions every geometry tool states in its description.
CONVENTIONS = (
    "Camera frame: OpenCV optical frame (x right, y down, z forward, metres). Pixels [u, v]: "
    "origin at the top-left corner, u right, v down, integer pixel centres. K is "
    "[[fx,0,cx],[0,fy,cy],[0,0,1]] for this image's resolution. camera_pose is "
    "[x, y, z, qx, qy, qz, qw] (quaternion scalar last), the pose of the camera in `frame` "
    "(target <- camera) at the moment the image was taken; a stale pose on a moving head or "
    "wrist camera gives a wrong answer without any error. Without camera_pose, 3D values are "
    "in the camera frame; with it, in `frame`, and the result's frames say which. Invalid "
    "rows are NaN in arrays (null in JSON), with a matching `valid` flag."
)


#: Description of a ``K`` parameter (see :func:`k_param`).
K_DESCRIPTION = (
    "Camera intrinsics for this image's resolution: a 3x3 matrix [[fx,0,cx],[0,fy,cy],[0,0,1]] "
    "(nested list, .npy path or base64 .npy), or an object {width, height, fx, fy, cx, cy, "
    "model?, coeffs?} as hiRobot describe_robot gives it (model/coeffs: the distortion).")


def k_param(required: bool = True, description: str = K_DESCRIPTION) -> Any:
    """The ``K`` input: a 3x3 matrix or an intrinsics object (``intrinsics`` param type)."""
    from hitool.spec import ParamSpec

    return ParamSpec("K", "intrinsics", required=required, description=description)


def camera_params() -> tuple[Any, ...]:
    """The ``K``, ``distortion``, ``camera_pose`` and ``frame`` inputs of a geometry tool."""
    from hitool.spec import ArraySpec, ParamSpec

    return (
        k_param(),
        ParamSpec("distortion", "object", required=False,
                  description="Lens distortion {model, coeffs} when K is a 3x3 matrix (with a K "
                  "object, put model and coeffs in it instead): model none (no coeffs), "
                  "brown_conrady or plumb_bob (OpenCV [k1,k2,p1,p2,k3]), "
                  "inverse_brown_conrady (RealSense, 5 coeffs), kannala_brandt (OpenCV "
                  "fisheye [k1,k2,k3,k4]). Omit for an undistorted image."),
        ParamSpec("camera_pose", "array", required=False,
                  description="Camera pose in `frame` [x, y, z, qx, qy, qz, qw] (target <- "
                  "camera) when the image was taken. Omit to work in the camera frame.",
                  array=ArraySpec(dtype="float64", shape=(7,))),
        ParamSpec("frame", "string", required=False, default="base",
                  description="Name of the frame camera_pose is expressed in (default base)."),
    )


def output_frame(camera_pose: Any, frame: Any) -> tuple[np.ndarray | None, str]:
    """``(T_frame_camera or None, frame name)`` for a tool's 3D values; raises ``ValueError``."""
    if camera_pose is None:
        return None, "camera"
    if not isinstance(frame, str) or not frame.strip():
        raise ValueError(f"frame must be a non-empty string, got {frame!r}")
    return pose_matrix(camera_pose), frame
