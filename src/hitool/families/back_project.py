"""``back_project``: pixels to 3D points, from a depth image or by intersecting a plane.

Single frame, stateless, numpy only (:mod:`hitool.geometry`); no model, no GPU. Each pixel is
turned into a camera ray (undistorted with the given lens model) and scaled to the depth read
at that pixel, or cut with a plane. A pixel that gives no point (outside the image, no depth
reading, ray parallel to or pointing away from the plane) is an invalid row, not an error:
its point and depth are NaN (``null`` once the gateway serialises the result to JSON) and
``valid`` is false.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from hitool import geometry as geo
from hitool.families.base import Family, register
from hitool.result import ErrorCode, ToolResult
from hitool.spec import ArraySpec, ParamSpec, ToolSpec

#: Largest ``window`` half-size (a (2w+1)^2 window of at most 41x41 pixels).
MAX_WINDOW = 20


def _check_pixels(value: Any) -> np.ndarray:
    px = np.asarray(value, dtype=np.float64)
    if px.ndim != 2 or px.shape[1] != 2 or px.shape[0] < 1:
        raise ValueError(f"pixels must be [[u, v], ...] with at least one pixel, got shape "
                         f"{tuple(px.shape)}")
    if not np.all(np.isfinite(px)):
        raise ValueError("pixel coordinates must be finite numbers")
    return px


def _check_window(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MAX_WINDOW:
        raise ValueError(f"window must be an integer from 0 to {MAX_WINDOW}, got {value!r}")
    return value


def _check_plane(value: Any) -> np.ndarray:
    plane = np.asarray(value, dtype=np.float64).ravel()
    if plane.shape != (4,) or not np.all(np.isfinite(plane)):
        raise ValueError("plane must be four finite numbers [a, b, c, d] (a*x+b*y+c*z+d=0)")
    norm = float(np.linalg.norm(plane[:3]))
    if norm < 1e-9:
        raise ValueError("plane normal [a, b, c] must not be zero")
    return plane / norm


def depth_at(depth: np.ndarray, pixels: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Depth (z, metres) read at each pixel, and whether the pixel is inside the image.

    The pixel is rounded to the nearest pixel centre. With ``window`` > 0 the value is the
    median of the readings (> 0) in the (2w+1)^2 window around it, clipped to the image.
    NaN where there is no reading or the pixel is outside the image.
    """
    h, w = depth.shape
    iu = np.floor(pixels[:, 0] + 0.5).astype(np.int64)
    iv = np.floor(pixels[:, 1] + 0.5).astype(np.int64)
    inside = (iu >= 0) & (iu < w) & (iv >= 0) & (iv < h)
    z = np.full(len(pixels), np.nan)
    for i in np.nonzero(inside)[0]:
        u, v = iu[i], iv[i]
        if window == 0:
            val = depth[v, u]
            z[i] = val if val > 0 else np.nan
        else:
            patch = depth[max(v - window, 0):v + window + 1, max(u - window, 0):u + window + 1]
            vals = patch[patch > 0]
            z[i] = float(np.median(vals)) if vals.size else np.nan
    return z, inside


@register("back_project")
class BackProject(Family):
    """Pixels to 3D points (CPU, numpy). No ``args``."""

    spec = ToolSpec(
        name="back_project",
        description=(
            "Turn pixels into 3D points. Give pixels [[u, v], ...] and either depth (HxW "
            "metres, registered to the image the pixels come from) or plane [a, b, c, d] "
            "(a*x+b*y+c*z+d=0, e.g. a table top; expressed in `frame` when camera_pose is "
            "given, else in the camera frame), not both. Depth mode reads the depth at the "
            "nearest pixel (window w > 0: the median of the valid readings in a (2w+1)^2 "
            "window, so a pixel on an edge or a hole still gets a value); the depth is z "
            "along the optical axis, not the range along the ray. Plane mode intersects the "
            "pixel's ray with the plane. Returns points (N, 3), valid (N,), depth_used (N, "
            "camera-frame z) and count_valid. A pixel outside the image, with no depth "
            "reading, or whose ray misses the plane (parallel, or the plane is behind the "
            "camera) is not an error: its row is null and valid is false. "
            + geo.CONVENTIONS
        ),
        category="geometry",
        params=(
            ParamSpec("pixels", "array", description="Pixels [[u, v], ...] in the image.",
                      array=ArraySpec(dtype="float64", shape=(None, 2))),
            ParamSpec("depth", "array", required=False,
                      description="Depth image in metres, HxW; 0 or NaN = no reading.",
                      array=ArraySpec(dtype="float64", shape=(None, None))),
            ParamSpec("plane", "array", required=False,
                      description="Plane [a, b, c, d] with a*x+b*y+c*z+d=0, in `frame` if "
                      "camera_pose is given, else in the camera frame.",
                      array=ArraySpec(dtype="float64", shape=(4,))),
            ParamSpec("window", "integer", required=False, default=0,
                      description=f"Depth mode: median over a (2w+1)^2 window (0 to "
                      f"{MAX_WINDOW}; default 0, the pixel itself)."),
            *geo.camera_params(),
        ),
        outputs=(
            ParamSpec("points", "array",
                      description="[[x, y, z], ...] metres, one row per pixel, in `frame` "
                      "with camera_pose else camera; null rows for invalid pixels."),
            ParamSpec("valid", "array", description="Per pixel: true if it gave a point."),
            ParamSpec("depth_used", "array",
                      description="Per pixel: camera-frame z of the point (metres), null if "
                      "invalid."),
            ParamSpec("count_valid", "integer", description="Number of valid points."),
        ),
        frames={"pixels": "image", "depth": "image", "depth_used": "camera"},
    )

    def run(self, pixels: Any, K: Any, depth: Any = None, plane: Any = None, window: Any = 0,
            distortion: Any = None, camera_pose: Any = None, frame: Any = "base") -> ToolResult:
        try:
            if (depth is None) == (plane is None):
                raise ValueError("give exactly one of depth (metres, HxW) or plane [a, b, c, d]")
            pixels = _check_pixels(pixels)
            K = geo.check_K(K)
            dist = geo.check_distortion(distortion)
            T, out_frame = geo.output_frame(camera_pose, frame)
            window = _check_window(window)
            if depth is not None:
                depth = geo.check_depth(depth)
            else:
                plane = _check_plane(plane)
        except ValueError as exc:
            return ToolResult.failure(ErrorCode.INVALID_INPUT, str(exc))

        rays = geo.pixel_to_ray(pixels, K, dist)
        ray_ok = np.isfinite(rays[:, 0])
        reasons: dict[str, int] = {}
        if depth is not None:
            z, inside = depth_at(depth, pixels, window)
            reasons["outside the image"] = int((~inside).sum())
            reasons["no depth reading"] = int((inside & np.isnan(z)).sum())
        else:
            # the plane is given in the output frame; express it in the camera frame
            n, d = plane[:3], plane[3]
            if T is not None:
                R, t = T[:3, :3], T[:3, 3]
                n, d = R.T @ n, float(n @ t + d)
            with np.errstate(all="ignore"):
                denom = rays @ n
                z = -d / denom
            hit = ray_ok & (np.abs(denom) > 1e-9) & (z > 0)
            reasons["ray parallel to or pointing away from the plane"] = int((ray_ok & ~hit).sum())
            z = np.where(hit, z, np.nan)
        reasons["outside the lens model's valid range"] = int((~ray_ok).sum())
        valid = ray_ok & np.isfinite(z)
        z = np.where(valid, z, np.nan)
        points = rays * z[:, None]
        if T is not None:
            points = geo.transform(points, T)
        n_valid = int(valid.sum())
        message = f"{n_valid} of {len(pixels)} pixel(s) back-projected"
        why = [f"{k}: {v}" for k, v in reasons.items() if v]
        if why and n_valid < len(pixels):
            message += " (invalid: " + ", ".join(why) + ")"
        return ToolResult.success(
            message,
            data={"points": points, "valid": valid, "depth_used": z, "count_valid": n_valid},
            frames={"points": out_frame, "depth_used": "camera"},
        )
