"""Helpers shared by the grasp and placement families.

Used by the ``detect_grasps`` backends (``anygrasp``, ``contact_graspnet``, ``graspgenx``)
and by ``predict_placement`` (``anyplace``): input checks for depth, ``K``, workspace and
``max_results``; the back-projection the grasp backends feed their models (through
:func:`hitool.geometry.depth_to_points`, so a lens distortion is undone); moving results to
the ``camera_pose`` frame; sorting a backend's raw grasps into result dicts and the
``[count, 16]`` array; and the GraspNet gripper-frame convention. Plain numpy, no model; this
module is not a family.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from hitool import geometry as geo
from hitool.geometry import K_DESCRIPTION, intrinsics_from

#: Smallest depth side (px) the tool accepts, so a stray 1xN or 3xN array is rejected up
#: front rather than failing deep in point-cloud construction.
MIN_DEPTH_SIDE = 4

#: Columns: GraspNet x (approach) = native z, GraspNet y (closing) = native x,
#: GraspNet z = native y. The native frame is the one Contact-GraspNet and GraspGenX predict in
#: (approach along z, closing along x); every ``detect_grasps`` backend returns GraspNet axes.
NATIVE_TO_GRASPNET = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])


def check_array(value: Any, name: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a numeric array, got dtype {arr.dtype}")
    return arr


#: ``K`` of the grasp and placement tools (the distortion is undone when back-projecting).
K_GRASP_DESCRIPTION = K_DESCRIPTION

#: What ``camera_pose`` does to a grasp or placement tool, appended to its description.
FRAME_NOTE = (
    "Frames: without camera_pose every 3D input and output is in the camera frame (OpenCV "
    "optical frame: origin at the camera, x right, y down, z forward, metres). With "
    "camera_pose [x, y, z, qx, qy, qz, qw] (the camera's pose in `frame`, target <- camera, "
    "at the moment the depth was taken), the 3D inputs and outputs named so below are in "
    "`frame` instead, and the result's frames say which. A stale pose on a moving head or "
    "wrist camera gives wrong poses without any error."
)


def camera_params() -> tuple[Any, ...]:
    """The ``distortion``, ``camera_pose`` and ``frame`` inputs (``K`` is declared apart)."""
    return geo.camera_params()[1:]


def check_K(value: Any, depth_shape: tuple[int, int] | None = None) -> np.ndarray:
    """The 3x3 ``K`` of a matrix or an intrinsics object (see :func:`intrinsics_from`).

    ``depth_shape`` is ``(H, W)``; an object for another image size is rejected.
    """
    size = None if depth_shape is None else (depth_shape[1], depth_shape[0])
    return intrinsics_from(value, image_size=size)[0]


def check_camera(K: Any, depth_shape: tuple[int, int], distortion: Any = None,
                 camera_pose: Any = None, frame: Any = "base"
                 ) -> tuple[np.ndarray, geo.Distortion, np.ndarray | None, str]:
    """``(K, distortion, T_frame_camera or None, output frame name)``; raises ``ValueError``.

    ``K`` is a 3x3 matrix or an intrinsics object (checked against ``depth_shape``,
    ``(H, W)``); its ``model``/``coeffs`` or the ``distortion`` argument give the distortion.
    """
    size = (depth_shape[1], depth_shape[0])
    Km, dist = intrinsics_from(K, image_size=size, distortion=distortion)
    T, out_frame = geo.output_frame(camera_pose, frame)
    return Km, dist, T, out_frame


def check_depth(value: Any) -> np.ndarray:
    depth = check_array(value, "depth").astype(np.float32)
    if depth.ndim != 2:
        raise ValueError(f"depth must be a 2D HxW array in metres, got shape {tuple(depth.shape)}")
    h, w = depth.shape
    if h < MIN_DEPTH_SIDE or w < MIN_DEPTH_SIDE:
        raise ValueError(f"depth is {w}x{h}; each side must be at least {MIN_DEPTH_SIDE} px")
    return depth


def check_limits(value: Any) -> tuple[float, float, float, float, float, float]:
    lims = check_array(value, "workspace").astype(float).ravel()
    if lims.shape != (6,):
        raise ValueError("workspace must be [xmin, xmax, ymin, ymax, zmin, zmax]")
    xmin, xmax, ymin, ymax, zmin, zmax = (float(v) for v in lims)
    if xmax < xmin or ymax < ymin or zmax < zmin:
        raise ValueError("workspace needs each max >= its min (xmin,xmax,ymin,ymax,zmin,zmax)")
    return xmin, xmax, ymin, ymax, zmin, zmax


def check_max_results(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"max_results must be an integer >= 1, got {value!r}")
    return value


def build_point_cloud(
    depth: np.ndarray, K: np.ndarray, image: np.ndarray | None,
    depth_trunc: float, workspace: tuple[float, ...] | None,
    region_mask: np.ndarray | None,
    distortion: geo.Distortion = geo.NO_DISTORTION, T: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Back-project ``depth`` (metres, ``HxW``) to an ``(N, 3)`` float32 camera-frame cloud.

    Uses :func:`hitool.geometry.depth_to_points` with ``K`` and ``distortion``; a pixel whose
    ray is undefined under the distortion model is dropped. Keeps points with
    ``0 < z < depth_trunc`` and, when ``workspace`` is given, inside it: in the camera frame,
    or in the frame of ``T`` (``T_frame_camera``) when that is given. Returns the points
    (row-major pixel order), the matching ``[0, 1]`` colors (from ``image`` or ``None``) and
    the per-point region mask carried through the same filtering (or ``None``). The camera
    convention matches the AnyGrasp demo: x right, y down, z forward, origin at the camera.
    """
    keep = (depth > 0) & (depth < depth_trunc)
    pts64, uv = geo.depth_to_points(depth, K, distortion, mask=keep)
    pts = pts64.astype(np.float32)
    cols, rows = uv[:, 0], uv[:, 1]
    if workspace is not None:
        xmin, xmax, ymin, ymax, zmin, zmax = workspace
        q = pts if T is None else geo.transform(pts, T)
        inside = ((q[:, 0] >= xmin) & (q[:, 0] <= xmax)
                  & (q[:, 1] >= ymin) & (q[:, 1] <= ymax)
                  & (q[:, 2] >= zmin) & (q[:, 2] <= zmax))
        pts, rows, cols = pts[inside], rows[inside], cols[inside]
    colors = None
    if image is not None:
        colors = image[rows, cols].astype(np.float32) / 255.0
    region = region_mask[rows, cols] if region_mask is not None else None
    return pts, colors, region


def to_frame(raw: list[tuple[float, list[float], list[list[float]], float, float, float]],
             T: np.ndarray | None
             ) -> list[tuple[float, list[float], list[list[float]], float, float, float]]:
    """Raw camera-frame grasps moved by ``T`` (``T_frame_camera``); unchanged when ``None``.

    ``t' = R_T t + t_T`` and ``R' = R_T R``: the grasp's axes (approach, closing) turn with
    the frame. Score, width, height and depth are not geometric directions and stay as they are.
    """
    if T is None:
        return raw
    RT, tT = T[:3, :3], T[:3, 3]
    out = []
    for score, t, R, width, height, depth in raw:
        t2 = RT @ np.asarray(t, dtype=np.float64) + tT
        R2 = RT @ np.asarray(R, dtype=np.float64).reshape(3, 3)
        out.append((score, t2.tolist(), R2.tolist(), width, height, depth))
    return out


def postprocess(
    raw: list[tuple[float, list[float], list[list[float]], float, float, float]],
    max_results: int,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Sort grasps by score (descending), truncate to ``max_results``.

    Returns the per-grasp summaries and a float32 array ``[count, 16]`` in the same order:
    ``[score, tx, ty, tz, r00..r22 (9), width, height, depth]`` (empty ``[0, 16]`` when none).
    """
    kept = []
    for score, translation, rotation, width, height, depth in raw:
        t = [float(v) for v in translation]
        R = np.asarray(rotation, dtype=np.float32).reshape(3, 3)
        if len(t) != 3:
            raise ValueError(f"grasp translation must be [x, y, z], got {translation!r}")
        kept.append((float(score), t, R, float(width), float(height), float(depth)))
    kept.sort(key=lambda g: g[0], reverse=True)
    kept = kept[:max_results]
    grasps = [
        {
            "score": round(s, 4),
            "translation": [round(v, 5) for v in t],
            "rotation": [[round(float(v), 5) for v in row] for row in R],
            "width": round(wdt, 5),
            "height": round(hgt, 5),
            "depth": round(dep, 5),
        }
        for s, t, R, wdt, hgt, dep in kept
    ]
    if kept:
        rows = [
            np.concatenate([[s], t, R.ravel(), [wdt, hgt, dep]]).astype(np.float32)
            for s, t, R, wdt, hgt, dep in kept
        ]
        array = np.stack(rows, axis=0)
    else:
        array = np.zeros((0, 16), dtype=np.float32)
    return grasps, array
