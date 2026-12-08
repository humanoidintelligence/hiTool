"""``measure_mask``: an object's point cloud, centroid and 3D boxes from a mask and depth.

Single frame, stateless, numpy only (:mod:`hitool.geometry`); no model, no GPU. The mask
pixels with a depth reading in range are back-projected, moved to the output frame, filtered
for outliers by distance to the centroid, and summarised: centroid, axis-aligned box and an
oriented box from PCA. The camera sees only the object's visible surface, so the boxes
bound that surface: seen from above, a box's height is not measured.
"""

from __future__ import annotations

import tempfile
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from hitool import geometry as geo
from hitool.families.anygrasp import resolve_region
from hitool.families.base import Family, register
from hitool.result import ErrorCode, ToolResult
from hitool.spec import ArraySpec, ParamSpec, ToolSpec

#: Fewer points than this after filtering: no box (success with null box fields).
MIN_POINTS = 3


def _number(name: str, value: Any, lo: float, lo_open: bool = False) -> float:
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value)
    if not ok or value < lo or (lo_open and value == lo):
        rel = ">" if lo_open else ">="
        raise ValueError(f"{name} must be a finite number {rel} {lo}, got {value!r}")
    return float(value)


def _int(name: str, value: Any, lo: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < lo:
        raise ValueError(f"{name} must be an integer >= {lo}, got {value!r}")
    return value


def drop_outliers(points: np.ndarray, outlier_std: float) -> np.ndarray:
    """Keep points whose distance to the centroid is at most median + ``outlier_std`` * std
    of those distances (all points when ``outlier_std`` is 0 or fewer than 4 points)."""
    if outlier_std <= 0 or len(points) < 4:
        return points
    dist = np.linalg.norm(points - points.mean(axis=0), axis=1)
    return points[dist <= np.median(dist) + outlier_std * dist.std()]


def oriented_box(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """PCA box of ``(N, 3)`` points: centre, full extents (largest first) and a right-handed
    3x3 rotation whose columns are the box axes in the same order."""
    mean = points.mean(axis=0)
    centred = points - mean
    _, vecs = np.linalg.eigh(centred.T @ centred)
    R = vecs[:, ::-1].copy()            # eigh sorts ascending; largest variance first
    if np.linalg.det(R) < 0:
        R[:, 2] = -R[:, 2]
    local = centred @ R
    lo, hi = local.min(axis=0), local.max(axis=0)
    extents = hi - lo
    order = np.argsort(-extents, kind="stable")
    R, lo, hi, extents = R[:, order], lo[order], hi[order], extents[order]
    if np.linalg.det(R) < 0:
        R[:, 2] = -R[:, 2]
        lo[2], hi[2] = -hi[2], -lo[2]
    centre = mean + R @ ((lo + hi) / 2)
    return centre, extents, R


@register("measure_mask")
class MeasureMask(Family):
    """Mask + depth to a point cloud and 3D boxes (CPU, numpy). No ``args``."""

    spec = ToolSpec(
        name="measure_mask",
        description=(
            "Measure an object from its segmentation mask and a depth image: where it is and "
            "how big. Give mask (HxW .npy, the same size as depth, e.g. from segment; with "
            "object_id only pixels equal to it, else every nonzero pixel), depth (HxW metres) "
            "and K. The mask pixels with a reading in [depth_min, depth_max] are "
            "back-projected, points farther than outlier_std standard deviations beyond the "
            "median distance to the centroid are dropped, and the rest are summarised: count, "
            "centroid, axis-aligned box (aabb_min, aabb_max) and an oriented box from PCA "
            "(obb_center, obb_extents as full side lengths sorted largest first, obb_rotation "
            "3x3 with the box axes as columns, right-handed). The cloud is saved as a float32 "
            "(M, 3) .npy (at most max_points, a fixed random subsample). The boxes bound the "
            "visible surface only: seen from above, an object's height is not measured. Fewer "
            "than 3 points is not an error: the box fields are null and no file is saved. "
            + geo.CONVENTIONS
        ),
        category="geometry",
        params=(
            ParamSpec("mask", "array",
                      description="Segmentation mask (.npy path), HxW, the same size as depth.",
                      array=ArraySpec(dtype=None, shape=(None, None))),
            ParamSpec("object_id", "integer", required=False,
                      description="Use pixels equal to this id; without it, every labelled "
                      "(nonzero) pixel."),
            ParamSpec("depth", "array",
                      description="Depth image in metres, HxW; 0 or NaN = no reading.",
                      array=ArraySpec(dtype="float64", shape=(None, None))),
            *geo.camera_params(),
            ParamSpec("depth_min", "number", required=False, default=0.05,
                      description="Ignore readings nearer than this (metres, default 0.05)."),
            ParamSpec("depth_max", "number", required=False, default=10.0,
                      description="Ignore readings farther than this (metres, default 10)."),
            ParamSpec("outlier_std", "number", required=False, default=2.0,
                      description="Drop points farther than this many std beyond the median "
                      "distance to the centroid (default 2; 0 = keep all)."),
            ParamSpec("max_points", "integer", required=False, default=20000,
                      description="Most points in the saved cloud (default 20000)."),
        ),
        outputs=(
            ParamSpec("count", "integer", description="Points used, after filtering."),
            ParamSpec("centroid", "array", description="[x, y, z] mean of the points, metres."),
            ParamSpec("aabb_min", "array", description="[x, y, z] axis-aligned box minimum."),
            ParamSpec("aabb_max", "array", description="[x, y, z] axis-aligned box maximum."),
            ParamSpec("obb_center", "array", description="[x, y, z] oriented box centre."),
            ParamSpec("obb_extents", "array",
                      description="Oriented box full side lengths, metres, largest first."),
            ParamSpec("obb_rotation", "array",
                      description="3x3 rotation; columns are the box axes (extents order)."),
            ParamSpec("points", "array", in_files=True,
                      description="Path of the saved float32 point cloud (M, 3)."),
        ),
        frames={"mask": "image", "depth": "image"},
    )

    def run(self, mask: Any, depth: Any, K: Any, object_id: Any = None, distortion: Any = None,
            camera_pose: Any = None, frame: Any = "base", depth_min: Any = 0.05,
            depth_max: Any = 10.0, outlier_std: Any = 2.0, max_points: Any = 20000
            ) -> ToolResult:
        try:
            depth = geo.check_depth(depth)
            K = geo.check_K(K)
            dist = geo.check_distortion(distortion)
            T, out_frame = geo.output_frame(camera_pose, frame)
            if object_id is not None:
                object_id = _int("object_id", object_id, -2**31)
            region = resolve_region(mask, depth.shape, object_id)
            lo = _number("depth_min", depth_min, 0.0)
            hi = _number("depth_max", depth_max, lo, lo_open=True)
            outlier_std = _number("outlier_std", outlier_std, 0.0)
            max_points = _int("max_points", max_points, 1)
        except ValueError as exc:
            return ToolResult.failure(ErrorCode.INVALID_INPUT, str(exc))

        points, _ = geo.depth_to_points(depth, K, dist, mask=region, depth_min=lo, depth_max=hi)
        if T is not None:
            points = geo.transform(points, T)
        found = len(points)
        points = drop_outliers(points, outlier_std)
        n = len(points)
        frames = {k: out_frame for k in ("centroid", "aabb_min", "aabb_max", "obb_center",
                                         "obb_rotation", "points")}
        if n < MIN_POINTS:
            data = {k: None for k in ("centroid", "aabb_min", "aabb_max", "obb_center",
                                      "obb_extents", "obb_rotation")}
            data["count"] = n
            return ToolResult.success(
                f"too few depth readings in the mask ({n})", data=data, frames=frames)

        centre, extents, R = oriented_box(points)
        if n > max_points:
            keep = np.random.default_rng(0).choice(n, size=max_points, replace=False)
            saved = points[np.sort(keep)]
        else:
            saved = points
        path = self._save(saved)
        ext = " x ".join(f"{e:.3f}" for e in extents)
        message = (f"{n} point(s) ({found - n} outlier(s) dropped), oriented box {ext} m, "
                   f"frame {out_frame}")
        return ToolResult.success(
            message,
            data={"count": n, "centroid": points.mean(axis=0), "aabb_min": points.min(axis=0),
                  "aabb_max": points.max(axis=0), "obb_center": centre,
                  "obb_extents": extents, "obb_rotation": R},
            files={"points": str(path)},
            frames=frames,
        )

    def _save(self, points: np.ndarray) -> Path:
        out = self.output_dir or Path(tempfile.gettempdir()) / "hitool"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"measure-mask-points-{uuid.uuid4().hex[:12]}.npy"
        np.save(path, np.ascontiguousarray(points, dtype=np.float32), allow_pickle=False)
        return path.resolve()
