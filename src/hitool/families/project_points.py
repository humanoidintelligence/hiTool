"""``project_points``: 3D points to pixels through the camera model.

Single frame, stateless, numpy only (:mod:`hitool.geometry`); no model, no GPU. With a
``camera_pose`` the points are taken in ``frame`` and moved into the camera frame first. A
point behind the camera (z <= 0 in the camera frame) has no pixel: its row is NaN (``null``
in JSON) and ``in_front`` is false.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from hitool import geometry as geo
from hitool.families.base import Family, register
from hitool.result import ErrorCode, ToolResult
from hitool.spec import ArraySpec, ParamSpec, ToolSpec


def _check_points(value: Any) -> np.ndarray:
    pts = np.asarray(value, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 1:
        raise ValueError(f"points must be [[x, y, z], ...] with at least one point, got shape "
                         f"{tuple(pts.shape)}")
    if not np.all(np.isfinite(pts)):
        raise ValueError("point coordinates must be finite numbers")
    return pts


def _check_image_size(value: Any) -> tuple[int, int]:
    ok = (isinstance(value, (list, tuple, np.ndarray)) and len(value) == 2
          and all(float(v).is_integer() and v > 0 for v in value))
    if not ok:
        raise ValueError(f"image_size must be [width, height] in pixels, got {value!r}")
    return int(value[0]), int(value[1])


@register("project_points")
class ProjectPoints(Family):
    """3D points to pixels (CPU, numpy). No ``args``."""

    spec = ToolSpec(
        name="project_points",
        description=(
            "Project 3D points into the image: where would this point appear? Give points "
            "[[x, y, z], ...] in metres, in `frame` when camera_pose is given (the tool "
            "inverts the pose) or else in the camera frame, and K (plus distortion if the "
            "image is not undistorted). Returns pixels [[u, v], ...], in_front (z > 0 in the "
            "camera frame; a point behind the camera has a null pixel), depth (camera-frame "
            "z of each point) and, when image_size [width, height] is given, in_image (in "
            "front and inside the image; a pixel centre is inside when -0.5 <= u < width-0.5 "
            "and -0.5 <= v < height-0.5). Does not test occlusion. "
            + geo.CONVENTIONS
        ),
        category="geometry",
        params=(
            ParamSpec("points", "array",
                      description="Points [[x, y, z], ...] metres, in `frame` with "
                      "camera_pose else in the camera frame.",
                      array=ArraySpec(dtype="float64", shape=(None, 3))),
            ParamSpec("image_size", "array", required=False,
                      description="[width, height] of the image, to compute in_image."),
            *geo.camera_params(),
        ),
        outputs=(
            ParamSpec("pixels", "array",
                      description="[[u, v], ...] one row per point; null for points behind "
                      "the camera."),
            ParamSpec("in_front", "array", description="Per point: z > 0 in the camera frame."),
            ParamSpec("in_image", "array", required=False,
                      description="Per point: in front and inside the image (only with "
                      "image_size)."),
            ParamSpec("depth", "array", description="Per point: camera-frame z, metres."),
        ),
        frames={"pixels": "image", "depth": "camera"},
    )

    def run(self, points: Any, K: Any, image_size: Any = None, distortion: Any = None,
            camera_pose: Any = None, frame: Any = "base") -> ToolResult:
        try:
            points = _check_points(points)
            K = geo.check_K(K)
            dist = geo.check_distortion(distortion)
            T, in_frame = geo.output_frame(camera_pose, frame)
            size = _check_image_size(image_size) if image_size is not None else None
        except (TypeError, ValueError) as exc:
            return ToolResult.failure(ErrorCode.INVALID_INPUT, str(exc))

        cam = points if T is None else geo.transform(points, geo.invert(T))
        pixels, in_front = geo.project(cam, K, dist)
        pixels[~in_front] = np.nan
        data: dict[str, Any] = {"pixels": pixels, "in_front": in_front, "depth": cam[:, 2]}
        n_front = int(in_front.sum())
        message = f"{n_front} of {len(points)} point(s) in front of the camera"
        if size is not None:
            w, h = size
            with np.errstate(invalid="ignore"):
                in_image = (in_front & (pixels[:, 0] >= -0.5) & (pixels[:, 0] < w - 0.5)
                            & (pixels[:, 1] >= -0.5) & (pixels[:, 1] < h - 0.5))
            data["in_image"] = in_image
            message += f", {int(in_image.sum())} inside the {w}x{h} image"
        return ToolResult.success(
            message, data=data,
            frames={"points": in_frame, "pixels": "image", "depth": "camera"},
        )
