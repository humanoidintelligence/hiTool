"""``detect_grasps``: 6-DoF grasp pose candidates from a depth image with AnyGrasp.

The detector (``gsnet.create_detector`` from the AnyGrasp SDK) is built in
:meth:`AnyGrasp.load`; torch, the ``gsnet`` extension and graspnetAPI are imported only
there, inside the SDK's conda environment. Everything around the model (building the point
cloud from depth and intrinsics, region steering from a segmentation mask, workspace
cropping, turning the returned ``GraspGroup`` into result dicts, sorting and truncating,
saving the full grasp array) is plain numpy and is tested with a fake backend.

This is the ``anygrasp`` backend of the ``detect_grasps`` tool. The other backends,
``contact_graspnet`` and ``graspgenx``, are separate families with the same outputs; the
config picks one with ``family:``. Grasp
planning is a ``planning`` tool: AnyGrasp returns grasp pose candidates in the camera frame
and executes nothing. The per-grasp pose, width, height, depth and score come back in
``data``; the full grasp array is also saved to one ``.npy`` file and returned by path in
``files`` so a caller can recover every field. Finding no grasp is not an error: ``count``
is 0 and ``grasps`` is empty.
"""

from __future__ import annotations

import tempfile
import uuid
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from hitool.families.base import Family, register
from hitool.geometry import K_DESCRIPTION, intrinsics_from, k_param
from hitool.result import ErrorCode, ToolResult
from hitool.spec import ArraySpec, ParamSpec, ToolSpec

#: Largest gripper width AnyGrasp accepts (metres); wider requests are clamped to it.
MAX_GRIPPER_WIDTH = 0.1

#: Smallest depth side (px) the tool accepts, so a stray 1xN or 3xN array is rejected up
#: front rather than failing deep in point-cloud construction.
MIN_DEPTH_SIDE = 4


class Backend(Protocol):
    """What :class:`AnyGrasp` needs from the model: grasp candidates for one point cloud.

    ``points`` is an ``(N, 3)`` float32 cloud in the camera frame; ``colors`` is the matching
    ``(N, 3)`` float32 array in ``[0, 1]`` (or ``None``). ``region`` is an ``(N,)`` bool mask
    that steers the grasp to a subset of points, or ``None``. Returns ``(score, translation,
    rotation, width, height, depth)`` per grasp, any order: ``translation`` is ``[x, y, z]``
    metres in the camera frame, ``rotation`` a 3x3 matrix, the rest floats in metres.
    """

    def __call__(self, points: np.ndarray, colors: np.ndarray | None,
                 region: np.ndarray | None, collision_detection: bool
                 ) -> list[tuple[float, list[float], list[list[float]], float, float, float]]:
        ...


def _check_array(value: Any, name: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a numeric array, got dtype {arr.dtype}")
    return arr


#: ``K`` of the grasp and placement tools: a matrix or an object, used as a pinhole camera.
K_GRASP_DESCRIPTION = (K_DESCRIPTION + " The depth is back-projected with the pinhole model; "
                       "a distortion model in the object is not applied.")


def _check_K(value: Any, depth_shape: tuple[int, int] | None = None) -> np.ndarray:
    """The 3x3 ``K`` of a matrix or an intrinsics object (see :func:`intrinsics_from`).

    ``depth_shape`` is ``(H, W)``; an object for another image size is rejected.
    """
    size = None if depth_shape is None else (depth_shape[1], depth_shape[0])
    return intrinsics_from(value, image_size=size)[0]


def _check_depth(value: Any) -> np.ndarray:
    depth = _check_array(value, "depth").astype(np.float32)
    if depth.ndim != 2:
        raise ValueError(f"depth must be a 2D HxW array in metres, got shape {tuple(depth.shape)}")
    h, w = depth.shape
    if h < MIN_DEPTH_SIDE or w < MIN_DEPTH_SIDE:
        raise ValueError(f"depth is {w}x{h}; each side must be at least {MIN_DEPTH_SIDE} px")
    return depth


def _check_limits(value: Any) -> tuple[float, float, float, float, float, float]:
    lims = _check_array(value, "workspace").astype(float).ravel()
    if lims.shape != (6,):
        raise ValueError("workspace must be [xmin, xmax, ymin, ymax, zmin, zmax]")
    xmin, xmax, ymin, ymax, zmin, zmax = (float(v) for v in lims)
    if xmax < xmin or ymax < ymin or zmax < zmin:
        raise ValueError("workspace needs each max >= its min (xmin,xmax,ymin,ymax,zmin,zmax)")
    return xmin, xmax, ymin, ymax, zmin, zmax


def _check_max_results(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"max_results must be an integer >= 1, got {value!r}")
    return value


def build_point_cloud(
    depth: np.ndarray, K: np.ndarray, image: np.ndarray | None,
    depth_trunc: float, workspace: tuple[float, ...] | None,
    region_mask: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Back-project ``depth`` (metres, ``HxW``) through ``K`` to an ``(N, 3)`` camera-frame cloud.

    Keeps points with ``0 < z < depth_trunc`` (and inside ``workspace`` when given). Returns
    the points, the matching ``[0, 1]`` colors (from ``image`` or ``None``) and the per-point
    region mask carried through the same filtering (or ``None``). The camera convention matches
    the AnyGrasp demo: x right, y down, z forward, origin at the camera.
    """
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


@register("anygrasp")
class AnyGrasp(Family):
    """AnyGrasp 6-DoF grasp detection through the AnyGrasp SDK's ``gsnet`` extension.

    ``args``: ``checkpoint`` (path to ``checkpoint_detection.tar``, required for the real
    model); ``gripper_height`` (metres, default 0.03); ``max_gripper_width`` (metres, clamped
    to (0, 0.1], default 0.1); ``depth_trunc`` (drop points beyond this many metres, default
    1.0); ``sdk_dir`` (a directory holding the SDK's ``gsnet.so`` and the ``license/``
    directory next to it, as ``hitool install anygrasp`` lays it out). The gripper geometry is
    fixed when the detector is built, so it lives in ``args``, not per call. ``backend`` (tests
    only) replaces the model.

    gsnet reads its license from ``license/`` beside the ``gsnet.so`` it was imported from.
    With ``sdk_dir`` that is ``<sdk_dir>/license``, whatever the worker's working directory.
    Without it, ``gsnet`` is imported from ``sys.path`` as before, which in practice means
    the worker runs from a directory that holds ``gsnet.so`` and ``license/``.
    """

    spec = ToolSpec(
        name="detect_grasps",
        description=(
            "Detect 6-DoF grasp pose candidates for objects in a depth image (AnyGrasp). "
            "Give depth in metres (HxW), the 3x3 camera intrinsics K, and optionally an RGB "
            "image the same size for colour. To grasp one object, pass a segmentation mask "
            "(a .npy path, same HxW) and its object_id to steer the grasp to that object; "
            "pass workspace [xmin, xmax, ymin, ymax, zmin, zmax] in metres (camera frame) to "
            "limit the region. Returns grasps sorted by score, each with a translation "
            "[x, y, z] and a 3x3 rotation in the camera frame (origin at the camera, x right, "
            "y down, z forward), plus gripper width, height and depth in metres; the full "
            "grasp array is saved as a .npy and its path returned. Finding no grasp is not an "
            "error: count is 0."
        ),
        category="planning",
        params=(
            ParamSpec("depth", "array", description="Depth image in metres, HxW.",
                      array=ArraySpec(dtype="float32", shape=(None, None))),
            k_param(description=K_GRASP_DESCRIPTION),
            ParamSpec("image", "image", required=False,
                      description="Optional RGB image the same size as depth, for grasp colour."),
            ParamSpec("mask", "array", required=False,
                      description="Optional segmentation mask (.npy path), same HxW as depth, to "
                      "steer the grasp to an object.",
                      array=ArraySpec(dtype=None, shape=(None, None))),
            ParamSpec("object_id", "integer", required=False,
                      description="With mask: steer to pixels equal to this id; without it, every "
                      "labelled pixel."),
            ParamSpec("workspace", "array", required=False,
                      description="[xmin, xmax, ymin, ymax, zmin, zmax] in metres (camera frame) "
                      "to crop the point cloud.",
                      array=ArraySpec(dtype="float64", shape=(6,))),
            ParamSpec("collision_detection", "boolean", required=False, default=True,
                      description="Filter grasps that collide with the scene (default true)."),
            ParamSpec("max_results", "integer", required=False, default=20,
                      description="Keep at most this many grasps (highest score first)."),
        ),
        outputs=(
            ParamSpec("grasps", "array",
                      description="[{score, translation: [x,y,z], rotation: [3x3], width, height, "
                      "depth}] in the camera frame, score descending."),
            ParamSpec("count", "integer", description="Number of grasps returned."),
            ParamSpec("grasp_array", "array", in_files=True,
                      description="Path of the saved float32 array [count, 16]: "
                      "[score, tx, ty, tz, r00..r22, width, height, depth]."),
        ),
        frames={"depth": "camera", "K": "camera", "grasps": "camera", "grasp_array": "camera"},
    )

    def __init__(self, checkpoint: str | None = None, gripper_height: float = 0.03,
                 depth_trunc: float = 1.0, sdk_dir: str | None = None,
                 backend: Backend | None = None, **args: Any) -> None:
        super().__init__(checkpoint=checkpoint, gripper_height=gripper_height,
                         depth_trunc=depth_trunc, sdk_dir=sdk_dir, **args)
        self.checkpoint = checkpoint
        self.sdk_dir = sdk_dir
        self.gripper_height = float(gripper_height)
        self.depth_trunc = float(depth_trunc)
        self.backend = backend

    def load(self) -> None:
        if self.backend is None:
            self.backend = AnyGraspBackend(
                device=self.device, checkpoint=self.checkpoint,
                gripper_height=self.gripper_height, sdk_dir=self.sdk_dir)

    def run(self, depth: Any, K: Any, image: np.ndarray | None = None,
            mask: Any = None, object_id: Any = None, workspace: Any = None,
            max_gripper_width: float = MAX_GRIPPER_WIDTH, collision_detection: bool = True,
            max_results: int = 20) -> ToolResult:
        try:
            depth = _check_depth(depth)
            K = _check_K(K, depth.shape)
            max_results = _check_max_results(max_results)
            lims = _check_limits(workspace) if workspace is not None else None
            region = None
            if mask is not None:
                oid = None if object_id is None else int(object_id)
                region = resolve_region(mask, depth.shape, oid)
            if image is not None and image.shape[:2] != depth.shape:
                raise ValueError(
                    f"image size {image.shape[1]}x{image.shape[0]} does not match depth "
                    f"{depth.shape[1]}x{depth.shape[0]}")
        except ValueError as exc:
            return ToolResult.failure(ErrorCode.INVALID_INPUT, str(exc))
        if self.backend is None:
            return ToolResult.failure(ErrorCode.BACKEND_UNAVAILABLE, "the model is not loaded")

        points, colors, region = build_point_cloud(
            depth, K, image, self.depth_trunc, lims, region)
        if points.shape[0] == 0:
            return ToolResult.success(
                "no points in range (check depth, depth_trunc and workspace)",
                data={"grasps": [], "count": 0}, frames={"grasps": "camera"})

        raw = self.backend(points, colors, region, bool(collision_detection))
        grasps, array = postprocess(raw, max_results)
        files = {"grasp_array": str(self._save(array))}
        scores = ", ".join(f"{g['score']:.2f}" for g in grasps)
        message = f"{len(grasps)} grasp(s)" + (f" (scores: {scores})" if grasps else "")
        return ToolResult.success(
            message,
            data={"grasps": grasps, "count": len(grasps)},
            files=files,
            frames={"grasps": "camera", "grasp_array": "camera"},
        )

    def _save(self, array: np.ndarray) -> Path:
        out = self.output_dir or Path(tempfile.gettempdir()) / "hitool"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"detect_grasps-{uuid.uuid4().hex[:12]}.npy"
        np.save(path, np.ascontiguousarray(array, dtype=np.float32), allow_pickle=False)
        return path.resolve()


def use_sdk_dir(sdk_dir: str | Path) -> Path:
    """Make ``import gsnet`` load ``<sdk_dir>/gsnet.so`` (and so its ``license/``).

    Checks that both are there, then puts ``sdk_dir`` first on ``sys.path``. Raises
    :class:`RuntimeError` naming the missing file. A ``gsnet`` imported from elsewhere
    before this is an error too, since the license is read beside that module.
    """
    import sys

    d = Path(sdk_dir).expanduser().resolve()
    if not (d / "gsnet.so").is_file():
        raise RuntimeError(f"args.sdk_dir: {d / 'gsnet.so'} not found (hitool install "
                           "anygrasp copies it there)")
    if not (d / "license" / "licenseCfg.json").is_file():
        raise RuntimeError(f"args.sdk_dir: {d / 'license' / 'licenseCfg.json'} not found; "
                           "put the AnyGrasp license issued for this machine in "
                           f"{d / 'license'} (see `hitool status anygrasp`)")
    loaded = sys.modules.get("gsnet")
    # gsnet.so reports its __file__ as <dir>/gsnet/__init__.py
    if loaded is not None and d not in Path(getattr(loaded, "__file__", "") or "/").parents:
        raise RuntimeError(f"gsnet is already imported from {loaded.__file__}, not {d}")
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
    return d


class AnyGraspBackend:
    """The real backend: the AnyGrasp ``gsnet`` detector on one GPU.

    ``create_detector`` checks the license in ``license/`` beside the imported ``gsnet.so``
    against the machine's feature id; ``sdk_dir`` (see :func:`use_sdk_dir`) says which
    ``gsnet.so`` that is. The detector weights come from ``checkpoint``. torch, gsnet and
    graspnetAPI are imported here so ``import hitool`` needs none of them.
    """

    def __init__(self, device: str, checkpoint: str | None, gripper_height: float = 0.03,
                 max_gripper_width: float = MAX_GRIPPER_WIDTH,
                 sdk_dir: str | None = None) -> None:
        import argparse

        if not checkpoint:
            raise RuntimeError(
                "detect_grasps needs args.checkpoint set to checkpoint_detection.tar")
        if not Path(checkpoint).is_file():
            raise RuntimeError(f"checkpoint not found: {checkpoint}")
        if sdk_dir:
            use_sdk_dir(sdk_dir)
        from gsnet import create_detector  # create_detector runs the license check

        self._max_gripper_width = max(0.0, min(MAX_GRIPPER_WIDTH, float(max_gripper_width)))
        cfgs = argparse.Namespace(
            checkpoint_path=str(checkpoint),
            max_gripper_width=self._max_gripper_width,
            gripper_height=float(gripper_height),
        )
        detector = create_detector(cfgs)
        if not detector:
            where = (f"{sdk_dir}/license" if sdk_dir else
                     "license/ next to the gsnet.so on sys.path (the worker's working "
                     "directory unless args.sdk_dir is set)")
            raise RuntimeError(
                f"AnyGrasp failed to create the detector; the license check failed or the "
                f"checkpoint did not load. gsnet reads the license from {where}; it must be "
                "issued for this machine's feature ID")
        self.detector = detector

    def __call__(self, points: np.ndarray, colors: np.ndarray | None,
                 region: np.ndarray | None, collision_detection: bool
                 ) -> list[tuple[float, list[float], list[list[float]], float, float, float]]:
        optional_params = {
            "dense_grasp": False,
            "collision_detection": collision_detection,
            "region_steering": None if region is None else np.asarray(region, dtype=bool),
            "approach_steering": None,
            "approach_thresh": np.pi,
        }
        gg = self.detector.get_grasp(np.ascontiguousarray(points, dtype=np.float32),
                                     optional_params)
        if gg is None or len(gg) == 0:
            return []
        gg = gg.nms().sort_by_score()
        out = []
        for i in range(len(gg)):
            g = gg[i]
            out.append((
                float(g.score),
                [float(v) for v in np.asarray(g.translation).ravel()],
                [[float(v) for v in row] for row in np.asarray(g.rotation_matrix).reshape(3, 3)],
                float(g.width), float(g.height), float(g.depth),
            ))
        return out
