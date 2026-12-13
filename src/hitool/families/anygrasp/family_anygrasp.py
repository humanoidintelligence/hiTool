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

from hitool.families._grasp import (
    FRAME_NOTE,
    K_GRASP_DESCRIPTION,
    build_point_cloud,
    camera_params,
    check_camera,
    check_depth,
    check_limits,
    check_max_results,
    postprocess,
    to_frame,
)
from hitool.families.base import Family, register
from hitool.geometry import k_param, resolve_region
from hitool.result import ErrorCode, ToolResult
from hitool.spec import ArraySpec, ParamSpec, ToolSpec

#: Largest gripper width AnyGrasp accepts (metres); wider requests are clamped to it.
MAX_GRIPPER_WIDTH = 0.1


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
            "pass workspace [xmin, xmax, ymin, ymax, zmin, zmax] in metres (camera frame, or "
            "`frame` with camera_pose) to limit the region. Returns grasps sorted by score, "
            "each with a translation [x, y, z] and a 3x3 rotation (grasp x = approach, y = "
            "closing), plus gripper width, height and depth in metres; the full grasp array is "
            "saved as a .npy and its path returned. Finding no grasp is not an error: count is "
            "0. " + FRAME_NOTE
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
                      description="[xmin, xmax, ymin, ymax, zmin, zmax] in metres (camera frame, "
                      "or `frame` with camera_pose) to crop the point cloud.",
                      array=ArraySpec(dtype="float64", shape=(6,))),
            ParamSpec("collision_detection", "boolean", required=False, default=True,
                      description="Filter grasps that collide with the scene (default true)."),
            ParamSpec("max_results", "integer", required=False, default=20,
                      description="Keep at most this many grasps (highest score first)."),
            *camera_params(),
        ),
        outputs=(
            ParamSpec("grasps", "array",
                      description="[{score, translation: [x,y,z], rotation: [3x3], width, height, "
                      "depth}] in the camera frame (in `frame` with camera_pose), score "
                      "descending."),
            ParamSpec("count", "integer", description="Number of grasps returned."),
            ParamSpec("grasp_array", "array", in_files=True,
                      description="Path of the saved float32 array [count, 16]: "
                      "[score, tx, ty, tz, r00..r22, width, height, depth]."),
        ),
        # grasps, grasp_array and workspace: camera, or `frame` with camera_pose (see result)
        frames={"depth": "camera", "K": "camera"},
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
            max_results: int = 20, distortion: Any = None, camera_pose: Any = None,
            frame: Any = "base") -> ToolResult:
        try:
            depth = check_depth(depth)
            K, dist, T, out_frame = check_camera(K, depth.shape, distortion, camera_pose, frame)
            max_results = check_max_results(max_results)
            lims = check_limits(workspace) if workspace is not None else None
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
            depth, K, image, self.depth_trunc, lims, region, dist, T)
        if points.shape[0] == 0:
            return ToolResult.success(
                "no points in range (check depth, depth_trunc and workspace)",
                data={"grasps": [], "count": 0}, frames={"grasps": out_frame})

        raw = self.backend(points, colors, region, bool(collision_detection))
        grasps, array = postprocess(to_frame(raw, T), max_results)
        files = {"grasp_array": str(self._save(array))}
        scores = ", ".join(f"{g['score']:.2f}" for g in grasps)
        message = f"{len(grasps)} grasp(s)" + (f" (scores: {scores})" if grasps else "")
        return ToolResult.success(
            message,
            data={"grasps": grasps, "count": len(grasps)},
            files=files,
            frames={"grasps": out_frame, "grasp_array": out_frame},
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
