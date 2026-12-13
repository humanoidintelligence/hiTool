"""``detect_grasps``: 6-DoF grasp pose candidates from a depth image with Contact-GraspNet.

The Contact-GraspNet backend of the ``detect_grasps`` facade (AnyGrasp is the other, see
``anygrasp.py``). The model is the unofficial PyTorch port (``contact_graspnet_pytorch``) of
NVlabs Contact-GraspNet; torch and the port are imported only in :meth:`ContactGraspNet.load`,
inside the model's own environment. Point-cloud construction, mask steering and result
formatting reuse the AnyGrasp helpers, so both backends return the same ``grasps`` schema.

Contact-GraspNet predicts poses in its native Panda gripper frame (origin at the gripper base,
x = closing direction, z = approach). :func:`to_graspnet` converts them to the GraspNet grasp
frame AnyGrasp uses (origin at the grasp centre between the fingers, x = approach, y =
closing), so a caller can treat the two backends alike. Finding no grasp is not an error.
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
    NATIVE_TO_GRASPNET,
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

#: Distance (m) from the Panda gripper base to the finger centre line, along the approach
#: axis; the port's ``build_6d_grasp`` places the base this far behind the contact baseline.
PANDA_BASE_TO_CENTER = 0.1034
#: Fingertip minus finger centre line (0.112204 - 0.1034 m), the GraspNet ``depth``.
PANDA_CENTER_TO_TIP = 0.0088
#: Panda finger thickness (m) across the closing plane, the GraspNet ``height``.
PANDA_FINGER_HEIGHT = 0.021

Raw = list[tuple[float, list[float], list[list[float]], float, float, float]]


class Backend(Protocol):
    """What :class:`ContactGraspNet` needs from the model.

    ``points`` is the ``(N, 3)`` float32 camera-frame scene cloud; ``region`` an ``(N,)``
    bool mask of the target object's points, or ``None`` for whole-scene grasps. Returns
    native ``(poses [M, 4, 4], scores [M], openings [M])`` in the camera frame.
    """

    def __call__(self, points: np.ndarray, region: np.ndarray | None
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ...


def to_graspnet(poses: Any, scores: Any, openings: Any) -> Raw:
    """Native Contact-GraspNet poses to AnyGrasp-style ``(score, t, R, width, height, depth)``.

    The rotation is re-axed to the GraspNet frame and the origin moved from the Panda base
    forward along the approach axis to the grasp centre between the fingers.
    """
    P = np.asarray(poses, dtype=np.float64).reshape(-1, 4, 4)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    w = np.asarray(openings, dtype=np.float64).reshape(-1)
    if not (len(P) == len(s) == len(w)):
        raise ValueError(
            f"backend returned {len(P)} poses, {len(s)} scores and {len(w)} openings")
    out: Raw = []
    for pose, score, width in zip(P, s, w):
        if not (np.isfinite(pose).all() and np.isfinite(score) and np.isfinite(width)):
            continue
        R = pose[:3, :3] @ NATIVE_TO_GRASPNET
        t = pose[:3, 3] + PANDA_BASE_TO_CENTER * R[:, 0]
        out.append((float(score), t.tolist(), R.tolist(), float(width),
                    PANDA_FINGER_HEIGHT, PANDA_CENTER_TO_TIP))
    return out


@register("contact_graspnet")
class ContactGraspNet(Family):
    """Contact-GraspNet 6-DoF grasp detection (PyTorch port) for a Franka Panda gripper.

    ``args``: ``root`` (the ``contact_graspnet_pytorch`` checkout, required for the real
    model); ``checkpoint_dir`` (holds ``config.yaml`` and ``checkpoints/model.pt``, default
    ``<root>/checkpoints/contact_graspnet``); ``depth_trunc`` (drop points beyond this many
    metres, default 1.8); ``seed`` (RNG seed reset before each call, default 0, so the same
    input gives the same grasps). ``backend`` (tests only) replaces the model.
    """

    spec = ToolSpec(
        name="detect_grasps",
        description=(
            "Detect 6-DoF grasp pose candidates for objects in a depth image "
            "(Contact-GraspNet, Franka Panda gripper, max opening 0.08 m). Give depth in "
            "metres (HxW) and the 3x3 camera intrinsics K. To grasp one object, pass a "
            "segmentation mask (a .npy path, same HxW) and its object_id: grasps are then "
            "predicted in a box around that object and kept only if they touch it. Without a "
            "mask, grasps cover the whole scene. Pass workspace [xmin, xmax, ymin, ymax, zmin, "
            "zmax] in metres (camera frame, or `frame` with camera_pose) to limit the region. "
            "Returns grasps sorted by score, each with a translation [x, y, z] (grasp centre "
            "between the fingers) and a 3x3 rotation (grasp x = approach, y = closing), plus "
            "gripper width, height and depth in metres; the full grasp array is saved as a "
            ".npy and its path returned. Finding no grasp is not an error: count is 0. "
            + FRAME_NOTE
        ),
        category="planning",
        params=(
            ParamSpec("depth", "array", description="Depth image in metres, HxW.",
                      array=ArraySpec(dtype="float32", shape=(None, None))),
            k_param(description=K_GRASP_DESCRIPTION),
            ParamSpec("mask", "array", required=False,
                      description="Optional segmentation mask (.npy path), same HxW as depth, to "
                      "grasp one object.",
                      array=ArraySpec(dtype=None, shape=(None, None))),
            ParamSpec("object_id", "integer", required=False,
                      description="With mask: the object is the pixels equal to this id; without "
                      "it, every labelled pixel."),
            ParamSpec("workspace", "array", required=False,
                      description="[xmin, xmax, ymin, ymax, zmin, zmax] in metres (camera frame, "
                      "or `frame` with camera_pose) to crop the point cloud.",
                      array=ArraySpec(dtype="float64", shape=(6,))),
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

    def __init__(self, root: str | None = None, checkpoint_dir: str | None = None,
                 depth_trunc: float = 1.8, seed: int = 0, backend: Backend | None = None,
                 **args: Any) -> None:
        super().__init__(root=root, checkpoint_dir=checkpoint_dir, depth_trunc=depth_trunc,
                         seed=seed, **args)
        self.root = root
        self.checkpoint_dir = checkpoint_dir
        self.depth_trunc = float(depth_trunc)
        self.seed = int(seed)
        self.backend = backend

    def load(self) -> None:
        if self.backend is None:
            self.backend = ContactGraspNetBackend(
                device=self.device, root=self.root, checkpoint_dir=self.checkpoint_dir,
                seed=self.seed)

    def run(self, depth: Any, K: Any, mask: Any = None, object_id: Any = None,
            workspace: Any = None, max_results: int = 20, distortion: Any = None,
            camera_pose: Any = None, frame: Any = "base") -> ToolResult:
        try:
            depth = check_depth(depth)
            K, dist, T, out_frame = check_camera(K, depth.shape, distortion, camera_pose, frame)
            max_results = check_max_results(max_results)
            lims = check_limits(workspace) if workspace is not None else None
            region = None
            if mask is not None:
                oid = None if object_id is None else int(object_id)
                region = resolve_region(mask, depth.shape, oid)
        except ValueError as exc:
            return ToolResult.failure(ErrorCode.INVALID_INPUT, str(exc))
        if self.backend is None:
            return ToolResult.failure(ErrorCode.BACKEND_UNAVAILABLE, "the model is not loaded")

        points, _, region = build_point_cloud(depth, K, None, self.depth_trunc, lims, region,
                                              dist, T)
        if points.shape[0] == 0:
            return ToolResult.success(
                "no points in range (check depth, depth_trunc and workspace)",
                data={"grasps": [], "count": 0}, frames={"grasps": out_frame})
        if region is not None and not region.any():
            return ToolResult.success(
                "the object has no valid depth points (check mask, object_id and workspace)",
                data={"grasps": [], "count": 0}, frames={"grasps": out_frame})

        poses, scores, openings = self.backend(points, region)
        try:
            raw = to_frame(to_graspnet(poses, scores, openings), T)
        except ValueError as exc:
            return ToolResult.failure(ErrorCode.INTERNAL, f"bad model output: {exc}")
        grasps, array = postprocess(raw, max_results)
        files = {"grasp_array": str(self._save(array))}
        scores_txt = ", ".join(f"{g['score']:.2f}" for g in grasps)
        message = f"{len(grasps)} grasp(s)" + (f" (scores: {scores_txt})" if grasps else "")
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


#: Globals the port's ``model.pt`` pickle references beyond plain tensors (numpy scalars in
#: the saved training state). Allowlisted so the checkpoint still loads with
#: ``weights_only=True``.
def _allow_checkpoint_globals(torch: Any) -> None:
    import codecs

    from numpy.core import multiarray

    torch.serialization.add_safe_globals(
        [multiarray.scalar, np.dtype, type(np.dtype(np.float64)), codecs.encode])


class ContactGraspNetBackend:
    """The real backend: the ``contact_graspnet_pytorch`` estimator on one device.

    The port is plain PyTorch (its PointNet++ layers need no compiled extension). Its
    estimator always builds the model on ``cuda:0``; after construction the model is moved to
    the worker's device. The port's prints go to stderr.
    """

    def __init__(self, device: str, root: str | None, checkpoint_dir: str | None = None,
                 seed: int = 0) -> None:
        import contextlib
        import sys

        if not root:
            raise RuntimeError("detect_grasps (contact_graspnet) needs args.root set to the "
                               "contact_graspnet_pytorch checkout")
        root_path = Path(root).expanduser().resolve()
        ckpt_dir = (Path(checkpoint_dir).expanduser().resolve() if checkpoint_dir
                    else root_path / "checkpoints" / "contact_graspnet")
        model_pt = ckpt_dir / "checkpoints" / "model.pt"
        if not (root_path / "contact_graspnet_pytorch").is_dir():
            raise RuntimeError(f"not a contact_graspnet_pytorch checkout: {root_path}")
        if not (ckpt_dir / "config.yaml").is_file() or not model_pt.is_file():
            raise RuntimeError(f"{ckpt_dir} must hold config.yaml and checkpoints/model.pt")
        if str(root_path) not in sys.path:
            sys.path.insert(0, str(root_path))

        import torch
        from contact_graspnet_pytorch import config_utils
        from contact_graspnet_pytorch.contact_grasp_estimator import GraspEstimator

        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"device {device} requested but CUDA is not available")
        self.torch = torch
        self.seed = int(seed)
        self.device = torch.device(device)
        cfg = config_utils.load_config(str(ckpt_dir), batch_size=1)
        _allow_checkpoint_globals(torch)
        state = torch.load(model_pt, map_location="cpu", weights_only=True)
        with contextlib.redirect_stdout(sys.stderr):
            est = GraspEstimator(cfg)
        est.device = self.device
        est.model.device = self.device
        est.model.load_state_dict(state["model"], strict=True)
        est.model.to(self.device).eval()
        self.estimator = est

    def __call__(self, points: np.ndarray, region: np.ndarray | None
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        import contextlib
        import random
        import sys

        torch = self.torch
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        pc = np.ascontiguousarray(points, dtype=np.float32)
        with torch.inference_mode(), contextlib.redirect_stdout(sys.stderr):
            if region is None:
                g, s, _, o = self.estimator.predict_scene_grasps(pc)
                key = -1
            else:
                g, s, _, o = self.estimator.predict_scene_grasps(
                    pc, pc_segments={1: pc[region]}, local_regions=True, filter_grasps=True)
                key = 1
        poses = np.asarray(g.get(key, []), dtype=np.float64).reshape(-1, 4, 4)
        scores = np.asarray(s.get(key, []), dtype=np.float64).reshape(-1)
        openings = np.asarray(o.get(key, []), dtype=np.float64).reshape(-1)
        return poses, scores, openings
