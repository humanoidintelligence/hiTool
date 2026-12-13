"""``detect_grasps``: 6-DoF grasp pose candidates from a depth image with GraspGenX.

The GraspGenX backend of the ``detect_grasps`` facade (AnyGrasp and Contact-GraspNet are the
others). GraspGenX (NVlabs) is one diffusion generator plus discriminator conditioned on a
gripper's swept volume, so one checkpoint serves many grippers; the gripper is chosen per tool
entry with ``args.gripper``. Torch and the GraspGenX checkout are imported only in
:meth:`GraspGenX.load`, inside the model's own environment.

GraspGenX grasps one object: its points come from ``mask`` / ``object_id`` (without a mask,
every point left after ``depth_trunc`` and ``workspace`` is treated as the object). The
object cloud is rotated so the caller's world-up direction becomes +z (GraspGenX's top-down
candidates assume a z-up world), the planner runs, and grasps are rotated back. Grasps that
collide with the visible non-object points are dropped. Point-cloud construction, mask
handling and result formatting reuse the AnyGrasp helpers, so all backends return the same
``grasps`` schema.

GraspGenX poses use the gripper-base frame (z = approach, x = closing). :func:`to_graspnet`
converts them to the GraspNet grasp frame AnyGrasp uses (origin at the grasp centre between
the fingers, x = approach, y = closing). Finding no grasp is not an error.
"""

from __future__ import annotations

import json
import tempfile
import uuid
from dataclasses import dataclass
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

#: Grippers in ``adithyamurali/gripper_descriptions`` at revision 19a03c0 (the set is fixed
#: per dataset revision; a gripper added to the local copy also works).
GRIPPERS = (
    "abb_yumi", "arx_x5", "barrett_hand", "bd_spot", "dh_ag95", "ezgripper", "fetch_robot",
    "franka_panda", "franka_umi", "galaxea_g1", "inspire_hand", "onrobot_RG2", "onrobot_RG6",
    "piper_hand", "robotiq_2f_140", "robotiq_2f_85", "robotiq_3f", "robotiq_hande",
    "sawyer_hand", "schunk_wsg50", "sharpa_wave", "surge_hand", "tesollo_delto2f",
    "unitree_g1", "wuji_hand", "xarm_hand",
)
DEFAULT_GRIPPER = "franka_panda"

#: GraspGenX refuses objects with fewer valid points than this.
MIN_OBJECT_POINTS = 100
#: Object points passed to the planner at most (its outlier filter is an O(N^2) cdist;
#: the model itself resamples to 3500 points).
MAX_OBJECT_POINTS = 8192
#: Scene points used for the collision check at most.
MAX_SCENE_POINTS = 8192

Raw = list[tuple[float, list[float], list[list[float]], float, float, float]]


@dataclass(frozen=True)
class GripperGeometry:
    """What the frame conversion needs from a gripper's ``config.json`` (metres).

    ``center`` is the distance along the approach axis from the gripper base to the centre of
    the open swept volume (the grasp centre); ``width``, ``height`` and ``depth`` are the
    swept volume's opening, finger thickness and half length along the approach axis.
    """

    name: str
    center: float
    width: float
    height: float
    depth: float

    @classmethod
    def from_config(cls, name: str, config: dict[str, Any]) -> GripperGeometry:
        sweep = config["sweep_volume"]
        ext = [float(v) for v in sweep["extents"]]
        off = [float(v) for v in sweep["offset"]]
        if len(ext) != 3 or len(off) != 3 or min(ext) <= 0:
            raise ValueError(f"gripper {name!r}: bad sweep_volume in config.json")
        return cls(name=name, center=off[2], width=ext[0], height=ext[1], depth=ext[2] / 2)


class Backend(Protocol):
    """What :class:`GraspGenX` needs from the model.

    ``obj`` is the ``(N, 3)`` float32 object cloud and ``scene`` the ``(S, 3)`` non-object
    cloud for the collision check (or ``None`` to skip it), both in the z-up aligned frame.
    The backend checks candidates in score order and may stop once ``limit`` are free.
    Returns native ``(poses [M, 4, 4], scores [M], free [M] bool)`` in the aligned frame;
    unchecked candidates are ``False`` in ``free``. ``geometry`` describes the gripper.
    """

    geometry: GripperGeometry

    def __call__(self, obj: np.ndarray, scene: np.ndarray | None, limit: int
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ...


def rotation_up_to_z(up: Any) -> np.ndarray:
    """Rotation ``R`` with ``R @ up_unit == [0, 0, 1]`` (``p_aligned = R @ p_camera``)."""
    v = np.asarray(up, dtype=np.float64).reshape(-1)
    if v.shape != (3,) or not np.isfinite(v).all() or np.linalg.norm(v) < 1e-9:
        raise ValueError(f"up must be a nonzero [x, y, z] vector, got {up!r}")
    a = v / np.linalg.norm(v)
    z = np.array([0.0, 0.0, 1.0])
    c = float(np.clip(a @ z, -1.0, 1.0))
    if c > 1 - 1e-12:
        return np.eye(3)
    if c < -1 + 1e-12:
        return np.diag([1.0, -1.0, -1.0])  # 180 degrees about x
    w = np.cross(a, z)
    s = np.linalg.norm(w)
    k = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    return np.eye(3) + k + k @ k * ((1 - c) / (s * s))


def to_graspnet(poses: Any, scores: Any, geometry: GripperGeometry,
                align: np.ndarray | None = None) -> Raw:
    """Native GraspGenX poses to AnyGrasp-style ``(score, t, R, width, height, depth)``.

    ``align`` is the camera-to-aligned rotation the poses were predicted under; they are
    rotated back to the camera frame first. Then the rotation is re-axed to the GraspNet frame
    and the origin moved from the gripper base forward to the grasp centre.
    """
    P = np.asarray(poses, dtype=np.float64).reshape(-1, 4, 4)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(P) != len(s):
        raise ValueError(f"backend returned {len(P)} poses and {len(s)} scores")
    back = np.eye(3) if align is None else np.asarray(align, dtype=np.float64).T
    out: Raw = []
    for pose, score in zip(P, s):
        if not (np.isfinite(pose).all() and np.isfinite(score)):
            continue
        R = back @ pose[:3, :3] @ NATIVE_TO_GRASPNET
        t = back @ pose[:3, 3] + geometry.center * R[:, 0]
        out.append((float(score), t.tolist(), R.tolist(), geometry.width, geometry.height,
                    geometry.depth))
    return out


def _subsample(points: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    if len(points) <= n:
        return points
    return points[np.sort(rng.choice(len(points), n, replace=False))]


@register("graspgenx")
class GraspGenX(Family):
    """GraspGenX cross-embodiment 6-DoF grasp generation for one named gripper.

    ``args``: ``root`` (the GraspGenX checkout, required for the real model);
    ``checkpoint_dir`` (holds ``gen/`` and ``dis/``, each with ``config.yaml`` and one
    ``epoch_*.pth``; default ``<root>/ext/graspgenx_checkpoints/release``); ``gripper_dir``
    (the ``gripper_descriptions`` checkout; default ``<root>/ext/gripper_descriptions``);
    ``gripper`` (default ``franka_panda``, see :data:`GRIPPERS`); ``up`` (default world-up
    direction in the camera frame, default ``[0, -1, 0]``, i.e. an upright camera);
    ``depth_trunc`` (drop points beyond this many metres, default 1.0); ``num_grasps``
    (diffusion samples per call, default 200); ``collision_threshold`` (metres, default
    0.02); ``seed`` (RNG seed reset before each call, default 0). ``backend`` (tests only)
    replaces the model.
    """

    spec = ToolSpec(
        name="detect_grasps",
        description=(
            "Detect 6-DoF grasp pose candidates for one object in a depth image (GraspGenX, "
            "cross-embodiment; the gripper is fixed by the server configuration, one of: "
            + ", ".join(GRIPPERS) + "; default franka_panda). Give depth in metres (HxW), the "
            "3x3 camera intrinsics K, and a segmentation mask (a .npy path, same HxW) with "
            "the object_id of the object to grasp; without a mask every point in range is "
            "treated as one object, so pass workspace [xmin, xmax, ymin, ymax, zmin, zmax] in "
            "metres (camera frame, or `frame` with camera_pose) to cut the scene down to it. "
            "Pass up, the world-up direction in the camera frame even with camera_pose "
            "(default [0, -1, 0], an upright camera; a camera "
            "looking straight down uses [0, 0, -1]). Grasps that collide with the rest of "
            "the visible scene are dropped. Returns grasps sorted by score, each with a "
            "translation [x, y, z] (grasp centre between the fingers) and a 3x3 rotation "
            "(grasp x = approach, y = closing), plus gripper width (maximum opening), height "
            "and depth "
            "in metres; the full grasp array is saved as a .npy and its path returned. "
            "Sampling is seeded, so the same input gives the same grasps (to about 1e-6). "
            "Finding no grasp is not an error: count is 0. " + FRAME_NOTE
        ),
        category="planning",
        params=(
            ParamSpec("depth", "array", description="Depth image in metres, HxW.",
                      array=ArraySpec(dtype="float32", shape=(None, None))),
            k_param(description=K_GRASP_DESCRIPTION),
            ParamSpec("mask", "array", required=False,
                      description="Segmentation mask (.npy path), same HxW as depth, selecting "
                      "the object to grasp.",
                      array=ArraySpec(dtype=None, shape=(None, None))),
            ParamSpec("object_id", "integer", required=False,
                      description="With mask: the object is the pixels equal to this id; without "
                      "it, every labelled pixel."),
            ParamSpec("workspace", "array", required=False,
                      description="[xmin, xmax, ymin, ymax, zmin, zmax] in metres (camera frame, "
                      "or `frame` with camera_pose) to crop the point cloud.",
                      array=ArraySpec(dtype="float64", shape=(6,))),
            ParamSpec("up", "array", required=False,
                      description="World-up direction [x, y, z] in the camera frame (any "
                      "length; camera frame even with camera_pose); default [0, -1, 0].",
                      array=ArraySpec(dtype="float64", shape=(3,))),
            ParamSpec("collision_detection", "boolean", required=False, default=True,
                      description="Drop grasps that collide with the non-object points "
                      "(default true)."),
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
                 gripper_dir: str | None = None, gripper: str = DEFAULT_GRIPPER,
                 up: Any = (0.0, -1.0, 0.0), depth_trunc: float = 1.0, num_grasps: int = 200,
                 collision_threshold: float = 0.02, seed: int = 0,
                 backend: Backend | None = None, **args: Any) -> None:
        super().__init__(root=root, checkpoint_dir=checkpoint_dir, gripper_dir=gripper_dir,
                         gripper=gripper, up=up, depth_trunc=depth_trunc,
                         num_grasps=num_grasps, collision_threshold=collision_threshold,
                         seed=seed, **args)
        if not isinstance(gripper, str) or not gripper:
            raise ValueError(f"gripper must be a gripper name, got {gripper!r}")
        self.root = root
        self.checkpoint_dir = checkpoint_dir
        self.gripper_dir = gripper_dir
        self.gripper = gripper
        rotation_up_to_z(up)  # validate now: a bad config fails at start, not per call
        self.up = np.asarray(up, dtype=np.float64)
        self.depth_trunc = float(depth_trunc)
        self.num_grasps = int(num_grasps)
        self.collision_threshold = float(collision_threshold)
        self.seed = int(seed)
        self.backend = backend

    def load(self) -> None:
        if self.backend is None:
            self.backend = GraspGenXBackend(
                device=self.device, root=self.root, checkpoint_dir=self.checkpoint_dir,
                gripper_dir=self.gripper_dir, gripper=self.gripper,
                num_grasps=self.num_grasps, collision_threshold=self.collision_threshold,
                seed=self.seed)

    def run(self, depth: Any, K: Any, mask: Any = None, object_id: Any = None,
            workspace: Any = None, up: Any = None, collision_detection: bool = True,
            max_results: int = 20, distortion: Any = None, camera_pose: Any = None,
            frame: Any = "base") -> ToolResult:
        try:
            depth = check_depth(depth)
            K, dist, T, out_frame = check_camera(K, depth.shape, distortion, camera_pose, frame)
            max_results = check_max_results(max_results)
            lims = check_limits(workspace) if workspace is not None else None
            align = rotation_up_to_z(self.up if up is None else up)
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
        obj = points if region is None else points[region]
        if len(obj) < MIN_OBJECT_POINTS:
            what = "points in range" if region is None else "valid depth points on the object"
            return ToolResult.success(
                f"only {len(obj)} {what}; GraspGenX needs at least {MIN_OBJECT_POINTS} "
                "(check depth, mask, object_id, depth_trunc and workspace)",
                data={"grasps": [], "count": 0}, frames={"grasps": out_frame})
        rng = np.random.default_rng(self.seed)
        obj = _subsample(obj, MAX_OBJECT_POINTS, rng)
        scene = None
        if collision_detection and region is not None:
            scene = _subsample(points[~region], MAX_SCENE_POINTS, rng)
        obj_a = np.ascontiguousarray(obj @ align.T, dtype=np.float32)
        scene_a = None if scene is None else np.ascontiguousarray(scene @ align.T,
                                                                  dtype=np.float32)

        poses, scores, free = self.backend(obj_a, scene_a, max_results)
        try:
            poses = np.asarray(poses, dtype=np.float64).reshape(-1, 4, 4)
            scores = np.asarray(scores, dtype=np.float64).reshape(-1)
            free = np.asarray(free, dtype=bool).reshape(-1)
            if not (len(poses) == len(scores) == len(free)):
                raise ValueError(f"backend returned {len(poses)} poses, {len(scores)} scores "
                                 f"and {len(free)} collision flags")
            keep = free if scene_a is not None else np.ones_like(free)
            raw = to_graspnet(poses[keep], scores[keep], self.backend.geometry, align)
        except ValueError as exc:
            return ToolResult.failure(ErrorCode.INTERNAL, f"bad model output: {exc}")
        grasps, array = postprocess(to_frame(raw, T), max_results)
        files = {"grasp_array": str(self._save(array))}
        scores_txt = ", ".join(f"{g['score']:.2f}" for g in grasps)
        message = (f"{len(grasps)} grasp(s) for gripper {self.backend.geometry.name}"
                   + (f" (scores: {scores_txt})" if grasps else ""))
        if not grasps and len(free):
            message += f"; all {len(free)} candidates collide with the scene"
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


#: Planner settings, taken from OpenETA's GraspGenX service: GraspMoE (diffusion samples plus
#: oriented-bounding-box candidates on the top and side faces, all scored by the
#: discriminator). ``num_grasps`` is set per tool entry.
PLANNER_KNOBS = {
    "planner": "graspmoe",
    "grasp_threshold": -1.0,
    "topk_num_grasps": -1,
    "moe_num_yaws": 36,
    "moe_z_offsets_cm": (-2.0, 0.0),
    "moe_outlier_threshold": 0.014,
    "moe_outlier_k": 20,
    "moe_obb_mode": "advanced",
    "moe_skip_obb_rule": "auto",
    "moe_obb_density": "dense-topandside",
    "moe_obb_position_spacing_cm": 1.0,
}
#: Points sampled on the gripper collision mesh for the collision check.
COLLISION_SAMPLES = 2000
#: Grasps per batched distance computation in the collision check.
COLLISION_BATCH = 16


def _available_grippers(assets: Path) -> list[str]:
    if not assets.is_dir():
        return []
    return sorted(p.name for p in assets.iterdir() if (p / "config.json").is_file())


class GraspGenXBackend:
    """The real backend: the GraspGenX generator + discriminator on one GPU, one gripper.

    The checkout is put on ``sys.path`` (not pip-installed). The checkpoint and gripper
    directories are passed through GraspGenX's environment variables so its import hook
    never tries to clone anything. Both checkpoints are loaded with ``weights_only=True``.
    GraspGenX's log output and prints go to stderr.
    """

    def __init__(self, device: str, root: str | None, checkpoint_dir: str | None,
                 gripper_dir: str | None, gripper: str, num_grasps: int = 200,
                 collision_threshold: float = 0.02, seed: int = 0) -> None:
        import contextlib
        import os
        import sys

        if not root:
            raise RuntimeError("detect_grasps (graspgenx) needs args.root set to the GraspGenX "
                               "checkout")
        root_path = Path(root).expanduser().resolve()
        if not (root_path / "graspgenx" / "__init__.py").is_file():
            raise RuntimeError(f"not a GraspGenX checkout: {root_path}")
        ckpt = (Path(checkpoint_dir).expanduser().resolve() if checkpoint_dir
                else root_path / "ext" / "graspgenx_checkpoints" / "release")
        gdir = (Path(gripper_dir).expanduser().resolve() if gripper_dir
                else root_path / "ext" / "gripper_descriptions")
        pths = {}
        for part in ("gen", "dis"):
            found = sorted((ckpt / part).glob("epoch_*.pth"))
            if not (ckpt / part / "config.yaml").is_file() or len(found) != 1:
                raise RuntimeError(f"{ckpt / part} must hold config.yaml and one epoch_*.pth")
            pths[part] = found[0]
        assets = gdir / "gripper_descriptions" / "assets"
        gconf = assets / "x_grippers" / gripper / "config.json"
        if not gconf.is_file():
            known = _available_grippers(assets / "x_grippers")
            raise RuntimeError(f"unknown gripper {gripper!r} in {gdir}; available: "
                               f"{', '.join(known) or 'none (wrong gripper_dir?)'}")
        self.geometry = GripperGeometry.from_config(gripper, json.loads(gconf.read_text()))

        os.environ["GRASPGENX_CHECKPOINT_DIR"] = str(ckpt.parent)
        os.environ["GRASPGENX_GRIPPER_CFG_DIR"] = str(gdir)
        if str(root_path) not in sys.path:
            sys.path.insert(0, str(root_path))
        with contextlib.redirect_stdout(sys.stderr):
            import torch
            import trimesh
            from graspgenx.grasp_server import GraspGenXSampler
            from graspgenx.models.grasp_gen import GraspGen
            from graspgenx.samplers import run_planner_on_object
            from graspgenx.utils.checkpoint_io import load_model_cfg
            from graspgenx.utils.collision_filter import filter_colliding_grasps

        if not device.startswith("cuda") or not torch.cuda.is_available():
            raise RuntimeError(f"GraspGenX needs a CUDA device, got {device!r} "
                               f"(CUDA available: {torch.cuda.is_available()})")
        self.torch = torch
        self.device = torch.device(device)
        self.seed = int(seed)
        self.num_grasps = int(num_grasps)
        self.collision_threshold = float(collision_threshold)
        self._plan = run_planner_on_object
        self._collide = filter_colliding_grasps
        with torch.cuda.device(self.device), contextlib.redirect_stdout(sys.stderr):
            cfg = load_model_cfg(str(ckpt / "gen"), str(ckpt / "dis"),
                                 pths["gen"].name, pths["dis"].name)
            model = GraspGen.from_config(cfg.diffusion, cfg.discriminator)
            for part, module in (("gen", model.grasp_generator),
                                 ("dis", model.grasp_discriminator)):
                state = torch.load(pths[part], map_location="cpu", weights_only=True)
                module.load_state_dict(state["model"], strict=True)
                del state
            model = model.to(self.device).eval()
            self.sampler = GraspGenXSampler(cfg, gripper, assets_dir=str(assets), model=model)
        mesh = self.sampler.get_gripper_info().collision_mesh
        pts, _ = trimesh.sample.sample_surface(mesh, COLLISION_SAMPLES, seed=self.seed)
        self.surface_points = np.ascontiguousarray(pts, dtype=np.float32)

    def __call__(self, obj: np.ndarray, scene: np.ndarray | None, limit: int
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        import contextlib
        import random
        import sys

        torch = self.torch
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        with torch.cuda.device(self.device), torch.inference_mode(), \
                contextlib.redirect_stdout(sys.stderr):
            grasps, scores, _tags, _obb = self._plan(
                np.ascontiguousarray(obj, dtype=np.float32), self.sampler,
                num_grasps=self.num_grasps, **PLANNER_KNOBS)
            poses = np.asarray(grasps, dtype=np.float64).reshape(-1, 4, 4)
            scores = np.asarray(scores, dtype=np.float64).reshape(-1)
            free = np.zeros(len(scores), dtype=bool)
            if scene is None or len(scene) == 0:
                free[:] = True
            else:
                order = np.argsort(-scores, kind="stable")
                for i in range(0, len(order), COLLISION_BATCH):
                    idx = order[i:i + COLLISION_BATCH]
                    free[idx] = np.asarray(self._collide(
                        scene_pc=scene, grasp_poses=poses[idx].astype(np.float32),
                        collision_threshold=self.collision_threshold,
                        gripper_surface_points=self.surface_points,
                        batch_size=COLLISION_BATCH, device=self.device), dtype=bool)
                    if free.sum() >= limit:
                        break
        torch.cuda.empty_cache()
        return poses, scores, free
