"""``predict_placement``: candidate 6-DoF placement poses for a held object, with AnyPlace.

AnyPlace (``ac-rad/anyplace``, the low-level pose-prediction model) takes two camera-frame
point clouds, the object to place and the placement region, and returns rigid transforms
``T`` (4x4) such that ``p_placed = R @ p + t`` moves the object's points onto a placement.
The model is built in :meth:`AnyPlace.load`; torch, torch-cluster and the ``anyplace``
package are imported only there. Everything around the model (back-projecting depth through
the masks, point-count checks, checking the transforms are rigid, moving a grasp along with
the object, saving the array, the annotated image) is plain numpy and is tested with a fake
backend.

The clouds come either directly (``object_points`` / ``region_points``, ``(N, 3)`` metres)
or from one aligned depth image with intrinsics ``K`` and two masks (as in OpenETA's
AnyPlace server). With ``grasp`` (a ``detect_grasps`` result on the object), each candidate
also carries ``place_grasp``, the gripper pose that puts the object there:
``R_place = R_T @ R_grasp``, ``t_place = R_T @ t_grasp + t_T``. The depth is back-projected
through :func:`hitool.geometry.depth_to_points`, so a lens distortion is undone. With
``camera_pose`` (``P = T_frame_camera``) the 3D inputs and outputs are in ``frame``: the
clouds and ``grasp`` are moved to the camera frame for the model, a candidate ``T`` (a motion,
not a pose) comes back as ``P @ T @ P^-1`` and ``place_grasp`` (a pose) as ``P @ G``. The
candidates are unranked:
the multitask checkpoint runs without its success classifier, so every candidate scores the
same and the order is the model's.
"""

from __future__ import annotations

import tempfile
import uuid
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from hitool import geometry as geo
from hitool.families._grasp import FRAME_NOTE, K_GRASP_DESCRIPTION, camera_params
from hitool.families.base import Family, register
from hitool.geometry import intrinsics_from, k_param
from hitool.result import ErrorCode, ToolResult
from hitool.spec import ArraySpec, ParamSpec, ToolSpec

#: AnyPlace downsamples each cloud to this many points (farthest point sampling); fewer
#: input points than this is an error inside torch-cluster, so it is the minimum.
MIN_POINTS = 1024

#: Upper bounds on the input clouds (OpenETA's limits), to keep GPU memory bounded.
MAX_OBJECT_POINTS = 200_000
MAX_REGION_POINTS = 500_000

#: Bounds on how many candidates one call asks the model for.
MAX_CANDIDATES = 32

#: Smallest depth side (px) accepted.
MIN_DEPTH_SIDE = 4

#: Candidate colours in the annotated image (cycled).
PALETTE = (
    (230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180),
    (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128),
)


class Backend(Protocol):
    """What :class:`AnyPlace` needs from the model: placement transforms for two clouds."""

    def __call__(self, object_points: np.ndarray, region_points: np.ndarray,
                 num_candidates: int, seed: int) -> np.ndarray:
        """``(K, 4, 4)`` transforms moving ``object_points`` onto ``region_points``.

        Both clouds are ``(N, 3)`` float32 metres in the same (camera) frame.
        """


def _check_points(value: Any, name: str, max_points: int) -> np.ndarray:
    pts = np.asarray(value)
    if pts.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a numeric array, got dtype {pts.dtype}")
    pts = pts.astype(np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"{name} must be an (N, 3) array in metres, got shape {tuple(pts.shape)}")
    pts = pts[np.isfinite(pts).all(axis=1)]
    if pts.shape[0] < MIN_POINTS:
        raise ValueError(f"{name} has {pts.shape[0]} valid points; AnyPlace needs at least "
                         f"{MIN_POINTS}")
    if pts.shape[0] > max_points:
        raise ValueError(f"{name} has {pts.shape[0]} points; at most {max_points} accepted "
                         "(downsample it first)")
    return np.ascontiguousarray(pts)


def _check_K(value: Any, depth: Any = None, distortion: Any = None
             ) -> tuple[np.ndarray, geo.Distortion]:
    """``(K, distortion)`` of a matrix or an intrinsics object; checked against ``depth``'s size."""
    shape = np.shape(depth) if depth is not None else ()
    size = (shape[1], shape[0]) if len(shape) == 2 else None
    return intrinsics_from(value, image_size=size, distortion=distortion)


def _mask(value: Any, name: str, shape: tuple[int, int], label: Any) -> np.ndarray:
    m = np.asarray(value)
    if m.shape != shape:
        raise ValueError(f"{name} shape {tuple(m.shape)} does not match depth {shape}")
    if label is not None:
        return m == int(label)
    return m.astype(bool) if m.dtype == bool else m != 0


def masked_points(depth: np.ndarray, K: np.ndarray, mask: np.ndarray, depth_trunc: float,
                  distortion: geo.Distortion = geo.NO_DISTORTION) -> np.ndarray:
    """Back-project the ``mask`` pixels of ``depth`` (metres) through ``K``: ``(N, 3)`` float32.

    Camera frame: origin at the camera, x right, y down, z forward. Keeps ``0 < z < depth_trunc``
    (and drops a pixel whose ray is undefined under ``distortion``).
    """
    keep = mask & (depth > 0) & (depth < depth_trunc)
    return geo.depth_to_points(depth, K, distortion, mask=keep)[0].astype(np.float32)


def check_grasp(value: Any) -> tuple[np.ndarray, np.ndarray]:
    """``(translation (3,), rotation (3, 3))`` from a ``detect_grasps`` grasp dict."""
    if not isinstance(value, dict):
        raise ValueError("grasp must be an object {translation: [x, y, z], rotation: 3x3}")  # noqa: TRY004 (ValueError -> INVALID_INPUT)
    try:
        t = np.asarray(value["translation"], dtype=np.float64)
        R = np.asarray(value["rotation"], dtype=np.float64)
    except KeyError as exc:
        raise ValueError(f"grasp is missing {exc.args[0]!r}") from None
    except (TypeError, ValueError):
        raise ValueError("grasp translation and rotation must be numbers") from None
    if t.shape != (3,) or R.shape != (3, 3):
        raise ValueError("grasp needs translation [x, y, z] and a 3x3 rotation")
    if not (np.isfinite(t).all() and np.isfinite(R).all()) or not is_rotation(R, atol=1e-3):
        raise ValueError("grasp rotation must be a finite proper rotation matrix")
    return t, R


def is_rotation(R: np.ndarray, atol: float = 1e-4) -> bool:
    return bool(R.shape == (3, 3) and np.allclose(R.T @ R, np.eye(3), atol=atol)
                and abs(np.linalg.det(R) - 1.0) < atol)


def postprocess(raw: Any, num_candidates: int, grasp: tuple[np.ndarray, np.ndarray] | None
                ) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Check the model's transforms and turn them into result dicts.

    Returns the candidates (``transform`` 4x4, ``rotation`` 3x3, ``translation``, and
    ``place_grasp`` when ``grasp`` is given) and the ``(K, 4, 4)`` float64 array. Raises
    ``RuntimeError`` if the model returned something that is not ``num_candidates`` rigid
    transforms.
    """
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None]
    if arr.ndim != 3 or arr.shape[1:] != (4, 4) or arr.shape[0] != num_candidates:
        raise RuntimeError(f"AnyPlace returned shape {tuple(arr.shape)}, expected "
                           f"({num_candidates}, 4, 4)")
    if not np.isfinite(arr).all():
        raise RuntimeError("AnyPlace returned a non-finite transform")
    out = []
    for T in arr:
        if not (np.allclose(T[3], [0, 0, 0, 1], atol=1e-6) and is_rotation(T[:3, :3])):
            raise RuntimeError("AnyPlace returned a transform that is not rigid")
        R, t = T[:3, :3], T[:3, 3]
        cand: dict[str, Any] = {
            "transform": [[round(float(v), 6) for v in row] for row in T],
            "rotation": [[round(float(v), 6) for v in row] for row in R],
            "translation": [round(float(v), 6) for v in t],
        }
        if grasp is not None:
            gt, gR = grasp
            cand["place_grasp"] = {
                "translation": [round(float(v), 6) for v in R @ gt + t],
                "rotation": [[round(float(v), 6) for v in row] for row in R @ gR],
            }
        out.append(cand)
    return out, arr


def project(points: np.ndarray, K: np.ndarray,
            distortion: geo.Distortion = geo.NO_DISTORTION) -> tuple[np.ndarray, np.ndarray]:
    """Pixel coordinates ``(u, v)`` of camera-frame ``points`` in front of the camera."""
    p = points[points[:, 2] > 1e-6]
    if distortion.is_none:
        u = K[0, 0] * p[:, 0] / p[:, 2] + K[0, 2]
        v = K[1, 1] * p[:, 1] / p[:, 2] + K[1, 2]
        return u, v
    uv = geo.project(p, K, distortion)[0]
    ok = np.isfinite(uv).all(axis=1)
    return uv[ok, 0], uv[ok, 1]


def to_frame(arr: np.ndarray, P: np.ndarray | None) -> np.ndarray:
    """Camera-frame motions ``(K, 4, 4)`` expressed in the frame of ``P`` (``T_frame_camera``).

    A candidate moves points, ``p' = T p``; with ``q = P p`` that is ``q' = P T P^-1 q``.
    """
    if P is None:
        return arr
    return P[None] @ arr @ geo.invert(P)[None]


def annotate(image: np.ndarray, K: np.ndarray, region_points: np.ndarray,
             object_points: np.ndarray, transforms: np.ndarray, max_draw: int = 4000,
             distortion: geo.Distortion = geo.NO_DISTORTION) -> bytes:
    """PNG of ``image`` with the region dimmed-grey and each placed object cloud in a colour."""
    from hitool.images import encode_png

    canvas = image.copy()
    h, w = canvas.shape[:2]
    rng = np.random.default_rng(0)

    def splat(points: np.ndarray, color: tuple[int, int, int]) -> None:
        if points.shape[0] > max_draw:
            points = points[rng.choice(points.shape[0], max_draw, replace=False)]
        u, v = project(points, K, distortion)
        u, v = np.round(u).astype(int), np.round(v).astype(int)
        ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        canvas[v[ok], u[ok]] = color

    splat(region_points, (200, 200, 200))
    obj_h = np.concatenate([object_points, np.ones((object_points.shape[0], 1),
                                                   np.float32)], axis=1)
    for i in reversed(range(len(transforms))):   # candidate 0 drawn last, on top
        placed = (obj_h @ transforms[i].T)[:, :3]
        splat(placed, PALETTE[i % len(PALETTE)])
    return encode_png(canvas)


def _check_int(value: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}], got {value!r}")
    return value


@register("anyplace")
class AnyPlace(Family):
    """AnyPlace placement-pose prediction through the ``anyplace`` package.

    ``args``: ``checkpoint`` (path to the multitask ``model.pth``, required for the real
    model); ``source_dir`` (the ``anyplace/`` package directory of the ac-rad/anyplace
    checkout, which holds the configs); ``config`` (inference config, relative to
    ``<source_dir>/config/full_eval_cfgs``, default the upstream multitask inference config);
    ``depth_trunc`` (metres, default 3.0); ``seed`` (default 0). ``backend`` (tests only)
    replaces the model.
    """

    spec = ToolSpec(
        name="predict_placement",
        description=(
            "Predict candidate 6-DoF placement poses for an object (AnyPlace), e.g. where to "
            "put a held cup on a shelf. Give the object and the placement region either as "
            "point clouds (object_points, region_points: .npy paths of (N, 3) metres in the "
            "camera frame, at least 1024 points each) or as one depth image in metres with "
            "intrinsics K and two masks (object_mask, region_mask: .npy paths, same HxW; with "
            "object_id / region_id, pixels equal to that id). Returns candidates, each a 4x4 "
            "transform T that moves the object's points p to p' = R p + t. Pass grasp (one "
            "detect_grasps grasp on the object, {translation, rotation}) to also get "
            "place_grasp, the gripper pose that puts the object there. Candidates are unranked "
            "(the model has no score). " + FRAME_NOTE + " Here that covers object_points, "
            "region_points, grasp, the candidates' transform and place_grasp."
        ),
        category="planning",
        params=(
            ParamSpec("object_points", "array", required=False,
                      description="(N, 3) cloud of the object to place, metres, camera frame "
                      "(`frame` with camera_pose).",
                      array=ArraySpec(dtype="float32", shape=(None, 3))),
            ParamSpec("region_points", "array", required=False,
                      description="(N, 3) cloud of the placement region, same frame.",
                      array=ArraySpec(dtype="float32", shape=(None, 3))),
            ParamSpec("depth", "array", required=False,
                      description="Depth image in metres, HxW (instead of the clouds).",
                      array=ArraySpec(dtype="float32", shape=(None, None))),
            k_param(required=False, description=K_GRASP_DESCRIPTION + " Give it with depth."),
            ParamSpec("object_mask", "array", required=False,
                      description="Mask of the object (.npy path), same HxW as depth.",
                      array=ArraySpec(dtype=None, shape=(None, None))),
            ParamSpec("object_id", "integer", required=False,
                      description="With object_mask: object pixels equal this id."),
            ParamSpec("region_mask", "array", required=False,
                      description="Mask of the placement region (.npy path), same HxW.",
                      array=ArraySpec(dtype=None, shape=(None, None))),
            ParamSpec("region_id", "integer", required=False,
                      description="With region_mask: region pixels equal this id."),
            ParamSpec("image", "image", required=False,
                      description="Optional RGB image (same size as depth, needs K) to draw "
                      "the candidates on."),
            ParamSpec("grasp", "object", required=False,
                      description="Optional grasp on the object {translation: [x,y,z], "
                      "rotation: 3x3}, camera frame (`frame` with camera_pose), e.g. from "
                      "detect_grasps with the same camera_pose."),
            ParamSpec("num_candidates", "integer", required=False, default=5,
                      description=f"How many candidates to sample, 1..{MAX_CANDIDATES}."),
            *camera_params(),
        ),
        outputs=(
            ParamSpec("candidates", "array",
                      description="[{transform: 4x4, rotation: 3x3, translation: [x,y,z], "
                      "place_grasp?: {translation, rotation}}], camera frame (`frame` with "
                      "camera_pose), unranked."),
            ParamSpec("count", "integer", description="Number of candidates."),
            ParamSpec("object_points", "integer", description="Points in the object cloud."),
            ParamSpec("region_points", "integer", description="Points in the region cloud."),
            ParamSpec("transforms", "array", in_files=True,
                      description="Path of the saved float64 array [count, 4, 4]."),
            ParamSpec("annotated", "string", in_files=True,
                      description="With image and K: path of the annotated PNG."),
        ),
        # object_points, region_points, grasp, candidates, transforms: camera, or `frame`
        # with camera_pose (the result's frames say which)
        frames={"depth": "camera", "K": "camera"},
    )

    def __init__(self, checkpoint: str | None = None, source_dir: str | None = None,
                 config: str = "anyplace_inference/vial_insertion/"
                               "anyplace_diffusion_molmocrop_multitask.yaml",
                 depth_trunc: float = 3.0, seed: int = 0, backend: Backend | None = None,
                 **args: Any) -> None:
        super().__init__(checkpoint=checkpoint, source_dir=source_dir, config=config,
                         depth_trunc=depth_trunc, seed=seed, **args)
        self.checkpoint = checkpoint
        self.source_dir = source_dir
        self.config = config
        self.depth_trunc = float(depth_trunc)
        self.seed = int(seed)
        self.backend = backend

    def load(self) -> None:
        if self.backend is None:
            self.backend = AnyPlaceBackend(self.device, self.checkpoint, self.source_dir,
                                           self.config)

    def run(self, object_points: Any = None, region_points: Any = None, depth: Any = None,
            K: Any = None, object_mask: Any = None, object_id: Any = None,
            region_mask: Any = None, region_id: Any = None, image: np.ndarray | None = None,
            grasp: Any = None, num_candidates: int = 5, distortion: Any = None,
            camera_pose: Any = None, frame: Any = "base") -> ToolResult:
        try:
            num_candidates = _check_int(num_candidates, "num_candidates", 1, MAX_CANDIDATES)
            Pf, out_frame = geo.output_frame(camera_pose, frame)
            obj, region, K, dist = self._clouds(object_points, region_points, depth, K,
                                                object_mask, object_id, region_mask, region_id,
                                                distortion, Pf)
            g = check_grasp(grasp) if grasp is not None else None   # in out_frame
            if image is not None:
                if K is None:
                    raise ValueError("image needs K to project the candidates")
                if depth is not None and image.shape[:2] != np.asarray(depth).shape:
                    raise ValueError("image size does not match depth")
        except ValueError as exc:
            return ToolResult.failure(ErrorCode.INVALID_INPUT, str(exc))
        if self.backend is None:
            return ToolResult.failure(ErrorCode.BACKEND_UNAVAILABLE, "the model is not loaded")
        raw = self.backend(obj, region, num_candidates, self.seed)
        if Pf is None:
            candidates, arr = postprocess(raw, num_candidates, g)
            cam = arr
        else:
            # check the model's camera-frame output, then express it in `frame`; place_grasp
            # comes out right there: (P T P^-1)(P G_cam) = P (T G_cam)
            cam = postprocess(raw, num_candidates, None)[1]
            candidates, arr = postprocess(to_frame(cam, Pf), num_candidates, g)
        files = {"transforms": str(self._save(arr))}
        images = {}
        if image is not None:
            images["annotated"] = annotate(image, K, region, obj, cam, distortion=dist)
        return ToolResult.success(
            f"{len(candidates)} placement candidate(s) (unranked)",
            data={"candidates": candidates, "count": len(candidates),
                  "object_points": int(obj.shape[0]), "region_points": int(region.shape[0])},
            files=files, images=images,
            frames={"candidates": out_frame, "transforms": out_frame},
        )

    def _clouds(self, object_points, region_points, depth, K, object_mask, object_id,
                region_mask, region_id, distortion=None, P=None):
        """``(object cloud, region cloud, K or None, distortion)``, the clouds camera-frame.

        Direct clouds are given in the frame of ``P`` (``T_frame_camera``) when it is set.
        """
        direct = object_points is not None or region_points is not None
        masked = depth is not None or object_mask is not None or region_mask is not None
        if direct and masked:
            raise ValueError("give either object_points + region_points, or depth + K + "
                             "object_mask + region_mask, not both")
        if K is not None:
            Kc, dist = _check_K(K, depth, distortion)
        else:
            Kc, dist = None, geo.check_distortion(distortion)
        if direct:
            if object_points is None or region_points is None:
                raise ValueError("object_points and region_points must be given together")
            obj = _check_points(object_points, "object_points", MAX_OBJECT_POINTS)
            reg = _check_points(region_points, "region_points", MAX_REGION_POINTS)
            if P is not None:
                Pc = geo.invert(P)
                obj = geo.transform(obj, Pc).astype(np.float32)
                reg = geo.transform(reg, Pc).astype(np.float32)
            return obj, reg, Kc, dist
        if depth is None or Kc is None or object_mask is None or region_mask is None:
            raise ValueError("give object_points + region_points, or depth + K + object_mask "
                             "+ region_mask")
        d = np.asarray(depth, dtype=np.float32)
        if d.ndim != 2 or min(d.shape) < MIN_DEPTH_SIDE:
            raise ValueError(f"depth must be a 2D HxW array in metres, got shape {d.shape}")
        om = _mask(object_mask, "object_mask", d.shape, object_id)
        rm = _mask(region_mask, "region_mask", d.shape, region_id)
        obj = masked_points(d, Kc, om, self.depth_trunc, dist)
        reg = masked_points(d, Kc, rm, self.depth_trunc, dist)
        return (_check_points(obj, "object (masked depth)", MAX_OBJECT_POINTS),
                _check_points(reg, "region (masked depth)", MAX_REGION_POINTS), Kc, dist)

    def _save(self, arr: np.ndarray) -> Path:
        out = self.output_dir or Path(tempfile.gettempdir()) / "hitool"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"predict_placement-{uuid.uuid4().hex[:12]}.npy"
        np.save(path, np.ascontiguousarray(arr, dtype=np.float64), allow_pickle=False)
        return path.resolve()


class _NoOpVisualizer:
    """Stands in for meshcat.Visualizer, which AnyPlace calls throughout inference."""

    def __getitem__(self, _name: str) -> _NoOpVisualizer:
        return self

    def __getattr__(self, _name: str) -> Any:
        return lambda *a, **k: None


class AnyPlaceBackend:
    """The real backend: the AnyPlace multitask diffusion model on one GPU (CUDA only)."""

    def __init__(self, device: str, checkpoint: str | None, source_dir: str | None,
                 config: str) -> None:
        import contextlib
        import os
        import sys

        if not checkpoint or not Path(checkpoint).is_file():
            raise RuntimeError(f"predict_placement needs args.checkpoint (model.pth), got "
                               f"{checkpoint!r}")
        if not source_dir or not (Path(source_dir) / "config" / "full_eval_cfgs").is_dir():
            raise RuntimeError("predict_placement needs args.source_dir set to the anyplace/ "
                               f"package directory of ac-rad/anyplace, got {source_dir!r}")
        # anyplace's path_util reads these at call time
        os.environ["ANYPLACE_SOURCE_DIR"] = str(source_dir)
        os.environ.setdefault("ANYPLACE_DATA_DIR", str(source_dir))

        import torch
        from anyplace.model.transformer.policy import NSMTransformerSingleTransformationRegression
        from anyplace.utils import config_util, util
        from anyplace.utils.anyplace.multistep_pose_regression_anyplace import (
            policy_inference_methods_dict,
        )
        from anyplace.utils.mesh_util import three_util

        if not device.startswith("cuda") or not torch.cuda.is_available():
            raise RuntimeError(f"predict_placement needs a CUDA device, got {device!r}")
        # anyplace calls a bare .cuda() everywhere, which lands on the current device
        torch.cuda.set_device(torch.device(device))
        self.torch = torch
        cfg_path = Path(source_dir) / "config" / "full_eval_cfgs" / config
        args = config_util.recursive_attr_dict(
            config_util.load_config(str(cfg_path), demo_train_eval="eval"))
        with contextlib.redirect_stdout(sys.stderr):
            ckpt = torch.load(checkpoint, map_location="cpu")
            config_util.update_recursive(args.model.refine_pose, config_util.recursive_attr_dict(
                ckpt["args"]["model"]["refine_pose"]))
            pr_type = args.model.refine_pose.type
            if pr_type != "nsm_transformer":
                raise RuntimeError(f"unsupported AnyPlace refine_pose type {pr_type!r}")
            pr_args = config_util.copy_attr_dict(args.model[pr_type])
            if args.model.refine_pose.get("model_kwargs") is not None:
                config_util.update_recursive(pr_args, args.model.refine_pose.model_kwargs[pr_type])
            model = NSMTransformerSingleTransformationRegression(
                mc_vis=_NoOpVisualizer(), feat_dim=args.model.refine_pose.feat_dim, **pr_args)
            model.load_state_dict(ckpt["refine_pose_model_state_dict"])
            self.model = model.cuda().eval()
            if hasattr(self.model, "eval_sample"):
                self.model.set_eval_sample(True)
        reso = args.data.voxel_grid.reso_grid
        raster = three_util.get_raster_points(reso, padding=args.data.voxel_grid.padding)
        self.raster_pts = raster.reshape(reso, reso, reso, 3).transpose(2, 1, 0, 3).reshape(-1, 3)
        self.rot_grid = util.generate_healpix_grid(size=args.data.rot_grid_samples)
        args.data.rot_grid_bins = self.rot_grid.shape[0]
        args.data.coarse_aff.scene_scale = 1.0 / float(np.max(args.data.coarse_aff.scene_extents))
        self.args = args
        self.infer = policy_inference_methods_dict[args.experiment.eval.inference_method]

    def __call__(self, object_points: np.ndarray, region_points: np.ndarray,
                 num_candidates: int, seed: int) -> np.ndarray:
        import contextlib
        import random
        import sys

        torch = self.torch
        args, ev = self.args, self.args.experiment.eval
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        mesh_dict = {"parent_file": None, "parent_scale": None, "parent_pose": None,
                     "child_file": None, "child_scale": None, "child_pose": None, "multi": True}
        with torch.no_grad(), contextlib.redirect_stdout(sys.stderr):
            out = self.infer(
                _NoOpVisualizer(), region_points.astype(np.float64),
                object_points.astype(np.float64), None, self.model, None,
                scene_mean=args.data.coarse_aff.scene_mean,
                scene_scale=args.data.coarse_aff.scene_scale,
                grid_pts=self.raster_pts, rot_grid=self.rot_grid, viz=False,
                n_iters=ev.n_refine_iters, no_parent_crop=not args.experiment.parent_crop,
                return_top=not ev.return_rand, with_coll=ev.with_coll,
                run_affordance=ev.run_affordance, init_k_val=num_candidates,
                no_sc_score=ev.no_success_classifier, init_parent_mean=ev.init_parent_mean_pos,
                init_orig_ori=ev.init_orig_ori, refine_anneal=ev.refine_anneal,
                mesh_dict=mesh_dict, add_per_iter_noise=ev.add_per_iter_noise,
                per_iter_noise_kwargs=ev.per_iter_noise_kwargs,
                variable_size_crop=ev.variable_size_crop,
                timestep_emb_decay_factor=ev.timestep_emb_decay_factor,
                remove_redundant_pose=ev.remove_redundant_pose,
                gt_child_cent=None, export_viz=False, export_viz_dirname=None,
                export_viz_relative_trans_guess=None, iteration=0)
        torch.cuda.empty_cache()
        return np.asarray(out, dtype=np.float64)
