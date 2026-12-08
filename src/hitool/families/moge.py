"""``estimate_depth``: metric depth from one RGB image with MoGe-2.

The model (``moge.model.v2.MoGeModel``, weights ``Ruicheng/moge-2-vitl-normal``) is built
in :class:`MoGeBackend`; torch and moge are imported only there, inside the tool's own
environment. Everything around the model (checking the intrinsics, turning invalid pixels
into 0, the estimated K, depth statistics, saving the arrays, the colour-mapped preview) is
plain numpy / Pillow and is tested with a fake backend.

The result follows OpenETA's ``estimate_depth`` (UniDepth V2 there): metric depth in metres
and a per-pixel confidence (``confidence_semantics`` ``higher_is_better``), the intrinsics
used as ``{fx, fy, cx, cy}``, the image size and the valid-depth ratio. Depth, confidence and
the valid mask are large arrays, so each is saved to its own ``.npy`` and returned by path in
``files``. MoGe-2 takes the camera as a horizontal field of view only: with K given, fx sets
the FoV and the principal point is assumed central; without K, the FoV is estimated and the
returned K is the estimate (principal point at the image centre).
"""

from __future__ import annotations

import math
import tempfile
import uuid
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from hitool.families.base import Family, register
from hitool.result import ErrorCode, ToolResult
from hitool.spec import ArraySpec, ParamSpec, ToolSpec

#: Smallest width/height (px) accepted; the ViT needs a few patches to say anything useful.
MIN_IMAGE_SIDE = 16

#: Long side (px) of the depth preview image.
PREVIEW_MAX_SIDE = 640

#: Default Hugging Face repo of the MoGe-2 weights (MIT).
DEFAULT_MODEL_ID = "Ruicheng/moge-2-vitl-normal"

#: Colour-map anchors for the preview, near (bright yellow) to far (dark purple).
_CMAP = np.array([
    (252, 253, 191), (252, 137, 97), (183, 55, 121), (81, 18, 124), (0, 0, 4),
], dtype=np.float32)


class Backend(Protocol):
    """What :class:`MoGe` needs from a model: metric depth for one image.

    ``fov_x`` is the horizontal field of view in degrees, or ``None`` to let the model
    estimate it; ``resolution_level`` is in ``[0, 9]`` (higher is slower and finer). Returns
    a dict with ``depth`` (``HxW`` float, metres; non-finite or <= 0 means no depth), and
    optionally ``mask`` (``HxW`` bool, valid pixels), ``confidence`` (``HxW`` float,
    higher is better) and ``K`` (3x3, pixels; the model's own estimate).
    """

    def __call__(self, image: np.ndarray, fov_x: float | None, resolution_level: int
                 ) -> dict[str, Any]:
        ...


def _check_K(value: Any) -> np.ndarray:
    K = np.asarray(value, dtype=np.float64)
    if K.shape != (3, 3):
        raise ValueError(f"K must be a 3x3 intrinsics matrix, got shape {tuple(K.shape)}")
    if not np.all(np.isfinite(K)) or K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError("K must be finite with positive focal lengths fx=K[0,0], fy=K[1,1]")
    return K


def _intrinsics_to_K(value: Any) -> np.ndarray:
    """``{fx, fy, cx, cy}`` (OpenETA's form) to a 3x3 K."""
    if not isinstance(value, dict):
        # ValueError, not TypeError: the worker maps ValueError to INVALID_INPUT
        raise ValueError("intrinsics must be an object {fx, fy, cx, cy}")  # noqa: TRY004
    try:
        fx, fy, cx, cy = (float(value[k]) for k in ("fx", "fy", "cx", "cy"))
    except (KeyError, TypeError, ValueError):
        raise ValueError("intrinsics needs numbers fx, fy, cx, cy") from None
    return _check_K([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


def _check_level(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 9:
        raise ValueError(f"resolution_level must be an integer in [0, 9], got {value!r}")
    return value


def fov_x_from_K(K: np.ndarray, width: int) -> float:
    """Horizontal field of view (degrees) of a ``width``-px image with focal ``K[0, 0]``."""
    return math.degrees(2.0 * math.atan(width / (2.0 * float(K[0, 0]))))


def K_from_normalized(K_norm: np.ndarray, width: int, height: int) -> np.ndarray:
    """Pixel K from MoGe's normalised one (fx, cx in image widths; fy, cy in heights)."""
    Kn = np.asarray(K_norm, dtype=np.float64).reshape(3, 3)
    return np.array([[Kn[0, 0] * width, 0.0, Kn[0, 2] * width],
                     [0.0, Kn[1, 1] * height, Kn[1, 2] * height],
                     [0.0, 0.0, 1.0]])


def postprocess(raw: dict[str, Any], width: int, height: int
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Clean the backend output: ``(depth, valid, confidence)``.

    ``depth`` is float32 ``HxW`` metres with 0 where there is no depth (non-finite, <= 0 or
    outside the model's mask); ``valid`` the matching bool mask; ``confidence`` float32 or
    ``None``. Raises ``ValueError`` if a shape does not match the image.
    """
    depth = np.asarray(raw["depth"], dtype=np.float32).squeeze()
    if depth.shape != (height, width):
        raise ValueError(f"depth shape {depth.shape} does not match image ({height}, {width})")
    valid = np.isfinite(depth) & (depth > 0)
    if raw.get("mask") is not None:
        mask = np.asarray(raw["mask"], dtype=bool).squeeze()
        if mask.shape != depth.shape:
            raise ValueError(f"mask shape {mask.shape} does not match depth {depth.shape}")
        valid &= mask
    depth = np.where(valid, depth, 0.0).astype(np.float32)
    confidence = None
    if raw.get("confidence") is not None:
        confidence = np.asarray(raw["confidence"], dtype=np.float32).squeeze()
        if confidence.shape != depth.shape:
            raise ValueError(
                f"confidence shape {confidence.shape} does not match depth {depth.shape}")
        confidence = np.nan_to_num(confidence, nan=0.0, posinf=0.0, neginf=0.0)
    return depth, valid, confidence


def colorize(depth: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, float, float]:
    """``HxWx3`` uint8 colour map of ``depth`` (near bright, far dark, invalid black).

    The range is the 2nd-98th percentile of the valid depths, returned as ``(lo, hi)``.
    """
    rgb = np.zeros(depth.shape + (3,), dtype=np.uint8)
    if not valid.any():
        return rgb, 0.0, 0.0
    lo, hi = (float(v) for v in np.percentile(depth[valid], [2, 98]))
    if hi <= lo:
        hi = lo + 1e-6
    t = np.clip((depth - lo) / (hi - lo), 0.0, 1.0) * (len(_CMAP) - 1)
    i = np.minimum(t.astype(np.int64), len(_CMAP) - 2)
    f = (t - i)[..., None]
    col = _CMAP[i] * (1 - f) + _CMAP[i + 1] * f
    rgb[valid] = col[valid].astype(np.uint8)
    return rgb, lo, hi


def annotate(depth: np.ndarray, valid: np.ndarray) -> bytes:
    """PNG preview: the colour-mapped depth (long side <= PREVIEW_MAX_SIDE) with its range."""
    from PIL import Image, ImageDraw, ImageFont

    from hitool.images import encode_png

    rgb, lo, hi = colorize(depth, valid)
    img = Image.fromarray(rgb)
    scale = PREVIEW_MAX_SIDE / max(img.size)
    if scale < 1:
        img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))),
                         Image.NEAREST)
    draw = ImageDraw.Draw(img)
    size = max(10, round(max(img.size) / 40))
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1 has no sized default font
        font = ImageFont.load_default()
    if valid.any():
        med = float(np.median(depth[valid]))
        text = f"near {lo:.2f} m (yellow) - far {hi:.2f} m (purple), median {med:.2f} m"
    else:
        text = "no valid depth"
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    draw.rectangle((0, 0, right - left + 8, bottom - top + 8), fill=(255, 255, 255))
    draw.text((4 - left, 4 - top), text, fill=(0, 0, 0), font=font)
    return encode_png(img)


@register("moge")
class MoGe(Family):
    """MoGe-2 monocular metric depth through the moge package.

    ``args``: ``model_id`` (HF repo id or a local ``model.pt``; default
    ``Ruicheng/moge-2-vitl-normal``); ``resolution_level`` (default per call, 0-9, default
    9); ``use_fp16`` (default true on CUDA). ``backend`` (tests only) replaces the model.
    """

    spec = ToolSpec(
        name="estimate_depth",
        description=(
            "Estimate dense metric depth (metres) from one RGB image (monocular, MoGe-2). "
            "Give the image and, if known, the camera intrinsics as a 3x3 K or as "
            "intrinsics {fx, fy, cx, cy}; with them the scale is better. Without them the "
            "field of view is estimated and the estimated K is returned. Returns the depth "
            "as a float32 HxW .npy in metres along the camera z axis (camera frame: origin "
            "at the camera, x right, y down, z forward; 0 = no depth, e.g. sky), a bool "
            "valid-pixel mask .npy, the K used, the image size, depth statistics and a "
            "colour-mapped preview image. This is a learned estimate, not a sensor "
            "measurement: prefer real depth when there is one and keep safety margins."
        ),
        category="perception",
        params=(
            ParamSpec("image", "image", required=False,
                      description="The RGB image (file path, base64 or data URI)."),
            ParamSpec("K", "array", required=False,
                      description="Optional 3x3 intrinsics [[fx,0,cx],[0,fy,cy],[0,0,1]] in "
                      "pixels of this image.",
                      array=ArraySpec(dtype="float64", shape=(3, 3))),
            ParamSpec("intrinsics", "object", required=False,
                      description="Optional intrinsics as {fx, fy, cx, cy} (instead of K)."),
            ParamSpec("rgb", "object", required=False,
                      description="Alternative to image: {format: \"png\", base64: \"...\"}."),
            ParamSpec("resolution_level", "integer", required=False,
                      description="Inference resolution 0-9; higher is finer and slower "
                      "(default 9)."),
            ParamSpec("camera_model", "string", required=False, default="pinhole",
                      description="Camera model; only \"pinhole\" is supported."),
            ParamSpec("camera_id", "string", required=False,
                      description="Optional camera name, echoed in the result."),
            ParamSpec("calibration_profile_id", "string", required=False,
                      description="Optional calibration profile id, echoed in the result."),
            ParamSpec("bundle_id", "string", required=False,
                      description="Optional caller correlation id, echoed in the result."),
        ),
        outputs=(
            ParamSpec("depth", "array", in_files=True,
                      description="Path of the saved float32 depth [height, width] in "
                      "metres (0 = no depth)."),
            ParamSpec("valid_mask", "array", in_files=True,
                      description="Path of the saved bool mask [height, width] of pixels "
                      "with depth."),
            ParamSpec("confidence", "array", in_files=True,
                      description="Path of a float32 per-pixel confidence [height, width], "
                      "higher is better; only when the backend gives one (MoGe-2 does not)."),
            ParamSpec("preview", "string", in_files=True,
                      description="Path of the colour-mapped depth PNG (also returned as an "
                      "image)."),
            ParamSpec("K", "array", description="3x3 intrinsics used (given or estimated)."),
            ParamSpec("intrinsics", "object", description="The same as {fx, fy, cx, cy}."),
            ParamSpec("K_source", "string",
                      description="\"given\" or \"estimated\"."),
            ParamSpec("image_size", "array", description="[width, height] of the input image."),
            ParamSpec("depth_units", "string", description="Always \"metres\"."),
            ParamSpec("valid_depth_ratio", "number",
                      description="Fraction of pixels with depth."),
            ParamSpec("confidence_semantics", "string",
                      description="\"higher_is_better\" when confidence is returned, else "
                      "\"none\"."),
            ParamSpec("depth_stats", "object",
                      description="{min, median, max} of the valid depth, metres."),
            ParamSpec("metadata", "object",
                      description="{model, backend, resolution_level, camera_id, ...}."),
        ),
        frames={"image": "image", "K": "camera", "depth": "camera", "valid_mask": "camera",
                "confidence": "camera", "preview": "image"},
    )

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, resolution_level: int = 9,
                 use_fp16: bool = True, backend: Backend | None = None, **args: Any) -> None:
        super().__init__(model_id=model_id, resolution_level=resolution_level,
                         use_fp16=use_fp16, **args)
        self.model_id = model_id
        self.resolution_level = _check_level(resolution_level)
        self.use_fp16 = bool(use_fp16)
        self.backend = backend

    def load(self) -> None:
        if self.backend is None:
            self.backend = MoGeBackend(self.device, self.model_id, use_fp16=self.use_fp16)

    def run(self, image: np.ndarray | None = None, K: Any = None, intrinsics: Any = None,
            rgb: Any = None, resolution_level: Any = None, camera_model: Any = "pinhole",
            camera_id: Any = None, calibration_profile_id: Any = None,
            bundle_id: Any = None) -> ToolResult:
        try:
            image = _resolve_image(image, rgb)
            if K is not None and intrinsics is not None:
                raise ValueError("give K or intrinsics, not both")
            if K is not None:
                K = _check_K(K)
            elif intrinsics is not None:
                K = _intrinsics_to_K(intrinsics)
            level = (self.resolution_level if resolution_level is None
                     else _check_level(resolution_level))
            if str(camera_model or "pinhole").lower() != "pinhole":
                raise ValueError(f"camera_model {camera_model!r} is not supported; use pinhole")
        except ValueError as exc:
            return ToolResult.failure(ErrorCode.INVALID_INPUT, str(exc))
        height, width = image.shape[:2]
        if height < MIN_IMAGE_SIDE or width < MIN_IMAGE_SIDE:
            return ToolResult.failure(
                ErrorCode.INVALID_INPUT,
                f"image is {width}x{height} px; each side must be at least {MIN_IMAGE_SIDE} px")
        if self.backend is None:
            return ToolResult.failure(ErrorCode.BACKEND_UNAVAILABLE, "the model is not loaded")

        fov_x = fov_x_from_K(K, width) if K is not None else None
        raw = self.backend(image, fov_x, level)
        depth, valid, confidence = postprocess(raw, width, height)
        if not valid.any():
            return ToolResult.failure(ErrorCode.INTERNAL, "the model returned no valid depth")
        if K is not None:
            K_used, source = K, "given"
        elif raw.get("K") is not None:
            K_used, source = np.asarray(raw["K"], dtype=np.float64).reshape(3, 3), "estimated"
        else:
            return ToolResult.failure(ErrorCode.INTERNAL, "no K given and the model gave none")

        files = {"depth": str(self._save("depth", depth)),
                 "valid_mask": str(self._save("valid_mask", valid))}
        if confidence is not None:
            files["confidence"] = str(self._save("confidence", confidence))
        v = depth[valid]
        stats = {"min": round(float(v.min()), 4), "median": round(float(np.median(v)), 4),
                 "max": round(float(v.max()), 4)}
        ratio = round(float(valid.mean()), 4)
        fx, fy, cx, cy = (float(K_used[0, 0]), float(K_used[1, 1]),
                          float(K_used[0, 2]), float(K_used[1, 2]))
        metadata = {
            "model": self.model_id, "backend": "moge2", "resolution_level": level,
            "camera_id": str(camera_id or "camera"), "camera_model": "pinhole",
            "calibration_profile_id": str(calibration_profile_id or ""),
            "bundle_id": str(bundle_id or ""), "used_calibrated_camera": source == "given",
            "fov_x_deg": round(fov_x if fov_x is not None else fov_x_from_K(K_used, width), 3),
        }
        message = (f"depth {width}x{height}, median {stats['median']:.2f} m "
                   f"(range {stats['min']:.2f}-{stats['max']:.2f} m), "
                   f"{ratio:.0%} valid, K {source}")
        frames = {"depth": "camera", "valid_mask": "camera", "K": "camera", "preview": "image"}
        if confidence is not None:
            frames["confidence"] = "camera"
        return ToolResult.success(
            message,
            data={
                "K": [[round(float(x), 4) for x in row] for row in K_used],
                "intrinsics": {"fx": round(fx, 4), "fy": round(fy, 4),
                               "cx": round(cx, 4), "cy": round(cy, 4)},
                "K_source": source,
                "image_size": [int(width), int(height)],
                "depth_units": "metres",
                "valid_depth_ratio": ratio,
                "depth_stats": stats,
                "confidence_semantics": "higher_is_better" if confidence is not None else "none",
                "metadata": metadata,
            },
            files=files,
            images={"preview": annotate(depth, valid)},
            frames=frames,
        )

    def _save(self, key: str, array: np.ndarray) -> Path:
        out = self.output_dir or Path(tempfile.gettempdir()) / "hitool"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"estimate_depth-{key}-{uuid.uuid4().hex[:12]}.npy"
        np.save(path, np.ascontiguousarray(array), allow_pickle=False)
        return path.resolve()


def _resolve_image(image: np.ndarray | None, rgb: Any) -> np.ndarray:
    """The input image: ``image`` (already decoded by the worker) or OpenETA's ``rgb``."""
    if image is not None and rgb is not None:
        raise ValueError("give image or rgb, not both")
    if image is not None:
        return image
    if rgb is None:
        raise ValueError("missing image: give image (path, base64 or data URI) or rgb")
    from hitool.images import ImageError, decode_image

    payload = rgb.get("base64") if isinstance(rgb, dict) else None
    if not isinstance(payload, str) or not payload:
        raise ValueError("rgb must be {format: \"png\", base64: \"...\"}")
    try:
        return decode_image(payload, "rgb")
    except ImageError as exc:
        raise ValueError(str(exc)) from None


class MoGeBackend:
    """The real backend: a MoGe-2 model on one device.

    ``model_id`` is a HF repo id (downloaded through ``huggingface_hub``) or a local
    ``model.pt``. torch and moge are imported here so ``import hitool`` needs neither.
    """

    def __init__(self, device: str, model_id: str = DEFAULT_MODEL_ID,
                 use_fp16: bool = True) -> None:
        import torch
        from moge.model.v2 import MoGeModel

        self.torch = torch
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"device {device} requested but CUDA is not available")
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is not None:
            torch.cuda.set_device(self.device.index)
        source = str(Path(model_id).expanduser()) if Path(model_id).expanduser().exists() \
            else model_id
        self.model = MoGeModel.from_pretrained(source).to(self.device).eval()
        self.use_fp16 = use_fp16 and self.device.type == "cuda"

    def __call__(self, image: np.ndarray, fov_x: float | None, resolution_level: int
                 ) -> dict[str, Any]:
        torch = self.torch
        h, w = image.shape[:2]
        x = torch.from_numpy(np.array(image, dtype=np.uint8, copy=True)).to(self.device)
        x = x.permute(2, 0, 1).float() / 255.0
        with torch.inference_mode():
            out = self.model.infer(x, resolution_level=resolution_level, fov_x=fov_x,
                                   use_fp16=self.use_fp16)
        result = {
            "depth": out["depth"].float().cpu().numpy(),
            "mask": out["mask"].cpu().numpy() if "mask" in out else None,
            "K": K_from_normalized(out["intrinsics"].float().cpu().numpy(), w, h)
            if "intrinsics" in out else None,
        }
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return result
