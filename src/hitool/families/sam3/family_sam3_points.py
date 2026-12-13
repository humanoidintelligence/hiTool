"""``segment_points``: segment one object from pixel point and box prompts with SAM3.

This is the ``points`` branch of segmentation (``sam3.py``, tool ``segment``, is the text
``prompt`` branch). The model is SAM3 built with its instance-interactive (SAM 1 task)
head, ``build_sam3_image_model(enable_inst_interactivity=True)``, and queried with
``model.predict_inst(state, point_coords=, point_labels=, box=, multimask_output=)``, which
forwards to the SAM 1 predictor's ``predict``: ``box`` is one ``(4,)`` ``[x0, y0, x1, y1]``
array in pixels of the original image, either prompt may be ``None``. torch and sam3 are
imported only in :meth:`Sam3Points.load`.

The points describe one object: label 1 marks a pixel on it, label 0 a pixel that is not.
A box around the object can be given with or without points.
With ``multimask_output`` (the default) SAM3 returns three candidate masks for that object
at different extents (e.g. part, object, object plus surroundings), each with its predicted
mask quality (IoU) as the score; otherwise one mask. Candidates are sorted by score and an
empty candidate mask is dropped. Boxes are computed from the masks (half-open pixel bounds).
Masks are saved to one ``.npy`` file (bool ``[count, H, W]``), as for ``segment``.
"""

from __future__ import annotations

import contextlib
import math
import tempfile
import uuid
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from hitool.families.base import Family, register
from hitool.families.sam3.family_sam3 import MIN_IMAGE_SIDE, PALETTE
from hitool.result import ErrorCode, ToolResult
from hitool.spec import ArraySpec, ParamSpec, ToolSpec

#: At most this many points per request (as OpenETA's segment_points).
MAX_POINTS = 64

#: Marker colours on the annotated image: positive (label 1) and negative (label 0) points.
POSITIVE_COLOR = (0, 255, 0)
NEGATIVE_COLOR = (255, 0, 0)


class Backend(Protocol):
    """What :class:`Sam3Points` needs from a model: candidate masks for one set of points."""

    def __call__(self, image: np.ndarray, points: np.ndarray | None, labels: np.ndarray | None,
                 multimask_output: bool, box: np.ndarray | None = None
                 ) -> list[tuple[float, np.ndarray]]:
        """``(score, mask)`` per candidate, any order; ``mask`` is ``HxW`` bool.

        ``points`` / ``labels`` are ``None`` for a box-only prompt; ``box`` is float32 ``(4,)``
        ``[x0, y0, x1, y1]`` or ``None``.
        """


def check_points(points: np.ndarray, labels: np.ndarray, width: int, height: int
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Validate the point prompt; returns ``points`` as float32 ``[N, 2]`` and ``labels`` as
    int32 ``[N]``. Raises ``ValueError`` with a message for the caller."""
    pts = np.asarray(points, dtype=np.float64)
    lab = np.asarray(labels)
    n = pts.shape[0]
    if n < 1 or n > MAX_POINTS:
        raise ValueError(f"points must hold 1 to {MAX_POINTS} [x, y] pixels, got {n}")
    if lab.shape != (n,):
        raise ValueError(f"labels must have one entry per point ({n}), got shape {lab.shape}")
    if not np.all(np.isfinite(pts)):
        raise ValueError("point coordinates must be finite numbers")
    if lab.dtype.kind not in "biuf" or not np.all(np.isin(lab, (0, 1))):
        raise ValueError("each label must be 1 (on the object) or 0 (not on it)")
    if not np.any(lab == 1):
        raise ValueError("at least one point needs label 1 (on the object)")
    outside = [(float(x), float(y)) for x, y in pts
               if not (0 <= x < width and 0 <= y < height)]
    if outside:
        raise ValueError(
            f"point(s) {outside} outside the {width}x{height} image; use pixel coordinates "
            "of the input image (origin top-left, x right, y down)"
        )
    return pts.astype(np.float32), lab.astype(np.int32)


def check_box(box: Any, width: int, height: int) -> np.ndarray:
    """Validate a box prompt ``[x0, y0, x1, y1]`` (pixels, ``x0 < x1``, ``y0 < y1``, inside
    ``[0, width] x [0, height]``); returns it as float32 ``(4,)``. Raises ``ValueError``."""
    b = np.asarray(box, dtype=np.float64).ravel()
    if b.shape != (4,) or not np.all(np.isfinite(b)):
        raise ValueError("box must be four finite numbers [x0, y0, x1, y1] in pixels")
    x0, y0, x1, y1 = (float(v) for v in b)
    if not (x0 < x1 and y0 < y1):
        raise ValueError(f"box {b.tolist()} needs x0 < x1 and y0 < y1 ([x0, y0, x1, y1])")
    if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
        raise ValueError(f"box {b.tolist()} extends outside the {width}x{height} image")
    return b.astype(np.float32)


def _check_multimask(value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"multimask_output must be true or false, got {value!r}")  # noqa: TRY004
    return value


def mask_box(mask: np.ndarray) -> list[float]:
    """Half-open pixel bounds ``[x0, y0, x1, y1]`` of a non-empty mask."""
    ys, xs = np.nonzero(mask)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def postprocess(raw: list[tuple[float, np.ndarray]], width: int, height: int
                ) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Drop empty or non-finite candidates, box them from the mask and sort by score.

    Returns the candidate summaries (``{score, box, area}``, score descending) and a stacked
    bool mask array ``[count, H, W]`` in the same order.
    """
    kept = []
    for score, mask in raw:
        score = float(score)
        m = np.asarray(mask, dtype=bool)
        if m.shape != (height, width):
            raise ValueError(f"mask shape {m.shape} does not match image ({height}, {width})")
        if not math.isfinite(score) or not m.any():
            continue
        kept.append((score, m))
    kept.sort(key=lambda t: t[0], reverse=True)
    instances = [{"score": round(s, 4), "box": mask_box(m), "area": int(m.sum())}
                 for s, m in kept]
    masks = (np.stack([m for _, m in kept], axis=0) if kept
             else np.zeros((0, height, width), dtype=bool))
    return instances, masks


def annotate(image: np.ndarray, instances: list[dict[str, Any]], masks: np.ndarray,
             points: np.ndarray, labels: np.ndarray, box: np.ndarray | None = None) -> bytes:
    """PNG of ``image`` with the top candidate's mask tinted, every candidate's box and
    ``#rank score`` drawn, the prompt points marked (green on, red not on the object) and
    the prompt box, if any, outlined in green."""
    from PIL import Image, ImageDraw, ImageFont

    from hitool.images import encode_png

    canvas = image.astype(np.float32)
    if len(instances):
        color = np.array(PALETTE[0], dtype=np.float32)
        canvas[masks[0]] = 0.5 * canvas[masks[0]] + 0.5 * color
    img = Image.fromarray(canvas.astype(np.uint8))
    draw = ImageDraw.Draw(img)
    size = max(12, round(max(img.size) / 45))
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1 has no sized default font
        font = ImageFont.load_default()
    line = max(2, round(max(img.size) / 300))
    for i in reversed(range(len(instances))):  # highest score drawn last, on top
        color = PALETTE[i % len(PALETTE)]
        x0, y0, x1, y1 = instances[i]["box"]
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=color, width=line)
        text = f"#{i} {instances[i]['score']:.2f}"
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        tw, th = right - left + 6, bottom - top + 6
        ty = y0 - th if y0 - th >= 0 else y0
        draw.rectangle((x0, ty, x0 + tw, ty + th), fill=color)
        draw.text((x0 + 3 - left, ty + 3 - top), text, fill=(255, 255, 255), font=font)
    if box is not None:
        bx0, by0, bx1, by1 = (float(v) for v in box)
        draw.rectangle((bx0, by0, bx1 - 1, by1 - 1), outline=POSITIVE_COLOR, width=line)
    r = max(3, round(max(img.size) / 160))
    for (x, y), lab in zip(points, labels):
        fill = POSITIVE_COLOR if lab == 1 else NEGATIVE_COLOR
        draw.ellipse((x - r, y - r, x + r, y + r), fill=fill, outline=(255, 255, 255),
                     width=max(1, r // 3))
    return encode_png(img)


@register("sam3_points")
class Sam3Points(Family):
    """SAM3 point-prompt segmentation through the sam3 package (instance-interactive head).

    ``args``: ``checkpoint`` (optional path to ``sam3.pt``; by default sam3 downloads it
    from the Hugging Face hub). ``backend`` (tests only) replaces the model.
    """

    spec = ToolSpec(
        name="segment_points",
        description=(
            "Segment one object in an image from pixel points on it and/or a box around it "
            "(SAM3 point and box prompts). points are [[x, y], ...] in pixels of the input "
            "image (origin top-left, x right, y down); labels give one value per point: 1 = on "
            "the object, 0 = not on it (at least one 1). box is [x0, y0, x1, y1] in pixels "
            "(e.g. a detect box). Give points, box or both. Returns candidate masks for that object sorted by score (SAM3's "
            "predicted mask quality, not a probability; by default three candidates at "
            "different extents, e.g. a part, the whole object, the object with its "
            "surroundings), each with a score, a box [x0, y0, x1, y1] (half-open pixel "
            "bounds) and its area in pixels; the masks are saved as one bool .npy file of "
            "shape [count, height, width] and its path is returned, with an annotated image "
            "showing the top mask, every candidate's box and the prompt."
        ),
        category="perception",
        params=(
            ParamSpec("image", "image", description="The image to segment."),
            ParamSpec("points", "array", required=False,
                      description="Pixel points [[x, y], ...] (1 to 64) in the input image.",
                      array=ArraySpec(dtype="float64", shape=(None, 2))),
            ParamSpec("labels", "array", required=False,
                      description="One label per point: 1 = on the object, 0 = not on it. "
                      "Required with points.",
                      array=ArraySpec(dtype=None, shape=(None,))),
            ParamSpec("box", "array", required=False,
                      description="Box prompt [x0, y0, x1, y1] in pixels of the input image "
                      "(x0 < x1, y0 < y1, inside the image).",
                      array=ArraySpec(dtype="float64", shape=(4,))),
            ParamSpec("multimask_output", "boolean", required=False, default=True,
                      description="Return three candidate masks (true, default; best for one "
                      "ambiguous point) or one (false; often better with several points)."),
        ),
        outputs=(
            ParamSpec("instances", "array",
                      description="[{score, box: [x0, y0, x1, y1], area}], score descending."),
            ParamSpec("count", "integer", description="Number of candidates returned."),
            ParamSpec("image_size", "array", description="[width, height] of the input image."),
            ParamSpec("masks", "array", in_files=True,
                      description="Path of the saved bool mask array [count, height, width]."),
            ParamSpec("annotated", "string", in_files=True,
                      description="Path of the annotated PNG (also returned as an image)."),
        ),
        frames={"image": "image", "points": "image", "box": "image", "instances": "image",
                "masks": "image", "annotated": "image"},
    )

    def __init__(self, checkpoint: str | None = None, backend: Backend | None = None,
                 **args: Any) -> None:
        super().__init__(checkpoint=checkpoint, **args)
        self.checkpoint = checkpoint
        self.backend = backend

    def load(self) -> None:
        if self.backend is None:
            self.backend = Sam3PointsBackend(self.device, self.checkpoint)

    def run(self, image: np.ndarray, points: np.ndarray | None = None,
            labels: np.ndarray | None = None, multimask_output: bool = True,
            box: np.ndarray | None = None) -> ToolResult:
        height, width = image.shape[:2]
        if height < MIN_IMAGE_SIDE or width < MIN_IMAGE_SIDE:
            return ToolResult.failure(
                ErrorCode.INVALID_INPUT,
                f"image is {width}x{height} px; each side must be at least {MIN_IMAGE_SIDE} px",
            )
        try:
            if points is None and box is None:
                raise ValueError("give points (with labels), a box [x0, y0, x1, y1], or both")
            if points is not None:
                if labels is None:
                    raise ValueError("labels are required with points (1 = on the object, "
                                     "0 = not on it)")
                points, labels = check_points(points, labels, width, height)
            elif labels is not None:
                raise ValueError("labels given without points")
            if box is not None:
                box = check_box(box, width, height)
            multimask_output = _check_multimask(multimask_output)
        except ValueError as exc:
            return ToolResult.failure(ErrorCode.INVALID_INPUT, str(exc))
        if self.backend is None:
            return ToolResult.failure(ErrorCode.BACKEND_UNAVAILABLE, "the model is not loaded")
        raw = self.backend(image, points, labels, multimask_output, box=box)
        instances, masks = postprocess(raw, width, height)
        files = {"masks": str(self._save_masks(masks))}
        scores = ", ".join(f"{d['score']:.2f}" for d in instances)
        prompt = []
        if points is not None:
            n_pos = int((labels == 1).sum())
            prompt.append(f"{n_pos} positive and {len(labels) - n_pos} negative point(s)")
        if box is not None:
            prompt.append("a box")
        message = (f"{len(instances)} candidate mask(s) from {' and '.join(prompt)}"
                   + (f" (scores: {scores})" if instances else ""))
        if points is None:
            points = np.zeros((0, 2), np.float32)
            labels = np.zeros(0, np.int32)
        return ToolResult.success(
            message,
            data={"instances": instances, "count": len(instances),
                  "image_size": [int(width), int(height)]},
            files=files,
            images={"annotated": annotate(image, instances, masks, points, labels, box)},
            frames={"instances": "image", "masks": "image", "annotated": "image"},
        )

    def _save_masks(self, masks: np.ndarray) -> Path:
        out = self.output_dir or Path(tempfile.gettempdir()) / "hitool"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"segment-points-masks-{uuid.uuid4().hex[:12]}.npy"
        np.save(path, np.ascontiguousarray(masks, dtype=bool), allow_pickle=False)
        return path.resolve()


class Sam3PointsBackend:
    """The real backend: SAM3 image model with the instance-interactive head on one device."""

    def __init__(self, device: str, checkpoint: str | None = None) -> None:
        import torch
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.torch = torch
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"device {device} requested but CUDA is not available")
        self.device = torch.device(device)
        # as in sam3.py: bare "cuda" tensors land on the current device, so make it the target
        if self.device.type == "cuda" and self.device.index is not None:
            torch.cuda.set_device(self.device.index)
        # build on the CPU and move: build_sam3_image_model only moves to GPU for "cuda".
        # enable_inst_interactivity adds the SAM 1 task head (and its sam2 neck) that
        # predict_inst uses; its weights are the checkpoint's tracker.* keys.
        model = build_sam3_image_model(device="cpu", checkpoint_path=checkpoint,
                                       enable_inst_interactivity=True)
        self.model = model.to(self.device)
        self.processor = Sam3Processor(self.model, device=str(self.device))

    def __call__(self, image: np.ndarray, points: np.ndarray | None, labels: np.ndarray | None,
                 multimask_output: bool, box: np.ndarray | None = None
                 ) -> list[tuple[float, np.ndarray]]:
        from PIL import Image

        pil = Image.fromarray(image)
        # SAM3 runs in bfloat16 under a cuda autocast context (see sam3.py); CPU has no bf16
        # autocast path here, so only wrap on cuda.
        if self.device.type == "cuda":
            cast = self.torch.autocast("cuda", dtype=self.torch.bfloat16)
            dev = self.torch.cuda.device(self.device.index or 0)
        else:
            cast = contextlib.nullcontext()
            dev = contextlib.nullcontext()
        with dev, cast:
            state = self.processor.set_image(pil)
            # points and box are pixels of the original image; predict_inst forwards to the
            # SAM 1 predictor's predict(), which normalises them by the original size kept in
            # state. box is one (4,) xyxy array (the predictor reshapes it to 1x2x2); either
            # prompt may be None. Returns numpy: masks [C, H, W], scores [C], logits.
            masks, scores, _ = self.model.predict_inst(
                state, point_coords=points, point_labels=labels, box=box,
                multimask_output=multimask_output)
        masks = np.asarray(masks).reshape(-1, image.shape[0], image.shape[1]) > 0
        scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        out = [(float(scores[i]), masks[i]) for i in range(masks.shape[0])]
        del state
        if self.device.type == "cuda":
            self.torch.cuda.empty_cache()
        return out
