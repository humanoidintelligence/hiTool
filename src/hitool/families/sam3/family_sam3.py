"""``segment``: open-vocabulary instance segmentation from a text prompt with SAM3.

The model (``sam3.model_builder.build_sam3_image_model`` + ``Sam3Processor``) is built in
:meth:`Sam3.load`; torch and sam3 are imported only there. Everything after the model
(score filtering, box clipping, sorting, saving the masks, the annotated image) is plain
numpy / Pillow and is tested with a fake backend.

This tool is the ``prompt`` branch of the ``segment(prompt|points)`` facade in DESIGN.md
section 4; the point-prompt branch is ``sam3_points.py`` (tool ``segment_points``). Masks
are large arrays, so they are saved to one ``.npy`` file (bool, shape ``[count, H, W]``)
and returned by path in ``files``; ``data`` carries the per-instance score and box plus a count and image size, and
an annotated PNG comes back as an image.
"""

from __future__ import annotations

import contextlib
import tempfile
import uuid
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from hitool.families.base import Family, register
from hitool.result import ErrorCode, ToolResult
from hitool.spec import ParamSpec, ToolSpec

#: Smallest width/height (px) segment accepts. Below this SAM3's image transform can mistake
#: a spatial axis of size 1 or 3 for the channel axis and fail inside preprocessing rather
#: than segmenting nothing; a real camera frame is far larger, so reject tiny images up front.
MIN_IMAGE_SIDE = 4

#: Mask/box colours, one per instance (cycled).
PALETTE = (
    (230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180),
    (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128),
)


class Backend(Protocol):
    """What :class:`Sam3` needs from a model: raw instances for one image and prompt."""

    def __call__(self, image: np.ndarray, prompt: str, score_threshold: float
                 ) -> list[tuple[float, list[float], np.ndarray]]:
        """``(score, [x0, y0, x1, y1], mask)`` per instance, any order.

        ``box`` is in original-image pixels; ``mask`` is an ``HxW`` bool array the size of
        the input image.
        """


def _check_prompt(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("prompt must be a non-empty string, e.g. \"red mug\"")
    return value.strip()


def _check_threshold(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
        raise ValueError(f"{name} must be a number in (0, 1], got {value!r}")
    return float(value)


def _check_max_results(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"max_results must be an integer >= 1, got {value!r}")
    return value


def postprocess(raw: list[tuple[float, list[float], np.ndarray]], width: int, height: int,
                score_threshold: float, max_results: int
                ) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Drop low scores, clip boxes to the image, sort by score and truncate.

    Returns the instance summaries (``{score, box}``, score descending) and a stacked bool
    mask array ``[count, H, W]`` in the same order (empty ``[0, H, W]`` when nothing is kept).
    """
    kept = []
    for score, box, mask in raw:
        score = float(score)
        if score < score_threshold:
            continue
        x0, y0, x1, y1 = (float(v) for v in box)
        x0, x1 = sorted((min(max(x0, 0.0), width), min(max(x1, 0.0), width)))
        y0, y1 = sorted((min(max(y0, 0.0), height), min(max(y1, 0.0), height)))
        if x1 <= x0 or y1 <= y0:
            continue
        m = np.asarray(mask, dtype=bool)
        if m.shape != (height, width):
            raise ValueError(f"mask shape {m.shape} does not match image ({height}, {width})")
        kept.append((score, [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)], m))
    kept.sort(key=lambda t: t[0], reverse=True)
    kept = kept[:max_results]
    instances = [{"score": round(s, 4), "box": box} for s, box, _ in kept]
    if kept:
        masks = np.stack([m for _, _, m in kept], axis=0)
    else:
        masks = np.zeros((0, height, width), dtype=bool)
    return instances, masks


def annotate(image: np.ndarray, instances: list[dict[str, Any]], masks: np.ndarray) -> bytes:
    """PNG of ``image`` with each instance's mask tinted and its box and score drawn on it."""
    from PIL import Image, ImageDraw, ImageFont

    from hitool.images import encode_png

    if not len(instances):
        return encode_png(Image.fromarray(image))
    canvas = image.astype(np.float32)
    for i, mask in enumerate(masks):
        color = np.array(PALETTE[i % len(PALETTE)], dtype=np.float32)
        canvas[mask] = 0.5 * canvas[mask] + 0.5 * color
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
        draw.rectangle((x0, y0, x1, y1), outline=color, width=line)
        text = f"{instances[i]['score']:.2f}"
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        tw, th = right - left + 6, bottom - top + 6
        ty = y0 - th if y0 - th >= 0 else y0
        draw.rectangle((x0, ty, x0 + tw, ty + th), fill=color)
        draw.text((x0 + 3 - left, ty + 3 - top), text, fill=(255, 255, 255), font=font)
    return encode_png(img)


@register("sam3")
class Sam3(Family):
    """SAM3 open-vocabulary segmentation through the sam3 package.

    ``args``: ``checkpoint`` (optional path to ``sam3.pt``; by default sam3 downloads it
    from the Hugging Face hub). ``backend`` (tests only) replaces the model.
    """

    spec = ToolSpec(
        name="segment",
        description=(
            "Segment every instance of a thing named in text in an image (open-vocabulary "
            "instance segmentation, SAM3). prompt is one short noun phrase such as \"red "
            "mug\". Returns instances sorted by score, each with a score and a box "
            "[x0, y0, x1, y1] in pixels of the input image (origin top-left, x right, y "
            "down); the per-instance masks are saved as one bool .npy file of shape "
            "[count, height, width] and its path is returned, with an annotated image "
            "showing the masks and boxes. Finding nothing is not an error: count is 0 and "
            "the image is the input."
        ),
        category="perception",
        params=(
            ParamSpec("image", "image", description="The image to segment."),
            ParamSpec("prompt", "string",
                      description="One short noun phrase for what to find, e.g. \"red mug\"."),
            ParamSpec("score_threshold", "number", required=False, default=0.5,
                      description="Minimum instance score, in (0, 1]."),
            ParamSpec("max_results", "integer", required=False, default=20,
                      description="Keep at most this many instances (highest score first)."),
        ),
        outputs=(
            ParamSpec("instances", "array",
                      description="[{score, box: [x0, y0, x1, y1]}], score descending."),
            ParamSpec("count", "integer", description="Number of instances returned."),
            ParamSpec("image_size", "array", description="[width, height] of the input image."),
            ParamSpec("masks", "array", in_files=True,
                      description="Path of the saved bool mask array [count, height, width]."),
            ParamSpec("annotated", "string", in_files=True,
                      description="Path of the annotated PNG (also returned as an image)."),
        ),
        frames={"image": "image", "instances": "image", "masks": "image",
                "annotated": "image"},
    )

    def __init__(self, checkpoint: str | None = None, backend: Backend | None = None,
                 **args: Any) -> None:
        super().__init__(checkpoint=checkpoint, **args)
        self.checkpoint = checkpoint
        self.backend = backend

    def load(self) -> None:
        if self.backend is None:
            self.backend = Sam3Backend(self.device, self.checkpoint)

    def run(self, image: np.ndarray, prompt: Any, score_threshold: float = 0.5,
            max_results: int = 20) -> ToolResult:
        try:
            prompt = _check_prompt(prompt)
            score_threshold = _check_threshold("score_threshold", score_threshold)
            max_results = _check_max_results(max_results)
        except ValueError as exc:
            return ToolResult.failure(ErrorCode.INVALID_INPUT, str(exc))
        height, width = image.shape[:2]
        if height < MIN_IMAGE_SIDE or width < MIN_IMAGE_SIDE:
            return ToolResult.failure(
                ErrorCode.INVALID_INPUT,
                f"image is {width}x{height} px; each side must be at least {MIN_IMAGE_SIDE} px",
            )
        if self.backend is None:
            return ToolResult.failure(ErrorCode.BACKEND_UNAVAILABLE, "the model is not loaded")
        raw = self.backend(image, prompt, score_threshold)
        instances, masks = postprocess(raw, width, height, score_threshold, max_results)
        files = {"masks": str(self._save_masks(masks))}
        scores = ", ".join(f"{d['score']:.2f}" for d in instances)
        message = (f"{len(instances)} instance(s) of {prompt!r}"
                   + (f" (scores: {scores})" if instances else ""))
        return ToolResult.success(
            message,
            data={"instances": instances, "count": len(instances),
                  "image_size": [int(width), int(height)]},
            files=files,
            images={"annotated": annotate(image, instances, masks)},
            frames={"instances": "image", "masks": "image", "annotated": "image"},
        )

    def _save_masks(self, masks: np.ndarray) -> Path:
        out = self.output_dir or Path(tempfile.gettempdir()) / "hitool"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"segment-masks-{uuid.uuid4().hex[:12]}.npy"
        np.save(path, np.ascontiguousarray(masks, dtype=bool), allow_pickle=False)
        return path.resolve()


class Sam3Backend:
    """The real backend: SAM3 image model + processor on one device."""

    def __init__(self, device: str, checkpoint: str | None = None) -> None:
        import torch
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.torch = torch
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"device {device} requested but CUDA is not available")
        self.device = torch.device(device)
        # some model internals create tensors with a bare "cuda"/.cuda(), which lands on
        # cuda:0 regardless of where the model is; set the default device so they land on
        # the target GPU (inference is also wrapped in torch.cuda.device below).
        if self.device.type == "cuda" and self.device.index is not None:
            torch.cuda.set_device(self.device.index)
        # build_sam3_image_model only moves the model to GPU when device == "cuda" exactly,
        # so a "cuda:<n>" device leaves it on the CPU; move it ourselves and keep the
        # processor on the same device.
        model = build_sam3_image_model(device="cpu", checkpoint_path=checkpoint)
        model = model.to(self.device)
        self.processor = Sam3Processor(model, device=str(self.device))

    def __call__(self, image: np.ndarray, prompt: str, score_threshold: float
                 ) -> list[tuple[float, list[float], np.ndarray]]:
        from PIL import Image

        pil = Image.fromarray(image)
        # the processor drops boxes below its own confidence_threshold; align it with the
        # requested score_threshold so a lower threshold is honoured (postprocess re-filters).
        self.processor.confidence_threshold = score_threshold
        # SAM3's weights run in bfloat16; the official examples enter a cuda autocast context
        # for the whole session, else the first matmul hits BFloat16-vs-Float. CPU has no
        # bf16 autocast path here, so only wrap on cuda.
        if self.device.type == "cuda":
            cast = self.torch.autocast("cuda", dtype=self.torch.bfloat16)
            dev = self.torch.cuda.device(self.device.index or 0)
        else:
            cast = contextlib.nullcontext()
            dev = contextlib.nullcontext()
        with dev, cast:
            state = self.processor.set_image(pil)
            output = self.processor.set_text_prompt(state=state, prompt=prompt)
        # masks are already bool; boxes/scores may be bfloat16 under autocast, which numpy
        # cannot take, so cast those to float32 first.
        masks = output["masks"].detach().cpu().numpy().astype(bool)
        masks = masks.reshape(-1, image.shape[0], image.shape[1])
        boxes = output["boxes"].detach().float().cpu().numpy()
        scores = output["scores"].detach().float().cpu().numpy()
        out = [
            (float(scores[i]), [float(v) for v in boxes[i]], masks[i])
            for i in range(masks.shape[0])
        ]
        if self.device.type == "cuda":
            self.torch.cuda.empty_cache()
        return out
