"""``point_image``: pixel points for a thing named in text, with MolmoPoint.

The model (``allenai/MolmoPoint-8B`` through HF transformers, ``trust_remote_code``) is
loaded in :meth:`MolmoPoint.load`; torch and transformers are imported only there. MolmoPoint
writes points as special tokens; ``model.extract_image_points`` decodes them to
``(object_id, image_index, x, y)`` in pixels of each original image. Everything after that
(keeping the points of the target image, bounds checks, rounding, the annotated image) is
plain numpy / Pillow and is tested with a fake backend.

With ``reference_image`` the model sees two images, the reference first and the scene second
("Image 1" / "Image 2" in the prompt); only points on the scene image are returned. Finding
nothing is not an error: ``count`` is 0 and the annotated image is the input.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from hitool.families.base import Family, register
from hitool.result import ErrorCode, ToolResult
from hitool.spec import ParamSpec, ToolSpec

#: The checkpoint and revision OpenETA pins.
DEFAULT_MODEL_ID = "allenai/MolmoPoint-8B"

#: Smallest width/height (px) accepted; a real camera frame is far larger.
MIN_IMAGE_SIDE = 4

#: Longest prompt accepted, in characters.
MAX_PROMPT_CHARS = 1024

#: Prompts that already start with one of these are passed to the model unchanged; anything
#: else is treated as the name of the thing and wrapped as "Point to <prompt>.".
_INSTRUCTION = re.compile(r"^(point|locate|find|show|look|where|mark|count)\b", re.IGNORECASE)

#: Default prompt with a reference image.
REFERENCE_PROMPT = "Look at the object in Image 1. In Image 2, point to {}."

POINT_COLOR = (230, 25, 75)


class Backend(Protocol):
    """What :class:`MolmoPoint` needs from a model: raw points for images and one prompt."""

    def __call__(self, images: list[np.ndarray], prompt: str
                 ) -> list[tuple[int, int, float, float]]:
        """``(object_id, image_index, x, y)`` per point, model order.

        ``image_index`` is 0-based into ``images``; ``x, y`` are pixels of that image
        (origin top-left, x right, y down).
        """


def build_prompt(prompt: Any, with_reference: bool) -> str:
    """The text sent to the model: an instruction as given, else ``Point to <prompt>.``."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string, e.g. \"the red mug\"")
    text = " ".join(prompt.split())
    if len(text) > MAX_PROMPT_CHARS:
        raise ValueError(f"prompt is longer than {MAX_PROMPT_CHARS} characters")
    if _INSTRUCTION.match(text):
        return text
    thing = text.rstrip(".")
    if with_reference:
        return REFERENCE_PROMPT.format(thing)
    return f"Point to {thing}."


def postprocess(raw: list[tuple[int, int, float, float]], image_index: int,
                width: int, height: int, max_results: int) -> list[list[float]]:
    """Points ``[[x, y], ...]`` on image ``image_index``, model order, at most ``max_results``.

    Drops points of other images and points that are not finite or fall outside the image.
    """
    points: list[list[float]] = []
    for item in raw:
        if len(item) != 4:
            raise ValueError(f"model point must be (object_id, image_index, x, y), got {item!r}")
        _, idx, x, y = item
        if int(idx) != image_index:
            continue
        x, y = float(x), float(y)
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        if not (0.0 <= x < width and 0.0 <= y < height):
            continue
        points.append([round(x, 1), round(y, 1)])
        if len(points) >= max_results:
            break
    return points


def annotate(image: np.ndarray, points: list[list[float]]) -> bytes:
    """PNG of ``image`` with each point drawn as a ringed dot and numbered."""
    from PIL import Image, ImageDraw, ImageFont

    from hitool.images import encode_png

    img = Image.fromarray(image)
    if not points:
        return encode_png(img)
    draw = ImageDraw.Draw(img)
    r = max(4, round(max(img.size) / 120))
    size = max(12, round(max(img.size) / 50))
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1 has no sized default font
        font = ImageFont.load_default()
    for i, (x, y) in enumerate(points):
        draw.ellipse((x - r, y - r, x + r, y + r), fill=POINT_COLOR, outline=(255, 255, 255),
                     width=max(1, r // 3))
        draw.text((x + r + 2, y - r - 2), str(i), fill=(255, 255, 255), font=font,
                  stroke_width=2, stroke_fill=(0, 0, 0))
    return encode_png(img)


def _check_max_results(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"max_results must be an integer >= 1, got {value!r}")
    return value


@register("molmopoint")
class MolmoPoint(Family):
    """MolmoPoint image pointing through HF transformers.

    ``args``: ``model_id`` (HF repo id or a local snapshot directory, default
    ``allenai/MolmoPoint-8B``); ``max_new_tokens`` (generation budget, default 200);
    ``local_files_only`` (default true: never reach the hub at load). ``weights_revision``,
    if set, is passed to ``from_pretrained`` as the revision. ``backend`` (tests only)
    replaces the model.
    """

    spec = ToolSpec(
        name="point_image",
        description=(
            "Point at a thing named in text in an image (MolmoPoint). prompt names what to "
            "point at, e.g. \"the red mug\", \"every apple\" or \"the cup left of the bowl\"; "
            "use \"every\"/\"all\" for all instances. A prompt that already starts with "
            "\"Point to\"/\"Locate\"/... is passed to the model unchanged. Optionally give a "
            "reference_image showing the object to find in image. Returns points [x, y] in "
            "pixels of image (origin top-left, x right, y down) in model order, with an "
            "annotated image. Points carry no score. Finding nothing is not an error: count "
            "is 0."
        ),
        category="perception",
        params=(
            ParamSpec("image", "image", description="The image to point in."),
            ParamSpec("prompt", "string",
                      description="What to point at, e.g. \"the red mug\" or \"every apple\"."),
            ParamSpec("reference_image", "image", required=False,
                      description="Optional image of the object to find in image."),
            ParamSpec("max_results", "integer", required=False, default=20,
                      description="Keep at most this many points (model order)."),
        ),
        outputs=(
            ParamSpec("points", "array", description="[[x, y], ...] pixels of image."),
            ParamSpec("count", "integer", description="Number of points returned."),
            ParamSpec("image_size", "array", description="[width, height] of the input image."),
            ParamSpec("annotated", "string", in_files=True,
                      description="Path of the annotated PNG (also returned as an image)."),
        ),
        frames={"image": "image", "points": "image", "annotated": "image"},
    )

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, max_new_tokens: int = 200,
                 local_files_only: bool = True, backend: Backend | None = None,
                 **args: Any) -> None:
        super().__init__(model_id=model_id, max_new_tokens=max_new_tokens,
                         local_files_only=local_files_only, **args)
        self.model_id = model_id
        self.max_new_tokens = int(max_new_tokens)
        self.local_files_only = bool(local_files_only)
        self.backend = backend

    def load(self) -> None:
        if self.backend is None:
            self.backend = MolmoPointBackend(
                self.model_id, self.device, self.weights_revision,
                max_new_tokens=self.max_new_tokens, local_files_only=self.local_files_only)

    def run(self, image: np.ndarray, prompt: Any, reference_image: np.ndarray | None = None,
            max_results: int = 20) -> ToolResult:
        try:
            text = build_prompt(prompt, reference_image is not None)
            max_results = _check_max_results(max_results)
            for name, img in (("image", image), ("reference_image", reference_image)):
                if img is not None and min(img.shape[:2]) < MIN_IMAGE_SIDE:
                    raise ValueError(f"{name} is {img.shape[1]}x{img.shape[0]} px; each side "
                                     f"must be at least {MIN_IMAGE_SIDE} px")
        except ValueError as exc:
            return ToolResult.failure(ErrorCode.INVALID_INPUT, str(exc))
        if self.backend is None:
            return ToolResult.failure(ErrorCode.BACKEND_UNAVAILABLE, "the model is not loaded")
        images = [image] if reference_image is None else [reference_image, image]
        target = len(images) - 1
        raw = self.backend(images, text)
        height, width = image.shape[:2]
        points = postprocess(raw, target, width, height, max_results)
        message = f"{len(points)} point(s) for {text!r}"
        return ToolResult.success(
            message,
            data={"points": points, "count": len(points),
                  "image_size": [int(width), int(height)]},
            images={"annotated": annotate(image, points)},
            frames={"points": "image", "annotated": "image"},
        )


class MolmoPointBackend:
    """The real backend: MolmoPoint in bfloat16 on one GPU (it has no CPU path here)."""

    def __init__(self, model_id: str, device: str, revision: str | None = None,
                 max_new_tokens: int = 200, local_files_only: bool = True) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if not device.startswith("cuda") or not torch.cuda.is_available():
            raise RuntimeError(f"point_image needs a CUDA device, got {device!r}")
        self.torch = torch
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        self.max_new_tokens = max_new_tokens
        kw: dict[str, Any] = {"trust_remote_code": True, "local_files_only": local_files_only}
        if revision and not Path(model_id).is_dir():
            kw["revision"] = revision
        self.processor = AutoProcessor.from_pretrained(
            model_id, padding_side="left", use_fast=False, **kw)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map={"": self.device.index or 0}, **kw)
        self.model.eval()

    def __call__(self, images: list[np.ndarray], prompt: str
                 ) -> list[tuple[int, int, float, float]]:
        from PIL import Image

        torch = self.torch
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        content += [{"type": "image", "image": Image.fromarray(img)} for img in images]
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=True,
            add_generation_prompt=True, return_tensors="pt", return_dict=True, padding=True,
            return_pointing_metadata=True)
        meta = inputs.pop("metadata")
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            output = self.model.generate(
                **inputs, logits_processor=self.model.build_logit_processor_from_inputs(inputs),
                max_new_tokens=self.max_new_tokens, do_sample=False)
        tokens = output[:, inputs["input_ids"].size(1):]
        text = self.processor.post_process_image_text_to_text(
            tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)[0]
        raw = self.model.extract_image_points(
            text, meta["token_pooling"], meta["subpatch_mapping"], meta["image_sizes"])
        raw = raw.tolist() if hasattr(raw, "tolist") else list(raw)
        torch.cuda.empty_cache()
        return [(int(o), int(i), float(x), float(y)) for o, i, x, y in raw]
