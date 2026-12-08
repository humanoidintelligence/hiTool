"""``detect``: open-vocabulary 2D object detection with Grounding DINO.

The model (HF transformers ``AutoModelForZeroShotObjectDetection``, default
``IDEA-Research/grounding-dino-tiny``) is loaded in :meth:`Detect.load`; torch and
transformers are imported only there. Everything after the model (label mapping, box
clipping, sorting, the annotated image) is plain numpy / Pillow and is tested with a fake
backend.

Label mapping: Grounding DINO does not say which of the prompt's labels a box belongs to.
It returns a phrase made of the prompt words whose token score passed ``text_threshold``,
which can be part of a label ("cup" for "red cup") or words of several labels run
together ("cat remote"). :func:`match_label` maps the phrase to one given label: for each
label, the share of the label's words that appear in the phrase (then the number of shared
words, then the earlier label) decides. A phrase that shares no word with any label is
dropped.
"""

from __future__ import annotations

import re
from typing import Any, Protocol

import numpy as np

from hitool.families.base import Family, register
from hitool.result import ErrorCode, ToolResult
from hitool.spec import ParamSpec, ToolSpec

DEFAULT_MODEL_ID = "IDEA-Research/grounding-dino-tiny"

#: Smallest width/height (px) detect accepts. Below this the model's image processor can
#: mistake a spatial axis of size 1 or 3 for the channel axis and fail inside preprocessing
#: (ValueError: "mean must have 1 elements ...") rather than detecting nothing; a real camera
#: frame is far larger, so reject tiny images up front as INVALID_INPUT.
MIN_IMAGE_SIDE = 4

#: Box colours, one per label (cycled).
PALETTE = (
    (230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180),
    (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128),
)

_WORD_RE = re.compile(r"[a-z0-9]+")


class Backend(Protocol):
    """What :class:`Detect` needs from a model: raw detections for one image."""

    def __call__(self, image: np.ndarray, labels: list[str], box_threshold: float,
                 text_threshold: float) -> list[tuple[str, float, list[float]]]:
        """``(phrase, score, [x0, y0, x1, y1])`` in original-image pixels, any order."""


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def match_label(phrase: str, labels: list[str]) -> str | None:
    """The given label that ``phrase`` (a Grounding DINO output phrase) belongs to, or None."""
    got = set(_words(phrase))
    if not got:
        return None
    best: tuple[float, int, int] | None = None
    choice = None
    for i, label in enumerate(labels):
        want = _words(label)
        shared = sum(1 for w in set(want) if w in got)
        if shared == 0:
            continue
        key = (shared / len(set(want)), shared, -i)
        if best is None or key > best:
            best, choice = key, label
    return choice


def _check_labels(labels: Any) -> list[str]:
    if not isinstance(labels, list) or not labels:
        raise ValueError("labels must be a non-empty list of strings, e.g. [\"red cup\", \"bowl\"]")
    out = []
    for item in labels:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"labels must be non-empty strings, got {item!r}")
        if not _words(item):
            raise ValueError(f"label {item!r} has no letters or digits")
        out.append(item.strip())
    return out


def _check_threshold(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
        raise ValueError(f"{name} must be a number in (0, 1], got {value!r}")
    return float(value)


def _check_max_results(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"max_results must be an integer >= 1, got {value!r}")
    return value


def postprocess(raw: list[tuple[str, float, list[float]]], labels: list[str], width: int,
                height: int, max_results: int) -> list[dict[str, Any]]:
    """Map phrases to labels, clip boxes to the image, sort by score and truncate."""
    out = []
    for phrase, score, box in raw:
        label = match_label(phrase, labels)
        if label is None:
            continue
        x0, y0, x1, y1 = (float(v) for v in box)
        x0, x1 = sorted((min(max(x0, 0.0), width), min(max(x1, 0.0), width)))
        y0, y1 = sorted((min(max(y0, 0.0), height), min(max(y1, 0.0), height)))
        if x1 <= x0 or y1 <= y0:
            continue
        out.append({
            "label": label,
            "score": round(float(score), 4),
            "box": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
        })
    out.sort(key=lambda d: d["score"], reverse=True)
    return out[:max_results]


def annotate(image: np.ndarray, detections: list[dict[str, Any]], labels: list[str]) -> bytes:
    """PNG of ``image`` with each detection's box, label and score drawn on it."""
    from PIL import Image, ImageDraw, ImageFont

    from hitool.images import encode_png

    img = Image.fromarray(image)
    if not detections:
        return encode_png(img)
    draw = ImageDraw.Draw(img)
    size = max(12, round(max(img.size) / 45))
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1 has no sized default font
        font = ImageFont.load_default()
    width = max(2, round(max(img.size) / 300))
    for det in reversed(detections):  # highest score drawn last, on top
        color = PALETTE[labels.index(det["label"]) % len(PALETTE)]
        x0, y0, x1, y1 = det["box"]
        draw.rectangle((x0, y0, x1, y1), outline=color, width=width)
        text = f"{det['label']} {det['score']:.2f}"
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        tw, th = right - left + 6, bottom - top + 6
        ty = y0 - th if y0 - th >= 0 else y0
        draw.rectangle((x0, ty, x0 + tw, ty + th), fill=color)
        draw.text((x0 + 3 - left, ty + 3 - top), text, fill=(255, 255, 255), font=font)
    return encode_png(img)


@register("detect")
class Detect(Family):
    """Grounding DINO through HF transformers.

    ``args``: ``model_id`` (default ``IDEA-Research/grounding-dino-tiny``, a hub id or a
    local directory). ``weights_revision``, if set, is passed to ``from_pretrained`` as the
    revision. ``backend`` (tests only) replaces the model.
    """

    spec = ToolSpec(
        name="detect",
        description=(
            "Find objects named in text in an image (open-vocabulary 2D detection, Grounding "
            "DINO). labels are short noun phrases such as [\"red cup\", \"bowl\"]. Returns "
            "detections sorted by score, each with one of the given labels, a score and a box "
            "[x0, y0, x1, y1] in pixels of the input image (origin top-left, x right, y down), "
            "plus an annotated image with the boxes drawn. Finding nothing is not an error: "
            "count is 0 and the image is the input."
        ),
        category="perception",
        params=(
            ParamSpec("image", "image", description="The image to search."),
            ParamSpec("labels", "array",
                      description="Non-empty list of object names to look for, e.g. "
                      "[\"red cup\", \"bowl\"]."),
            ParamSpec("box_threshold", "number", required=False, default=0.35,
                      description="Minimum box score, in (0, 1]."),
            ParamSpec("text_threshold", "number", required=False, default=0.25,
                      description="Minimum score for a word to count toward a label, in (0, 1]."),
            ParamSpec("max_results", "integer", required=False, default=10,
                      description="Keep at most this many detections (highest score first)."),
        ),
        outputs=(
            ParamSpec("detections", "array",
                      description="[{label, score, box: [x0, y0, x1, y1]}], score descending."),
            ParamSpec("count", "integer", description="Number of detections returned."),
            ParamSpec("image_size", "array", description="[width, height] of the input image."),
            ParamSpec("annotated", "string", in_files=True,
                      description="Path of the annotated PNG (also returned as an image)."),
        ),
        frames={"image": "image", "detections": "image"},
    )

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, backend: Backend | None = None,
                 **args: Any) -> None:
        super().__init__(model_id=model_id, **args)
        self.model_id = str(model_id)
        self.backend = backend

    def load(self) -> None:
        if self.backend is None:
            self.backend = GroundingDino(self.model_id, self.device, self.weights_revision)

    def run(self, image: np.ndarray, labels: Any, box_threshold: float = 0.35,
            text_threshold: float = 0.25, max_results: int = 10) -> ToolResult:
        try:
            labels = _check_labels(labels)
            box_threshold = _check_threshold("box_threshold", box_threshold)
            text_threshold = _check_threshold("text_threshold", text_threshold)
            max_results = _check_max_results(max_results)
        except ValueError as exc:
            return ToolResult.failure(ErrorCode.INVALID_INPUT, str(exc))
        height, width = image.shape[:2]
        if height < MIN_IMAGE_SIDE or width < MIN_IMAGE_SIDE:
            return ToolResult.failure(
                ErrorCode.INVALID_INPUT,
                f"image is {width}x{height} px; each side must be at least "
                f"{MIN_IMAGE_SIDE} px",
            )
        if self.backend is None:
            return ToolResult.failure(ErrorCode.BACKEND_UNAVAILABLE, "the model is not loaded")
        raw = self.backend(image, labels, box_threshold, text_threshold)
        detections = postprocess(raw, labels, width, height, max_results)
        found = ", ".join(f"{d['label']} {d['score']:.2f}" for d in detections)
        message = f"{len(detections)} detection(s)" + (f": {found}" if found else "")
        return ToolResult.success(
            message,
            data={"detections": detections, "count": len(detections),
                  "image_size": [int(width), int(height)]},
            images={"annotated": annotate(image, detections, labels)},
            frames={"detections": "image", "annotated": "image"},
        )


class GroundingDino:
    """The real backend: HF transformers Grounding DINO on one device."""

    def __init__(self, model_id: str, device: str, revision: str | None = None) -> None:
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch = torch
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"device {device} requested but CUDA is not available")
        self.device = torch.device(device)
        kw = {"revision": revision} if revision else {}
        self.processor = AutoProcessor.from_pretrained(model_id, **kw)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id, **kw)
        self.model.to(self.device).eval()
        self._post_kw = _post_process_kwargs(self.processor)

    def __call__(self, image: np.ndarray, labels: list[str], box_threshold: float,
                 text_threshold: float) -> list[tuple[str, float, list[float]]]:
        from PIL import Image

        torch = self.torch
        # Grounding DINO wants lower-case phrases, each ending with a period
        text = " ".join(label.lower().rstrip(".") + "." for label in labels)
        pil = Image.fromarray(image)
        inputs = self.processor(images=pil, text=text, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)
        result = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            text_threshold=text_threshold,
            target_sizes=[(pil.height, pil.width)],
            **{self._post_kw: box_threshold},
        )[0]
        # transformers >= 4.51 has the phrases in "text_labels" ("labels" is deprecated there
        # and warns on access); older versions only have "labels".
        phrases = result["text_labels"] if "text_labels" in result else result["labels"]
        out = [
            (str(phrase), float(score), [float(v) for v in box])
            for phrase, score, box in zip(phrases, result["scores"].tolist(),
                                          result["boxes"].tolist())
        ]
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return out


def _post_process_kwargs(processor: Any) -> str:
    """Name of the box threshold argument: ``threshold`` (transformers >= 4.51) or the older
    ``box_threshold``."""
    import inspect

    params = inspect.signature(processor.post_process_grounded_object_detection).parameters
    return "threshold" if "threshold" in params else "box_threshold"
