"""Image inputs and outputs: decode an ``image`` parameter, encode, downscale and embed images.

An ``image`` parameter is one string in one of three forms:

- a ``data:image/<type>;base64,<payload>`` URI;
- an absolute path to a ``.png`` / ``.jpg`` / ``.jpeg`` file;
- raw base64 of PNG or JPEG bytes.

Base64 never contains ``.``, so a string that ends in a file suffix is taken as a path and
anything else as base64. :func:`decode_image` returns an ``HxWx3`` ``uint8`` RGB array and
raises :class:`ImageError` (a ``ValueError``, so the worker reports ``INVALID_INPUT``).
Pillow is imported only when an image is actually decoded or encoded.
"""

from __future__ import annotations

import base64
import binascii
import io
import re
from pathlib import Path
from typing import Any

import numpy as np

#: File suffixes accepted for an image path.
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")

#: Largest decoded base64 payload, and largest image file, in bytes.
MAX_IMAGE_BYTES = 20 * 1024 * 1024

#: Largest image accepted, in pixels (guards against decompression bombs).
MAX_IMAGE_PIXELS = 64 * 1024 * 1024

#: Long side of an image embedded in an MCP result.
EMBED_MAX_SIDE = 1024

#: Byte budget for one embedded image. Base64 makes it about 267 KB on the wire, so a
#: result with an image stays far below the 1 MiB SSE event limit of the MCP python client.
#: A 1024 px annotated photo is about 100 KB as JPEG at quality 85, so real frames keep
#: full size and quality; only noise-like content is cut further.
EMBED_MAX_BYTES = 200_000

#: JPEG qualities tried, best first, before the image is made smaller.
_JPEG_QUALITIES = (85, 70, 55)

#: Each size step scales the long side by this factor; it stops at ``_EMBED_MIN_SIDE``.
_EMBED_SCALE_STEP = 0.75
_EMBED_MIN_SIDE = 64

IMAGE_PARAM_NOTE = (
    "image: an absolute path to a .png/.jpg/.jpeg file, raw base64 of PNG or JPEG bytes, "
    "or a data:image/...;base64, URI"
)

_DATA_URI_RE = re.compile(r"^data:image/[A-Za-z0-9.+-]+;base64,", re.IGNORECASE)
_SUFFIX_RE = re.compile(r"\.[A-Za-z0-9]{1,8}$")


class ImageError(ValueError):
    """The image argument cannot be read."""


def decode_image(value: Any, name: str = "image") -> np.ndarray:
    """Decode an ``image`` argument to an ``HxWx3`` ``uint8`` RGB array.

    An ndarray (``HxW``, ``HxWx3`` or ``HxWx4`` uint8) is accepted as is, converted to RGB.
    """
    if isinstance(value, np.ndarray):
        return _array_to_rgb(value, name)
    if not isinstance(value, str):
        raise ImageError(f"{name}: expected a string (file path, base64 or data URI), "
                         f"got {type(value).__name__}")
    text = value.strip()
    if not text:
        raise ImageError(f"{name}: empty string")
    if text[:5].lower() == "data:":
        match = _DATA_URI_RE.match(text)
        if match is None:
            raise ImageError(f"{name}: a data URI must look like data:image/<type>;base64,...")
        raw = _b64decode(text[match.end():], name)
    elif _SUFFIX_RE.search(text):
        raw = _read_file(text, name)
    else:
        raw = _b64decode(text, name)
    return _bytes_to_rgb(raw, name)


def _read_file(text: str, name: str) -> bytes:
    path = Path(text).expanduser()
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        raise ImageError(f"{name}: unsupported file type {path.suffix!r}; "
                         f"expected one of {', '.join(IMAGE_SUFFIXES)}")
    if not path.is_absolute():
        raise ImageError(f"{name}: the path must be absolute, got {text!r}")
    if not path.is_file():
        raise ImageError(f"{name}: file not found: {text}")
    size = path.stat().st_size
    if size > MAX_IMAGE_BYTES:
        raise ImageError(f"{name}: file is {size} bytes, over the {MAX_IMAGE_BYTES} byte limit")
    return path.read_bytes()


def _b64decode(text: str, name: str) -> bytes:
    payload = "".join(text.split())
    if len(payload) // 4 * 3 > MAX_IMAGE_BYTES + 3:
        raise ImageError(f"{name}: base64 payload decodes to over {MAX_IMAGE_BYTES} bytes")
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        raise ImageError(f"{name}: not valid base64 (and not a file path with an image "
                         f"suffix or a data URI)") from None
    if len(raw) > MAX_IMAGE_BYTES:
        raise ImageError(f"{name}: base64 payload decodes to over {MAX_IMAGE_BYTES} bytes")
    if not raw:
        raise ImageError(f"{name}: empty image data")
    return raw


def _bytes_to_rgb(raw: bytes, name: str) -> np.ndarray:
    Image = _pil()
    try:
        with Image.open(io.BytesIO(raw)) as img:
            if img.format not in ("PNG", "JPEG"):
                raise ImageError(f"{name}: unsupported image format {img.format}; "
                                 f"expected PNG or JPEG")
            if img.width * img.height > MAX_IMAGE_PIXELS:
                raise ImageError(f"{name}: image is {img.width}x{img.height}, over "
                                 f"{MAX_IMAGE_PIXELS} pixels")
            img.load()
            return _pil_to_rgb(img)
    except ImageError:
        raise
    except Exception as exc:  # noqa: BLE001 - Pillow raises many types for bad data
        raise ImageError(f"{name}: cannot decode image: {exc}") from None


def _pil_to_rgb(img: Any) -> np.ndarray:
    Image = _pil()
    if img.mode == "RGB":
        rgb = img
    elif img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        # composite onto white so transparent pixels do not turn black
        rgba = img.convert("RGBA")
        rgb = Image.new("RGB", rgba.size, (255, 255, 255))
        rgb.paste(rgba, mask=rgba.getchannel("A"))
    elif img.mode in ("I;16", "I;16B", "I;16L", "I"):
        arr = np.asarray(img, dtype=np.float64)
        top = arr.max() or 1.0
        rgb = Image.fromarray((arr * (255.0 / top)).astype(np.uint8)).convert("RGB")
    else:
        rgb = img.convert("RGB")
    return np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8))


def _array_to_rgb(arr: np.ndarray, name: str) -> np.ndarray:
    if arr.dtype != np.uint8:
        raise ImageError(f"{name}: image array must be uint8, got {arr.dtype}")
    if arr.ndim == 2:
        return np.repeat(arr[:, :, None], 3, axis=2)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return np.ascontiguousarray(arr)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return np.ascontiguousarray(arr[:, :, :3])
    raise ImageError(f"{name}: image array must be HxW, HxWx3 or HxWx4, got {arr.shape}")


def encode_png(image: Any) -> bytes:
    """PNG bytes of an ``HxW`` / ``HxWx3`` / ``HxWx4`` uint8 array or a PIL image."""
    Image = _pil()
    if isinstance(image, np.ndarray):
        image = Image.fromarray(np.ascontiguousarray(image))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def downscale_png(data: bytes, max_side: int = EMBED_MAX_SIDE) -> bytes:
    """PNG bytes of ``data`` (PNG or JPEG) with the long side at most ``max_side`` px.

    A PNG that already fits is returned unchanged.
    """
    Image = _pil()
    with Image.open(io.BytesIO(data)) as img:
        if max(img.size) <= max_side:
            return data if is_png(data) else encode_png(img)
        scale = max_side / max(img.size)
        size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
        small = img.convert("RGBA" if "A" in img.getbands() else "RGB").resize(
            size, Image.LANCZOS)
        return encode_png(small)


def embed_image(data: bytes, max_side: int = EMBED_MAX_SIDE,
                max_bytes: int = EMBED_MAX_BYTES) -> tuple[bytes, str]:
    """A preview of ``data`` (PNG or JPEG) to embed in an MCP result, and its mime type.

    The long side is at most ``max_side`` px. PNG is kept when it fits in ``max_bytes``
    (masks, flat colours and small images stay lossless; a PNG that already fits is
    returned unchanged). Otherwise the preview is a JPEG: quality is lowered first, then
    the size, until it fits. Only an image already at the minimum side can exceed the budget.
    """
    Image = _pil()
    png = downscale_png(data, max_side)
    if len(png) <= max_bytes:
        return png, "image/png"
    with Image.open(io.BytesIO(png)) as img:
        img.load()
        rgb = Image.fromarray(_pil_to_rgb(img))
    side = max(rgb.size)
    jpeg = b""
    while True:
        scale = side / max(rgb.size)
        size = (max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale)))
        frame = rgb if size == rgb.size else rgb.resize(size, Image.LANCZOS)
        for quality in _JPEG_QUALITIES:
            buf = io.BytesIO()
            frame.save(buf, format="JPEG", quality=quality)
            jpeg = buf.getvalue()
            if len(jpeg) <= max_bytes:
                return jpeg, "image/jpeg"
        if side <= _EMBED_MIN_SIDE:
            return jpeg, "image/jpeg"
        side = max(_EMBED_MIN_SIDE, int(side * _EMBED_SCALE_STEP))


def is_png(data: bytes) -> bool:
    return data[:8] == b"\x89PNG\r\n\x1a\n"


def _pil() -> Any:
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - import guard
        raise ImportError("image parameters need Pillow: pip install pillow") from exc
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    return Image
