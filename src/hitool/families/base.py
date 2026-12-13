"""Family base class and registry.

A family is one kind of tool (for example ``echo`` or ``sam3``). Subclasses set the
class attribute ``spec``, import their heavy dependencies in :meth:`Family.load`, and
implement :meth:`Family.run`.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Callable, TypeVar

from hitool.result import ToolResult
from hitool.spec import ParamSpec, ToolSpec

F = TypeVar("F", bound="Family")

_REGISTRY: dict[str, type[Family]] = {}

#: Built-in families, imported on first lookup so a heavy family costs nothing until used.
_BUILTIN_MODULES: dict[str, str] = {
    "echo": "hitool.families.echo.family_echo",
    "plan_path": "hitool.families.plan_path.family_plan_path",
    "frontiers": "hitool.families.frontiers.family_frontiers",
    "detect": "hitool.families.detect.family_detect",
    "sam3": "hitool.families.sam3.family_sam3",
    "sam3_points": "hitool.families.sam3.family_sam3_points",
    "anygrasp": "hitool.families.anygrasp.family_anygrasp",
    "contact_graspnet": "hitool.families.contact_graspnet.family_contact_graspnet",
    "moge": "hitool.families.moge.family_moge",
    "molmopoint": "hitool.families.molmopoint.family_molmopoint",
    "anyplace": "hitool.families.anyplace.family_anyplace",
    "graspgenx": "hitool.families.graspgenx.family_graspgenx",
    "back_project": "hitool.families.back_project.family_back_project",
    "project_points": "hitool.families.project_points.family_project_points",
    "measure_mask": "hitool.families.measure_mask.family_measure_mask",
}


class Family:
    """One tool implementation. ``__init__`` takes the ``args`` from ``tools.yaml``.

    The worker sets ``output_dir`` (where the tool may write output files), ``device``
    (``cpu`` or ``cuda:<n>``) and ``weights_revision`` (to check in :meth:`load`) before
    calling :meth:`load`.
    """

    spec: ToolSpec

    def __init__(self, **args: Any) -> None:
        self.args = dict(args)
        self.output_dir: Path | None = None
        self.device: str = "cpu"
        self.weights_revision: str | None = None

    def load(self) -> None:
        """Load models and import heavy dependencies. Runs once, before the worker opens its port."""

    def run(self, **inputs: Any) -> ToolResult:
        raise NotImplementedError

    def prepare(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Check ``inputs`` against the spec; turn array and image params into ndarrays.

        An array param is a path to a ``.npy`` file, a nested list, a base64 ``.npy``
        (``data:application/x-npy;base64,...``, at most 256 MiB decoded) or an ndarray
        already. An intrinsics param stays a dict if it is an object, else it is read like an
        array (without a shape check; the family checks it). An image param is decoded by :func:`hitool.images.decode_image` to an
        ``HxWx3`` uint8 RGB array. Raises ``ValueError`` on bad input; the worker maps it to
        ``INVALID_INPUT``.
        """
        unknown = sorted(set(inputs) - {p.name for p in self.spec.params})
        if unknown:
            raise ValueError(f"unknown parameter(s): {', '.join(unknown)}")
        out: dict[str, Any] = {}
        for p in self.spec.params:
            if p.name not in inputs or inputs[p.name] is None:
                if p.required:
                    raise ValueError(f"missing required parameter {p.name!r}")
                if p.default is not None:
                    out[p.name] = p.default
                continue
            value = inputs[p.name]
            if p.is_array:
                out[p.name] = _to_array(p, value)
            elif p.is_intrinsics:
                # an intrinsics object stays a dict; a 3x3 K in any array form becomes an ndarray
                out[p.name] = value if isinstance(value, dict) else _load_array(p.name, value)
            elif p.is_image:
                from hitool.images import decode_image

                out[p.name] = decode_image(value, p.name)
            else:
                out[p.name] = value
        return self._split_intrinsics(out)

    def _split_intrinsics(self, out: dict[str, Any]) -> dict[str, Any]:
        """For a tool with a ``distortion`` param: an intrinsics object becomes ``K`` plus
        ``distortion``, so ``run`` sees the 3x3 form either way.

        Rejects an object given together with ``distortion`` (two sources), and one whose
        width/height differ from the image size when that is known here: a 2D ``depth``
        input (``HxW``) or an ``image_size`` input ``[width, height]``. A tool without a
        ``distortion`` param gets the object as is and checks it itself.
        """
        if self.spec.param("distortion") is None:
            return out
        size = _image_size(out)
        for p in self.spec.params:
            value = out.get(p.name)
            if p.is_intrinsics and isinstance(value, dict):
                from hitool.geometry import intrinsics_from

                K, dist = intrinsics_from(value, image_size=size,
                                          distortion=out.get("distortion"))
                out[p.name] = K
                out["distortion"] = (None if dist.is_none
                                     else {"model": dist.model, "coeffs": list(dist.coeffs)})
        return out


def _image_size(inputs: dict[str, Any]) -> tuple[int, int] | None:
    """``(width, height)`` of the image a call is about, if its inputs say: a 2D ``depth``
    or an ``image_size`` ``[width, height]``."""
    depth = inputs.get("depth")
    shape = getattr(depth, "shape", None)
    if shape is not None and len(shape) == 2:
        return int(shape[1]), int(shape[0])
    size = inputs.get("image_size")
    try:
        w, h = (int(x) for x in size)  # type: ignore[union-attr]
    except (TypeError, ValueError):
        return None
    return w, h


#: Prefix of a base64 ``.npy`` array argument (tells it apart from a file path).
NPY_DATA_URI_PREFIX = "data:application/x-npy;base64,"
#: Largest decoded base64 ``.npy`` accepted, in bytes.
MAX_NPY_BASE64_BYTES = 256 << 20


def _load_array(name: str, value: Any) -> Any:
    """A numeric ndarray from a ``.npy`` path, a base64 ``.npy`` data URI or a nested list."""
    import numpy as np

    if isinstance(value, str):
        if value.startswith(NPY_DATA_URI_PREFIX):
            return _decode_npy(name, value[len(NPY_DATA_URI_PREFIX):])
        path = Path(value).expanduser()
        if path.suffix != ".npy":
            raise ValueError(f"{name}: expected a .npy file path or "
                             f"{NPY_DATA_URI_PREFIX}..., got {value[:80]!r}")
        if not path.is_file():
            raise ValueError(f"{name}: file not found: {value}")
        arr = np.load(path, allow_pickle=False)
    else:
        try:
            arr = np.asarray(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name}: not an array: {exc}") from None
    if arr.dtype.kind not in "biuf":
        raise ValueError(f"{name}: array must be numeric, got dtype {arr.dtype}")
    return arr


def _decode_npy(name: str, text: str) -> Any:
    import base64
    import binascii
    import io

    import numpy as np

    # 4 base64 characters carry 3 bytes; check the size before decoding anything
    if (len(text) // 4) * 3 > MAX_NPY_BASE64_BYTES + 3:
        raise ValueError(f"{name}: base64 .npy is over {MAX_NPY_BASE64_BYTES >> 20} MiB decoded")
    try:
        raw = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"{name}: bad base64 in the .npy data URI: {exc}") from None
    if len(raw) > MAX_NPY_BASE64_BYTES:
        raise ValueError(f"{name}: base64 .npy is over {MAX_NPY_BASE64_BYTES >> 20} MiB decoded")
    try:
        return np.load(io.BytesIO(raw), allow_pickle=False)
    except (ValueError, OSError, EOFError) as exc:
        raise ValueError(f"{name}: the base64 data is not a .npy array: {exc}") from None


def _to_array(p: ParamSpec, value: Any) -> Any:
    arr = _load_array(p.name, value)
    if p.array.dtype is not None:
        arr = arr.astype(p.array.dtype, copy=False)
    err = p.array.check(arr.shape)
    if err:
        raise ValueError(f"{p.name}: {err}")
    return arr


def register(name: str) -> Callable[[type[F]], type[F]]:
    """Class decorator: register a family under ``name``."""

    def deco(cls: type[F]) -> type[F]:
        if name in _REGISTRY and _REGISTRY[name] is not cls:
            raise ValueError(f"family {name!r} is already registered")
        if not isinstance(getattr(cls, "spec", None), ToolSpec):
            raise TypeError(f"family {name!r} must set a ToolSpec as `spec`")
        _REGISTRY[name] = cls
        return cls

    return deco


def get_family(name: str) -> type[Family]:
    """Return the family class registered as ``name``; raises ``KeyError`` if unknown."""
    if name not in _REGISTRY and name in _BUILTIN_MODULES:
        importlib.import_module(_BUILTIN_MODULES[name])
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown family {name!r}; known: {list_families()}") from None


def list_families() -> list[str]:
    """Names of all known families (built-in and registered)."""
    return sorted(set(_REGISTRY) | set(_BUILTIN_MODULES))
