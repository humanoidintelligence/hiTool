"""Tool specs: what each tool takes and returns.

A worker serves its family's :class:`ToolSpec` on ``/metadata`` (as :meth:`ToolSpec.to_dict`);
the gateway rebuilds it with :meth:`ToolSpec.from_dict` and turns it into an MCP tool
(:meth:`ToolSpec.input_schema`, :meth:`ToolSpec.annotations`). No dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

CATEGORIES = ("perception", "planning", "geometry")

#: Scalar parameter types and their JSON Schema names.
#: ``image`` is a string on the wire (path, base64 or data URI, see :mod:`hitool.images`).
#: ``intrinsics`` is camera intrinsics: a 3x3 ``K`` (in any array form) or an object
#: ``{width, height, fx, fy, cx, cy, model?, coeffs?}``, see
#: :func:`hitool.geometry.intrinsics_from`.
PARAM_TYPES = ("string", "integer", "number", "boolean", "object", "array", "image", "intrinsics")

#: What an array parameter accepts, appended to its description.
ARRAY_PARAM_NOTE = ("an absolute path to a .npy file, a small nested list, or a base64 .npy "
                    "as data:application/x-npy;base64,...")

#: JSON Schema of the camera intrinsics object (the hiRobot ``CameraIntrinsics`` fields).
INTRINSICS_OBJECT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "width": {"type": "integer"}, "height": {"type": "integer"},
        "fx": {"type": "number"}, "fy": {"type": "number"},
        "cx": {"type": "number"}, "cy": {"type": "number"},
        "model": {"type": "string"},
        "coeffs": {"type": "array", "items": {"type": "number"}},
    },
    "required": ["width", "height", "fx", "fy", "cx", "cy"],
}

#: JSON Schema of a reference to a result file served as an MCP resource. An array
#: (``.npy``) also carries ``dtype`` and ``shape``; ``path`` is the file on the gateway host.
RESOURCE_REF_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"uri": {"type": "string"}, "path": {"type": "string"},
                   "dtype": {"type": "string"},
                   "shape": {"type": "array", "items": {"type": "integer"}}},
    "required": ["uri", "path"],
}


@dataclass(frozen=True)
class ArraySpec:
    """dtype and shape of an array. A ``None`` dtype means any; a ``None`` dim means any length."""

    dtype: str | None = None
    shape: tuple[int | None, ...] | None = None

    def describe(self) -> str:
        dims = "any shape" if self.shape is None else (
            "(" + ", ".join("N" if d is None else str(d) for d in self.shape) + ")"
        )
        return f"{self.dtype or 'any dtype'} array, {dims}"

    def check(self, shape: tuple[int, ...]) -> str | None:
        """Return an error message if ``shape`` does not match, else ``None``."""
        if self.shape is None:
            return None
        if len(shape) != len(self.shape):
            return f"expected {len(self.shape)} dims, got shape {tuple(shape)}"
        for want, got in zip(self.shape, shape):
            if want is not None and want != got:
                return f"expected shape {self.describe()}, got {tuple(shape)}"
        return None

    def to_dict(self) -> dict[str, Any]:
        return {"dtype": self.dtype, "shape": None if self.shape is None else list(self.shape)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ArraySpec:
        shape = d.get("shape")
        return cls(dtype=d.get("dtype"), shape=None if shape is None else tuple(shape))


@dataclass(frozen=True)
class ParamSpec:
    """One input (or output) of a tool.

    ``type`` is a JSON Schema type, ``image`` or ``intrinsics``. An array parameter
    (``array`` set) accepts a path to a ``.npy`` file, a small nested list of numbers or a
    base64 ``.npy`` (``data:application/x-npy;base64,...``). An ``image`` parameter is a
    string (absolute file path, base64 or data URI) that the worker decodes to an ``HxWx3``
    uint8 RGB array before :meth:`Family.run`. An ``intrinsics`` parameter is a 3x3 ``K``
    in any array form (made a float64 ndarray) or an intrinsics object (passed on as a
    dict); the family turns it into ``K`` with :func:`hitool.geometry.intrinsics_from`.
    """

    name: str
    type: str = "string"
    required: bool = True
    description: str = ""
    array: ArraySpec | None = None
    default: Any = None
    enum: tuple[Any, ...] | None = None
    #: Outputs only: the tool returns the value as a file (``ToolResult.files`` or
    #: ``images``, e.g. a saved ``.npy`` or an annotated image). The gateway serves it as an
    #: MCP resource and puts a reference ``{uri, path[, dtype, shape]}`` in ``data``.
    #: Ignored for inputs.
    in_files: bool = False

    def __post_init__(self) -> None:
        if self.type not in PARAM_TYPES:
            raise ValueError(f"param {self.name!r}: unknown type {self.type!r}")

    @property
    def is_array(self) -> bool:
        return self.array is not None

    @property
    def is_image(self) -> bool:
        return self.type == "image"

    @property
    def is_intrinsics(self) -> bool:
        return self.type == "intrinsics"

    def json_schema(self) -> dict[str, Any]:
        desc = self.description
        if self.is_array:
            note = f"{self.array.describe()}: {ARRAY_PARAM_NOTE}"
            desc = f"{desc} ({note})" if desc else note
            schema: dict[str, Any] = {"anyOf": [{"type": "string"}, {"type": "array"}]}
        elif self.is_intrinsics:
            # a 3x3 K (nested list, .npy path or base64 .npy) or an intrinsics object
            schema = {"anyOf": [{"type": "array"}, {"type": "string"},
                                INTRINSICS_OBJECT_SCHEMA]}
        elif self.is_image:
            from hitool.images import IMAGE_PARAM_NOTE

            desc = f"{desc} ({IMAGE_PARAM_NOTE})" if desc else IMAGE_PARAM_NOTE
            # "format": "image" lets a client find image params whatever their name
            schema = {"type": "string", "format": "image"}
        else:
            schema = {"type": self.type}
            if self.enum is not None:
                schema["enum"] = list(self.enum)
        if desc:
            schema["description"] = desc
        if self.default is not None:
            schema["default"] = self.default
        return schema

    def output_json_schema(self) -> dict[str, Any]:
        """JSON Schema of this output's value as it appears in a result's ``data`` map.

        An ``in_files`` (or ``image``) output is a resource reference
        (:data:`RESOURCE_REF_SCHEMA`). Any other array output is either a nested list (small,
        inlined) or a resource reference (large, saved to a ``.npy``), so it accepts both.
        """
        if self.in_files or self.is_image:
            schema: dict[str, Any] = dict(RESOURCE_REF_SCHEMA)
        elif self.type == "array" or self.is_array:
            schema = {"anyOf": [{"type": "array"}, RESOURCE_REF_SCHEMA]}
        elif self.is_intrinsics:
            schema = {"anyOf": [{"type": "array"}, INTRINSICS_OBJECT_SCHEMA]}
        else:
            schema = {"type": self.type}
            if self.enum is not None:
                schema["enum"] = list(self.enum)
        if self.description:
            schema["description"] = self.description
        return schema

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.type,
            "required": self.required,
            "description": self.description,
            "array": None if self.array is None else self.array.to_dict(),
            "default": self.default,
            "enum": None if self.enum is None else list(self.enum),
            "in_files": self.in_files,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ParamSpec:
        arr = d.get("array")
        enum = d.get("enum")
        return cls(
            name=d["name"],
            type=d.get("type", "string"),
            required=d.get("required", True),
            description=d.get("description", ""),
            array=None if arr is None else ArraySpec.from_dict(arr),
            default=d.get("default"),
            enum=None if enum is None else tuple(enum),
            in_files=d.get("in_files", False),
        )


@dataclass(frozen=True)
class ToolSpec:
    """A tool: name, description, category, inputs, outputs and coordinate frames.

    ``frames`` maps an input or output name to the frame it is expressed in (for
    example ``{"grasps": "camera"}``).
    """

    name: str
    description: str
    category: str
    params: tuple[ParamSpec, ...] = ()
    outputs: tuple[ParamSpec, ...] = ()
    frames: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.category not in CATEGORIES:
            raise ValueError(f"tool {self.name!r}: category must be one of {CATEGORIES}")
        names = [p.name for p in self.params]
        if len(names) != len(set(names)):
            raise ValueError(f"tool {self.name!r}: duplicate parameter names")

    def param(self, name: str) -> ParamSpec | None:
        for p in self.params:
            if p.name == name:
                return p
        return None

    def input_schema(self) -> dict[str, Any]:
        """JSON Schema of the tool's arguments, as MCP ``inputSchema`` wants it."""
        schema: dict[str, Any] = {
            "type": "object",
            "properties": {p.name: p.json_schema() for p in self.params},
            "additionalProperties": False,
        }
        required: list[str] = [p.name for p in self.params if p.required]
        if required:
            schema["required"] = required
        return schema

    def output_schema(self) -> dict[str, Any] | None:
        """JSON Schema of the result envelope the gateway puts in ``structuredContent``.

        The envelope is fixed and shared by the hi* MCP servers:
        ``{ok, code, message, data, frames}``, on success and on failure. The tool's
        ``outputs`` describe the *contents of ``data``*. An ``in_files`` output arrives in
        ``data`` as a resource reference (:data:`RESOURCE_REF_SCHEMA`) under its name; it is
        not listed in ``data.properties``. ``None`` when the tool declares no outputs.

        Nothing under ``data`` is marked required: a failed call carries ``data: {}`` and the
        same schema must still validate it. ``data`` is left open (``additionalProperties``
        unset) because the gateway adds keys beyond the declared ones (references to files and
        result images a tool returns without declaring them).
        """
        if not self.outputs:
            return None
        data_props = {p.name: p.output_json_schema() for p in self.outputs if not p.in_files}
        return {
            "type": "object",
            "properties": {
                "ok": {"type": "boolean"},
                "code": {"type": "string"},
                "message": {"type": "string"},
                "data": {"type": "object", "properties": data_props},
                "frames": {"type": "object", "additionalProperties": {"type": "string"}},
            },
            "required": ["ok", "code", "message", "data", "frames"],
            "additionalProperties": False,
        }

    @staticmethod
    def annotations() -> dict[str, bool]:
        """MCP tool annotations. Every hiTool tool is a read-only query."""
        return {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "params": [p.to_dict() for p in self.params],
            "outputs": [p.to_dict() for p in self.outputs],
            "frames": dict(self.frames),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ToolSpec:
        return cls(
            name=d["name"],
            description=d.get("description", ""),
            category=d["category"],
            params=tuple(ParamSpec.from_dict(p) for p in d.get("params", [])),
            outputs=tuple(ParamSpec.from_dict(p) for p in d.get("outputs", [])),
            frames=dict(d.get("frames") or {}),
        )
