"""Typed tool results. Tools return a :class:`ToolResult`; they do not raise for expected failures."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ErrorCode(str, Enum):
    """Result codes. The first seven are shared by every hi* MCP server; the planning codes
    follow Nav2 ``ComputePathToPose``."""

    OK = "OK"
    INVALID_INPUT = "INVALID_INPUT"
    FRAME_MISMATCH = "FRAME_MISMATCH"
    BACKEND_UNAVAILABLE = "BACKEND_UNAVAILABLE"
    BUSY = "BUSY"
    TIMEOUT = "TIMEOUT"
    INTERNAL = "INTERNAL"
    # planning
    START_OCCUPIED = "START_OCCUPIED"
    GOAL_OCCUPIED = "GOAL_OCCUPIED"
    START_OUTSIDE_MAP = "START_OUTSIDE_MAP"
    GOAL_OUTSIDE_MAP = "GOAL_OUTSIDE_MAP"
    NO_VALID_PATH = "NO_VALID_PATH"


@dataclass
class ToolResult:
    """The outcome of one tool call.

    ``data`` holds numbers, strings and (numpy) arrays; the gateway saves large arrays
    to files. ``files`` maps a name to a file path the tool wrote. ``images`` maps a name
    to PNG bytes for the agent to look at: the gateway saves each under its output dir and
    embeds it (downscaled) as an MCP image block. The gateway serves every file (saved
    arrays, ``files``, full-size images) as an MCP resource and puts a reference to it in
    the result's ``data`` under the same name. ``frames`` maps a ``data`` / ``files`` /
    ``images`` key to its coordinate frame.
    """

    ok: bool = True
    code: ErrorCode = ErrorCode.OK
    message: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    files: dict[str, str] = field(default_factory=dict)
    frames: dict[str, str] = field(default_factory=dict)
    images: dict[str, bytes] = field(default_factory=dict)

    @classmethod
    def success(cls, message: str = "", **kwargs: Any) -> ToolResult:
        return cls(ok=True, code=ErrorCode.OK, message=message, **kwargs)

    @classmethod
    def failure(cls, code: ErrorCode, message: str) -> ToolResult:
        if code == ErrorCode.OK:
            raise ValueError("a failure needs a code other than OK")
        return cls(ok=False, code=ErrorCode(code), message=message)

    def to_dict(self) -> dict[str, Any]:
        """Wire form (arrays stay ndarrays; :func:`hitool.worker.protocol.pack` encodes them)."""
        return {
            "ok": self.ok,
            "code": self.code.value,
            "message": self.message,
            "data": dict(self.data),
            "files": dict(self.files),
            "frames": dict(self.frames),
            "images": dict(self.images),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ToolResult:
        try:
            code = ErrorCode(d.get("code", "OK"))
        except ValueError:
            code = ErrorCode.INTERNAL
        return cls(
            ok=bool(d.get("ok", False)),
            code=code,
            message=str(d.get("message", "")),
            data=dict(d.get("data") or {}),
            files={str(k): str(v) for k, v in (d.get("files") or {}).items()},
            frames={str(k): str(v) for k, v in (d.get("frames") or {}).items()},
            images={str(k): bytes(v) for k, v in (d.get("images") or {}).items()
                    if isinstance(v, (bytes, bytearray, memoryview))},
        )
