"""HTTP client the gateway uses to call one worker (standard library ``urllib``)."""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from typing import Any

from hitool.result import ErrorCode, ToolResult
from hitool.spec import ToolSpec
from hitool.worker import protocol


class WorkerError(RuntimeError):
    """A worker is unreachable, too old or too new, or answered garbage."""


class WorkerClient:
    """Talks to one worker at ``url`` (for example ``http://127.0.0.1:8001``)."""

    def __init__(self, url: str, timeout: float = 300.0) -> None:
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.metadata: dict[str, Any] = {}
        self.spec: ToolSpec | None = None

    def health(self, timeout: float = 2.0) -> bool:
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=timeout) as resp:
                return resp.status == 200
        except (OSError, ValueError):
            return False

    def handshake(self, timeout: float = 10.0) -> ToolSpec:
        """Fetch ``/metadata``, check the protocol version and keep the spec."""
        try:
            with urllib.request.urlopen(self.url + "/metadata", timeout=timeout) as resp:
                meta = json.loads(resp.read().decode("utf-8"))
        except (OSError, ValueError) as exc:
            raise WorkerError(f"worker {self.url}: cannot read /metadata: {exc}") from exc
        version = meta.get("protocol_version") if isinstance(meta, dict) else None
        if version != protocol.PROTOCOL_VERSION:
            raise WorkerError(
                f"worker {self.url}: protocol version {version!r}, "
                f"gateway speaks {protocol.PROTOCOL_VERSION}"
            )
        try:
            spec = ToolSpec.from_dict(meta["spec"])
        except (KeyError, TypeError, ValueError) as exc:
            raise WorkerError(f"worker {self.url}: bad spec in /metadata: {exc}") from exc
        self.metadata = meta
        self.spec = spec
        return spec

    def run(self, inputs: dict[str, Any]) -> ToolResult:
        """Call ``/run``. Transport failures become a failed :class:`ToolResult`, never raise."""
        try:
            body = protocol.pack({"inputs": inputs})
        except (ValueError, TypeError) as exc:
            return ToolResult.failure(ErrorCode.INVALID_INPUT, f"cannot encode inputs: {exc}")
        req = urllib.request.Request(
            self.url + "/run",
            data=body,
            method="POST",
            headers={"Content-Type": protocol.MSGPACK_MEDIA_TYPE},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = resp.read()
        except urllib.error.HTTPError as exc:
            return ToolResult.failure(ErrorCode.INTERNAL, f"worker answered HTTP {exc.code}")
        except (socket.timeout, TimeoutError):
            return ToolResult.failure(
                ErrorCode.TIMEOUT, f"worker {self.url} did not answer in {self.timeout:g} s"
            )
        except OSError as exc:
            reason = getattr(exc, "reason", exc)
            if isinstance(reason, (socket.timeout, TimeoutError)):
                return ToolResult.failure(
                    ErrorCode.TIMEOUT, f"worker {self.url} did not answer in {self.timeout:g} s"
                )
            return ToolResult.failure(
                ErrorCode.BACKEND_UNAVAILABLE, f"worker {self.url} unreachable: {reason}"
            )
        try:
            payload = protocol.unpack(data)
        except (ValueError, TypeError) as exc:
            return ToolResult.failure(ErrorCode.INTERNAL, f"bad reply from worker: {exc}")
        if not isinstance(payload, dict):
            return ToolResult.failure(ErrorCode.INTERNAL, "bad reply from worker: not a mapping")
        return ToolResult.from_dict(payload)
