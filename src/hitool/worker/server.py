"""One worker process per tool: a small internal HTTP server around one :class:`Family`.

Endpoints (internal to hiTool; only the gateway calls them):

- ``GET /health``: ``{"status": "ok"}`` as JSON. Not limited by ``max_concurrency``.
- ``GET /metadata``: JSON with ``protocol_version``, ``tool`` (the configured name),
  ``family``, ``device`` and ``spec`` (:meth:`ToolSpec.to_dict`).
- ``POST /run``: msgpack ``{"inputs": {...}}`` in, msgpack :meth:`ToolResult.to_dict` out.
  At most ``max_concurrency`` runs at a time; extra requests wait.

``Family.load()`` runs before the port opens, so a worker that answers ``/health`` is ready.
Any exception in a run becomes ``ok=False, code=INTERNAL``; the process keeps serving.
Standard library only (plus numpy / msgpack through :mod:`hitool.worker.protocol`).
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from hitool.families.base import Family
from hitool.result import ErrorCode, ToolResult
from hitool.worker import protocol

log = logging.getLogger("hitool.worker")

#: Largest ``/run`` body accepted (bytes).
MAX_BODY_BYTES = 1 << 30


class WorkerServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        family: Family,
        host: str = "127.0.0.1",
        port: int = 0,
        max_concurrency: int = 1,
        tool_name: str | None = None,
        family_name: str | None = None,
        device: str = "cpu",
    ) -> None:
        self.family = family
        self.tool_name = tool_name or family.spec.name
        self.family_name = family_name or self.tool_name
        self.device = device
        self.max_concurrency = int(max_concurrency)
        self.semaphore = threading.Semaphore(self.max_concurrency)
        super().__init__((host, port), _Handler)

    @property
    def port(self) -> int:
        return int(self.server_address[1])

    @property
    def url(self) -> str:
        host = self.server_address[0]
        if host in ("0.0.0.0", ""):
            host = "127.0.0.1"
        return f"http://{host}:{self.port}"

    def metadata(self) -> dict[str, Any]:
        return {
            "protocol_version": protocol.PROTOCOL_VERSION,
            "tool": self.tool_name,
            "family": self.family_name,
            "device": self.device,
            "max_concurrency": self.max_concurrency,
            "spec": self.family.spec.to_dict(),
        }

    def run_tool(self, inputs: Any) -> ToolResult:
        """Validate and run one call. Never raises."""
        if not isinstance(inputs, dict):
            return ToolResult.failure(ErrorCode.INVALID_INPUT, "inputs must be a mapping")
        try:
            prepared = self.family.prepare(inputs)
        except ValueError as exc:
            return ToolResult.failure(ErrorCode.INVALID_INPUT, str(exc))
        with self.semaphore:
            try:
                result = self.family.run(**prepared)
            except Exception as exc:  # noqa: BLE001 - a tool bug must not kill the worker
                log.error("tool %s failed:\n%s", self.tool_name, traceback.format_exc())
                return ToolResult.failure(ErrorCode.INTERNAL, f"{type(exc).__name__}: {exc}")
        if not isinstance(result, ToolResult):
            return ToolResult.failure(
                ErrorCode.INTERNAL, f"tool returned {type(result).__name__}, not ToolResult"
            )
        return result


class _Handler(BaseHTTPRequestHandler):
    server: WorkerServer
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        log.debug("%s - %s", self.address_string(), format % args)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
        elif self.path == "/metadata":
            self._send_json(200, self.server.metadata())
        else:
            self._send_json(404, {"error": f"no endpoint {self.path}"})

    def do_POST(self) -> None:
        if self.path != "/run":
            self._send_json(404, {"error": f"no endpoint {self.path}"})
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._send_json(411, {"error": "Content-Length required"})
            return
        if length < 0 or length > MAX_BODY_BYTES:
            self._send_json(413, {"error": "request body too large"})
            return
        body = self.rfile.read(length)
        try:
            payload = protocol.unpack(body)
        except (ValueError, TypeError) as exc:
            result = ToolResult.failure(ErrorCode.INVALID_INPUT, f"bad request body: {exc}")
        else:
            inputs = payload.get("inputs", {}) if isinstance(payload, dict) else None
            result = self.server.run_tool(inputs)
        try:
            data = protocol.pack(result.to_dict())
        except (ValueError, TypeError) as exc:
            data = protocol.pack(ToolResult.failure(
                ErrorCode.INTERNAL, f"result is not serializable: {exc}").to_dict())
        self._send(200, protocol.MSGPACK_MEDIA_TYPE, data)

    def _send_json(self, status: int, obj: Any) -> None:
        self._send(status, "application/json", json.dumps(obj).encode("utf-8"))

    def _send(self, status: int, ctype: str, data: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def serve(
    family: Family,
    host: str = "127.0.0.1",
    port: int = 0,
    max_concurrency: int = 1,
    tool_name: str | None = None,
    family_name: str | None = None,
    device: str = "cpu",
    port_file: str | None = None,
) -> None:
    """Load the family, open the port, then serve until interrupted.

    ``port_file``, if given, receives the bound port once the worker is ready (the
    launcher uses it when ``port`` is 0).
    """
    family.load()
    server = WorkerServer(family, host, port, max_concurrency, tool_name, family_name, device)
    if port_file:
        tmp = Path(port_file + ".tmp")
        tmp.write_text(str(server.port), encoding="utf-8")
        tmp.replace(port_file)
    print(f"hitool worker {server.tool_name} serving on {server.url}", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
