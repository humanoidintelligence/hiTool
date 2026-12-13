"""The MCP gateway: one MCP server in front of all tool workers.

At start it reads every worker's ``/metadata`` and turns each :class:`ToolSpec` into an
MCP tool (input schema from :meth:`ToolSpec.input_schema`, the result envelope from
:meth:`ToolSpec.output_schema`, read-only annotations from :meth:`ToolSpec.annotations`,
``_meta.category``). A call is forwarded to the worker; the :class:`ToolResult` comes back
as a text summary, the envelope ``{ok, code, message, data, frames}`` in
``structuredContent`` (on success and on failure), image blocks and resource links.

Files never travel inside a result. Arrays larger than ``inline_max`` elements are saved as
``.npy`` files in ``output_dir``; they, the files a tool wrote (:attr:`ToolResult.files`) and
the full-size result images become MCP resources (``hitool://<tool>/<key>/<n>``) that a
client reads with ``resources/read``. The result carries a ``resource_link`` block per
resource and a reference ``{uri, path[, dtype, shape]}`` in ``data``; ``path`` is the file on
this machine, for clients on the same host. The last ``resource_keep`` resources stay
readable. Result images also follow the text as MCP image blocks: a preview with the long
side at most :data:`hitool.images.EMBED_MAX_SIDE` px, PNG when it fits in
:data:`hitool.images.EMBED_MAX_BYTES`, else JPEG (see :func:`hitool.images.embed_image`),
so a whole result stays well under the 1 MiB SSE event limit of common MCP clients.

This module uses the low-level ``mcp.server.Server`` (mcp 2.x) because the tool list is
only known at run time. It imports no model code: only ``mcp`` and hiTool's light modules.

``mcp`` and ``uvicorn`` (the ``gateway`` extra) are imported inside the functions that need
them, so importing this module works without the extra; the worker client it uses,
:mod:`hitool.worker.client`, needs only the standard library and msgpack.
"""

from __future__ import annotations

import base64
import collections
import logging
import re
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from hitool import __version__
from hitool.images import embed_image, is_png
from hitool.result import ErrorCode, ToolResult
from hitool.spec import ToolSpec
from hitool.worker.client import WorkerClient

log = logging.getLogger("hitool.gateway")

#: Arrays with more elements than this are saved to a file instead of inlined.
DEFAULT_INLINE_MAX = 64
#: Number of recent resources kept readable (``resources/list`` / ``resources/read``).
DEFAULT_RESOURCE_KEEP = 64
#: MIME type of an array resource (NumPy ``.npy``).
NPY_MIME = "application/x-npy"
#: JSON-RPC error code for an unknown resource URI (MCP specification).
RESOURCE_NOT_FOUND = -32002

SERVER_NAME = "hitool"
INSTRUCTIONS = (
    "hiTool robot tools (perception, planning and geometry). Every tool is a read-only query: it "
    "returns results and never moves the robot. Every result's structuredContent is "
    "{ok, code, message, data, frames}; code is OK or an upper snake case error code, and "
    "frames names the coordinate frame of a data key. Large arrays and files in results come "
    "as resource links (hitool://...): read the .npy (application/x-npy) or image bytes with "
    "resources/read; data holds a reference {uri, path, dtype, shape} instead, and path is the "
    "file on the server's machine. Array arguments take an absolute .npy path (same machine), "
    "a small nested list, or a base64 .npy as data:application/x-npy;base64,... (any machine); "
    "not a resource URI. Image arguments take an absolute .png/.jpg path, base64 or a "
    "data:image URI; result images come back as image blocks after the text. K takes a 3x3 "
    "matrix or the intrinsics object {width, height, fx, fy, cx, cy, model, coeffs}."
)


@dataclass(frozen=True)
class Resource:
    """A result file served as an MCP resource: ``resources/read`` returns its bytes."""

    uri: str
    name: str
    path: str
    mime_type: str
    kind: str  # array, image or file
    size: int | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def reference(self) -> dict[str, Any]:
        """What ``data`` holds for it: ``{uri, path}``, plus ``dtype``, ``shape`` for arrays."""
        ref: dict[str, Any] = {"uri": self.uri}
        if "dtype" in self.meta:
            ref["dtype"] = self.meta["dtype"]
            ref["shape"] = list(self.meta["shape"])
        ref["path"] = self.path
        return ref


class EmbeddedImage(NamedTuple):
    """A result image preview to embed as an MCP image block."""

    key: str
    data: bytes
    mime_type: str


def mime_type_of(path: str | Path) -> str:
    suffix = Path(path).suffix.lower()
    if suffix == ".npy":
        return NPY_MIME
    if suffix == ".png":
        return "image/png"
    if suffix in (".jpg", ".jpeg"):
        return "image/jpeg"
    return "application/octet-stream"


class Gateway:
    """Routing, result formatting and the resource registry, independent of the MCP library
    (so it is easy to test)."""

    def __init__(
        self,
        workers: dict[str, str],
        output_dir: str | Path,
        inline_max: int = DEFAULT_INLINE_MAX,
        timeout: float = 300.0,
        resource_keep: int = DEFAULT_RESOURCE_KEEP,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.inline_max = int(inline_max)
        self.resource_keep = max(1, int(resource_keep))
        self.clients: dict[str, WorkerClient] = {}
        self.specs: dict[str, ToolSpec] = {}
        # uri -> Resource, oldest first; files on disk are left alone when an entry is evicted
        self._resources: collections.OrderedDict[str, Resource] = collections.OrderedDict()
        self._lock = threading.Lock()
        self._count = 0
        for name, url in workers.items():
            client = WorkerClient(url, timeout=timeout)
            spec = client.handshake()
            self.clients[name] = client
            self.specs[name] = spec

    def tool_names(self) -> list[str]:
        return list(self.specs)

    def call(self, name: str, arguments: dict[str, Any] | None) -> ToolResult:
        client = self.clients.get(name)
        if client is None:
            return ToolResult.failure(ErrorCode.INVALID_INPUT, f"unknown tool {name!r}")
        return client.run(dict(arguments or {}))

    # --- resources ------------------------------------------------------------------------

    def resources(self) -> list[Resource]:
        """The resources that can still be read, oldest first."""
        with self._lock:
            return list(self._resources.values())

    def resource(self, uri: str) -> Resource:
        """The resource ``uri``; raises ``KeyError`` if it was never returned or was evicted."""
        with self._lock:
            res = self._resources.get(uri)
        if res is None:
            raise KeyError(f"no resource {uri!r}: it was never returned, or more than "
                           f"{self.resource_keep} newer ones came after it")
        return res

    def read_resource(self, uri: str) -> tuple[Resource, bytes]:
        """The resource ``uri`` and its bytes; raises ``KeyError`` if unknown or gone."""
        res = self.resource(uri)
        try:
            return res, Path(res.path).read_bytes()
        except OSError as exc:
            raise KeyError(f"resource {uri!r}: cannot read {res.path}: {exc}") from None

    def _register(self, tool: str, key: str, path: str, kind: str, frames: dict[str, str],
                  dtype: str | None = None, shape: list[int] | None = None) -> Resource:
        mime = mime_type_of(path)
        if dtype is None and mime == NPY_MIME:
            try:
                arr = np.load(path, mmap_mode="r", allow_pickle=False)
                dtype, shape = str(arr.dtype), [int(d) for d in arr.shape]
            except (OSError, ValueError) as exc:
                log.warning("tool %s: cannot read the header of %s: %s", tool, path, exc)
        if dtype is not None:
            kind = "array"
        meta: dict[str, Any] = {}
        if dtype is not None:
            meta["dtype"], meta["shape"] = dtype, list(shape or [])
        if key in frames:
            meta["frame"] = frames[key]
        meta["path"] = path
        try:
            size: int | None = Path(path).stat().st_size
        except OSError:
            size = None
        safe = lambda s: re.sub(r"[^A-Za-z0-9_.-]", "_", s)
        with self._lock:
            self._count += 1
            uri = f"hitool://{safe(tool)}/{safe(key)}/{self._count}"
            res = Resource(uri=uri, name=key, path=path, mime_type=mime, kind=kind, size=size,
                           meta=meta)
            self._resources[uri] = res
            while len(self._resources) > self.resource_keep:
                self._resources.popitem(last=False)
        return res

    # --- results --------------------------------------------------------------------------

    def format(self, name: str, result: ToolResult
               ) -> tuple[str, dict[str, Any], list[EmbeddedImage | Resource]]:
        """Text for the agent, the JSON-safe ``structuredContent`` and the blocks after the text.

        Saves large arrays and every result image to ``output_dir`` and registers them, and
        every file in ``result.files``, as resources. The blocks are :class:`EmbeddedImage`
        previews (from :func:`embed_image`) followed by the :class:`Resource` entries (one
        ``resource_link`` each); ``data`` gets a reference to each resource under its key.
        """
        frames = dict(result.frames)
        links: list[Resource] = []
        data: dict[str, Any] = {}
        for key, value in result.data.items():
            data[key] = self._jsonable(name, key, value, frames, links)
        for key, path in result.files.items():
            res = self._register(name, key, str(path), "file", frames)
            links.append(res)
            _put_reference(data, key, res)
        embeds: list[EmbeddedImage] = []
        image_notes: list[str] = []
        for key, raw in result.images.items():
            res = self._register(name, key, self._save_image(name, key, raw), "image", frames)
            links.append(res)
            _put_reference(data, key, res)
            try:
                embeds.append(EmbeddedImage(key, *embed_image(raw)))
            except Exception as exc:  # noqa: BLE001 - a bad image must not fail the call
                log.warning("tool %s: cannot embed image %r: %s", name, key, exc)
                image_notes.append(f"{key}: not embedded, the image could not be decoded")
        structured = {
            "ok": result.ok,
            "code": result.code.value,
            "message": result.message,
            "data": data,
            "frames": frames,
        }
        if result.ok:
            lines = [f"{name}: ok" + (f", {result.message}" if result.message else "")]
        else:
            lines = [f"{name} failed: {result.code.value}: {result.message}"]
        linked = {res.name for res in links}
        for key, value in data.items():
            if key not in linked:
                lines.append(f"{key}: {_short(value)}{_frame(frames, key)}")
        for res in links:
            lines.append(f"{res.name} ({res.kind}): {res.uri}  {res.path}{_frame(frames, res.name)}")
        lines.extend(image_notes)
        return "\n".join(lines), structured, [*embeds, *links]

    def _jsonable(self, tool: str, key: str, value: Any, frames: dict[str, str],
                  links: list[Resource]) -> Any:
        if isinstance(value, np.ndarray):
            if value.size > self.inline_max:
                path = self._save(tool, key, value)
                res = self._register(tool, key, path, "array", frames,
                                     dtype=str(value.dtype), shape=list(value.shape))
                links.append(res)
                return res.reference()
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, dict):
            return {str(k): self._jsonable(tool, f"{key}.{k}", v, frames, links)
                    for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._jsonable(tool, f"{key}.{i}", v, frames, links)
                    for i, v in enumerate(value)]
        if isinstance(value, bytes):
            return f"<{len(value)} bytes>"
        return value

    def _save(self, tool: str, key: str, arr: np.ndarray) -> str:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{tool}-{key}")
        path = self.output_dir / f"{safe}-{uuid.uuid4().hex[:12]}.npy"
        np.save(path, arr, allow_pickle=False)
        return str(path.resolve())

    def _save_image(self, tool: str, key: str, raw: bytes) -> str:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{tool}-{key}")
        suffix = ".png" if is_png(raw) else ".jpg" if raw[:3] == b"\xff\xd8\xff" else ".bin"
        path = self.output_dir / f"{safe}-{uuid.uuid4().hex[:12]}{suffix}"
        path.write_bytes(raw)
        return str(path.resolve())


def _put_reference(data: dict[str, Any], key: str, res: Resource) -> None:
    if key in data:
        log.warning("result key %r is both data and a file; data keeps the value", key)
        return
    data[key] = res.reference()


def _short(value: Any, limit: int = 200) -> str:
    text = repr(value) if not isinstance(value, str) else value
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _frame(frames: dict[str, str], key: str) -> str:
    return f" [frame: {frames[key]}]" if key in frames else ""


def build_server(gateway: Gateway, server_name: str = SERVER_NAME) -> Any:
    """Build the low-level MCP ``Server`` for ``gateway``: tools, annotations and resources.

    ``server_name`` defaults to the shared ``hitool`` name; a single-tool gateway passes
    its tool name so each one announces itself distinctly.
    """
    import anyio
    import mcp_types as types
    from mcp.server import Server

    tools = []
    for name, spec in gateway.specs.items():
        ann = spec.annotations()
        tools.append(types.Tool(
            name=name,
            title=name,
            description=f"[{spec.category}] {spec.description}",
            input_schema=spec.input_schema(),
            output_schema=spec.output_schema(),
            annotations=types.ToolAnnotations(
                title=name,
                read_only_hint=ann["readOnlyHint"],
                destructive_hint=ann["destructiveHint"],
                idempotent_hint=ann["idempotentHint"],
                open_world_hint=ann["openWorldHint"],
            ),
            meta={"category": spec.category},
        ))
    schemas = {t.name: t.input_schema for t in tools}

    async def on_list_tools(ctx: Any, params: Any) -> Any:
        return types.ListToolsResult(tools=tools)

    async def on_call_tool(ctx: Any, params: Any) -> Any:
        # the worker call blocks (urllib), so run it off the event loop
        result = await anyio.to_thread.run_sync(gateway.call, params.name, params.arguments)
        text, structured, blocks = await anyio.to_thread.run_sync(
            gateway.format, params.name, result)
        content: list[Any] = [types.TextContent(type="text", text=text)]
        for block in blocks:
            if isinstance(block, Resource):
                # files only as links: the bytes come with resources/read, never in the result
                content.append(types.ResourceLink(
                    name=block.name, uri=block.uri, mime_type=block.mime_type, size=block.size,
                    meta=block.meta))
            else:
                content.append(types.ImageContent(
                    type="image", data=base64.b64encode(block.data).decode("ascii"),
                    mime_type=block.mime_type))
        return types.CallToolResult(
            content=content,
            structured_content=structured,
            is_error=not result.ok,
        )

    async def on_list_resources(ctx: Any, params: Any) -> Any:
        return types.ListResourcesResult(resources=[
            types.Resource(name=r.name, uri=r.uri, mime_type=r.mime_type, size=r.size,
                           meta=r.meta)
            for r in gateway.resources()])

    async def on_read_resource(ctx: Any, params: Any) -> Any:
        try:
            res, raw = await anyio.to_thread.run_sync(gateway.read_resource, str(params.uri))
        except KeyError as exc:
            from mcp import MCPError

            raise MCPError(RESOURCE_NOT_FOUND, str(exc.args[0])) from None
        return types.ReadResourceResult(contents=[types.BlobResourceContents(
            uri=res.uri, mime_type=res.mime_type, blob=base64.b64encode(raw).decode("ascii"),
            meta=res.meta)])

    return Server(
        server_name,
        version=__version__,
        instructions=INSTRUCTIONS,
        get_tool_input_schema=schemas.get,
        on_list_tools=on_list_tools,
        on_call_tool=on_call_tool,
        on_list_resources=on_list_resources,
        on_read_resource=on_read_resource,
    )


def run_stdio(server: Any) -> None:
    import anyio
    from mcp.server.stdio import stdio_server

    async def main() -> None:
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    anyio.run(main)


def run_http(server: Any, host: str, port: int) -> None:
    """Serve streamable HTTP at ``http://<host>:<port>/mcp``."""
    import uvicorn

    app = server.streamable_http_app(host=host)
    uvicorn.run(app, host=host, port=port, log_level="warning")
