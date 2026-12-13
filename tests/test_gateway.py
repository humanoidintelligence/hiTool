"""Gateway: an in-process MCP client against a gateway in front of a real echo worker."""

import asyncio
import threading

import numpy as np
import pytest

pytest.importorskip("mcp")

from mcp.client import Client

from hitool.families.base import Family
from hitool.families.echo.family_echo import Echo
from hitool.gateway import Gateway, build_server
from hitool.result import ToolResult
from hitool.spec import ParamSpec, ToolSpec
from hitool.worker.client import WorkerClient, WorkerError
from hitool.worker.server import WorkerServer


@pytest.fixture
def echo_url(tmp_path):
    family = Echo(inline_max=4)
    family.output_dir = tmp_path / "worker-out"
    server = WorkerServer(family, port=0, tool_name="echo", family_name="echo")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.url
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def with_client(echo_url, tmp_path, body):
    gateway = Gateway({"echo": echo_url}, tmp_path / "gw-out", inline_max=8)
    server = build_server(gateway)

    async def go():
        async with Client(server) as client:
            return await body(client)

    return asyncio.run(go())


def test_lists_tool_with_annotations(echo_url, tmp_path):
    async def body(client):
        return await client.list_tools()

    result = with_client(echo_url, tmp_path, body)
    assert [t.name for t in result.tools] == ["echo"]
    tool = result.tools[0]
    assert tool.annotations.read_only_hint is True
    assert tool.annotations.destructive_hint is False
    assert tool.annotations.idempotent_hint is True
    assert tool.annotations.open_world_hint is False
    assert tool.input_schema["required"] == ["text"]


def test_output_schema_validates_real_results(echo_url, tmp_path):
    """The published outputSchema accepts both a real success envelope and a failure one."""
    import jsonschema

    async def body(client):
        listed = await client.list_tools()
        ok = await client.call_tool("echo", {"text": "hi", "array": list(range(100))})
        bad = await client.call_tool("echo", {"array": [1]})  # missing required text
        return listed.tools[0].output_schema, ok, bad

    schema, ok, bad = with_client(echo_url, tmp_path, body)
    assert schema is not None and schema["properties"]["data"]["properties"].keys() >= {"text"}
    assert not ok.is_error and bad.is_error
    # the large array is a resource reference in data; the schema must accept it
    jsonschema.validate(ok.structured_content, schema)
    jsonschema.validate(bad.structured_content, schema)  # failure carries data: {}


def test_call_echo_small(echo_url, tmp_path):
    async def body(client):
        return await client.call_tool("echo", {"text": "hello", "array": [1, 2, 3]})

    result = with_client(echo_url, tmp_path, body)
    assert not result.is_error
    assert "hello" in result.content[0].text
    data = result.structured_content
    assert data["ok"] is True and data["code"] == "OK"
    assert data["data"]["shape"] == [3] and data["data"]["sum"] == 6.0
    assert "files" not in data and "array" not in data["data"]


def test_call_echo_large_array_returns_resource(echo_url, tmp_path):
    async def body(client):
        return await client.call_tool("echo", {"text": "big", "array": list(range(100))})

    result = with_client(echo_url, tmp_path, body)
    assert not result.is_error
    ref = result.structured_content["data"]["array"]
    assert ref["uri"].startswith("hitool://echo/array/")
    assert ref["dtype"] == "float64" and ref["shape"] == [100]
    assert f"array (array): {ref['uri']}  {ref['path']}" in result.content[0].text
    assert np.load(ref["path"]).shape == (100,)
    [link] = [c for c in result.content if c.type == "resource_link"]
    assert link.uri == ref["uri"] and link.mime_type == "application/x-npy"


def test_call_with_bad_input_is_error(echo_url, tmp_path):
    async def body(client):
        return await client.call_tool("echo", {"array": [1]})

    result = with_client(echo_url, tmp_path, body)
    assert result.is_error
    assert result.structured_content["code"] == "INVALID_INPUT"


def test_unreachable_worker_at_start(tmp_path):
    with pytest.raises(WorkerError):
        Gateway({"echo": "http://127.0.0.1:9"}, tmp_path)


def test_handshake_rejects_other_protocol(echo_url, monkeypatch):
    real = WorkerServer.metadata
    monkeypatch.setattr(
        WorkerServer, "metadata", lambda self: {**real(self), "protocol_version": 999})
    with pytest.raises(WorkerError, match="protocol version"):
        WorkerClient(echo_url).handshake()


def test_echo_content_is_one_text_block(echo_url, tmp_path):
    async def body(client):
        return await client.call_tool("echo", {"text": "hello"})

    result = with_client(echo_url, tmp_path, body)
    assert [c.type for c in result.content] == ["text"]
    assert set(result.structured_content) == {"ok", "code", "message", "data", "frames"}


class _Picture(Family):
    """Returns a PNG of the requested size, or a broken one when asked."""

    spec = ToolSpec(
        name="picture", description="", category="perception",
        params=(ParamSpec("width", "integer"), ParamSpec("height", "integer"),
                ParamSpec("broken", "boolean", required=False, default=False),
                ParamSpec("noise", "boolean", required=False, default=False)),
    )

    def run(self, width, height, broken=False, noise=False):
        from hitool.images import encode_png

        img = _noise(height, width) if noise else np.zeros((height, width, 3), np.uint8)
        if not noise:
            img[:, : width // 2] = (255, 0, 0)
        images = {"annotated": b"\x89PNG\r\n\x1a\nnot really" if broken else encode_png(img)}
        return ToolResult.success("drew", data={"n": 1}, images=images,
                                  frames={"annotated": "image"})


def _noise(height, width):
    return np.random.default_rng(0).integers(0, 256, (height, width, 3), np.uint8)


@pytest.fixture
def picture_url():
    pytest.importorskip("PIL")
    server = WorkerServer(_Picture(), port=0, tool_name="picture")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.url
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _call_picture(url, tmp_path, args):
    gateway = Gateway({"picture": url}, tmp_path / "gw-out")
    server = build_server(gateway)

    async def go():
        async with Client(server) as client:
            return await client.call_tool("picture", args)

    return asyncio.run(go())


def _png_size(b64):
    import base64
    import io

    from PIL import Image

    with Image.open(io.BytesIO(base64.b64decode(b64))) as img:
        return img.size, img.convert("RGB").getpixel((0, 0))


def test_result_image_is_embedded_and_saved(picture_url, tmp_path):
    from PIL import Image

    result = _call_picture(picture_url, tmp_path, {"width": 2000, "height": 500})
    assert not result.is_error
    assert [c.type for c in result.content] == ["text", "image", "resource_link"]
    block = result.content[1]
    assert block.mime_type == "image/png"
    assert _png_size(block.data)[0] == (1024, 256)  # long side capped for embedding
    ref = result.structured_content["data"]["annotated"]
    path = ref["path"]
    assert path.startswith(str(tmp_path / "gw-out")) and path.endswith(".png")
    with Image.open(path) as img:
        assert img.size == (2000, 500)  # saved full size
    assert f"annotated (image): {ref['uri']}  {path}" in result.content[0].text
    assert "[frame: image]" in result.content[0].text
    assert result.structured_content["data"]["n"] == 1
    link = result.content[2]
    assert link.uri == ref["uri"] and link.mime_type == "image/png"
    assert link.meta["frame"] == "image"


def test_large_photo_embeds_as_small_jpeg(picture_url, tmp_path):
    import base64
    import io

    from PIL import Image

    from hitool.images import EMBED_MAX_BYTES

    result = _call_picture(picture_url, tmp_path, {"width": 1920, "height": 1080, "noise": True})
    assert not result.is_error
    block = result.content[1]
    assert block.mime_type == "image/jpeg"
    assert len(base64.b64decode(block.data)) <= EMBED_MAX_BYTES
    # the whole result, as JSON on the wire, stays well under a 1 MiB SSE event
    assert len(result.model_dump_json(by_alias=True)) < 512 * 1024
    path = result.structured_content["data"]["annotated"]["path"]
    assert path.endswith(".png")
    with Image.open(path) as img:  # saved file is the full-size, lossless original
        assert np.array_equal(np.asarray(img), _noise(1080, 1920))
    with Image.open(io.BytesIO(base64.b64decode(block.data))) as img:
        assert max(img.size) <= 1024


def test_small_image_not_resized(picture_url, tmp_path):
    result = _call_picture(picture_url, tmp_path, {"width": 40, "height": 30})
    assert _png_size(result.content[1].data) == ((40, 30), (255, 0, 0))


def test_broken_image_is_saved_but_not_embedded(picture_url, tmp_path):
    result = _call_picture(picture_url, tmp_path, {"width": 4, "height": 4, "broken": True})
    assert not result.is_error
    assert [c.type for c in result.content] == ["text", "resource_link"]
    assert "not embedded" in result.content[0].text
    assert "uri" in result.structured_content["data"]["annotated"]
