"""The gateway's MCP output follows the hi MCP conventions (result envelope, error codes,
resources for large arrays, base64 array inputs, annotations, ``K`` as an object)."""

import asyncio
import base64
import io
import re
import threading

import numpy as np
import pytest

pytest.importorskip("mcp")

from mcp import MCPError
from mcp.client import Client

from hitool.families.back_project.family_back_project import BackProject
from hitool.families.echo.family_echo import Echo
from hitool.gateway import Gateway, build_server
from hitool.worker.server import WorkerServer

ENVELOPE = {"ok", "code", "message", "data", "frames"}
INLINE_MAX = 8
K = [[10.0, 0.0, 3.5], [0.0, 10.0, 3.5], [0.0, 0.0, 1.0]]
K_OBJECT = {"width": 8, "height": 8, "fx": 10.0, "fy": 10.0, "cx": 3.5, "cy": 3.5,
            "model": "none", "coeffs": []}


@pytest.fixture
def workers(tmp_path):
    """An echo and a back_project worker on free ports."""
    echo = Echo(inline_max=4)
    echo.output_dir = tmp_path / "echo-out"
    bp = BackProject()
    bp.output_dir = tmp_path / "bp-out"
    servers = {
        "echo": WorkerServer(echo, port=0, tool_name="echo", family_name="echo"),
        "back_project": WorkerServer(bp, port=0, tool_name="back_project",
                                     family_name="back_project"),
    }
    threads = [threading.Thread(target=s.serve_forever, daemon=True) for s in servers.values()]
    for t in threads:
        t.start()
    try:
        yield {name: s.url for name, s in servers.items()}
    finally:
        for s in servers.values():
            s.shutdown()
            s.server_close()
        for t in threads:
            t.join(timeout=5)


def run(workers, tmp_path, body, **kwargs):
    gateway = Gateway(workers, tmp_path / "gw-out", inline_max=INLINE_MAX, **kwargs)

    async def go():
        async with Client(build_server(gateway)) as client:
            return await body(client)

    return asyncio.run(go())


def _lists(value):
    """Every list nested in ``value``."""
    if isinstance(value, list):
        yield value
        for v in value:
            yield from _lists(v)
    elif isinstance(value, dict):
        for v in value.values():
            yield from _lists(v)


def _npy_data_uri(arr):
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return "data:application/x-npy;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def test_envelope_on_success_and_failure(workers, tmp_path):
    async def body(client):
        ok = await client.call_tool("echo", {"text": "hi"})
        bad = await client.call_tool("echo", {"array": [1]})  # missing text
        unknown = await client.call_tool("nope", {})
        return ok, bad, unknown

    ok, bad, unknown = run(workers, tmp_path, body)
    assert not ok.is_error and bad.is_error and unknown.is_error
    for res in (ok, bad, unknown):
        sc = res.structured_content
        assert set(sc) == ENVELOPE
        assert re.fullmatch(r"[A-Z][A-Z0-9]*(_[A-Z0-9]+)*", sc["code"])
        assert isinstance(sc["data"], dict) and isinstance(sc["frames"], dict)
    assert ok.structured_content["ok"] is True and ok.structured_content["code"] == "OK"
    assert ok.content[0].text.startswith("echo: ok")
    assert bad.structured_content["ok"] is False
    assert bad.structured_content["code"] == "INVALID_INPUT"
    assert bad.content[0].text.startswith("echo failed: INVALID_INPUT: ")
    assert unknown.structured_content["code"] == "INVALID_INPUT"


def test_tools_have_annotations_and_category(workers, tmp_path):
    async def body(client):
        return (await client.list_tools()).tools

    tools = run(workers, tmp_path, body)
    assert {t.name for t in tools} == {"echo", "back_project"}
    for t in tools:
        ann = t.annotations
        assert (ann.read_only_hint, ann.destructive_hint, ann.idempotent_hint,
                ann.open_world_hint) == (True, False, True, False)
        dumped = t.model_dump(by_alias=True, exclude_none=True)
        assert dumped["_meta"]["category"] in ("perception", "geometry")
        assert t.description.startswith(f"[{dumped['_meta']['category']}] ")
        assert t.output_schema["required"] == ["ok", "code", "message", "data", "frames"]


def test_large_array_is_a_resource(workers, tmp_path):
    original = np.arange(100, dtype=np.float64) * 0.5

    async def body(client):
        res = await client.call_tool("echo", {"text": "big", "array": original.tolist()})
        caps = client.server_capabilities
        listed = (await client.list_resources()).resources
        [link] = [c for c in res.content if c.type == "resource_link"]
        read = await client.read_resource(link.uri)
        return res, caps, listed, link, read

    res, caps, listed, link, read = run(workers, tmp_path, body)
    assert caps.resources is not None
    assert link.name == "array" and link.mime_type == "application/x-npy"
    assert link.uri.startswith("hitool://echo/array/")
    assert link.meta["dtype"] == "float64" and link.meta["shape"] == [100]
    assert [r.uri for r in listed] == [link.uri]
    ref = res.structured_content["data"]["array"]
    assert ref == {"uri": link.uri, "dtype": "float64", "shape": [100],
                   "path": link.meta["path"]}
    [blob] = read.contents
    assert blob.mime_type == "application/x-npy"
    arr = np.load(io.BytesIO(base64.b64decode(blob.blob)), allow_pickle=False)
    assert np.array_equal(arr, original)
    # no array, and no list longer than inline_max, in structuredContent or the text
    assert all(len(lst) <= INLINE_MAX for lst in _lists(res.structured_content))
    assert "49.5" not in res.content[0].text  # the array's values are not in the text


def test_large_data_array_is_a_resource_with_frame(workers, tmp_path):
    """A data array over inline_max (back_project points) is linked, with its frame."""
    pixels = [[u, v] for u in range(4) for v in range(4)]  # 16 points: 48 > inline_max

    async def body(client):
        res = await client.call_tool("back_project", {
            "pixels": pixels, "K": K, "depth": np.full((8, 8), 2.0).tolist()})
        [link] = [c for c in res.content if c.type == "resource_link" and c.name == "points"]
        read = await client.read_resource(link.uri)
        return res, link, read

    res, link, read = run(workers, tmp_path, body)
    assert not res.is_error
    assert link.meta["frame"] == "camera" and link.meta["shape"] == [16, 3]
    points = np.load(io.BytesIO(base64.b64decode(read.contents[0].blob)), allow_pickle=False)
    assert points.shape == (16, 3) and np.allclose(points[:, 2], 2.0)
    assert all(len(lst) <= INLINE_MAX for lst in _lists(res.structured_content))


def test_unknown_or_evicted_uri_is_32002(workers, tmp_path):
    async def body(client):
        first = await client.call_tool("echo", {"text": "a", "array": list(range(50))})
        second = await client.call_tool("echo", {"text": "b", "array": list(range(50))})
        uris = [next(c.uri for c in r.content if c.type == "resource_link")
                for r in (first, second)]
        listed = [r.uri for r in (await client.list_resources()).resources]
        errors = []
        for uri in ("hitool://echo/array/999", uris[0]):
            with pytest.raises(MCPError) as info:
                await client.read_resource(uri)
            errors.append(info.value)
        await client.read_resource(uris[1])  # the newest one is still there
        return uris, listed, errors

    uris, listed, errors = run(workers, tmp_path, body, resource_keep=1)
    assert listed == [uris[1]]
    for err in errors:
        assert err.error.code == -32002
        assert "no resource" in str(err)


def test_base64_npy_input_round_trips(workers, tmp_path):
    original = np.linspace(0.0, 1.0, 30).reshape(5, 6)

    async def body(client):
        return await client.call_tool("echo", {"text": "b64", "array": _npy_data_uri(original)})

    res = run(workers, tmp_path, body)
    assert not res.is_error
    data = res.structured_content["data"]
    assert data["shape"] == [5, 6] and data["sum"] == pytest.approx(float(original.sum()))
    link = next(c for c in res.content if c.type == "resource_link")
    assert np.array_equal(np.load(link.meta["path"]), original)


def test_bad_base64_input_is_invalid_input(workers, tmp_path):
    async def body(client):
        return await client.call_tool(
            "echo", {"text": "x", "array": "data:application/x-npy;base64,bm90IG5weQ=="})

    res = run(workers, tmp_path, body)
    assert res.is_error and res.structured_content["code"] == "INVALID_INPUT"


def test_K_object_equals_matrix(workers, tmp_path):
    args = {"pixels": [[3, 3], [0, 7]], "depth": np.full((8, 8), 2.0).tolist()}

    async def body(client):
        a = await client.call_tool("back_project", {**args, "K": K})
        b = await client.call_tool("back_project", {**args, "K": K_OBJECT})
        return a, b

    a, b = run(workers, tmp_path, body)
    assert not a.is_error and not b.is_error
    assert a.structured_content["data"] == b.structured_content["data"]


def test_K_object_with_distortion_is_invalid_input(workers, tmp_path):
    async def body(client):
        return await client.call_tool("back_project", {
            "pixels": [[3, 3]], "depth": np.full((8, 8), 2.0).tolist(), "K": K_OBJECT,
            "distortion": {"model": "none"}})

    res = run(workers, tmp_path, body)
    assert res.is_error and res.structured_content["code"] == "INVALID_INPUT"
    assert "not both" in res.structured_content["message"]


def test_base64_npy_over_the_cap_is_rejected(monkeypatch):
    from hitool.families import base

    monkeypatch.setattr(base, "MAX_NPY_BASE64_BYTES", 64)
    with pytest.raises(ValueError, match="MiB decoded"):
        Echo().prepare({"text": "x", "array": _npy_data_uri(np.zeros(100))})


def test_K_object_through_prepare():
    """prepare() turns a K object into K + distortion for a tool with a distortion param,
    and checks its size against the depth."""
    fam = BackProject()
    obj = {**K_OBJECT, "model": "brown_conrady", "coeffs": [0.1, 0, 0, 0, 0]}
    out = fam.prepare({"pixels": [[3, 3]], "depth": np.full((8, 8), 2.0), "K": obj})
    assert np.array_equal(out["K"], np.array(K))
    assert out["distortion"] == {"model": "brown_conrady", "coeffs": [0.1, 0, 0, 0, 0]}
    with pytest.raises(ValueError, match="8x8 image but the image is 4x8"):
        fam.prepare({"pixels": [[3, 3]], "depth": np.ones((8, 4)), "K": K_OBJECT})


def test_K_object_in_grasp_and_placement_families():
    from hitool.families import _grasp
    from hitool.families.anyplace import family_anyplace as anyplace
    from hitool.families.contact_graspnet.family_contact_graspnet import ContactGraspNet

    assert np.array_equal(_grasp.check_K(K_OBJECT, (8, 8)), np.array(K))
    Kp, dist = anyplace._check_K(K_OBJECT, np.ones((8, 8)))
    assert np.array_equal(Kp, np.array(K)) and dist.is_none
    with pytest.raises(ValueError, match="8x8 image"):
        _grasp.check_K(K_OBJECT, (48, 64))
    assert {"type": "array"} in ContactGraspNet.spec.input_schema()["properties"]["K"]["anyOf"]
    # with a distortion param, prepare() splits the object into K + distortion, as for the
    # geometry tools
    obj = {**K_OBJECT, "model": "brown_conrady", "coeffs": [0.1, 0, 0, 0, 0]}
    inp = ContactGraspNet().prepare({"depth": np.ones((8, 8)), "K": obj})
    assert np.array_equal(inp["K"], np.array(K))
    assert inp["distortion"] == {"model": "brown_conrady", "coeffs": [0.1, 0, 0, 0, 0]}
