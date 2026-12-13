"""Worker: /health, /metadata, /run, the concurrency limit, errors become INTERNAL."""

import json
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from hitool.families.base import Family
from hitool.families.echo.family_echo import Echo
from hitool.result import ErrorCode, ToolResult
from hitool.spec import ParamSpec, ToolSpec
from hitool.worker import protocol
from hitool.worker.server import WorkerServer


def start(family, **kw):
    server = WorkerServer(family, port=0, **kw)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


@pytest.fixture
def make_worker(tmp_path):
    started = []

    def make(family=None, **kw):
        family = family or Echo(inline_max=4)
        family.output_dir = tmp_path
        server, thread = start(family, **kw)
        started.append((server, thread))
        return server

    try:
        yield make
    finally:
        for server, thread in started:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


def get_json(url):
    with urllib.request.urlopen(url, timeout=5) as resp:
        return json.loads(resp.read())


def run(server, inputs):
    req = urllib.request.Request(
        server.url + "/run", data=protocol.pack({"inputs": inputs}), method="POST")
    with urllib.request.urlopen(req, timeout=10) as resp:
        return ToolResult.from_dict(protocol.unpack(resp.read()))


def test_health_and_metadata(make_worker):
    server = make_worker(tool_name="echo", family_name="echo")
    assert server.port != 0
    assert get_json(server.url + "/health") == {"status": "ok"}
    meta = get_json(server.url + "/metadata")
    assert meta["protocol_version"] == protocol.PROTOCOL_VERSION
    assert meta["tool"] == "echo"
    assert meta["spec"]["name"] == "echo"
    ToolSpec.from_dict(meta["spec"])


def test_unknown_path_is_404(make_worker):
    server = make_worker()
    with pytest.raises(urllib.error.HTTPError) as err:
        get_json(server.url + "/nope")
    assert err.value.code == 404


def test_run_echo(make_worker):
    server = make_worker()
    result = run(server, {"text": "hi", "array": [[1, 2], [3, 4]]})
    assert result.ok
    assert result.data["text"] == "hi"
    assert result.data["shape"] == [2, 2]
    assert result.data["sum"] == 10.0
    assert result.files == {}


def test_run_large_array_goes_to_file(make_worker, tmp_path):
    server = make_worker()
    result = run(server, {"text": "x", "array": np.arange(100.0)})
    assert result.ok
    saved = np.load(result.files["array"])
    assert saved.shape == (100,)
    assert str(tmp_path) in result.files["array"]


def test_invalid_input(make_worker):
    server = make_worker()
    missing = run(server, {})
    assert not missing.ok and missing.code == ErrorCode.INVALID_INPUT
    unknown = run(server, {"text": "a", "bogus": 1})
    assert unknown.code == ErrorCode.INVALID_INPUT


def test_bad_body_is_invalid_input(make_worker):
    server = make_worker()
    req = urllib.request.Request(server.url + "/run", data=b"\xc1not msgpack", method="POST")
    with urllib.request.urlopen(req, timeout=5) as resp:
        result = ToolResult.from_dict(protocol.unpack(resp.read()))
    assert result.code == ErrorCode.INVALID_INPUT


class Boom(Family):
    spec = ToolSpec(
        name="boom", description="Always fails.", category="perception",
        params=(ParamSpec("text", "string", required=True),), outputs=(),
    )

    def run(self, text):
        raise RuntimeError("kaput")


def test_exception_becomes_internal_and_worker_survives(make_worker):
    server = make_worker(Boom())
    result = run(server, {"text": "x"})
    assert not result.ok
    assert result.code == ErrorCode.INTERNAL
    assert "kaput" in result.message
    assert get_json(server.url + "/health") == {"status": "ok"}
    assert run(server, {"text": "y"}).code == ErrorCode.INTERNAL


class Slow(Family):
    spec = ToolSpec(
        name="slow", description="Sleeps.", category="perception",
        params=(ParamSpec("text", "string", required=True),), outputs=(),
    )

    def __init__(self, **args):
        super().__init__(**args)
        self.lock = threading.Lock()
        self.active = 0
        self.peak = 0

    def run(self, text):
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        time.sleep(0.2)
        with self.lock:
            self.active -= 1
        return ToolResult.success("done")


@pytest.mark.parametrize("limit", [1, 2])
def test_max_concurrency(make_worker, limit):
    family = Slow()
    server = make_worker(family, max_concurrency=limit)
    results = []

    def call():
        results.append(run(server, {"text": "x"}))

    threads = [threading.Thread(target=call) for _ in range(4)]
    for t in threads:
        t.start()
    # /health is not limited: it answers while runs are queued
    assert get_json(server.url + "/health") == {"status": "ok"}
    for t in threads:
        t.join(timeout=10)
    assert len(results) == 4 and all(r.ok for r in results)
    assert family.peak == limit
