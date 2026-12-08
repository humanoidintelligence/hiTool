"""`hitool up` end to end: echo worker plus stdio gateway, then everything exits."""

import asyncio
import os
import sys

import pytest

pytest.importorskip("mcp")

from mcp.client import Client
from mcp.client.stdio import StdioServerParameters

from hitool.launch import read_workers_file


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_up_serves_echo_over_stdio_and_cleans_up(tmp_path):
    out = tmp_path / "out"
    cfg = tmp_path / "tools.yaml"
    cfg.write_text(
        "tools:\n"
        "  - {name: echo, family: echo, args: {inline_max: 4}}\n"
        "profiles: {default: [echo]}\n"
        f"gateway: {{transport: stdio, output_dir: {out}}}\n"
    )
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "hitool", "up", "--config", str(cfg), "--health-timeout", "60"],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(
            [p for p in sys.path if p.endswith("src")] + [os.environ.get("PYTHONPATH", "")])},
    )
    seen = {}

    async def go():
        async with Client(params) as client:
            tools = await client.list_tools()
            seen["tools"] = [t.name for t in tools.tools]
            res = await client.call_tool("echo", {"text": "hi", "array": list(range(50))})
            seen["result"] = res
            seen["workers"] = read_workers_file(out)

    try:
        asyncio.run(asyncio.wait_for(go(), timeout=90))
    finally:
        # make sure nothing is left even if the test failed half way
        import subprocess

        subprocess.run(["pkill", "-f", f"--config {cfg}"], check=False)

    assert seen["tools"] == ["echo"]
    assert seen["result"].structured_content["data"]["text"] == "hi"
    assert seen["result"].structured_content["data"]["array"]["path"].endswith(".npy")
    assert "echo" in seen["workers"]

    # after the client disconnects, the gateway, `up` and the worker all exit
    import time

    port = int(seen["workers"]["echo"].rsplit(":", 1)[1])
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if not _port_open(port):
            break
        time.sleep(0.2)
    assert not _port_open(port)
    assert read_workers_file(out) == {}


def _port_open(port):
    import socket

    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0
