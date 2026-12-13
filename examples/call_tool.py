"""Call hiTool tools from an MCP client: list the tools, then call echo and back_project.

Start the gateway first, then run this (needs ``pip install "hitool[gateway]"``, Python 3.10+):

    hitool up --config examples/cpu.yaml --transport http
    python examples/call_tool.py                       # or: --url http://127.0.0.1:8765/mcp
"""

from __future__ import annotations

import argparse
import asyncio
import os

DEFAULT_URL = os.environ.get("HITOOL_URL", "http://127.0.0.1:8765/mcp")


async def main(url: str) -> None:
    from mcp.client import Client

    async with Client(url) as client:
        tools = await client.list_tools()
        print("tools:", ", ".join(sorted(t.name for t in tools.tools)))

        res = await client.call_tool("echo", {"text": "hello"})
        print("echo:", res.structured_content["data"]["text"])

        # Two pixels of an 8x8 depth image, 2 m everywhere, back to 3D camera-frame points.
        res = await client.call_tool("back_project", {
            "pixels": [[3, 3], [0, 0]],
            "depth": [[2.0] * 8 for _ in range(8)],
            "K": [[10.0, 0, 3.5], [0, 10.0, 3.5], [0, 0, 1]],
        })
        out = res.structured_content
        if not out["ok"]:
            raise SystemExit(f"back_project failed: {out['code']}: {out.get('message')}")
        print("back_project points (m):", out["data"]["points"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=DEFAULT_URL, help=f"gateway MCP URL (default {DEFAULT_URL})")
    asyncio.run(main(parser.parse_args().url))
