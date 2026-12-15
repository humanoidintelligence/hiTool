# Connect an AI agent (MCP)

English | [简体中文](./mcp.zh-CN.md)

hiTool serves its tools as an [MCP](https://modelcontextprotocol.io) server, so an LLM
agent such as Claude Code can list the tools and call them. The gateway is the one MCP
server; each tool runs in its own worker behind it. Every tool is read-only, so the agent
can call it without a confirmation prompt.

## Install

```bash
pip install 'hitool[gateway]'    # the gateway extra: mcp, uvicorn
hitool list --config examples/tools.yaml     # check the tools and profiles first
```

The gateway itself has no model dependencies. Each GPU tool (`segment`, `detect`) needs
its own environment and weights; the CPU tools (`plan_path`, `frontiers`, `echo`) run with
the core install.

## Connect a client

Two transports: **stdio** (the client starts the server and talks over its stdin/stdout)
and **streamable HTTP** (the server runs on a URL that one or more clients connect to).

### Claude Code, over stdio

The client starts `hitool up` for you. Use an absolute config path.

```bash
claude mcp add hitool -- hitool up --config /abs/path/to/examples/tools.yaml
```

### Over HTTP

Run the server, then point the client at the URL:

```bash
hitool up --config examples/tools.yaml --transport http --port 8765
# serves http://127.0.0.1:8765/mcp
claude mcp add --transport http hitool http://127.0.0.1:8765/mcp
```

`--host` / `--port` override `gateway.host` / `gateway.port` in the config. HTTP suits
several agents sharing one running set of workers; stdio suits a single agent that starts
and stops the server with its session.

### One tool as its own MCP

`hitool up --tool NAME` starts just that worker behind an MCP server named for the tool.
The whole repo as one MCP and per-tool MCPs can run side by side on different ports.

```bash
hitool up --config examples/tools.yaml --tool plan_path --transport http --port 8766
claude mcp add --transport http plan_path http://127.0.0.1:8766/mcp
```

### Run the pieces by hand

`hitool serve` runs a single worker and `hitool mcp` runs only the gateway, for when the
workers are already up. `hitool mcp --worker NAME=URL` points the gateway at a specific
worker, and `--name` sets the MCP server name (what `up --tool` does for you).

### Other clients

Any MCP client works. For a client that launches servers itself, give the command
`hitool up --config <abs path>` (stdio). For one that connects to a URL, run the HTTP
server and give `http://<host>:<port>/mcp`.

## What the agent sees

- **Tools.** One MCP tool per tool in the profile, named as in the config, with the input
  schema, an `outputSchema`, and the annotations `readOnlyHint: true`,
  `destructiveHint: false`, `idempotentHint: true`. See [Tools](tools.md) for each one.
- **Results.** A short text summary, any annotated image, and the structured result. The
  embedded image is a preview: long side at most 1024 px and at most 200 KB, PNG when it
  fits and JPEG otherwise, so a result stays well under the 1 MiB SSE event limit of the
  MCP Python client over HTTP. The structured result is `{ok, code, message, data,
  frames}`, on success and on failure.
- **Resources.** The full-size image, large arrays (masks, depth) and files a tool wrote
  are saved under the gateway's `output_dir` and published as MCP resources
  (`hitool://<tool>/<key>/<n>`). The result carries one `resource_link` per resource, and
  `data` holds `{uri, path}` under that key (plus `dtype` and `shape` for an array). Read
  the bytes with `resources/read`; `resources/list` lists them. The gateway keeps the
  last 64; an older URI returns error `-32002`.
- **No prompts.** The gateway publishes tools only. A sequence of tools (find an object,
  then get grasp candidates) is a skill on the agent side, not part of hiTool.

## Passing data between tools

Tools never share state. A result that is too large for the message (a mask, a point
cloud) is saved to a file and returned as a resource. The agent passes it into the next
tool as an argument. For example: `segment` returns a mask, and the agent hands it to a
grasp tool. An array input accepts a `.npy` path (same machine), a base64 `.npy`
(`data:application/x-npy;base64,...`, at most 256 MiB decoded, for a client on another
machine) or a small inline list. `K` accepts a 3x3 matrix or an intrinsics object
`{width, height, fx, fy, cx, cy, model?, coeffs?}`.

## Troubleshooting

- **The server exits at once over stdio.** Run `hitool up` in a terminal with the same
  config and read the error; a worker that cannot find its environment or weights fails
  during start, before the gateway opens.
- **A tool is missing from the list.** It is not in the profile that started. Check
  `hitool list --config ...` and the profile you ran (`--profile`), or start it alone with
  `--tool`.
- **`mcp` extra not found.** Install the gateway extra: `pip install 'hitool[gateway]'` (`pip install -e '.[gateway]'` in a source checkout).
- **A GPU tool fails to load.** Its environment or weights are missing. The CPU tools and
  `echo` do not need either, so test the chain with them first.
