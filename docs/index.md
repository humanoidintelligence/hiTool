# hiTool: A Unified MCP Tool Layer for Robot Agents

**English** | [简体中文](./index.zh-CN.md) · [GitHub](https://github.com/humanoidintelligence/hiTool) · [Changelog](../CHANGELOG.md)

hiTool puts robot perception and planning models (segmentation, detection, depth, grasp
and placement candidates, grid path planning) behind one interface: MCP tools for agents,
configured from one YAML file. Geometry tools (pixels to 3D points and back, measuring a
masked object) connect them, in plain numpy. hiTool is read-only and never moves the robot.

- **One interface, many models**: every tool is a standard MCP tool with an input and
  output schema generated from its spec; backends of one tool share one output schema.
- **One command for all tools**: `hitool up --config tools.yaml` starts each tool in its
  own environment behind one MCP server; `--tool NAME` serves a single tool on its own.
- **Read-only**: every tool is a query, so an agent such as Claude Code can call it
  without a confirmation prompt. The caller runs the returned poses or waypoints through
  hiRobot.

![hiTool architecture: an MCP client connects to the gateway, the one MCP server, which routes each call to a worker running one model in its own environment. Perception, planning and geometry tools; execution through hiRobot is outside hiTool.](../assets/architecture.png)

> [!NOTE]
> **Status: early.** The framework runs end to end. The CPU tools run with the base
> install; each GPU tool needs its own environment (AnyGrasp also needs a license issued
> per machine by its authors). APIs are unstable.

## Install

The base install runs the CPU tools. `hitool setup` checks the GPUs, CUDA, uv, conda, git
and disk, then builds a GPU tool's environment and weights and prints the `tools:` entry to
paste into the config. It asks before installing (`--yes` does not ask), and `--check`
only reports what is ready and what is missing.

```bash
pip install 'hitool[gateway]'         # the CPU tools and the gateway (mcp, uvicorn)

# GPU tools: in 0.0.4 `hitool setup` builds environments from a source checkout
git clone https://github.com/humanoidintelligence/hiTool.git && cd hiTool
pip install -e '.[gateway,install]'   # install: for `hitool setup`
hitool setup segment --check          # optional: then without --check to install it
```

The examples below use [examples/tools.yaml](../examples/tools.yaml) from the repo; with a
plain `pip install`, download it or write your own.

## Quick start

`hitool up` starts the `default` profile (the CPU tools) of
[examples/tools.yaml](../examples/tools.yaml):

```bash
hitool list --config examples/tools.yaml      # tools, profiles, families
hitool up --config examples/tools.yaml        # workers, then the gateway (stdio)

# Let Claude Code start it over stdio:
claude mcp add hitool -- hitool up --config /abs/path/to/examples/tools.yaml

# Or serve it over HTTP and connect to the URL (--host / --port override the config):
hitool up --config examples/tools.yaml --transport http --port 8765
claude mcp add --transport http hitool http://127.0.0.1:8765/mcp
```

[Getting started](getting_started.md) goes on from here.

## Pages

| Page | What is in it |
| --- | --- |
| [Getting started](getting_started.md) | Install, the config file, model environments and weights, `hitool setup` |
| [Tools](tools.md) | Every tool's inputs, outputs and errors, and the license of every weight |
| [API reference](api.md) | `tools.yaml`, the command line, `ToolSpec`, `ToolResult` and `ErrorCode` |
| [Connect an AI agent (MCP)](mcp.md) | Connect Claude Code or another MCP client; serve one tool as its own MCP |
| [Architecture](architecture.md) | The gateway, workers and environments, and the repository layout |
| [Add a tool](add_a_tool.md) | A new tool or a new backend for an existing one |
