# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

hiTool puts robot perception and planning models (for example SAM3, AnyGrasp, path
planning) behind one interface: read-only MCP tools, configured from one YAML file.
Execution is outside hiTool.

The CPU tools and the `echo` stand-in run anywhere; the GPU model families (SAM3, Grounding
DINO, MoGe-2, MolmoPoint, Contact-GraspNet, GraspGenX, AnyPlace, AnyGrasp) each need their
own environment. Tests use fake backends. Layout: `spec.py` (tool specs, MCP schema and
read-only annotations), `result.py` (typed results and error codes), `protocol.py` (worker
wire format, msgpack, no pickle), `config.py` (`tools.yaml`), `families/` (one file per
model: `load()` / `run()`), `serving/worker.py` (one process per tool), `gateway/` (the one
MCP server, no model dependencies), `launch.py` + `cli.py`
(`hitool up | serve | mcp | list | install | fetch | status`), `install.py` (builds model
environments, sources and weights from `envs/<env>/`: `hitool-env.toml` manifest, uv
project, conda `environment.yml`; AnyGrasp has none and stays manual).

## Commands

```bash
pip install -e '.[dev]'                  # + pytest, ruff, mcp
pytest                                   # full suite
ruff check src tests                     # lint (line-length 100, target py39)
hitool up --config examples/tools.yaml   # echo demo: workers, then the gateway
```

## Conventions

Layout, license (Apache-2.0), ruff line-length 100, and the `src/hitool` package layout
mirror the sibling hiRobot / hiVLA repos; match them. Keep heavy dependencies
optional and lazy-imported (in `load()`); workers never import `mcp`.
