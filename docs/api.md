# hiTool API reference

English | [简体中文](./api.zh-CN.md)

This page lists what hiTool exposes: the `tools.yaml` config, the command line, the
per-tool spec and result types, and the extension point for adding a tool. For how each
tool behaves see [Tools](tools.md); for connecting an agent see [MCP](mcp.md).

Conventions used throughout:

- Arrays are `numpy.ndarray`. Angles are radians, distances metres.
- Images are `HxWx3` uint8 RGB. On the wire an `image` parameter is a string: an absolute
  file path, base64, or a `data:` URI.
- A large array in a result is saved to a `.npy` file; the result carries its path, not
  the values.
- Pixel coordinates: origin at the top-left, `x` right, `y` down.

## Contents

- [tools.yaml](#toolsyaml)
- [Command line](#command-line)
- [ToolSpec](#toolspec)
- [ToolResult and ErrorCode](#toolresult-and-errorcode)
- [Writing a tool (the Family contract)](#writing-a-tool-the-family-contract)

## tools.yaml

One file lists every tool, how each one runs, the profiles, and the gateway. Relative
`project` and `output_dir` paths, and `python` paths that contain a `/`, are resolved
against the directory of the YAML file.

```yaml
tools:
  - name: echo            # unique; matches [A-Za-z0-9_][A-Za-z0-9_.-]{0,63}
    family: echo          # the family registered under src/hitool/families/
    args: {inline_max: 16}
profiles:
  default: [echo]
gateway:
  transport: stdio
```

**Tool entry.** `name` and `family` are required; the rest have defaults.

| Key | Default | Meaning |
|---|---|---|
| `name` | — | Tool name, unique in the file. The MCP tool uses it. |
| `family` | — | Registered family name (the model code). |
| `args` | `{}` | Arguments passed to the family's `load()`. |
| `python` | none | Interpreter path for the worker. Mutually exclusive with `project`. |
| `project` | none | A uv project directory, run with `uv run --frozen`. |
| `device` | `cpu` | `auto`, `cpu`, `cuda`, or `cuda:<n>`. `auto` picks a GPU that fits. |
| `gpu_memory_mb` | none | Memory the tool needs; used to place `auto` tools on GPUs. |
| `port` | `0` | Worker port; `0` picks a free one. |
| `weights_revision` | none | A HF revision or checkpoint hash, checked when the worker loads. |
| `max_concurrency` | `1` | Concurrent inference requests in the worker; `/health` is never limited. |

With neither `python` nor `project`, the worker runs in the same interpreter as
`hitool up`. Several tools may share one environment.

**Profiles.** `profiles:` maps a name to a list of tool names. `hitool up --profile NAME`
starts that set. With no profile, `up` starts the `default` profile if defined, else
every tool.

**Gateway.** `transport` is `stdio` or `http` (served at `http://<host>:<port>/mcp`).
`output_dir` is where saved arrays, annotated images and worker logs go (default
`$HITOOL_HOME/outputs`, that is `~/.cache/hitool/outputs`).

## Command line

```
hitool list  --config PATH
hitool up    --config PATH [--profile NAME | --tool NAME] [--transport stdio|http]
                           [--host HOST] [--port PORT] [--health-timeout S]
hitool serve --config PATH --tool NAME [--host HOST] [--port PORT] [--device DEV]
hitool mcp   --config PATH [--transport ...] [--worker NAME=URL] [--name NAME]
                           [--host HOST] [--port PORT]
hitool install [NAME ...] [--all] [--env uv|conda] [--no-weights] [--config PATH]
                          [--home DIR]
hitool fetch   [NAME ...] [--all] [--home DIR]
hitool status  [NAME ...] [--home DIR]
hitool setup   [NAME ...] [--all] [--config PATH [--profile NAME]] [--env auto|uv|conda]
               [--no-weights] [--home DIR] [--check | --dry-run] [--yes] [--json]
```

- **`list`** — print the tools, profiles and registered families of a config.
- **`up`** — start the workers of a profile (or one tool with `--tool`), wait until each
  is healthy, then start the gateway. `--profile` and `--tool` are mutually exclusive;
  with neither, the `default` profile runs. `--tool NAME` serves that one tool as its own
  MCP server named for the tool. SIGTERM (and Ctrl-C) stops the workers.
- **`serve`** — run one worker. Normally `up` starts it for you. `--port-file` writes the
  bound port when ready; `--parent-pid` makes the worker exit when that process is gone.
- **`mcp`** — run only the gateway, against workers that are already up. `--worker
  NAME=URL` points it at a specific worker (repeatable); with none, it reads the workers a
  running `hitool up` wrote. `--name` sets the MCP server name (default `hitool`; `up
  --tool` sets it to the tool name).
- **`install`** — build model environments from `hitool/families/<env>/env/` (needs the `install` extra
  and a source checkout); `fetch` downloads only their sources and weights, `status`
  shows what is in place. A `NAME` is an environment or a tool. See
  [Tools](tools.md#install).
- **`setup`** — check this computer (GPUs, the driver's CUDA, uv / conda / git, disk, a
  Hugging Face token, system prerequisites), then install the environments of the named
  tools or environments, or of the GPU tools of `--config` / `--profile`, after asking.
  `--check` only checks, `--dry-run` lists every step, `--yes` does not ask, `--json`
  prints one JSON object. See [Getting started](getting_started.md#install-model-environments).

The HTTP `--host` / `--port` override `gateway.host` / `gateway.port` from the config.

## ToolSpec

Each tool declares a `ToolSpec` (`hitool.spec`). The worker serves it on `/metadata`; the
gateway turns it into an MCP tool. It is the single source of truth for the tool list, the
input schema, the `outputSchema`, and the annotations.

| Field | Meaning |
|---|---|
| `name` | The tool (and MCP tool) name. |
| `description` | What the tool does; becomes the MCP tool description. |
| `category` | `perception`, `planning` or `geometry`. |
| `params` | Inputs, a tuple of `ParamSpec`. |
| `outputs` | Outputs, a tuple of `ParamSpec`. |
| `frames` | Maps an input/output name to its coordinate frame (for example `image`, `map`), for names whose frame is fixed. A value whose frame depends on the call (`camera`, or `frame` when `camera_pose` is given, as in the geometry, grasp and placement tools) is left out here; the result's `frames` name it. |

A **`ParamSpec`** is one input or output:

| Field | Meaning |
|---|---|
| `name` | Parameter name. |
| `type` | `string`, `integer`, `number`, `boolean`, `object`, `array`, `image`, or `intrinsics` (a 3x3 `K` or an intrinsics object). |
| `required` | Whether the input must be given. |
| `description` | Human-readable description. |
| `array` | An `ArraySpec` (`dtype`, `shape`) when the parameter is an array; a dim of `None` means any length. An array input accepts a `.npy` path, a base64 `.npy` data URI or a small nested list. |
| `default` | Default for an optional input. |
| `enum` | Allowed values, if restricted. |
| `in_files` | Outputs only: delivered as a path in the result's `files`, not in `data` (a saved `.npy` or an annotated image). |

Every tool carries the same annotations, since every tool is a read-only query:
`readOnlyHint: true`, `destructiveHint: false`, `idempotentHint: true`,
`openWorldHint: false`.

## ToolResult and ErrorCode

A tool returns a `ToolResult` (`hitool.result`); it does not raise for expected failures.

| Field | Meaning |
|---|---|
| `ok` | `True` on success. |
| `code` | An `ErrorCode`; `OK` on success. |
| `message` | A short human-readable message. |
| `data` | Numbers, strings and arrays. The gateway saves large arrays to files and publishes them as MCP resources. |
| `files` | Maps a name to a file path the tool wrote. |
| `frames` | Maps a `data` / `files` / `images` key to its coordinate frame. The tools that take `camera_pose` say `camera` without it and the given `frame` (default `base`) with it. |
| `images` | Maps a name to PNG bytes; the gateway saves each, lists the path in `files`, and embeds a preview as an MCP image block (long side at most 1024 px, at most 200 KB: PNG if it fits, else JPEG). |

Build one with `ToolResult.success(message="", **data)` or
`ToolResult.failure(code, message)`.

**`ErrorCode`** values. The planning codes follow Nav2 `ComputePathToPose`.

| Code | When |
|---|---|
| `OK` | Success. |
| `INVALID_INPUT` | An argument is missing, malformed, or out of range. |
| `FRAME_MISMATCH` | Inputs are in incompatible coordinate frames. |
| `BACKEND_UNAVAILABLE` | The requested model backend is not installed or not reachable. |
| `BUSY` | Reserved for a tool that is already running as many calls as it allows; no tool returns it yet. |
| `TIMEOUT` | The tool gave up after its time budget. |
| `INTERNAL` | An unexpected error inside the tool. |
| `START_OCCUPIED` / `GOAL_OCCUPIED` | Planning: the start or goal cell is an obstacle. |
| `START_OUTSIDE_MAP` / `GOAL_OUTSIDE_MAP` | Planning: the start or goal is off the grid. |
| `NO_VALID_PATH` | Planning: no path connects start and goal. |

## Writing a tool (the Family contract)

A tool is a `family_<name>.py` file in its folder under `src/hitool/families/<model>/`: a `Family` subclass
(`hitool.families.base`) registered by name.

```python
from hitool.families.base import Family, register
from hitool.spec import ToolSpec, ParamSpec, ArraySpec
from hitool.result import ToolResult

@register("my_tool")
class MyTool(Family):
    spec = ToolSpec(
        name="my_tool",
        description="One sentence on what it returns.",
        category="perception",
        params=(ParamSpec("image", "image", description="The image."),),
        outputs=(ParamSpec("count", "integer", description="How many found."),),
        frames={"image": "image"},
    )

    def __init__(self, threshold: float = 0.5, **args):
        super().__init__(threshold=threshold, **args)
        self.threshold = threshold

    def load(self) -> None:
        import torch  # heavy deps imported here, never at module top level
        self.model = ...

    def run(self, image) -> ToolResult:
        ...
        return ToolResult.success(f"found {n}", data={"count": n})
```

- `__init__(**args)` receives the entry's `args` from `tools.yaml`; keep them on `self`.
  Before `load()`, the worker sets `self.output_dir`, `self.device` and
  `self.weights_revision`.
- `load()` loads the model and imports torch, vendor SDKs and anything heavy, so `import
  hitool` works without them. It runs once, before the worker opens its port.
- `run(**inputs)` receives the inputs named in `spec.params` (array params decoded to
  ndarrays, image params to `HxWx3` uint8). Return a `ToolResult`. The base class
  validates inputs against the spec in `prepare()` before `run`.
- Register with `@register("<family>")`; the config's `family:` points at this name. A
  built-in family is also listed in `_BUILTIN_MODULES` so it loads on first use.

Add the tool to `tools.yaml` with its environment and resources, and list it in a profile.
Nothing in the gateway changes: the MCP tool, its schema and its annotations come from the
spec. See [Contributing](../CONTRIBUTING.md) for tests and review.
