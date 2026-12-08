# hiTool: A Unified MCP Tool Layer for Robot Agents

<div align="center">

<img src="assets/hi_logo.jpg" width="100" alt="Hi logo">

**Author:** [The Humanoid Intelligence Team](https://humanoidintelligence.github.io)

[OpenMOSS Group](https://openmoss.ai) / [Shanghai Innovation Institute](https://www.sii.edu.cn/) / [Fudan University](https://www.fudan.edu.cn/en/)

**English** | [简体中文](./README.zh-CN.md) · **Docs:** [API reference](docs/api.md) · [Tools](docs/tools.md) · [MCP](docs/mcp.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)

**Companions:** [hiRobot](https://github.com/humanoidintelligence/hiRobot) · [hiWBC](https://github.com/humanoidintelligence/hiWBC) · [hiVLA](https://github.com/humanoidintelligence/hiVLA) · [hiAgent](https://github.com/humanoidintelligence/hiAgent)

<!-- tools-gallery:start -->

<table>
<tr><td align="center"><a href="docs/tools.md#back_project"><img src="assets/gallery/back_project.png" width="110" alt="back_project"></a><br><sub>back_project</sub></td><td align="center"><a href="docs/tools.md#project_points"><img src="assets/gallery/project_points.png" width="110" alt="project_points"></a><br><sub>project_points</sub></td><td align="center"><a href="docs/tools.md#measure_mask"><img src="assets/gallery/measure_mask.png" width="110" alt="measure_mask"></a><br><sub>measure_mask</sub></td><td align="center"><a href="docs/tools.md#segment"><img src="assets/gallery/segment.png" width="110" alt="segment"></a><br><sub>segment</sub></td><td align="center"><a href="docs/tools.md#segment_points"><img src="assets/gallery/segment_points.png" width="110" alt="segment_points"></a><br><sub>segment_points</sub></td><td align="center"><a href="docs/tools.md#detect"><img src="assets/gallery/detect.png" width="110" alt="detect"></a><br><sub>detect</sub></td></tr>
<tr><td align="center"><a href="docs/tools.md#estimate_depth"><img src="assets/gallery/estimate_depth.png" width="110" alt="estimate_depth"></a><br><sub>estimate_depth</sub></td><td align="center"><a href="docs/tools.md#point_image"><img src="assets/gallery/point_image.png" width="110" alt="point_image"></a><br><sub>point_image</sub></td><td align="center"><a href="docs/tools.md#detect_grasps"><img src="assets/gallery/detect_grasps.png" width="110" alt="detect_grasps"></a><br><sub>detect_grasps</sub></td><td align="center"><a href="docs/tools.md#predict_placement"><img src="assets/gallery/predict_placement.png" width="110" alt="predict_placement"></a><br><sub>predict_placement</sub></td><td align="center"><a href="docs/tools.md#plan_path"><img src="assets/gallery/plan_path.png" width="110" alt="plan_path"></a><br><sub>plan_path</sub></td><td align="center"><a href="docs/tools.md#frontiers"><img src="assets/gallery/frontiers.png" width="110" alt="frontiers"></a><br><sub>frontiers</sub></td></tr>
</table>

<!-- tools-gallery:end -->

</div>

<details>
<summary><b>Contents</b></summary>

- [Introduction](#introduction)
- [Architecture](#architecture)
- [Repository structure](#repository-structure)
- [Supported tools](#supported-tools)
- [Quick start](#quick-start)
  - [Configuration](#configuration)
  - [Install model environments](#install-model-environments)
  - [Run the gateway](#run-the-gateway)
  - [One tool as its own MCP](#one-tool-as-its-own-mcp)
  - [Run the pieces by hand](#run-the-pieces-by-hand)
- [Add a tool](#add-a-tool)
  - [Development](#development)
- [Contact](#contact)
- [Citation](#citation)
- [License](#license)

</details>

## Introduction

hiTool puts robot perception and planning models (SAM3 segmentation, Grounding DINO
detection, MoGe-2 depth, grasp candidates from AnyGrasp, Contact-GraspNet or GraspGenX,
AnyPlace placement, grid path planning) behind one interface: MCP tools for agents,
configured from one YAML file. It follows the classic robotics split of perception,
planning and execution and covers the first two. Geometry tools (pixels to 3D points and
back, measuring a masked object) connect them, in plain numpy. hiTool is read-only and
never moves the robot.

What the design buys you:

- **All tools in one place, started with one command.** `hitool up --config tools.yaml`
  starts every tool in its own environment and puts them behind one MCP server. An agent
  (hiAgent, Claude Code, any MCP client) connects to that server and gets every tool;
  it does not need to know how each model is installed or served.
- **One tool or all of them as an MCP server.** `hitool up` serves every tool of a
  profile as one server; `hitool up --tool NAME` serves just that tool, under its own name.
  Both can run side by side, so each can sit where it fits: a heavy model on a GPU
  machine, the CPU tools next to the agent.
- **Standard MCP tools that pass no data to each other.** Every tool is a read-only query
  that returns a result and never calls another tool. Data goes through the agent:
  `segment` saves a mask and returns it as an MCP resource (a `resource_link`, read with
  `resources/read`, plus its local path), and the agent passes the mask to `detect_grasps`
  as that path or as a base64 `.npy`. A sequence of tools is the agent's job, written as a skill on the agent
  side.

hiTool imports neither hiAgent nor hiRobot. The caller passes inputs as tool arguments:
the image, the depth (meters, registered to the color image, 0 where there is no reading)
and the 3x3 intrinsics `K`; for path planning, an occupancy grid. Execution is outside
hiTool: planning tools return grasp and placement pose candidates or waypoints, and the
caller runs them through hiRobot and its control layers.

> [!NOTE]
> **Status — early.** The framework runs end to end: the YAML config, one worker
> process per tool, the MCP gateway and `hitool up`. The CPU tools (`plan_path`,
> `frontiers`, the geometry tools and the `echo` stand-in) run today; each GPU tool runs
> in its own environment, which `hitool install` builds (AnyGrasp also needs a license
> issued per machine by its authors). APIs are unstable.

## Architecture

![hiTool architecture. An MCP client (hiAgent, Claude Code, any MCP client) connects over MCP (stdio or streamable HTTP) to the gateway, the one MCP server: it has no model dependencies, routes calls, formats results, saves large arrays to files, and marks every tool read-only; it installs as hitool[gateway] (mcp, uvicorn). The gateway reaches each worker over internal HTTP with msgpack arrays (no pickle) on /health, /metadata and /run. hitool up --profile P serves the tools of profile P as one server (without --profile, the default profile); hitool up --tool NAME serves just that tool, named for it, and the two can run side by side. A profile is a named set of tools in tools.yaml, for example default: [echo, plan_path, frontiers, …] and grasping: [segment, detect_grasps]. Each worker is one model in its own environment: a family file with load() and run(**inputs), heavy dependencies imported in load(). Perception holds segment (SAM3, text prompt to masks, scores and boxes), segment_points (SAM3, pixel points or a box to masks), detect (Grounding DINO, text labels to boxes), estimate_depth (MoGe-2, one RGB image to metric depth and K), point_image (MolmoPoint-8B, text to pixel points) and echo, the GPU-free stand-in used by the tests; object pose estimation is marked later and CLIP image embeddings not decided. Planning holds detect_grasps (6-DoF grasp candidates; three backends with one output schema: AnyGrasp, Contact-GraspNet and GraspGenX), predict_placement (AnyPlace placement poses), plan_path and frontiers (A* on a grid, CPU numpy), and cuRobo-style trajectories marked later; failures return a typed result, never raise. Geometry (pixels to 3D and back; numpy on the CPU, no model, one shared module geometry.py) holds back_project (pixels plus depth, or pixels intersected with a plane, to 3D points), project_points (3D points to pixels) and measure_mask (a mask plus depth to a point cloud, a centroid, an axis-aligned box and an oriented box). Its camera convention is the OpenCV optical frame (x right, y down, z forward) with K, an optional distortion model (brown_conrady / plumb_bob, inverse_brown_conrady or kannala_brandt) and an optional camera_pose [x, y, z, qx, qy, qz, qw] from the caller; without camera_pose the results are in the camera frame. Multi-view triangulation and visual hull are marked later. One spec per tool gives name, category and input/output schema and generates the MCP tool list; tools.yaml declares the environment, device auto, gpu_memory_mb and profiles. Files pass between tools through the agent by path; hitool up picks a profile, assigns GPUs by free memory, starts one worker per tool, waits for /health, then starts the gateway. On the right, outside hiTool: execution through hiRobot, the hiWBC layer and IK (mink_ik); the caller executes plans and hiTool never moves the robot.](assets/architecture.png)

The agent connects only to the gateway, which routes each call to the worker that owns
the tool. Each worker runs one tool in its own environment, with the tool's code (for a
model, its inference) in a `family`. Tools split into perception, planning and geometry (pure numpy, no model);
execution is outside hiTool. The diagram's source is
[assets/architecture.svg](assets/architecture.svg); re-render it with headless Chrome when
the design changes.

## Repository structure

<details>
<summary><b>Show the tree</b></summary>

```
hiTool/
├── src/hitool/
│   ├── cli.py               # `hitool list`, `up`, `serve`, `mcp`, `install`, `fetch`, `status`
│   ├── install.py           # model environments, sources and weights from envs/<env>/
│   ├── launch.py            # Launcher: pick a profile, assign GPUs, start workers, then the gateway
│   ├── config.py            # load and validate tools.yaml
│   ├── spec.py              # per-tool spec: schema, frames, MCP tool list + outputSchema
│   ├── result.py            # typed result: ok, error code, data, files, images
│   ├── protocol.py          # internal worker wire format (msgpack arrays, no pickle)
│   ├── grid.py / images.py  # map_server grids; image and overlay helpers
│   ├── geometry.py          # camera models, poses, depth back-projection (numpy)
│   ├── families/            # one file per tool: load() / run(**inputs) -> dict
│   │   ├── base.py          # Family base class and the registry
│   │   ├── echo.py          # GPU-free stand-in used by the tests
│   │   ├── plan_path.py     # A* over an occupancy grid (CPU, numpy)
│   │   ├── frontiers.py     # exploration points on the grid (CPU, numpy)
│   │   ├── back_project.py  # back_project: pixels to 3D points (CPU, numpy)
│   │   ├── project_points.py  # project_points: 3D points to pixels (CPU, numpy)
│   │   ├── measure_mask.py  # measure_mask: mask + depth to point cloud and boxes (CPU)
│   │   ├── sam3.py          # segment: open-vocabulary segmentation (SAM3)
│   │   ├── sam3_points.py   # segment_points: segmentation from pixel points (SAM3)
│   │   ├── detect.py        # detect: open-vocabulary 2D detection (Grounding DINO)
│   │   ├── moge.py          # estimate_depth: monocular metric depth (MoGe-2)
│   │   ├── molmopoint.py    # point_image: pixel points from text (MolmoPoint-8B)
│   │   ├── anyplace.py      # predict_placement: 6-DoF placement candidates (AnyPlace)
│   │   ├── graspgenx.py     # detect_grasps: cross-embodiment grasp candidates (GraspGenX)
│   │   ├── contact_graspnet.py  # detect_grasps: 6-DoF grasp candidates (Contact-GraspNet)
│   │   └── anygrasp.py      # detect_grasps: 6-DoF grasp candidates (AnyGrasp)
│   ├── serving/             # worker: the internal HTTP endpoints
│   └── gateway/             # the MCP server: routing, result formatting, resources
├── examples/
│   ├── tools.yaml           # the config to copy: tools, profiles, gateway
│   └── outputs/             # saved arrays and worker logs (gitignored contents)
├── envs/<env>/              # per-environment manifest, uv project and conda environment.yml
├── assets/                  # README images; architecture.svg is the diagram source
├── docs/                    # API reference, tools, MCP (English and Chinese)
└── tests/                   # pytest suite; fake model backends, no GPU, weights or network
```

</details>

## Supported tools

The tools, by category (details in [Tools](docs/tools.md)):

| Tool | Category | Model | What it returns |
|---|---|---|---|
| `back_project` | geometry | CPU, numpy | 3D points for pixels, from depth or a plane |
| `project_points` | geometry | CPU, numpy | pixels for 3D points |
| `measure_mask` | geometry | CPU, numpy | point cloud, centroid and 3D boxes of a masked object |
| `segment` | perception | SAM3 | instance masks, scores and boxes for a text prompt |
| `segment_points` | perception | SAM3 | masks for one object from pixel points on it or a box around it |
| `detect` | perception | Grounding DINO | 2D boxes for named objects |
| `estimate_depth` | perception | MoGe-2 | monocular metric depth from one RGB image |
| `point_image` | perception | MolmoPoint-8B | pixel points on what a text query names |
| `detect_grasps` | planning | AnyGrasp, Contact-GraspNet or GraspGenX | 6-DoF grasp candidates in the camera frame |
| `predict_placement` | planning | AnyPlace | 6-DoF placement poses for one object on another |
| `plan_path` | planning | A* (CPU, numpy) | waypoints on a map_server occupancy grid |
| `frontiers` | planning | CPU, numpy | exploration points on the same kind of grid |
| `echo` | perception | none (CPU) | its input; the stand-in used by the tests |

`detect_grasps` has three backends with one output schema; the config picks one with
`family:` (`anygrasp`, `contact_graspnet` or `graspgenx`). Their scores are not comparable
across backends. Collision-aware trajectory planning (cuRobo-style) is designed but not
built yet.

## Quick start

```bash
git clone https://github.com/humanoidintelligence/hiTool.git && cd hiTool
pip install -e '.[gateway]'      # the gateway extra: mcp, uvicorn

hitool list --config examples/tools.yaml     # tools, profiles, families
```

### Configuration

One `tools.yaml` lists every tool, how each one runs, the profiles and the gateway. An
excerpt of [examples/tools.yaml](examples/tools.yaml):

```yaml
tools:
  - name: echo
    family: echo                 # the model code, under hitool/families/
    args: {inline_max: 16}       # arrays with more elements are saved as .npy files

  # - name: segment                          # `hitool install sam3` prints this entry
  #   family: sam3
  #   python: /path/to/sam3-env/bin/python   # its own interpreter (sam3 pins numpy<2)
  #   device: auto                           # pick a GPU that fits gpu_memory_mb
  #   gpu_memory_mb: 7000
  #   max_concurrency: 1

  # - name: detect_grasps
  #   family: anygrasp                       # or contact_graspnet, graspgenx: same outputs
  #   python: /path/to/anygrasp-env/bin/python
  #   device: auto
  #   gpu_memory_mb: 6000
  #   args: {checkpoint: /path/to/checkpoint_detection.tar}

  - name: plan_path              # CPU, numpy only: A* over a map_server .yaml + .pgm
    family: plan_path
    device: cpu

  - name: frontiers              # CPU, numpy only: exploration points on the grid
    family: frontiers
    device: cpu

  - name: back_project           # CPU, numpy only: pixels + depth (or a plane) to 3D points
    family: back_project         # project_points and measure_mask are declared the same way
    device: cpu

profiles:                        # named sets of tools to start together
  default: [echo, plan_path, frontiers, back_project]
  # grasping: [segment, detect_grasps]   # hitool up --profile grasping

gateway:
  transport: stdio               # or http, served at http://<host>:<port>/mcp
  host: 127.0.0.1
  port: 8765
  output_dir: ./outputs          # saved arrays and worker logs
```

Each tool runs in the interpreter given by `python:`, in a uv project given by `project:`
(`uv run --frozen`), or in the current interpreter. Several tools may share one
environment. `hitool up` picks a profile, assigns `device: auto` tools to GPUs by free
memory, starts one worker per tool, waits for `/health`, then starts the gateway.

A profile is a named list of tools from `tools:` that `hitool up` starts together. The
config can declare many tools, including GPU models you don't always need, and each
profile picks the ones for one job: `hitool up --profile grasping` starts only `segment`
and `detect_grasps`, and the agent sees only those tools. Without `--profile`,
`hitool up` starts the `default` profile, or every tool if there is no `default`.
`--tool NAME` starts a single tool instead of a profile.

### Install model environments

Each GPU tool runs in its own environment with pinned dependencies and weights.
`hitool install` builds one from the manifest in `envs/<env>/`, so it runs from a source
checkout installed with `pip install -e`. It needs [uv](https://docs.astral.sh/uv/) (the
default) or conda, and git.

```bash
pip install -e '.[gateway,install]'     # the install extra: huggingface_hub

hitool install sam3                     # an environment, or a tool name such as segment
hitool install moge detect --env conda  # a conda environment instead of uv
hitool install --all --no-weights       # every environment, without the weights
hitool fetch sam3                       # only the upstream sources and weights
hitool status                           # what is installed for each environment
```

- A name is an environment or a tool. `detect_grasps` has several backends, so name the
  environment (`contact_graspnet` or `graspgenx`), or pass `--config tools.yaml` and the
  tool resolves through its `family:` in that config.
- Sources, weights and conda environments go under `$HITOOL_HOME` (default
  `~/.cache/hitool`); `--home DIR` overrides it. A uv environment is `envs/<env>/.venv`.
  Running a command again skips what is already in place.
- At the end `install` prints a `tools:` block for `tools.yaml` with the environment
  (`project:` for uv, `python:` for conda) and the weight paths in `args:` filled in. Paste
  it into your config. With `--config`, the `project:` path is relative to that file.
- SAM3's weights (`facebook/sam3`) are gated. Request access on
  [the model page](https://huggingface.co/facebook/sam3), then log in (`hf auth login`) or
  set `HF_TOKEN` before installing `sam3`. A mirror set with `HF_ENDPOINT` is used only for
  public weights; gated weights come only from huggingface.co, so unset `HF_ENDPOINT` for
  `sam3`.

| Environment | Tools | GPU | Weights | License |
|---|---|---|---|---|
| `detect` | `detect` | yes | about 0.7 GB | Apache-2.0 |
| `sam3` | `segment`, `segment_points` | yes | about 3.45 GB, gated | SAM License (Meta) |
| `moge` | `estimate_depth` | yes | about 1.3 GB | MIT |
| `molmopoint` | `point_image` | yes | about 35 GB | Apache-2.0; research and educational use per the model card |
| `contact_graspnet` | `detect_grasps` | yes | 27 MB, in the source checkout | NVIDIA Source Code License, non-commercial |
| `graspgenx` | `detect_grasps` | yes | about 1.6 GB | NVIDIA Open Model License (weights) |
| `anyplace` | `predict_placement` | yes | 371 MB zip, unpacked on install | code MIT; checkpoints state no license |
| `anygrasp` | `detect_grasps` | yes | checkpoint from the AnyGrasp authors (manual) | per-machine AnyGrasp license; conda only |

Each environment also takes several GB of disk for torch with CUDA. `install` prints the
license and notice of everything it downloads; read them before use. `anygrasp` (the AnyGrasp backend
of `detect_grasps`) builds with `--env conda` only, and its license and checkpoint are a
manual step on each machine: apply to the AnyGrasp authors with the machine's feature ID
and put the files they send where `install` says. Until then `install anygrasp` exits
with code 3 and prints those instructions. Details and the manual setup of every tool are in [Tools](docs/tools.md#install).

### Run the gateway

```bash
hitool up --config examples/tools.yaml        # workers, then the gateway (stdio)

# Let Claude Code start it over stdio:
claude mcp add hitool -- hitool up --config /abs/path/to/examples/tools.yaml

# Or serve it over HTTP and connect to the URL (--host / --port override the config):
hitool up --config examples/tools.yaml --transport http --port 8765
claude mcp add --transport http hitool http://127.0.0.1:8765/mcp
```

### One tool as its own MCP

`hitool up --tool NAME` starts just that worker behind an MCP server named for the tool.
A profile served as one MCP and per-tool MCPs can run side by side.

```bash
hitool up --config examples/tools.yaml --tool plan_path --transport http --port 8766
claude mcp add --transport http plan_path http://127.0.0.1:8766/mcp
```

### Run the pieces by hand

`hitool serve` runs a single worker and `hitool mcp` runs only the gateway, for when the
workers are already up. `hitool mcp --worker NAME=URL` points the gateway at a specific
worker, and `--name` sets the MCP server name (what `up --tool` does for you).

## Add a tool

A tool is one file under [`src/hitool/families/`](src/hitool/families/): a `Family`
subclass with a `spec` (name, category, input and output schema), `load()` and
`run(**inputs)`, registered by name. Heavy dependencies go inside `load()`, so `hitool`
imports without them and a missing environment gives a clear error. Add the tool to
`tools.yaml` with its environment (`python:` or `project:`) and resources (`device`,
`gpu_memory_mb`), and list it in a profile. No change to the gateway: the MCP tool list,
its schema and the read-only annotations come from the spec.

A new backend for an existing tool is its own family with the same tool name and the same
outputs, as `anygrasp`, `contact_graspnet` and `graspgenx` are for `detect_grasps`; the
config picks one with `family:`. A new tool also gets a row in the table under
[Supported tools](#supported-tools) and in [Tools](docs/tools.md); see [Contributing](CONTRIBUTING.md)
for the full checklist.

### Development

```bash
pip install -e '.[dev]'
pytest
ruff check src tests
```

Tests use the `echo` tool, the CPU planning and geometry tools and fake backends for the GPU models,
so they need no GPU, weights or network.

## Contact

- [Peng Li](https://artpli.github.io): pengli.ds [at] gmail.com
- [Xipeng Qiu](https://xpqiu.github.io): xpqiu [at] fudan.edu.cn

## Citation

If you use hiTool in your research, please cite it:

```bibtex
@misc{hitool,
  title  = {hiTool: A Unified MCP Tool Layer for Robot Agents},
  author = {Li, Peng and Zhang, Yifei and Qiu, Xipeng},
  year   = {2026},
  url    = {https://github.com/humanoidintelligence/hiTool}
}
```

## License

[Apache License 2.0](LICENSE). See [LICENSE](LICENSE) for the full terms.
