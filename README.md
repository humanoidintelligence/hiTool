# 👋 hiTool: A Unified MCP Tool Layer for Robot Agents

<div align="center">

**Author:** [The Humanoid Intelligence Team](https://humanoidintelligence.github.io)

[OpenMOSS Group](https://openmoss.ai) / [Shanghai Innovation Institute](https://www.sii.edu.cn/) / [Fudan University](https://www.fudan.edu.cn/en/)

**English** | [简体中文](./README.zh-CN.md) · **Docs:** [Getting started](docs/getting_started.md) · [Tools](docs/tools.md) · [Architecture](docs/architecture.md) · [API reference](docs/api.md) · [MCP](docs/mcp.md) · [Changelog](CHANGELOG.md) · [PyPI](https://pypi.org/project/hitool/) · [Contributing](CONTRIBUTING.md)

**Companions:** [hiRobot](https://github.com/humanoidintelligence/hiRobot) · [hiWBC](https://github.com/humanoidintelligence/hiWBC) · [hiVLA](https://github.com/humanoidintelligence/hiVLA) · [hiAgent](https://github.com/humanoidintelligence/hiAgent)

<!-- tools-gallery:start -->

<table>
<tr><td align="center"><a href="docs/tools.md#back_project"><img src="assets/gallery/back_project.png" width="110" alt="back_project"></a><br><sub>back_project</sub></td><td align="center"><a href="docs/tools.md#project_points"><img src="assets/gallery/project_points.png" width="110" alt="project_points"></a><br><sub>project_points</sub></td><td align="center"><a href="docs/tools.md#measure_mask"><img src="assets/gallery/measure_mask.png" width="110" alt="measure_mask"></a><br><sub>measure_mask</sub></td><td align="center"><a href="docs/tools.md#segment"><img src="assets/gallery/segment.png" width="110" alt="segment"></a><br><sub>segment</sub></td><td align="center"><a href="docs/tools.md#segment_points"><img src="assets/gallery/segment_points.png" width="110" alt="segment_points"></a><br><sub>segment_points</sub></td><td align="center"><a href="docs/tools.md#detect"><img src="assets/gallery/detect.png" width="110" alt="detect"></a><br><sub>detect</sub></td></tr>
<tr><td align="center"><a href="docs/tools.md#estimate_depth"><img src="assets/gallery/estimate_depth.png" width="110" alt="estimate_depth"></a><br><sub>estimate_depth</sub></td><td align="center"><a href="docs/tools.md#point_image"><img src="assets/gallery/point_image.png" width="110" alt="point_image"></a><br><sub>point_image</sub></td><td align="center"><a href="docs/tools.md#detect_grasps"><img src="assets/gallery/detect_grasps.png" width="110" alt="detect_grasps"></a><br><sub>detect_grasps</sub></td><td align="center"><a href="docs/tools.md#predict_placement"><img src="assets/gallery/predict_placement.png" width="110" alt="predict_placement"></a><br><sub>predict_placement</sub></td><td align="center"><a href="docs/tools.md#plan_path"><img src="assets/gallery/plan_path.png" width="110" alt="plan_path"></a><br><sub>plan_path</sub></td><td align="center"><a href="docs/tools.md#frontiers"><img src="assets/gallery/frontiers.png" width="110" alt="frontiers"></a><br><sub>frontiers</sub></td><td align="center"><a href="docs/tools.md"><img src="assets/gallery/more.png" width="110" alt="See all →"></a><br><sub>See all →</sub></td></tr>
</table>

<!-- tools-gallery:end -->

</div>

<!-- toc -->

<details>
<summary><b>Contents</b></summary>

- [Introduction](#introduction)
- [Architecture](#architecture)
- [Unified interface](#unified-interface)
- [Supported tools](#supported-tools)
- [Repository structure](#repository-structure)
- [Quick start](#quick-start)
- [Next steps](#next-steps)
- [Contact](#contact)
- [Citation](#citation)
- [License](#license)

</details>

<!-- /toc -->

## Introduction

hiTool puts robot perception and planning models (segmentation, detection, depth, grasp
and placement candidates, grid path planning) behind one interface: MCP tools for agents,
configured from one YAML file. Geometry tools (pixels to 3D points and back, measuring a
masked object) connect them, in plain numpy. hiTool is read-only and never moves the robot.

- **One interface, many models**: every tool is a standard MCP tool with an input and
  output schema generated from its spec; backends of one tool share one output schema.
- **One command for all tools**: `hitool up --config tools.yaml` starts each tool in its
  own environment behind one MCP server; `--tool NAME` serves a single tool on its own.
- **Natively agent friendly**: every tool is a read-only query, so an agent such as
  Claude Code can call it without a confirmation prompt. Large arrays come back as MCP
  resources.
- **Decoupled from the robot**: hiTool imports neither hiAgent nor hiRobot. The caller
  passes images, depth and intrinsics in, and runs the returned poses or waypoints
  through hiRobot.
- **Layered by design**: a tool is one `family` file; each model runs in its own worker
  and environment, built by `hitool install`; the gateway routes calls and never imports
  a model. [Tools](docs/tools.md) lists each tool's inputs, outputs, errors and the
  license of every weight.

> [!NOTE]
> **Status — early.** The framework runs end to end. The CPU tools run with the base
> install; each GPU tool needs its own environment (AnyGrasp also needs a license issued
> per machine by its authors). APIs are unstable.

## Architecture

![hiTool architecture. An MCP client (hiAgent, Claude Code, any MCP client) connects over MCP (stdio or streamable HTTP) to the gateway, the one MCP server: it has no model dependencies, routes calls, formats results, saves large arrays to files, and marks every tool read-only; it installs as hitool[gateway] (mcp, uvicorn). The gateway reaches each worker over internal HTTP with msgpack arrays (no pickle) on /health, /metadata and /run. hitool up --profile P serves the tools of profile P as one server (without --profile, the default profile); hitool up --tool NAME serves just that tool, named for it, and the two can run side by side. A profile is a named set of tools in tools.yaml, for example default: [echo, plan_path, frontiers, …] and grasping: [segment, detect_grasps]. Each worker is one model in its own environment: a file families/<model>/family_<name>.py with load() and run(**inputs), heavy dependencies imported in load(). Perception holds segment (SAM3, text prompt to masks, scores and boxes), segment_points (SAM3, pixel points or a box to masks), detect (Grounding DINO, text labels to boxes), estimate_depth (MoGe-2, one RGB image to metric depth and K), point_image (MolmoPoint-8B, text to pixel points) and echo, the GPU-free stand-in used by the tests; object pose estimation is marked later and CLIP image embeddings not decided. Planning holds detect_grasps (6-DoF grasp candidates; three backends with one output schema: AnyGrasp, Contact-GraspNet and GraspGenX), predict_placement (AnyPlace placement poses), plan_path and frontiers (A* on a grid, CPU numpy), and cuRobo-style trajectories marked later; failures return a typed result, never raise. Geometry (pixels to 3D and back; numpy on the CPU, no model, one shared module geometry.py) holds back_project (pixels plus depth, or pixels intersected with a plane, to 3D points), project_points (3D points to pixels) and measure_mask (a mask plus depth to a point cloud, a centroid, an axis-aligned box and an oriented box). Its camera convention is the OpenCV optical frame (x right, y down, z forward) with K, an optional distortion model (brown_conrady / plumb_bob, inverse_brown_conrady or kannala_brandt) and an optional camera_pose [x, y, z, qx, qy, qz, qw] from the caller; without camera_pose the results are in the camera frame. Multi-view triangulation and visual hull are marked later. One spec per tool gives name, category and input/output schema and generates the MCP tool list; tools.yaml declares the environment, device auto, gpu_memory_mb and profiles. Files pass between tools through the agent by path; hitool up picks a profile, assigns GPUs by free memory, starts one worker per tool, waits for /health, then starts the gateway. On the right, outside hiTool: execution through hiRobot, the hiWBC layer and IK (mink_ik); the caller executes plans and hiTool never moves the robot.](assets/architecture.png)

The agent connects only to the gateway, which routes each call to the worker that owns
the tool; execution is outside hiTool. The design and the diagram's source are in
[Architecture](docs/architecture.md).

## Unified interface

Every tool is called the same way: named arguments in, one structured result out, with the
input and output schema generated from the tool's spec.

| | Convention |
|---|---|
| Call | `tools/call` on the gateway's MCP server (`hitool up`, stdio or streamable HTTP at `/mcp`); `hitool up --tool NAME` serves one tool as its own MCP. Every tool is marked read-only. |
| Images and arrays | An image is a file path, base64 or a `data:` URI. An array (depth, mask) is a `.npy` path, a base64 `.npy` or a small inline list. |
| Camera | OpenCV optical frame (`x` right, `y` down, `z` forward). `K` is a 3x3 matrix or hiRobot's intrinsics object `{width, height, fx, fy, cx, cy, model?, coeffs?}`; `distortion` is optional. Depth is metres along `z`; 0 or NaN means no reading. |
| Frames | `camera_pose` `[x, y, z, qx, qy, qz, qw]` is the camera's pose in `frame` (default `base`) when the image was taken. Without it, 3D results are in the camera frame. |
| Result | `{ok, code, message, data, frames}`, on failure too: a tool does not raise. `frames` names the frame of each output; large arrays and images come back as MCP resources. |
| Errors | `code` is `OK` or an `ErrorCode`: `INVALID_INPUT`, `FRAME_MISMATCH`, `BACKEND_UNAVAILABLE`, `TIMEOUT`, `INTERNAL`, and for planning `START_OCCUPIED`, `GOAL_OCCUPIED`, `START_OUTSIDE_MAP`, `GOAL_OUTSIDE_MAP`, `NO_VALID_PATH` (`BUSY` is reserved). |

Details: [MCP](docs/mcp.md), [ToolResult and ErrorCode](docs/api.md#toolresult-and-errorcode),
[camera conventions](docs/tools.md#geometry).

## Supported tools

| Category | Tools (model) | Install |
|---|---|---|
| Geometry | `back_project`, `project_points`, `measure_mask` (numpy) | base install |
| Perception | `segment`, `segment_points` (SAM3), `detect` (Grounding DINO), `estimate_depth` (MoGe-2), `point_image` (MolmoPoint-8B), `echo` (test stand-in) | `hitool install sam3`, `detect`, `moge`, `molmopoint` |
| Planning | `detect_grasps` (AnyGrasp, Contact-GraspNet or GraspGenX), `predict_placement` (AnyPlace), `plan_path`, `frontiers` (A* on a grid, numpy) | `hitool install anygrasp`, `contact_graspnet`, `graspgenx`, `anyplace`; the grid tools need only the base install |

Every model tool has run on its real weights for the gallery above; the three
`detect_grasps` backends share one output schema (scores are not comparable across them),
and collision-aware trajectory planning is designed but not built. Details in
[Tools](docs/tools.md).

## Repository structure

<details>
<summary><b>Show the tree</b></summary>

```
hiTool/
├── src/hitool/
│   ├── cli.py               # `hitool list`, `up`, `serve`, `mcp`, `setup`, `install`, `fetch`, `status`
│   ├── setup.py             # `hitool setup`: check this computer, then install what the tools need
│   ├── install.py           # model environments, sources and weights from families/<env>/env/
│   ├── launch.py            # Launcher: pick a profile, assign GPUs, start workers, then the gateway
│   ├── config.py            # load and validate tools.yaml
│   ├── spec.py              # per-tool spec: schema, frames, MCP tool list + outputSchema
│   ├── result.py            # typed result: ok, error code, data, files, images
│   ├── grid.py / images.py  # map_server grids; image and overlay helpers
│   ├── geometry.py          # camera models, poses, depth back-projection (numpy)
│   ├── families/            # one folder per family: family_<name>.py (+ env/ for a model)
│   │   ├── base.py          # Family base class and the registry
│   │   ├── _grasp.py        # helpers shared by the grasp and placement families
│   │   ├── echo/            # GPU-free stand-in used by the tests
│   │   ├── plan_path/       # A* over an occupancy grid (CPU, numpy)
│   │   ├── frontiers/       # exploration points on the grid (CPU, numpy)
│   │   ├── back_project/    # back_project: pixels to 3D points (CPU, numpy)
│   │   ├── project_points/  # project_points: 3D points to pixels (CPU, numpy)
│   │   ├── measure_mask/    # measure_mask: mask + depth to point cloud and boxes (CPU)
│   │   ├── sam3/            # segment + segment_points: segmentation from text or points (SAM3)
│   │   ├── detect/          # detect: open-vocabulary 2D detection (Grounding DINO)
│   │   ├── moge/            # estimate_depth: monocular metric depth (MoGe-2)
│   │   ├── molmopoint/      # point_image: pixel points from text (MolmoPoint-8B)
│   │   ├── anyplace/        # predict_placement: 6-DoF placement candidates (AnyPlace)
│   │   ├── graspgenx/       # detect_grasps: cross-embodiment grasp candidates (GraspGenX)
│   │   ├── contact_graspnet/  # detect_grasps: 6-DoF grasp candidates (Contact-GraspNet)
│   │   └── anygrasp/        # detect_grasps: 6-DoF grasp candidates (AnyGrasp)
│   │       ├── family_anygrasp.py
│   │       └── env/         # install manifest, uv project + lock, conda environment.yml
│   ├── gateway.py           # the MCP server: routing, result formatting, resources
│   └── worker/              # internal HTTP channel between the gateway and the workers
│       ├── server.py        # worker endpoints: /health, /metadata, /run
│       ├── client.py        # what the gateway uses to call a worker
│       └── protocol.py      # wire format (msgpack arrays, no pickle)
├── examples/
│   ├── tools.yaml           # the config to copy: tools, profiles, gateway
│   ├── cpu.yaml             # only the CPU tools; runs without a GPU
│   └── call_tool.py         # an MCP client that calls a running gateway
├── assets/                  # README images; architecture.svg is the diagram source
├── docs/                    # getting started, tools, architecture, API, MCP, add a tool (English and Chinese)
└── tests/                   # pytest suite; fake model backends, no GPU, weights or network
```

</details>

## Quick start

**Setup.** The base install runs the CPU tools. `hitool setup` checks the GPUs, CUDA, uv,
conda, git and disk, then builds each GPU tool's environment and weights and prints the
`tools:` entry to paste into the config; it asks before installing (`--yes` does not),
and `--check` only reports what is ready and what is missing (see
[Getting started](docs/getting_started.md)):

```bash
pip install 'hitool[gateway]'         # the CPU tools and the gateway (mcp, uvicorn)

# GPU tools: in 0.0.4 `hitool setup` builds environments from a source checkout
git clone https://github.com/humanoidintelligence/hiTool.git && cd hiTool
pip install -e '.[gateway,install]'   # install: for `hitool setup`
hitool setup segment --check          # optional: then without --check to install it
```

The examples below use [examples/tools.yaml](examples/tools.yaml) from the repo; with a
plain `pip install`, download it or write your own.

**Run the gateway.** `hitool up` starts the `default` profile (the CPU tools) of
[examples/tools.yaml](examples/tools.yaml):

```bash
hitool list --config examples/tools.yaml      # tools, profiles, families
hitool up --config examples/tools.yaml        # workers, then the gateway (stdio)

# Let Claude Code start it over stdio:
claude mcp add hitool -- hitool up --config /abs/path/to/examples/tools.yaml

# Or serve it over HTTP and connect to the URL (--host / --port override the config):
hitool up --config examples/tools.yaml --transport http --port 8765
claude mcp add --transport http hitool http://127.0.0.1:8765/mcp
```

## Next steps

| To | Read |
|---|---|
| See the interface: `tools.yaml`, the command line, `ToolSpec` and `ToolResult` | [API reference](docs/api.md) |
| Write a config and install the GPU tools | [Getting started](docs/getting_started.md) |
| See what each tool takes and returns | [Tools](docs/tools.md) |
| Connect an AI agent, or serve one tool as its own MCP | [MCP](docs/mcp.md) |
| Add a tool or a backend | [Add a tool](docs/add_a_tool.md), [Contributing](CONTRIBUTING.md) |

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
