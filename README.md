# 👋 hiTool: A Unified MCP Tool Layer for Robot Agents

<div align="center">

<img src="assets/hi_logo.jpg" width="100" alt="Hi logo">

**Author:** [The Humanoid Intelligence Team](https://humanoidintelligence.github.io)

[OpenMOSS Group](https://openmoss.ai) / [Shanghai Innovation Institute](https://www.sii.edu.cn/) / [Fudan University](https://www.fudan.edu.cn/en/)

**English** | [简体中文](./README.zh-CN.md) · **Docs:** [Getting started](docs/getting_started.md) · [Tools](docs/tools.md) · [Architecture](docs/architecture.md) · [API reference](docs/api.md) · [MCP](docs/mcp.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)

**Companions:** [hiRobot](https://github.com/humanoidintelligence/hiRobot) · [hiWBC](https://github.com/humanoidintelligence/hiWBC) · [hiVLA](https://github.com/humanoidintelligence/hiVLA) · [hiAgent](https://github.com/humanoidintelligence/hiAgent)

<!-- tools-gallery:start -->

<table>
<tr><td align="center"><a href="docs/tools.md#back_project"><img src="assets/gallery/back_project.png" width="110" alt="back_project"></a><br><sub>back_project</sub></td><td align="center"><a href="docs/tools.md#project_points"><img src="assets/gallery/project_points.png" width="110" alt="project_points"></a><br><sub>project_points</sub></td><td align="center"><a href="docs/tools.md#measure_mask"><img src="assets/gallery/measure_mask.png" width="110" alt="measure_mask"></a><br><sub>measure_mask</sub></td><td align="center"><a href="docs/tools.md#segment"><img src="assets/gallery/segment.png" width="110" alt="segment"></a><br><sub>segment</sub></td><td align="center"><a href="docs/tools.md#segment_points"><img src="assets/gallery/segment_points.png" width="110" alt="segment_points"></a><br><sub>segment_points</sub></td><td align="center"><a href="docs/tools.md#detect"><img src="assets/gallery/detect.png" width="110" alt="detect"></a><br><sub>detect</sub></td></tr>
<tr><td align="center"><a href="docs/tools.md#estimate_depth"><img src="assets/gallery/estimate_depth.png" width="110" alt="estimate_depth"></a><br><sub>estimate_depth</sub></td><td align="center"><a href="docs/tools.md#point_image"><img src="assets/gallery/point_image.png" width="110" alt="point_image"></a><br><sub>point_image</sub></td><td align="center"><a href="docs/tools.md#detect_grasps"><img src="assets/gallery/detect_grasps.png" width="110" alt="detect_grasps"></a><br><sub>detect_grasps</sub></td><td align="center"><a href="docs/tools.md#predict_placement"><img src="assets/gallery/predict_placement.png" width="110" alt="predict_placement"></a><br><sub>predict_placement</sub></td><td align="center"><a href="docs/tools.md#plan_path"><img src="assets/gallery/plan_path.png" width="110" alt="plan_path"></a><br><sub>plan_path</sub></td><td align="center"><a href="docs/tools.md#frontiers"><img src="assets/gallery/frontiers.png" width="110" alt="frontiers"></a><br><sub>frontiers</sub></td></tr>
</table>

<!-- tools-gallery:end -->

</div>

<!-- toc -->

<details>
<summary><b>Contents</b></summary>

- [Introduction](#introduction)
- [Architecture](#architecture)
- [Repository structure](#repository-structure)
- [Supported tools](#supported-tools)
- [Quick start](#quick-start)
- [Next steps](#next-steps)
- [Contact](#contact)
- [Citation](#citation)
- [License](#license)

</details>

<!-- /toc -->

## Introduction

hiTool puts robot perception and planning models (SAM3 segmentation, Grounding DINO
detection, MoGe-2 depth, grasp candidates from AnyGrasp, Contact-GraspNet or GraspGenX,
AnyPlace placement, grid path planning) behind one interface: MCP tools for agents,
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
- **Detailed docs**: each tool's inputs, outputs, errors and environment, and the
  license of every weight it downloads, are in [Tools](docs/tools.md).
- **Decoupled and layered by design**: a tool is one `family` file; each model runs in
  its own worker and environment, installed by `hitool install`; the gateway routes
  calls and never imports a model.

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
execution is outside hiTool. The design, the diagram's source and the repository tree are
in [Architecture](docs/architecture.md).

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
├── docs/                    # getting started, tools, architecture, API, MCP, add a tool (English and Chinese)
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

**Run the gateway.** The CPU tools (`plan_path`, `frontiers`, the geometry tools and
`echo`) run with this install; `hitool up` starts the `default` profile of
[examples/tools.yaml](examples/tools.yaml):

```bash
hitool up --config examples/tools.yaml        # workers, then the gateway (stdio)

# Let Claude Code start it over stdio:
claude mcp add hitool -- hitool up --config /abs/path/to/examples/tools.yaml

# Or serve it over HTTP and connect to the URL (--host / --port override the config):
hitool up --config examples/tools.yaml --transport http --port 8765
claude mcp add --transport http hitool http://127.0.0.1:8765/mcp
```

**GPU tools.** Each runs in its own environment, which `hitool install` builds (for
example `hitool install sam3` for `segment`) and then prints the `tools:` entry to paste
into the config. The config, profiles and every environment are in
[Getting started](docs/getting_started.md).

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
