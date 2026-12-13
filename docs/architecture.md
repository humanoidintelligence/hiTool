# Architecture

**English** | [简体中文](./architecture.zh-CN.md)

![hiTool architecture. An MCP client (hiAgent, Claude Code, any MCP client) connects over MCP (stdio or streamable HTTP) to the gateway, the one MCP server: it has no model dependencies, routes calls, formats results, saves large arrays to files, and marks every tool read-only; it installs as hitool[gateway] (mcp, uvicorn). The gateway reaches each worker over internal HTTP with msgpack arrays (no pickle) on /health, /metadata and /run. hitool up --profile P serves the tools of profile P as one server (without --profile, the default profile); hitool up --tool NAME serves just that tool, named for it, and the two can run side by side. A profile is a named set of tools in tools.yaml, for example default: [echo, plan_path, frontiers, …] and grasping: [segment, detect_grasps]. Each worker is one model in its own environment: a file families/<model>/family_<name>.py with load() and run(**inputs), heavy dependencies imported in load(). Perception holds segment (SAM3, text prompt to masks, scores and boxes), segment_points (SAM3, pixel points or a box to masks), detect (Grounding DINO, text labels to boxes), estimate_depth (MoGe-2, one RGB image to metric depth and K), point_image (MolmoPoint-8B, text to pixel points) and echo, the GPU-free stand-in used by the tests; object pose estimation is marked later and CLIP image embeddings not decided. Planning holds detect_grasps (6-DoF grasp candidates; three backends with one output schema: AnyGrasp, Contact-GraspNet and GraspGenX), predict_placement (AnyPlace placement poses), plan_path and frontiers (A* on a grid, CPU numpy), and cuRobo-style trajectories marked later; failures return a typed result, never raise. Geometry (pixels to 3D and back; numpy on the CPU, no model, one shared module geometry.py) holds back_project (pixels plus depth, or pixels intersected with a plane, to 3D points), project_points (3D points to pixels) and measure_mask (a mask plus depth to a point cloud, a centroid, an axis-aligned box and an oriented box). Its camera convention is the OpenCV optical frame (x right, y down, z forward) with K, an optional distortion model (brown_conrady / plumb_bob, inverse_brown_conrady or kannala_brandt) and an optional camera_pose [x, y, z, qx, qy, qz, qw] from the caller; without camera_pose the results are in the camera frame. Multi-view triangulation and visual hull are marked later. One spec per tool gives name, category and input/output schema and generates the MCP tool list; tools.yaml declares the environment, device auto, gpu_memory_mb and profiles. Files pass between tools through the agent by path; hitool up picks a profile, assigns GPUs by free memory, starts one worker per tool, waits for /health, then starts the gateway. On the right, outside hiTool: execution through hiRobot, the hiWBC layer and IK (mink_ik); the caller executes plans and hiTool never moves the robot.](../assets/architecture.png)

The agent connects only to the gateway, which routes each call to the worker that owns
the tool. Each worker runs one tool in its own environment, with the tool's code (for a
model, its inference) in a `family`. Tools split into perception, planning and geometry (pure numpy, no model);
execution is outside hiTool. The diagram's source is
[assets/architecture.svg](../assets/architecture.svg); re-render it with headless Chrome when
the design changes.

## Design

hiTool follows the classic robotics split of perception, planning and execution and
covers the first two.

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

## Repository structure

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
