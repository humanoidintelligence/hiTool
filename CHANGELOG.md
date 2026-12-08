# Changelog

User-facing changes in each hiTool release, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Before 0.1.0, any
release may change the API incompatibly; such changes are listed under
"Removed" or "Changed" and marked **breaking**.

## [0.0.1] - 2026-12-08

First public release: the framework, the MCP gateway, and the first perception, planning
and geometry tools.

### Added

- **The framework.** One `tools.yaml` describes every tool, its environment and
  resources, the profiles and the gateway. `hitool up` picks a profile, assigns
  `device: auto` tools to GPUs by free memory, starts one worker per tool, waits for
  `/health`, then starts the gateway.
- **The gateway: one MCP server.** An agent connects over MCP (stdio or streamable
  HTTP). The gateway has no model dependencies (`hitool[gateway]`: `mcp`, `uvicorn`): it
  routes calls to the workers and formats results. Every tool carries
  `readOnlyHint: true`, `destructiveHint: false`, `idempotentHint: true`; the MCP tool
  list and its `outputSchema` come from each tool's spec, and `_meta.category` names the
  tool's category.
- **Results.** `structuredContent` is `{ok, code, message, data, frames}` on success and
  on failure; expected failures are returned, not raised. Large arrays, full-size result
  images and files a tool wrote are MCP resources (`hitool://<tool>/<key>/<n>`): one
  `resource_link` each, read with `resources/read`, and a `{uri, path}` reference in
  `data`. The last 64 are kept. The embedded image preview is at most 200 KB, so a result
  stays under the MCP Python client's 1 MiB SSE event limit over HTTP.
- **Inputs.** An array argument is a `.npy` path, a base64 `.npy`
  (`data:application/x-npy;base64,...`, for a client on another machine) or an inline
  list. `K` is a 3x3 matrix or an intrinsics object `{width, height, fx, fy, cx, cy,
  model?, coeffs?}`.
- **One worker per tool, each in its own environment.** A worker loads one model and
  serves internal endpoints only (`/health`, `/metadata`, `/run`; HTTP with msgpack
  arrays, no pickle). Heavy dependencies are imported in `load()` inside that
  environment, so conflicting versions never share an interpreter. `max_concurrency`
  (default 1) limits concurrent inference.
- **`hitool up --tool NAME`**: serve a single tool behind an MCP server named for the
  tool. The whole repo as one MCP and per-tool MCPs can run side by side.
- **Perception tools:** `segment` (open-vocabulary instance segmentation, SAM3),
  `segment_points` (SAM3 from positive and negative pixel points or a box), `detect`
  (open-vocabulary 2D detection, Grounding DINO), `estimate_depth` (monocular metric
  depth, MoGe-2) and `point_image` (pixel points for a text query, MolmoPoint-8B; needs
  about 19 GB of free GPU memory).
- **Planning tools:** `detect_grasps` (6-DoF grasp candidates from depth and
  intrinsics, in the camera frame; three backends with one output: AnyGrasp,
  Contact-GraspNet and GraspGenX; scores are not comparable across backends),
  `predict_placement` (placement poses for one object on another, AnyPlace; unranked),
  `plan_path` (8-connected A* on a ROS map_server grid, obstacles inflated by
  `robot_radius`, Nav2-style error codes) and `frontiers` (exploration frontiers, each
  with a standable, reachable point).
- **Geometry tools** (CPU, numpy, no model): `back_project` (pixels to 3D points, from
  depth or by intersecting a plane), `project_points` (3D points to pixels) and
  `measure_mask` (a masked object's point cloud, centroid, axis-aligned and oriented
  box). All three take optional lens `distortion` (Brown-Conrady, RealSense inverse
  Brown-Conrady, Kannala-Brandt) and an optional `camera_pose` to work in a named frame.
- **`echo`**: a stand-in tool for the tests. Needs no GPU, weights or network.
- **CLI:** `hitool list`, `up`, `serve`, `mcp`.

### Known limitations

- Each GPU tool needs its own environment and weights, set up by hand as described in
  [Tools](docs/tools.md). `detect`, `segment` and `estimate_depth` download their weights
  on first start. Automatic installation is planned for the next release.
- On close tabletop scenes the absolute scale from `estimate_depth` can be far off (2.4x
  on the AnyGrasp sample); align the scale before using it for grasping.
- An MCP client that starts `hitool up` over stdio may not pass `CUDA_VISIBLE_DEVICES`
  through. Set `device: cuda:N` for each tool, or set the variable in the server's `env`.
- Resources are kept in memory, so their URIs stop working when the gateway restarts.
- Check each tool's license in [Tools](docs/tools.md) before any commercial use.

[0.0.1]: https://github.com/humanoidintelligence/hiTool/releases/tag/v0.0.1
