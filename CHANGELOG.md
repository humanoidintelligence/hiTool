# Changelog

User-facing changes in each hiTool release, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Before 0.1.0, any
release may change the API incompatibly; such changes are listed under
"Removed" or "Changed" and marked **breaking**.

## [0.0.4] - 2026-12-13

A fix for 0.0.3, whose snapshot was missing files.

### Fixed

- The source snapshot of 0.0.3 did not contain the model environment manifests
  (`src/hitool/families/*/env/`, 35 files): the `env/` rule of `.gitignore` left them out.
  From a checkout of 0.0.3, `hitool install`, `fetch`, `status` and `setup` found no
  environment. They are back, and `.gitignore` no longer matches them. Nothing else
  changed; use 0.0.4 instead of 0.0.3.

## [0.0.3] - 2026-12-13

`hitool setup`, model environments that ship in the package, and a new source layout.

### Added

- **`hitool setup`.** One command for what some tools need: tool or environment names, or
  `--config tools.yaml [--profile NAME]` for the GPU tools of a profile (CPU tools are
  listed as built in). It checks this computer (NVIDIA GPUs, the CUDA version the driver
  supports, `uv` / `conda` / `git`, free disk under `$HITOOL_HOME`, a Hugging Face token
  for gated weights, system prerequisites), then installs each environment as
  `hitool install` does, choosing uv or conda per environment (`--env auto`). `--check`
  only checks, without changes or network; `--dry-run` lists every step with licenses and
  notices; `--json` prints one JSON object for an agent, in the schema 1 that the setup
  commands of the hi* repositories share (`tool`, `schema`, `mode`, `ready`, `targets`,
  items with `kind`, `name`, `required`, `status`; see Getting started). It asks before
  installing; `--yes` does not ask, and without a terminal it only checks unless `--yes`
  is given. Nothing is run with sudo: a missing system package, a license to request or
  gated weights without a token is printed with what to do, and that environment is
  skipped. Exit codes as `install`.
- **Manifest keys `cuda` and `[[system]]`.** `cuda` is the CUDA version of an
  environment's torch wheels, compared with the driver by `setup`; every GPU environment
  sets it. `[[system]]` steps are host prerequisites checked before anything is built;
  `anygrasp` declares gcc 12 or older.
- **Examples.** `examples/cpu.yaml` (only the CPU tools; runs without a GPU or model
  environment), `examples/call_tool.py` (an MCP client that lists the tools of a running
  gateway and calls `echo` and `back_project`) and `examples/README.md`. CI starts the CPU
  example over HTTP and runs `call_tool.py` against it.
- **Documentation site.** `docs/` builds with Jekyll (Just the Docs) and is published to
  GitHub Pages by `.github/workflows/docs.yml`, in English and Chinese.

### Changed

- **`detect_grasps` and `predict_placement` take `distortion`, `camera_pose` and `frame`**,
  like the geometry tools. The depth is back-projected with `hitool.geometry` (the code
  `back_project` uses), so a lens distortion, given as `distortion` or as `model`/`coeffs`
  in a `K` object, is undone; before, it was ignored. Without a distortion the cloud is the
  same, bit for bit. With `camera_pose`, grasps, placement candidates, `place_grasp`,
  `workspace`, the input clouds and `grasp` are in `frame` (default `base`), and the
  result's `frames` say so. Without it everything is in the camera frame as before.
- The static `frames` of these tools (`ToolSpec.frames`) no longer list `grasps`,
  `grasp_array`, `candidates` and the other outputs whose frame depends on `camera_pose`;
  read the frame from the result's `frames`, which every call fills in.
- **Exit codes of `install`, `fetch` and `status` (breaking).** 0 ready, 1 something
  required is missing or a step failed, 2 a bad argument (an unknown tool or environment,
  an `--env` the environment does not support, a bad config). Exit code 3 is gone: an
  install with only a manual step left (the AnyGrasp license) now exits 1, and a bad
  argument exits 2 instead of 1. The codes are those of the other hi* repositories.
- `hitool install` checks `[[system]]` steps first and exits 1 with their instructions
  when one is unmet (`anygrasp` without gcc 12 or older used to fail while compiling).
  `hitool status` lists them.
- **Model environments ship in the package; uv environments live under `$HITOOL_HOME`
  (breaking).** The manifests moved from the top-level `envs/<env>/` of the checkout to
  `hitool/families/<env>/env/`, next to the family code. `hitool install` builds a uv
  environment into `$HITOOL_HOME/venvs/<env>` (was `envs/<env>/.venv`) and prints
  `python: <that venv>/bin/python` for it, like conda (was `project: …/envs/<env>`). A
  `tools.yaml` with `project: …/envs/<env>` no longer finds its environment: run
  `hitool install <env>` again and paste the printed entries. `project:` itself still works.
  The sources and weights under `$HITOOL_HOME` stay where they were and are reused; only the
  uv environment is built again (an old `envs/<env>/.venv` can be deleted). Building an
  environment still needs a source checkout until hitool is on PyPI; without one `install`
  says so.
- **`gateway.output_dir` defaults to `$HITOOL_HOME/outputs`** (was `outputs` next to
  `tools.yaml`), so running an example no longer writes into `examples/`.
- **Modules moved (breaking for direct imports).** Each family is a folder:
  `hitool.families.<model>.family_<name>` (for example `hitool.families.sam3.family_sam3_points`).
  The internal channel between the gateway and the workers is `hitool.worker`
  (`hitool.worker.server`, was `hitool.serving.worker`; `hitool.worker.client`, was
  `hitool.gateway.client`; `hitool.worker.protocol`, was `hitool.protocol`), and the gateway
  is the module `hitool.gateway` (was `hitool.gateway.server`). `family:` names in
  `tools.yaml`, the CLI, `hitool.families.base`, `hitool.spec` and `hitool.result` are
  unchanged.
- **Documentation reorganised.** The README is shorter: configuration and model
  environments moved to `docs/getting_started.md`, the design and the repository tree to
  `docs/architecture.md`, adding a tool to `docs/add_a_tool.md`, and running the pieces by
  hand to `docs/mcp.md`. The README has a "Unified interface" table and a gallery tile
  linking to every tool.
- CI: Python 3.9 runs on ubuntu-24.04 and installs the `dev` extra without `mcp` (mcp 2.x
  needs 3.10; the gateway tests skip on 3.9).

### Known limitations

- `hitool setup` is covered by tests and by `--check` runs on one machine; a full install
  through it, its interactive prompt and a machine with gcc 13 or newer have not been run
  yet. `hitool install` does the same installs and has been run for every environment.
- `hitool install` and `setup` still need a source checkout to build an environment, until
  hitool is on PyPI.
- AnyGrasp's license is issued per machine by its authors and is a manual step; its
  environment builds with conda only.
- The CUDA torch wheels in the environments are Linux x86_64 only.

## [0.0.2] - 2026-12-09

Automatic installation of the model environments.

### Added

- **`hitool install / fetch / status`.** `hitool install <env|tool>...` (or `--all`)
  clones the upstream sources at pinned commits, downloads the weights at pinned
  revisions, builds the environment and runs its build steps, then prints a `tools:`
  block for `tools.yaml` with `project:` (uv) or `python:` (conda), `device` and `args`
  filled in. `--env uv` (default) runs `uv sync --frozen` into `envs/<env>/.venv`;
  `--env conda` builds a prefix from `envs/<env>/environment.yml` and installs hiTool into
  it. `--no-weights` skips the downloads, `--config tools.yaml` resolves tool names through
  their `family:` and makes `project:` relative to that file. `hitool fetch` only downloads
  the sources and weights; `hitool status` shows what is in place per environment, with
  each weight's license. Every step is skipped when already done. Runs from a source
  checkout (`pip install -e`) and needs uv or conda, and git.
- **The `install` extra** (`pip install -e '.[install]'`): `huggingface_hub`, plus `tomli`
  on Python < 3.11.
- **Environment manifests in `envs/<env>/`** for `detect`, `sam3` (`segment`,
  `segment_points`), `moge` (`estimate_depth`), `molmopoint` (`point_image`),
  `contact_graspnet` and `graspgenx` (`detect_grasps` backends) and `anyplace`
  (`predict_placement`): a `hitool-env.toml` (sources, weights, build steps, tool `args`),
  a locked uv project and a conda `environment.yml`. All seven install with uv and with
  conda.
- **`anygrasp` (AnyGrasp backend of `detect_grasps`), conda only.** `install` builds the
  env and compiles MinkowskiEngine, pointnet2 and graspnetAPI against the CUDA 12.1 toolkit
  it puts into the env. The AnyGrasp license and checkpoint are a manual step on each
  machine (apply to the authors with the machine's feature ID); `install` exits with code 3
  and prints the steps until they are in place. A manifest can now limit its environment
  kinds (`envs = ["conda"]`); `--env uv` for such an environment fails before anything is
  downloaded.
- **`sdk_dir` arg of the `anygrasp` family.** The directory with `gsnet.so` and its
  `license/`; with it the worker no longer has to start from that directory.
- **`HITOOL_HOME`.** Sources, weights and conda prefixes go under `$HITOOL_HOME`
  (default `~/.cache/hitool`); `--home DIR` overrides it.
- **Licenses and gated weights.** `install` prints the license and notice of every source
  and weight before downloading it. Gated weights (`facebook/sam3`) need access on Hugging
  Face and `hf auth login` or `HF_TOKEN`. With `HF_ENDPOINT` set to a mirror, public
  weights come from the mirror without your token and their LFS files are checked against
  huggingface.co's sha256; gated weights come only from huggingface.co.
- **Exit codes.** `install`: 0 ready, 1 a step failed (the message names the step and the
  command), 3 the automatic steps are done but a manual step is not. `status`: 0 when
  everything named is ready, 1 otherwise.

### Known limitations

- AnyGrasp needs a license issued per machine by its authors; `hitool install anygrasp`
  cannot obtain it and exits with code 3 until it and the checkpoint are in place. Its
  environment builds with conda only.
- `hitool install` needs a source checkout: the `envs/` directory is not part of the
  installed package.
- The CUDA torch wheels in the environments are Linux x86_64 only.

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

[0.0.4]: https://github.com/humanoidintelligence/hiTool/releases/tag/v0.0.4
[0.0.3]: https://github.com/humanoidintelligence/hiTool/releases/tag/v0.0.3
[0.0.2]: https://github.com/humanoidintelligence/hiTool/releases/tag/v0.0.2
[0.0.1]: https://github.com/humanoidintelligence/hiTool/releases/tag/v0.0.1
