# Tools

English | [简体中文](./tools.zh-CN.md)

The tools hiTool ships, by category. Each is a read-only query: it returns candidates,
never moves the robot, and never calls another tool. Inputs and outputs are listed as the
agent sees them; the schema is generated from each tool's spec (see
[API reference](api.md#toolspec)). Large arrays (masks) are saved to files and returned as
paths. For how to run these see the [README](../README.md#quick-start) and
[`examples/tools.yaml`](../examples/tools.yaml).

| Tool | Category | Runs on | In this release |
|---|---|---|---|
| [`segment`](#segment) | perception | GPU (SAM3) | `hitool install sam3` |
| [`segment_points`](#segment_points) | perception | GPU (SAM3) | `hitool install sam3` |
| [`detect`](#detect) | perception | GPU (Grounding DINO) | `hitool install detect` |
| [`detect_grasps`](#detect_grasps) | planning | GPU (AnyGrasp, Contact-GraspNet or GraspGenX) | `hitool install anygrasp` (plus its license), `contact_graspnet` or `graspgenx` |
| [`estimate_depth`](#estimate_depth) | perception | GPU (MoGe-2) | `hitool install moge` |
| [`point_image`](#point_image) | perception | GPU (MolmoPoint-8B) | `hitool install molmopoint` |
| [`predict_placement`](#predict_placement) | planning | GPU (AnyPlace) | `hitool install anyplace` |
| [`plan_path`](#plan_path) | planning | CPU (numpy) | ready |
| [`frontiers`](#frontiers) | planning | CPU (numpy) | ready |
| [`back_project`](#back_project) | geometry | CPU (numpy) | ready |
| [`project_points`](#project_points) | geometry | CPU (numpy) | ready |
| [`measure_mask`](#measure_mask) | geometry | CPU (numpy) | ready |
| [`echo`](#echo) | perception | CPU | ready (test stand-in) |

Designed but not in 0.0.4: collision-aware trajectory planning (cuRobo-style).

## Install

The GPU tools each run in their own environment. `hitool install <env>` builds it from the
manifest `hitool/families/<env>/env/hitool-env.toml` that ships in the package. In
0.0.4 this needs a source checkout (`pip install -e '.[install]'`), not `pip install hitool`,
because the environment takes hiTool itself from it:

1. clones the upstream sources the environment needs, at a pinned commit, into
   `$HITOOL_HOME/src/<name>/`;
2. downloads the weights, at a pinned revision, into `$HITOOL_HOME/weights/<name>/`
   (skipped with `--no-weights`; `hitool fetch` does steps 1 and 2 only);
3. builds the environment: `uv sync --frozen` of the env's uv project into
   `$HITOOL_HOME/venvs/<env>/` (default, `--env uv`), or a conda prefix
   `$HITOOL_HOME/conda/<env>/` from its `environment.yml` (`--env conda`) with hiTool
   installed into it;
4. runs the environment's build steps, if any;
5. prints a `tools:` block for `tools.yaml`, with the environment's `python:`, `device`
   and `args` filled in.

`$HITOOL_HOME` defaults to `~/.cache/hitool`; `--home DIR` overrides it for `install`,
`fetch` and `status`. Nothing is written into the package. Every step is skipped when it
is already done, so running `install` again is cheap. `hitool status [env...]` shows, per
environment, which environments, sources and weights are in place, with each weight's
license.

`install` prints the license, and a notice when there is one, before downloading each
source or weight. The notices are summarized under each tool's **Environment** below.

Exit codes, the same for `install`, `fetch`, `status` and `setup`: 0 ready; 1 a step
failed (the message names the step and the command) or something is still missing, also
when only a manual step (for example accepting a license) is left; 2 a bad argument (an
unknown tool or environment, an `--env` the environment does not support, a bad config).

A manifest may also declare two checks of this computer. `cuda = "12.8"` is the CUDA
version of the environment's torch wheels; `hitool setup` warns when the NVIDIA driver
supports an older one. `[[system]]` steps (`name`, `check`, `instructions`) are host
prerequisites, checked on the host before the environment is built: when one is unmet,
`install` stops at the start with exit 1 and prints its `instructions` (for example
`sudo apt install gcc-10 g++-10`); hiTool never installs them. Only `anygrasp` has one
for now: gcc 12 or older.

`hitool setup` runs all of this as one command: it picks the environments from tool
names, environment names or `--config tools.yaml --profile NAME`, checks this computer
(GPUs, the driver's CUDA, `uv` / `conda` / `git`, disk, the HF token, `[[system]]`), then
installs each one after asking (`--yes` does not ask; without a terminal it only
checks). `--check` only checks, `--dry-run` lists every step, `--json` prints the schema 1
report for an agent. See [Getting started](getting_started.md#install-model-environments).

Gated weights: request access on the Hugging Face page, then `hf auth login` or set
`HF_TOKEN`. With `HF_ENDPOINT` set to a mirror, public weights come from the mirror
without your token and their LFS files are checked against huggingface.co's sha256;
gated weights are downloaded only from huggingface.co, so unset `HF_ENDPOINT` for them.

`detect_grasps` has one environment per backend: name `anygrasp`, `contact_graspnet` or
`graspgenx`, or pass `--config tools.yaml` to resolve the tool through its `family:`.
`anygrasp` needs a license and checkpoint you obtain yourself for each machine, so
`install anygrasp` exits with code 1 until they are in place (see
[detect_grasps](#detect_grasps)).

## segment

Open-vocabulary instance segmentation with SAM3: segment every instance of a thing named
in text. Instances come back sorted by score.

**Inputs:** `image`; `prompt` (one short noun phrase, e.g. `"red mug"`); `score_threshold`
(default 0.5); `max_results` (default 20).

**Outputs:** `instances` (`[{score, box: [x0, y0, x1, y1]}]`, score descending); `count`;
`image_size` (`[width, height]`); `masks` (saved bool array `[count, height, width]`,
returned as a file path); `annotated` (an annotated PNG, also embedded as an image).

**Environment:** `hitool install sam3` (Python 3.12, torch 2.10 with CUDA 12.8, the
`sam3` package at a pinned commit; it pins `numpy<2`). It downloads `sam3.pt` (about
3.45 GB) and sets `args.checkpoint` to it. The weights are gated: request access on
[facebook/sam3](https://huggingface.co/facebook/sam3) and log in (`hf auth login` or
`HF_TOKEN`) first; they are not downloaded through an `HF_ENDPOINT` mirror. License: Meta's
SAM License, for the code and the weights. It allows use, modification and redistribution;
a redistribution must carry a copy of the license, publications must acknowledge SAM3, use
must follow trade controls, and military or warfare use, nuclear applications, espionage
and guns or illegal weapons are excluded.

By hand: install the `sam3` package in its own interpreter and point `python:` at it.
Without `args.checkpoint` the weights download from the Hugging Face hub on first start
(the same gated access).

## segment_points

Point- and box-prompt segmentation with SAM3: segment one object from pixel points on it,
a box around it, or both (the
`points` branch of segmentation; [`segment`](#segment) is the text branch). With
`multimask_output` SAM3 returns three candidate masks for the object at different extents
(for example a part, the whole object, the object with its surroundings), sorted by score.
The score is SAM3's predicted mask quality, not a probability, and the top candidate is
not always the whole object: on a cracker box, one point on a printed cracker scored the
cracker 0.95 and the whole box 0.11. Add points (positive on other parts, negative just
outside) to pin the extent down.

**Inputs:** `image`; `points` (`[[x, y], ...]`, 1 to 64, pixels of the input image, origin
top-left; a point outside the image is an error); `labels` (one per point: 1 on the
object, 0 not on it; at least one 1; required with `points`); `box` (`[x0, y0, x1, y1]`
in pixels, inside the image, for example a `detect` box); `multimask_output` (default
true: three candidates; false: one, often better with several points). Give `points`,
`box`, or both.

**Outputs:** `instances` (`[{score, box: [x0, y0, x1, y1], area}]`, score descending; the
box is the mask's half-open pixel bounds, area in pixels); `count`; `image_size`; `masks`
(saved bool array `[count, height, width]`, returned as a file path); `annotated` (the top
mask, every candidate's box and the points, as a PNG).

**Environment:** the same environment and weights as `segment`: `hitool install sam3`
prints entries for both tools. By hand, point `python:` at the same interpreter and set
the same `args.checkpoint` if you use one. The model is built with SAM3's interactive
(SAM 1 task) head, whose weights are in the same `sam3.pt`.

## detect

Open-vocabulary 2D detection with Grounding DINO: find objects named in text, as boxes.

**Inputs:** `image`; `labels` (non-empty list of names, e.g. `["red cup", "bowl"]`);
`box_threshold` (default 0.35); `text_threshold` (default 0.25); `max_results`
(default 10).

**Outputs:** `detections` (`[{label, score, box: [x0, y0, x1, y1]}]`, score descending);
`count`; `image_size`; `annotated` (an annotated PNG).

**Environment:** `hitool install detect` (Python 3.11 with conda, 3.10 to 3.12 with uv;
torch 2.7.1, `transformers` 4.53.2). It downloads `IDEA-Research/grounding-dino-tiny` (about 0.7 GB) and sets
`args.model_id` to it. License: Apache-2.0.

By hand: any interpreter with torch and `transformers`, set as `python:`. Without a local
`args.model_id` the weights download from the Hugging Face hub on first start.

## detect_grasps

6-DoF grasp pose candidates from a depth image with AnyGrasp (the `anygrasp` backend of the
`detect_grasps` facade; the others are [Contact-GraspNet](#contact-graspnet-backend) and
[GraspGenX](#graspgenx-backend)).
Back-projects the depth to a camera-frame point cloud, optionally steers to one object via
a segmentation mask or a workspace box, and returns grasp candidates sorted by score. This
is grasp *planning*: it returns poses and executes nothing.

**Inputs:** `depth` (metres, `HxW`); `K` (3x3 intrinsics or an intrinsics object);
`image` (optional RGB the same size, for colour); `mask` (optional segmentation mask, a
`.npy` path the same `HxW`) with `object_id` to steer to one object; `workspace`
(`[xmin, xmax, ymin, ymax, zmin, zmax]` in metres, in the output frame: camera, or `frame`
with `camera_pose`); `collision_detection` (default true); `max_results` (default 20);
`distortion`, `camera_pose`, `frame` as in the [geometry tools](#geometry).

**Outputs:** `grasps` (`[{score, translation: [x, y, z], rotation: [3x3], width, height,
depth}]`, score descending); `count`; `grasp_array` (saved float32 array `[count, 16]` =
`[score, tx, ty, tz, r00..r22, width, height, depth]`, returned as a file path). Finding no
grasp is not an error: `count` is 0.

**Frames and distortion (all three backends):** the depth is back-projected with the same
code as [`back_project`](#back_project), so a `distortion` (or `model`/`coeffs` in a `K`
object) is undone before the model sees the cloud. Without `camera_pose`, `grasps` and
`grasp_array` are in the camera frame (OpenCV optical frame) and the result's `frames` say
`camera`. With `camera_pose` (the camera's pose in `frame` when the depth was taken,
`target <- camera`), each grasp is moved to `frame`: `t' = R_pose t + t_pose` and
`R' = R_pose R`, so the approach and closing axes turn with it; `width`, `height` and
`depth` stay as they are, and `frames` say `grasps: base` (or the `frame` given). The model
itself still runs on the camera-frame cloud, so the grasps are the same, only expressed in
another frame.

**Environment:** `hitool install anygrasp --env conda` (conda only: the CUDA extensions
are compiled against the CUDA 12.1 toolkit and openblas that conda puts into the
environment, which uv cannot provide). It clones the
[AnyGrasp SDK](https://github.com/graspnet/anygrasp_sdk), the authors' MinkowskiEngine fork
and graspnetAPI at pinned commits, builds a Python 3.10 env with torch 2.4.1 cu121,
compiles MinkowskiEngine, pointnet2 and graspnetAPI, and copies the SDK's `gsnet` library
for that Python to `$HITOOL_HOME/weights/anygrasp/gsnet.so`. Compiling needs an NVIDIA GPU
driver and a gcc/g++ of version 12 or older on the system (for example `gcc-10`); the build
step says what is missing. It takes a while (MinkowskiEngine alone is tens of minutes).

The AnyGrasp library runs only with a license that the AnyGrasp authors issue for one
machine, and the detection checkpoint comes with it. Getting them is a manual step that
`install` cannot do for you; until both are in place `install anygrasp` exits with code 1
and prints these steps, and `hitool status anygrasp` lists them as not done:

1. print the machine's feature ID with the command `install` shows
   (`<env python> <env dir>/gsnet_tool.py feature-id $HITOOL_HOME/weights/anygrasp`, where
   `<env dir>` is `hitool/families/anygrasp/env/` in the installed package);
2. apply with it through the authors' [form](https://forms.gle/XVV3Eip8njTYJEBo6); they
   reply by email, usually within 5 working days;
3. unzip the license into `$HITOOL_HOME/weights/anygrasp/license/` (`licenseCfg.json` and
   the `.lic`, `.public_key` and `.signature` files) and put `checkpoint_detection.tar` in
   `$HITOOL_HOME/weights/anygrasp/`;
4. run `hitool install anygrasp --env conda` again: it checks the license with the SDK's
   own check and exits 0.

The license is tied to the machine and is yours: do not copy it to other machines or
redistribute it or the checkpoint. The printed `args` are `checkpoint` and `sdk_dir`
(`$HITOOL_HOME/weights/anygrasp`): gsnet reads its license from `license/` beside the
`gsnet.so` in `sdk_dir`, so the worker can start from any directory. Without `sdk_dir`,
`gsnet` is imported from `sys.path` as before (in practice, the worker's working directory
must hold `gsnet.so` and `license/`).

### Contact-GraspNet backend

Family `contact_graspnet`, same tool name and the same `grasps` / `count` / `grasp_array`
outputs, so the agent sees one contract. It predicts grasps for a Franka Panda gripper
(maximum opening 0.08 m) with the PyTorch port of Contact-GraspNet. Poses are converted from
the model's Panda base frame to the frame AnyGrasp uses: `translation` is the grasp centre
between the fingers, rotation column x is the approach direction and y the closing
direction. `height` and `depth` are the fixed Panda finger thickness (0.021 m) and centre
to fingertip (0.0088 m); `width` is the predicted opening.

**Inputs:** `depth`, `K`, `mask` + `object_id`, `workspace`, `max_results`, `distortion`,
`camera_pose`, `frame` as above (no `image` or `collision_detection`). With a mask, grasps are predicted in a box around the
object and kept only if their contact point lies on it; this is the intended use. Without
a mask the model sees the whole scene, and its scores are low and flat (many ties).

**Environment:** `hitool install contact_graspnet` (Python 3.10, torch 2.4.1 with CUDA
12.1). It clones `contact_graspnet_pytorch` at a pinned commit and sets `args.root` to
the checkout. The trained checkpoint (27 MB) is part of the checkout, in
`checkpoints/contact_graspnet`, used unless `args.checkpoint_dir` is set; there is no
separate weight download. Pure PyTorch, no compiled extension. Needs a GPU (about 2.4 GB).
License: the NVIDIA Source Code License for Contact-GraspNet (`License.pdf` in the
checkout), for the code and the checkpoint: non-commercial use only, meaning research or
evaluation, and a redistribution must include the full license and keep its notices.

By hand: an interpreter with torch and the `contact_graspnet_pytorch` checkout; point
`python:` at it and `args.root` at the checkout.

### GraspGenX backend

Family `graspgenx`, same tool name and the same `grasps` / `count` / `grasp_array` outputs.
GraspGenX (NVlabs) uses one diffusion generator and one discriminator for 26 grippers
(Franka Panda, Robotiq 2F-85/140, Fetch, Schunk WSG 50 and several multi-finger hands; the full list is
in the tool description). The model is conditioned on the gripper's swept volume.
`args.gripper` picks the gripper for a tool entry (default `franka_panda`). The planner is
GraspMoE: diffusion samples plus box-face candidates, all scored by the discriminator.
Grasps that collide with the visible non-object points are dropped. Poses use the AnyGrasp
frame: `translation` is the centre of the gripper's swept volume, rotation x is the approach
direction and y the closing direction. `width`, `height` and `depth` are the gripper's fixed
sweep-volume opening, finger thickness and half length.

**Inputs:** `depth`, `K`, `mask` + `object_id`, `workspace`, `collision_detection`,
`max_results`, `distortion`, `camera_pose` and `frame` as above, plus `up`: the world-up
direction in the camera frame (also with `camera_pose`). The default
is `args.up`, which defaults to `[0, -1, 0]` (an upright camera); use `[0, 0, -1]` for a
camera looking straight down. Give a mask: GraspGenX grasps one object, so without a mask
every point in range counts as that object and there is no scene for the collision check.
Objects with fewer than 100 valid points return `count: 0`.

**Environment:** `hitool install graspgenx` (Python 3.11, torch 2.4.1 with CUDA 12.1). It
clones GraspGenX at a pinned commit, downloads the checkpoints (about 1.6 GB, HF
`adithyamurali/GraspGenXModel`, `release/`) and the gripper descriptions (only each
gripper's `config.json` and `coll_mesh.obj` from the `adithyamurali/gripper_descriptions`
dataset), and sets `args.root`, `args.checkpoint_dir`, `args.gripper_dir` and
`args.gripper: franka_panda`. Pure PyTorch, no compiled extension, nothing downloaded at
start. Needs a GPU (about 1.8 GB peak). License: the code is Apache-2.0; the checkpoints
are under the NVIDIA Open Model License (read it before commercial or redistributed use);
the gripper descriptions are MIT, and each gripper's assets carry their own terms, listed
in `LICENSE_ASSETS`.

By hand: an interpreter with torch and the GraspGenX checkout (not pip-installed).
`args.root` points at the checkout, `args.checkpoint_dir` at the directory holding `gen/`
and `dis/`, and `args.gripper_dir` at the gripper descriptions.

## estimate_depth

Monocular metric depth from one RGB image with MoGe-2. Give the camera intrinsics when you
have them: MoGe-2 uses them as a horizontal field of view (from `fx`; the principal point is
taken as the image centre), and the scale is better with them. Without them the field of
view is estimated and the estimated `K` is returned. The result is a learned estimate, not a
sensor measurement: on a close-range tabletop scene (median 0.45 m) it came out about 2.4x
too far while the shape was right (4% error after one scale factor); on a room-scale desk
sequence (about 1 m) the scale was within about 5-10%. Prefer real depth when the robot has
it.

**Inputs:** `image` (or `rgb` as `{format: "png", base64: "..."}`, as OpenETA sends it);
`K` (optional 3x3 intrinsics) or `intrinsics` (optional `{fx, fy, cx, cy}`), not both;
`resolution_level` (0-9, default 9, higher is finer and slower); `camera_model` (only
`pinhole`); `camera_id`, `calibration_profile_id`, `bundle_id` (optional, echoed back in
`metadata`).

**Outputs:** `depth` (saved float32 array `[height, width]`, metres along the camera z axis,
0 where there is no depth, returned as a file path); `valid_mask` (saved bool array, same
size); `confidence` (saved float32 per-pixel confidence, higher is better, only from a
backend that gives one, which MoGe-2 does not); `K` and `intrinsics` (the intrinsics used,
given or estimated) with `K_source`
(`given` / `estimated`); `image_size`; `depth_units` (`metres`); `valid_depth_ratio`;
`depth_stats` (`{min, median, max}` metres); `confidence_semantics` (`none` for MoGe-2,
which gives no per-pixel confidence); `metadata`; `preview` (the colour-mapped depth with
its range, as a PNG). Frame: camera (origin at the camera, x right, y down, z forward).

**Environment:** `hitool install moge` (Python 3.10, torch 2.5.1 with CUDA 12.4, the `moge` package at a
pinned commit, without its MoGe-3 extras). It downloads `model.pt` (about 1.3 GB,
`Ruicheng/moge-2-vitl-normal`) and sets `args.model_id` to it. License: MIT (code and
weights). About 3.3 GB of GPU memory at 1280x720, about 0.2 s per image on an RTX 4090.

By hand: an interpreter with torch and the `moge` package; point `python:` at it. Without
a local `args.model_id` the weights download from the Hugging Face hub on first start.

## point_image

Point at a thing named in text with MolmoPoint-8B: pixel points on each match, optionally
guided by a reference image of the object (for example a crop from an earlier frame). Use it
to get the points for [`segment_points`](#segment_points), or when a point is enough and a box
or mask is not needed. The model gives no scores and returns points in its own order. Naming
the object works better than describing where it is: on a tabletop scene "every object on the
table" put one point on each of the 9 objects, but "the object closest to the camera" landed
on the background.

**Inputs:** `image`; `prompt` (what to point at, e.g. `"the red mug"`; a prompt that starts
with an instruction such as "Point to" or "Find" is passed through unchanged, otherwise it is
wrapped as `Point to <prompt>.`); `reference_image` (optional, an image of the object to look
for); `max_results` (default 20).

**Outputs:** `points` (`[[x, y], ...]`, pixels of the input image, origin top-left); `count`
(0 when nothing matches, which is not an error); `image_size`; `annotated` (the image with the
points drawn, as a PNG).

**Environment:** `hitool install molmopoint` (Python 3.11, torch 2.10 with CUDA 12.8, `transformers`
4.57.1; the model's code needs torch >= 2.6). It downloads `allenai/MolmoPoint-8B` (about
35 GB; the model code ships with the weights and loads with `trust_remote_code`) and sets
`args.model_id` to it. About 19 GB of GPU memory in bfloat16, so it needs a 24 GB card
mostly to itself; 1 to 2.5 s per call on an RTX 4090. License: Apache-2.0 (code and
weights, per the model card). The card also says the model is meant for research and
educational use under Ai2's Responsible Use Guidelines, and was trained on third-party
datasets restricted to academic, non-commercial research; check those terms before
commercial use.

By hand: an interpreter with torch >= 2.6 and `transformers==4.57.1`; point `python:` at it
and `args.model_id` at a local copy of the weights.

## predict_placement

Candidate 6-DoF poses for putting an object down, with AnyPlace: given the object's points
and the points of the place to put it (a shelf, a cup to stack on, a rack), it predicts
rigid transforms that move the object from where it is now to a resting pose there. Give a
grasp from [`detect_grasps`](#detect_grasps) to also get the gripper pose at each placement.
The candidates are not ranked (the model has no success score); check them against the scene
before acting.

**Inputs:** either `object_points` and `region_points` (`(N, 3)` metres, as `.npy` paths
or lists; at least 1024 points each, at most 200k and 500k), or `depth` (metres) with `K`
and `object_mask` / `region_mask` (bool masks, or label images with `object_id` /
`region_id`), not both; `grasp` (optional `{translation, rotation}`, for example a
`detect_grasps` grasp from a call with the same `camera_pose`); `num_candidates` (default 5,
1 to 32); `image` (optional, needs `K`; for the annotated output); `distortion`,
`camera_pose`, `frame` as in the [geometry tools](#geometry). The clouds, `grasp` and the
outputs are in the camera frame, or in `frame` when `camera_pose` is given.

**Outputs:** `candidates` (`[{transform, rotation, translation, place_grasp}]`: `transform`
is the 4x4 that maps the object's current points to the placed pose; `place_grasp` is
present only when `grasp` was given and is the gripper pose at that placement); `count`;
`object_points` and `region_points` (points used after filtering); `transforms` (saved
float64 array `[count, 4, 4]`, returned as a file path); `annotated` (when `image` is given:
each placed object projected onto the image in its own colour).

**Frames and distortion:** the depth is back-projected with the same code as
[`back_project`](#back_project), so a distortion is undone, and the annotated image is
drawn with the same distortion. The model works in the camera frame. With `camera_pose`
(`P`, camera in `frame`), the clouds and `grasp` are given in `frame` and moved to the
camera for the model; each `transform` `T` is a motion, so it comes back as `P T P^-1`
(it moves points given in `frame`), and `place_grasp` as `P` times the camera-frame
placed grasp. The result's `frames` say which frame was used.

**Environment:** `hitool install anyplace` (Python 3.9, torch 1.13.1 with CUDA 11.7,
torch-scatter and torch-cluster from PyG). It clones [ac-rad/anyplace](https://github.com/ac-rad/anyplace)
at a pinned commit and puts the checkout on `sys.path`, downloads the checkpoint zip (371 MB)
from the `yuchiallanzhao/anyplace` HF dataset and unpacks it, and sets `args.source_dir` and
`args.checkpoint` (the multitask `model.pth`). airobot is installed without its own
requirements (ROS, gym, pybullet), because AnyPlace only uses its log helpers, and a stub stands
in for `knn_cuda`, whose wheel is no longer downloadable and which the placement models never
call.

By hand: its own interpreter with upstream's stack (Python 3.9, torch 1.13.1 cu117,
torch-scatter, torch-cluster, airobot) and the `anyplace` package from
[ac-rad/anyplace](https://github.com/ac-rad/anyplace); set `args.source_dir` to its `anyplace/`
package directory and `args.checkpoint` to the multitask `model.pth` from the
`yuchiallanzhao/anyplace` HF dataset. About 0.4 GB of GPU memory, about 1.4 s per call on an
RTX 4090. License: the code is MIT. The checkpoint's dataset states no license, so its terms
are unclear; ask the authors before redistributing it or using it commercially.

## plan_path

Plan a collision-free path on a 2D occupancy grid (ROS map_server `.yaml` + `.pgm`) with
8-connected A*. Obstacles are inflated by `robot_radius`. Returns map-frame waypoints from
start to goal.

**Inputs:** `grid_ref` (path of the grid `.yaml`); `start` / `goal` (`[x, y]` in the map
frame, metres); `robot_radius` (metres); `unknown_is_free` (default false: unknown cells
are obstacles); `timeout_s` (default 5).

**Outputs:** `path` (`[[x, y], ...]`, start to goal); `planning_time`; the grid's `map_id`,
`map_version`, `map_epoch` (echoed when present); `start_in_inflation` and `escape_end`
(when the start sat within the inflation margin, the leading waypoints that walk out of
it).

**Error codes:** `START_OCCUPIED`, `GOAL_OCCUPIED`, `START_OUTSIDE_MAP`,
`GOAL_OUTSIDE_MAP`, `NO_VALID_PATH`, `TIMEOUT`, `INVALID_INPUT` (see
[ErrorCode](api.md#toolresult-and-errorcode)).

**Environment:** CPU, numpy only. No `python:` needed.

## frontiers

Find exploration frontiers on the same kind of grid: the boundary between known-free and
unknown space, grouped into clusters. Each frontier has a standable point (free after
inflation) and, given `from_pos`, one reachable by `plan_path`.

**Inputs:** `grid_ref`; `robot_radius` (metres); `from_pos` (optional `[x, y]`; enables
reachability checks and sorting by distance); `min_cluster_m` (default 0.25, a boundary
length); `max_results` (default 20); `timeout_s` (default 5).

**Outputs:** `frontiers` (`[{point, size, size_m, centroid, distance}]`); `count`;
`skipped_unreachable`; `skipped_small`; `planning_time`; the grid's `map_id`,
`map_version`, `map_epoch`; `start_in_inflation`.

**Environment:** CPU, numpy only.

## Geometry

Three single-frame, stateless tools that convert between pixels and 3D points. They need
no model: CPU and numpy only, no `python:` needed. Each worker runs one of them.

**Camera conventions (all three, and [`detect_grasps`](#detect_grasps) and
[`predict_placement`](#predict_placement)):**

- Camera frame: the OpenCV optical frame, `x` right, `y` down, `z` forward, metres.
- Pixels `[u, v]`: origin at the top-left corner, `u` right, `v` down, pixel centres at
  integer coordinates.
- `K`: `[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]` for the image's resolution. A transposed
  `K` is rejected.
- `distortion` (optional): `{model, coeffs}`. `none` takes no coefficients.
  `brown_conrady` and `plumb_bob` take OpenCV `[k1, k2, p1, p2, k3]`.
  `inverse_brown_conrady` takes RealSense's 5 coefficients, and the tools follow
  librealsense's project and deproject. `kannala_brandt` takes OpenCV fisheye
  `[k1, k2, k3, k4]`. All-zero coefficients act as `none`.
- `camera_pose` (optional): `[x, y, z, qx, qy, qz, qw]` (quaternion scalar last), the pose
  of the camera in `frame` (`target <- camera`) at the moment the image was taken. With
  it, 3D inputs and outputs are in `frame` (default `base`). Without it, they are in the
  camera frame. The result's `frames` name the frame used. hiTool does not look up poses:
  the caller passes the pose that matches the image. A stale pose on a moving head or
  wrist camera gives a wrong answer without any error.
- Depth is metres along `z` (the OpenCV and RealSense convention), not the range along
  the ray. 0 or NaN means no reading.
- An invalid row (a pixel outside the image, no depth reading, a point behind the camera)
  is a NaN row in the result, not an error. The MCP result's JSON shows it as `null`, and
  a `valid` or `in_front` flag marks it.

### back_project

Pixels to 3D points, from a depth image or by intersecting a plane.

**Inputs:** `pixels` (`[[u, v], ...]`). Give exactly one of `depth` (`HxW` metres) or
`plane` (`[a, b, c, d]`, `a*x+b*y+c*z+d=0`, in `frame` when `camera_pose` is given,
else in the camera frame). Then `window` (depth mode, default 0: use the median of the
readings in a `(2w+1)^2` window, so a pixel on an edge or a hole still gets a value), `K`,
`distortion`, `camera_pose`, `frame`.

**Outputs:** `points` (`(N, 3)`, null rows for invalid pixels); `valid` (`(N,)`);
`depth_used` (`(N,)`, camera-frame `z`); `count_valid`. A result with no valid pixel is
still a success with `count_valid` 0, and the message says why.

Example: find where a pixel lands on a table, with the camera 1 m above the base origin
looking down.

```json
{"pixels": [[320, 240]], "plane": [0, 0, 1, 0], "K": [[600, 0, 320], [0, 600, 240], [0, 0, 1]],
 "camera_pose": [0, 0, 1, 1, 0, 0, 0], "frame": "base"}
```

returns `points: [[0, 0, 0]]`, `depth_used: [1.0]`, `frames: {points: base}`.

### project_points

3D points to pixels. Use it to answer "where would this point appear in the image?".

**Inputs:** `points` (`[[x, y, z], ...]`, in `frame` when `camera_pose` is given, else in
the camera frame); `image_size` (optional `[width, height]`); `K`, `distortion`,
`camera_pose`, `frame`.

**Outputs:** `pixels` (`(N, 2)`; null for points behind the camera); `in_front` (`z > 0`
in the camera frame); `in_image` (only with `image_size`: the point is in front and its
pixel lies in the image, from `-0.5` to `width-0.5`); `depth` (camera-frame `z`). The
tool does not test occlusion.

### measure_mask

An object's point cloud, centroid and 3D boxes from a segmentation mask and depth.

**Inputs:** `mask` (`HxW` `.npy`, the same size as `depth`, e.g. from `segment`);
`object_id` (optional: use the pixels equal to it, else every nonzero pixel); `depth`;
`K`, `distortion`, `camera_pose`, `frame`; `depth_min` (default 0.05) and `depth_max`
(default 10) in metres; `outlier_std` (default 2: drop points more than this many standard
deviations beyond the median distance to the centroid; 0 = keep all); `max_points`
(default 20000, the most points in the saved cloud, a fixed random subsample).

**Outputs:** `count` (points used); `centroid`; `aabb_min`, `aabb_max`; `obb_center`,
`obb_extents` (full side lengths, largest first) and `obb_rotation` (3x3, columns are the
box axes, right-handed), an oriented box from PCA; `points` (saved float32 `(M, 3)`
`.npy`, returned as a file path). With fewer than 3 points the box fields are null, no
file is saved and the message says "too few depth readings in the mask (n)". A mask
whose shape differs from the depth is `INVALID_INPUT`.

The boxes bound the surface the camera sees. Seen from above, an object's height is not
measured, and the third extent is close to 0.

## echo

A stand-in used by the tests. Returns the text unchanged and, if an array is given, its
shape and sum; a large array is saved to a `.npy` file and its path returned. Needs no GPU,
weights or network.

**Inputs:** `text`; `array` (optional float64 array).

**Outputs:** `text`; `shape`; `sum`; `array` (file path, when the array is larger than
`args.inline_max`, default 16).
