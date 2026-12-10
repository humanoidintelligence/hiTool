# Getting started

**English** | [简体中文](./getting_started.zh-CN.md)

What comes after the README's [Quick start](../README.md#quick-start): the config file and the model environments of the GPU tools.

## Configuration

One `tools.yaml` lists every tool, how each one runs, the profiles and the gateway. An
excerpt of [examples/tools.yaml](../examples/tools.yaml):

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

## Install model environments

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
with code 3 and prints those instructions. Details and the manual setup of every tool are in [Tools](tools.md#install).
