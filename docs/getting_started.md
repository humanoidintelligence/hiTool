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
  # output_dir: saved arrays and worker logs (default $HITOOL_HOME/outputs)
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
`hitool install` builds one from the manifest that ships in the package,
`hitool/families/<env>/env/`. In 0.0.4 it runs only from a source checkout installed with
`pip install -e`, because the environment takes hiTool itself from it (`pip install hitool`
runs the CPU tools and the gateway). It needs [uv](https://docs.astral.sh/uv/) (the
default) or conda, and git.

The quickest way is `hitool setup`, one command for a profile of your `tools.yaml`:

```bash
pip install -e '.[gateway,install]'     # the install extra: huggingface_hub

hitool setup --config tools.yaml --profile grasping --check    # what is ready, what is missing
hitool setup --config tools.yaml --profile grasping --dry-run  # every step it would take
hitool setup --config tools.yaml --profile grasping            # install it (asks first)
```

`setup` first checks this computer: the NVIDIA GPUs and the CUDA version the driver
supports (each environment's torch wheels need at least their CUDA version), `uv`,
`conda` and `git`, the free disk under `$HITOOL_HOME`, a Hugging Face token for gated
weights, and system prerequisites such as AnyGrasp's gcc 12 or older. It then installs
each environment as `hitool install` would, picking uv or conda per environment
(`--env auto`, the default: an environment already in place, else uv if it is installed,
else conda). CPU tools such as `plan_path` are listed as built in. `setup` runs nothing
with sudo: a missing system package, a license to request or gated weights without a token
is printed with what to do, and that environment is skipped. Before installing, `setup`
lists the commands and asks; `--yes` skips the question, and without a terminal (a script,
an agent) it only checks unless `--yes` is given. Tool or environment names work too:
`hitool setup segment`.

Exit codes, the same for `setup`, `install`, `fetch` and `status`: 0 everything required
is ready; 1 something required is missing or a step failed, also when only a step a
person has to do is left; 2 a bad argument (an unknown tool, environment or profile, an
`--env` the environment does not support, a bad config). `--dry-run` exits 0 when one
install would make everything ready.

`--json` prints one JSON object for an agent, in the format the setup commands of the hi*
repositories share (`schema` 1):

```json
{"tool": "hitool setup", "schema": 1, "mode": "check", "ready": false,
 "targets": [{"target": "segment", "kind": "tool", "ready": false,
              "commands": [["hitool", "install", "sam3", "--env", "uv"]], "notes": [],
              "items": [{"kind": "weights", "name": "sam3", "required": true,
                         "status": "missing", "env": "sam3", "auto": true, "gated": true,
                         "how": "download huggingface.co/facebook/sam3@... into ..."},
                        {"kind": "env", "name": "uv", "required": true,
                         "status": "missing", "env": "sam3", "auto": true, "how": "uv sync ..."}]}],
 "host": {"gpus": [...], "cuda": "13.0", ...}, "next": ["hitool setup sam3"]}
```

- `mode`: `apply`, `check` or `dry_run`. An install that was declined, or that ran without
  a terminal and without `--yes`, reports `check`.
- `targets`: one per argument, `kind` `tool` or `env`; `--config` without names is one
  target of kind `profile` named for the profile; `--all` is one target of kind `all`.
  `commands` are what an apply runs for it, `notes` say why something was not done.
- Each item has `kind` (`system`, `source`, `weights`, `access`, `env`, `build`, `manual`,
  `builtin`), `name`, `required` and `status`. `status` is `ok`, `missing`, `installed` or
  `downloaded` (done by this run), `failed` (this run tried; `error` says why), `blocked`
  (not tried: `blocked_by` names the unmet `system` or `access` items), `external`
  (someone else's step; no hiTool item uses it) or `unknown` (could not be checked; the
  driver's CUDA without `nvidia-smi`). `auto` (always present) says whether `setup` does it itself; every item a
  person has to do (a system package, a license, access to gated weights) is `missing`
  with `auto: false` and `how` saying what to do. Items with `required: false` (a GPU, the driver's CUDA)
  never make a target not ready.
- `ready` is true when every required item is `ok`, `installed`, `downloaded`, `external`
  or `unknown`; with `--dry-run` an `auto` item that nothing blocks counts too.
- hiTool adds `host` (GPUs, driver, CUDA, programs, disk, HF token), `next`, `home`,
  `envs`, `tools`, and per item `env`, `license`, `notice`, `gated`, `note`. A bad argument
  prints the same object with `targets: []` and an `error`.

`hitool install`, `fetch` and `status` do the same per environment:

```bash
hitool install sam3                     # an environment, or a tool name such as segment
hitool install moge detect --env conda  # a conda environment instead of uv
hitool install --all --no-weights       # every environment, without the weights
hitool fetch sam3                       # only the upstream sources and weights
hitool status                           # what is installed for each environment
```

- A name is an environment or a tool. `detect_grasps` has several backends, so name the
  environment (`contact_graspnet` or `graspgenx`), or pass `--config tools.yaml` and the
  tool resolves through its `family:` in that config.
- Sources, weights and environments go under `$HITOOL_HOME` (default
  `~/.cache/hitool`); `--home DIR` overrides it. A uv environment is
  `$HITOOL_HOME/venvs/<env>`, a conda one `$HITOOL_HOME/conda/<env>`; nothing is written
  into the package.
  Running a command again skips what is already in place.
- At the end `install` prints a `tools:` block for `tools.yaml` with the environment
  interpreter in `python:` and the weight paths in `args:` filled in. Paste it into your
  config. A config for the machine can live at `$HITOOL_HOME/tools.yaml`, beside the
  environments; hiTool does not look for it, so pass `--config $HITOOL_HOME/tools.yaml`.
  `contact_graspnet`, `graspgenx` and `anygrasp` all print a `detect_grasps` entry, and a
  config holds one tool per name: keep one, or rename the others.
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
with code 1 and prints those instructions. Details and the manual setup of every tool are in [Tools](tools.md#install).
