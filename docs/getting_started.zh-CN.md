# 快速上手

[English](./getting_started.md) | **简体中文**

接在 README 的[快速开始](../README.zh-CN.md#快速开始)后面：配置文件和 GPU 工具的模型环境。

## 配置

一个 `tools.yaml` 列出全部工具、各自怎么跑、profile 和 gateway。下面摘自
[examples/tools.yaml](../examples/tools.yaml)：

```yaml
tools:
  - name: echo
    family: echo                 # 模型代码，在 hitool/families/ 下
    args: {inline_max: 16}       # 元素更多的数组会存成 .npy 文件

  # - name: segment                          # `hitool install sam3` 会打印这一条
  #   family: sam3
  #   python: /path/to/sam3-env/bin/python   # 它自己的解释器（sam3 固定 numpy<2）
  #   device: auto                           # 选一块放得下 gpu_memory_mb 的 GPU
  #   gpu_memory_mb: 7000
  #   max_concurrency: 1

  # - name: detect_grasps
  #   family: anygrasp                       # 或 contact_graspnet、graspgenx：输出相同
  #   python: /path/to/anygrasp-env/bin/python
  #   device: auto
  #   gpu_memory_mb: 6000
  #   args: {checkpoint: /path/to/checkpoint_detection.tar}

  - name: plan_path              # CPU，仅 numpy：在 map_server 的 .yaml + .pgm 上跑 A*
    family: plan_path
    device: cpu

  - name: frontiers              # CPU，仅 numpy：栅格上的探索点
    family: frontiers
    device: cpu

  - name: back_project           # CPU，仅 numpy：像素加深度（或平面）到 3D 点
    family: back_project         # project_points 和 measure_mask 写法相同
    device: cpu

profiles:                        # 一起启动的几组工具，各有名字
  default: [echo, plan_path, frontiers, back_project]
  # grasping: [segment, detect_grasps]   # hitool up --profile grasping

gateway:
  transport: stdio               # 或 http，服务于 http://<host>:<port>/mcp
  host: 127.0.0.1
  port: 8765
  output_dir: ./outputs          # 存下的数组和 worker 日志
```

每个工具在 `python:` 指定的解释器里、`project:` 指定的 uv 项目里（`uv run --frozen`），
或当前解释器里运行。几个工具可以共用一个环境。`hitool up` 选一个 profile，把 `device: auto`
的工具按空闲显存分到各 GPU，每个工具起一个 worker，等 `/health` 通过，再启动 gateway。

profile 是 `tools:` 里若干工具的一个命名列表，`hitool up` 把它们一起启动。配置里可以声明很多工具，
包括不是每次都要用的 GPU 模型，每个 profile 挑出一项任务要用的那些：`hitool up --profile grasping`
只启动 `segment` 和 `detect_grasps`，agent 也只看到这两个工具。不给 `--profile` 时，`hitool up`
启动名为 `default` 的 profile；没有 `default` 就启动全部工具。`--tool NAME` 则只启动一个工具，
不用 profile。

## 安装模型环境

每个 GPU 工具在自己的环境里运行，依赖和权重都固定版本。`hitool install` 按 `envs/<env>/` 里的
清单搭好一个环境，所以它要在用 `pip install -e` 装好的源码仓库里运行。它需要
[uv](https://docs.astral.sh/uv/)（默认）或 conda，以及 git。

```bash
pip install -e '.[gateway,install]'     # install 这个 extra：huggingface_hub

hitool install sam3                     # 一个环境，或一个工具名，如 segment
hitool install moge detect --env conda  # 改用 conda 环境而不是 uv
hitool install --all --no-weights       # 所有环境，不下载权重
hitool fetch sam3                       # 只下载上游源码和权重
hitool status                           # 每个环境装好了什么
```

- 名字可以是环境，也可以是工具。`detect_grasps` 有多个后端，所以要写环境名（`contact_graspnet`
  或 `graspgenx`），或者传 `--config tools.yaml`，让该工具按配置里的 `family:` 解析。
- 源码、权重和 conda 环境放在 `$HITOOL_HOME` 下（默认 `~/.cache/hitool`）；`--home DIR` 覆盖它。
  uv 环境是 `envs/<env>/.venv`。重跑命令时已就位的部分会跳过。
- `install` 最后打印一段给 `tools.yaml` 用的 `tools:`，环境（uv 是 `project:`，conda 是
  `python:`）和 `args:` 里的权重路径都已填好，贴进配置即可。给了 `--config` 时，`project:` 路径
  相对该文件。
- SAM3 的权重（`facebook/sam3`）是受限的。先在[模型页面](https://huggingface.co/facebook/sam3)
  申请访问，再登录（`hf auth login`）或设 `HF_TOKEN`，然后安装 `sam3`。用 `HF_ENDPOINT` 设的镜像
  只用于公开权重；受限权重只从 huggingface.co 下载，所以装 `sam3` 时要取消 `HF_ENDPOINT`。

| 环境 | 工具 | GPU | 权重 | License |
|---|---|---|---|---|
| `detect` | `detect` | 是 | 约 0.7 GB | Apache-2.0 |
| `sam3` | `segment`、`segment_points` | 是 | 约 3.45 GB，受限 | SAM License（Meta） |
| `moge` | `estimate_depth` | 是 | 约 1.3 GB | MIT |
| `molmopoint` | `point_image` | 是 | 约 35 GB | Apache-2.0；依据模型卡面向研究和教育用途 |
| `contact_graspnet` | `detect_grasps` | 是 | 27 MB，在源码 checkout 里 | NVIDIA Source Code License，非商业 |
| `graspgenx` | `detect_grasps` | 是 | 约 1.6 GB | NVIDIA Open Model License（权重） |
| `anyplace` | `predict_placement` | 是 | 371 MB 压缩包，安装时解压 | 代码 MIT；checkpoint 未写 license |
| `anygrasp` | `detect_grasps` | 是 | checkpoint 由 AnyGrasp 作者提供（手动） | 按机器签发的 AnyGrasp license；只支持 conda |

每个环境还要几 GB 磁盘装带 CUDA 的 torch。`install` 会打印所下载每样东西的 license 和说明，
使用前请先读。`anygrasp`（`detect_grasps` 的 AnyGrasp 后端）只能用 `--env conda` 装，它的
license 和 checkpoint 要在每台机器上手动办：用本机的 feature ID 向 AnyGrasp 作者申请，把收到的
文件放到 `install` 指定的位置。办好之前 `install anygrasp` 以退出码 3 结束，并打印这些步骤。
各工具的细节和手动搭建方法见[工具](tools.zh-CN.md#安装)。
