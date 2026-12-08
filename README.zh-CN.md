# hiTool: A Unified MCP Tool Layer for Robot Agents

<div align="center">

<img src="assets/hi_logo.jpg" width="100" alt="Hi logo">

**Author:** [The Humanoid Intelligence Team](https://humanoidintelligence.github.io)

[OpenMOSS Group](https://openmoss.ai) / [Shanghai Innovation Institute](https://www.sii.edu.cn/) / [Fudan University](https://www.fudan.edu.cn/en/)

[English](./README.md) | **简体中文** · **文档：** [API 参考](docs/api.zh-CN.md) · [工具](docs/tools.zh-CN.md) · [MCP](docs/mcp.zh-CN.md) · [更新日志](CHANGELOG.zh-CN.md) · [贡献指南](CONTRIBUTING.md)

**配套项目：** [hiRobot](https://github.com/humanoidintelligence/hiRobot) · [hiWBC](https://github.com/humanoidintelligence/hiWBC) · [hiVLA](https://github.com/humanoidintelligence/hiVLA) · [hiAgent](https://github.com/humanoidintelligence/hiAgent)

<!-- tools-gallery:start -->

<table>
<tr><td align="center"><a href="docs/tools.zh-CN.md#back_project"><img src="assets/gallery/back_project.png" width="110" alt="back_project"></a><br><sub>back_project</sub></td><td align="center"><a href="docs/tools.zh-CN.md#project_points"><img src="assets/gallery/project_points.png" width="110" alt="project_points"></a><br><sub>project_points</sub></td><td align="center"><a href="docs/tools.zh-CN.md#measure_mask"><img src="assets/gallery/measure_mask.png" width="110" alt="measure_mask"></a><br><sub>measure_mask</sub></td><td align="center"><a href="docs/tools.zh-CN.md#segment"><img src="assets/gallery/segment.png" width="110" alt="segment"></a><br><sub>segment</sub></td><td align="center"><a href="docs/tools.zh-CN.md#segment_points"><img src="assets/gallery/segment_points.png" width="110" alt="segment_points"></a><br><sub>segment_points</sub></td><td align="center"><a href="docs/tools.zh-CN.md#detect"><img src="assets/gallery/detect.png" width="110" alt="detect"></a><br><sub>detect</sub></td></tr>
<tr><td align="center"><a href="docs/tools.zh-CN.md#estimate_depth"><img src="assets/gallery/estimate_depth.png" width="110" alt="estimate_depth"></a><br><sub>estimate_depth</sub></td><td align="center"><a href="docs/tools.zh-CN.md#point_image"><img src="assets/gallery/point_image.png" width="110" alt="point_image"></a><br><sub>point_image</sub></td><td align="center"><a href="docs/tools.zh-CN.md#detect_grasps"><img src="assets/gallery/detect_grasps.png" width="110" alt="detect_grasps"></a><br><sub>detect_grasps</sub></td><td align="center"><a href="docs/tools.zh-CN.md#predict_placement"><img src="assets/gallery/predict_placement.png" width="110" alt="predict_placement"></a><br><sub>predict_placement</sub></td><td align="center"><a href="docs/tools.zh-CN.md#plan_path"><img src="assets/gallery/plan_path.png" width="110" alt="plan_path"></a><br><sub>plan_path</sub></td><td align="center"><a href="docs/tools.zh-CN.md#frontiers"><img src="assets/gallery/frontiers.png" width="110" alt="frontiers"></a><br><sub>frontiers</sub></td></tr>
</table>

<!-- tools-gallery:end -->

</div>

<details>
<summary><b>目录</b></summary>

- [简介](#简介)
- [架构](#架构)
- [仓库结构](#仓库结构)
- [支持的工具](#支持的工具)
- [快速开始](#快速开始)
  - [配置](#配置)
  - [安装模型环境](#安装模型环境)
  - [启动 gateway](#启动-gateway)
  - [把单个工具作为独立 MCP](#把单个工具作为独立-mcp)
  - [手动分别启动各部件](#手动分别启动各部件)
- [添加一个工具](#添加一个工具)
  - [开发](#开发)
- [联系](#联系)
- [引用](#引用)
- [许可](#许可)

</details>

## 简介

hiTool 把机器人用的感知和规划模型（SAM3 分割、Grounding DINO 检测、MoGe-2 深度、
AnyGrasp / Contact-GraspNet / GraspGenX 抓取候选、AnyPlace 放置、栅格路径规划）放到同一个
接口后面：面向 agent 的 MCP 工具，用一个 YAML 文件配置。它遵循经典的感知、规划、执行三分法，
覆盖前两类。几何工具（像素和 3D 点互换、测量 mask 里的物体）用纯 numpy 把两者接起来。
hiTool 只读，从不移动机器人。

这套设计带来的好处：

- **各种工具统一在一起，一键启动。** `hitool up --config tools.yaml` 把每个工具在各自的环境里
  拉起来，放到同一个 MCP server 后面。agent（hiAgent、Claude Code 或任何 MCP 客户端）
  连上这个 server 就能用所有工具，不用关心每个模型怎么装、怎么接。
- **单个工具或全部工具，都可以作为一个 MCP server。** `hitool up` 把某个 profile 的全部工具
  作为一个 server；`hitool up --tool NAME` 只把该工具作为一个以它命名的 server。两者可以并存，
  所以每个工具都能放在合适的地方：重模型放在 GPU 机器上，CPU 工具放在 agent 旁边。
- **遵守 MCP 工具的规范，工具之间不传数据。** 每个工具都是只读查询，返回结果，从不调用别的工具。
  数据都经过 agent：`segment` 存下 mask 并作为 MCP 资源返回（一个 `resource_link`，用
  `resources/read` 读取，另附本机路径），agent 再把 mask 以路径或 base64 `.npy` 传给 `detect_grasps`。
  把几个工具串成流程是 agent 的事，写成 agent 那边的 skill。

hiTool 既不 import hiAgent 也不 import hiRobot。调用方把输入作为工具参数传入：图像、深度
（米，已配准到彩色图，无读数处为 0）和 3x3 内参 `K`；路径规划则传占据栅格。执行在 hiTool
之外：规划工具返回抓取和放置位姿候选或路点，由调用方经 hiRobot 及其控制层去执行。

> [!NOTE]
> **状态 — 早期。** 框架已端到端跑通：YAML 配置、每个工具一个 worker 进程、MCP gateway
> 和 `hitool up`。CPU 工具（`plan_path`、`frontiers`、几何工具和 `echo` 替身）当下即可运行；
> 每个 GPU 工具在自己的环境里运行，环境由 `hitool install` 搭建（AnyGrasp 另需作者按机器签发的
> license）。接口尚不稳定。

## 架构

![hiTool 架构图。MCP 客户端（hiAgent、Claude Code 或任何 MCP 客户端）通过 MCP（stdio 或 streamable HTTP）连接 gateway，即唯一的 MCP server：它不含模型依赖，路由调用，格式化结果，把大数组存成文件，并把每个工具标为只读；它随 hitool[gateway]（mcp、uvicorn）安装。gateway 通过内部 HTTP 和 msgpack 数组（不用 pickle）访问各 worker 的 /health、/metadata、/run。hitool up --profile P 把 profile P 的工具作为一个 server（不给 --profile 时用 default）；hitool up --tool NAME 只把该工具作为以它命名的 server，两者可并存。profile 是 tools.yaml 里一组有名字的工具，例如 default: [echo, plan_path, frontiers, …] 和 grasping: [segment, detect_grasps]。每个 worker 在自己的环境里跑一个模型：一个 family 文件，带 load() 和 run(**inputs)，重依赖在 load() 里 import。感知包括 segment（SAM3，文本提示到 mask、分数和框）、segment_points（SAM3，像素点或框到 mask）、detect（Grounding DINO，文本标签到框）、estimate_depth（MoGe-2，一张 RGB 图到米制深度和 K）、point_image（MolmoPoint-8B，文本到像素点），以及测试用的无 GPU 替身 echo；物体位姿估计标为以后，CLIP 图像向量标为未定。规划包括 detect_grasps（6 自由度抓取候选；三个后端，输出 schema 相同：AnyGrasp、Contact-GraspNet、GraspGenX）、predict_placement（AnyPlace 放置位姿）、plan_path 和 frontiers（栅格上的 A*，CPU numpy），以及标为以后的 cuRobo 式轨迹；失败返回带类型的结果，从不抛出。几何（像素和 3D 互转；CPU 上的 numpy，不加载模型，共用一个模块 geometry.py）包括 back_project（像素加深度，或像素与平面求交，到 3D 点）、project_points（3D 点到像素）和 measure_mask（mask 加深度到点云、质心、轴对齐框和有向框）。相机约定为 OpenCV 光学坐标系（x 向右、y 向下、z 向前），输入 K、可选的畸变模型（brown_conrady / plumb_bob、inverse_brown_conrady 或 kannala_brandt）和调用方给的可选 camera_pose [x, y, z, qx, qy, qz, qw]；不给 camera_pose 时结果在相机坐标系。多视角三角化和 visual hull 标为以后。每个工具一份 spec，给出名字、类别和输入输出 schema，并生成 MCP 工具列表；tools.yaml 声明环境、device auto、gpu_memory_mb 和 profile。工具之间的文件经 agent 按路径传递；hitool up 选一个 profile，按空闲显存分配 GPU，每个工具起一个 worker，等 /health 通过，再启动 gateway。右侧在 hiTool 之外：经 hiRobot、hiWBC 层和 IK（mink_ik）执行；调用方执行规划结果，hiTool 从不移动机器人。图中文字为英文。](assets/architecture.png)

agent 只连 gateway，gateway 把每个调用路由给拥有该工具的 worker。每个 worker 在自己的环境里
跑一个工具，工具代码（模型工具即推理代码）放在 `family` 里。工具分感知、规划和几何三类（几何是纯 numpy，不加载模型）；
执行在 hiTool 之外。图的源文件是
[assets/architecture.svg](assets/architecture.svg)，设计变化时用 headless Chrome 重新渲染。

## 仓库结构

<details>
<summary><b>展开目录树</b></summary>

```
hiTool/
├── src/hitool/
│   ├── cli.py               # `hitool list`、`up`、`serve`、`mcp`、`install`、`fetch`、`status`
│   ├── install.py           # 按 envs/<env>/ 安装模型环境、源码和权重
│   ├── launch.py            # Launcher：选 profile、分配 GPU、起 worker、再起 gateway
│   ├── config.py            # 加载并校验 tools.yaml
│   ├── spec.py              # 每个工具的 spec：schema、坐标系、MCP 工具列表 + outputSchema
│   ├── result.py            # 带类型的结果：ok、错误码、数据、文件路径
│   ├── protocol.py          # worker 内部线格式（msgpack 数组，不用 pickle）
│   ├── grid.py / images.py  # map_server 栅格；图像和叠加图辅助
│   ├── geometry.py          # 相机模型、位姿、深度反投影（numpy）
│   ├── families/            # 一个工具一个文件：load() / run(**inputs) -> dict
│   │   ├── base.py          # Family 基类和注册表
│   │   ├── echo.py          # 测试用的无 GPU 替身
│   │   ├── plan_path.py     # 占据栅格上的 A*（CPU，numpy）
│   │   ├── frontiers.py     # 栅格上的探索点（CPU，numpy）
│   │   ├── back_project.py  # back_project：像素到 3D 点（CPU，numpy）
│   │   ├── project_points.py  # project_points：3D 点到像素（CPU，numpy）
│   │   ├── measure_mask.py  # measure_mask：mask + 深度到点云和框（CPU）
│   │   ├── sam3.py          # segment：开放词表分割（SAM3）
│   │   ├── sam3_points.py   # segment_points：按像素点分割（SAM3）
│   │   ├── detect.py        # detect：开放词表 2D 检测（Grounding DINO）
│   │   ├── moge.py          # estimate_depth：单目米制深度（MoGe-2）
│   │   ├── molmopoint.py    # point_image：按文本给像素点（MolmoPoint-8B）
│   │   ├── anyplace.py      # predict_placement：6 自由度放置候选（AnyPlace）
│   │   ├── graspgenx.py     # detect_grasps：跨夹爪的抓取候选（GraspGenX）
│   │   ├── contact_graspnet.py  # detect_grasps：6 自由度抓取候选（Contact-GraspNet）
│   │   └── anygrasp.py      # detect_grasps：6 自由度抓取候选（AnyGrasp）
│   ├── serving/             # worker：内部 HTTP 端点
│   └── gateway/             # MCP server：路由、结果格式化、文件引用
├── examples/
│   ├── tools.yaml           # 可直接复制的配置：工具、profile、gateway
│   └── outputs/             # 存下的数组和 worker 日志（内容被 gitignore）
├── envs/<env>/              # 每个环境的清单、uv 项目和 conda environment.yml
├── assets/                  # README 图片；architecture.svg 是架构图源文件
├── docs/                    # API 参考、工具、MCP（英文和中文）
└── tests/                   # pytest 套件；模型后端用假实现，无需 GPU、权重或网络
```

</details>

## 支持的工具

按类别列出的工具（详见[工具](docs/tools.zh-CN.md)）：

| 工具 | 类别 | 模型 | 返回什么 |
|---|---|---|---|
| `back_project` | 几何 | CPU，numpy | 由深度或平面把像素换成 3D 点 |
| `project_points` | 几何 | CPU，numpy | 把 3D 点换成像素 |
| `measure_mask` | 几何 | CPU，numpy | 被 mask 物体的点云、中心和 3D 框 |
| `segment` | 感知 | SAM3 | 按文本提示给出实例 mask、分数和框 |
| `segment_points` | 感知 | SAM3 | 按物体上的像素点或框住它的框给出该物体的 mask |
| `detect` | 感知 | Grounding DINO | 按名字给出物体的 2D 框 |
| `estimate_depth` | 感知 | MoGe-2 | 从一张 RGB 图估计单目米制深度 |
| `point_image` | 感知 | MolmoPoint-8B | 文本所指物体上的像素点 |
| `detect_grasps` | 规划 | AnyGrasp、Contact-GraspNet 或 GraspGenX | 相机坐标系下的 6 自由度抓取候选 |
| `predict_placement` | 规划 | AnyPlace | 把一个物体放到另一个物体上的 6 自由度放置位姿 |
| `plan_path` | 规划 | A*（CPU，numpy） | map_server 占据栅格上的路点 |
| `frontiers` | 规划 | CPU，numpy | 同类栅格上的探索点 |
| `echo` | 感知 | 无（CPU） | 原样返回输入；测试用的替身 |

`detect_grasps` 有三个后端，输出 schema 相同；配置里用 `family:`（`anygrasp`、
`contact_graspnet` 或 `graspgenx`）选一个。不同后端的分数不能互相比较。考虑碰撞的轨迹规划
（cuRobo 式）已有设计，还没实现。

## 快速开始

```bash
git clone https://github.com/humanoidintelligence/hiTool.git && cd hiTool
pip install -e '.[gateway]'      # gateway 这个 extra：mcp、uvicorn

hitool list --config examples/tools.yaml     # 工具、profile、family
```

### 配置

一个 `tools.yaml` 列出全部工具、各自怎么跑、profile 和 gateway。下面摘自
[examples/tools.yaml](examples/tools.yaml)：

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

### 安装模型环境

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
各工具的细节和手动搭建方法见[工具](docs/tools.zh-CN.md#安装)。

### 启动 gateway

```bash
hitool up --config examples/tools.yaml        # 先 worker，再 gateway（stdio）

# 让 Claude Code 以 stdio 启动它：
claude mcp add hitool -- hitool up --config /abs/path/to/examples/tools.yaml

# 或用 HTTP 跑并连到该 URL（--host / --port 覆盖配置里的值）：
hitool up --config examples/tools.yaml --transport http --port 8765
claude mcp add --transport http hitool http://127.0.0.1:8765/mcp
```

### 把单个工具作为独立 MCP

`hitool up --tool NAME` 只起该 worker，放在一个以工具命名的 MCP server 后面。一个 profile 作为
一个 MCP，与各工具各自一个 MCP，可以并存。

```bash
hitool up --config examples/tools.yaml --tool plan_path --transport http --port 8766
claude mcp add --transport http plan_path http://127.0.0.1:8766/mcp
```

### 手动分别启动各部件

`hitool serve` 只跑一个 worker，`hitool mcp` 只跑 gateway，适合 worker 已经起好的情况。
`hitool mcp --worker NAME=URL` 让 gateway 指向指定的 worker，`--name` 设置 MCP server 名字
（`up --tool` 会替你做这件事）。

## 添加一个工具

一个工具就是 [`src/hitool/families/`](src/hitool/families/) 下的一个文件：一个 `Family`
子类，带 `spec`（名字、类别、输入输出 schema）、`load()` 和 `run(**inputs)`，按名字注册。
重依赖放进 `load()`，这样 `hitool` 无需它们也能 import，缺环境时报错清晰。把该工具加进
`tools.yaml`，写上它的环境（`python:` 或 `project:`）和资源（`device`、`gpu_memory_mb`），
并列进某个 profile。gateway 无需改动：MCP 工具列表、它的 schema 和只读注解都来自 spec。

给已有工具加一个后端，就是再写一个 family，工具名和输出都相同，就像 `anygrasp`、
`contact_graspnet` 和 `graspgenx` 之于 `detect_grasps`；配置里用 `family:` 选一个。新工具还要在
[支持的工具](#支持的工具)的表格和[工具](docs/tools.zh-CN.md)里各加一行，完整清单见[贡献指南](CONTRIBUTING.md)。

### 开发

```bash
pip install -e '.[dev]'
pytest
ruff check src tests
```

测试用 `echo` 工具、CPU 规划和几何工具以及 GPU 模型的假后端，所以无需 GPU、权重或网络。

## 联系

- [Peng Li](https://artpli.github.io): pengli.ds [at] gmail.com
- [Xipeng Qiu](https://xpqiu.github.io): xpqiu [at] fudan.edu.cn

## 引用

如果 hiTool 对你的研究有帮助，请引用：

```bibtex
@misc{hitool,
  title  = {hiTool: A Unified MCP Tool Layer for Robot Agents},
  author = {Li, Peng and Zhang, Yifei and Qiu, Xipeng},
  year   = {2026},
  url    = {https://github.com/humanoidintelligence/hiTool}
}
```

## 许可

[Apache License 2.0](LICENSE)。完整条款见 [LICENSE](LICENSE)。
