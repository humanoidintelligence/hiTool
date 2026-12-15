# 👋 hiTool：面向机器人 Agent 的统一 MCP 工具层

<div align="center">

**作者：**[人形智能小组](https://humanoidintelligence.github.io)

[OpenMOSS](https://openmoss.ai) / [上海创智学院](https://www.sii.edu.cn/) / [复旦大学](https://www.fudan.edu.cn/)

[English](./README.md) | **简体中文** · **文档：** [快速上手](docs/getting_started.zh-CN.md) · [工具](docs/tools.zh-CN.md) · [架构](docs/architecture.zh-CN.md) · [API 参考](docs/api.zh-CN.md) · [MCP](docs/mcp.zh-CN.md) · [更新日志](CHANGELOG.zh-CN.md) · [PyPI](https://pypi.org/project/hitool/) · [贡献指南](CONTRIBUTING.md)

**配套项目：** [hiRobot](https://github.com/humanoidintelligence/hiRobot) · [hiWBC](https://github.com/humanoidintelligence/hiWBC) · [hiVLA](https://github.com/humanoidintelligence/hiVLA) · [hiAgent](https://github.com/humanoidintelligence/hiAgent)

<!-- tools-gallery:start -->

<table>
<tr><td align="center"><a href="docs/tools.zh-CN.md#back_project"><img src="assets/gallery/back_project.png" width="110" alt="back_project"></a><br><sub>back_project</sub></td><td align="center"><a href="docs/tools.zh-CN.md#project_points"><img src="assets/gallery/project_points.png" width="110" alt="project_points"></a><br><sub>project_points</sub></td><td align="center"><a href="docs/tools.zh-CN.md#measure_mask"><img src="assets/gallery/measure_mask.png" width="110" alt="measure_mask"></a><br><sub>measure_mask</sub></td><td align="center"><a href="docs/tools.zh-CN.md#segment"><img src="assets/gallery/segment.png" width="110" alt="segment"></a><br><sub>segment</sub></td><td align="center"><a href="docs/tools.zh-CN.md#segment_points"><img src="assets/gallery/segment_points.png" width="110" alt="segment_points"></a><br><sub>segment_points</sub></td><td align="center"><a href="docs/tools.zh-CN.md#detect"><img src="assets/gallery/detect.png" width="110" alt="detect"></a><br><sub>detect</sub></td></tr>
<tr><td align="center"><a href="docs/tools.zh-CN.md#estimate_depth"><img src="assets/gallery/estimate_depth.png" width="110" alt="estimate_depth"></a><br><sub>estimate_depth</sub></td><td align="center"><a href="docs/tools.zh-CN.md#point_image"><img src="assets/gallery/point_image.png" width="110" alt="point_image"></a><br><sub>point_image</sub></td><td align="center"><a href="docs/tools.zh-CN.md#detect_grasps"><img src="assets/gallery/detect_grasps.png" width="110" alt="detect_grasps"></a><br><sub>detect_grasps</sub></td><td align="center"><a href="docs/tools.zh-CN.md#predict_placement"><img src="assets/gallery/predict_placement.png" width="110" alt="predict_placement"></a><br><sub>predict_placement</sub></td><td align="center"><a href="docs/tools.zh-CN.md#plan_path"><img src="assets/gallery/plan_path.png" width="110" alt="plan_path"></a><br><sub>plan_path</sub></td><td align="center"><a href="docs/tools.zh-CN.md#frontiers"><img src="assets/gallery/frontiers.png" width="110" alt="frontiers"></a><br><sub>frontiers</sub></td><td align="center"><a href="docs/tools.zh-CN.md"><img src="assets/gallery/more.png" width="110" alt="查看全部 →"></a><br><sub>查看全部 →</sub></td></tr>
</table>

<!-- tools-gallery:end -->

</div>

<!-- toc -->

<details>
<summary><b>目录</b></summary>

- [简介](#简介)
- [架构](#架构)
- [统一接口](#统一接口)
- [支持的工具](#支持的工具)
- [仓库结构](#仓库结构)
- [快速开始](#快速开始)
- [下一步](#下一步)
- [联系](#联系)
- [引用](#引用)
- [许可](#许可)

</details>

<!-- /toc -->

## 简介

hiTool 把机器人用的感知和规划模型（分割、检测、深度、抓取和放置候选、栅格路径规划）放到同一个
接口后面：面向 agent 的 MCP 工具，用一个 YAML 文件配置。几何工具（像素和 3D 点互换、测量
mask 里的物体）用纯 numpy 把两者接起来。hiTool 只读，从不移动机器人。

- **一个接口，多种模型**：每个工具都是标准的 MCP 工具，输入输出 schema 由它的 spec 生成；
  同一工具的几个后端输出 schema 相同。
- **一条命令启动全部工具**：`hitool up --config tools.yaml` 把每个工具在各自的环境里拉起来，
  放到同一个 MCP server 后面；`--tool NAME` 只把一个工具单独作为 server。
- **原生 Agent 友好**：每个工具都是只读查询，Claude Code 这样的 agent 调用时无需确认提示。
  大数组作为 MCP 资源返回。
- **与机器人解耦**：hiTool 既不 import hiAgent 也不 import hiRobot。调用方传入图像、深度和
  内参，再把返回的位姿或路点交给 hiRobot 执行。
- **层次化设计**：一个工具就是一个 `family` 文件；每个模型在自己的 worker 和环境里运行，环境由
  `hitool install` 搭建；gateway 只路由调用，从不 import 模型。每个工具的输入、输出、错误和
  每份权重的 license 见[工具](docs/tools.zh-CN.md)。

> [!NOTE]
> **状态 — 早期。** 框架已端到端跑通。CPU 工具用基础安装即可运行；每个 GPU 工具需要自己的
> 环境（AnyGrasp 另需作者按机器签发的 license）。接口尚不稳定。

## 架构

![hiTool 架构图。MCP 客户端（hiAgent、Claude Code 或任何 MCP 客户端）通过 MCP（stdio 或 streamable HTTP）连接 gateway，即唯一的 MCP server：它不含模型依赖，路由调用，格式化结果，把大数组存成文件，并把每个工具标为只读；它随 hitool[gateway]（mcp、uvicorn）安装。gateway 通过内部 HTTP 和 msgpack 数组（不用 pickle）访问各 worker 的 /health、/metadata、/run。hitool up --profile P 把 profile P 的工具作为一个 server（不给 --profile 时用 default）；hitool up --tool NAME 只把该工具作为以它命名的 server，两者可并存。profile 是 tools.yaml 里一组有名字的工具，例如 default: [echo, plan_path, frontiers, …] 和 grasping: [segment, detect_grasps]。每个 worker 在自己的环境里跑一个模型：一个 families/<model>/family_<name>.py 文件，带 load() 和 run(**inputs)，重依赖在 load() 里 import。感知包括 segment（SAM3，文本提示到 mask、分数和框）、segment_points（SAM3，像素点或框到 mask）、detect（Grounding DINO，文本标签到框）、estimate_depth（MoGe-2，一张 RGB 图到米制深度和 K）、point_image（MolmoPoint-8B，文本到像素点），以及测试用的无 GPU 替身 echo；物体位姿估计标为以后，CLIP 图像向量标为未定。规划包括 detect_grasps（6 自由度抓取候选；三个后端，输出 schema 相同：AnyGrasp、Contact-GraspNet、GraspGenX）、predict_placement（AnyPlace 放置位姿）、plan_path 和 frontiers（栅格上的 A*，CPU numpy），以及标为以后的 cuRobo 式轨迹；失败返回带类型的结果，从不抛出。几何（像素和 3D 互转；CPU 上的 numpy，不加载模型，共用一个模块 geometry.py）包括 back_project（像素加深度，或像素与平面求交，到 3D 点）、project_points（3D 点到像素）和 measure_mask（mask 加深度到点云、质心、轴对齐框和有向框）。相机约定为 OpenCV 光学坐标系（x 向右、y 向下、z 向前），输入 K、可选的畸变模型（brown_conrady / plumb_bob、inverse_brown_conrady 或 kannala_brandt）和调用方给的可选 camera_pose [x, y, z, qx, qy, qz, qw]；不给 camera_pose 时结果在相机坐标系。多视角三角化和 visual hull 标为以后。每个工具一份 spec，给出名字、类别和输入输出 schema，并生成 MCP 工具列表；tools.yaml 声明环境、device auto、gpu_memory_mb 和 profile。工具之间的文件经 agent 按路径传递；hitool up 选一个 profile，按空闲显存分配 GPU，每个工具起一个 worker，等 /health 通过，再启动 gateway。右侧在 hiTool 之外：经 hiRobot、hiWBC 层和 IK（mink_ik）执行；调用方执行规划结果，hiTool 从不移动机器人。图中文字为英文。](assets/architecture.png)

agent 只连 gateway，gateway 把每个调用路由给拥有该工具的 worker；执行在 hiTool 之外。设计和
图的源文件见[架构](docs/architecture.zh-CN.md)。

## 统一接口

所有工具的调用方式相同：传入具名参数，返回一个结构化结果；输入输出 schema 由工具的 spec 生成。

| | 约定 |
|---|---|
| 调用 | 对 gateway 的 MCP server 发 `tools/call`（`hitool up`，stdio 或 `/mcp` 上的 streamable HTTP）；`hitool up --tool NAME` 把单个工具作为独立 MCP。每个工具都标为只读。 |
| 图像和数组 | 图像传文件路径、base64 或 `data:` URI。数组（深度、mask）传 `.npy` 路径、base64 的 `.npy` 或较小的内联列表。 |
| 相机 | OpenCV 光学坐标系（`x` 向右、`y` 向下、`z` 向前）。`K` 是 3x3 矩阵或 hiRobot 的内参对象 `{width, height, fx, fy, cx, cy, model?, coeffs?}`；`distortion` 可选。深度单位是米，沿 `z` 轴；0 或 NaN 表示无读数。 |
| 坐标系 | `camera_pose` `[x, y, z, qx, qy, qz, qw]` 是拍图时相机在 `frame`（默认 `base`）里的位姿。不给时 3D 结果在相机坐标系。 |
| 结果 | `{ok, code, message, data, frames}`，失败时也一样：工具不抛异常。`frames` 写明每个输出所在的坐标系；大数组和图片作为 MCP 资源返回。 |
| 错误 | `code` 是 `OK` 或一个 `ErrorCode`：`INVALID_INPUT`、`FRAME_MISMATCH`、`BACKEND_UNAVAILABLE`、`TIMEOUT`、`INTERNAL`，规划另有 `START_OCCUPIED`、`GOAL_OCCUPIED`、`START_OUTSIDE_MAP`、`GOAL_OUTSIDE_MAP`、`NO_VALID_PATH`（`BUSY` 为保留值）。 |

详见 [MCP](docs/mcp.zh-CN.md)、[ToolResult 和 ErrorCode](docs/api.zh-CN.md#toolresult-和-errorcode)、
[相机约定](docs/tools.zh-CN.md#几何geometry)。

## 支持的工具

| 类别 | 工具（模型） | 安装 |
|---|---|---|
| 几何 | `back_project`、`project_points`、`measure_mask`（numpy） | 基础安装 |
| 感知 | `segment`、`segment_points`（SAM3）、`detect`（Grounding DINO）、`estimate_depth`（MoGe-2）、`point_image`（MolmoPoint-8B）、`echo`（测试替身） | `hitool install sam3`、`detect`、`moge`、`molmopoint` |
| 规划 | `detect_grasps`（AnyGrasp、Contact-GraspNet 或 GraspGenX）、`predict_placement`（AnyPlace）、`plan_path`、`frontiers`（栅格上的 A*，numpy） | `hitool install anygrasp`、`contact_graspnet`、`graspgenx`、`anyplace`；栅格工具只需基础安装 |

每个模型工具都用真实权重跑过上方照片墙里的结果；`detect_grasps` 的三个后端输出 schema 相同
（分数不能互相比较），考虑碰撞的轨迹规划已有设计、还没实现。详见[工具](docs/tools.zh-CN.md)。

## 仓库结构

<details>
<summary><b>展开目录树</b></summary>

```
hiTool/
├── src/hitool/
│   ├── cli.py               # `hitool list`、`up`、`serve`、`mcp`、`setup`、`install`、`fetch`、`status`
│   ├── setup.py             # `hitool setup`：检查本机，再安装工具需要的东西
│   ├── install.py           # 按 families/<env>/env/ 安装模型环境、源码和权重
│   ├── launch.py            # Launcher：选 profile、分配 GPU、起 worker、再起 gateway
│   ├── config.py            # 加载并校验 tools.yaml
│   ├── spec.py              # 每个工具的 spec：schema、坐标系、MCP 工具列表 + outputSchema
│   ├── result.py            # 带类型的结果：ok、错误码、数据、文件路径
│   ├── grid.py / images.py  # map_server 栅格；图像和叠加图辅助
│   ├── geometry.py          # 相机模型、位姿、深度反投影（numpy）
│   ├── families/            # 一个家族一个文件夹：family_<name>.py（模型家族另有 env/）
│   │   ├── base.py          # Family 基类和注册表
│   │   ├── _grasp.py        # 抓取和放置家族共用的函数
│   │   ├── echo/            # 测试用的无 GPU 替身
│   │   ├── plan_path/       # 占用栅格上的 A*（CPU，numpy）
│   │   ├── frontiers/       # 栅格上的探索点（CPU，numpy）
│   │   ├── back_project/    # back_project：像素到 3D 点（CPU，numpy）
│   │   ├── project_points/  # project_points：3D 点到像素（CPU，numpy）
│   │   ├── measure_mask/    # measure_mask：掩码 + 深度到点云和包围盒（CPU）
│   │   ├── sam3/            # segment + segment_points：按文本或点分割（SAM3）
│   │   ├── detect/          # detect：开放词汇 2D 检测（Grounding DINO）
│   │   ├── moge/            # estimate_depth：单目度量深度（MoGe-2）
│   │   ├── molmopoint/      # point_image：按文本给出像素点（MolmoPoint-8B）
│   │   ├── anyplace/        # predict_placement：6 自由度放置候选（AnyPlace）
│   │   ├── graspgenx/       # detect_grasps：跨本体抓取候选（GraspGenX）
│   │   ├── contact_graspnet/  # detect_grasps：6 自由度抓取候选（Contact-GraspNet）
│   │   └── anygrasp/        # detect_grasps：6 自由度抓取候选（AnyGrasp）
│   │       ├── family_anygrasp.py
│   │       └── env/         # 安装清单、uv 项目和锁文件、conda environment.yml
│   ├── gateway.py           # MCP server：路由、结果格式化、文件引用
│   └── worker/              # gateway 和 worker 之间的内部 HTTP 通道
│       ├── server.py        # worker 端点：/health、/metadata、/run
│       ├── client.py        # gateway 调 worker 用的客户端
│       └── protocol.py      # 线格式（msgpack 数组，不用 pickle）
├── examples/
│   ├── tools.yaml           # 可直接复制的配置：工具、profile、gateway
│   ├── cpu.yaml             # 只有 CPU 工具，不需要 GPU
│   └── call_tool.py         # 调用运行中 gateway 的 MCP 客户端
├── assets/                  # README 图片；architecture.svg 是架构图源文件
├── docs/                    # 快速上手、工具、架构、API、MCP、添加工具（英文和中文）
└── tests/                   # pytest 套件；模型后端用假实现，无需 GPU、权重或网络
```

</details>

## 快速开始

**安装。** 基础安装即可跑 CPU 工具。`hitool setup` 先检查 GPU、CUDA、uv、conda、git 和磁盘，
再搭建 GPU 工具的环境、下载权重，并打印一段 `tools:` 供贴进配置；安装前先询问（`--yes` 不问），
`--check` 只报告哪些已就绪、缺什么（见[快速上手](docs/getting_started.zh-CN.md)）：

```bash
pip install 'hitool[gateway]'         # CPU 工具和 gateway（mcp、uvicorn）

# GPU 工具：0.0.4 的 `hitool setup` 要用源码仓库搭环境
git clone https://github.com/humanoidintelligence/hiTool.git && cd hiTool
pip install -e '.[gateway,install]'   # install：供 `hitool setup` 用
hitool setup segment --check          # 可选：去掉 --check 即安装
```

下面的例子用仓库里的 [examples/tools.yaml](examples/tools.yaml)；只用 `pip install` 装的话，把它下载下来或自己写一个。

**启动 gateway。** `hitool up` 启动 [examples/tools.yaml](examples/tools.yaml) 的 `default`
profile（即 CPU 工具）：

```bash
hitool list --config examples/tools.yaml      # 工具、profile、family
hitool up --config examples/tools.yaml        # 先 worker，再 gateway（stdio）

# 让 Claude Code 以 stdio 启动它：
claude mcp add hitool -- hitool up --config /abs/path/to/examples/tools.yaml

# 或用 HTTP 跑并连到该 URL（--host / --port 覆盖配置里的值）：
hitool up --config examples/tools.yaml --transport http --port 8765
claude mcp add --transport http hitool http://127.0.0.1:8765/mcp
```

## 下一步

| 想做什么 | 看哪篇 |
|---|---|
| 看接口：`tools.yaml`、命令行、`ToolSpec` 和 `ToolResult` | [API 参考](docs/api.zh-CN.md) |
| 写配置，安装 GPU 工具 | [快速上手](docs/getting_started.zh-CN.md) |
| 看每个工具的输入和输出 | [工具](docs/tools.zh-CN.md) |
| 接入 AI agent，或把单个工具作为独立 MCP | [MCP](docs/mcp.zh-CN.md) |
| 添加一个工具或后端 | [添加一个工具](docs/add_a_tool.zh-CN.md)、[贡献指南](CONTRIBUTING.md) |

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
