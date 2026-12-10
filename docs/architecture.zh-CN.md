# 架构

[English](./architecture.md) | **简体中文**

![hiTool 架构图。MCP 客户端（hiAgent、Claude Code 或任何 MCP 客户端）通过 MCP（stdio 或 streamable HTTP）连接 gateway，即唯一的 MCP server：它不含模型依赖，路由调用，格式化结果，把大数组存成文件，并把每个工具标为只读；它随 hitool[gateway]（mcp、uvicorn）安装。gateway 通过内部 HTTP 和 msgpack 数组（不用 pickle）访问各 worker 的 /health、/metadata、/run。hitool up --profile P 把 profile P 的工具作为一个 server（不给 --profile 时用 default）；hitool up --tool NAME 只把该工具作为以它命名的 server，两者可并存。profile 是 tools.yaml 里一组有名字的工具，例如 default: [echo, plan_path, frontiers, …] 和 grasping: [segment, detect_grasps]。每个 worker 在自己的环境里跑一个模型：一个 family 文件，带 load() 和 run(**inputs)，重依赖在 load() 里 import。感知包括 segment（SAM3，文本提示到 mask、分数和框）、segment_points（SAM3，像素点或框到 mask）、detect（Grounding DINO，文本标签到框）、estimate_depth（MoGe-2，一张 RGB 图到米制深度和 K）、point_image（MolmoPoint-8B，文本到像素点），以及测试用的无 GPU 替身 echo；物体位姿估计标为以后，CLIP 图像向量标为未定。规划包括 detect_grasps（6 自由度抓取候选；三个后端，输出 schema 相同：AnyGrasp、Contact-GraspNet、GraspGenX）、predict_placement（AnyPlace 放置位姿）、plan_path 和 frontiers（栅格上的 A*，CPU numpy），以及标为以后的 cuRobo 式轨迹；失败返回带类型的结果，从不抛出。几何（像素和 3D 互转；CPU 上的 numpy，不加载模型，共用一个模块 geometry.py）包括 back_project（像素加深度，或像素与平面求交，到 3D 点）、project_points（3D 点到像素）和 measure_mask（mask 加深度到点云、质心、轴对齐框和有向框）。相机约定为 OpenCV 光学坐标系（x 向右、y 向下、z 向前），输入 K、可选的畸变模型（brown_conrady / plumb_bob、inverse_brown_conrady 或 kannala_brandt）和调用方给的可选 camera_pose [x, y, z, qx, qy, qz, qw]；不给 camera_pose 时结果在相机坐标系。多视角三角化和 visual hull 标为以后。每个工具一份 spec，给出名字、类别和输入输出 schema，并生成 MCP 工具列表；tools.yaml 声明环境、device auto、gpu_memory_mb 和 profile。工具之间的文件经 agent 按路径传递；hitool up 选一个 profile，按空闲显存分配 GPU，每个工具起一个 worker，等 /health 通过，再启动 gateway。右侧在 hiTool 之外：经 hiRobot、hiWBC 层和 IK（mink_ik）执行；调用方执行规划结果，hiTool 从不移动机器人。图中文字为英文。](../assets/architecture.png)

agent 只连 gateway，gateway 把每个调用路由给拥有该工具的 worker。每个 worker 在自己的环境里
跑一个工具，工具代码（模型工具即推理代码）放在 `family` 里。工具分感知、规划和几何三类（几何是纯 numpy，不加载模型）；
执行在 hiTool 之外。图的源文件是
[assets/architecture.svg](../assets/architecture.svg)，设计变化时用 headless Chrome 重新渲染。

## 设计

hiTool 遵循经典的感知、规划、执行三分法，覆盖前两类。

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

## 仓库结构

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
├── docs/                    # 快速上手、工具、架构、API、MCP、添加工具（英文和中文）
└── tests/                   # pytest 套件；模型后端用假实现，无需 GPU、权重或网络
```
