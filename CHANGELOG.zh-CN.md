# 更新日志

每个 hiTool 版本中用户看得到的变化，新的在上面。格式参照
[Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)。0.1.0 之前任何版本都可能有
不兼容的接口改动，这类改动列在"移除"或"变更"下，并标 **不兼容**。

## [0.0.4] - 2026-12-13

修复 0.0.3 快照缺文件的问题。

### 修复

- 0.0.3 的源码快照里缺了模型环境清单（`src/hitool/families/*/env/`，35 个文件），原因是
  `.gitignore` 里的 `env/` 规则把它们排除了。从 0.0.3 检出的代码里，`hitool install`、`fetch`、
  `status` 和 `setup` 都找不到环境。现在已补回，`.gitignore` 也不再匹配这些目录。其他没有变化，
  请用 0.0.4 代替 0.0.3。

## [0.0.3] - 2026-12-13

`hitool setup`、随包安装的模型环境，以及新的源码目录结构。

### 新增

- **`hitool setup`。** 一条命令装好部分工具要的东西：给工具名或环境名，或用
  `--config tools.yaml [--profile NAME]` 取某个 profile 里的 GPU 工具（CPU 工具列为内置）。它先检查
  本机（NVIDIA GPU、驱动支持的 CUDA 版本、`uv` / `conda` / `git`、`$HITOOL_HOME` 下的剩余磁盘、受限
  权重要的 Hugging Face token、系统依赖），再像 `hitool install` 一样逐个安装环境，每个环境自己选 uv
  或 conda（`--env auto`）。`--check` 只检查，不改动、不联网；`--dry-run` 列出每一步及其 license 和
  说明；`--json` 给 agent 打印一个 JSON 对象，用 hi* 各仓 setup 命令共用的 schema 1（`tool`、
  `schema`、`mode`、`ready`、`targets`，每项带 `kind`、`name`、`required`、`status`；见快速上手）。
  安装前会询问；`--yes` 不询问，没有终端时除非给了 `--yes` 只做检查。不会用 sudo 执行任何东西：
  缺系统包、要申请 license 或没有 token 的受限权重，都打印该怎么做，并跳过那个环境。退出码同
  `install`。
- **清单字段 `cuda` 和 `[[system]]`。** `cuda` 是环境里 torch 轮子的 CUDA 版本，`setup` 拿它和驱动
  比较；每个 GPU 环境都写了。`[[system]]` 是建环境之前检查的本机系统依赖；`anygrasp` 声明了 gcc 12
  或更老。
- **示例。** `examples/cpu.yaml`（只有 CPU 工具，不需要 GPU 或模型环境）、`examples/call_tool.py`
  （一个 MCP 客户端：列出运行中 gateway 的工具，调用 `echo` 和 `back_project`）和
  `examples/README.md`。CI 用 HTTP 起 CPU 示例，再对它跑 `call_tool.py`。
- **文档站。** `docs/` 用 Jekyll（Just the Docs）建站，由 `.github/workflows/docs.yml` 发布到
  GitHub Pages，中英文都有。

### 变更

- **`detect_grasps` 和 `predict_placement` 加了 `distortion`、`camera_pose`、`frame`**，和
  几何工具一样。深度改用 `hitool.geometry`（`back_project` 用的那套）反投影，所以 `distortion`
  或 `K` 对象里 `model`/`coeffs` 给的镜头畸变会被去掉；原来是忽略。不给畸变时点云逐位不变。给了
  `camera_pose` 时，抓取、放置候选、`place_grasp`、`workspace`、输入点云和 `grasp` 都在 `frame`
  （默认 `base`），结果的 `frames` 写明；不给时和原来一样都在相机系。
- 这几个工具的静态 `frames`（`ToolSpec.frames`）不再列 `grasps`、`grasp_array`、`candidates`
  等坐标系随 `camera_pose` 变的输出；请从结果的 `frames` 读，每次调用都会填。
- **`install`、`fetch`、`status` 的退出码（不兼容）。** 0 就绪，1 有必需项缺或某步失败，2 参数错
  （不认识的工具或环境、环境不支持的 `--env`、配置文件错）。退出码 3 取消了：只剩手动步骤（AnyGrasp
  的 license）时现在退出 1，参数错由 1 改为 2。和其他 hi* 仓库的退出码一致。
- `hitool install` 先检查 `[[system]]`，有没满足的就退出 1 并打印其说明（没有 gcc 12 或更老时
  `anygrasp` 原来要到编译时才失败）。`hitool status` 会列出这些项。
- **模型环境随包安装，uv 环境放到 `$HITOOL_HOME` 下（不兼容）。** 安装清单从源码仓库顶层的
  `envs/<env>/` 挪到 `hitool/families/<env>/env/`，和 family 代码放在一起。`hitool install`
  把 uv 环境建到 `$HITOOL_HOME/venvs/<env>`（原来是 `envs/<env>/.venv`），并像 conda 一样打印
  `python: <该环境>/bin/python`（原来是 `project: …/envs/<env>`）。写了 `project: …/envs/<env>`
  的 `tools.yaml` 找不到环境了：重跑 `hitool install <env>`，把打印出的条目贴回去。`project:`
  字段本身照常可用。`$HITOOL_HOME` 下的源码和权重位置不变，会直接复用，只重建 uv 环境（旧的
  `envs/<env>/.venv` 可以删掉）。hitool 上 PyPI 之前，建环境仍要源码仓库；没有时 `install` 会说明。
- **`gateway.output_dir` 默认改为 `$HITOOL_HOME/outputs`**（原来是 `tools.yaml` 旁边的
  `outputs`），跑示例不再往 `examples/` 里写东西。
- **模块路径变了（直接 import 的不兼容）。** 每个 family 一个文件夹：
  `hitool.families.<模型>.family_<名字>`（例如 `hitool.families.sam3.family_sam3_points`）。
  gateway 和 worker 之间的内部通道收进 `hitool.worker`（`hitool.worker.server`，原来是
  `hitool.serving.worker`；`hitool.worker.client`，原来是 `hitool.gateway.client`；
  `hitool.worker.protocol`，原来是 `hitool.protocol`），gateway 是模块 `hitool.gateway`（原来是
  `hitool.gateway.server`）。`tools.yaml` 里的 `family:` 名字、命令行、`hitool.families.base`、
  `hitool.spec` 和 `hitool.result` 不变。
- **文档重新组织。** README 精简了：配置和模型环境移到 `docs/getting_started.md`，设计和目录树移到
  `docs/architecture.md`，添加工具移到 `docs/add_a_tool.md`，手动分别启动各部件移到 `docs/mcp.md`。
  README 加了"统一接口"表，照片墙最后一格链到全部工具。
- CI：Python 3.9 在 ubuntu-24.04 上跑，装 `dev` extra 时不装 `mcp`（mcp 2.x 要 3.10，gateway 测试在
  3.9 上跳过）。

### 已知限制

- `hitool setup` 有测试，也在一台机器上跑过 `--check`；还没有用它真装过环境，没有验证过交互确认，
  也没有在 gcc 13 或更新的机器上跑过。`hitool install` 做的是同样的安装，每个环境都跑过。
- hitool 上 PyPI 之前，`hitool install` 和 `setup` 建环境仍要源码仓库。
- AnyGrasp 的 license 由作者按机器签发，是手动步骤；它的环境只能用 conda 建。
- 环境里带 CUDA 的 torch wheel 只有 Linux x86_64 版。

## [0.0.2] - 2026-12-09

模型环境的自动安装。

### 新增

- **`hitool install / fetch / status`。** `hitool install <环境|工具>...`（或 `--all`）按固定
  commit 克隆上游源码，按固定 revision 下载权重，建好环境并运行它的构建步骤，最后打印一段给
  `tools.yaml` 用的 `tools:`，`project:`（uv）或 `python:`（conda）、`device` 和 `args` 都已
  填好。`--env uv`（默认）把环境 `uv sync --frozen` 到 `envs/<env>/.venv`；`--env conda` 用
  `envs/<env>/environment.yml` 建 conda 前缀并把 hiTool 装进去。`--no-weights` 跳过下载，
  `--config tools.yaml` 按工具的 `family:` 解析工具名，并让 `project:` 相对该文件。
  `hitool fetch` 只下载源码和权重；`hitool status` 按环境列出已就位的内容和每份权重的 license。
  已做完的步骤都会跳过。要在源码仓库里运行（`pip install -e`），需要 uv 或 conda，以及 git。
- **`install` 这个 extra**（`pip install -e '.[install]'`）：`huggingface_hub`，Python < 3.11
  时另加 `tomli`。
- **`envs/<env>/` 下的环境清单**，覆盖 `detect`、`sam3`（`segment`、`segment_points`）、
  `moge`（`estimate_depth`）、`molmopoint`（`point_image`）、`contact_graspnet` 和 `graspgenx`
  （`detect_grasps` 的后端）以及 `anyplace`（`predict_placement`）：一个 `hitool-env.toml`
  （源码、权重、构建步骤、工具的 `args`）、一个锁定版本的 uv 项目和一个 conda
  `environment.yml`。七个环境用 uv 和 conda 都能装。
- **`anygrasp`（`detect_grasps` 的 AnyGrasp 后端），只支持 conda。** `install` 建好环境，用它装进
  环境的 CUDA 12.1 toolkit 编译 MinkowskiEngine、pointnet2 和 graspnetAPI。AnyGrasp 的 license 和
  checkpoint 要在每台机器上手动办（用本机 feature ID 向作者申请）；它们就位之前 `install` 以
  退出码 3 结束并打印步骤。清单现在可以限定环境类型（`envs = ["conda"]`）；对这样的环境用
  `--env uv` 会在下载任何东西之前报错。
- **`anygrasp` family 的 `sdk_dir` 参数。** 放 `gsnet.so` 和它的 `license/` 的目录；有了它，worker
  不必再从这个目录启动。
- **`HITOOL_HOME`。** 源码、权重和 conda 前缀放在 `$HITOOL_HOME` 下（默认 `~/.cache/hitool`）；
  `--home DIR` 覆盖它。
- **License 和受限权重。** `install` 在下载每份源码和权重前打印它的 license 和说明。受限权重
  （`facebook/sam3`）要先在 Hugging Face 上获得访问权限，再 `hf auth login` 或设 `HF_TOKEN`。
  `HF_ENDPOINT` 设成镜像时，公开权重从镜像下载，不带你的 token，其 LFS 文件按 huggingface.co
  给的 sha256 校验；受限权重只从 huggingface.co 下载。
- **退出码。** `install`：0 就绪，1 某一步失败（消息里写明是哪一步和哪条命令），3 自动步骤都
  做完了但还有手动步骤没做。`status`：所列内容全部就绪时为 0，否则为 1。

### 已知限制

- AnyGrasp 需要作者按机器签发的 license；`hitool install anygrasp` 拿不到它，license 和
  checkpoint 就位之前以退出码 3 结束。它的环境只能用 conda 建。
- `hitool install` 需要源码仓库：`envs/` 目录不在安装好的包里。
- 环境里带 CUDA 的 torch wheel 只有 Linux x86_64 版。

## [0.0.1] - 2026-12-08

首个公开版本：框架、MCP gateway，以及第一批感知、规划和几何工具。

### 新增

- **框架本体。** 一个 `tools.yaml` 描述全部工具、各自的环境和资源、profile 和 gateway。
  `hitool up` 选一个 profile，把 `device: auto` 的工具按空闲显存分到各 GPU，每个工具起一个
  worker，等 `/health` 通过，再启动 gateway。
- **gateway：一个 MCP server。** agent 通过 MCP（stdio 或 streamable HTTP）连接。gateway
  不含模型依赖（`hitool[gateway]`：`mcp`、`uvicorn`）：它把调用路由给各 worker 并格式化结果。
  每个工具都带 `readOnlyHint: true`、`destructiveHint: false`、`idempotentHint: true`；MCP
  工具列表及其 `outputSchema` 来自每个工具的 spec，`_meta.category` 写工具的类别。
- **结果。** `structuredContent` 成功和失败都是 `{ok, code, message, data, frames}`；预期内的
  失败是返回而非抛出。大数组、原尺寸结果图和工具写的文件都是 MCP 资源
  （`hitool://<tool>/<key>/<n>`）：每个一个 `resource_link`，用 `resources/read` 读取，`data`
  里放 `{uri, path}` 引用。保留最近 64 个。嵌入的预览图不超过 200 KB，所以走 HTTP 时一个结果
  小于 MCP Python 客户端 1 MiB 的 SSE 事件上限。
- **输入。** 数组参数可以是 `.npy` 路径、base64 `.npy`（`data:application/x-npy;base64,...`，
  给别的机器上的客户端用）或内联列表。`K` 可以是 3x3 矩阵或内参对象
  `{width, height, fx, fy, cx, cy, model?, coeffs?}`。
- **一个工具一个 worker，各在自己的环境里。** 一个 worker 加载一个模型，只开内部端点
  （`/health`、`/metadata`、`/run`；HTTP 配 msgpack 数组，不用 pickle）。重依赖在该环境内的
  `load()` 里才 import，所以版本冲突的依赖从不共用一个解释器。`max_concurrency`（默认 1）限制
  并发推理。
- **`hitool up --tool NAME`**：把单个工具放在一个以它命名的 MCP server 后面。整仓作为一个
  MCP 与各工具各自一个 MCP 可以并存。
- **感知工具：** `segment`（开放词表实例分割，SAM3）、`segment_points`（SAM3，用正负像素点或
  框做提示）、`detect`（开放词表 2D 检测，Grounding DINO）、`estimate_depth`（单目米制深度，
  MoGe-2）和 `point_image`（给出文字描述所指物体的像素点，MolmoPoint-8B；需要约 19 GB 空闲显存）。
- **规划工具：** `detect_grasps`（由深度和内参给出 6-DoF 抓取候选，相机系；三个后端输出相同：
  AnyGrasp、Contact-GraspNet、GraspGenX；不同后端的分数不能互相比较）、`predict_placement`
  （把一个物体放到另一个物体上的位姿，AnyPlace；候选没有排序）、`plan_path`（在 ROS
  map_server 栅格上跑 8 连通 A*，障碍按 `robot_radius` 膨胀，Nav2 风格错误码）和 `frontiers`
  （探索边界，每个都带一个可站立、可达的点）。
- **几何工具**（CPU，numpy，无模型）：`back_project`（像素到 3D 点，用深度或与平面求交）、
  `project_points`（3D 点到像素）和 `measure_mask`（mask 内物体的点云、质心、轴对齐框和有向框）。
  三个都可选镜头 `distortion`（Brown-Conrady、RealSense inverse Brown-Conrady、Kannala-Brandt）
  和 `camera_pose`，在指定坐标系里计算。
- **`echo`**：测试用的替身工具，无需 GPU、权重或网络。
- **命令行：** `hitool list`、`up`、`serve`、`mcp`。

### 已知限制

- 每个 GPU 工具要自己的环境和权重，按[工具](docs/tools.zh-CN.md)里的说明手动准备。`detect`、
  `segment` 和 `estimate_depth` 首次启动时下载权重。自动安装计划在下一个版本。
- 近距离桌面场景上 `estimate_depth` 的绝对尺度可能偏差很大（AnyGrasp 样例上偏 2.4 倍），用于
  抓取前要先对齐尺度。
- 通过 stdio 启动 `hitool up` 的 MCP 客户端可能不会传 `CUDA_VISIBLE_DEVICES`。给每个工具设
  `device: cuda:N`，或在 server 的 `env` 里设这个变量。
- 资源登记在内存里，gateway 重启后 URI 失效。
- 商用前先在[工具](docs/tools.zh-CN.md)里查各工具的 license。

[0.0.4]: https://github.com/humanoidintelligence/hiTool/releases/tag/v0.0.4
[0.0.3]: https://github.com/humanoidintelligence/hiTool/releases/tag/v0.0.3
[0.0.2]: https://github.com/humanoidintelligence/hiTool/releases/tag/v0.0.2
[0.0.1]: https://github.com/humanoidintelligence/hiTool/releases/tag/v0.0.1
