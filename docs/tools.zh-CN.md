# 工具

[English](./tools.md) | 简体中文

hiTool 自带的工具，按类别列出。每个都是只读查询：它返回候选，从不移动机器人，也从不调用
另一个工具。输入输出按 agent 看到的样子列出；schema 由每个工具的 spec 生成（见
[API 参考](api.zh-CN.md#toolspec)）。大数组（mask）存成文件并作为路径返回。怎么运行这些工具见
[README](../README.zh-CN.md#快速开始) 和 [`examples/tools.yaml`](../examples/tools.yaml)。

| 工具 | 类别 | 运行于 | 本版本中 |
|---|---|---|---|
| [`segment`](#segment) | 感知 | GPU（SAM3） | `hitool install sam3` |
| [`segment_points`](#segment_points) | 感知 | GPU（SAM3） | `hitool install sam3` |
| [`detect`](#detect) | 感知 | GPU（Grounding DINO） | `hitool install detect` |
| [`detect_grasps`](#detect_grasps) | 规划 | GPU（AnyGrasp、Contact-GraspNet 或 GraspGenX） | `hitool install anygrasp`（另需它的 license）、`contact_graspnet` 或 `graspgenx` |
| [`estimate_depth`](#estimate_depth) | 感知 | GPU（MoGe-2） | `hitool install moge` |
| [`point_image`](#point_image) | 感知 | GPU（MolmoPoint-8B） | `hitool install molmopoint` |
| [`predict_placement`](#predict_placement) | 规划 | GPU（AnyPlace） | `hitool install anyplace` |
| [`plan_path`](#plan_path) | 规划 | CPU（numpy） | 可用 |
| [`frontiers`](#frontiers) | 规划 | CPU（numpy） | 可用 |
| [`back_project`](#back_project) | 几何 | CPU（numpy） | 可用 |
| [`project_points`](#project_points) | 几何 | CPU（numpy） | 可用 |
| [`measure_mask`](#measure_mask) | 几何 | CPU（numpy） | 可用 |
| [`echo`](#echo) | 感知 | CPU | 可用（测试替身） |

已有设计但不在 0.0.4：带碰撞的轨迹规划（cuRobo 风格）。

## 安装

每个 GPU 工具在自己的环境里运行。`hitool install <env>` 按包里自带的清单
`hitool/families/<env>/env/hitool-env.toml` 搭好它。0.0.4 里这要用源码仓库
（`pip install -e '.[install]'`），不能用 `pip install hitool`，因为环境里的 hiTool 取自源码仓库：

1. 把环境需要的上游源码按固定的 commit 克隆到 `$HITOOL_HOME/src/<name>/`；
2. 把权重按固定的 revision 下载到 `$HITOOL_HOME/weights/<name>/`（`--no-weights` 跳过；
   `hitool fetch` 只做第 1、2 步）；
3. 建环境：默认（`--env uv`）把该环境的 uv 项目 `uv sync --frozen` 到
   `$HITOOL_HOME/venvs/<env>/`；`--env conda` 则用它的 `environment.yml` 建 conda 前缀
   `$HITOOL_HOME/conda/<env>/`，
   并把 hiTool 装进去；
4. 运行该环境的构建步骤（如果有）；
5. 打印一段给 `tools.yaml` 用的 `tools:`，环境的 `python:`、`device` 和 `args` 都已填好。

`$HITOOL_HOME` 默认是 `~/.cache/hitool`；`install`、`fetch` 和 `status` 都可以用 `--home DIR`
覆盖。包里不写任何文件。已经做完的步骤都会跳过，所以重跑 `install` 很快。`hitool status [env...]` 按环境列出
哪些环境、源码和权重已就位，并给出每份权重的 license。

`install` 在下载每份源码或权重前打印它的 license，有说明（notice）时一并打印。下面每个工具的
**环境**一段概括了这些说明。

退出码（`install`、`fetch`、`status`、`setup` 都一样）：0 就绪；1 某一步失败（消息里写明是哪一步和
哪条命令）或还有缺的，只剩手动步骤（例如接受 license）时也是 1；2 参数错（不认识的工具或环境、环境
不支持的 `--env`、配置文件错）。

清单里还可以写两项本机检查。`cuda = "12.8"` 是环境里 torch 轮子的 CUDA 版本，NVIDIA 驱动支持的
CUDA 低于它时 `hitool setup` 给出警告。`[[system]]` 是本机的系统依赖（`name`、`check`、
`instructions`），在建环境之前、在宿主机上检查；没满足时 `install` 一开始就退出 1，并打印
`instructions`（例如 `sudo apt install gcc-10 g++-10`），hiTool 不会替你装。目前只有 `anygrasp`
有一项：gcc 12 或更老。

`hitool setup` 把这些串成一条命令：按工具名、环境名或 `--config tools.yaml --profile NAME` 选环境，
检查本机（GPU、驱动的 CUDA、`uv` / `conda` / `git`、磁盘、HF token、`[[system]]`），再逐个
`install`，装之前先询问（`--yes` 不问；没有终端时只检查）。`--check` 只检查，`--dry-run` 列出每一步，
`--json` 输出 schema 1 的报告给 agent 读。见
[入门](getting_started.zh-CN.md#安装模型环境)。

受限（gated）权重：先在 Hugging Face 页面上申请访问，再 `hf auth login` 或设 `HF_TOKEN`。
`HF_ENDPOINT` 设成镜像时，公开权重从镜像下载，不带你的 token，其 LFS 文件按 huggingface.co 给的
sha256 校验；受限权重只从 huggingface.co 下载，所以装它们时要取消 `HF_ENDPOINT`。

`detect_grasps` 每个后端一个环境：写 `anygrasp`、`contact_graspnet` 或 `graspgenx`，或者传
`--config tools.yaml`，按该工具的 `family:` 解析。`anygrasp` 需要你为每台机器自己申请的
license 和 checkpoint，所以它们就位之前 `install anygrasp` 以退出码 1 结束（见
[detect_grasps](#detect_grasps)）。

## segment

用 SAM3 做开放词表实例分割：把文本命名的某类东西的每个实例都分割出来。实例按分数降序返回。

**输入：** `image`；`prompt`（一个短名词短语，例如 `"red mug"`）；`score_threshold`（默认
0.5）；`max_results`（默认 20）。

**输出：** `instances`（`[{score, box: [x0, y0, x1, y1]}]`，分数降序）；`count`；`image_size`
（`[width, height]`）；`masks`（存下的 bool 数组 `[count, height, width]`，作为文件路径返回）；
`annotated`（叠加图 PNG，也作为图像嵌入）。

**环境：** `hitool install sam3`（Python 3.12、torch 2.10 配 CUDA 12.8、固定 commit 的 `sam3`
包；它固定 `numpy<2`）。它下载 `sam3.pt`（约 3.45 GB）并把 `args.checkpoint` 设成它。权重是受限的：
先在 [facebook/sam3](https://huggingface.co/facebook/sam3) 申请访问并登录（`hf auth login` 或
`HF_TOKEN`）；它不经 `HF_ENDPOINT` 镜像下载。License：Meta 的 SAM License，覆盖代码和权重。允许
使用、修改和再分发；再分发必须附上一份 license，发表的成果要致谢 SAM3，使用要遵守贸易管制，并且
不得用于军事或战争、核应用、间谍活动以及枪支或非法武器。

手动：把 `sam3` 包装进它自己的解释器，把 `python:` 指向它。不设 `args.checkpoint` 时，权重在
首次启动时从 Hugging Face hub 下载（同样需要受限访问）。

## segment_points

用 SAM3 做点和框提示分割：用物体上的像素点、框住物体的框或两者一起，把这一个物体分割出来（分割的 `points` 分支；文本分支是
[`segment`](#segment)）。`multimask_output` 时 SAM3 给出该物体三个不同范围的候选 mask（例如
一个部件、整个物体、物体连同周围），按分数降序。分数是 SAM3 预测的 mask 质量，不是概率，分数
最高的也不一定是整个物体：在一个饼干盒上点一下印着的饼干，饼干得 0.95，整盒只有 0.11。多给点
（物体其他部位的正点、紧贴物体外的负点）可以把范围定下来。

**输入：** `image`；`points`（`[[x, y], ...]`，1 到 64 个，输入图像的像素坐标，原点左上；点在
图像外会报错）；`labels`（每个点一个：1 在物体上，0 不在；至少一个 1；给了 `points` 就必须给）；
`box`（`[x0, y0, x1, y1]`，像素，在图像内，例如 `detect` 给的框）；`multimask_output`
（默认 true：三个候选；false：一个，多点时往往更好）。`points` 和 `box` 至少给一个，也可以都给。

**输出：** `instances`（`[{score, box: [x0, y0, x1, y1], area}]`，分数降序；box 是 mask 的
半开像素边界，area 为像素数）；`count`；`image_size`；`masks`（存下的 bool 数组
`[count, height, width]`，作为文件路径返回）；`annotated`（画出最高分 mask、所有候选框和这些点
的 PNG）。

**环境：** 和 `segment` 同一个环境和权重：`hitool install sam3` 会给两个工具都打印条目。手动时
把 `python:` 指向同一个解释器，用 checkpoint 时设同样的 `args.checkpoint`。模型会带上 SAM3 的交互（SAM 1 任务）头，其权重也在同一个 `sam3.pt` 里。

## detect

用 Grounding DINO 做开放词表 2D 检测：把文本命名的物体以框的形式找出来。

**输入：** `image`；`labels`（非空的名字列表，例如 `["red cup", "bowl"]`）；`box_threshold`
（默认 0.35）；`text_threshold`（默认 0.25）；`max_results`（默认 10）。

**输出：** `detections`（`[{label, score, box: [x0, y0, x1, y1]}]`，分数降序）；`count`；
`image_size`；`annotated`（叠加图 PNG）。

**环境：** `hitool install detect`（conda 用 Python 3.11，uv 用 3.10 到 3.12；torch 2.7.1、
`transformers` 4.53.2）。它下载 `IDEA-Research/grounding-dino-tiny`（约 0.7 GB）并把
`args.model_id` 设成它。License：Apache-2.0。

手动：任意装有 torch 和 `transformers` 的解释器，设为 `python:`。
`args.model_id` 不是本地目录时，权重在首次启动时从 Hugging Face hub 下载。

## detect_grasps

用 AnyGrasp 从深度图检测 6 自由度抓取位姿候选（`detect_grasps` 门面的 `anygrasp` 后端；
另外两个后端是 [Contact-GraspNet](#contact-graspnet-后端) 和 [GraspGenX](#graspgenx-后端)）。把深度图反投影成相机系点云，可选地用分割 mask 或
workspace 包围盒把抓取引导到某个物体上，返回按分数降序排列的抓取候选。这是抓取**规划**：
只给位姿，不执行。

**输入：** `depth`（米，`HxW`）；`K`（3x3 内参或内参对象）；`image`（可选，与深度同尺寸的 RGB，
用于上色）；`mask`（可选分割 mask，一个与 `HxW` 相同的 `.npy` 路径）配合 `object_id` 引导到单个
物体；`workspace`（`[xmin, xmax, ymin, ymax, zmin, zmax]`，米，在输出坐标系下：相机系，给了
`camera_pose` 时是 `frame`）；`collision_detection`（默认 true）；`max_results`（默认 20）；
`distortion`、`camera_pose`、`frame`，同[几何工具](#几何geometry)。

**输出：** `grasps`（`[{score, translation: [x, y, z], rotation: [3x3], width, height,
depth}]`，分数降序）；`count`；`grasp_array`（存下的 float32 数组 `[count, 16]` =
`[score, tx, ty, tz, r00..r22, width, height, depth]`，作为文件路径返回）。没找到抓取不是
错误：`count` 为 0。

**坐标系和畸变（三个后端相同）：** 深度用和 [`back_project`](#back_project) 同一套代码反投影，
所以 `distortion`（或 `K` 对象里的 `model`/`coeffs`）会在模型看到点云之前去掉。不给
`camera_pose` 时，`grasps` 和 `grasp_array` 在相机系（OpenCV 光学系），结果的 `frames` 写
`camera`。给了 `camera_pose`（拍深度那一刻相机在 `frame` 里的位姿，`target <- camera`）时，
每个抓取都变到 `frame`：`t' = R_pose t + t_pose`，`R' = R_pose R`，approach 和 closing 轴跟着转；
`width`、`height`、`depth` 不变，`frames` 写 `grasps: base`（或给的 `frame`）。模型本身仍在
相机系点云上跑，所以抓取是同一批，只是换了坐标系表达。

**环境：** `hitool install anygrasp --env conda`（只支持 conda：CUDA 扩展要用 conda 装进环境的
CUDA 12.1 toolkit 和 openblas 编译，uv 提供不了）。它按固定 commit 克隆
[AnyGrasp SDK](https://github.com/graspnet/anygrasp_sdk)、作者的 MinkowskiEngine fork 和
graspnetAPI，建 Python 3.10 + torch 2.4.1 cu121 的环境，编译 MinkowskiEngine、pointnet2 和
graspnetAPI，再把 SDK 里对应这个 Python 的 `gsnet` 库复制到 `$HITOOL_HOME/weights/anygrasp/gsnet.so`。
编译需要 NVIDIA 显卡驱动和系统里一个 12 或更低版本的 gcc/g++（例如 `gcc-10`），缺什么构建步骤
会说明。耗时较长（光 MinkowskiEngine 就要几十分钟）。

AnyGrasp 库只有在作者为某台机器签发的 license 下才能运行，检测 checkpoint 随 license 一起发。
获取它们是 `install` 替你做不了的手动步骤；两者就位之前 `install anygrasp` 以退出码 1 结束并打印
下面的步骤，`hitool status anygrasp` 也把它们列为未完成：

1. 用 `install` 给出的命令打印本机的 feature ID
   （`<环境 python> <env 目录>/gsnet_tool.py feature-id $HITOOL_HOME/weights/anygrasp`，
   `<env 目录>` 是已安装包里的 `hitool/families/anygrasp/env/`）；
2. 用它填作者的[表单](https://forms.gle/XVV3Eip8njTYJEBo6)申请；作者通过邮件回复，通常在 5 个
   工作日内；
3. 把 license 解压到 `$HITOOL_HOME/weights/anygrasp/license/`（`licenseCfg.json` 以及 `.lic`、
   `.public_key`、`.signature` 文件），把 `checkpoint_detection.tar` 放到
   `$HITOOL_HOME/weights/anygrasp/`；
4. 再跑一次 `hitool install anygrasp --env conda`：它用 SDK 自己的检查验证 license，退出码 0。

license 绑定机器、归你所有：不要拷到别的机器，也不要再分发它或 checkpoint。打印的 `args` 是
`checkpoint` 和 `sdk_dir`（`$HITOOL_HOME/weights/anygrasp`）：gsnet 从 `sdk_dir` 里 `gsnet.so`
旁边的 `license/` 读 license，所以 worker 可以从任何目录启动。不给 `sdk_dir` 时照旧从 `sys.path`
导入 `gsnet`（实际上就是 worker 的工作目录里要有 `gsnet.so` 和 `license/`）。

### Contact-GraspNet 后端

family `contact_graspnet`，工具名相同，输出同样是 `grasps` / `count` / `grasp_array`，agent
看到的是同一份契约。它用 Contact-GraspNet 的 PyTorch 移植版为 Franka Panda 夹爪（最大张开
0.08 m）预测抓取。位姿从模型的 Panda 基座系换到 AnyGrasp 用的抓取系：`translation` 是两指
之间的抓取中心，旋转矩阵 x 列是接近方向，y 列是闭合方向。`height` 和 `depth` 是固定的 Panda
手指厚度（0.021 m）和中心到指尖距离（0.0088 m）；`width` 是预测的张开宽度。

**输入：** `depth`、`K`、`mask` + `object_id`、`workspace`、`max_results`、`distortion`、
`camera_pose`、`frame`，同上（没有 `image` 和 `collision_detection`）。给了 mask 时，在物体周围的一个盒子里预测抓取，只留接触点落在物体
上的；这是推荐用法。不给 mask 时模型看整个场景，分数低且平（大量并列）。

**环境：** `hitool install contact_graspnet`（Python 3.10、torch 2.4.1 配 CUDA 12.1）。它按固定
commit 克隆 `contact_graspnet_pytorch`，把 `args.root` 设成这份 checkout。训练好的 checkpoint
（27 MB）就在 checkout 里的 `checkpoints/contact_graspnet`，未设 `args.checkpoint_dir` 时用它；
没有单独的权重下载。纯 PyTorch，无需编译扩展。需要 GPU（约 2.4 GB）。License：NVIDIA Source Code
License for Contact-GraspNet（checkout 里的 `License.pdf`），覆盖代码和 checkpoint：只允许非商业
使用，即研究或评估用途；再分发必须附上完整 license 并保留其声明。

手动：一个装了 torch 的解释器加 `contact_graspnet_pytorch` 的 checkout；把 `python:` 指向该解释器，
`args.root` 指向 checkout。

### GraspGenX 后端

family `graspgenx`，工具名相同，输出同样是 `grasps` / `count` / `grasp_array`。GraspGenX
（NVlabs）用一个扩散生成器加一个判别器服务 26 种夹爪（Franka Panda、Robotiq 2F-85/140、
Fetch、Schunk WSG 50 和多种多指手等，完整列表见工具描述），模型以夹爪的扫掠体积为条件；`args.gripper` 为一个
工具条目选定夹爪（默认 `franka_panda`）。规划器是 GraspMoE：扩散采样加包围盒面上的候选，
全部由判别器打分。和可见的非物体点碰撞的抓取会被去掉。位姿用 AnyGrasp 的抓取系：
`translation` 是夹爪扫掠体积的中心，旋转矩阵 x 列是接近方向，y 列是闭合方向；`width`、
`height`、`depth` 是该夹爪固定的扫掠体积张开宽度、手指厚度和半长。

**输入：** `depth`、`K`、`mask` + `object_id`、`workspace`、`collision_detection`、
`max_results`、`distortion`、`camera_pose`、`frame`，同上；另有 `up`：相机系下的世界向上方向
（给了 `camera_pose` 也是相机系），默认取 `args.up`（默认 `[0, -1, 0]`，
即正立的相机；正对下方的相机用 `[0, 0, -1]`）。请给 mask：GraspGenX 只抓一个物体，不给 mask
时范围内所有点都算作这个物体，也就没有场景可做碰撞检测。物体有效点少于 100 个时返回
`count: 0`。

**环境：** `hitool install graspgenx`（Python 3.11、torch 2.4.1 配 CUDA 12.1）。它按固定 commit
克隆 GraspGenX，下载 checkpoint（约 1.6 GB，HF `adithyamurali/GraspGenXModel` 的 `release/`）和
夹爪描述（`adithyamurali/gripper_descriptions` 数据集里每个夹爪的 `config.json` 和
`coll_mesh.obj`），并设好 `args.root`、`args.checkpoint_dir`、`args.gripper_dir` 和
`args.gripper: franka_panda`。纯 PyTorch，无需编译扩展，启动时不下载任何东西。需要 GPU（峰值约
1.8 GB）。License：代码 Apache-2.0；checkpoint 为 NVIDIA Open Model License（商用或再分发前先读）；
夹爪描述为 MIT，每个夹爪的资产各有条款，列在 `LICENSE_ASSETS` 里。

手动：一个装了 torch 的解释器加 GraspGenX 的 checkout（不需要 pip 安装）。`args.root` 指向
checkout，`args.checkpoint_dir` 指向放 `gen/` 和 `dis/` 的目录，`args.gripper_dir` 指向夹爪描述。

## estimate_depth

用 MoGe-2 从一张 RGB 图估计米制深度（单目）。有相机内参时请给上：MoGe-2 把它当作水平视场角
使用（由 `fx` 算出；主点按图像中心处理），给了内参尺度更准。不给时视场角由模型估计，返回估计的
`K`。结果是学出来的估计，不是传感器测量：在一个近距离桌面场景（中位深度 0.45 m）上整体偏远约
2.4 倍，但形状是对的（乘一个尺度后误差 4%）；在房间尺度的桌面序列（约 1 m）上尺度误差约
5-10%。机器人有真深度时优先用真深度。

**输入：** `image`（或 `rgb`，形如 OpenETA 发的 `{format: "png", base64: "..."}`）；`K`（可选
3x3 内参）或 `intrinsics`（可选 `{fx, fy, cx, cy}`），二者不能同时给；`resolution_level`
（0-9，默认 9，越大越细越慢）；`camera_model`（只支持 `pinhole`）；`camera_id`、
`calibration_profile_id`、`bundle_id`（可选，原样回到 `metadata` 里）。

**输出：** `depth`（存下的 float32 数组 `[height, width]`，沿相机 z 轴的米数，没有深度处为 0，
作为文件路径返回）；`valid_mask`（存下的 bool 数组，同尺寸）；`confidence`（存下的 float32
逐像素置信度，越大越好，只在后端给出时才有，MoGe-2 不给）；`K` 和 `intrinsics`（实际使用的
内参，给定的或估计的）及 `K_source`（`given` / `estimated`）；`image_size`；`depth_units`
（`metres`）；`valid_depth_ratio`；`depth_stats`（`{min, median, max}`，米）；
`confidence_semantics`（MoGe-2 不给逐像素置信度，为 `none`）；`metadata`；`preview`（带范围标注的
伪彩色深度图，PNG）。坐标系：相机系（原点在相机，x 向右，y 向下，z 向前）。

**环境：** `hitool install moge`（Python 3.10、torch 2.5.1 配 CUDA 12.4、固定 commit 的 `moge`
包，不带它的 MoGe-3 extra）。它下载 `model.pt`（约 1.3 GB，`Ruicheng/moge-2-vitl-normal`）并把
`args.model_id` 设成它。License：MIT（代码和权重）。1280x720 时约占 3.3 GB 显存，RTX 4090 上每张
约 0.2 s。

手动：一个装了 torch 和 `moge` 包的解释器，把 `python:` 指向它。`args.model_id` 不是本地文件时，
权重在首次启动时从 Hugging Face hub 下载。

## point_image

用 MolmoPoint-8B 指出文本命名的东西：在每个匹配上给一个像素点，可选地用一张物体的参考图（比如前
一帧里截下的物体）引导。用它给 [`segment_points`](#segment_points) 提供点，或者只需要点、不需要框或
mask 的时候用。模型不给分数，点按模型自己的顺序返回。直接说出物体名比描述它的位置更可靠：在一个
桌面场景上，"every object on the table" 在 9 个物体上各给了一个点，而 "the object closest to the
camera" 落在了背景上。

**输入：** `image`；`prompt`（要指的东西，如 `"the red mug"`；以 "Point to"、"Find" 等指令开头的
prompt 原样传给模型，否则包成 `Point to <prompt>.`）；`reference_image`（可选，要找的物体的图）；
`max_results`（默认 20）。

**输出：** `points`（`[[x, y], ...]`，输入图像的像素坐标，原点在左上角）；`count`（没有匹配时为 0，
不算错误）；`image_size`；`annotated`（画上点的图，PNG）。

**环境：** `hitool install molmopoint`（Python 3.11、torch 2.10 配 CUDA 12.8、`transformers`
4.57.1；模型代码需要 torch >= 2.6）。它下载 `allenai/MolmoPoint-8B`（约 35 GB；模型代码随权重一起
发布，用 `trust_remote_code` 加载）并把 `args.model_id` 设成它。bfloat16 下约占 19 GB 显存，所以
基本要独占一张 24 GB 的卡；RTX 4090 上每次 1 到 2.5 s。License：Apache-2.0（代码和权重，依据模型卡）。
模型卡还写明该模型面向研究和教育用途，须遵守 Ai2 的 Responsible Use Guidelines，并且训练用的
第三方数据集仅限学术、非商业研究使用；商用前请先确认这些条款。

手动：一个装了 torch >= 2.6 和 `transformers==4.57.1` 的解释器；把 `python:` 指向它，
`args.model_id` 指向权重的本地副本。

## predict_placement

用 AnyPlace 给出放下物体的 6 自由度候选位姿：给定物体的点和要放的地方的点（架子、要叠上去的杯子、
挂架），它预测把物体从当前位置移到那里一个稳定位姿的刚体变换。再给一个
[`detect_grasps`](#detect_grasps) 的抓取，还能得到每个放置处的夹爪位姿。候选没有排序（模型没有成功
分数）；动手前要对照场景检查。

**输入：** 要么 `object_points` 和 `region_points`（`(N, 3)` 米，`.npy` 路径或列表；每个至少
1024 点，至多 200k 和 500k），要么 `depth`（米）加 `K` 和 `object_mask` / `region_mask`（bool
mask，或配合 `object_id` / `region_id` 的标签图），二者不能同时给；`grasp`（可选，
`{translation, rotation}`，例如用同一个 `camera_pose` 调 `detect_grasps` 得到的抓取）；
`num_candidates`（默认 5，1 到 32）；`image`（可选，需要 `K`；用于标注图）；`distortion`、
`camera_pose`、`frame`，同[几何工具](#几何geometry)。点云、`grasp` 和输出都在相机系，给了
`camera_pose` 时在 `frame`。

**输出：** `candidates`（`[{transform, rotation, translation, place_grasp}]`：`transform` 是把物体
当前点变到放置位姿的 4x4；`place_grasp` 只在给了 `grasp` 时出现，是该放置处的夹爪位姿）；`count`；
`object_points` 和 `region_points`（过滤后实际用到的点数）；`transforms`（存下的 float64 数组
`[count, 4, 4]`，作为文件路径返回）；`annotated`（给了 `image` 时：每个放置后的物体按各自颜色投影到
图上）。

**坐标系和畸变：** 深度用和 [`back_project`](#back_project) 同一套代码反投影，畸变会去掉，标注图
也按同一畸变画。模型在相机系里算。给了 `camera_pose`（`P`，相机在 `frame` 里的位姿）时，点云和
`grasp` 按 `frame` 给，进模型前变到相机系；每个 `transform` `T` 是一个运动，所以返回的是
`P T P^-1`（作用在 `frame` 下的点上），`place_grasp` 是 `P` 乘以相机系下放置后的抓取。结果的
`frames` 写明用的是哪个坐标系。

**环境：** `hitool install anyplace`（Python 3.9、torch 1.13.1 配 CUDA 11.7、PyG 的 torch-scatter
和 torch-cluster）。它按固定 commit 克隆 [ac-rad/anyplace](https://github.com/ac-rad/anyplace)
并把 checkout 放上 `sys.path`，从 HF 数据集 `yuchiallanzhao/anyplace` 下载 checkpoint 压缩包
（371 MB）并解压，设好 `args.source_dir` 和 `args.checkpoint`（multitask 的 `model.pth`）。airobot
不带它自己的依赖（ROS、gym、pybullet）安装，因为 AnyPlace 只用它的日志辅助函数；`knn_cuda` 的
wheel 已经下载不到，放置模型也从不调用它，所以用一个桩包代替。

手动：一个用上游依赖栈（Python 3.9、torch 1.13.1 cu117、torch-scatter、torch-cluster、airobot）
的解释器，加 [ac-rad/anyplace](https://github.com/ac-rad/anyplace) 的 `anyplace` 包；把
`args.source_dir` 设成它的 `anyplace/` 包目录，`args.checkpoint` 设成 HF 数据集
`yuchiallanzhao/anyplace` 里的 multitask `model.pth`。约占 0.4 GB 显存，RTX 4090 上每次约
1.4 s。License：代码是 MIT。checkpoint 所在的数据集没有写 license，条款不明；再分发或商用前请先问
作者。

## plan_path

在 2D 占据栅格（ROS map_server `.yaml` + `.pgm`）上用 8 连通 A* 规划无碰撞路径。障碍按
`robot_radius` 膨胀。返回从起点到终点的 map 系路点。

**输入：** `grid_ref`（栅格 `.yaml` 的路径）；`start` / `goal`（map 系的 `[x, y]`，米）；
`robot_radius`（米）；`unknown_is_free`（默认 false：未知格当障碍）；`timeout_s`（默认 5）。

**输出：** `path`（`[[x, y], ...]`，从起点到终点）；`planning_time`；栅格的 `map_id`、
`map_version`、`map_epoch`（存在时回显）；`start_in_inflation` 和 `escape_end`（当起点落在
膨胀margin里时，走出该margin的前几个路点）。

**错误码：** `START_OCCUPIED`、`GOAL_OCCUPIED`、`START_OUTSIDE_MAP`、`GOAL_OUTSIDE_MAP`、
`NO_VALID_PATH`、`TIMEOUT`、`INVALID_INPUT`（见 [ErrorCode](api.zh-CN.md#toolresult-和-errorcode)）。

**环境：** CPU，仅 numpy。无需 `python:`。

## frontiers

在同一种栅格上找探索边界：已知空闲与未知空间之间的边界，按簇分组。每个边界都带一个可站立的点
（膨胀后仍空闲），给了 `from_pos` 时还会给一个 `plan_path` 可达的点。

**输入：** `grid_ref`；`robot_radius`（米）；`from_pos`（可选 `[x, y]`；启用可达性检查并按距离
排序）；`min_cluster_m`（默认 0.25，一个边界长度）；`max_results`（默认 20）；`timeout_s`
（默认 5）。

**输出：** `frontiers`（`[{point, size, size_m, centroid, distance}]`）；`count`；
`skipped_unreachable`；`skipped_small`；`planning_time`；栅格的 `map_id`、`map_version`、
`map_epoch`；`start_in_inflation`。

**环境：** CPU，仅 numpy。

## 几何（Geometry）

三个单帧、无状态的工具，做像素和 3D 点之间的换算。不起模型：只用 CPU 和 numpy，不需要 `python:`。
每个 worker 跑其中一个。

**相机约定（三个工具共用，[`detect_grasps`](#detect_grasps) 和
[`predict_placement`](#predict_placement) 也一样）：**

- 相机系：OpenCV 光学系，`x` 向右、`y` 向下、`z` 向前，单位米。
- 像素 `[u, v]`：原点在图像左上角，`u` 向右、`v` 向下，像素中心在整数坐标上。
- `K`：`[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]`，对应这张图的分辨率。转置的 `K` 会被拒绝。
- `distortion`（可选）：`{model, coeffs}`。`none` 不带系数。`brown_conrady` 和 `plumb_bob`
  用 OpenCV 的 `[k1, k2, p1, p2, k3]`。`inverse_brown_conrady` 用 RealSense 的 5 个系数，
  投影和反投影都照 librealsense 的做法。`kannala_brandt` 用 OpenCV 鱼眼的 `[k1, k2, k3, k4]`。
  系数全为 0 时等同 `none`。
- `camera_pose`（可选）：`[x, y, z, qx, qy, qz, qw]`（四元数实部在最后），是拍这张图那一刻相机在
  `frame` 里的位姿（`target <- camera`）。给了它，3D 输入和输出都在 `frame`（默认 `base`）里；
  不给，就在相机系里。结果的 `frames` 会写明用的是哪个坐标系。hiTool 不查位姿，由调用方传入和这张图
  对应的位姿。头部或腕部相机在动时，用了过时的位姿，答案会错，而且不报错。
- 深度是沿 `z` 的米数（OpenCV 和 RealSense 的约定），不是沿射线的距离。0 或 NaN 表示没有读数。
- 无效的行（像素在图外、没有深度读数、点在相机后面）在结果里是一行 NaN，不算错误。MCP 结果的 JSON
  里它显示为 `null`，并由 `valid` 或 `in_front` 标出。

### back_project

把像素换成 3D 点：用深度图，或者和一个平面求交。

**输入：** `pixels`（`[[u, v], ...]`）。`depth`（`HxW`，米）和 `plane`（`[a, b, c, d]`，
`a*x+b*y+c*z+d=0`；给了 `camera_pose` 时在 `frame` 里，否则在相机系里）二者恰好给一个。另有
`window`（深度模式，默认 0：取 `(2w+1)^2` 窗口内有效读数的中位数，像素落在边缘或空洞上也能取到值）、
`K`、`distortion`、`camera_pose`、`frame`。

**输出：** `points`（`(N, 3)`，无效像素为 null 行）；`valid`（`(N,)`）；`depth_used`
（`(N,)`，相机系的 `z`）；`count_valid`。没有一个有效像素时仍算成功，`count_valid` 为 0，消息里写原因。

示例：相机在 base 原点上方 1 m 朝下看，求一个像素落在桌面上的位置。

```json
{"pixels": [[320, 240]], "plane": [0, 0, 1, 0], "K": [[600, 0, 320], [0, 600, 240], [0, 0, 1]],
 "camera_pose": [0, 0, 1, 1, 0, 0, 0], "frame": "base"}
```

返回 `points: [[0, 0, 0]]`、`depth_used: [1.0]`、`frames: {points: base}`。

### project_points

把 3D 点换成像素，回答“这个点会出现在图里哪里”。

**输入：** `points`（`[[x, y, z], ...]`；给了 `camera_pose` 时在 `frame` 里，否则在相机系里）；
`image_size`（可选，`[width, height]`）；`K`、`distortion`、`camera_pose`、`frame`。

**输出：** `pixels`（`(N, 2)`；相机后面的点为 null）；`in_front`（相机系里 `z > 0`）；
`in_image`（只在给了 `image_size` 时有：点在相机前面，像素也在图内，即 `-0.5` 到 `width-0.5`）；
`depth`（相机系的 `z`）。不判断遮挡。

### measure_mask

用分割 mask 和深度得到物体的点云、中心和 3D 框。

**输入：** `mask`（`HxW` 的 `.npy`，与 `depth` 同尺寸，例如来自 `segment`）；`object_id`
（可选：只用等于它的像素，否则用所有非零像素）；`depth`；`K`、`distortion`、`camera_pose`、
`frame`；`depth_min`（默认 0.05）和 `depth_max`（默认 10），单位米；`outlier_std`（默认 2：
到质心的距离比中位数多出这么多倍标准差的点丢掉；0 = 全留）；`max_points`（默认 20000，存下的
点云最多这么多点，固定种子随机抽样）。

**输出：** `count`（用到的点数）；`centroid`；`aabb_min`、`aabb_max`；`obb_center`、
`obb_extents`（整边长，从大到小）和 `obb_rotation`（3x3，列是框的轴，右手系），即 PCA 得到的
有向框；`points`（存下的 float32 `(M, 3)` `.npy`，作为文件路径返回）。点数少于 3 时框的字段为
null，不存文件，消息为 "too few depth readings in the mask (n)"。mask 与深度尺寸不一致时返回
`INVALID_INPUT`。

框只包住相机看到的表面。从上往下看时量不到物体的高度，第三个边长接近 0。

## echo

测试用的替身。原样返回文本，给了数组时返回它的形状和和；大数组会存成 `.npy` 文件并返回路径。
无需 GPU、权重或网络。

**输入：** `text`；`array`（可选 float64 数组）。

**输出：** `text`；`shape`；`sum`；`array`（数组大于 `args.inline_max`（默认 16）时的文件路径）。
