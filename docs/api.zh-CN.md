# hiTool API 参考

[English](./api.md) | 简体中文

本页列出 hiTool 对外暴露的东西：`tools.yaml` 配置、命令行、每个工具的 spec 和结果类型，
以及添加工具的扩展点。每个工具的行为见[工具](tools.zh-CN.md)；接入 agent 见 [MCP](mcp.zh-CN.md)。

全文约定：

- 数组是 `numpy.ndarray`。角度用弧度，距离用米。
- 图像是 `HxWx3` 的 uint8 RGB。在线格式上，`image` 参数是一个字符串：绝对文件路径、base64，
  或 `data:` URI。
- 结果里的大数组会存成 `.npy` 文件；结果里带的是它的路径，而不是数值本身。
- 像素坐标：原点在左上角，`x` 向右，`y` 向下。

## 目录

- [tools.yaml](#toolsyaml)
- [命令行](#命令行)
- [ToolSpec](#toolspec)
- [ToolResult 和 ErrorCode](#toolresult-和-errorcode)
- [编写一个工具（Family 契约）](#编写一个工具family-契约)

## tools.yaml

一个文件列出全部工具、各自怎么跑、profile 和 gateway。相对的 `project` 和 `output_dir`
路径，以及含 `/` 的 `python` 路径，都相对于该 YAML 文件所在目录解析。

```yaml
tools:
  - name: echo            # 唯一；需匹配 [A-Za-z0-9_][A-Za-z0-9_.-]{0,63}
    family: echo          # 注册在 src/hitool/families/ 下的 family
    args: {inline_max: 16}
profiles:
  default: [echo]
gateway:
  transport: stdio
```

**工具条目。** `name` 和 `family` 必填，其余有默认值。

| 键 | 默认 | 含义 |
|---|---|---|
| `name` | — | 工具名，在文件内唯一。MCP 工具用它。 |
| `family` | — | 注册的 family 名（模型代码）。 |
| `args` | `{}` | 传给 family `load()` 的参数。 |
| `python` | 无 | worker 的解释器路径。与 `project` 互斥。 |
| `project` | 无 | 一个 uv 项目目录，用 `uv run --frozen` 跑。 |
| `device` | `cpu` | `auto`、`cpu`、`cuda` 或 `cuda:<n>`。`auto` 选一块放得下的 GPU。 |
| `gpu_memory_mb` | 无 | 工具所需显存；用于把 `auto` 的工具分到各 GPU。 |
| `port` | `0` | worker 端口；`0` 自动选空闲端口。 |
| `weights_revision` | 无 | 一个 HF revision 或 checkpoint 哈希，worker 加载时校验。 |
| `max_concurrency` | `1` | worker 内并发推理数；`/health` 从不受限。 |

`python` 和 `project` 都不写时，worker 在与 `hitool up` 相同的解释器里运行。几个工具可共用
一个环境。

**profile。** `profiles:` 把名字映射到工具名列表。`hitool up --profile NAME` 启动该集合。
不指定 profile 时，`up` 启动 `default`（若已定义），否则启动全部工具。

**gateway。** `transport` 是 `stdio` 或 `http`（服务于 `http://<host>:<port>/mcp`）。
`output_dir` 是存下的数组、叠加图和 worker 日志的去处（默认 `$HITOOL_HOME/outputs`，即 `~/.cache/hitool/outputs`）。

## 命令行

```
hitool list  --config PATH
hitool up    --config PATH [--profile NAME | --tool NAME] [--transport stdio|http]
                           [--host HOST] [--port PORT] [--health-timeout S]
hitool serve --config PATH --tool NAME [--host HOST] [--port PORT] [--device DEV]
hitool mcp   --config PATH [--transport ...] [--worker NAME=URL] [--name NAME]
                           [--host HOST] [--port PORT]
hitool install [NAME ...] [--all] [--env uv|conda] [--no-weights] [--config PATH]
                          [--home DIR]
hitool fetch   [NAME ...] [--all] [--home DIR]
hitool status  [NAME ...] [--home DIR]
hitool setup   [NAME ...] [--all] [--config PATH [--profile NAME]] [--env auto|uv|conda]
               [--no-weights] [--home DIR] [--check | --dry-run] [--yes] [--json]
```

- **`list`** — 打印某个配置的工具、profile 和已注册的 family。
- **`up`** — 启动某个 profile 的 worker（或用 `--tool` 启动单个工具），等每个都健康后，再启动
  gateway。`--profile` 和 `--tool` 互斥；都不给时跑 `default`。`--tool NAME` 把该工具作为一个
  以它命名的 MCP server。SIGTERM（以及 Ctrl-C）会停掉 worker。
- **`serve`** — 跑一个 worker。通常由 `up` 替你启动。`--port-file` 在就绪时写出绑定的端口；
  `--parent-pid` 让 worker 在该进程消失时退出。
- **`mcp`** — 只跑 gateway，针对已经起好的 worker。`--worker NAME=URL` 让它指向指定 worker
  （可重复）；都不给时，读取正在运行的 `hitool up` 写出的 worker。`--name` 设置 MCP server 名
  （默认 `hitool`；`up --tool` 会设成工具名）。
- **`install`** — 按 `hitool/families/<env>/env/` 搭建模型环境（需要 `install` 这个 extra 和源码仓库）；`fetch`
  只下载源码和权重，`status` 列出已就位的内容。`NAME` 可以是环境或工具。见
  [工具](tools.zh-CN.md#安装)。
- **`setup`** — 检查本机（GPU、驱动支持的 CUDA、uv / conda / git、磁盘、Hugging Face token、
  系统依赖），再在询问后安装所给工具或环境的环境，或 `--config` / `--profile` 里 GPU 工具的环境。
  `--check` 只检查，`--dry-run` 列出每一步，`--yes` 不询问，`--json` 打印一个 JSON 对象。见
  [快速上手](getting_started.zh-CN.md#安装模型环境)。

HTTP 的 `--host` / `--port` 覆盖配置里的 `gateway.host` / `gateway.port`。

## ToolSpec

每个工具声明一个 `ToolSpec`（`hitool.spec`）。worker 在 `/metadata` 上提供它；gateway 把它变成
一个 MCP 工具。它是工具列表、输入 schema、`outputSchema` 和注解的唯一真相来源。

| 字段 | 含义 |
|---|---|
| `name` | 工具名（也是 MCP 工具名）。 |
| `description` | 工具做什么；成为 MCP 工具描述。 |
| `category` | `perception`（感知）、`planning`（规划）或 `geometry`（几何）。 |
| `params` | 输入，`ParamSpec` 的元组。 |
| `outputs` | 输出，`ParamSpec` 的元组。 |
| `frames` | 把某个输入/输出名映射到它的坐标系（例如 `image`、`map`），只列坐标系固定的名字。坐标系随调用而变的值（几何、抓取和放置工具里，不给 `camera_pose` 是 `camera`，给了是 `frame`）不在这里列，由结果的 `frames` 写明。 |

一个 **`ParamSpec`** 是一个输入或输出：

| 字段 | 含义 |
|---|---|
| `name` | 参数名。 |
| `type` | `string`、`integer`、`number`、`boolean`、`object`、`array`、`image` 或 `intrinsics`（3x3 `K` 或内参对象）。 |
| `required` | 该输入是否必填。 |
| `description` | 人类可读的说明。 |
| `array` | 参数是数组时，一个 `ArraySpec`（`dtype`、`shape`）；某维为 `None` 表示任意长度。数组输入接受 `.npy` 路径、base64 `.npy` data URI 或小的嵌套列表。 |
| `default` | 可选输入的默认值。 |
| `enum` | 若受限，允许的取值。 |
| `in_files` | 仅输出：作为路径放在结果的 `files` 里，而非 `data`（存下的 `.npy` 或叠加图）。 |

每个工具都带相同的注解，因为每个工具都是只读查询：`readOnlyHint: true`、
`destructiveHint: false`、`idempotentHint: true`、`openWorldHint: false`。

## ToolResult 和 ErrorCode

工具返回一个 `ToolResult`（`hitool.result`）；对预期内的失败它不抛异常。

| 字段 | 含义 |
|---|---|
| `ok` | 成功时为 `True`。 |
| `code` | 一个 `ErrorCode`；成功时为 `OK`。 |
| `message` | 一句人类可读的消息。 |
| `data` | 数字、字符串和数组。gateway 把大数组存成文件，并作为 MCP 资源发布。 |
| `files` | 把名字映射到工具写出的文件路径。 |
| `frames` | 把某个 `data` / `files` / `images` 键映射到它的坐标系。接受 `camera_pose` 的工具，不给时写 `camera`，给了时写所给的 `frame`（默认 `base`）。 |
| `images` | 把名字映射到 PNG 字节；gateway 存下每张，在 `files` 里列出路径，并把预览图作为 MCP 图像块嵌入（长边不超过 1024 px、不超过 200 KB：放得下用 PNG，否则用 JPEG）。 |

用 `ToolResult.success(message="", **data)` 或 `ToolResult.failure(code, message)` 构造。

**`ErrorCode`** 取值。规划类的码遵循 Nav2 `ComputePathToPose`。

| 码 | 何时 |
|---|---|
| `OK` | 成功。 |
| `INVALID_INPUT` | 某参数缺失、格式错误或超出范围。 |
| `FRAME_MISMATCH` | 各输入处于不兼容的坐标系。 |
| `BACKEND_UNAVAILABLE` | 请求的模型后端未安装或不可达。 |
| `BUSY` | 留给并发调用已到上限的工具；目前还没有工具返回它。 |
| `TIMEOUT` | 工具超出时间预算后放弃。 |
| `INTERNAL` | 工具内部的意外错误。 |
| `START_OCCUPIED` / `GOAL_OCCUPIED` | 规划：起点或终点格是障碍。 |
| `START_OUTSIDE_MAP` / `GOAL_OUTSIDE_MAP` | 规划：起点或终点在栅格之外。 |
| `NO_VALID_PATH` | 规划：没有连接起点和终点的路径。 |

## 编写一个工具（Family 契约）

一个工具就是 `src/hitool/families/<模型>/` 文件夹里的一个 `family_<name>.py`：一个按名字注册的 `Family` 子类
（`hitool.families.base`）。

```python
from hitool.families.base import Family, register
from hitool.spec import ToolSpec, ParamSpec, ArraySpec
from hitool.result import ToolResult

@register("my_tool")
class MyTool(Family):
    spec = ToolSpec(
        name="my_tool",
        description="一句话说明它返回什么。",
        category="perception",
        params=(ParamSpec("image", "image", description="图像。"),),
        outputs=(ParamSpec("count", "integer", description="找到多少个。"),),
        frames={"image": "image"},
    )

    def __init__(self, threshold: float = 0.5, **args):
        super().__init__(threshold=threshold, **args)
        self.threshold = threshold

    def load(self) -> None:
        import torch  # 重依赖在这里 import，绝不放在模块顶层
        self.model = ...

    def run(self, image) -> ToolResult:
        ...
        return ToolResult.success(f"found {n}", data={"count": n})
```

- `__init__(**args)` 收到 `tools.yaml` 里该条目的 `args`，把它们留在 `self` 上。`load()` 之前，
  worker 会设置 `self.output_dir`、`self.device` 和 `self.weights_revision`。
- `load()` 加载模型并 import torch、厂商 SDK 等一切重依赖，这样 `import hitool` 无需它们也能跑。
  它只运行一次，在 worker 开端口之前。
- `run(**inputs)` 收到 `spec.params` 里命名的输入（数组参数已解码成 ndarray，图像参数已解码成
  `HxWx3` uint8）。返回一个 `ToolResult`。基类会在 `run` 之前用 `prepare()` 按 spec 校验输入。
- 用 `@register("<family>")` 注册；配置里的 `family:` 指向这个名字。内建的 family 还会列进
  `_BUILTIN_MODULES`，这样首次使用时才加载。

把该工具加进 `tools.yaml`，写上环境和资源，并列进某个 profile。gateway 无需改动：MCP 工具、
它的 schema 和注解都来自 spec。测试和评审见[贡献指南](../CONTRIBUTING.md)。
