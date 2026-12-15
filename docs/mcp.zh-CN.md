# 接入 AI agent（MCP）

[English](./mcp.md) | 简体中文

hiTool 把它的工具作为 [MCP](https://modelcontextprotocol.io) server 提供，这样像 Claude Code
这样的 LLM agent 就能列出并调用这些工具。gateway 是那个唯一的 MCP server；每个工具在它后面的
各自 worker 里运行。每个工具都是只读的，所以 agent 调用时无需确认提示。

## 安装

```bash
pip install 'hitool[gateway]'    # gateway 这个 extra：mcp、uvicorn
hitool list --config examples/tools.yaml     # 先看看有哪些工具和 profile
```

gateway 本身不含模型依赖。每个 GPU 工具（`segment`、`detect`）需要各自的环境和权重；CPU 工具
（`plan_path`、`frontiers`、`echo`）用核心安装即可运行。

## 连接一个客户端

两种传输：**stdio**（客户端启动 server，经它的 stdin/stdout 通信）和 **streamable HTTP**
（server 跑在一个 URL 上，一个或多个客户端去连）。

### Claude Code，经 stdio

由客户端替你启动 `hitool up`。用绝对配置路径。

```bash
claude mcp add hitool -- hitool up --config /abs/path/to/examples/tools.yaml
```

### 经 HTTP

先跑 server，再把客户端指向该 URL：

```bash
hitool up --config examples/tools.yaml --transport http --port 8765
# 服务于 http://127.0.0.1:8765/mcp
claude mcp add --transport http hitool http://127.0.0.1:8765/mcp
```

`--host` / `--port` 覆盖配置里的 `gateway.host` / `gateway.port`。HTTP 适合多个 agent 共用一套
已经起好的 worker；stdio 适合单个 agent 随会话启停 server。

### 把单个工具作为独立 MCP

`hitool up --tool NAME` 只起该 worker，放在一个以工具命名的 MCP server 后面。整仓作为一个 MCP
与各工具各自一个 MCP 可以在不同端口上并存。

```bash
hitool up --config examples/tools.yaml --tool plan_path --transport http --port 8766
claude mcp add --transport http plan_path http://127.0.0.1:8766/mcp
```

### 手动分别启动各部件

`hitool serve` 只跑一个 worker，`hitool mcp` 只跑 gateway，适合 worker 已经起好的情况。
`hitool mcp --worker NAME=URL` 让 gateway 指向指定的 worker，`--name` 设置 MCP server 名字
（`up --tool` 会替你做这件事）。

### 其他客户端

任何 MCP 客户端都可以。对于自己启动 server 的客户端，给它命令 `hitool up --config <绝对路径>`
（stdio）。对于连 URL 的客户端，先跑 HTTP server，再给 `http://<host>:<port>/mcp`。

## agent 看到什么

- **工具。** profile 里每个工具对应一个 MCP 工具，名字同配置，带输入 schema、一个
  `outputSchema`，以及注解 `readOnlyHint: true`、`destructiveHint: false`、
  `idempotentHint: true`。每个工具见[工具](tools.zh-CN.md)。
- **结果。** 一段简短文字摘要、任何叠加图和结构化结果。嵌入的图是预览：长边不超过 1024 px、
  不超过 200 KB，放得下用 PNG，否则用 JPEG，所以走 HTTP 时一个结果远小于 MCP Python 客户端
  1 MiB 的 SSE 事件上限。结构化结果是 `{ok, code, message, data, frames}`，成功和失败都一样。
- **资源。** 原尺寸的图、大数组（mask、深度）和工具写的文件存在 gateway 的 `output_dir` 下，
  作为 MCP 资源发布（`hitool://<tool>/<key>/<n>`）。结果里每个资源一个 `resource_link`，
  `data` 在那个键下放 `{uri, path}`（数组再加 `dtype`、`shape`）。用 `resources/read` 取字节，
  `resources/list` 列出全部。gateway 保留最近 64 个，更早的 URI 返回错误 `-32002`。
- **没有 prompt。** gateway 只发布工具。把几个工具串成流程（先找物体，再取抓取候选）是 agent
  那边的 skill，不在 hiTool 里。

## 工具之间怎么传数据

工具之间从不共享状态。结果里塞不进消息的部分（mask、点云）会存成文件，作为资源返回。agent
把它作为参数传进下一个工具。例如：`segment` 返回一个 mask，agent 把它交给抓取工具。数组输入
接受 `.npy` 路径（同一台机器）、base64 `.npy`（`data:application/x-npy;base64,...`，解码后不超过
256 MiB，给别的机器上的客户端用）或小的内联列表。`K` 接受 3x3 矩阵或内参对象
`{width, height, fx, fy, cx, cy, model?, coeffs?}`。

## 排错

- **stdio 下 server 立刻退出。** 用同一份配置在终端里跑 `hitool up` 并看错误；找不到环境或权重
  的 worker 会在启动时失败，早于 gateway 开端口。
- **工具列表里缺某个工具。** 它不在启动的那个 profile 里。检查 `hitool list --config ...` 和你跑
  的 profile（`--profile`），或用 `--tool` 单独启动它。
- **找不到 `mcp` extra。** 安装 gateway extra：`pip install 'hitool[gateway]'`（源码仓库里用 `pip install -e '.[gateway]'`）。
- **GPU 工具加载失败。** 它的环境或权重缺失。CPU 工具和 `echo` 都不需要，先用它们测通链路。
