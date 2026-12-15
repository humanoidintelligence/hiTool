# hiTool：面向机器人 Agent 的统一 MCP 工具层

[English](./index.md) | **简体中文** · [GitHub](https://github.com/humanoidintelligence/hiTool) · [更新日志](../CHANGELOG.zh-CN.md)

hiTool 把机器人用的感知和规划模型（分割、检测、深度、抓取和放置候选、栅格路径规划）放到同一个
接口后面：面向 agent 的 MCP 工具，用一个 YAML 文件配置。几何工具（像素和 3D 点互换、测量
mask 里的物体）用纯 numpy 把两者接起来。hiTool 只读，从不移动机器人。

- **一个接口，多种模型**：每个工具都是标准的 MCP 工具，输入输出 schema 由它的 spec 生成；
  同一工具的几个后端输出 schema 相同。
- **一条命令启动全部工具**：`hitool up --config tools.yaml` 把每个工具在各自的环境里拉起来，
  放到同一个 MCP server 后面；`--tool NAME` 只把一个工具单独作为 server。
- **只读**：每个工具都是查询，Claude Code 这样的 agent 调用时无需确认提示。返回的位姿或路点由
  调用方交给 hiRobot 执行。

![hiTool 架构图：MCP 客户端连接 gateway，即唯一的 MCP server，gateway 把每个调用路由给在自己环境里跑一个模型的 worker。工具分感知、规划、几何三类；经 hiRobot 的执行在 hiTool 之外。图中文字为英文。](../assets/architecture.png)

> [!NOTE]
> **状态：早期。** 框架已端到端跑通。CPU 工具用基础安装即可运行；每个 GPU 工具需要自己的
> 环境（AnyGrasp 另需作者按机器签发的 license）。接口尚不稳定。

## 安装

基础安装即可跑 CPU 工具。`hitool setup` 先检查 GPU、CUDA、uv、conda、git 和磁盘，再搭建 GPU
工具的环境、下载权重，并打印一段 `tools:` 供贴进配置。安装前先询问（`--yes` 不问），`--check`
只报告哪些已就绪、缺什么。

```bash
pip install 'hitool[gateway]'         # CPU 工具和 gateway（mcp、uvicorn）

# GPU 工具：0.0.4 的 `hitool setup` 要用源码仓库搭环境
git clone https://github.com/humanoidintelligence/hiTool.git && cd hiTool
pip install -e '.[gateway,install]'   # install：供 `hitool setup` 用
hitool setup segment --check          # 可选：去掉 --check 即安装
```

下面的例子用仓库里的 [examples/tools.yaml](../examples/tools.yaml)；只用 `pip install` 装的话，把它下载下来或自己写一个。

## 快速开始

`hitool up` 启动 [examples/tools.yaml](../examples/tools.yaml) 的 `default` profile（即 CPU 工具）：

```bash
hitool list --config examples/tools.yaml      # 工具、profile、family
hitool up --config examples/tools.yaml        # 先 worker，再 gateway（stdio）

# 让 Claude Code 以 stdio 启动它：
claude mcp add hitool -- hitool up --config /abs/path/to/examples/tools.yaml

# 或用 HTTP 跑并连到该 URL（--host / --port 覆盖配置里的值）：
hitool up --config examples/tools.yaml --transport http --port 8765
claude mcp add --transport http hitool http://127.0.0.1:8765/mcp
```

接下来看[快速上手](getting_started.zh-CN.md)。

## 页面

| 页面 | 内容 |
| --- | --- |
| [快速上手](getting_started.zh-CN.md) | 安装、配置文件、模型环境和权重、`hitool setup` |
| [工具](tools.zh-CN.md) | 每个工具的输入、输出和错误，以及每份权重的 license |
| [API 参考](api.zh-CN.md) | `tools.yaml`、命令行、`ToolSpec`、`ToolResult` 和 `ErrorCode` |
| [接入 AI agent（MCP）](mcp.zh-CN.md) | 接入 Claude Code 或其他 MCP 客户端；把单个工具作为独立 MCP |
| [架构](architecture.zh-CN.md) | gateway、worker 和环境，以及仓库结构 |
| [添加一个工具](add_a_tool.zh-CN.md) | 新工具，或给已有工具加一个后端 |
