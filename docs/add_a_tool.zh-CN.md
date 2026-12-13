# 添加一个工具

[English](./add_a_tool.md) | **简体中文**

一个工具就是 [`src/hitool/families/`](../src/hitool/families/) 下的一个文件夹，例如
`families/my_model/family_my_tool.py`（要单独环境的模型在旁边另有 `env/` 文件夹，见[工具](tools.zh-CN.md)）。
文件里是一个 `Family` 子类，带 `spec`（名字、类别、输入输出 schema）、`load()` 和 `run(**inputs)`，按名字注册。
重依赖放进 `load()`，这样 `hitool` 无需它们也能 import，缺环境时报错清晰。把该工具加进
`tools.yaml`，写上它的环境（`python:` 或 `project:`）和资源（`device`、`gpu_memory_mb`），
并列进某个 profile。gateway 无需改动：MCP 工具列表、它的 schema 和只读注解都来自 spec。

给已有工具加一个后端，就是再写一个 family，工具名和输出都相同，就像 `anygrasp`、
`contact_graspnet` 和 `graspgenx` 之于 `detect_grasps`；配置里用 `family:` 选一个。新工具还要在
[支持的工具](../README.zh-CN.md#支持的工具)的表格和[工具](tools.zh-CN.md)里各加一行，完整清单见[贡献指南](../CONTRIBUTING.md)。

## 开发

```bash
pip install -e '.[dev]'
pytest
ruff check src tests
```

测试用 `echo` 工具、CPU 规划和几何工具以及 GPU 模型的假后端，所以无需 GPU、权重或网络。
