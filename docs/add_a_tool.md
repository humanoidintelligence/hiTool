# Add a tool

**English** | [简体中文](./add_a_tool.zh-CN.md)

A tool is one folder under [`src/hitool/families/`](../src/hitool/families/), for example
`families/my_model/family_my_tool.py` (a model that needs its own environment also gets an
`env/` folder next to it, see [Tools](tools.md)). The file holds a `Family`
subclass with a `spec` (name, category, input and output schema), `load()` and
`run(**inputs)`, registered by name. Heavy dependencies go inside `load()`, so `hitool`
imports without them and a missing environment gives a clear error. Add the tool to
`tools.yaml` with its environment (`python:` or `project:`) and resources (`device`,
`gpu_memory_mb`), and list it in a profile. No change to the gateway: the MCP tool list,
its schema and the read-only annotations come from the spec.

A new backend for an existing tool is its own family with the same tool name and the same
outputs, as `anygrasp`, `contact_graspnet` and `graspgenx` are for `detect_grasps`; the
config picks one with `family:`. A new tool also gets a row in the table under
[Supported tools](../README.md#supported-tools) and in [Tools](tools.md); see [Contributing](../CONTRIBUTING.md)
for the full checklist.

## Development

```bash
pip install -e '.[dev]'
pytest
ruff check src tests
```

Tests use the `echo` tool, the CPU planning and geometry tools and fake backends for the GPU models,
so they need no GPU, weights or network.
