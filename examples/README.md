# Examples

| File | What it shows |
|---|---|
| [tools.yaml](tools.yaml) | Every tool, commented: how each runs (`python:`, `project:`), devices, profiles, gateway. The GPU tools are commented out; `hitool install <env>` prints their entries. |
| [cpu.yaml](cpu.yaml) | Only the CPU tools (`echo`, `plan_path`, `frontiers`, `back_project`, `project_points`, `measure_mask`); runs without a GPU or model environment. |
| [call_tool.py](call_tool.py) | An MCP client: lists the tools of a running gateway and calls `echo` and `back_project`. Start `hitool up --config examples/cpu.yaml --transport http` first. |

Results and worker logs go to `$HITOOL_HOME/outputs` (default `~/.cache/hitool/outputs`),
not into this directory.
