# Contributing to hiTool

hiTool puts many robot models behind one MCP interface. Most contributions add a
tool: a perception or planning model, or a geometry function, wrapped as a `family`.
This page says what each kind of change needs so it can be reviewed quickly.

## Set up

```bash
git clone https://github.com/humanoidintelligence/hiTool.git && cd hiTool
pip install -e '.[dev]'          # the core plus the gateway and test tools
python -m pytest                 # run from the repo root; no GPU, weights or network
ruff check src tests             # what CI enforces (rules in pyproject.toml)
```

The tests use the `echo` stand-in and the CPU planning tools, so the full suite
runs on any machine. CI (`.github/workflows/ci.yml`) runs it on Python 3.9-3.13
with the core install. A test that needs an optional backend should skip without
it (`pytest.importorskip`).

## What a change needs

| Change | Add | Don't touch |
|---|---|---|
| New tool (a model behind a `family`) | `src/hitool/families/<family>/family_<family>.py` with a `ToolSpec`, `load()` and `run(**inputs)`; a commented entry in `examples/tools.yaml`; a row in the README and in `docs/tools.md` | The gateway and the worker |
| New backend for an existing tool | A branch inside that family's `load()` / `run()`, selected by an arg (for example `detect_grasps(backend=...)`); a note in `docs/tools.md` | Other families |
| New environment for a tool | A `src/hitool/families/<env>/env/` directory with a `hitool-env.toml` manifest (pinned sources and weights, the tool `args`), a locked uv project and a conda `environment.yml`, so `hitool install <env>` builds it; document the weights and their license | Shared code |
| Core (`spec.py`, `result.py`, `protocol.py`, `config.py`, the gateway, the worker) | Open an issue first. Every tool depends on these | |

[Add a tool](docs/add_a_tool.md) has the short version. In full:

- A family subclasses `hitool.families.base.Family`, is registered by name with
  `@register("<family>")`, and exposes a `spec` (a `ToolSpec`), `load()` and
  `run(**inputs) -> dict`. Inputs and outputs are numpy arrays and plain types.
- Import heavy dependencies (torch, vendor SDKs) **inside** `load()`, never at module
  top level, so `import hitool` works without them and a missing environment gives a
  clear error. Make the dependency an optional extra or a uv project in `families/<family>/env/`.
- The `spec` is the single source of truth: the MCP tool list, its input schema, its
  `outputSchema` and the read-only annotations are generated from it. Declare array
  dtypes, shapes and coordinate `frames`.
- Every tool is a read-only query: it returns candidates, never moves the robot, and
  never chains to another tool. A sequence of tools is the agent's job (a skill on the
  agent side).
- Return a `ToolResult`: `success(...)` or `failure(code, message)` with an `ErrorCode`.
  Return expected failures, never raise. Planning codes follow Nav2 `ComputePathToPose`
  (`START_OCCUPIED`, `GOAL_OCCUPIED`, `NO_VALID_PATH`, ...). A backend that is
  unavailable returns `BACKEND_UNAVAILABLE`; it does not silently fall back to another.
- Large arrays (masks, point clouds, pose arrays) are not put in the MCP result: save
  them to a file and return the path (`in_files`). Data passes between tools through the
  agent, by path; tools never share state.
- Mask, point cloud and pose outputs carry a frame name; a frame mismatch returns
  `FRAME_MISMATCH`.

## Tests

- A new family has a test next to the suite that drives `load()` / `run()` with small
  inputs and checks the spec and the result shape. Follow `tests/` for the pattern.
- A test that needs a GPU backend or weights uses `pytest.importorskip` so the default
  suite still runs without them.
- Say in the pull request what you ran with the real model and weights, since CI cannot.

## Pull requests

- One topic per pull request. Keep refactors separate from behavior changes.
- CI passes. Beyond the rules CI enforces, add no new `ruff check` findings in the files
  you touched.
- Update the docs your change makes wrong: the README, `docs/api.md`, `docs/tools.md`,
  `examples/tools.yaml`, and the `CHANGELOG.md` (an entry under the unreleased section).
- Commit messages: a short summary line, then what changed and why.
- `.github/CODEOWNERS` assigns reviewers by path. When you add or take over a family,
  add your GitHub handle there.

## Reporting problems

Open a GitHub issue with the tool name, the config you ran, the hiTool commit, and the
full error. For a model backend, include its package version (`pip show <package>`).

## License

hiTool is licensed under [Apache-2.0](LICENSE). By contributing you agree that your
contribution is licensed under the same terms.
