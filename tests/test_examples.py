"""Every config in examples/ loads, and names only registered families."""

from __future__ import annotations

from pathlib import Path

import pytest

from hitool.config import load_config
from hitool.families import list_families

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
CONFIGS = sorted(EXAMPLES.glob("*.yaml"))


def test_examples_exist():
    assert {p.name for p in CONFIGS} >= {"tools.yaml", "cpu.yaml"}
    readme = (EXAMPLES / "README.md").read_text(encoding="utf-8")
    for path in sorted(EXAMPLES.iterdir()):
        if path.is_file() and path.name != "README.md":
            assert f"]({path.name})" in readme, f"{path.name} missing from examples/README.md"


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_example_config_loads(path):
    cfg = load_config(path)
    known = set(list_families())
    for tool in cfg.tools:
        assert tool.family in known, f"{path.name}: {tool.name}: unknown family {tool.family}"
    assert "examples" not in Path(cfg.gateway.output_dir).parts, "outputs go under $HITOOL_HOME"


def test_cpu_example_needs_no_environment():
    cfg = load_config(EXAMPLES / "cpu.yaml")
    for tool in cfg.tools:
        assert tool.python is None and tool.project is None and tool.device == "cpu"
