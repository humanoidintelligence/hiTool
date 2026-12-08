"""Launcher pieces that need no GPU or model: profile choice, device split, commands."""

import sys
from pathlib import Path

import pytest

from hitool.config import ConfigError, ToolConfig, parse_config
from hitool.launch import (
    Launcher,
    LaunchError,
    assign_devices,
    gateway_command,
    stop_process,
    worker_command,
)


def tools(*specs):
    return [ToolConfig(name=n, family="echo", device=d, gpu_memory_mb=m) for n, d, m in specs]


def test_assign_explicit_devices_untouched():
    out = assign_devices(tools(("a", "cpu", None), ("b", "cuda:1", 100)), lambda: [1000])
    assert out == {"a": "cpu", "b": "cuda:1"}


def test_assign_auto_spreads_by_free_memory():
    ts = tools(("a", "auto", 6000), ("b", "auto", 6000), ("c", "auto", 1000))
    out = assign_devices(ts, lambda: [10000, 8000])
    assert out == {"a": "cuda:0", "b": "cuda:1", "c": "cuda:0"}


def test_assign_auto_without_gpu_is_cpu():
    assert assign_devices(tools(("a", "auto", 5000)), lambda: None) == {"a": "cpu"}


def test_assign_auto_does_not_query_without_auto_tools():
    def boom():
        raise AssertionError("must not query")

    assert assign_devices(tools(("a", "cpu", None)), boom) == {"a": "cpu"}


def test_assign_auto_too_big_raises():
    with pytest.raises(LaunchError, match="a"):
        assign_devices(tools(("a", "auto", 9000)), lambda: [4000, 5000])


def test_worker_command_variants(tmp_path):
    cfg = tmp_path / "tools.yaml"
    default = ToolConfig(name="e", family="echo")
    cmd = worker_command(default, cfg, "cpu", port_file="/p", parent_pid=7)
    assert cmd[0] == sys.executable
    assert cmd[1:5] == ["-m", "hitool", "serve", "--config"]
    assert cmd[cmd.index("--tool") + 1] == "e"
    assert cmd[cmd.index("--device") + 1] == "cpu"
    assert cmd[cmd.index("--port-file") + 1] == "/p"
    assert cmd[cmd.index("--parent-pid") + 1] == "7"

    py = ToolConfig(name="s", family="sam3", python="/env/bin/python")
    assert worker_command(py, cfg, "cuda:0")[0] == "/env/bin/python"

    proj = ToolConfig(name="g", family="anygrasp", project="/proj")
    cmd = worker_command(proj, cfg, "cuda:1")
    assert cmd[:7] == ["uv", "run", "--frozen", "--project", "/proj", "python", "-m"]
    assert "--port-file" not in cmd


def test_gateway_command(tmp_path):
    cmd = gateway_command(tmp_path / "t.yaml", {"echo": "http://127.0.0.1:1"}, "stdio")
    assert cmd[:4] == [sys.executable, "-m", "hitool", "mcp"]
    assert "echo=http://127.0.0.1:1" in cmd
    assert cmd[cmd.index("--transport") + 1] == "stdio"
    assert "--host" not in cmd and "--port" not in cmd


def test_gateway_command_host_port_override(tmp_path):
    cmd = gateway_command(tmp_path / "t.yaml", {}, "http", host="0.0.0.0", port=9100)
    assert cmd[cmd.index("--host") + 1] == "0.0.0.0"
    assert cmd[cmd.index("--port") + 1] == "9100"


def test_gateway_command_server_name(tmp_path):
    cmd = gateway_command(tmp_path / "t.yaml", {"echo": "http://x:1"}, "stdio",
                          server_name="echo")
    assert cmd[cmd.index("--name") + 1] == "echo"
    plain = gateway_command(tmp_path / "t.yaml", {"echo": "http://x:1"}, "stdio")
    assert "--name" not in plain


def make_config(tmp_path, raw):
    path = tmp_path / "tools.yaml"
    cfg = parse_config(raw, base_dir=tmp_path)
    cfg.path = path
    return cfg


def test_profile_selection_and_plan(tmp_path):
    cfg = make_config(tmp_path, {
        "tools": [
            {"name": "a", "family": "echo"},
            {"name": "b", "family": "echo", "device": "auto", "gpu_memory_mb": 500},
            {"name": "c", "family": "echo"},
        ],
        "profiles": {"default": ["a"], "both": ["a", "b"]},
    })
    default = Launcher(cfg, gpu_free_mb=lambda: [1000])
    try:
        assert [t.name for t, _, _ in default.plan()] == ["a"]
    finally:
        default.stop()
    both = Launcher(cfg, profile="both", gpu_free_mb=lambda: [1000])
    try:
        plan = both.plan()
        assert [(t.name, dev) for t, dev, _ in plan] == [("a", "cpu"), ("b", "cuda:0")]
        assert all(Path(c[c.index("--config") + 1]) == cfg.path for _, _, c in plan)
    finally:
        both.stop()


def test_only_plan_starts_one_tool(tmp_path):
    cfg = make_config(tmp_path, {
        "tools": [{"name": "a", "family": "echo"}, {"name": "b", "family": "echo"}],
        "profiles": {"default": ["a", "b"]},
    })
    one = Launcher(cfg, only="b", gpu_free_mb=lambda: None)
    try:
        assert [t.name for t, _, _ in one.plan()] == ["b"]  # not the default profile
    finally:
        one.stop()
    unknown = Launcher(cfg, only="nope", gpu_free_mb=lambda: None)
    try:
        with pytest.raises(ConfigError):
            unknown.plan()
    finally:
        unknown.stop()


def test_launcher_needs_a_loaded_config():
    with pytest.raises(LaunchError):
        Launcher(parse_config({"tools": []}))


def test_failed_worker_is_reported_and_cleaned_up(tmp_path):
    # the config file does not exist, so `hitool serve` exits at once
    cfg = make_config(tmp_path, {
        "tools": [{"name": "a", "family": "echo"}],
        "gateway": {"output_dir": str(tmp_path / "out")},
    })
    launcher = Launcher(cfg, health_timeout=30)
    try:
        with pytest.raises(LaunchError, match="'a' exited"):
            launcher.start_workers()
        assert all(w.proc.poll() is not None for w in launcher.workers)
    finally:
        launcher.stop()


def test_stop_process_kills_sleeper():
    import subprocess

    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                            start_new_session=True)
    try:
        stop_process(proc, grace=5)
        assert proc.poll() is not None
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
