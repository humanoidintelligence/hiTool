"""CLI flags: ``--host`` / ``--port`` on ``up`` and ``mcp`` override the gateway config."""

import pytest

from hitool import cli


def write_config(tmp_path):
    path = tmp_path / "tools.yaml"
    path.write_text(
        "tools:\n"
        "  - {name: echo, family: echo}\n"
        "gateway: {transport: http, host: 127.0.0.1, port: 8765, output_dir: out}\n"
    )
    return path


@pytest.fixture
def fake_gateway(monkeypatch):
    pytest.importorskip("mcp")
    from hitool import gateway as server

    seen = {}

    class FakeGateway:
        def __init__(self, workers, output_dir):
            seen["workers"] = workers

    def fake_build(gw, name=None):
        seen["name"] = name
        return "server"

    monkeypatch.setattr(server, "Gateway", FakeGateway)
    monkeypatch.setattr(server, "build_server", fake_build)
    monkeypatch.setattr(server, "run_http",
                        lambda srv, host, port: seen.update(host=host, port=port))
    return seen


def test_mcp_uses_config_host_port_by_default(tmp_path, fake_gateway):
    cfg = write_config(tmp_path)
    assert cli.main(["mcp", "--config", str(cfg), "--worker", "echo=http://x:1"]) == 0
    assert (fake_gateway["host"], fake_gateway["port"]) == ("127.0.0.1", 8765)


def test_mcp_host_port_flags_override_config(tmp_path, fake_gateway):
    cfg = write_config(tmp_path)
    argv = ["mcp", "--config", str(cfg), "--worker", "echo=http://x:1",
            "--host", "0.0.0.0", "--port", "9100"]
    assert cli.main(argv) == 0
    assert (fake_gateway["host"], fake_gateway["port"]) == ("0.0.0.0", 9100)


def test_mcp_name_sets_server_name(tmp_path, fake_gateway):
    cfg = write_config(tmp_path)
    assert cli.main(["mcp", "--config", str(cfg), "--worker", "echo=http://x:1",
                     "--name", "echo"]) == 0
    assert fake_gateway["name"] == "echo"


def test_up_tool_passes_only_to_launcher(tmp_path, monkeypatch):
    from hitool import launch

    seen = {}
    monkeypatch.setattr(launch.Launcher, "run",
                        lambda self, transport=None, host=None, port=None: 0)
    orig_init = launch.Launcher.__init__

    def spy_init(self, *a, **k):
        seen["only"] = k.get("only")
        orig_init(self, *a, **k)

    monkeypatch.setattr(launch.Launcher, "__init__", spy_init)
    cfg = write_config(tmp_path)
    assert cli.main(["up", "--config", str(cfg), "--tool", "echo"]) == 0
    assert seen["only"] == "echo"


def test_up_rejects_profile_and_tool_together(tmp_path, capsys):
    cfg = write_config(tmp_path)
    with pytest.raises(SystemExit):
        cli.main(["up", "--config", str(cfg), "--profile", "default", "--tool", "echo"])


def test_bad_port_is_rejected(tmp_path, capsys):
    cfg = write_config(tmp_path)
    assert cli.main(["up", "--config", str(cfg), "--port", "70000"]) == 2
    assert "--port" in capsys.readouterr().err


def test_up_passes_host_port_to_launcher(tmp_path, monkeypatch):
    from hitool import launch

    seen = {}

    def fake_run(self, transport=None, host=None, port=None):
        seen.update(transport=transport, host=host, port=port)
        return 0

    monkeypatch.setattr(launch.Launcher, "run", fake_run)
    cfg = write_config(tmp_path)
    argv = ["up", "--config", str(cfg), "--transport", "http", "--port", "9101"]
    assert cli.main(argv) == 0
    assert seen == {"transport": "http", "host": None, "port": 9101}
