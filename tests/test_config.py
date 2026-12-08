import pytest

from hitool.config import ConfigError, load_config, parse_config

YAML = """
tools:
  - name: echo
    family: echo
    args: {inline_max: 4}
  - name: seg
    family: echo
    project: envs/seg
    device: auto
    gpu_memory_mb: 6000
    weights_revision: abc123
    max_concurrency: 2
  - name: grasp
    family: echo
    python: bin/python
profiles:
  default: [echo]
  full: [echo, seg, grasp]
gateway:
  transport: http
  port: 9000
  output_dir: out
"""


def test_load_config(tmp_path):
    path = tmp_path / "tools.yaml"
    path.write_text(YAML)
    cfg = load_config(path)
    assert cfg.path == path.resolve()
    assert [t.name for t in cfg.tools] == ["echo", "seg", "grasp"]
    echo = cfg.tool("echo")
    assert echo.args == {"inline_max": 4}
    assert echo.device == "cpu" and echo.port == 0 and echo.max_concurrency == 1
    seg = cfg.tool("seg")
    assert seg.project == str((tmp_path / "envs/seg").resolve())
    assert seg.device == "auto" and seg.gpu_memory_mb == 6000
    assert seg.weights_revision == "abc123" and seg.max_concurrency == 2
    assert cfg.tool("grasp").python == str((tmp_path / "bin/python").resolve())
    assert cfg.gateway.transport == "http" and cfg.gateway.port == 9000
    assert cfg.gateway.output_dir == str((tmp_path / "out").resolve())


def test_profiles(tmp_path):
    cfg = parse_config({
        "tools": [{"name": "a", "family": "echo"}, {"name": "b", "family": "echo"}],
        "profiles": {"default": ["a"], "full": ["a", "b"]},
    })
    assert [t.name for t in cfg.select()] == ["a"]
    assert [t.name for t in cfg.select("full")] == ["a", "b"]
    with pytest.raises(ConfigError):
        cfg.select("nope")
    no_default = parse_config({"tools": [{"name": "a", "family": "echo"}]})
    assert [t.name for t in no_default.select()] == ["a"]


def test_bare_python_name_not_resolved(tmp_path):
    cfg = parse_config({"tools": [{"name": "a", "family": "echo", "python": "python3"}]},
                       base_dir=tmp_path)
    assert cfg.tool("a").python == "python3"


@pytest.mark.parametrize("raw, msg", [
    ({"tools": [{"name": "a", "family": "echo"}, {"name": "a", "family": "echo"}]}, "duplicate"),
    ({"tools": [{"name": "a", "family": "echo", "python": "p", "project": "d"}]}, "either"),
    ({"tools": [{"name": "a", "family": "echo"}], "profiles": {"x": ["b"]}}, "unknown tool"),
    ({"tools": [{"name": "a"}]}, "family is required"),
    ({"tools": [{"name": "a", "family": "echo", "colour": 1}]}, "unknown key"),
    ({"tools": [{"name": "a", "family": "echo", "device": "gpu"}]}, "device"),
    ({"tools": [{"name": "a", "family": "echo", "max_concurrency": 0}]}, "max_concurrency"),
    ({"tools": [{"name": "a", "family": "echo", "port": 70000}]}, "port"),
    ({"tools": [{"name": "a b", "family": "echo"}]}, "name"),
    ({"gateway": {"transport": "sse"}}, "transport"),
    ({"extra": 1}, "unknown key"),
    ([1, 2], "mapping"),
])
def test_validation(raw, msg):
    with pytest.raises(ConfigError, match=msg):
        parse_config(raw)


def test_invalid_yaml(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("tools: [\n")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config(path)
