"""hitool install / fetch / status: manifests, names, placeholders, steps (no network)."""

from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path

import pytest

from hitool import cli
from hitool import install as inst

SHA = "a" * 40

BASIC = f"""
name = "demo"
tools = ["segment", "segment_points"]
families = ["sam3", "sam3_points"]
python = "3.11"
gpu = true
gpu_memory_mb = 4000

[[sources]]
name = "up"
url = "https://example.com/up.git"
commit = "{SHA}"
install = "path"
license = "MIT"

[[weights]]
name = "w"
repo_id = "org/model"
revision = "{SHA}"
allow_patterns = ["model.pt"]

[[build]]
name = "ext"
run = "{{python}} -c pass"
check = "test -d {{src:up}}"

[[manual]]
name = "license"
check = "test -f {{home}}/lic"
instructions = "put the license at {{home}}/lic"

[args]
root = "{{src:up}}"
checkpoint = "{{weights:w}}/model.pt"
size = 3
"""


def write_env(root: Path, name: str, text: str) -> Path:
    d = root / name / "env"
    d.mkdir(parents=True, exist_ok=True)
    (d / inst.MANIFEST).write_text(text, encoding="utf-8")
    return d


def other(name: str, tools: str = '["detect_grasps"]', families: str = '["anygrasp"]') -> str:
    return f'name = "{name}"\ntools = {tools}\nfamilies = {families}\npython = "3.10"\n'


# --------------------------------------------------------------------------- parsing


def test_parse_basic(tmp_path):
    m = inst.load_manifest(write_env(tmp_path, "demo", BASIC))
    assert m.tools == ["segment", "segment_points"]
    assert m.family_of("segment_points") == "sam3_points"
    assert m.gpu_memory_mb == {"segment": 4000, "segment_points": 4000}
    assert m.sources[0].install == "path" and m.sources[0].license == "MIT"
    assert m.weights[0].allow_patterns == ["model.pt"]
    assert m.build[0].check and m.manual[0].instructions


@pytest.mark.parametrize("change, message", [
    (('name = "demo"', 'name = "other"'), "family folder name"),
    ((f'commit = "{SHA}"', 'commit = "abc123"'), "40-character"),
    ((f'revision = "{SHA}"', 'revision = "main"'), "not the branch"),
    (('install = "path"', 'install = "copy"'), "install must be"),
    (('families = ["sam3", "sam3_points"]', 'families = ["sam3"]'), "one entry per tool"),
    (('python = "3.11"', 'python = "311"'), "python must be"),
    (('gpu = true', 'gpu = true\nbogus = 1'), "unknown key"),
    (('checkpoint = "{weights:w}/model.pt"', 'checkpoint = "{weights:nope}/m.pt"'),
     "names no"),
    (('gpu_memory_mb = 4000', 'gpu_memory_mb = { detect = 1 }'), "unknown tool"),
])
def test_parse_errors(tmp_path, change, message):
    text = BASIC.replace(*change)
    assert text != BASIC
    with pytest.raises(inst.InstallError, match=message):
        inst.load_manifest(write_env(tmp_path, "demo", text))


def test_url_weights_need_sha_and_relative_dest(tmp_path):
    base = other("u") + '[[weights]]\nname = "c"\nurl = "https://x/c.tar"\n'
    with pytest.raises(inst.InstallError, match="sha256 is required"):
        inst.load_manifest(write_env(tmp_path, "u", base + 'dest = "c.tar"\n'))
    bad = base + f'sha256 = "{"0" * 64}"\ndest = "../c.tar"\n'
    with pytest.raises(inst.InstallError, match="relative path"):
        inst.load_manifest(write_env(tmp_path, "u", bad))
    with pytest.raises(inst.InstallError, match="not both"):
        inst.load_manifest(write_env(tmp_path, "u", base + 'repo_id = "a/b"\n'))


def test_every_env_in_the_repo_parses():
    manifests = inst.all_manifests()
    assert manifests, "no families/*/env/hitool-env.toml found"
    for m in manifests:
        assert m.env_dir == inst.families_dir() / m.name / "env"
        if "uv" in m.envs:
            assert (m.env_dir / "pyproject.toml").is_file(), m.name
            assert (m.env_dir / "uv.lock").is_file(), m.name
        if "conda" in m.envs:
            assert (m.env_dir / "environment.yml").is_file(), m.name
    assert "anygrasp" in [m.name for m in manifests]
    assert len(inst.resolve([], manifests, all_=True)) == len(manifests)


def test_anygrasp_manifest():
    """conda only; gsnet.so, license and checkpoint all in args.sdk_dir; two manual steps."""
    m = next(m for m in inst.all_manifests() if m.name == "anygrasp")
    assert m.envs == ["conda"] and m.envs_note
    assert [s.name for s in m.sources] == ["anygrasp_sdk", "MinkowskiEngine", "graspnetAPI"]
    assert [b.name for b in m.build] == ["MinkowskiEngine", "pointnet2", "graspnetAPI",
                                         "gsnet.so"]
    assert all(b.check for b in m.build)
    assert [s.name for s in m.manual] == ["AnyGrasp license", "AnyGrasp checkpoint"]
    home = Path("/h")
    values = inst.placeholders(m, home, "conda")
    args = inst.fill_args(m.args, values)
    assert args == {"sdk_dir": "/h/weights/anygrasp",
                    "checkpoint": "/h/weights/anygrasp/checkpoint_detection.tar"}
    text = inst.fill(m.manual[0].instructions, values)
    assert "https://forms.gle/XVV3Eip8njTYJEBo6" in text
    assert "feature-id" in text and "/h/weights/anygrasp/license/" in text
    assert "/h/weights/anygrasp/checkpoint_detection.tar" in inst.fill(
        m.manual[1].instructions, values)
    for f in ("build_ext.sh", "gsnet_tool.py", "environment.yml"):
        assert (m.env_dir / f).is_file(), f


def test_envs_restricts_kind(tmp_path, monkeypatch, hub):
    text = BASIC.replace("gpu = true", 'gpu = true\nenvs = ["conda"]\nenvs_note = "no uv here."')
    m = inst.load_manifest(write_env(tmp_path, "demo", text))
    assert m.envs == ["conda"]
    rec = Recorder(monkeypatch)
    with pytest.raises(inst.InstallError, match="only --env conda, not --env uv. no uv here."):
        inst.install([m], tmp_path / "home", kind="uv", root=tmp_path)
    assert rec.ran == [] and hub.calls == []
    for bad in ('["pip"]', '["conda", "conda"]', "[]"):
        with pytest.raises(inst.InstallError, match="envs"):
            inst.load_manifest(write_env(tmp_path, "demo", BASIC.replace(
                "gpu = true", f"gpu = true\nenvs = {bad}")))
    status, _ = inst.status_lines(m, tmp_path / "home")
    assert not any("env uv" in line for line in status)


# --------------------------------------------------------------------------- names


@pytest.fixture
def three(tmp_path):
    write_env(tmp_path, "demo", BASIC)
    write_env(tmp_path, "anygrasp", other("anygrasp"))
    write_env(tmp_path, "graspgenx", other("graspgenx", families='["graspgenx"]'))
    return inst.all_manifests(tmp_path)


def test_resolve_by_env_and_tool(three):
    assert [m.name for m in inst.resolve(["segment_points"], three)] == ["demo"]
    assert [m.name for m in inst.resolve(["graspgenx", "demo"], three)] == ["demo",
                                                                          "graspgenx"]
    assert len(inst.resolve([], three, all_=True)) == 3


def test_resolve_ambiguous_tool_lists_envs(three):
    with pytest.raises(inst.InstallError, match="anygrasp, graspgenx"):
        inst.resolve(["detect_grasps"], three)


def test_resolve_through_config_family(three):
    got = inst.resolve(["detect_grasps"], three, config_tools={"detect_grasps": "graspgenx"})
    assert [m.name for m in got] == ["graspgenx"]


def test_resolve_unknown_and_empty(three):
    with pytest.raises(inst.UsageError, match="unknown tool or environment"):
        inst.resolve(["nope"], three)
    with pytest.raises(inst.UsageError, match="--all"):
        inst.resolve([], three)
    with pytest.raises(inst.UsageError, match="not both"):
        inst.resolve(["demo"], three, all_=True)


def test_home_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("HITOOL_HOME", str(tmp_path / "h"))
    assert inst.home_dir() == tmp_path / "h"
    assert inst.home_dir(tmp_path / "x") == tmp_path / "x"


# --------------------------------------------------------------------------- placeholders


def test_placeholders_and_shell_quoting(tmp_path):
    m = inst.load_manifest(write_env(tmp_path, "demo", BASIC))
    home = tmp_path / "my home"
    values = inst.placeholders(m, home, "conda")
    assert values["python"] == str(home / "conda" / "demo" / "bin" / "python")
    assert inst.fill("{src:up}", values) == str(home / "src" / "up")
    assert inst.fill("test -d {src:up}", values, shell=True) == f"test -d '{home}/src/up'"
    args = inst.fill_args(m.args, values)
    assert args == {"root": str(home / "src" / "up"),
                    "checkpoint": str(home / "weights" / "w" / "model.pt"), "size": 3}


def test_uv_venv_under_home(tmp_path, monkeypatch):
    m = inst.load_manifest(write_env(tmp_path, "demo", BASIC))
    home = tmp_path / "home"
    assert inst.env_python(m, home, "uv") == home / "venvs" / "demo" / "bin" / "python"
    seen = {}
    monkeypatch.setattr(inst, "find_exe", lambda name: name)
    monkeypatch.setattr(inst, "run", lambda cmd, step, cwd=None, env=None: seen.update(
        cmd=cmd, venv=env["UV_PROJECT_ENVIRONMENT"]))
    (m.env_dir / "uv.lock").write_text("")
    inst.build_uv(m, home)
    assert seen == {"cmd": ["uv", "sync", "--frozen", "--project", str(m.env_dir)],
                    "venv": str(home / "venvs" / "demo")}


def test_checkout_root_and_repo_root(monkeypatch):
    assert inst.checkout_root() == Path(inst.__file__).resolve().parents[2]
    monkeypatch.setattr(inst, "checkout_root", lambda: None)
    with pytest.raises(inst.InstallError, match="source checkout"):
        inst.repo_root()


# --------------------------------------------------------------------------- weights


class FakeHub:
    """Stands in for huggingface_hub: records snapshot_download calls."""

    def __init__(self, token=None):
        self.calls = []
        self._token = token

        class Utils:
            class GatedRepoError(Exception):
                pass

            class RevisionNotFoundError(Exception):
                pass

            class RepositoryNotFoundError(Exception):
                pass

        self.utils = Utils

    def snapshot_download(self, **kw):
        self.calls.append(kw)
        Path(kw["local_dir"], "model.pt").write_bytes(b"x")
        return kw["local_dir"]

    def get_token(self):
        return self._token


@pytest.fixture
def hub(monkeypatch):
    fake = FakeHub(token="hf_secret")
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    return fake


def test_hf_weights_download_once(tmp_path, hub):
    m = inst.load_manifest(write_env(tmp_path, "demo", BASIC))
    home = tmp_path / "home"
    inst.fetch_weights(m.weights[0], home)
    inst.fetch_weights(m.weights[0], home)
    assert len(hub.calls) == 1
    call = hub.calls[0]
    assert call["revision"] == SHA and call["allow_patterns"] == ["model.pt"]
    assert call["token"] == "hf_secret"
    assert inst.weights_ready(m.weights[0], home)


def test_changed_pin_downloads_again(tmp_path, hub):
    m = inst.load_manifest(write_env(tmp_path, "demo", BASIC))
    home = tmp_path / "home"
    inst.fetch_weights(m.weights[0], home)
    m.weights[0].revision = "b" * 40
    assert not inst.weights_ready(m.weights[0], home)
    inst.fetch_weights(m.weights[0], home)
    assert len(hub.calls) == 2


def test_gated_without_token(tmp_path, monkeypatch):
    fake = FakeHub(token=None)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    text = BASIC.replace('allow_patterns = ["model.pt"]', 'allow_patterns = ["model.pt"]\n'
                         'gated = true')
    m = inst.load_manifest(write_env(tmp_path, "demo", text))
    with pytest.raises(inst.InstallError, match="request access|Request access"):
        inst.fetch_weights(m.weights[0], tmp_path / "home")
    assert not fake.calls


def test_mirror_never_gets_the_token(tmp_path, hub, monkeypatch):
    monkeypatch.setenv("HF_ENDPOINT", "https://mirror.example.com")
    good = hashlib.sha256(b"x").hexdigest()
    monkeypatch.setattr(inst, "lfs_hashes", lambda w: {"model.pt": good})
    m = inst.load_manifest(write_env(tmp_path, "demo", BASIC))
    inst.fetch_weights(m.weights[0], tmp_path / "home")
    assert hub.calls[0]["token"] is False
    assert inst.weights_ready(m.weights[0], tmp_path / "home")


def test_mirror_file_with_wrong_sha_is_deleted(tmp_path, hub, monkeypatch):
    monkeypatch.setenv("HF_ENDPOINT", "https://mirror.example.com")
    monkeypatch.setattr(inst, "lfs_hashes", lambda w: {"model.pt": "0" * 64})
    m = inst.load_manifest(write_env(tmp_path, "demo", BASIC))
    home = tmp_path / "home"
    with pytest.raises(inst.InstallError, match="huggingface.co says"):
        inst.fetch_weights(m.weights[0], home)
    assert not (home / "weights" / "w" / "model.pt").exists()
    assert not inst.weights_ready(m.weights[0], home)


def test_mirror_refuses_gated(tmp_path, hub, monkeypatch):
    monkeypatch.setenv("HF_ENDPOINT", "https://mirror.example.com/")
    text = BASIC.replace('allow_patterns = ["model.pt"]', 'allow_patterns = ["model.pt"]\n'
                         'gated = true')
    m = inst.load_manifest(write_env(tmp_path, "demo", text))
    with pytest.raises(inst.InstallError, match="only from huggingface.co"):
        inst.fetch_weights(m.weights[0], tmp_path / "home")
    assert not hub.calls


def url_env(tmp_path, data: bytes, sha: str | None = None):
    sha = sha or hashlib.sha256(data).hexdigest()
    text = other("u") + (f'[[weights]]\nname = "c"\nurl = "https://x/c.tar"\n'
                         f'sha256 = "{sha}"\ndest = "sub/c.tar"\n')
    return inst.load_manifest(write_env(tmp_path, "u", text))


def test_url_weights_verified(tmp_path, monkeypatch):
    data = b"checkpoint bytes"
    monkeypatch.setattr(inst, "urlopen", lambda url: io.BytesIO(data))
    m = url_env(tmp_path, data)
    home = tmp_path / "home"
    inst.fetch_weights(m.weights[0], home)
    assert (home / "weights" / "c" / "sub" / "c.tar").read_bytes() == data
    assert inst.weights_ready(m.weights[0], home)


def test_url_sha_mismatch_keeps_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(inst, "urlopen", lambda url: io.BytesIO(b"tampered"))
    m = url_env(tmp_path, b"x", sha="0" * 64)
    home = tmp_path / "home"
    with pytest.raises(inst.InstallError, match="sha256 mismatch"):
        inst.fetch_weights(m.weights[0], home)
    assert not list((home / "weights" / "c").rglob("c.tar*"))


# --------------------------------------------------------------------------- steps


class Recorder:
    """Replaces inst.run / inst.passes; ``ok`` decides which checks pass."""

    def __init__(self, monkeypatch, ok=lambda cmd: False):
        self.ran: list[str] = []
        self.ok = ok
        monkeypatch.setattr(inst, "run", lambda cmd, step, **kw: self.ran.append(
            inst._cmd_text(cmd)))
        monkeypatch.setattr(inst, "passes", lambda cmd, **kw: self.ok(inst._cmd_text(cmd)))
        monkeypatch.setattr(inst, "find_exe", lambda kind: kind)


def test_build_skipped_when_check_passes(tmp_path, monkeypatch):
    m = inst.load_manifest(write_env(tmp_path, "demo", BASIC))
    rec = Recorder(monkeypatch, ok=lambda cmd: cmd.startswith("test -d"))
    inst.run_builds(m, tmp_path / "home", "uv")
    assert rec.ran == []


def test_build_runs_and_must_pass_check(tmp_path, monkeypatch):
    m = inst.load_manifest(write_env(tmp_path, "demo", BASIC))
    rec = Recorder(monkeypatch)
    with pytest.raises(inst.InstallError, match="check still fails"):
        inst.run_builds(m, tmp_path / "home", "uv")
    assert len(rec.ran) == 1 and rec.ran[0].endswith("-c pass")


def test_source_clone_then_skip(tmp_path, monkeypatch):
    m = inst.load_manifest(write_env(tmp_path, "demo", BASIC))
    home = tmp_path / "home"
    rec = Recorder(monkeypatch)

    def fake_run(cmd, step, **kw):
        rec.ran.append(inst._cmd_text(cmd))
        if cmd[1] == "clone":
            Path(cmd[3], ".git").mkdir(parents=True)

    monkeypatch.setattr(inst, "run", fake_run)
    monkeypatch.setattr(inst, "output", lambda cmd, **kw: SHA if "rev-parse" in cmd else "")
    monkeypatch.setattr(inst, "source_head", lambda path: None)
    inst.fetch_source(m.sources[0], home)
    assert any(" clone " in c for c in rec.ran) and any("checkout" in c for c in rec.ran)
    assert (home / "src" / "up").is_dir() and not (home / "src" / "up.partial").exists()
    rec.ran.clear()
    monkeypatch.setattr(inst, "source_head", lambda path: SHA)
    inst.fetch_source(m.sources[0], home)
    assert rec.ran == []


def test_source_with_local_changes_is_not_touched(tmp_path, monkeypatch):
    m = inst.load_manifest(write_env(tmp_path, "demo", BASIC))
    home = tmp_path / "home"
    (home / "src" / "up").mkdir(parents=True)
    rec = Recorder(monkeypatch)
    monkeypatch.setattr(inst, "source_head", lambda path: "b" * 40)
    monkeypatch.setattr(inst, "output", lambda cmd, **kw: " M file.py")
    with pytest.raises(inst.InstallError, match="local changes"):
        inst.fetch_source(m.sources[0], home)
    assert rec.ran == []


def test_install_reports_unmet_manual_step(tmp_path, monkeypatch, hub, capsys):
    m = inst.load_manifest(write_env(tmp_path, "demo", BASIC))
    (m.env_dir / "uv.lock").write_text("")
    home = tmp_path / "home"
    Recorder(monkeypatch, ok=lambda cmd: cmd.startswith("test -d"))
    monkeypatch.setattr(inst, "fetch_source", lambda src, home: None)
    monkeypatch.setattr(inst, "link_source", lambda *a: None)
    code = inst.install([m], home, kind="uv", root=tmp_path)
    assert code == inst.EXIT_FAIL == 1  # only a person's step is left: still not ready
    out = capsys.readouterr()
    assert "put the license at" in out.err
    assert "family: sam3_points" in out.out


def test_snippet(tmp_path):
    m = inst.load_manifest(write_env(tmp_path, "demo", BASIC))
    home = tmp_path / "home"
    import yaml

    uv = yaml.safe_load(inst.snippet(m, home, "uv"))
    first = uv["tools"][0]
    assert first == {"name": "segment", "family": "sam3",
                     "python": str(home / "venvs" / "demo" / "bin" / "python"),
                     "device": "auto", "gpu_memory_mb": 4000,
                     "args": {"root": str(home / "src" / "up"),
                              "checkpoint": str(home / "weights" / "w" / "model.pt"),
                              "size": 3}}
    conda = yaml.safe_load(inst.snippet(m, home, "conda"))
    assert conda["tools"][1]["python"] == str(home / "conda" / "demo" / "bin" / "python")


# --------------------------------------------------------------------------- CLI


def test_cli_install_wiring(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(inst, "all_manifests", lambda: ["m"])
    monkeypatch.setattr(inst, "resolve", lambda names, ms, all_=False, config_tools=None:
                        seen.update(names=names, all=all_) or ["m"])
    monkeypatch.setattr(inst, "install", lambda ms, home, kind, weights:
                        seen.update(kind=kind, weights=weights, home=home) or 0)
    assert cli.main(["install", "sam3", "--env", "conda", "--no-weights",
                     "--home", str(tmp_path)]) == 0
    assert seen == {"names": ["sam3"], "all": False, "kind": "conda", "weights": False,
                    "home": tmp_path}


def test_cli_install_error_exit_1(monkeypatch, capsys):
    def boom():
        raise inst.InstallError("no envs")

    monkeypatch.setattr(inst, "all_manifests", boom)
    assert cli.main(["install", "x"]) == 1
    assert "hitool install: no envs" in capsys.readouterr().err


def test_cli_install_bad_argument_exit_2(monkeypatch, capsys, tmp_path):
    write_env(tmp_path, "demo", BASIC)
    real = inst.all_manifests
    monkeypatch.setattr(inst, "all_manifests", lambda root=None: real(tmp_path))
    assert cli.main(["install", "nope"]) == inst.EXIT_USAGE == 2
    assert "unknown tool or environment" in capsys.readouterr().err
    assert cli.main(["fetch", "demo", "--all"]) == 2
    assert cli.main(["status", "nope"]) == 2
    (tmp_path / "bad.yaml").write_text("tools: 3\n")
    assert cli.main(["install", "demo", "--config", str(tmp_path / "bad.yaml")]) == 2


def test_cli_status_and_fetch(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(inst, "all_manifests", lambda: ["a", "b"])
    monkeypatch.setattr(inst, "status", lambda ms, home: calls.append(("status", ms)) or 0)
    monkeypatch.setattr(inst, "fetch", lambda ms, home: calls.append(("fetch", ms)) or 0)
    monkeypatch.setattr(inst, "resolve", lambda names, ms, **kw: ms)
    assert cli.main(["status"]) == 0
    assert cli.main(["fetch", "--all"]) == 0
    assert calls == [("status", ["a", "b"]), ("fetch", ["a", "b"])]


def test_stamp_is_json(tmp_path, hub):
    m = inst.load_manifest(write_env(tmp_path, "demo", BASIC))
    inst.fetch_weights(m.weights[0], tmp_path / "home")
    stamp = json.loads((tmp_path / "home" / "weights" / "w" / inst.WEIGHTS_STAMP).read_text())
    assert stamp["revision"] == SHA
