"""hitool setup: host checks, selection, plans, statuses, exit codes, schema 1 JSON,
--yes (no network, no installs)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hitool import cli
from hitool import install as inst
from hitool import setup as st
from hitool.config import parse_config

SHA = "b" * 40


def write_env(root: Path, name: str, text: str) -> Path:
    d = root / name / "env"
    d.mkdir(parents=True, exist_ok=True)
    (d / inst.MANIFEST).write_text(text, encoding="utf-8")
    (d / "uv.lock").write_text("")
    (d / "environment.yml").write_text("name: x\n")
    return d


GATED = f"""
name = "seg"
tools = ["segment"]
families = ["sam3"]
python = "3.12"
gpu = true
cuda = "12.8"

[[weights]]
name = "w"
repo_id = "org/gated"
revision = "{SHA}"
gated = true
license = "Custom"
"""

SYSTEM = f"""
name = "grasp"
tools = ["detect_grasps"]
families = ["anygrasp"]
python = "3.10"
gpu = true
envs = ["conda"]

[[sources]]
name = "sdk"
url = "https://example.com/sdk.git"
commit = "{SHA}"

[[system]]
name = "gcc <= 12"
check = "test -n \\"$HITOOL_FAKE_GCC\\""
instructions = "sudo apt install gcc-10 g++-10"

[[manual]]
name = "license"
check = "test -f {{home}}/lic"
instructions = "put the license at {{home}}/lic"
"""


def host(**kw) -> st.Host:
    base = {"gpus": [st.Gpu(0, "GPU", 24000, 20000)], "driver": "580", "cuda": "13.0",
                "programs": {"uv": "/bin/uv", "conda": "/bin/conda", "git": "/bin/git"},
                "disk_free_gb": 100.0, "hf_token": True, "hf_hub": True}
    base.update(kw)
    return st.Host(**base)


@pytest.fixture
def envs(tmp_path, monkeypatch):
    """Two manifests; env_ready / passes / git are faked so nothing runs."""
    write_env(tmp_path, "seg", GATED)
    write_env(tmp_path, "grasp", SYSTEM)
    monkeypatch.setattr(inst, "env_ready", lambda m, home, kind: False)
    monkeypatch.setattr(inst, "source_head", lambda path: None)
    return inst.all_manifests(tmp_path)


def by_name(ms, name):
    return next(m for m in ms if m.name == name)


# --------------------------------------------------------------------------- manifest


def test_manifest_cuda_and_system(envs):
    seg, grasp = by_name(envs, "seg"), by_name(envs, "grasp")
    assert seg.cuda == "12.8" and grasp.cuda is None
    assert grasp.system[0].name == "gcc <= 12"


def test_manifest_cuda_must_be_a_version(tmp_path):
    with pytest.raises(inst.InstallError, match="cuda must be"):
        inst.load_manifest(write_env(tmp_path, "seg", GATED.replace('"12.8"', '"12"')))


def test_every_repo_gpu_env_has_cuda():
    for m in inst.all_manifests():
        assert m.cuda, m.name
    grasp = by_name(inst.all_manifests(), "anygrasp")
    assert [s.name for s in grasp.system] == ["gcc <= 12"]


def test_install_stops_before_anything_on_unmet_system(envs, tmp_path, monkeypatch):
    monkeypatch.delenv("HITOOL_FAKE_GCC", raising=False)
    called = []
    monkeypatch.setattr(inst, "fetch_source", lambda *a: called.append("fetch"))
    with pytest.raises(inst.InstallError, match="sudo apt install gcc-10"):
        inst.install([by_name(envs, "grasp")], tmp_path / "home", kind="conda")
    assert called == []


def test_status_lists_system(envs, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("HITOOL_FAKE_GCC", raising=False)
    lines, good = inst.status_lines(by_name(envs, "grasp"), tmp_path / "home")
    assert not good
    assert any("system gcc <= 12" in x and "MISSING" in x for x in lines)


# --------------------------------------------------------------------------- host


def test_query_gpus(monkeypatch):
    monkeypatch.setattr(st.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    outputs = {
        True: "0, NVIDIA RTX, 580.1, 24564, 19023\n1, NVIDIA RTX, 580.1, 24564, 23401\n",
        False: "| NVIDIA-SMI 580.1   Driver Version: 580.1   CUDA Version: 13.0 |",
    }
    gpus, driver, cuda = st.query_gpus(lambda argv: outputs[len(argv) > 1])
    assert [g.memory_free_mb for g in gpus] == [19023, 23401]
    assert driver == "580.1" and cuda == "13.0"


def test_query_gpus_without_nvidia_smi(monkeypatch):
    monkeypatch.setattr(st.shutil, "which", lambda name: None)
    assert st.query_gpus() == ([], None, None)


def test_version_compare():
    assert st._version("12.10") > st._version("12.8")


# --------------------------------------------------------------------------- selection


CONFIG = {
    "tools": [{"name": "plan_path", "family": "plan_path"},
              {"name": "segment", "family": "sam3"},
              {"name": "detect_grasps", "family": "anygrasp"}],
    "profiles": {"default": ["plan_path", "segment"], "grasp": ["segment", "detect_grasps"]},
}


def test_select_profile_and_builtin(envs):
    cfg = parse_config(CONFIG)
    sel = st.select([], envs, config=cfg)
    assert [m.name for m in sel.manifests] == ["seg"] and sel.builtin == ["plan_path"]
    assert [(r.target, r.kind) for r in sel.requests] == [("default", "profile")]
    sel = st.select([], envs, config=cfg, profile="grasp")
    assert [m.name for m in sel.manifests] == ["grasp", "seg"] and sel.builtin == []
    assert sel.requests[0].target == "grasp"


def test_select_one_target_per_name(envs):
    sel = st.select(["segment", "seg", "grasp"], envs)
    assert [(r.target, r.kind, r.envs) for r in sel.requests] == [
        ("segment", "tool", ["seg"]), ("seg", "env", ["seg"]), ("grasp", "env", ["grasp"])]
    assert [m.name for m in sel.manifests] == ["grasp", "seg"]  # each environment once


def test_select_all_is_one_target(envs):
    sel = st.select([], envs, all_=True)
    assert [(r.target, r.kind) for r in sel.requests] == [("--all", "all")]
    with pytest.raises(inst.UsageError, match="not both"):
        st.select(["seg"], envs, all_=True)


def test_select_names_through_config_family(envs):
    sel = st.select(["detect_grasps"], envs, config=parse_config(CONFIG))
    assert [m.name for m in sel.manifests] == ["grasp"]
    sel = st.select(["plan_path"], envs, config=parse_config(CONFIG))
    assert sel.manifests == [] and sel.builtin == ["plan_path"]


def test_select_bad_arguments_are_usage_errors(envs):
    with pytest.raises(inst.UsageError, match="not both"):
        st.select(["segment"], envs, config=parse_config(CONFIG), profile="grasp")
    with pytest.raises(inst.UsageError, match="unknown tool"):
        st.select(["nope"], envs)
    with pytest.raises(inst.UsageError, match="name a tool"):
        st.select([], envs)


def test_pick_kind(envs, tmp_path, monkeypatch):
    seg, grasp = by_name(envs, "seg"), by_name(envs, "grasp")
    home = tmp_path / "home"
    assert st.pick_kind(seg, home, host()) == "uv"
    assert st.pick_kind(seg, home, host(programs={"uv": None, "conda": "/c"})) == "conda"
    assert st.pick_kind(grasp, home, host()) == "conda"
    monkeypatch.setattr(inst, "env_ready", lambda m, h, kind: kind == "conda")
    assert st.pick_kind(seg, home, host()) == "conda"
    with pytest.raises(inst.UsageError, match="supports only"):
        st.pick_kind(grasp, home, host(), "uv")


# --------------------------------------------------------------------------- plans


def items(p, kind=None):
    return [i for i in p.items if kind is None or i.kind == kind]


def test_item_fields_and_statuses_are_schema_1(envs, tmp_path):
    p = st.plan_env(by_name(envs, "seg"), tmp_path / "home", "uv", host())
    for i in p.items:
        d = i.to_dict()
        assert {"kind", "name", "required", "status"} <= set(d)
        assert d["status"] in st.STATUSES
        assert "type" not in d and "action" not in d and "ready" not in d
    w = items(p, "weights")[0].to_dict()
    assert w["status"] == "missing" and w["auto"] and w["gated"] and w["license"] == "Custom"
    assert w["how"].startswith("download huggingface.co/org/gated@")


def test_plan_gated_without_token_blocks(envs, tmp_path):
    p = st.plan_env(by_name(envs, "seg"), tmp_path / "home", "uv", host(hf_token=False))
    access = items(p, "access")
    assert access and access[0].status == "missing" and not access[0].auto
    assert "hf auth login" in access[0].how
    assert p.blockers == ["w access"]
    assert items(p, "weights")[0].blocked_by == ["w access"]
    assert items(p, "env")[0].blocked_by == ["w access"]


def test_plan_mirror_blocks_gated(envs, tmp_path):
    p = st.plan_env(by_name(envs, "seg"), tmp_path / "home", "uv",
                    host(hf_endpoint="https://mirror.example"))
    assert any("HF_ENDPOINT" in i.how for i in items(p, "access"))


def test_plan_cuda_and_gpu_items_are_optional(envs, tmp_path):
    seg = by_name(envs, "seg")
    p = st.plan_env(seg, tmp_path / "home", "uv", host(cuda="12.4"))
    cuda = next(i for i in p.items if i.name == "cuda >= 12.8")
    assert cuda.status == "missing" and not cuda.required and "supports up to CUDA 12.4" in cuda.how
    assert p.blockers == []  # an old driver does not stop the install
    assert next(i for i in st.plan_env(seg, tmp_path / "home", "uv", host()).items
                if i.name == "cuda >= 12.8").status == "ok"
    assert next(i for i in st.plan_env(seg, tmp_path / "home", "uv", host(cuda=None)).items
                if i.name == "cuda >= 12.8").status == "unknown"
    p = st.plan_env(seg, tmp_path / "home", "uv", host(gpus=[]))
    gpu = next(i for i in p.items if i.name == "nvidia gpu")
    assert gpu.status == "missing" and not gpu.required
    assert p.ready("dry_run")  # optional items never make a target not ready


def test_plan_missing_program_only_when_needed(envs, tmp_path, monkeypatch):
    grasp = by_name(envs, "grasp")
    monkeypatch.setenv("HITOOL_FAKE_GCC", "1")
    p = st.plan_env(grasp, tmp_path / "home", "conda", host(programs={"conda": None,
                                                                      "git": None}))
    assert set(p.blockers) == {"conda", "git"}
    assert all(i.how for i in items(p, "system") if i.status == "missing")
    monkeypatch.setattr(inst, "env_ready", lambda m, h, kind: True)
    monkeypatch.setattr(inst, "source_ready", lambda src, h: True)
    monkeypatch.setattr(inst, "passes", lambda *a, **kw: True)
    p = st.plan_env(grasp, tmp_path / "home", "conda", host(programs={"conda": None,
                                                                      "git": None}))
    assert p.blockers == [] and p.ready()


def test_plan_system_blocks_with_blocked_by(envs, tmp_path, monkeypatch):
    monkeypatch.delenv("HITOOL_FAKE_GCC", raising=False)
    p = st.plan_env(by_name(envs, "grasp"), tmp_path / "home", "conda", host())
    gcc = next(i for i in p.items if i.name == "gcc <= 12")
    assert gcc.status == "missing" and not gcc.auto and "sudo apt install gcc-10" in gcc.how
    assert items(p, "source")[0].blocked_by == ["gcc <= 12"]
    manual = items(p, "manual")[0]
    assert manual.status == "missing" and manual.how and not manual.blocked_by


def test_ready_and_exit_codes(envs, tmp_path, monkeypatch):
    grasp = by_name(envs, "grasp")
    home = tmp_path / "home"
    monkeypatch.setenv("HITOOL_FAKE_GCC", "1")
    monkeypatch.setattr(inst, "env_ready", lambda m, h, kind: True)
    monkeypatch.setattr(inst, "source_ready", lambda src, h: True)
    p = st.plan_env(grasp, home, "conda", host())
    assert st.exit_code([p]) == st.EXIT_FAIL == 1  # only the license is left: 1, not 3
    assert not p.ready("dry_run")  # a person's step is not "one apply away"
    home.mkdir()
    (home / "lic").write_text("x")
    assert st.exit_code([st.plan_env(grasp, home, "conda", host())]) == st.EXIT_OK
    monkeypatch.setattr(inst, "source_ready", lambda src, h: False)
    p = st.plan_env(grasp, home, "conda", host())
    assert st.exit_code([p]) == st.EXIT_FAIL
    assert p.ready("dry_run") and st.exit_code([p], "dry_run") == st.EXIT_OK  # auto, unblocked


# --------------------------------------------------------------------------- command


def run_setup(envs, tmp_path, names, capsys, **kw):
    sel = st.select(names, envs)
    code = st.setup(sel, tmp_path / "home", host=kw.pop("host_", host()), **kw)
    return code, capsys.readouterr()


def test_check_text(envs, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("HITOOL_FAKE_GCC", raising=False)
    code, out = run_setup(envs, tmp_path, ["grasp"], capsys, mode="check")
    assert code == st.EXIT_FAIL
    assert "grasp (conda)  detect_grasps  -> not ready" in out.out
    assert "sudo apt install gcc-10" in out.out
    assert "next:" in out.out


def test_dry_run_lists_actions_and_changes_nothing(envs, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(inst, "install", lambda *a, **kw: pytest.fail("installed"))
    code, out = run_setup(envs, tmp_path, ["seg"], capsys, mode="dry_run")
    assert code == 0  # everything left is automatic and unblocked
    assert "download huggingface.co/org/gated@" in out.out
    assert "uv sync --frozen --project" in out.out
    assert not (tmp_path / "home").exists()


def test_dry_run_exit_follows_ready(envs, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("HITOOL_FAKE_GCC", raising=False)
    code, out = run_setup(envs, tmp_path, ["grasp"], capsys, mode="dry_run", as_json=True)
    data = json.loads(out.out)
    assert code == 1 and data["mode"] == "dry_run" and not data["ready"]
    assert data["targets"][0]["commands"] == []  # blocked: nothing would run
    assert "waits for: gcc <= 12" in run_setup(envs, tmp_path, ["grasp"], capsys,
                                               mode="dry_run")[1].out


def test_json_schema_1(envs, tmp_path, capsys):
    code, out = run_setup(envs, tmp_path, ["segment", "seg"], capsys, mode="check",
                          as_json=True)
    data = json.loads(out.out)
    assert {"tool", "schema", "mode", "ready", "targets"} <= set(data)
    assert data["tool"] == "hitool setup" and data["schema"] == 1 and data["mode"] == "check"
    assert data["ready"] is False and code == st.EXIT_FAIL
    assert "exit" not in data
    assert [(t["target"], t["kind"]) for t in data["targets"]] == [("segment", "tool"),
                                                                    ("seg", "env")]
    t = data["targets"][0]
    assert {"target", "kind", "ready", "items", "commands", "notes"} <= set(t)
    assert t["commands"] == [["hitool", "install", "seg", "--env", "uv"]]
    assert {i["kind"] for i in t["items"]} == {"system", "weights", "env"}
    assert all(i["status"] in st.STATUSES for i in t["items"])
    # Every item says whether setup can do it; a person's step is missing, auto false.
    assert all(isinstance(i["auto"], bool) for i in t["items"])
    assert all(i["auto"] or i["status"] != "missing" or i.get("how") for i in t["items"])
    # Extensions stay: host, next, envs, tools.
    assert data["host"]["gpus"][0]["memory_free_mb"] == 20000
    assert data["next"] == ["hitool setup seg"]
    assert data["tools"] == [{"name": "segment", "env": "seg", "ready": False}]
    assert [e["name"] for e in data["envs"]] == ["seg"]  # one environment, asked twice


def test_json_builtin_items(envs, tmp_path, capsys):
    sel = st.select(["plan_path"], envs, config=parse_config(CONFIG))
    code = st.setup(sel, tmp_path / "home", mode="check", as_json=True, host=host())
    data = json.loads(capsys.readouterr().out)
    assert code == 0 and data["ready"]
    assert data["targets"][0]["items"] == [{"kind": "builtin", "name": "plan_path",
                                            "required": True, "status": "ok", "auto": False,
                                            "note": "built in, nothing to install"}]


def test_apply_marks_installed_and_downloaded(envs, tmp_path, monkeypatch, capsys):
    state = {"done": False}
    monkeypatch.setattr(inst, "env_ready", lambda m, h, kind: state["done"])
    monkeypatch.setattr(inst, "weights_ready", lambda w, h: state["done"])
    monkeypatch.setattr(inst, "snippet", lambda *a: "- name: segment")

    def fake_install(ms, home, kind, weights, print_snippet):
        state["done"] = True
        return 0

    monkeypatch.setattr(inst, "install", fake_install)
    code, out = run_setup(envs, tmp_path, ["seg"], capsys, mode="apply", as_json=True)
    data = json.loads(out.out)
    status = {i["kind"]: i["status"] for i in data["targets"][0]["items"]
              if i["required"]}
    assert status == {"weights": "downloaded", "env": "installed"}
    assert code == 0 and data["ready"] and data["mode"] == "apply"
    assert data["envs"][0]["snippet"] == "- name: segment"


def test_apply_failure_marks_failed_with_error(envs, tmp_path, monkeypatch, capsys):
    def boom(*a, **kw):
        raise inst.InstallError("env seg (uv) failed (exit 1): uv sync")

    monkeypatch.setattr(inst, "install", boom)
    code, out = run_setup(envs, tmp_path, ["seg"], capsys, mode="apply", as_json=True)
    data = json.loads(out.out)
    failed = [i for i in data["targets"][0]["items"] if i["status"] == "failed"]
    assert code == 1 and failed and all("uv sync" in i["error"] for i in failed)
    assert "seg: env seg (uv) failed (exit 1): uv sync" in data["next"]


def test_apply_skips_blocked_and_marks_blocked(envs, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("HITOOL_FAKE_GCC", raising=False)
    calls = []

    def fake_install(ms, home, kind, weights, print_snippet):
        calls.append((ms[0].name, kind, print_snippet))
        return 0

    monkeypatch.setattr(inst, "install", fake_install)
    code, out = run_setup(envs, tmp_path, ["seg", "grasp"], capsys, mode="apply",
                          as_json=True)
    assert calls == [("seg", "uv", False)]  # grasp waits for its [[system]] step
    assert "grasp: skipped: waits for gcc <= 12" in out.err
    data = json.loads(out.out)
    grasp = next(t for t in data["targets"] if t["target"] == "grasp")
    blocked = [i for i in grasp["items"] if i["status"] == "blocked"]
    assert blocked and all(i["blocked_by"] == ["gcc <= 12"] for i in blocked)
    assert {i["kind"] for i in blocked} == {"source", "env"}
    manual = next(i for i in grasp["items"] if i["kind"] == "manual")
    assert manual["status"] == "missing" and manual["how"]
    assert code == st.EXIT_FAIL


def test_apply_asks_and_a_no_turns_it_into_a_check(envs, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(inst, "install", lambda *a, **kw: pytest.fail("installed"))
    seen = []
    code, out = run_setup(envs, tmp_path, ["seg"], capsys, mode="apply", as_json=True,
                          confirm=lambda cmds: seen.append(cmds) or False)
    data = json.loads(out.out)
    assert seen == [[["hitool", "install", "seg", "--env", "uv"]]]
    assert data["mode"] == "check" and code == 1
    assert "not confirmed: only checked" in data["targets"][0]["notes"]


def test_apply_asks_and_a_yes_installs(envs, tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(inst, "install", lambda *a, **kw: calls.append(1) or 0)
    run_setup(envs, tmp_path, ["seg"], capsys, mode="apply", confirm=lambda cmds: True)
    assert calls == [1]


def test_ask_reads_the_answer(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    assert st.ask([["hitool", "install", "seg"]])
    assert "hitool install seg" in capsys.readouterr().err
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    assert not st.ask([["x"]])

    def eof(prompt):
        raise EOFError

    monkeypatch.setattr("builtins.input", eof)
    assert not st.ask([["x"]])


def test_bad_mode():
    with pytest.raises(ValueError, match="mode must be"):
        st.setup(st.Selection([]), Path("/nonexistent"), mode="install", host=host())


# --------------------------------------------------------------------------- cli


@pytest.fixture
def wired(monkeypatch, tmp_path):
    """``setup`` and ``select`` recorded; stdin a terminal unless a test says otherwise."""
    seen = {}
    monkeypatch.setattr(inst, "all_manifests", list)
    monkeypatch.setattr(st, "select", lambda names, ms, all_, config, profile:
                        seen.update(names=names, all=all_, profile=profile)
                        or st.Selection([]))

    def fake_setup(sel, home, kind, weights, mode, as_json, confirm, notes):
        seen.update(kind=kind, mode=mode, json=as_json, confirm=confirm, notes=notes)
        return 0

    monkeypatch.setattr(st, "setup", fake_setup)
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True, raising=False)
    return seen


def test_cli_setup_wiring(wired, tmp_path):
    assert cli.main(["setup", "sam3", "--check", "--json", "--home", str(tmp_path)]) == 0
    assert {k: wired[k] for k in ("names", "all", "profile", "kind", "mode", "json")} == {
        "names": ["sam3"], "all": False, "profile": None, "kind": "auto", "mode": "check",
        "json": True}
    assert wired["confirm"] is None  # --check never asks
    assert cli.main(["setup", "--dry-run", "--env", "conda", "--all"]) == 0
    assert wired["mode"] == "dry_run" and wired["kind"] == "conda" and wired["all"]
    assert wired["confirm"] is None


def test_cli_setup_asks_without_yes(wired):
    assert cli.main(["setup", "sam3"]) == 0
    assert wired["mode"] == "apply" and wired["confirm"] is st.ask
    assert cli.main(["setup", "sam3", "--yes"]) == 0
    assert wired["mode"] == "apply" and wired["confirm"] is None


def test_cli_setup_not_a_terminal_only_checks(wired, monkeypatch, capsys):
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: False, raising=False)
    assert cli.main(["setup", "sam3"]) == 0
    assert wired["mode"] == "check" and wired["confirm"] is None
    assert "stdin is not a terminal" in wired["notes"][0]
    assert "stdin is not a terminal" in capsys.readouterr().err
    assert cli.main(["setup", "sam3", "-y"]) == 0
    assert wired["mode"] == "apply"


def test_cli_setup_check_and_dry_run_exclusive():
    with pytest.raises(SystemExit) as exc:
        cli.main(["setup", "--check", "--dry-run", "x"])
    assert exc.value.code == 2


def test_cli_setup_bad_arguments_exit_2_with_json(monkeypatch, capsys, tmp_path):
    write_env(tmp_path, "seg", GATED)
    write_env(tmp_path, "grasp", SYSTEM)
    real = inst.all_manifests
    monkeypatch.setattr(inst, "all_manifests", lambda root=None: real(tmp_path))
    cases = [["setup", "--profile", "p", "--json"],
             ["setup", "nope", "--json"],
             ["setup", "--json"],
             ["setup", "grasp", "--env", "uv", "--json", "--check"]]
    for argv in cases:
        assert cli.main(argv) == st.EXIT_USAGE == 2, argv
        data = json.loads(capsys.readouterr().out)
        assert data["tool"] == "hitool setup" and data["schema"] == 1
        assert data["ready"] is False and data["targets"] == [] and data["error"], argv
    (tmp_path / "t.yaml").write_text("tools: 3\n")
    assert cli.main(["setup", "--config", str(tmp_path / "t.yaml"), "--check"]) == 2
    (tmp_path / "t.yaml").write_text("tools: []\nprofiles: {}\n")
    assert cli.main(["setup", "--config", str(tmp_path / "t.yaml"), "--profile", "x",
                     "--check"]) == 2


def test_cli_setup_other_error_exit_1(monkeypatch, capsys):
    def boom(root=None):
        raise inst.InstallError("envs not found")

    monkeypatch.setattr(inst, "all_manifests", boom)
    assert cli.main(["setup", "seg", "--check", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["error"] == "envs not found"
