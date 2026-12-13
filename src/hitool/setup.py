"""One command for everything a set of tools needs: ``hitool setup``.

``setup`` picks the model environments for some tool names, environment names or the
profile of a ``tools.yaml``, checks this computer (NVIDIA driver and the CUDA it supports,
the GPUs, ``uv`` / ``conda`` / ``git``, free disk, the Hugging Face token for gated
weights, the ``[[system]]`` prerequisites of each environment) and then installs each
environment with :func:`hitool.install.install`. Tools that need no environment (the CPU
tools that ship with hiTool) are listed as built in.

- ``--check``: change nothing and touch no network; report what is ready and what is
  missing, with the next step.
- ``--dry-run``: the same checks plus every action ``install`` would take (clone, download,
  build commands), with licenses and notices.
- ``--json``: one JSON object on stdout for an agent (logs stay on stderr), in the schema 1
  shared by the hi* repos' setup commands (``docs/getting_started.md``).
- Without ``--yes`` an install asks first; with stdin not a terminal it only checks.

Nothing that needs root is run: unmet ``[[system]]`` steps, licenses to request and gated
weights without a token are printed with what a person has to do.

Exit codes: 0 every required item is ready; 1 something required is missing or failed
(also when only a person's step is left); 2 a bad argument (unknown tool, environment or
profile, a bad config).
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hitool import install as inst
from hitool.config import DEFAULT_PROFILE

EXIT_OK = inst.EXIT_OK
EXIT_FAIL = inst.EXIT_FAIL
EXIT_USAGE = inst.EXIT_USAGE

#: ``tool`` and ``schema`` of the JSON report (schema 1 of the hi* setup commands).
TOOL = "hitool setup"
SCHEMA = 1
#: ``mode`` values: ``apply`` installs, ``check`` and ``dry_run`` change nothing.
MODES = ("apply", "check", "dry_run")
#: Item statuses; the ones in :data:`READY` do not keep a target from being ready.
STATUSES = ("ok", "missing", "installed", "downloaded", "failed", "blocked", "external",
            "unknown")
READY = ("ok", "installed", "downloaded", "external", "unknown")

_CUDA_RE = re.compile(r"CUDA Version:\s*(\d+\.\d+)")


# --------------------------------------------------------------------------- host


@dataclass
class Gpu:
    index: int
    name: str
    memory_total_mb: int
    memory_free_mb: int


@dataclass
class Host:
    """What this computer offers: GPUs, driver, CUDA, programs, disk, HF token."""

    gpus: list[Gpu] = field(default_factory=list)
    driver: str | None = None
    cuda: str | None = None
    programs: dict[str, str | None] = field(default_factory=dict)
    disk_free_gb: float | None = None
    hf_token: bool = False
    hf_endpoint: str | None = None
    hf_hub: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"gpus": [g.__dict__ for g in self.gpus], "driver": self.driver,
                "cuda": self.cuda, "programs": dict(self.programs),
                "disk_free_gb": self.disk_free_gb, "hf_token": self.hf_token,
                "hf_endpoint": self.hf_endpoint, "huggingface_hub": self.hf_hub}


def _run_out(argv: Sequence[str]) -> str | None:
    try:
        proc = subprocess.run(list(argv), capture_output=True, text=True, timeout=10,
                              check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout if proc.returncode == 0 else None


def query_gpus(run: Callable[[Sequence[str]], str | None] = _run_out
               ) -> tuple[list[Gpu], str | None, str | None]:
    """GPUs, driver version and the CUDA version the driver supports, from ``nvidia-smi``.

    No ``nvidia-smi`` (or it fails): ``([], None, None)``.
    """
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return [], None, None
    out = run([exe, "--query-gpu=index,name,driver_version,memory.total,memory.free",
               "--format=csv,noheader,nounits"])
    gpus, driver = [], None
    for line in (out or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 5:
            continue
        try:
            gpus.append(Gpu(int(parts[0]), parts[1], int(parts[3]), int(parts[4])))
        except ValueError:
            continue
        driver = driver or parts[2]
    head = run([exe]) or ""
    match = _CUDA_RE.search(head)
    return gpus, driver, match.group(1) if match else None


def _has_hf_hub() -> bool:
    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        return False
    return True


def _hf_token() -> bool:
    if os.environ.get("HF_TOKEN"):
        return True
    try:
        return bool(inst._hf_token())
    except ImportError:
        return False


def _disk_free_gb(path: Path) -> float | None:
    p = path
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        return round(shutil.disk_usage(p).free / 1e9, 1)
    except OSError:
        return None


def probe_host(home: Path) -> Host:
    """Look at this computer; read-only, no network."""
    gpus, driver, cuda = query_gpus()
    programs = {"uv": shutil.which("uv"),
                "conda": (os.environ.get("CONDA_EXE") or shutil.which("conda")
                          or shutil.which("mamba")),
                "git": shutil.which("git")}
    hub = _has_hf_hub()
    return Host(gpus=gpus, driver=driver, cuda=cuda, programs=programs,
                disk_free_gb=_disk_free_gb(home), hf_token=hub and _hf_token(),
                hf_endpoint=inst.hf_endpoint(), hf_hub=hub)


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in text.split("."))


# --------------------------------------------------------------------------- selection


@dataclass
class Request:
    """One argument of ``setup`` (a target of the report) and what it resolved to."""

    target: str
    kind: str  # tool | env | profile | all
    envs: list[str] = field(default_factory=list)
    builtin: list[str] = field(default_factory=list)


@dataclass
class Selection:
    """What ``setup`` was asked for: one :class:`Request` per argument, each environment once."""

    manifests: list[inst.Manifest]
    builtin: list[str] = field(default_factory=list)
    requests: list[Request] = field(default_factory=list)


def _request(name: str, manifests: Sequence[inst.Manifest],
             config_tools: dict[str, str] | None) -> Request:
    family = (config_tools or {}).get(name)
    if family is not None and not any(family in m.families for m in manifests):
        return Request(name, "tool", builtin=[name])
    hits = inst.resolve([name], manifests, config_tools=config_tools)
    kind = "env" if any(m.name == name for m in manifests) else "tool"
    return Request(name, kind, envs=[m.name for m in hits])


def select(names: Sequence[str], manifests: Sequence[inst.Manifest], all_: bool = False,
           config: Any = None, profile: str | None = None) -> Selection:
    """Resolve the request into targets and environments.

    Each name is one target (``kind`` ``tool`` or ``env``). With ``config`` (a loaded
    ``tools.yaml``) and no names, the tools of ``profile`` (or of the ``default`` profile,
    or all, as ``hitool up``) are one target of kind ``profile``; ``--all`` is one target
    of kind ``all``. A config tool whose family no environment lists is built in.
    """
    tools = {t.name: t.family for t in config.tools} if config is not None else None
    if all_:
        if names:
            raise inst.UsageError("give tool names or --all, not both")
        reqs = [Request("--all", "all", envs=[m.name for m in manifests])]
    elif names:
        if profile is not None:
            raise inst.UsageError("give tool names or --profile, not both")
        reqs = [_request(n, manifests, tools) for n in names]
    elif config is not None:
        label = profile or (DEFAULT_PROFILE if DEFAULT_PROFILE in config.profiles else "all")
        req = Request(label, "profile")
        for t in config.select(profile):
            sub = _request(t.name, manifests, tools)
            req.envs += [e for e in sub.envs if e not in req.envs]
            req.builtin += sub.builtin
        reqs = [req]
    else:
        inst.resolve([], manifests)  # raises: name a tool or an environment
        reqs = []
    wanted = {e for r in reqs for e in r.envs}
    builtin = list(dict.fromkeys(t for r in reqs for t in r.builtin))
    return Selection([m for m in manifests if m.name in wanted], builtin, reqs)


def pick_kind(m: inst.Manifest, home: Path, host: Host, kind: str = "auto") -> str:
    """The environment kind for ``m``.

    ``auto``: an environment that is already ready (uv first); else uv if the manifest
    supports it and ``uv`` is installed; else conda if supported; else the first kind the
    manifest supports (its program is then reported missing).
    """
    if kind != "auto":
        inst.check_kind(m, kind)
        return kind
    kinds = [k for k in inst.ENV_KINDS if k in m.envs
             and (k != "conda" or (m.env_dir / "environment.yml").is_file())]
    for k in kinds:
        if inst.env_ready(m, home, k):
            return k
    for k in kinds:
        if host.programs.get(k):
            return k
    return kinds[0] if kinds else m.envs[0]


# --------------------------------------------------------------------------- plan


@dataclass
class Item:
    """One thing an environment needs (an item of the schema 1 report).

    ``kind``: ``system`` (a host prerequisite or program; ``[[system]]``, uv / conda / git,
    huggingface_hub, the GPU and the driver's CUDA), ``source``, ``weights``, ``access``
    (gated weights: a token with access), ``env``, ``build``, ``manual`` (``[[manual]]``).
    ``auto``: ``setup`` does it itself; otherwise ``how`` says what a person does.
    ``blocked_by``: the names of the unmet items that keep ``setup`` from installing the
    environment at all (a ``[[system]]`` step, a missing program, gated access).
    """

    kind: str
    name: str
    status: str
    required: bool = True
    auto: bool = False
    how: str = ""
    env: str = ""
    blocked_by: list[str] = field(default_factory=list)
    error: str = ""
    note: str = ""
    license: str = ""
    notice: str = ""
    gated: bool = False

    def ready(self, mode: str) -> bool:
        if not self.required or self.status in READY:
            return True
        return (mode == "dry_run" and self.status == "missing" and self.auto
                and not self.blocked_by)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"kind": self.kind, "name": self.name, "required": self.required,
                             "status": self.status}
        if self.env:
            d["env"] = self.env
        d["auto"] = self.auto
        for key in ("how", "error", "note", "license", "notice"):
            if getattr(self, key):
                d[key] = getattr(self, key)
        if self.blocked_by:
            d["blocked_by"] = list(self.blocked_by)
        if self.gated:
            d["gated"] = True
        return d


@dataclass
class EnvPlan:
    manifest: inst.Manifest
    kind: str
    items: list[Item] = field(default_factory=list)
    snippet: str | None = None

    def ready(self, mode: str = "check") -> bool:
        return all(i.ready(mode) for i in self.items)

    @property
    def blockers(self) -> list[str]:
        """Names of the unmet items that stop ``install`` before it starts."""
        return [i.name for i in self.items
                if i.required and i.status == "missing" and i.kind in ("system", "access")]

    @property
    def todo(self) -> bool:
        """Something ``install`` would do."""
        return any(i.auto and i.status == "missing" for i in self.items)

    def command(self, weights: bool = True) -> list[str]:
        """The command ``setup`` runs (in-process) for this environment."""
        cmd = ["hitool", "install", self.manifest.name, "--env", self.kind]
        return cmd + ([] if weights else ["--no-weights"])

    def to_dict(self, mode: str = "check") -> dict[str, Any]:
        m = self.manifest
        return {"name": m.name, "env": self.kind, "tools": list(m.tools), "gpu": m.gpu,
                "cuda": m.cuda, "ready": self.ready(mode), "snippet": self.snippet}


def _q(cmd: Sequence[Any]) -> str:
    return inst._cmd_text(cmd)


def plan_env(m: inst.Manifest, home: Path, kind: str, host: Host,
             weights: bool = True) -> EnvPlan:
    """Every item of installing ``m`` as ``kind``, each with its status now.

    Read-only: runs only the ``check`` commands of the manifest and ``git rev-parse``.
    Unmet blockers (``[[system]]``, a missing program, gated access) are listed in the
    ``blocked_by`` of every automatic item still to do.
    """
    plan = EnvPlan(m, kind)
    values = inst.placeholders(m, home, kind)
    items = plan.items

    def add(kind_: str, name: str, ok: bool, **kw: Any) -> Item:
        item = Item(kind_, name, "ok" if ok else "missing", env=m.name, **kw)
        items.append(item)
        return item

    for step in m.system:
        ok = inst.system_met(m, step, home, kind)
        add("system", step.name, ok, how="" if ok else inst.fill(step.instructions, values))
    for src in m.sources:
        dest = inst.source_dir(src, home)
        add("source", src.name, inst.source_ready(src, home), auto=True,
            how=f"git clone {src.url} {dest} && git checkout {src.commit}",
            license=src.license, notice=src.notice)
    need_hub = False
    if weights:
        for w in m.weights:
            where = inst.weights_dir(w, home)
            if w.repo_id is not None:
                rev = f"@{w.revision}" if w.revision else ""
                how = f"download huggingface.co/{w.repo_id}{rev} into {where}"
            else:
                how = f"download {w.url} into {where / str(w.dest)} (sha256 checked)"
            ready = inst.weights_ready(w, home)
            add("weights", w.name, ready, auto=True, how=how, license=w.license,
                notice=w.notice, gated=w.gated)
            if not ready and w.gated and (host.hf_endpoint or not host.hf_token):
                # Not checked online: a token is there or not; access itself shows on download.
                why = (f"weights {w.name} are gated and come only from huggingface.co; "
                       f"unset HF_ENDPOINT ({host.hf_endpoint})" if host.hf_endpoint
                       else inst.gated_message(w))
                add("access", f"{w.name} access", False, how=why)
            need_hub |= not ready and w.repo_id is not None
    python = inst.env_python(m, home, kind)
    if kind == "uv":
        how = (f"UV_PROJECT_ENVIRONMENT={_q([inst.uv_venv(m, home)])} "
               + _q(["uv", "sync", "--frozen", "--project", m.env_dir]))
    else:
        how = (_q(["conda", "env", "create", "-p", inst.conda_prefix(m, home), "-f",
                   m.env_dir / "environment.yml"])
               + f" && {_q([python, '-m', 'pip', 'install', '-e', inst.repo_root()])}")
    env_ok = inst.env_ready(m, home, kind)
    add("env", kind, env_ok, auto=True, how=how)
    env = inst.step_env(m, home, kind)
    for b in m.build:
        ok = env_ok and bool(b.check) and inst.passes(inst.fill(b.check, values, shell=True),
                                                      cwd=m.env_dir, env=env)
        add("build", b.name, ok, auto=True, how=inst.fill(str(b.run), values))
    for step in m.manual:
        ok = env_ok and inst.manual_met(m, step, home, kind)
        item = add("manual", step.name, ok, how="" if ok else inst.fill(step.instructions, values))
        if not ok and not env_ok:
            item.note = "checked once the environment is built"
    # A program is needed only for a step that is still to do: the env tool to build the
    # environment (a uv build step runs `uv pip`), git to clone a source.
    todo = {i.kind for i in items if i.status != "ok"}
    needed = [kind] if todo & {"env", "build"} else []
    needed += ["git"] if "source" in todo else []
    programs = [Item("system", prog, "missing", env=m.name, how=_program_hint(prog))
                for prog in needed if not host.programs.get(prog)]
    if need_hub and not host.hf_hub:
        programs.append(Item("system", "huggingface_hub", "missing", env=m.name,
                             how="pip install -e '.[install]' (in the Python that runs hitool)"))
    if m.gpu:
        if not host.gpus:
            programs.append(Item("system", "nvidia gpu", "missing", required=False, env=m.name,
                                 how="the tools would run on the CPU or not start",
                                 note="no NVIDIA GPU found (nvidia-smi)"))
        if m.cuda:
            item = Item("system", f"cuda >= {m.cuda}", "unknown", required=False, env=m.name,
                        note="the CUDA version of the environment's torch wheels")
            if host.cuda is None:
                item.note += "; the driver's CUDA could not be read (nvidia-smi)"
            elif _version(host.cuda) >= _version(m.cuda):
                item.status = "ok"
                item.note += f"; the driver supports CUDA {host.cuda}"
            else:
                item.status = "missing"
                item.how = (f"the NVIDIA driver {host.driver} supports up to CUDA {host.cuda}: "
                            f"update the driver to one that supports CUDA {m.cuda}")
            programs.append(item)
    items[len(m.system):len(m.system)] = programs
    blockers = plan.blockers
    for i in items:
        if i.auto and i.status == "missing" and blockers:
            i.blocked_by = list(blockers)
    return plan


def _program_hint(prog: str) -> str:
    return {"uv": "https://docs.astral.sh/uv/getting-started/installation/",
            "conda": "install Miniconda or Miniforge, or set CONDA_EXE",
            "git": "install git (for example: sudo apt install git)"}[prog]


# --------------------------------------------------------------------------- report


@dataclass
class Report:
    home: Path
    host: Host
    selection: Selection
    plans: list[EnvPlan]
    mode: str  # apply | check | dry_run
    weights: bool = True
    notes: list[str] = field(default_factory=list)

    def plan(self, name: str) -> EnvPlan:
        return next(p for p in self.plans if p.manifest.name == name)

    def target_items(self, req: Request) -> list[Item]:
        items = [i for e in req.envs for i in self.plan(e).items]
        items += [Item("builtin", t, "ok", note="built in, nothing to install")
                  for t in req.builtin]
        return items

    def commands(self, req: Request) -> list[list[str]]:
        return [self.plan(e).command(self.weights) for e in req.envs
                if self.plan(e).todo and not self.plan(e).blockers]

    @property
    def ready(self) -> bool:
        return all(p.ready(self.mode) for p in self.plans)

    @property
    def exit(self) -> int:
        return EXIT_OK if self.ready else EXIT_FAIL

    def next(self) -> list[str]:
        return next_steps(self.plans)

    def to_dict(self) -> dict[str, Any]:
        targets = []
        for req in self.selection.requests:
            items = self.target_items(req)
            notes = list(self.notes) + [n for e in req.envs for n in _env_notes(self.plan(e))]
            targets.append({"target": req.target, "kind": req.kind,
                            "ready": all(i.ready(self.mode) for i in items),
                            "items": [i.to_dict() for i in items],
                            "commands": self.commands(req), "notes": notes})
        tools = ([{"name": t, "env": None, "ready": True, "note": "built in"}
                  for t in self.selection.builtin]
                 + [{"name": t, "env": p.manifest.name, "ready": p.ready(self.mode)}
                    for p in self.plans for t in p.manifest.tools])
        return {"tool": TOOL, "schema": SCHEMA, "mode": self.mode, "ready": self.ready,
                "targets": targets, "home": str(self.home), "host": self.host.to_dict(),
                "envs": [p.to_dict(self.mode) for p in self.plans], "tools": tools,
                "next": self.next()}


def error_report(mode: str, message: str) -> dict[str, Any]:
    """The schema 1 object for an argument error (exit code 2)."""
    return {"tool": TOOL, "schema": SCHEMA, "mode": mode, "ready": False, "targets": [],
            "error": message}


def _env_notes(p: EnvPlan) -> list[str]:
    blockers = p.blockers
    if blockers and p.todo:
        return [f"{p.manifest.name}: not installed until {', '.join(blockers)} is done"]
    return []


def exit_code(plans: Sequence[EnvPlan], mode: str = "check") -> int:
    """0 every required item ready; 1 otherwise (a person's step left counts too)."""
    return EXIT_OK if all(p.ready(mode) for p in plans) else EXIT_FAIL


def next_steps(plans: Sequence[EnvPlan]) -> list[str]:
    """What to do next, in order: what a person has to do, then the command to run."""
    steps: list[str] = []
    for p in plans:
        name = p.manifest.name
        steps.extend(f"{name}: {i.how}" for i in p.items
                     if i.required and not i.auto and i.status in ("missing", "failed")
                     and i.how)
        steps.extend(f"{name}: {i.error}" for i in p.items if i.status == "failed" and i.error)
        if p.todo or any(i.status in ("failed", "blocked") and i.auto for i in p.items):
            env = "" if p.kind == "uv" else " --env conda"
            steps.append(f"hitool setup {name}{env}")
    return list(dict.fromkeys(steps))


_MARKS = {"ok": "ok", "missing": "missing", "installed": "installed",
          "downloaded": "downloaded", "failed": "FAILED", "blocked": "BLOCKED",
          "external": "->", "unknown": "?"}


def format_text(report: Report) -> str:
    h = report.host
    free = f"  ({h.disk_free_gb:g} GB free)" if h.disk_free_gb is not None else ""
    lines = [f"HITOOL_HOME={report.home}{free}"]
    if h.gpus:
        for g in h.gpus:
            lines.append(f"GPU {g.index}: {g.name}, {g.memory_total_mb} MiB "
                         f"({g.memory_free_mb} free); driver {h.driver}, CUDA {h.cuda}")
    else:
        lines.append("GPU: none found (nvidia-smi)")
    lines.append("; ".join(f"{k} {v or 'missing'}" for k, v in h.programs.items()))
    for p in report.plans:
        m = p.manifest
        state = "ready" if p.ready(report.mode) else "not ready"
        lines.append("")
        lines.append(f"{m.name} ({p.kind})  {', '.join(m.tools)}  -> {state}")
        for i in p.items:
            mark = _MARKS[i.status] + ("" if i.required else " (optional)")
            if i.status == "missing" and not i.auto:
                mark = "TODO"
            extra = [x for x in (i.license, "gated" if i.gated else "") if x]
            tail = f"  [{'; '.join(extra)}]" if extra else ""
            lines.append(f"  {i.kind:<8} {i.name:<24} {mark:<10}{tail}".rstrip())
            show = i.status in ("missing", "blocked") and i.how and (
                report.mode == "dry_run" or not i.auto)
            if show:
                lines.append(f"      {i.how}")
            if i.blocked_by and i.status in ("missing", "blocked") and report.mode == "dry_run":
                lines.append(f"      waits for: {', '.join(i.blocked_by)}")
            if i.status == "failed" and i.error:
                lines.append(f"      error: {i.error}")
            if i.notice and i.status == "missing" and report.mode == "dry_run":
                lines.append(f"      NOTICE: {i.notice}")
        for note in _env_notes(p):
            lines.append(f"  note: {note}")
    for t in report.selection.builtin:
        lines.append("")
        lines.append(f"{t}  built in, nothing to install")
    for note in report.notes:
        lines.append("")
        lines.append(f"note: {note}")
    nxt = report.next()
    if nxt:
        lines.append("")
        lines.append("next:")
        lines.extend(f"  {s}" for s in nxt)
    return "\n".join(lines)




# --------------------------------------------------------------------------- command


def ask(commands: Sequence[Sequence[str]]) -> bool:
    """Show what an apply would run and ask; ``False`` on no answer or anything but y."""
    print("hitool setup will run:", file=sys.stderr)
    for c in commands:
        print("  " + shlex.join(c), file=sys.stderr)
    try:
        answer = input("Run these? [y/N] ")
    except EOFError:
        return False
    return answer.strip().lower() in ("y", "yes")


def setup(selection: Selection, home: Path, kind: str = "auto", weights: bool = True,
          mode: str = "apply", as_json: bool = False,
          host: Host | None = None,
          confirm: Callable[[Sequence[Sequence[str]]], bool] | None = None,
          notes: Sequence[str] = ()) -> int:
    """Check, plan or install ``selection``; print the report; return the exit code.

    ``mode``: ``apply``, ``check`` or ``dry_run``. ``confirm`` is called with the commands
    before an apply runs them; ``False`` turns the run into a check (``mode`` in the report
    says so).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    host = host or probe_host(home)
    plans = [plan_env(m, home, pick_kind(m, home, host, kind), host, weights)
             for m in selection.manifests]
    notes = list(notes)
    if mode == "apply":
        commands = [p.command(weights) for p in plans if p.todo and not p.blockers]
        if commands and confirm is not None and not confirm(commands):
            mode = "check"
            notes.append("not confirmed: only checked")
        else:
            plans = [_install_one(p, home, host, weights) for p in plans]
    report = Report(home, host, selection, plans, mode, weights, notes)
    if as_json:
        print(json.dumps(report.to_dict(), indent=2))
        return report.exit
    print(format_text(report))
    snippets = [p.snippet for p in plans if p.snippet]
    if snippets:
        print("\n" + "\n".join(snippets), end="")
    return report.exit


def _install_one(p: EnvPlan, home: Path, host: Host, weights: bool) -> EnvPlan:
    """Install one environment unless nothing is to do or it is blocked; return its new plan.

    Items it did become ``installed`` (``downloaded`` for weights); on a failed step the
    items still missing become ``failed`` with the error; a blocked environment's items to
    do become ``blocked``.
    """
    m = p.manifest
    if p.blockers:
        if p.todo:
            inst.log(f"{m.name}: skipped: waits for {', '.join(p.blockers)}")
        for i in p.items:
            if i.auto and i.status == "missing":
                i.status = "blocked"
        return p
    error = None
    if p.todo:
        try:
            inst.install([m], home, kind=p.kind, weights=weights, print_snippet=False)
        except inst.InstallError as exc:
            inst.log(f"{m.name}: {exc}")
            error = str(exc)
    q = plan_env(m, home, p.kind, host, weights)
    before = {(i.kind, i.name): i.status for i in p.items}
    for i in q.items:
        was = before.get((i.kind, i.name))
        if i.auto and was == "missing":
            if i.status == "ok":
                i.status = "downloaded" if i.kind == "weights" else "installed"
            elif error:
                i.status, i.error = "failed", error
    if error and not any(i.status == "failed" for i in q.items):
        env_item = next(i for i in q.items if i.kind == "env")
        env_item.status, env_item.error = "failed", error
    if any(i.kind == "env" and i.status in ("ok", "installed") for i in q.items):
        q.snippet = inst.snippet(m, home, p.kind)
    return q
