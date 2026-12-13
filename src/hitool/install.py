"""Install model environments, upstream sources and weights: ``hitool install | fetch | status``.

Each model environment is the ``env/`` directory of its family folder,
``hitool/families/<env>/env/`` (the env name is the folder name), holding a
manifest ``hitool-env.toml`` (tools, upstream sources, weights, build and manual steps,
the ``args`` of the tools), a uv project (``pyproject.toml`` + ``uv.lock``) and a conda
``environment.yml``. Everything downloaded goes under the install root
(``$HITOOL_HOME``, default ``~/.cache/hitool``)::

    src/<name>/       upstream source checkouts, at the pinned commit
    weights/<name>/   weights (Hugging Face snapshots or single files)
    venvs/<env>/      uv environments (``--env uv``, the default)
    conda/<env>/      conda environment prefixes (``--env conda``)
    build/            copies of local packages that a build step pip-installs

Nothing is written into the package. The uv projects take hitool itself from the source
checkout, so building an environment needs a checkout (``pip install -e <checkout>``) until
hitool is on PyPI.
A manifest may limit the kinds it supports (``envs = ["conda"]``, with ``envs_note`` saying
why); asking for another kind fails before anything is downloaded.

Every step is idempotent: a source already at its commit, weights whose stamp file
matches the manifest, a conda prefix built from the same ``environment.yml`` and a build
step whose ``check`` passes are skipped. Nothing here touches the network on import;
``huggingface_hub`` is imported only when weights are downloaded.

Exit codes (the same for ``install``, ``fetch``, ``status`` and ``setup``): 0 ready; 1
something required is missing or a step failed (:class:`InstallError`), also when every
automatic step is done but a ``[[manual]]`` step is still unmet; 2 a bad argument
(:class:`UsageError`: an unknown tool or environment, an ``--env`` the environment does
not support, a bad config).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MANIFEST = "hitool-env.toml"
HOME_ENV = "HITOOL_HOME"
DEFAULT_HOME = "~/.cache/hitool"
ENV_KINDS = ("uv", "conda")
#: Exit codes: ready; something required missing or failed; a bad argument.
EXIT_OK = 0
EXIT_FAIL = 1
EXIT_USAGE = 2

WEIGHTS_STAMP = ".hitool-weights.json"
CONDA_STAMP = ".hitool-environment.sha256"

_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PLACEHOLDER_RE = re.compile(r"\{(env_dir|python|home|src:[^{}]+|weights:[^{}]+)\}")
_BRANCHES = {"main", "master", "HEAD"}

_TOP_KEYS = {"name", "tools", "families", "python", "gpu", "gpu_memory_mb", "cuda", "envs",
             "envs_note", "sources", "weights", "build", "manual", "system", "args"}
_SOURCE_KEYS = {"name", "url", "commit", "install", "license", "notice"}
_HF_KEYS = {"name", "repo_id", "repo_type", "revision", "allow_patterns", "gated", "license",
            "notice"}
_URL_KEYS = {"name", "url", "sha256", "dest", "gated", "license", "notice"}
_BUILD_KEYS = {"name", "run", "check"}
_MANUAL_KEYS = {"name", "check", "instructions"}


class InstallError(RuntimeError):
    """A manifest is invalid, a name is unknown, or an install step failed."""


class UsageError(InstallError):
    """A bad argument: an unknown name, names and ``--all`` together, an unsupported
    ``--env``. The commands exit with :data:`EXIT_USAGE`."""


# --------------------------------------------------------------------------- manifest


@dataclass
class Source:
    name: str
    url: str
    commit: str
    install: str = "none"  # none | editable | path
    license: str = ""
    notice: str = ""


@dataclass
class Weights:
    name: str
    repo_id: str | None = None
    repo_type: str = "model"
    revision: str | None = None
    allow_patterns: list[str] | None = None
    url: str | None = None
    sha256: str | None = None
    dest: str | None = None
    gated: bool = False
    license: str = ""
    notice: str = ""

    @property
    def page(self) -> str:
        """The web page of the weights (where gated access is requested)."""
        if self.repo_id is None:
            return str(self.url)
        prefix = "" if self.repo_type == "model" else f"{self.repo_type}s/"
        return f"https://huggingface.co/{prefix}{self.repo_id}"

    def stamp(self) -> dict[str, Any]:
        if self.repo_id is not None:
            return {"repo_id": self.repo_id, "repo_type": self.repo_type,
                    "revision": self.revision, "allow_patterns": self.allow_patterns}
        return {"url": self.url, "sha256": self.sha256, "dest": self.dest}


@dataclass
class Step:
    """A ``[[build]]`` step (``run`` + optional ``check``) or a ``[[manual]]`` step."""

    name: str
    check: str | None = None
    run: str | None = None
    instructions: str = ""


@dataclass
class Manifest:
    name: str
    env_dir: Path
    tools: list[str]
    families: list[str]
    python: str
    gpu: bool = False
    gpu_memory_mb: dict[str, int] = field(default_factory=dict)
    #: The environment kinds this manifest supports (``envs = [...]``, default both).
    envs: list[str] = field(default_factory=lambda: list(ENV_KINDS))
    #: Why a kind is missing from ``envs`` (``envs_note``), shown when it is asked for.
    envs_note: str = ""
    sources: list[Source] = field(default_factory=list)
    weights: list[Weights] = field(default_factory=list)
    build: list[Step] = field(default_factory=list)
    manual: list[Step] = field(default_factory=list)
    #: ``[[system]]``: host prerequisites (e.g. a compiler), checked on the host before the
    #: environment is built; never installed, their ``instructions`` say what to run.
    system: list[Step] = field(default_factory=list)
    #: The CUDA version of the environment's torch wheels (``cuda = "12.8"``); the NVIDIA
    #: driver must support at least this version. ``None``: not checked.
    cuda: str | None = None
    args: dict[str, Any] = field(default_factory=dict)

    def family_of(self, tool: str) -> str:
        return self.families[self.tools.index(tool)]


def _toml_loads(text: str) -> dict[str, Any]:
    try:
        import tomllib  # Python 3.11+
    except ImportError:
        try:
            import tomli as tomllib  # type: ignore[no-redef]
        except ImportError as exc:
            raise InstallError(
                "reading hitool-env.toml on Python < 3.11 needs tomli: "
                "pip install 'hitool[install]'") from exc
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise InstallError(str(exc)) from exc


def _keys(raw: Any, allowed: set[str], where: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise InstallError(f"{where}: must be a table")
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise InstallError(f"{where}: unknown key(s) {', '.join(unknown)}; "
                           f"known: {', '.join(sorted(allowed))}")
    return raw


def _str(raw: dict[str, Any], key: str, where: str, required: bool = True,
         default: str | None = None) -> Any:
    value = raw.get(key, default)
    if value is None:
        if required:
            raise InstallError(f"{where}: {key} is required")
        return None
    if not isinstance(value, str) or (required and not value):
        raise InstallError(f"{where}: {key} must be a non-empty string")
    return value


def _bool(raw: dict[str, Any], key: str, where: str) -> bool:
    value = raw.get(key, False)
    if not isinstance(value, bool):
        raise InstallError(f"{where}: {key} must be true or false")
    return value


def _name(raw: dict[str, Any], where: str) -> str:
    name = _str(raw, "name", where)
    if not _NAME_RE.match(name):
        raise InstallError(f"{where}: name {name!r} must match {_NAME_RE.pattern}")
    return name


def _str_list(value: Any, where: str, allow_empty: bool = False) -> list[str]:
    if (not isinstance(value, list) or (not value and not allow_empty)
            or not all(isinstance(v, str) and v for v in value)):
        raise InstallError(f"{where}: must be a non-empty list of strings")
    return list(value)


def _parse_source(raw: Any, where: str) -> Source:
    raw = _keys(raw, _SOURCE_KEYS, where)
    src = Source(name=_name(raw, where), url=_str(raw, "url", where),
                 commit=_str(raw, "commit", where),
                 install=_str(raw, "install", where, default="none"),
                 license=_str(raw, "license", where, required=False, default=""),
                 notice=_str(raw, "notice", where, required=False, default=""))
    if not _COMMIT_RE.match(src.commit):
        raise InstallError(f"{where}: commit must be the full 40-character hex sha, "
                           f"got {src.commit!r}")
    if src.install not in ("none", "editable", "path"):
        raise InstallError(f"{where}: install must be none, editable or path")
    return src


def _parse_weights(raw: Any, where: str) -> Weights:
    if not isinstance(raw, dict):
        raise InstallError(f"{where}: must be a table")
    if "repo_id" in raw and "url" in raw:
        raise InstallError(f"{where}: set either repo_id (Hugging Face) or url, not both")
    _keys(raw, _URL_KEYS if "url" in raw else _HF_KEYS, where)
    common: dict[str, Any] = {
        "name": _name(raw, where), "gated": _bool(raw, "gated", where),
        "license": _str(raw, "license", where, required=False, default=""),
        "notice": _str(raw, "notice", where, required=False, default="")}
    if "url" in raw:
        w = Weights(url=_str(raw, "url", where), sha256=_str(raw, "sha256", where),
                    dest=_str(raw, "dest", where), **common)
        if not _SHA256_RE.match(w.sha256 or ""):
            raise InstallError(f"{where}: sha256 must be 64 lower-case hex characters")
        dest = Path(w.dest or "")
        if dest.is_absolute() or ".." in dest.parts:
            raise InstallError(f"{where}: dest must be a relative path inside the weights "
                               "directory")
        return w
    w = Weights(repo_id=_str(raw, "repo_id", where),
                repo_type=_str(raw, "repo_type", where, default="model"),
                revision=_str(raw, "revision", where), **common)
    if w.repo_type not in ("model", "dataset"):
        raise InstallError(f"{where}: repo_type must be model or dataset")
    if w.revision in _BRANCHES:
        raise InstallError(f"{where}: revision must be a commit sha or a tag, "
                           f"not the branch {w.revision!r}")
    if "allow_patterns" in raw:
        w.allow_patterns = _str_list(raw["allow_patterns"], f"{where}: allow_patterns")
    return w


def _parse_step(raw: Any, where: str, manual: bool) -> Step:
    raw = _keys(raw, _MANUAL_KEYS if manual else _BUILD_KEYS, where)
    if manual:
        return Step(name=_str(raw, "name", where), check=_str(raw, "check", where),
                    instructions=_str(raw, "instructions", where))
    return Step(name=_str(raw, "name", where), run=_str(raw, "run", where),
                check=_str(raw, "check", where, required=False))


def _tables(raw: dict[str, Any], key: str, where: str) -> list[Any]:
    value = raw.get(key, [])
    if not isinstance(value, list):
        raise InstallError(f"{where}: {key} must be an array of tables ([[{key}]])")
    return value


def _parse_gpu_memory(raw: Any, tools: list[str], where: str) -> dict[str, int]:
    if raw is None:
        return {}
    if isinstance(raw, int) and not isinstance(raw, bool):
        raw = {t: raw for t in tools}
    if not isinstance(raw, dict):
        raise InstallError(f"{where}: gpu_memory_mb must be an integer or a table "
                           "tool = integer")
    for t, mb in raw.items():
        if t not in tools:
            raise InstallError(f"{where}: gpu_memory_mb names unknown tool {t!r}")
        if not isinstance(mb, int) or isinstance(mb, bool) or mb < 0:
            raise InstallError(f"{where}: gpu_memory_mb.{t} must be a non-negative integer")
    return dict(raw)


def parse_manifest(raw: Any, env_dir: Path) -> Manifest:
    """Validate the loaded ``hitool-env.toml`` of ``env_dir``."""
    where = str(env_dir / MANIFEST)
    raw = _keys(raw, _TOP_KEYS, where)
    name = _name(raw, where)
    if name != env_dir.parent.name:
        raise InstallError(f"{where}: name {name!r} must equal the family folder name "
                           f"{env_dir.parent.name!r}")
    tools = _str_list(raw.get("tools"), f"{where}: tools")
    families = _str_list(raw.get("families"), f"{where}: families")
    if len(families) != len(tools):
        raise InstallError(f"{where}: families needs one entry per tool "
                           f"({len(tools)} tools, {len(families)} families)")
    if len(set(tools)) != len(tools):
        raise InstallError(f"{where}: duplicate tool name in tools")
    for t in tools:
        if not _NAME_RE.match(t):
            raise InstallError(f"{where}: tool name {t!r} must match {_NAME_RE.pattern}")
    python = raw.get("python")
    if not isinstance(python, str) or not re.match(r"^3\.\d+$", python):
        raise InstallError(f"{where}: python must be a version string such as \"3.11\"")
    args = raw.get("args", {})
    if not isinstance(args, dict):
        raise InstallError(f"{where}: args must be a table")
    cuda = raw.get("cuda")
    if cuda is not None and (not isinstance(cuda, str) or not re.match(r"^\d+\.\d+$", cuda)):
        raise InstallError(f"{where}: cuda must be a version string such as \"12.8\"")
    envs = _str_list(raw.get("envs", list(ENV_KINDS)), f"{where}: envs")
    if any(k not in ENV_KINDS for k in envs) or len(set(envs)) != len(envs):
        raise InstallError(f"{where}: envs must list some of {', '.join(ENV_KINDS)}, "
                           "each once")
    m = Manifest(
        name=name, env_dir=env_dir, tools=tools, families=families, python=python,
        gpu=_bool(raw, "gpu", where), args=args, envs=envs, cuda=cuda,
        envs_note=_str(raw, "envs_note", where, required=False) or "",
        gpu_memory_mb=_parse_gpu_memory(raw.get("gpu_memory_mb"), tools, where),
        sources=[_parse_source(s, f"{where}: sources[{i}]")
                 for i, s in enumerate(_tables(raw, "sources", where))],
        weights=[_parse_weights(w, f"{where}: weights[{i}]")
                 for i, w in enumerate(_tables(raw, "weights", where))],
        build=[_parse_step(b, f"{where}: build[{i}]", manual=False)
               for i, b in enumerate(_tables(raw, "build", where))],
        manual=[_parse_step(s, f"{where}: manual[{i}]", manual=True)
                for i, s in enumerate(_tables(raw, "manual", where))],
        system=[_parse_step(s, f"{where}: system[{i}]", manual=True)
                for i, s in enumerate(_tables(raw, "system", where))],
    )
    for kind, items in (("sources", m.sources), ("weights", m.weights)):
        names = [x.name for x in items]
        if len(set(names)) != len(names):
            raise InstallError(f"{where}: duplicate name in {kind}")
    _check_placeholders(m, where)
    return m


def _check_placeholders(m: Manifest, where: str) -> None:
    """Every ``{src:x}`` / ``{weights:x}`` names a declared source / weights entry."""
    known = {f"src:{s.name}" for s in m.sources} | {f"weights:{w.name}" for w in m.weights}
    texts = [s.run or "" for s in m.build]
    texts += [s.check or "" for s in m.build + m.manual + m.system]
    texts += [s.instructions for s in m.manual + m.system] + _strings(m.args)
    for text in texts:
        for key in _PLACEHOLDER_RE.findall(text):
            if ":" in key and key not in known:
                raise InstallError(f"{where}: placeholder {{{key}}} names no "
                                   f"[[{'sources' if key.startswith('src') else 'weights'}]] "
                                   "entry")


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


def load_manifest(env_dir: str | Path) -> Manifest:
    """Read and validate ``env_dir/hitool-env.toml``."""
    env_dir = Path(env_dir).resolve()
    path = env_dir / MANIFEST
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise InstallError(f"cannot read {path}: {exc}") from exc
    try:
        raw = _toml_loads(text)
    except InstallError as exc:
        raise InstallError(f"{path}: {exc}") from exc
    return parse_manifest(raw, env_dir)


# --------------------------------------------------------------------------- names, paths


def families_dir() -> Path:
    """``hitool/families/`` of this package; each ``<env>/env/`` in it is one environment."""
    return Path(__file__).resolve().parent / "families"


def checkout_root() -> Path | None:
    """The hiTool source checkout this package runs from, or None (a plain pip install)."""
    root = Path(__file__).resolve().parents[2]
    try:
        text = (root / "pyproject.toml").read_text(encoding="utf-8")
    except OSError:
        return None
    return root if re.search(r'^name\s*=\s*"hitool"', text, re.MULTILINE) else None


def repo_root() -> Path:
    """The source checkout; raises :class:`InstallError` when hitool is not run from one."""
    root = checkout_root()
    if root is None:
        raise InstallError("model environments are built from a hiTool source checkout until "
                           "hitool is on PyPI: clone "
                           "https://github.com/humanoidintelligence/hiTool, "
                           "pip install -e <checkout>, then run hitool install again")
    return root


def all_manifests(root: Path | None = None) -> list[Manifest]:
    """Every ``<root>/*/env/hitool-env.toml`` (default: the package's families), by name."""
    root = root or families_dir()
    return [load_manifest(d / "env") for d in sorted(root.iterdir())
            if (d / "env" / MANIFEST).is_file()]


def home_dir(home: str | Path | None = None) -> Path:
    """The install root: ``home``, else ``$HITOOL_HOME``, else ``~/.cache/hitool``."""
    return Path(home or os.environ.get(HOME_ENV) or DEFAULT_HOME).expanduser().resolve()


def resolve(names: Sequence[str], manifests: Sequence[Manifest], all_: bool = False,
            config_tools: dict[str, str] | None = None) -> list[Manifest]:
    """The manifests named by ``names`` (env or tool names), in manifest order.

    ``config_tools`` maps the tool names of a ``tools.yaml`` to their family; such a name
    resolves to the environment that lists the family, so ``detect_grasps`` configured
    with ``family: anygrasp`` means ``anygrasp``.
    """
    if all_:
        if names:
            raise UsageError("give tool names or --all, not both")
        return list(manifests)
    if not names:
        raise UsageError("name a tool or an environment, or pass --all; known "
                           "environments: " + ", ".join(m.name for m in manifests))
    picked: list[str] = []
    for name in names:
        hits = [m for m in manifests if m.name == name]
        if not hits and config_tools and name in config_tools:
            hits = [m for m in manifests if config_tools[name] in m.families]
            if not hits:
                raise UsageError(f"tool {name!r} of the config has family "
                                   f"{config_tools[name]!r}, which no environment provides")
        if not hits:
            hits = [m for m in manifests if name in m.tools]
        if len(hits) > 1:
            raise UsageError(f"{name!r} is provided by several environments; name one of: "
                               + ", ".join(m.name for m in hits))
        if not hits:
            tools = sorted({t for m in manifests for t in m.tools})
            raise UsageError(f"unknown tool or environment {name!r}; environments: "
                               + ", ".join(m.name for m in manifests)
                               + "; tools: " + ", ".join(tools))
        if hits[0].name not in picked:
            picked.append(hits[0].name)
    return [m for m in manifests if m.name in picked]


def uv_venv(m: Manifest, home: Path) -> Path:
    """The uv environment of ``m``: ``<home>/venvs/<env>``."""
    return home / "venvs" / m.name


def conda_prefix(m: Manifest, home: Path) -> Path:
    return home / "conda" / m.name


def env_python(m: Manifest, home: Path, kind: str) -> Path:
    prefix = uv_venv(m, home) if kind == "uv" else conda_prefix(m, home)
    return prefix / "bin" / "python"


def placeholders(m: Manifest, home: Path, kind: str) -> dict[str, str]:
    """The values of ``{env_dir} {python} {home} {src:<name>} {weights:<name>}``."""
    values = {"env_dir": str(m.env_dir), "python": str(env_python(m, home, kind)),
              "home": str(home)}
    values.update({f"src:{s.name}": str(home / "src" / s.name) for s in m.sources})
    values.update({f"weights:{w.name}": str(home / "weights" / w.name) for w in m.weights})
    return values


def fill(text: str, values: dict[str, str], shell: bool = False) -> str:
    """Replace the placeholders in ``text``; in a shell command the values are quoted."""
    def sub(match: re.Match) -> str:
        key = match.group(1)
        if key not in values:
            raise InstallError(f"unknown placeholder {{{key}}} in {text!r}")
        return shlex.quote(values[key]) if shell else values[key]

    return _PLACEHOLDER_RE.sub(sub, text)


def fill_args(value: Any, values: dict[str, str]) -> Any:
    """``[args]`` with the placeholders of every string filled in."""
    if isinstance(value, str):
        return fill(value, values)
    if isinstance(value, dict):
        return {k: fill_args(v, values) for k, v in value.items()}
    if isinstance(value, list):
        return [fill_args(v, values) for v in value]
    return value


# --------------------------------------------------------------------------- subprocesses


def log(msg: str) -> None:
    print(f"[hitool] {msg}", file=sys.stderr, flush=True)


def _cmd_text(cmd: Sequence[str] | str) -> str:
    return cmd if isinstance(cmd, str) else shlex.join([str(c) for c in cmd])


def run(cmd: Sequence[str] | str, step: str, cwd: Path | None = None,
        env: dict[str, str] | None = None) -> None:
    """Run ``cmd`` with its output on the terminal; raise :class:`InstallError` on failure.

    A string is a shell command (``bash -c``), a list is run as is.
    """
    argv = ["bash", "-c", cmd] if isinstance(cmd, str) else [str(c) for c in cmd]
    log(f"{step}: $ {_cmd_text(cmd)}")
    try:
        proc = subprocess.run(argv, cwd=cwd, env=env, check=False)
    except OSError as exc:
        raise InstallError(f"{step}: cannot run {_cmd_text(cmd)}: {exc}") from exc
    if proc.returncode != 0:
        raise InstallError(f"{step} failed (exit {proc.returncode}): {_cmd_text(cmd)}")


def passes(cmd: Sequence[str] | str, cwd: Path | None = None,
           env: dict[str, str] | None = None) -> bool:
    """Whether ``cmd`` exits 0 (output hidden); used for ``check`` commands."""
    argv = ["bash", "-c", cmd] if isinstance(cmd, str) else [str(c) for c in cmd]
    try:
        proc = subprocess.run(argv, cwd=cwd, env=env, check=False,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return False
    return proc.returncode == 0


def output(cmd: Sequence[str], cwd: Path | None = None) -> str | None:
    """The stripped stdout of ``cmd``, or None if it fails."""
    try:
        proc = subprocess.run([str(c) for c in cmd], cwd=cwd, check=False,
                              capture_output=True, text=True)
    except OSError:
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def find_exe(kind: str) -> str:
    """The ``uv`` / ``conda`` / ``git`` executable, or a clear error."""
    if kind == "conda":
        exe = os.environ.get("CONDA_EXE") or shutil.which("conda") or shutil.which("mamba")
        hint = "install Miniconda/Miniforge or set CONDA_EXE (or use --env uv)"
    elif kind == "uv":
        exe = shutil.which("uv")
        hint = "install it: https://docs.astral.sh/uv/getting-started/installation/ " \
               "(or use --env conda)"
    else:
        exe = shutil.which(kind)
        hint = f"install {kind}"
    if not exe:
        raise InstallError(f"{kind} not found on PATH: {hint}")
    return exe


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- sources


def source_dir(src: Source, home: Path) -> Path:
    return home / "src" / src.name


def source_head(path: Path) -> str | None:
    """The commit checked out in ``path``, or None if it is not a git checkout."""
    if not (path / ".git").exists():
        return None
    return output(["git", "-C", path, "rev-parse", "HEAD"])


def source_ready(src: Source, home: Path) -> bool:
    return source_head(source_dir(src, home)) == src.commit


def fetch_source(src: Source, home: Path) -> None:
    """Clone ``src`` into ``$HOME/src/<name>`` at its commit; skip if already there.

    An existing checkout at another commit is moved to the pinned commit only if it has no
    local changes; otherwise this stops and says so.
    """
    dest = source_dir(src, home)
    step = f"source {src.name}"
    git = find_exe("git")
    if not dest.exists():
        if src.notice:
            log(f"{step}: NOTICE: {src.notice}")
        if src.license:
            log(f"{step}: license: {src.license}")
    if dest.exists():
        head = source_head(dest)
        if head == src.commit:
            log(f"{step}: at {src.commit[:12]}, skipped")
            return
        if head is None:
            raise InstallError(f"{step}: {dest} exists but is not a git checkout; move it "
                               "away and run again")
        dirty = output([git, "-C", dest, "status", "--porcelain", "--untracked-files=no"])
        if dirty is None or dirty:
            raise InstallError(f"{step}: {dest} is at {head[:12]} with local changes, not at "
                               f"the pinned {src.commit[:12]}; commit or discard them (or "
                               "move the directory away) and run again")
        if not passes([git, "-C", dest, "cat-file", "-e", f"{src.commit}^{{commit}}"]):
            run([git, "-C", dest, "fetch", "origin"], step)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        partial = dest.with_name(dest.name + ".partial")
        if partial.exists():
            shutil.rmtree(partial)
        run([git, "clone", src.url, partial], step)
        partial.rename(dest)
    run([git, "-C", dest, "checkout", "--quiet", "--detach", src.commit], step)
    if (dest / ".gitmodules").is_file():
        run([git, "-C", dest, "submodule", "update", "--init", "--recursive"], step)


def pip_install(kind: str, python: Path, *spec: str) -> list[str]:
    """The command that pip-installs ``spec`` into the environment of ``python``.

    A uv venv has no pip, so it goes through ``uv pip``; a conda env uses its own pip.
    """
    if kind == "uv":
        return [find_exe("uv"), "pip", "install", "--python", str(python), *spec]
    return [str(python), "-m", "pip", "install", *spec]


def _env_root(python: Path) -> Path:
    return python.parent.parent


def link_source(src: Source, home: Path, python: Path, kind: str) -> None:
    """Put ``src`` into the environment of ``python``.

    ``editable``: ``pip install -e``; ``path``: a ``.pth`` file in site-packages (the
    checkout goes on ``sys.path``); ``none``: nothing. A stamp file in the environment
    records the commit, so a second install skips it.
    """
    if src.install == "none":
        return
    step = f"source {src.name} ({src.install})"
    stamp = _env_root(python) / f".hitool-src-{src.name}"
    if stamp.is_file() and stamp.read_text().strip() == src.commit:
        log(f"{step}: already in the environment, skipped")
        return
    path = source_dir(src, home)
    if src.install == "editable":
        run(pip_install(kind, python, "-e", str(path)), step)
    else:
        site = output([python, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"])
        if not site:
            raise InstallError(f"{step}: cannot find site-packages of {python}")
        (Path(site) / f"hitool-src-{src.name}.pth").write_text(f"{path}\n")
        log(f"{step}: added {path} to sys.path of {python}")
    stamp.write_text(src.commit + "\n")


# --------------------------------------------------------------------------- weights


def weights_dir(w: Weights, home: Path) -> Path:
    return home / "weights" / w.name


def weights_ready(w: Weights, home: Path) -> bool:
    """Whether ``w`` was downloaded (and verified) with the manifest's current pin."""
    root = weights_dir(w, home)
    try:
        stamp = json.loads((root / WEIGHTS_STAMP).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if stamp != w.stamp():
        return False
    return w.dest is None or (root / w.dest).is_file()


def _write_stamp(w: Weights, home: Path) -> None:
    path = weights_dir(w, home) / WEIGHTS_STAMP
    path.write_text(json.dumps(w.stamp(), indent=2) + "\n", encoding="utf-8")


def _hf_token() -> str | None:
    """The Hugging Face token: ``$HF_TOKEN`` or the one ``hf auth login`` saved."""
    try:
        from huggingface_hub import get_token
    except ImportError:  # huggingface_hub < 0.20
        from huggingface_hub import HfFolder
        return HfFolder.get_token()
    return get_token()


def hf_endpoint() -> str | None:
    """``$HF_ENDPOINT`` when it points somewhere other than huggingface.co, else None."""
    endpoint = os.environ.get("HF_ENDPOINT", "").strip().rstrip("/")
    if not endpoint or endpoint in ("https://huggingface.co", "https://hf.co"):
        return None
    return endpoint


def gated_message(w: Weights) -> str:
    return (f"weights {w.name}: {w.repo_id} is gated. Request access on {w.page} (log in, "
            "accept the conditions), then give hitool a token of that account: "
            "`hf auth login`, or export HF_TOKEN=hf_...")


def fetch_weights(w: Weights, home: Path) -> None:
    """Download ``w`` into ``$HOME/weights/<name>``; skip if already there at the same pin."""
    step = f"weights {w.name}"
    if weights_ready(w, home):
        log(f"{step}: ready, skipped")
        return
    if w.notice:
        log(f"{step}: NOTICE: {w.notice}")
    if w.license:
        log(f"{step}: license: {w.license}")
    root = weights_dir(w, home)
    root.mkdir(parents=True, exist_ok=True)
    if w.repo_id is not None:
        _fetch_hf(w, root, step)
    else:
        _fetch_url(w, root, step)
    _write_stamp(w, home)
    log(f"{step}: ready in {root}")


def _fetch_hf(w: Weights, root: Path, step: str) -> None:
    try:
        import huggingface_hub
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise InstallError("downloading weights needs huggingface_hub: "
                           "pip install 'hitool[install]'") from exc
    endpoint = hf_endpoint()
    if endpoint is None:
        token: Any = _hf_token()
        if w.gated and not token:
            raise InstallError(gated_message(w))
    else:
        # A mirror never gets the user's token, so gated repos can't come from one.
        if w.gated:
            raise InstallError(f"{step}: {w.repo_id} is gated, so it is downloaded only from "
                               f"huggingface.co (HF_ENDPOINT is {endpoint}); unset HF_ENDPOINT "
                               "for this one")
        token = False
        log(f"{step}: using the mirror {endpoint} without a token")
    log(f"{step}: {w.repo_id}@{w.revision} -> {root}")
    errors = huggingface_hub.utils
    try:
        snapshot_download(repo_id=w.repo_id, repo_type=w.repo_type, revision=w.revision,
                          allow_patterns=w.allow_patterns, local_dir=str(root), token=token)
    except getattr(errors, "GatedRepoError", ()) as exc:
        raise InstallError(gated_message(w) + f" ({exc.__class__.__name__})") from exc
    except getattr(errors, "RevisionNotFoundError", ()) as exc:
        raise InstallError(f"{step}: revision {w.revision} not found in {w.repo_id}") from exc
    except getattr(errors, "RepositoryNotFoundError", ()) as exc:
        raise InstallError(f"{step}: {w.repo_id} not found (or private: log in with "
                           "`hf auth login`)") from exc
    except Exception as exc:  # network errors and the like
        raise InstallError(f"{step}: download of {w.repo_id}@{w.revision} failed: "
                           f"{exc}") from exc
    if endpoint is not None:
        verify_lfs(w, root, step)


def lfs_hashes(w: Weights) -> dict[str, str]:
    """``{path: sha256}`` of the LFS files of ``w`` at its revision, from huggingface.co."""
    from huggingface_hub import HfApi

    api = HfApi(endpoint="https://huggingface.co")
    info = (api.dataset_info if w.repo_type == "dataset" else api.model_info)(
        w.repo_id, revision=w.revision, files_metadata=True, token=False)
    return {s.rfilename: s.lfs.sha256 for s in info.siblings or [] if s.lfs}


def verify_lfs(w: Weights, root: Path, step: str) -> None:
    """Check every downloaded LFS file against huggingface.co's sha256 (after a mirror)."""
    try:
        hashes = lfs_hashes(w)
    except Exception as exc:
        raise InstallError(f"{step}: downloaded from a mirror, but cannot get the sha256 list "
                           f"from huggingface.co to check it: {exc}") from exc
    checked = 0
    for name, sha in hashes.items():
        path = root / name
        if not path.is_file():
            continue
        got = _sha256_file(path)
        if got != sha:
            path.unlink()
            raise InstallError(f"{step}: {name} from the mirror has sha256 {got}, but "
                               f"huggingface.co says {sha}; the file was deleted")
        checked += 1
    log(f"{step}: {checked} LFS file(s) match huggingface.co's sha256")


def _fetch_url(w: Weights, root: Path, step: str) -> None:
    dest = root / str(w.dest)
    if dest.is_file() and _sha256_file(dest) == w.sha256:
        log(f"{step}: {dest.name} already there, sha256 ok")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".partial")
    log(f"{step}: {w.url} -> {dest}")
    h = hashlib.sha256()
    try:
        with urlopen(str(w.url)) as resp, open(partial, "wb") as f:
            for chunk in iter(lambda: resp.read(1 << 20), b""):
                f.write(chunk)
                h.update(chunk)
    except OSError as exc:
        partial.unlink(missing_ok=True)
        raise InstallError(f"{step}: download of {w.url} failed: {exc}") from exc
    got = h.hexdigest()
    if got != w.sha256:
        partial.unlink(missing_ok=True)
        raise InstallError(f"{step}: sha256 mismatch for {w.url}: expected {w.sha256}, "
                           f"got {got}; the file was not kept")
    os.replace(partial, dest)


def urlopen(url: str) -> Any:
    """``urllib.request.urlopen`` (a module function so tests can replace it)."""
    from urllib.request import urlopen as _urlopen

    return _urlopen(url, timeout=60)


# --------------------------------------------------------------------------- environments


def step_env(m: Manifest, home: Path, kind: str) -> dict[str, str]:
    """The process environment of build / check / manual commands: the env's bin first."""
    env = dict(os.environ)
    bin_dir = env_python(m, home, kind).parent
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    env[HOME_ENV] = str(home)
    if kind == "conda":
        env["CONDA_PREFIX"] = str(bin_dir.parent)
    else:
        env["VIRTUAL_ENV"] = str(bin_dir.parent)
    return env


def check_kind(m: Manifest, kind: str) -> None:
    """Raise :class:`InstallError` if ``m`` cannot be installed as a ``kind`` environment."""
    if kind not in m.envs:
        note = f" {m.envs_note}" if m.envs_note else ""
        raise UsageError(f"environment {m.name} supports only --env {' / '.join(m.envs)}, "
                           f"not --env {kind}.{note}")


def env_ready(m: Manifest, home: Path, kind: str) -> bool:
    """Whether the environment exists and hitool imports in it."""
    python = env_python(m, home, kind)
    return python.is_file() and passes([python, "-c", "import hitool"])


def _conda_spec(m: Manifest) -> Path:
    path = m.env_dir / "environment.yml"
    if not path.is_file():
        raise InstallError(f"environment {m.name}: {path} not found; this environment has no "
                           "conda recipe, use --env uv")
    return path


def build_uv(m: Manifest, home: Path) -> None:
    step = f"env {m.name} (uv)"
    if not (m.env_dir / "uv.lock").is_file():
        raise InstallError(f"{step}: {m.env_dir / 'uv.lock'} not found")
    env = dict(os.environ, UV_PROJECT_ENVIRONMENT=str(uv_venv(m, home)))
    run([find_exe("uv"), "sync", "--frozen", "--project", str(m.env_dir)], step, env=env)


def build_conda(m: Manifest, home: Path, root: Path) -> None:
    """Create (or update) the conda prefix, then pip-install hitool itself into it."""
    step = f"env {m.name} (conda)"
    spec = _conda_spec(m)
    prefix = conda_prefix(m, home)
    python = prefix / "bin" / "python"
    stamp = prefix / CONDA_STAMP
    digest = _sha256_file(spec)
    if python.is_file() and stamp.is_file() and stamp.read_text().strip() == digest:
        log(f"{step}: {prefix} built from this environment.yml, skipped")
    else:
        conda = find_exe("conda")
        if (prefix / "conda-meta").is_dir():
            run([conda, "env", "update", "-p", str(prefix), "-f", str(spec), "--prune"], step)
        else:
            prefix.parent.mkdir(parents=True, exist_ok=True)
            run([conda, "env", "create", "-p", str(prefix), "-f", str(spec)], step)
        if not python.is_file():
            raise InstallError(f"{step}: {python} missing after conda; does environment.yml "
                               "list python?")
        stamp.write_text(digest + "\n")
    self_stamp = prefix / ".hitool-self"
    if self_stamp.is_file() and self_stamp.read_text().strip() == str(root) \
            and passes([python, "-c", "import hitool"]):
        log(f"{step}: hitool already installed from {root}, skipped")
        return
    run([str(python), "-m", "pip", "install", "-e", str(root)], f"{step}: hitool")
    self_stamp.write_text(f"{root}\n")


def run_builds(m: Manifest, home: Path, kind: str) -> None:
    values = placeholders(m, home, kind)
    env = step_env(m, home, kind)
    for b in m.build:
        step = f"build {b.name}"
        if b.check and passes(fill(b.check, values, shell=True), cwd=m.env_dir, env=env):
            log(f"{step}: check passes, skipped")
            continue
        run(fill(str(b.run), values, shell=True), step, cwd=m.env_dir, env=env)
        if b.check and not passes(fill(b.check, values, shell=True), cwd=m.env_dir, env=env):
            raise InstallError(f"{step}: ran, but its check still fails: "
                               f"{fill(b.check, values, shell=True)}")


def manual_met(m: Manifest, step: Step, home: Path, kind: str) -> bool:
    values = placeholders(m, home, kind)
    return passes(fill(str(step.check), values, shell=True), cwd=m.env_dir,
                  env=step_env(m, home, kind))


def system_met(m: Manifest, step: Step, home: Path, kind: str) -> bool:
    """Whether a ``[[system]]`` check passes; it runs on the host, not in the environment."""
    values = placeholders(m, home, kind)
    return passes(fill(str(step.check), values, shell=True), cwd=m.env_dir)


def unmet_system(m: Manifest, home: Path, kind: str) -> list[Step]:
    """The ``[[system]]`` steps of ``m`` whose check fails on this computer."""
    return [s for s in m.system if not system_met(m, s, home, kind)]


def system_message(m: Manifest, steps: Sequence[Step], home: Path, kind: str) -> str:
    values = placeholders(m, home, kind)
    return "; ".join(f"{s.name}: {fill(s.instructions, values)}" for s in steps)


# --------------------------------------------------------------------------- commands


def snippet(m: Manifest, home: Path, kind: str) -> str:
    """A ``tools:`` block for ``tools.yaml`` with the env's python and every path filled in."""
    import yaml

    values = placeholders(m, home, kind)
    tools = []
    for tool in m.tools:
        entry: dict[str, Any] = {"name": tool, "family": m.family_of(tool),
                                 "python": str(env_python(m, home, kind)),
                                 "device": "auto" if m.gpu else "cpu"}
        if tool in m.gpu_memory_mb:
            entry["gpu_memory_mb"] = m.gpu_memory_mb[tool]
        if m.args:
            entry["args"] = fill_args(m.args, values)
        tools.append(entry)
    text = yaml.safe_dump({"tools": tools}, sort_keys=False, default_flow_style=False)
    return f"# {m.name} ({kind}); paste under tools: in tools.yaml\n{text}"


def install(manifests: Iterable[Manifest], home: Path, kind: str = "uv",
            weights: bool = True, root: Path | None = None, print_snippet: bool = True) -> int:
    """Install every manifest: sources, weights, the environment, builds; check manual steps.

    Returns :data:`EXIT_OK` when ready, :data:`EXIT_FAIL` when a ``[[manual]]`` step is
    unmet. Raises
    :class:`InstallError` (naming the step and command) when an automatic step fails, or
    before anything is done when a ``[[system]]`` step is unmet.
    """
    if kind not in ENV_KINDS:
        raise UsageError(f"--env must be one of {', '.join(ENV_KINDS)}")
    root = root or repo_root()
    manifests = list(manifests)
    for m in manifests:
        check_kind(m, kind)
    for m in manifests:
        missing = unmet_system(m, home, kind)
        if missing:
            raise InstallError(f"environment {m.name} needs on this computer (hitool does not "
                               f"install these): {system_message(m, missing, home, kind)}")
    unmet: list[tuple[Manifest, Step]] = []
    snippets = []
    for m in manifests:
        log(f"== {m.name} ({kind}) into {home}")
        for src in m.sources:
            fetch_source(src, home)
        if weights:
            for w in m.weights:
                fetch_weights(w, home)
        if kind == "uv":
            build_uv(m, home)
        else:
            build_conda(m, home, root)
        python = env_python(m, home, kind)
        for src in m.sources:
            link_source(src, home, python, kind)
        run_builds(m, home, kind)
        for step in m.manual:
            if manual_met(m, step, home, kind):
                log(f"manual {step.name}: done")
            else:
                unmet.append((m, step))
                log(f"manual {step.name}: NOT DONE. {fill(step.instructions, placeholders(m, home, kind))}")
        snippets.append(snippet(m, home, kind))
    if print_snippet:
        print("\n".join(snippets), flush=True)
    if unmet:
        log("installed, but these manual steps are not done (the tools will not start "
            "until they are):")
        for m, step in unmet:
            log(f"  {m.name}: {step.name}: {fill(step.instructions, placeholders(m, home, kind))}")
        log("check again with `hitool status`")
        return EXIT_FAIL
    return EXIT_OK


def fetch(manifests: Iterable[Manifest], home: Path) -> int:
    """Only the sources and weights, no environment."""
    for m in manifests:
        log(f"== {m.name}: sources and weights into {home}")
        for src in m.sources:
            fetch_source(src, home)
        for w in m.weights:
            fetch_weights(w, home)
    return 0


def status_lines(m: Manifest, home: Path) -> tuple[list[str], bool]:
    """What is ready for ``m``, one line per item, and whether the tools can run.

    Ready means: the uv or the conda environment exists, every source and weights entry is
    in place, and every manual step's check passes. Build checks run in each existing env.
    """
    ok = "ok"
    lines = [f"{m.name}  tools: {', '.join(m.tools)}"]
    kinds = []
    for kind in ENV_KINDS:
        if kind not in m.envs or (kind == "conda"
                                  and not (m.env_dir / "environment.yml").is_file()):
            continue
        ready = env_ready(m, home, kind)
        if ready:
            kinds.append(kind)
        lines.append(f"  env {kind:<6} {ok if ready else 'missing':<8} "
                     f"{env_python(m, home, kind)}")
    good = bool(kinds)
    for src in m.sources:
        ready = source_ready(src, home)
        good &= ready
        head = source_head(source_dir(src, home))
        state = ok if ready else ("missing" if head is None else f"at {head[:12]}")
        lines.append(f"  source {src.name:<20} {state:<8} {src.commit[:12]}")
    for w in m.weights:
        ready = weights_ready(w, home)
        good &= ready
        gated = ", gated" if w.gated else ""
        lic = f" [{w.license}{gated}]" if w.license or w.gated else ""
        lines.append(f"  weights {w.name:<19} {ok if ready else 'missing':<8} "
                     f"{weights_dir(w, home)}{lic}")
    for kind in kinds:
        values = placeholders(m, home, kind)
        env = step_env(m, home, kind)
        for b in m.build:
            if b.check:
                ready = passes(fill(b.check, values, shell=True), cwd=m.env_dir, env=env)
                good &= ready
                lines.append(f"  build ({kind}) {b.name:<14} {ok if ready else 'missing'}")
    kind = kinds[0] if kinds else m.envs[0]
    for step in m.system:
        ready = system_met(m, step, home, kind)
        good &= ready
        lines.append(f"  system {step.name:<20} {ok if ready else 'MISSING'}")
        if not ready:
            lines.append(f"      {fill(step.instructions, placeholders(m, home, kind))}")
    for step in m.manual:
        ready = manual_met(m, step, home, kind)
        good &= ready
        lines.append(f"  manual {step.name:<20} {ok if ready else 'NOT DONE'}")
        if not ready:
            lines.append(f"      {fill(step.instructions, placeholders(m, home, kind))}")
    lines[0] += "  -> " + ("ready" if good else "not ready")
    return lines, good


def status(manifests: Iterable[Manifest], home: Path) -> int:
    """Print the status of every manifest; 0 if all are ready, 1 otherwise."""
    print(f"HITOOL_HOME={home}")
    all_good = True
    for m in manifests:
        lines, good = status_lines(m, home)
        all_good &= good
        print("\n".join(lines))
    return 0 if all_good else 1
