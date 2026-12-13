"""``tools.yaml``: every tool, its environment and resources, plus profiles and the gateway.

Example::

    tools:
      - name: echo
        family: echo
        args: {inline_max: 16}
        port: 0
    profiles:
      default: [echo]
    gateway:
      transport: stdio

Relative ``project`` and ``output_dir`` paths (and ``python`` paths that contain a
``/``) are resolved against the directory of the YAML file. ``output_dir`` defaults to
``$HITOOL_HOME/outputs``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_PROFILE = "default"
TRANSPORTS = ("stdio", "http")

_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}$")
_DEVICE_RE = re.compile(r"^(auto|cpu|cuda|cuda:\d+)$")

_TOOL_KEYS = {
    "name", "family", "args", "python", "project", "device", "gpu_memory_mb", "port",
    "weights_revision", "max_concurrency",
}
_GATEWAY_KEYS = {"host", "port", "transport", "output_dir"}
_TOP_KEYS = {"tools", "profiles", "gateway"}


class ConfigError(ValueError):
    """``tools.yaml`` is malformed."""


@dataclass
class ToolConfig:
    """One tool entry. ``python`` and ``project`` are alternatives; neither means this interpreter."""

    name: str
    family: str
    args: dict[str, Any] = field(default_factory=dict)
    python: str | None = None
    project: str | None = None
    device: str = "cpu"
    gpu_memory_mb: int | None = None
    port: int = 0
    weights_revision: str | None = None
    max_concurrency: int = 1

    def __post_init__(self) -> None:
        where = f"tool {self.name!r}"
        if not isinstance(self.name, str) or not _NAME_RE.match(self.name):
            raise ConfigError(f"{where}: name must match {_NAME_RE.pattern}")
        if not isinstance(self.family, str) or not self.family:
            raise ConfigError(f"{where}: family is required")
        if not isinstance(self.args, dict):
            raise ConfigError(f"{where}: args must be a mapping")
        if self.python and self.project:
            raise ConfigError(f"{where}: set either python or project, not both")
        if not isinstance(self.device, str) or not _DEVICE_RE.match(self.device):
            raise ConfigError(f"{where}: device must be auto, cpu, cuda or cuda:<n>")
        if self.gpu_memory_mb is not None and (
            not isinstance(self.gpu_memory_mb, int) or self.gpu_memory_mb < 0
        ):
            raise ConfigError(f"{where}: gpu_memory_mb must be a non-negative integer")
        if not isinstance(self.port, int) or not 0 <= self.port <= 65535:
            raise ConfigError(f"{where}: port must be 0..65535 (0 picks a free port)")
        if not isinstance(self.max_concurrency, int) or self.max_concurrency < 1:
            raise ConfigError(f"{where}: max_concurrency must be an integer >= 1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "family": self.family, "args": dict(self.args),
            "python": self.python, "project": self.project, "device": self.device,
            "gpu_memory_mb": self.gpu_memory_mb, "port": self.port,
            "weights_revision": self.weights_revision, "max_concurrency": self.max_concurrency,
        }


def default_output_dir() -> Path:
    """``$HITOOL_HOME/outputs``: where results and logs go when ``output_dir`` is not set."""
    from hitool.install import home_dir

    return home_dir() / "outputs"


@dataclass
class GatewayConfig:
    host: str = "127.0.0.1"
    port: int = 8765
    transport: str = "stdio"
    #: Default: ``$HITOOL_HOME/outputs`` (``~/.cache/hitool/outputs``), see :func:`default_output_dir`.
    output_dir: str = ""

    def __post_init__(self) -> None:
        if not self.output_dir:
            self.output_dir = str(default_output_dir())
        if self.transport not in TRANSPORTS:
            raise ConfigError(f"gateway: transport must be one of {TRANSPORTS}")
        if not isinstance(self.port, int) or not 0 <= self.port <= 65535:
            raise ConfigError("gateway: port must be 0..65535")


@dataclass
class HubConfig:
    tools: list[ToolConfig] = field(default_factory=list)
    profiles: dict[str, list[str]] = field(default_factory=dict)
    gateway: GatewayConfig = field(default_factory=GatewayConfig)
    path: Path | None = None

    def __post_init__(self) -> None:
        seen = set()
        for t in self.tools:
            if t.name in seen:
                raise ConfigError(f"duplicate tool name {t.name!r}")
            seen.add(t.name)
        for prof, names in self.profiles.items():
            if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
                raise ConfigError(f"profile {prof!r}: must be a list of tool names")
            missing = [n for n in names if n not in seen]
            if missing:
                raise ConfigError(f"profile {prof!r}: unknown tool(s) {', '.join(missing)}")

    def tool(self, name: str) -> ToolConfig:
        for t in self.tools:
            if t.name == name:
                return t
        raise ConfigError(f"no tool named {name!r} in the config")

    def select(self, profile: str | None = None) -> list[ToolConfig]:
        """Tools of ``profile``. With no profile: the ``default`` profile if defined, else all."""
        if profile is None:
            if DEFAULT_PROFILE not in self.profiles:
                return list(self.tools)
            profile = DEFAULT_PROFILE
        if profile not in self.profiles:
            raise ConfigError(f"unknown profile {profile!r}; known: {sorted(self.profiles)}")
        return [self.tool(n) for n in self.profiles[profile]]


def parse_config(raw: Any, base_dir: Path | None = None) -> HubConfig:
    """Build a :class:`HubConfig` from the loaded YAML mapping."""
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigError("the config must be a mapping")
    _check_keys(raw, _TOP_KEYS, "top level")
    tools_raw = raw.get("tools") or []
    if not isinstance(tools_raw, list):
        raise ConfigError("tools must be a list")
    tools = []
    for i, entry in enumerate(tools_raw):
        if not isinstance(entry, dict):
            raise ConfigError(f"tools[{i}] must be a mapping")
        _check_keys(entry, _TOOL_KEYS, f"tools[{i}]")
        for key in ("name", "family"):
            if key not in entry:
                raise ConfigError(f"tools[{i}]: {key} is required")
        entry = dict(entry)
        entry["args"] = entry.get("args") or {}
        if base_dir is not None:
            if entry.get("project"):
                entry["project"] = str(_resolve(entry["project"], base_dir))
            if entry.get("python") and "/" in str(entry["python"]):
                entry["python"] = str(_resolve(entry["python"], base_dir))
        tools.append(ToolConfig(**entry))
    profiles = raw.get("profiles") or {}
    if not isinstance(profiles, dict):
        raise ConfigError("profiles must be a mapping of name -> list of tools")
    gw_raw = raw.get("gateway") or {}
    if not isinstance(gw_raw, dict):
        raise ConfigError("gateway must be a mapping")
    _check_keys(gw_raw, _GATEWAY_KEYS, "gateway")
    gw = GatewayConfig(**gw_raw)
    if base_dir is not None:
        gw.output_dir = str(_resolve(gw.output_dir, base_dir))
    return HubConfig(tools=tools, profiles={str(k): v for k, v in profiles.items()}, gateway=gw)


def load_config(path: str | Path) -> HubConfig:
    """Read and validate a ``tools.yaml`` file."""
    import yaml

    path = Path(path).expanduser().resolve()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML: {exc}") from None
    cfg = parse_config(raw, base_dir=path.parent)
    cfg.path = path
    return cfg


def _resolve(value: str, base_dir: Path) -> Path:
    p = Path(str(value)).expanduser()
    return p if p.is_absolute() else (base_dir / p).resolve()


def _check_keys(d: dict[str, Any], allowed: set, where: str) -> None:
    extra = sorted(set(d) - allowed)
    if extra:
        raise ConfigError(f"{where}: unknown key(s) {', '.join(map(str, extra))}")
