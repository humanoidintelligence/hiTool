"""``hitool up``: start the workers of a profile, wait until they are healthy, then the gateway.

The pieces are plain functions so they can be tested without GPUs or real models:
:func:`assign_devices` (``device: auto`` by free GPU memory), :func:`worker_command`
(``python:`` / ``project:`` / current interpreter), :class:`Launcher` (processes, health
polling, cleanup). Workers run in their own process group and also exit on their own if
the launcher disappears (``--parent-pid``).
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from hitool.config import HubConfig, ToolConfig

#: Name of the file in the gateway ``output_dir`` that lists running workers.
WORKERS_FILE = "workers.json"

GpuQuery = Callable[[], Optional[list[int]]]


class LaunchError(RuntimeError):
    """A worker could not be placed or did not come up."""


def query_gpu_free_mb() -> list[int] | None:
    """Free memory (MiB) per GPU from ``nvidia-smi``, or ``None`` if it cannot be read."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
        values = [int(line.strip()) for line in out.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return values or None


def assign_devices(tools: list[ToolConfig], gpu_free_mb: GpuQuery = query_gpu_free_mb
                   ) -> dict[str, str]:
    """Resolve each tool's device. ``auto`` goes to the GPU with the most free memory that
    still fits ``gpu_memory_mb`` (counting earlier placements); no readable GPU means ``cpu``.
    """
    devices: dict[str, str] = {}
    auto = [t for t in tools if t.device == "auto"]
    free = gpu_free_mb() if auto else None
    remaining = list(free) if free else []
    for t in tools:
        if t.device != "auto":
            devices[t.name] = t.device
            continue
        if not remaining:
            devices[t.name] = "cpu"
            continue
        need = t.gpu_memory_mb or 0
        best = max(range(len(remaining)), key=lambda i: remaining[i])
        if remaining[best] < need:
            raise LaunchError(
                f"tool {t.name!r} needs {need} MiB of GPU memory; the most free on any GPU "
                f"is {remaining[best]} MiB"
            )
        remaining[best] -= need
        devices[t.name] = f"cuda:{best}"
    return devices


def worker_command(tool: ToolConfig, config_path: Path, device: str, port_file: str | None = None,
                   parent_pid: int | None = None) -> list[str]:
    """The command that starts ``tool``'s worker."""
    if tool.project:
        prefix = ["uv", "run", "--frozen", "--project", tool.project, "python"]
    else:
        prefix = [tool.python or sys.executable]
    cmd = prefix + [
        "-m", "hitool", "serve",
        "--config", str(config_path),
        "--tool", tool.name,
        "--device", device,
    ]
    if port_file:
        cmd += ["--port-file", port_file]
    if parent_pid:
        cmd += ["--parent-pid", str(parent_pid)]
    return cmd


def gateway_command(config_path: Path, workers: dict[str, str], transport: str,
                    host: str | None = None, port: int | None = None,
                    server_name: str | None = None) -> list[str]:
    """The command that starts the gateway. ``host`` / ``port`` override the config's.

    ``server_name`` sets the MCP server name (used for a single-tool gateway so each
    one announces itself by its tool name rather than the shared default).
    """
    cmd = [sys.executable, "-m", "hitool", "mcp", "--config", str(config_path),
           "--transport", transport]
    if host:
        cmd += ["--host", host]
    if port is not None:
        cmd += ["--port", str(port)]
    if server_name:
        cmd += ["--name", server_name]
    for name, url in workers.items():
        cmd += ["--worker", f"{name}={url}"]
    return cmd


def health_ok(url: str, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=timeout) as resp:
            return resp.status == 200
    except (OSError, ValueError):
        return False


def stop_process(proc: subprocess.Popen, grace: float = 5.0) -> None:
    """SIGTERM the process (its whole group if it leads one), then SIGKILL after ``grace``."""
    if proc.poll() is not None:
        return
    _signal(proc, signal.SIGTERM)
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        _signal(proc, getattr(signal, "SIGKILL", signal.SIGTERM))
        proc.wait(timeout=grace)


def _signal(proc: subprocess.Popen, sig: int) -> None:
    try:
        if os.name == "posix" and os.getpgid(proc.pid) == proc.pid:
            os.killpg(proc.pid, sig)
        else:
            proc.send_signal(sig)
    except (ProcessLookupError, PermissionError):
        pass


@dataclass
class Worker:
    tool: ToolConfig
    device: str
    command: list[str]
    proc: subprocess.Popen
    port_file: Path
    log_path: Path
    url: str | None = None


@dataclass
class Launcher:
    """Starts and stops the workers of one profile, and the gateway.

    Worker output goes to ``<output_dir>/logs/<tool>.log``, never to stdout: with the
    stdio transport, stdout belongs to the MCP connection.
    """

    config: HubConfig
    profile: str | None = None
    only: str | None = None  #: a single tool name: start just this tool, not a whole profile
    gpu_free_mb: GpuQuery = query_gpu_free_mb
    health_timeout: float = 120.0
    workers: list[Worker] = field(default_factory=list)
    gateway: subprocess.Popen | None = None

    def __post_init__(self) -> None:
        if self.config.path is None:
            raise LaunchError("the config must be loaded from a file (load_config)")
        self.output_dir = Path(self.config.gateway.output_dir)
        self._tmp = Path(tempfile.mkdtemp(prefix="hitool-up-"))

    def plan(self) -> list[tuple[ToolConfig, str, list[str]]]:
        """(tool, device, command) for every tool to start, without starting anything.

        A single tool when ``only`` is set, else the tools of ``profile``.
        """
        tools = [self.config.tool(self.only)] if self.only else self.config.select(self.profile)
        devices = assign_devices(tools, self.gpu_free_mb)
        return [
            (t, devices[t.name], worker_command(
                t, self.config.path, devices[t.name],
                port_file=str(self._tmp / f"{t.name}.port"), parent_pid=os.getpid()))
            for t in tools
        ]

    def start_workers(self) -> dict[str, str]:
        """Start every worker and wait for ``/health``. On failure stop them all and raise."""
        log_dir = self.output_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        try:
            for tool, device, cmd in self.plan():
                log_path = log_dir / f"{tool.name}.log"
                with open(log_path, "ab") as log:
                    proc = subprocess.Popen(
                        cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                        start_new_session=(os.name == "posix"),
                    )
                port_file = Path(cmd[cmd.index("--port-file") + 1])
                self.workers.append(Worker(tool, device, cmd, proc, port_file, log_path))
                _log(f"started {tool.name} on {device} (pid {proc.pid}, log {log_path})")
            self._wait_healthy()
        except BaseException:
            self.stop()
            raise
        urls = {w.tool.name: w.url for w in self.workers}
        self._write_workers_file(urls)
        return urls

    def _wait_healthy(self) -> None:
        deadline = time.monotonic() + self.health_timeout
        pending = list(self.workers)
        while pending:
            for w in list(pending):
                code = w.proc.poll()
                if code is not None:
                    raise LaunchError(
                        f"worker {w.tool.name!r} exited with code {code} before it was ready; "
                        f"see {w.log_path}"
                    )
                if w.url is None and w.port_file.is_file():
                    port = w.port_file.read_text(encoding="utf-8").strip()
                    if port:
                        w.url = f"http://127.0.0.1:{port}"
                if w.url is not None and health_ok(w.url, timeout=1.0):
                    _log(f"{w.tool.name} ready at {w.url}")
                    pending.remove(w)
            if pending and time.monotonic() > deadline:
                names = ", ".join(w.tool.name for w in pending)
                raise LaunchError(
                    f"worker(s) {names} not healthy after {self.health_timeout:g} s; "
                    f"see the logs in {self.output_dir / 'logs'}"
                )
            if pending:
                time.sleep(0.1)

    def _write_workers_file(self, urls: dict[str, str]) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / WORKERS_FILE
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"pid": os.getpid(), "workers": urls}, indent=2),
                       encoding="utf-8")
        tmp.replace(path)

    def start_gateway(self, urls: dict[str, str], transport: str | None = None,
                      host: str | None = None, port: int | None = None) -> subprocess.Popen:
        """Start the gateway; it inherits stdin / stdout (the MCP channel for stdio).

        ``host`` / ``port`` override ``gateway.host`` / ``gateway.port`` (http transport).
        """
        transport = transport or self.config.gateway.transport
        self.gateway = subprocess.Popen(
            gateway_command(self.config.path, urls, transport, host=host, port=port,
                            server_name=self.only))
        return self.gateway

    def run(self, transport: str | None = None, host: str | None = None,
            port: int | None = None) -> int:
        """Workers, then the gateway; block until the gateway exits or Ctrl-C; stop everything."""
        try:
            urls = self.start_workers()
            gw = self.start_gateway(urls, transport, host=host, port=port)
            return gw.wait()
        except KeyboardInterrupt:
            return 130
        finally:
            self.stop()

    def stop(self) -> None:
        """Stop the gateway and every worker (idempotent)."""
        if self.gateway is not None:
            stop_process(self.gateway)
        for w in reversed(self.workers):
            stop_process(w.proc)
        path = self.output_dir / WORKERS_FILE
        try:
            if path.is_file() and json.loads(path.read_text()).get("pid") == os.getpid():
                path.unlink()
        except (OSError, ValueError):
            pass
        shutil.rmtree(self._tmp, ignore_errors=True)


def read_workers_file(output_dir: str | Path) -> dict[str, str]:
    """Worker URLs written by a running ``hitool up``, or ``{}``."""
    path = Path(output_dir) / WORKERS_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {str(k): str(v) for k, v in data.get("workers", {}).items()}
    except (OSError, ValueError, AttributeError):
        return {}


def _log(msg: str) -> None:
    print(f"[hitool up] {msg}", file=sys.stderr, flush=True)