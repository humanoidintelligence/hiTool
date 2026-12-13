"""Command line: ``hitool serve | mcp | up | list | install | fetch | status``.

- ``serve``: run one worker (normally started by ``up``).
- ``mcp``: run the MCP gateway against running workers (needs the ``gateway`` extra).
- ``up``: start the workers of a profile (or one tool with ``--tool``), wait until they
  are healthy, then the gateway.
- ``list``: show the tools, profiles and registered families of a config.
- ``install`` / ``fetch`` / ``status``: set up model environments, upstream sources and
  weights from ``hitool/families/<env>/env/hitool-env.toml`` (see :mod:`hitool.install`).
- ``setup``: check this computer and install everything some tools need, with
  ``--check`` / ``--dry-run`` / ``--json`` (see :mod:`hitool.setup`).
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path

from hitool.config import TRANSPORTS, ConfigError, load_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hitool", description="Robot tools behind one interface.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("serve", help="run one tool worker")
    p.add_argument("--config", required=True, help="path of tools.yaml")
    p.add_argument("--tool", required=True, help="tool name in the config")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=None, help="default: the port in the config")
    p.add_argument("--device", default=None, help="default: the device in the config")
    p.add_argument("--port-file", default=None, help="write the bound port here when ready")
    p.add_argument("--parent-pid", type=int, default=None,
                   help="exit when this process is gone")

    p = sub.add_parser("mcp", help="run the MCP gateway")
    p.add_argument("--config", required=True)
    p.add_argument("--transport", choices=TRANSPORTS, default=None,
                   help="default: the transport in the config")
    p.add_argument("--worker", action="append", default=[], metavar="NAME=URL",
                   help="worker URL; default: the workers written by a running `hitool up`")
    p.add_argument("--name", default=None,
                   help="MCP server name (default: hitool)")
    _add_gateway_address(p)

    p = sub.add_parser("up", help="start the workers, then the gateway")
    p.add_argument("--config", required=True)
    grp = p.add_mutually_exclusive_group()
    grp.add_argument("--profile", default=None)
    grp.add_argument("--tool", default=None,
                     help="start just this one tool as its own single-tool MCP (not a profile)")
    p.add_argument("--transport", choices=TRANSPORTS, default=None)
    _add_gateway_address(p)
    p.add_argument("--health-timeout", type=float, default=120.0,
                   help="seconds to wait for the workers (default 120)")

    p = sub.add_parser("list", help="list tools, profiles and families")
    p.add_argument("--config", required=True)

    p = sub.add_parser("install", help="install model environments, sources and weights "
                                       "(needs the install extra)")
    _add_install_names(p)
    p.add_argument("--env", choices=("uv", "conda"), default="uv",
                   help="environment kind (default uv)")
    p.add_argument("--no-weights", action="store_true", help="skip the weight downloads")
    p.add_argument("--config", default=None,
                   help="tools.yaml: resolve its tool names by family, print project paths "
                        "relative to it")

    p = sub.add_parser("fetch", help="download only the sources and weights")
    _add_install_names(p)

    p = sub.add_parser("setup", help="check this computer and install what some tools need "
                                     "(a profile of tools.yaml, tool or environment names)")
    p.add_argument("names", nargs="*", metavar="TOOL",
                   help="tool or environment names (default with --config: the profile's tools)")
    p.add_argument("--all", action="store_true", help="every environment")
    p.add_argument("--config", default=None, help="tools.yaml: take the tools of a profile")
    p.add_argument("--profile", default=None,
                   help="profile of --config (default: default, else every tool)")
    p.add_argument("--env", choices=("auto", "uv", "conda"), default="auto",
                   help="environment kind (default auto: a ready one, else uv if installed, "
                        "else conda)")
    p.add_argument("--no-weights", action="store_true", help="skip the weight downloads")
    p.add_argument("--home", default=None, help="install root (default $HITOOL_HOME or "
                                                "~/.cache/hitool)")
    grp = p.add_mutually_exclusive_group()
    grp.add_argument("--check", action="store_true",
                     help="only check (no changes, no network); exit 0 if all is ready")
    grp.add_argument("--dry-run", action="store_true",
                     help="check, then list every step install would take, without running it")
    p.add_argument("--yes", "-y", action="store_true",
                   help="install without asking (needed when stdin is not a terminal)")
    p.add_argument("--json", action="store_true",
                   help="print one JSON object, schema 1 of the hi* setup commands (for agents)")

    p = sub.add_parser("status", help="show what is installed for each environment")
    p.add_argument("names", nargs="*", metavar="TOOL", help="tools or environments (default all)")
    p.add_argument("--home", default=None, help="install root (default $HITOOL_HOME or "
                                                "~/.cache/hitool)")
    return parser


def _add_install_names(p: argparse.ArgumentParser) -> None:
    p.add_argument("names", nargs="*", metavar="TOOL",
                   help="tool or environment names (detect_grasps: name the backend env, "
                        "anygrasp / contact_graspnet / graspgenx)")
    p.add_argument("--all", action="store_true", help="every environment")
    p.add_argument("--home", default=None, help="install root (default $HITOOL_HOME or "
                                                "~/.cache/hitool)")


def _add_gateway_address(p: argparse.ArgumentParser) -> None:
    p.add_argument("--host", default=None,
                   help="gateway host for the http transport; default: gateway.host in the config")
    p.add_argument("--port", type=int, default=None,
                   help="gateway port for the http transport; default: gateway.port in the config")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if args.command in ("install", "fetch", "status"):
        return cmd_install(args)
    if args.command == "setup":
        return cmd_setup(args)
    try:
        return {"serve": cmd_serve, "mcp": cmd_mcp, "up": cmd_up, "list": cmd_list}[
            args.command](args)
    except (ConfigError, OSError, KeyError) as exc:
        print(f"hitool {args.command}: {exc.args[0] if isinstance(exc, KeyError) else exc}",
              file=sys.stderr)
        return 2


def _watch_parent(pid: int) -> None:
    def loop() -> None:
        while True:
            time.sleep(1.0)
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                os._exit(0)
            except PermissionError:
                pass

    threading.Thread(target=loop, daemon=True, name="parent-watch").start()


def cmd_serve(args: argparse.Namespace) -> int:
    from hitool.families.base import get_family
    from hitool.worker.server import serve

    cfg = load_config(args.config)
    tool = cfg.tool(args.tool)
    family = get_family(tool.family)(**tool.args)
    device = args.device or tool.device
    family.output_dir = Path(cfg.gateway.output_dir)
    family.device = device
    family.weights_revision = tool.weights_revision
    if args.parent_pid:
        _watch_parent(args.parent_pid)
    serve(
        family,
        host=args.host,
        port=tool.port if args.port is None else args.port,
        max_concurrency=tool.max_concurrency,
        tool_name=tool.name,
        family_name=tool.family,
        device=device,
        port_file=args.port_file,
    )
    return 0


def _parse_workers(items: list[str]) -> dict[str, str]:
    workers: dict[str, str] = {}
    for item in items:
        name, sep, url = item.partition("=")
        if not sep or not name or not url:
            raise ConfigError(f"--worker expects NAME=URL, got {item!r}")
        workers[name] = url
    return workers


def _check_port(port: int | None) -> None:
    if port is not None and not 0 <= port <= 65535:
        raise ConfigError(f"--port must be 0..65535, got {port}")


def cmd_mcp(args: argparse.Namespace) -> int:
    _check_port(args.port)
    try:
        from hitool.gateway import Gateway, build_server, run_http, run_stdio
    except ImportError as exc:
        print(f"hitool mcp needs the gateway extra (pip install 'hitool[gateway]'): {exc}",
              file=sys.stderr)
        return 2
    from hitool.launch import read_workers_file
    from hitool.worker.client import WorkerError

    cfg = load_config(args.config)
    workers = _parse_workers(args.worker) or read_workers_file(cfg.gateway.output_dir)
    if not workers:
        print("hitool mcp: no workers. Start them with `hitool up`, or pass --worker NAME=URL.",
              file=sys.stderr)
        return 2
    try:
        gateway = Gateway(workers, cfg.gateway.output_dir)
    except WorkerError as exc:
        print(f"hitool mcp: {exc}", file=sys.stderr)
        return 1
    server = build_server(gateway, args.name) if args.name else build_server(gateway)
    transport = args.transport or cfg.gateway.transport
    if transport == "stdio":
        run_stdio(server)
    else:
        host = args.host or cfg.gateway.host
        run_http(server, host, cfg.gateway.port if args.port is None else args.port)
    return 0


def cmd_up(args: argparse.Namespace) -> int:
    from hitool.launch import Launcher, LaunchError

    _check_port(args.port)
    cfg = load_config(args.config)
    launcher = Launcher(cfg, profile=args.profile, only=args.tool,
                        health_timeout=args.health_timeout)

    def on_term(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, on_term)  # stop the workers on SIGTERM as on Ctrl-C
    try:
        return launcher.run(args.transport, host=args.host, port=args.port)
    except LaunchError as exc:
        print(f"hitool up: {exc}", file=sys.stderr)
        return 1


def cmd_list(args: argparse.Namespace) -> int:
    from hitool.families.base import list_families

    cfg = load_config(args.config)
    print("tools:")
    for t in cfg.tools:
        env = f"python={t.python}" if t.python else f"project={t.project}" if t.project else "-"
        print(f"  {t.name}  family={t.family}  device={t.device}  env={env}")
    print("profiles:")
    for name, names in cfg.profiles.items():
        print(f"  {name}: {', '.join(names)}")
    print("families: " + ", ".join(list_families()))
    return 0


def cmd_install(args: argparse.Namespace) -> int:
    """``install`` / ``fetch`` / ``status``; see :mod:`hitool.install`."""
    from hitool import install as inst

    try:
        home = inst.home_dir(args.home)
        manifests = inst.all_manifests()
        if args.command == "status":
            picked = inst.resolve(args.names, manifests) if args.names else manifests
            return inst.status(picked, home)
        config_tools = None
        if getattr(args, "config", None):
            cfg = load_config(args.config)
            config_tools = {t.name: t.family for t in cfg.tools}
        picked = inst.resolve(args.names, manifests, all_=args.all, config_tools=config_tools)
        if args.command == "fetch":
            return inst.fetch(picked, home)
        return inst.install(picked, home, kind=args.env, weights=not args.no_weights)
    except (inst.UsageError, ConfigError) as exc:
        print(f"hitool {args.command}: {exc}", file=sys.stderr)
        return inst.EXIT_USAGE
    except (inst.InstallError, OSError) as exc:
        print(f"hitool {args.command}: {exc}", file=sys.stderr)
        return inst.EXIT_FAIL


def cmd_setup(args: argparse.Namespace) -> int:
    """``setup``; see :mod:`hitool.setup`."""
    from hitool import install as inst
    from hitool import setup as st

    mode = "check" if args.check else "dry_run" if args.dry_run else "apply"
    confirm, notes = None, []
    if mode == "apply" and not args.yes:
        if sys.stdin.isatty():
            confirm = st.ask
        else:
            mode = "check"
            notes.append("stdin is not a terminal and --yes is not given: only checked")
    try:
        home = inst.home_dir(args.home)
        manifests = inst.all_manifests()
        config = None
        if args.config:
            config = load_config(args.config)
        elif args.profile:
            raise inst.UsageError("--profile needs --config")
        selection = st.select(args.names, manifests, all_=args.all, config=config,
                              profile=args.profile)
        # Bad --env for a named environment is an argument error, found before anything runs.
        if args.env != "auto":
            for m in selection.manifests:
                inst.check_kind(m, args.env)
    except (inst.UsageError, ConfigError) as exc:
        return _setup_error(args, mode, exc, inst.EXIT_USAGE)
    except (inst.InstallError, OSError) as exc:
        return _setup_error(args, mode, exc, inst.EXIT_FAIL)
    for note in notes:
        print(f"hitool setup: {note}", file=sys.stderr)
    try:
        return st.setup(selection, home, kind=args.env, weights=not args.no_weights,
                        mode=mode, as_json=args.json,
                        confirm=confirm, notes=notes)
    except (inst.InstallError, OSError) as exc:
        return _setup_error(args, mode, exc, inst.EXIT_FAIL)


def _setup_error(args: argparse.Namespace, mode: str, exc: Exception, code: int) -> int:
    from hitool import setup as st

    if args.json:
        import json
        print(json.dumps(st.error_report(mode, str(exc)), indent=2))
    print(f"hitool setup: {exc}", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
