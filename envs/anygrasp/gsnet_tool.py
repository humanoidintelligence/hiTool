"""Helpers for the AnyGrasp SDK directory of ``hitool install anygrasp``.

    python gsnet_tool.py copy SDK DIR     copy the SDK's gsnet .so for this Python to DIR/gsnet.so
    python gsnet_tool.py same SDK DIR     exit 0 if DIR/gsnet.so is that file already
    python gsnet_tool.py feature-id DIR   print this machine's feature ID (for the license form)
    python gsnet_tool.py check DIR        exit 0 if the SDK's own license check passes

DIR is the directory the ``anygrasp`` family's ``sdk_dir`` arg points at. gsnet reads its
license from ``license/`` next to ``gsnet.so``, so DIR holds ``gsnet.so``, ``license/`` and
(by convention) ``checkpoint_detection.tar``. ``check`` only calls ``gsnet.check_license``;
nothing here creates or changes a license.
"""

from __future__ import annotations

import filecmp
import shutil
import sys
import sysconfig
from pathlib import Path


def sdk_so(sdk: Path) -> Path:
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    so = sdk / "grasp_detection" / "gsnet_versions" / f"gsnet{suffix}"
    if not so.is_file():
        sys.exit(f"gsnet_tool: {so} not found: the AnyGrasp SDK has no gsnet build for "
                 f"this Python ({sys.version.split()[0]}, {suffix})")
    return so


def import_gsnet(d: Path):
    if not (d / "gsnet.so").is_file():
        sys.exit(f"gsnet_tool: {d / 'gsnet.so'} not found; run `hitool install anygrasp` "
                 "first")
    sys.path.insert(0, str(d))
    import gsnet

    return gsnet


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        sys.exit(__doc__)
    cmd, args = argv[0], [Path(a) for a in argv[1:]]
    if cmd in ("copy", "same") and len(args) == 2:
        so, dest = sdk_so(args[0]), args[1] / "gsnet.so"
        same = dest.is_file() and filecmp.cmp(so, dest, shallow=False)
        if cmd == "same":
            return 0 if same else 1
        args[1].mkdir(parents=True, exist_ok=True)
        if not same:
            shutil.copyfile(so, dest)
        print(f"{so} -> {dest}")
        return 0
    if cmd == "feature-id" and len(args) == 1:
        print(import_gsnet(args[0]).get_feature_id())
        return 0
    if cmd == "check" and len(args) == 1:
        lic = args[0] / "license"
        if not (lic / "licenseCfg.json").is_file():
            print(f"{lic / 'licenseCfg.json'} not found", file=sys.stderr)
            return 1
        return 0 if import_gsnet(args[0]).check_license(str(lic)) else 1
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
