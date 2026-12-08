"""Extract the AnyPlace checkpoint zip next to it: ``unzip_weights.py ZIP DEST``.

Extracts into ``DEST/<top>.partial`` first and renames it to ``DEST/<top>`` (``<top>`` is the
zip's single top-level directory, ``anyplace_ckpts``), so an interrupted run never leaves a
half-written ``model.pth`` that the build check would accept.
"""

import shutil
import sys
import zipfile
from pathlib import Path


def main(zip_path: str, dest: str) -> None:
    with zipfile.ZipFile(zip_path) as zf:
        tops = {name.split("/", 1)[0] for name in zf.namelist()}
        if len(tops) != 1:
            sys.exit(f"{zip_path}: expected one top-level directory, got {sorted(tops)}")
        top = tops.pop()
        final = Path(dest) / top
        partial = Path(dest) / (top + ".partial")
        if partial.exists():
            shutil.rmtree(partial)
        partial.mkdir(parents=True)
        for info in zf.infolist():
            rel = Path(info.filename)
            if rel.is_absolute() or ".." in rel.parts:
                sys.exit(f"{zip_path}: unsafe member {info.filename!r}")
            target = partial / Path(*rel.parts[1:]) if len(rel.parts) > 1 else partial
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out, 1 << 20)
    if final.exists():
        shutil.rmtree(final)
    partial.rename(final)
    print(f"extracted {zip_path} -> {final}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: unzip_weights.py ZIP DEST")
    main(sys.argv[1], sys.argv[2])
