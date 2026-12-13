"""Occupancy grids in ROS ``map_server`` format, and grid A*.

A grid is a ``.yaml`` file plus the ``.pgm`` image it names (trinary mode). The mapping
stack writes these files and hiTool reads them, so the format constants below are the one
place to change if the two sides agree on different numbers. Only numpy is needed: the PGM is
parsed here (binary ``P5`` and text ``P2``).

Conventions:

* ``OccupancyGrid.data[iy, ix]`` holds ``FREE`` / ``OCCUPIED`` / ``UNKNOWN``. Row ``iy = 0``
  is the bottom row of the map (smallest y). A PGM stores its top row first, so the image is
  flipped vertically on load.
* ``origin`` is the map-frame position of the lower-left corner of cell ``(0, 0)``.
  Cell ``(ix, iy)`` covers ``[ox + ix*res, ox + (ix+1)*res)`` in x, likewise in y.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

# --- format constants (agreed with the mapping stack; change here only) ---------------------
#: Pixel value of an unknown cell in the trinary PGM.
UNKNOWN_VALUE = 205
#: ``p = (255 - pixel) / 255``; ``p > OCCUPIED_THRESH`` is occupied.
OCCUPIED_THRESH = 0.65
#: ``p < FREE_THRESH`` is free. Anything in between (205 gives p = 0.196078) is unknown.
FREE_THRESH = 0.196
#: ``0``: black (0) is occupied, white (255) is free. ``1`` inverts the image.
NEGATE = 0
#: Only this ``mode`` is accepted.
MODE = "trinary"
#: Image file suffixes accepted (no PNG).
IMAGE_SUFFIXES = (".pgm",)
# --------------------------------------------------------------------------------------------

#: Cell values in :attr:`OccupancyGrid.data` (same numbers as ROS ``OccupancyGrid``).
FREE = 0
OCCUPIED = 100
UNKNOWN = -1


class GridError(ValueError):
    """The grid files are missing, malformed, or use an unsupported feature."""


@dataclass(frozen=True)
class OccupancyGrid:
    """A loaded grid. ``data`` is an int8 array ``(height, width)``, row 0 = smallest y."""

    data: np.ndarray
    resolution: float
    origin: tuple[float, float]
    map_id: str | None = None
    map_version: int | None = None
    map_epoch: int | None = None
    stamp: str | None = None

    @property
    def height(self) -> int:
        return int(self.data.shape[0])

    @property
    def width(self) -> int:
        return int(self.data.shape[1])

    def world_to_cell(self, x: float, y: float) -> tuple[int, int] | None:
        """Map-frame metres to ``(ix, iy)``; ``None`` if the point is off the grid."""
        # the epsilon keeps a point on a cell edge in the upper cell despite float error
        ix = math.floor((x - self.origin[0]) / self.resolution + 1e-9)
        iy = math.floor((y - self.origin[1]) / self.resolution + 1e-9)
        if 0 <= ix < self.width and 0 <= iy < self.height:
            return ix, iy
        return None

    def cell_to_world(self, ix: int, iy: int) -> tuple[float, float]:
        """Map-frame position of the centre of cell ``(ix, iy)``."""
        return (
            self.origin[0] + (ix + 0.5) * self.resolution,
            self.origin[1] + (iy + 0.5) * self.resolution,
        )

    def blocked_mask(self, robot_radius: float, unknown_is_free: bool = False) -> np.ndarray:
        """Bool array, True where the robot centre may not be.

        Occupied cells (and unknown cells unless ``unknown_is_free``) are grown by
        ``robot_radius / resolution`` cells.
        """
        blocked = self.data == OCCUPIED
        if not unknown_is_free:
            blocked = blocked | (self.data == UNKNOWN)
        return inflate(blocked, robot_radius / self.resolution)


def inflate(mask: np.ndarray, radius_cells: float) -> np.ndarray:
    """Grow the True cells of ``mask`` by a disk of ``radius_cells`` (centre distance)."""
    if radius_cells < 0:
        raise ValueError("radius must be >= 0")
    r = math.floor(radius_cells + 1e-9)
    if r == 0 or not mask.any():
        return mask.copy()
    h, w = mask.shape
    out = mask.copy()
    r2 = radius_cells * radius_cells + 1e-9
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if (dx or dy) and dx * dx + dy * dy <= r2:
                # out[y + dy, x + dx] |= mask[y, x]
                ys, ye = max(dy, 0), h + min(dy, 0)
                xs, xe = max(dx, 0), w + min(dx, 0)
                if ys < ye and xs < xe:
                    out[ys:ye, xs:xe] |= mask[ys - dy:ye - dy, xs - dx:xe - dx]
    return out


# --- loading -------------------------------------------------------------------------------


def load_grid(yaml_path: str | Path) -> OccupancyGrid:
    """Read a map_server ``.yaml`` and the ``.pgm`` it names. Raises :class:`GridError`."""
    import yaml

    path = Path(yaml_path).expanduser()
    if path.suffix.lower() not in (".yaml", ".yml"):
        raise GridError(f"grid_ref must be a .yaml file, got {str(yaml_path)!r}")
    if not path.is_file():
        raise GridError(f"grid file not found: {path}")
    try:
        meta = yaml.safe_load(path.read_text())
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        raise GridError(f"{path.name}: not valid YAML: {exc}") from None
    if not isinstance(meta, dict):
        raise GridError(f"{path.name}: expected a mapping at the top level")
    for key in ("image", "resolution", "origin"):
        if key not in meta:
            raise GridError(f"{path.name}: missing required field {key!r}")

    image = meta["image"]
    if not isinstance(image, str) or not image:
        raise GridError(f"{path.name}: 'image' must be a file name")
    if Path(image).suffix.lower() not in IMAGE_SUFFIXES:
        raise GridError(f"{path.name}: image {image!r} is not a .pgm file (only .pgm is accepted)")

    resolution = _number(meta["resolution"], "resolution", path.name)
    if resolution <= 0:
        raise GridError(f"{path.name}: resolution must be > 0")
    origin = meta["origin"]
    if not isinstance(origin, (list, tuple)) or len(origin) != 3:
        raise GridError(f"{path.name}: origin must be [x, y, yaw]")
    ox, oy, yaw = (_number(v, "origin", path.name) for v in origin)
    if abs(yaw) > 1e-9:
        raise GridError(f"{path.name}: origin yaw must be 0 (got {yaw}); rotate the grid first")

    mode = meta.get("mode", MODE)
    if mode != MODE:
        raise GridError(f"{path.name}: mode must be {MODE!r}, got {mode!r}")
    negate = meta.get("negate", NEGATE)
    if negate not in (0, 1, True, False) or bool(negate) != bool(NEGATE):
        raise GridError(f"{path.name}: negate must be {NEGATE} (inverted images not supported)")
    occ_t = _number(meta.get("occupied_thresh", OCCUPIED_THRESH), "occupied_thresh", path.name)
    free_t = _number(meta.get("free_thresh", FREE_THRESH), "free_thresh", path.name)
    if not 0.0 <= free_t < occ_t <= 1.0:
        raise GridError(f"{path.name}: need 0 <= free_thresh < occupied_thresh <= 1")

    map_id = meta.get("map_id")
    if map_id is not None:
        map_id = str(map_id)
    map_version = meta.get("map_version")
    if map_version is not None and (
        isinstance(map_version, bool) or not isinstance(map_version, int)
    ):
        raise GridError(f"{path.name}: map_version must be an integer")
    # map_version counts every export (the map grew); map_epoch changes only when loop closure
    # or graph optimisation moves geometry that already existed, so a reader can tell whether a
    # path it planned earlier is still valid. hiTool echoes both and infers neither.
    map_epoch = meta.get("map_epoch")
    if map_epoch is not None and (
        isinstance(map_epoch, bool) or not isinstance(map_epoch, int)
    ):
        raise GridError(f"{path.name}: map_epoch must be an integer")
    stamp = meta.get("stamp")
    if stamp is not None:
        stamp = str(stamp)

    image_path = Path(image).expanduser()
    if not image_path.is_absolute():
        image_path = path.parent / image_path
    if not image_path.is_file():
        raise GridError(f"image file not found: {image_path}")
    pixels = read_pgm(image_path)

    data = classify(pixels, bool(negate), occ_t, free_t)
    return OccupancyGrid(
        data=np.ascontiguousarray(data[::-1]),  # PGM top row = largest y
        resolution=resolution,
        origin=(ox, oy),
        map_id=map_id,
        map_version=map_version,
        map_epoch=map_epoch,
        stamp=stamp,
    )


def classify(
    pixels: np.ndarray,
    negate: bool = bool(NEGATE),
    occupied_thresh: float = OCCUPIED_THRESH,
    free_thresh: float = FREE_THRESH,
) -> np.ndarray:
    """Pixels (0..255, image order) to ``FREE`` / ``OCCUPIED`` / ``UNKNOWN`` (same order)."""
    pix = pixels.astype(np.int32)
    if negate:
        pix = 255 - pix
    p = (255 - pix) / 255.0
    out = np.full(pix.shape, UNKNOWN, dtype=np.int8)
    out[p < free_thresh] = FREE
    out[p > occupied_thresh] = OCCUPIED
    out[pix == UNKNOWN_VALUE] = UNKNOWN
    return out


def _number(value: Any, name: str, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise GridError(f"{where}: {name} must be a finite number, got {value!r}")
    return float(value)


def read_pgm(path: str | Path) -> np.ndarray:
    """Read a PGM (``P5`` binary or ``P2`` text) as a ``(height, width)`` uint8 array.

    Values are scaled to 0..255 if ``maxval`` is not 255. The first row is the top of the image.
    """
    raw = Path(path).read_bytes()
    pos = 0
    tokens: list[bytes] = []
    # header: magic, width, height, maxval, separated by whitespace, '#' starts a comment
    while len(tokens) < 4:
        while pos < len(raw) and raw[pos:pos + 1].isspace():
            pos += 1
        if pos >= len(raw):
            raise GridError(f"{Path(path).name}: truncated PGM header")
        if raw[pos:pos + 1] == b"#":
            while pos < len(raw) and raw[pos:pos + 1] not in (b"\n", b"\r"):
                pos += 1
            continue
        start = pos
        while pos < len(raw) and not raw[pos:pos + 1].isspace() and raw[pos:pos + 1] != b"#":
            pos += 1
        tokens.append(raw[start:pos])
    magic = tokens[0]
    if magic not in (b"P5", b"P2"):
        raise GridError(f"{Path(path).name}: not a PGM (magic {magic[:4]!r}; need P5 or P2)")
    try:
        width, height, maxval = (int(t) for t in tokens[1:])
    except ValueError:
        raise GridError(f"{Path(path).name}: bad PGM header") from None
    if width <= 0 or height <= 0 or not 0 < maxval < 65536:
        raise GridError(f"{Path(path).name}: bad PGM size or maxval")
    n = width * height
    if magic == b"P5":
        pos += 1  # exactly one whitespace byte after maxval
        if maxval < 256:
            body = np.frombuffer(raw, dtype=np.uint8, count=n, offset=pos) if (
                len(raw) - pos >= n) else None
        else:
            body = np.frombuffer(raw, dtype=">u2", count=n, offset=pos) if (
                len(raw) - pos >= 2 * n) else None
        if body is None:
            raise GridError(f"{Path(path).name}: truncated PGM data")
    else:
        try:
            body = np.array(raw[pos:].split(), dtype=np.int64)
        except ValueError:
            raise GridError(f"{Path(path).name}: bad PGM data") from None
        if body.size < n:
            raise GridError(f"{Path(path).name}: truncated PGM data")
        body = body[:n]
    body = body.astype(np.int64)
    if body.max() > maxval:
        raise GridError(f"{Path(path).name}: pixel above maxval")
    if maxval != 255:
        body = np.rint(body * 255.0 / maxval).astype(np.int64)
    return body.astype(np.uint8).reshape(height, width)


# --- tool input --------------------------------------------------------------------------


def listify(value: Any) -> Any:
    """Accept a numpy array (the worker may hand one over) as well as a list."""
    tolist = getattr(value, "tolist", None)
    return tolist() if callable(tolist) else value


def check_point(name: str, value: Any) -> tuple[float, float]:
    """A map-frame ``[x, y]`` in metres as two floats; raises ``ValueError`` otherwise."""
    ok = isinstance(value, (list, tuple)) and len(value) == 2 and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
        for v in value
    )
    if not ok:
        raise ValueError(f"{name} must be [x, y] in metres, got {value!r}")
    return float(value[0]), float(value[1])


# --- search --------------------------------------------------------------------------------

#: Step-cost multiplier for entering an escape cell (see :func:`escape_mask`). Any value
#: >= 1 keeps the octile heuristic admissible.
ESCAPE_COST = 10.0

_SQRT2 = math.sqrt(2.0)
_MOVES = (
    (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
    (1, 1, _SQRT2), (1, -1, _SQRT2), (-1, 1, _SQRT2), (-1, -1, _SQRT2),
)


def astar(
    blocked: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    timeout_s: float = 5.0,
    check_every: int = 256,
    clock: Callable[[], float] = time.monotonic,
    escape: np.ndarray | None = None,
) -> tuple[str, list[tuple[int, int]], int]:
    """8-connected A* on a bool grid (True = blocked); cells are ``(ix, iy)``.

    A diagonal step needs both orthogonal neighbours free (no corner cutting). The clock is
    read every ``check_every`` expansions (and on the first), so the search stops within that
    many expansions of the deadline.

    ``escape`` (from :func:`escape_mask`) marks blocked cells that are passable anyway, at
    ``ESCAPE_COST`` times the normal step cost; for the corner-cutting rule they count as free.
    ``None`` (the default) searches ``blocked`` alone.

    Returns ``(status, path, expansions)``. ``status`` is ``"ok"``, ``"no_path"`` or
    ``"timeout"``; ``path`` is the cell list from start to goal (empty unless ``"ok"``).
    """
    h, w = blocked.shape
    if escape is None:
        free = (~blocked).ravel().tolist()
        dear = None
    else:
        free = (~blocked | escape).ravel().tolist()
        dear = (blocked & escape).ravel().tolist()
    s = start[1] * w + start[0]
    g = goal[1] * w + goal[0]
    gx, gy = goal
    deadline = clock() + timeout_s

    def hfun(i: int) -> float:  # octile distance
        dx = abs(i % w - gx)
        dy = abs(i // w - gy)
        return (dx + dy) + (_SQRT2 - 2.0) * min(dx, dy)

    best = {s: 0.0}
    parent = {s: -1}
    heap: list[tuple[float, int, int]] = [(hfun(s), 0, s)]
    closed: set[int] = set()
    tie = 0
    expansions = 0
    while heap:
        if expansions % check_every == 0 and clock() > deadline:
            return "timeout", [], expansions
        _, _, cur = heapq.heappop(heap)
        if cur in closed:
            continue
        closed.add(cur)
        expansions += 1
        if cur == g:
            cells = []
            i = cur
            while i != -1:
                cells.append((i % w, i // w))
                i = parent[i]
            cells.reverse()
            return "ok", cells, expansions
        cx, cy = cur % w, cur // w
        base = best[cur]
        for dx, dy, cost in _MOVES:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < w and 0 <= ny < h):
                continue
            ni = ny * w + nx
            if not free[ni] or ni in closed:
                continue
            if dx and dy and not (free[cy * w + nx] and free[ny * w + cx]):
                continue
            ng = base + (cost * ESCAPE_COST if dear is not None and dear[ni] else cost)
            if ng < best.get(ni, math.inf):
                best[ni] = ng
                parent[ni] = cur
                tie += 1
                heapq.heappush(heap, (ng + hfun(ni), tie, ni))
    return "no_path", [], expansions


def merge_collinear(
    cells: list[tuple[int, int]], keep: tuple[int, ...] = ()
) -> list[tuple[int, int]]:
    """Drop the middle points of straight runs: keep the ends and every turning point.

    Indices in ``keep`` (into ``cells``) are kept even inside a straight run.
    """
    if len(cells) <= 2:
        return list(cells)
    out = [cells[0]]
    prev = (cells[1][0] - cells[0][0], cells[1][1] - cells[0][1])
    for i, (a, b) in enumerate(zip(cells[1:], cells[2:]), start=1):
        step = (b[0] - a[0], b[1] - a[1])
        if step != prev or i in keep:
            out.append(a)
            prev = step
    out.append(cells[-1])
    return out


def escape_mask(
    grid: OccupancyGrid,
    robot_radius: float,
    start: tuple[int, int],
    unknown_is_free: bool = False,
) -> np.ndarray | None:
    """Cells a start inside the inflation margin may cross to get out, or ``None``.

    ``None`` when ``start`` is free on the mask inflated by ``robot_radius``. Otherwise a bool
    array, True on cells that are blocked once inflated, are not obstacles themselves (radius
    0, same ``unknown_is_free``) and lie within ``robot_radius`` of the start cell centre. Pass
    it to :func:`astar` / :func:`reachable_mask`: the path can leave the margin but never run
    through more than ``robot_radius`` of it, so a gap narrower than the robot stays closed.
    If ``start`` is itself an obstacle the mask is all False (there is nothing to escape).
    """
    inflated = grid.blocked_mask(robot_radius, unknown_is_free)
    sx, sy = start
    if not inflated[sy, sx]:
        return None
    real = grid.blocked_mask(0.0, unknown_is_free)
    out = np.zeros_like(inflated)
    if real[sy, sx]:
        return out
    rc = robot_radius / grid.resolution
    r = math.floor(rc + 1e-9)
    x0, x1 = max(sx - r, 0), min(sx + r + 1, grid.width)
    y0, y1 = max(sy - r, 0), min(sy + r + 1, grid.height)
    ys, xs = np.ogrid[y0:y1, x0:x1]
    disk = (xs - sx) ** 2 + (ys - sy) ** 2 <= rc * rc + 1e-9
    out[y0:y1, x0:x1] = disk & inflated[y0:y1, x0:x1] & ~real[y0:y1, x0:x1]
    return out


# --- frontiers -----------------------------------------------------------------------------


def frontier_cells(grid: OccupancyGrid) -> np.ndarray:
    """Bool array, True on frontier cells: ``FREE`` with an ``UNKNOWN`` cell in its 8-neighbourhood.

    Occupied and unknown cells are never frontier cells. Cells on the grid edge do not count
    the outside as unknown.
    """
    unknown = grid.data == UNKNOWN
    near_unknown = np.zeros_like(unknown)
    h, w = unknown.shape
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx or dy:
                # near_unknown[y, x] |= unknown[y + dy, x + dx]
                ys, ye = max(-dy, 0), h - max(dy, 0)
                xs, xe = max(-dx, 0), w - max(dx, 0)
                near_unknown[ys:ye, xs:xe] |= unknown[ys + dy:ye + dy, xs + dx:xe + dx]
    return (grid.data == FREE) & near_unknown


def cluster_cells(mask: np.ndarray) -> list[np.ndarray]:
    """Split the True cells of ``mask`` into 8-connected components.

    Returns one int array of shape ``(n, 2)`` per component, columns ``(ix, iy)``. Components
    are ordered by their first cell in row-major order, so the result is deterministic.
    """
    h, w = mask.shape
    todo = mask.copy()
    clusters: list[np.ndarray] = []
    for iy0, ix0 in zip(*np.nonzero(mask)):
        if not todo[iy0, ix0]:
            continue
        todo[iy0, ix0] = False
        queue = [(int(ix0), int(iy0))]
        head = 0
        while head < len(queue):
            cx, cy = queue[head]
            head += 1
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < w and 0 <= ny < h and todo[ny, nx]:
                        todo[ny, nx] = False
                        queue.append((nx, ny))
        clusters.append(np.array(queue, dtype=np.int64))
    return clusters


def reachable_mask(
    blocked: np.ndarray, start: tuple[int, int], escape: np.ndarray | None = None
) -> np.ndarray:
    """Bool array, True on cells :func:`astar` can reach from ``start`` (same move rules).

    Moves are 8-connected and a diagonal step needs both orthogonal neighbours free. Cells in
    ``escape`` count as free, as in :func:`astar`. An all-False array is returned if ``start``
    itself is blocked (and not an escape cell).
    """
    h, w = blocked.shape
    seen = np.zeros_like(blocked)
    if escape is not None:
        blocked = blocked & ~escape
    if blocked[start[1], start[0]]:
        return seen
    seen[start[1], start[0]] = True
    queue = [start]
    head = 0
    while head < len(queue):
        cx, cy = queue[head]
        head += 1
        for dx, dy, _ in _MOVES:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < w and 0 <= ny < h) or seen[ny, nx] or blocked[ny, nx]:
                continue
            if dx and dy and (blocked[cy, nx] or blocked[ny, cx]):
                continue
            seen[ny, nx] = True
            queue.append((nx, ny))
    return seen
