"""``frontiers``: exploration points on the boundary between known-free and unknown space.

A frontier cell is a free cell with an unknown cell among its 8 neighbours. Frontier cells
are grouped into 8-connected clusters. Each cluster yields one ``point`` where the robot can
stand: a cell that is free on the obstacle mask inflated by ``robot_radius`` (unknown cells
count as obstacles), so ``plan_path`` accepts it as a goal. With ``from_pos`` the point must
also be reachable by the same grid A* that ``plan_path`` uses. Grid helpers live in
:mod:`hitool.grid`; this module validates input and builds the result.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from hitool.families.base import Family, register
from hitool.families.plan_path import _listify, _point
from hitool.grid import (
    GridError,
    astar,
    cluster_cells,
    escape_mask,
    frontier_cells,
    inflate,
    load_grid,
    reachable_mask,
)
from hitool.result import ErrorCode, ToolResult
from hitool.spec import ParamSpec, ToolSpec

_SQRT2 = math.sqrt(2.0)
#: A standable cell is looked for this many cells beyond ``robot_radius`` around a cluster.
_SEARCH_MARGIN_CELLS = 2.0


def _path_length(cells: list[tuple[int, int]]) -> float:
    """Length, in cells, of an 8-connected cell path."""
    return sum(_SQRT2 if (a[0] != b[0] and a[1] != b[1]) else 1.0 for a, b in zip(cells, cells[1:]))


def _pick_point(
    cluster: np.ndarray,
    centroid: tuple[float, float],
    blocked: np.ndarray,
    reach: np.ndarray | None,
    radius_cells: float,
) -> tuple[int, int] | None:
    """The standable cell nearest the cluster centroid, or ``None``.

    Candidates lie within ``radius_cells + 2`` cells of a frontier cell of the cluster, are
    free on ``blocked`` and, when ``reach`` is given, reachable. Ties go to the first cell in
    row-major order, so the result is deterministic.
    """
    h, w = blocked.shape
    search = radius_cells + _SEARCH_MARGIN_CELLS
    pad = math.ceil(search) + 1
    x0 = max(int(cluster[:, 0].min()) - pad, 0)
    x1 = min(int(cluster[:, 0].max()) + pad + 1, w)
    y0 = max(int(cluster[:, 1].min()) - pad, 0)
    y1 = min(int(cluster[:, 1].max()) + pad + 1, h)
    near = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    near[cluster[:, 1] - y0, cluster[:, 0] - x0] = True
    ok = inflate(near, search) & ~blocked[y0:y1, x0:x1]
    if reach is not None:
        ok &= reach[y0:y1, x0:x1]
    ys, xs = np.nonzero(ok)
    if xs.size == 0:
        return None
    d2 = (xs + x0 - centroid[0]) ** 2 + (ys + y0 - centroid[1]) ** 2
    i = int(np.argmin(d2))
    return int(xs[i]) + x0, int(ys[i]) + y0


def _int_param(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != int(value):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be >= 1")
    return int(value)


@register("frontiers")
class Frontiers(Family):
    spec = ToolSpec(
        name="frontiers",
        description=(
            "Find exploration frontiers on a 2D occupancy grid (ROS map_server .yaml + .pgm): "
            "the boundary between known-free and unknown space, grouped into clusters. Each "
            "result has a standable point (free after inflating obstacles and unknown space by "
            "robot_radius, so plan_path accepts it as a goal; reachable from from_pos when "
            "given), the cluster size in cells, its centroid and the path distance. An empty "
            "list with count 0 means nothing is left to explore; skipped_unreachable > 0 means "
            "frontiers exist that cannot be reached. Results are sorted before max_results "
            "truncates them, by distance ascending when from_pos is given and by size "
            "descending otherwise, so the nearest (or largest) frontiers are the ones kept. "
            "A from_pos inside the inflation margin (clear of the obstacle but closer than "
            "robot_radius) is accepted the way plan_path accepts such a start: paths first "
            "leave the margin, and start_in_inflation is true. START_OCCUPIED means from_pos "
            "is inside a real obstacle (unknown space counts as one). Does not move the robot."
        ),
        category="planning",
        params=(
            ParamSpec("grid_ref", "string", description="Path of the grid .yaml file."),
            ParamSpec("robot_radius", "number", description="Robot radius in metres."),
            ParamSpec(
                "from_pos", "array", required=False, default=None,
                description="Robot position [x, y] in the map frame, metres. Enables "
                "reachability checks and sorting by path distance.",
            ),
            ParamSpec(
                "min_cluster_m", "number", required=False, default=0.25,
                description="Drop clusters whose boundary is shorter than this, in metres. A "
                "length, not a cell count, so the same value means the same thing on grids of "
                "different resolution.",
            ),
            ParamSpec(
                "max_results", "integer", required=False, default=20,
                description="Return at most this many frontiers, kept after sorting.",
            ),
            ParamSpec(
                "timeout_s", "number", required=False, default=5.0,
                description="Give up with TIMEOUT after this many seconds of path search.",
            ),
        ),
        outputs=(
            ParamSpec(
                "frontiers", "array",
                description="[{point: [x, y], size: cells, size_m: metres, centroid: [x, y], "
                "distance: metres or null}]; by distance if from_pos is given, else by size, "
                "largest first. Plan to point, not to centroid: the centroid of a cluster is "
                "usually too close to unknown space to stand in.",
            ),
            ParamSpec("count", "integer", description="Number of frontiers returned."),
            ParamSpec(
                "skipped_unreachable", "integer",
                description="Clusters dropped as unusable. Without from_pos: no standable cell "
                "near the cluster. With from_pos: that, plus clusters A* cannot reach. Always "
                "computed, so count 0 with this 0 means the map is explored, while count 0 with "
                "this above 0 means frontiers remain but none can be used.",
            ),
            ParamSpec(
                "skipped_small", "integer",
                description="Clusters dropped for being shorter than min_cluster_m.",
            ),
            ParamSpec("planning_time", "number", description="Seconds spent."),
            ParamSpec("map_id", "string", required=False, description="map_id of the grid."),
            ParamSpec("map_version", "integer", required=False, description="Grid version."),
            ParamSpec(
                "map_epoch", "integer", required=False,
                description="Grid epoch: changes only when loop closure or graph optimisation "
                "moves existing geometry. null when the grid does not carry it.",
            ),
            ParamSpec(
                "start_in_inflation", "boolean",
                description="True when from_pos was within robot_radius of an obstacle (but "
                "not in one); distances then include the escape out of the margin, and "
                "plan_path from the same point plans the same way.",
            ),
        ),
        frames={"from_pos": "map", "frontiers": "map"},
    )

    def run(
        self,
        grid_ref: str,
        robot_radius: float,
        from_pos: Any = None,
        min_cluster_m: float = 0.25,
        max_results: int = 20,
        timeout_s: float = 5.0,
    ) -> ToolResult:
        t0 = time.monotonic()
        try:
            if not isinstance(grid_ref, str) or not grid_ref:
                raise ValueError("grid_ref must be the path of a .yaml file")
            start = None if from_pos is None else _point("from_pos", _listify(from_pos))
            for name, v in (
                ("robot_radius", robot_radius),
                ("min_cluster_m", min_cluster_m),
                ("timeout_s", timeout_s),
            ):
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                    raise ValueError(f"{name} must be a number")
            if robot_radius < 0:
                raise ValueError("robot_radius must be >= 0")
            if min_cluster_m < 0:
                raise ValueError("min_cluster_m must be >= 0")
            if timeout_s <= 0:
                raise ValueError("timeout_s must be > 0")
            limit = _int_param("max_results", max_results)
            grid = load_grid(grid_ref)
        except (ValueError, GridError) as exc:  # GridError is a ValueError
            return ToolResult.failure(ErrorCode.INVALID_INPUT, str(exc))
        # a length, converted with this grid's resolution, so it means the same on every map
        min_cells = max(1, round(float(min_cluster_m) / grid.resolution))

        # unknown cells are always obstacles here: that is what makes "standable" mean something
        blocked = grid.blocked_mask(float(robot_radius), unknown_is_free=False)
        start_cell = None
        reach = None
        escape = None
        if start is not None:
            start_cell = grid.world_to_cell(*start)
            if start_cell is None:
                return ToolResult.failure(
                    ErrorCode.START_OUTSIDE_MAP,
                    f"from_pos ({start[0]}, {start[1]}) is outside the map",
                )
            # the same escape rule as plan_path, so every point returned is a goal it accepts
            escape = escape_mask(grid, float(robot_radius), start_cell, unknown_is_free=False)
            if escape is not None and not escape[start_cell[1], start_cell[0]]:
                return ToolResult.failure(
                    ErrorCode.START_OCCUPIED,
                    f"from_pos ({start[0]}, {start[1]}) is inside an obstacle",
                )
            reach = reachable_mask(blocked, start_cell, escape)

        radius_cells = float(robot_radius) / grid.resolution
        deadline = time.monotonic() + float(timeout_s)
        skipped_small = 0
        skipped_unreachable = 0
        found: list[dict[str, Any]] = []
        for cluster in cluster_cells(frontier_cells(grid)):
            if len(cluster) < min_cells:
                skipped_small += 1
                continue
            cx, cy = (float(v) for v in cluster.mean(axis=0))
            cell = _pick_point(cluster, (cx, cy), blocked, reach, radius_cells)
            distance = None
            if cell is not None and start_cell is not None:
                # reachable_mask says the cell is reachable; A* gives the path length
                status, cells, _ = astar(
                    blocked, start_cell, cell, max(deadline - time.monotonic(), 1e-6),
                    escape=escape,
                )
                if status == "timeout":
                    return ToolResult.failure(
                        ErrorCode.TIMEOUT, f"search exceeded timeout_s={timeout_s}"
                    )
                if status != "ok":  # not expected: reach and A* use the same rules
                    cell = None
                else:
                    distance = _path_length(cells) * grid.resolution
            if cell is None:
                skipped_unreachable += 1
                continue
            found.append({
                "point": list(grid.cell_to_world(*cell)),
                "size": len(cluster),
                "size_m": float(len(cluster) * grid.resolution),
                "centroid": list(grid.cell_to_world(cx, cy)),
                "distance": distance,
            })

        if start_cell is None:
            found.sort(key=lambda f: -f["size"])
        else:
            found.sort(key=lambda f: f["distance"])
        found = found[:limit]
        return ToolResult.success(
            f"{len(found)} frontiers",
            data={
                "frontiers": found,
                "count": len(found),
                "skipped_unreachable": skipped_unreachable,
                "skipped_small": skipped_small,
                "planning_time": time.monotonic() - t0,
                "map_id": grid.map_id,
                "map_version": grid.map_version,
                "map_epoch": grid.map_epoch,
                "start_in_inflation": escape is not None,
            },
            frames={"frontiers": "map"},
        )
