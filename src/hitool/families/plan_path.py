"""``plan_path``: grid A* over a map_server occupancy grid, with robot-radius inflation.

Reads a ``.yaml`` + ``.pgm`` snapshot (format and constants in :mod:`hitool.grid`) and returns
map-frame waypoints. It needs only numpy: no GPU, weights or network. The search itself
(:func:`hitool.grid.astar`) lives in ``grid.py`` because it works on plain bool arrays and
shares the grid helpers; this module only validates input and maps outcomes to error codes.
"""

from __future__ import annotations

import math
import time
from typing import Any

from hitool.families.base import Family, register
from hitool.grid import GridError, astar, escape_mask, load_grid, merge_collinear
from hitool.result import ErrorCode, ToolResult
from hitool.spec import ParamSpec, ToolSpec


def _point(name: str, value: Any) -> tuple[float, float]:
    ok = isinstance(value, (list, tuple)) and len(value) == 2 and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
        for v in value
    )
    if not ok:
        raise ValueError(f"{name} must be [x, y] in metres, got {value!r}")
    return float(value[0]), float(value[1])


@register("plan_path")
class PlanPath(Family):
    spec = ToolSpec(
        name="plan_path",
        description=(
            "Plan a collision-free path on a 2D occupancy grid (ROS map_server .yaml + .pgm) "
            "with 8-connected A*. Obstacles are inflated by robot_radius. Returns map-frame "
            "waypoints from start to goal (straight runs merged), the planning time and the "
            "grid's map_id and map_version. A start inside the inflation margin (clear of the "
            "obstacle but closer than robot_radius) is not rejected: the path first leaves the "
            "margin by the shortest way, crossing at most robot_radius of it, and "
            "start_in_inflation is true. path[0..escape_end] has no clearance margin, so drive "
            "that part slowly. START_OCCUPIED means the start is inside a real obstacle; "
            "a goal inside the margin is still GOAL_OCCUPIED. Only plans; does not move the "
            "robot."
        ),
        category="planning",
        params=(
            ParamSpec("grid_ref", "string", description="Path of the grid .yaml file."),
            ParamSpec("start", "array", description="Start [x, y] in the map frame, metres."),
            ParamSpec("goal", "array", description="Goal [x, y] in the map frame, metres."),
            ParamSpec("robot_radius", "number", description="Robot radius in metres."),
            ParamSpec(
                "unknown_is_free", "boolean", required=False, default=False,
                description="Treat unknown cells as free (default: as obstacles).",
            ),
            ParamSpec(
                "timeout_s", "number", required=False, default=5.0,
                description="Give up with TIMEOUT after this many seconds of search.",
            ),
        ),
        outputs=(
            ParamSpec("path", "array", description="Waypoints [[x, y], ...], start to goal."),
            ParamSpec("planning_time", "number", description="Seconds spent planning."),
            ParamSpec("map_id", "string", required=False, description="map_id of the grid."),
            ParamSpec("map_version", "integer", required=False, description="Grid version."),
            ParamSpec(
                "map_epoch", "integer", required=False,
                description="Grid epoch: changes only when loop closure or graph optimisation "
                "moves existing geometry, so an unchanged epoch means an earlier path is still "
                "valid. null when the grid does not carry it.",
            ),
            ParamSpec(
                "start_in_inflation", "boolean",
                description="True when start was within robot_radius of an obstacle (but not "
                "in one), so the path begins with an escape out of the margin.",
            ),
            ParamSpec(
                "escape_end", "integer",
                description="Index into path of the first waypoint clear of the margin. "
                "path[0..escape_end] is the escape, with no clearance margin: move slowly. "
                "0 when start_in_inflation is false.",
            ),
        ),
        frames={"start": "map", "goal": "map", "path": "map"},
    )

    def run(
        self,
        grid_ref: str,
        start: Any,
        goal: Any,
        robot_radius: float,
        unknown_is_free: bool = False,
        timeout_s: float = 5.0,
    ) -> ToolResult:
        t0 = time.monotonic()
        invalid = ErrorCode.INVALID_INPUT
        try:
            if not isinstance(grid_ref, str) or not grid_ref:
                raise ValueError("grid_ref must be the path of a .yaml file")
            sx, sy = _point("start", _listify(start))
            gx, gy = _point("goal", _listify(goal))
            for name, v in (("robot_radius", robot_radius), ("timeout_s", timeout_s)):
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                    raise ValueError(f"{name} must be a number")
            if robot_radius < 0:
                raise ValueError("robot_radius must be >= 0")
            if timeout_s <= 0:
                raise ValueError("timeout_s must be > 0")
            grid = load_grid(grid_ref)
        except (ValueError, GridError) as exc:  # GridError is a ValueError
            return ToolResult.failure(invalid, str(exc))

        start_cell = grid.world_to_cell(sx, sy)
        if start_cell is None:
            return ToolResult.failure(
                ErrorCode.START_OUTSIDE_MAP, f"start ({sx}, {sy}) is outside the map"
            )
        goal_cell = grid.world_to_cell(gx, gy)
        if goal_cell is None:
            return ToolResult.failure(
                ErrorCode.GOAL_OUTSIDE_MAP, f"goal ({gx}, {gy}) is outside the map"
            )
        blocked = grid.blocked_mask(float(robot_radius), bool(unknown_is_free))
        # a start inside the margin gets an escape zone; inside a real obstacle it gets none
        escape = escape_mask(grid, float(robot_radius), start_cell, bool(unknown_is_free))
        if escape is not None and not escape[start_cell[1], start_cell[0]]:
            return ToolResult.failure(
                ErrorCode.START_OCCUPIED, f"start ({sx}, {sy}) is inside an obstacle"
            )
        if blocked[goal_cell[1], goal_cell[0]]:
            return ToolResult.failure(
                ErrorCode.GOAL_OCCUPIED,
                f"goal ({gx}, {gy}) is in an obstacle (or within robot_radius of one)",
            )

        # the timeout covers the search; loading and inflating are not counted against it
        status, cells, expansions = astar(
            blocked, start_cell, goal_cell, float(timeout_s), escape=escape
        )
        elapsed = time.monotonic() - t0
        if status == "timeout":
            return ToolResult.failure(
                ErrorCode.TIMEOUT, f"search exceeded timeout_s={timeout_s} ({expansions} expansions)"
            )
        if status != "ok":
            if escape is not None:
                return ToolResult.failure(
                    ErrorCode.NO_VALID_PATH,
                    f"no path: start ({sx}, {sy}) is within robot_radius of an obstacle and no "
                    "way to the goal leaves that margin within robot_radius of the start",
                )
            return ToolResult.failure(
                ErrorCode.NO_VALID_PATH, "no path between start and goal on this grid"
            )

        # first cell clear of the margin; kept as a waypoint so the escape has a visible end
        exit_i = 0
        if escape is not None:
            exit_i = next(i for i, (ix, iy) in enumerate(cells) if not blocked[iy, ix])
        merged = merge_collinear(cells, keep=(exit_i,))
        escape_end = merged.index(cells[exit_i]) if escape is not None else 0
        cells = merged
        path = [list(grid.cell_to_world(ix, iy)) for ix, iy in cells]
        # the ends are the exact requested points, not the cell centres
        path[0] = [sx, sy]
        path[-1] = [gx, gy]
        return ToolResult.success(
            f"{len(path)} waypoints",
            data={
                "path": path,
                "planning_time": elapsed,
                "map_id": grid.map_id,
                "map_version": grid.map_version,
                "map_epoch": grid.map_epoch,
                "start_in_inflation": escape is not None,
                "escape_end": escape_end,
            },
            frames={"path": "map"},
        )


def _listify(value: Any) -> Any:
    """Accept a numpy array (the worker may hand one over) as well as a list."""
    tolist = getattr(value, "tolist", None)
    return tolist() if callable(tolist) else value
