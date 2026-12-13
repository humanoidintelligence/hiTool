import time

import numpy as np
import pytest

from hitool.families.base import get_family
from hitool.families.plan_path.family_plan_path import PlanPath
from hitool.result import ErrorCode

F, O, U = 255, 0, 205  # pixel values: free, occupied, unknown


def write_grid(tmp_path, rows, resolution=1.0, origin=(0.0, 0.0, 0.0), extra=None,
               image="map.pgm", name="map.yaml"):
    """PGM (rows listed top of the image first) plus yaml; returns the yaml path as a string."""
    pix = np.array(rows, dtype=np.uint8)
    h, w = pix.shape
    (tmp_path / image).write_bytes(f"P5\n{w} {h}\n255\n".encode() + pix.tobytes())
    lines = [f"image: {image}", f"resolution: {resolution}", f"origin: {list(origin)}",
             "negate: 0", "occupied_thresh: 0.65", "free_thresh: 0.196"]
    lines += [f"{k}: {v}" for k, v in (extra or {}).items()]
    p = tmp_path / name
    p.write_text("\n".join(lines) + "\n")
    return str(p)


def plan(grid, start, goal, radius=0.0, **kw):
    return PlanPath().run(grid_ref=grid, start=start, goal=goal, robot_radius=radius, **kw)


# An L-shaped corridor along the top row and the right column. Asymmetric on purpose: the
# only route is east along the image's top row, then south along the last column.
L_ROWS = [
    [F, F, F, F, F],
    [O, O, O, O, F],
    [O, O, O, O, F],
]


def test_l_corridor_exact_waypoints(tmp_path):
    # res 0.5, origin (-1, 2): cell (ix, iy) centre = (-0.75 + 0.5 ix, 2.25 + 0.5 iy)
    grid = write_grid(tmp_path, L_ROWS, resolution=0.5, origin=(-1.0, 2.0, 0.0))
    res = plan(grid, [-0.75, 3.25], [1.25, 2.25])  # image top-left cell to bottom-right cell
    assert res.ok and res.code == ErrorCode.OK
    # corner at the east end of the top row; the straight runs are merged away
    assert res.data["path"] == [[-0.75, 3.25], [1.25, 3.25], [1.25, 2.25]]
    assert res.frames == {"path": "map"}
    # a free start plans exactly as before the escape rule existed
    assert res.data["start_in_inflation"] is False and res.data["escape_end"] == 0


def test_wrong_vertical_flip_would_fail(tmp_path):
    # the same corridor, asked for the other way round: starting at the bottom-left of the
    # image is inside the wall, so START_OCCUPIED (top-vs-bottom confusion would plan a path)
    grid = write_grid(tmp_path, L_ROWS, resolution=0.5, origin=(-1.0, 2.0, 0.0))
    res = plan(grid, [-0.75, 2.25], [1.25, 3.25])
    assert res.code == ErrorCode.START_OCCUPIED


def test_endpoints_are_the_requested_points(tmp_path):
    grid = write_grid(tmp_path, L_ROWS)
    res = plan(grid, [0.2, 2.9], [4.9, 0.1])
    assert res.ok
    assert res.data["path"][0] == [0.2, 2.9] and res.data["path"][-1] == [4.9, 0.1]
    assert res.data["path"][1] == [4.5, 2.5]  # the corner is a cell centre


def test_straight_and_diagonal_runs_merge_to_two_points(tmp_path):
    grid = write_grid(tmp_path, [[F] * 6], resolution=0.1, origin=(1.0, 1.0, 0.0))
    res = plan(grid, [1.05, 1.05], [1.55, 1.05])
    assert res.data["path"] == [[1.05, 1.05], [1.55, 1.05]]
    grid = write_grid(tmp_path, [[F] * 5] * 5, name="open.yaml")
    res = plan(grid, [0.5, 0.5], [4.5, 4.5])
    assert res.data["path"] == [[0.5, 0.5], [4.5, 4.5]]


def test_path_detours_around_a_wall(tmp_path):
    rows = [
        [F, F, F, F, F],
        [F, O, O, O, F],
        [F, F, F, F, F],
    ]
    res = plan(write_grid(tmp_path, rows), [2.5, 0.5], [2.5, 0.5])  # start == goal is allowed
    assert res.ok and res.data["path"][0] == res.data["path"][-1]
    # left column to right column, across the middle row where the wall is
    res = plan(write_grid(tmp_path, rows, name="b.yaml"), [0.5, 1.5], [4.5, 1.5])
    assert res.ok
    pts = res.data["path"]
    # image row 1 = y in [1, 2); the wall cells x=1..3 there must not be crossed
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        for t in np.linspace(0, 1, 50):
            x, y = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
            assert not (1 <= x < 4 and 1 <= y < 2), (x, y)


def test_inflation_closes_a_gap_at_exactly_one_cell(tmp_path):
    # 5x5, res 0.5. Wall column x=2 with one gap at row y=2 (image row 2).
    rows = [[F, F, O, F, F] for _ in range(5)]
    rows[2] = [F] * 5
    grid = write_grid(tmp_path, rows, resolution=0.5)
    start, goal = [0.25, 1.25], [2.25, 1.25]
    assert plan(grid, start, goal, 0.0).ok
    assert plan(grid, start, goal, 0.24).ok  # 0.48 cells: no growth
    closed = plan(grid, start, goal, 0.5)  # one cell: the gap touches the wall on both sides
    assert closed.code == ErrorCode.NO_VALID_PATH


def test_start_within_inflation_escapes_goal_within_inflation_does_not(tmp_path):
    rows = [[F, F, F, O, F]]
    grid = write_grid(tmp_path, rows)
    assert plan(grid, [2.5, 0.5], [0.5, 0.5], 0.0).ok
    res = plan(grid, [2.5, 0.5], [0.5, 0.5], 1.0)  # (2,0) is next to the wall at (3,0)
    assert res.ok and res.data["start_in_inflation"] is True
    # (1,0) is the first cell clear of the margin; it is kept although the run is straight
    assert res.data["path"] == [[2.5, 0.5], [1.5, 0.5], [0.5, 0.5]]
    assert res.data["escape_end"] == 1
    res = plan(grid, [0.5, 0.5], [2.5, 0.5], 1.0)
    assert res.code == ErrorCode.GOAL_OCCUPIED


def test_start_and_goal_in_obstacle(tmp_path):
    grid = write_grid(tmp_path, L_ROWS)
    inside = [1.5, 0.5]  # image bottom row, x=1: wall
    free = [0.5, 2.5]
    r = plan(grid, inside, free)
    assert r.code == ErrorCode.START_OCCUPIED and not r.ok and r.data == {}
    assert plan(grid, free, inside).code == ErrorCode.GOAL_OCCUPIED


def test_outside_map(tmp_path):
    grid = write_grid(tmp_path, L_ROWS, resolution=0.5, origin=(-1.0, 2.0, 0.0))
    inside = [-0.75, 3.25]
    assert plan(grid, [-1.01, 3.25], inside).code == ErrorCode.START_OUTSIDE_MAP
    assert plan(grid, [-0.75, 3.51], inside).code == ErrorCode.START_OUTSIDE_MAP
    assert plan(grid, inside, [1.5, 2.25]).code == ErrorCode.GOAL_OUTSIDE_MAP
    assert plan(grid, inside, [1.25, 1.99]).code == ErrorCode.GOAL_OUTSIDE_MAP
    # outside is reported before occupancy: a point off the grid is never "occupied"
    assert plan(grid, [100, 100], [1.25, 2.25]).code == ErrorCode.START_OUTSIDE_MAP


def test_unreachable_goal_is_no_valid_path(tmp_path):
    rows = [
        [F, F, O, F, F],
        [F, F, O, F, F],
    ]
    res = plan(write_grid(tmp_path, rows), [0.5, 0.5], [4.5, 0.5])
    assert res.code == ErrorCode.NO_VALID_PATH and not res.ok


def test_diagonal_squeeze_is_not_a_path(tmp_path):
    rows = [
        [F, O],
        [O, F],
    ]
    # image top-left (map y=1.5) to image bottom-right (map y=0.5): only a diagonal step joins them
    res = plan(write_grid(tmp_path, rows), [0.5, 1.5], [1.5, 0.5])
    assert res.code == ErrorCode.NO_VALID_PATH


def test_unknown_cells_switch(tmp_path):
    rows = [[F, U, F]]
    grid = write_grid(tmp_path, rows)
    assert plan(grid, [0.5, 0.5], [2.5, 0.5]).code == ErrorCode.NO_VALID_PATH
    res = plan(grid, [0.5, 0.5], [2.5, 0.5], unknown_is_free=True)
    assert res.ok and res.data["path"] == [[0.5, 0.5], [2.5, 0.5]]
    # a goal inside unknown space is occupied by default
    assert plan(grid, [0.5, 0.5], [1.5, 0.5]).code == ErrorCode.GOAL_OCCUPIED
    assert plan(grid, [0.5, 0.5], [1.5, 0.5], unknown_is_free=True).ok


def test_unknown_still_inflates_as_obstacle_by_default(tmp_path):
    rows = [[F, F, F, U, F, F]]
    grid = write_grid(tmp_path, rows)
    # next to unknown space: inside the margin by default, so the path escapes it
    res = plan(grid, [2.5, 0.5], [0.5, 0.5], 1.0)
    assert res.ok and res.data["start_in_inflation"] is True
    res = plan(grid, [2.5, 0.5], [0.5, 0.5], 1.0, unknown_is_free=True)
    assert res.ok and res.data["start_in_inflation"] is False
    # in unknown space itself: a real obstacle by default
    assert plan(grid, [3.5, 0.5], [0.5, 0.5], 1.0).code == ErrorCode.START_OCCUPIED


def _big_walled_goal(tmp_path, n=500):
    rows = np.full((n, n), F, dtype=np.uint8)
    rows[n // 2 - 1:n // 2 + 2, n // 2 - 1:n // 2 + 2] = O  # 3x3 block ...
    rows[n // 2, n // 2] = F  # ... with a free, fully enclosed middle cell
    return write_grid(tmp_path, rows.tolist()), n


def test_timeout_bounds_the_search(tmp_path):
    grid, n = _big_walled_goal(tmp_path)
    # the enclosed cell is image row n//2, which is map row n-1-n//2 (the image is flipped)
    goal = [n // 2 + 0.5, n - 1 - n // 2 + 0.5]
    # with time to spare the enclosed goal is found unreachable, after searching all ~250k cells
    t0 = time.monotonic()
    res = plan(grid, [0.5, 0.5], goal, timeout_s=0.02)
    wall = time.monotonic() - t0
    assert res.code == ErrorCode.TIMEOUT and not res.ok
    assert wall < 3.0  # the search stopped itself; an unbounded one needs far longer
    full = plan(grid, [0.5, 0.5], goal, timeout_s=120.0)
    assert full.code == ErrorCode.NO_VALID_PATH


def test_map_id_and_version_are_echoed(tmp_path):
    grid = write_grid(tmp_path, L_ROWS, extra={"map_id": "floor3", "map_version": 12})
    res = plan(grid, [0.5, 2.5], [4.5, 0.5])
    assert res.ok
    assert res.data["map_id"] == "floor3" and res.data["map_version"] == 12
    assert res.data["planning_time"] >= 0.0
    assert set(res.data) == {"path", "planning_time", "map_id", "map_version", "map_epoch",
                             "start_in_inflation", "escape_end"}


def test_missing_map_id_is_none_not_an_error(tmp_path):
    res = plan(write_grid(tmp_path, L_ROWS), [0.5, 2.5], [4.5, 0.5])
    assert res.ok and res.data["map_id"] is None and res.data["map_version"] is None


def test_invalid_inputs(tmp_path):
    ok = write_grid(tmp_path, L_ROWS)
    yaw = write_grid(tmp_path, L_ROWS, origin=(0, 0, 1.57), name="yaw.yaml")
    png = write_grid(tmp_path, L_ROWS, image="map.png", name="png.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("image: [oops\n")
    for g in (yaw, png, str(bad), str(tmp_path / "missing.yaml"), str(tmp_path / "map.pgm"), ""):
        r = plan(g, [0.5, 2.5], [4.5, 0.5])
        assert r.code == ErrorCode.INVALID_INPUT, g
    assert plan(ok, [0.5], [4.5, 0.5]).code == ErrorCode.INVALID_INPUT
    assert plan(ok, [0.5, 2.5], "goal").code == ErrorCode.INVALID_INPUT
    assert plan(ok, [0.5, float("nan")], [4.5, 0.5]).code == ErrorCode.INVALID_INPUT
    assert plan(ok, [0.5, 2.5], [4.5, 0.5], -1.0).code == ErrorCode.INVALID_INPUT
    assert plan(ok, [0.5, 2.5], [4.5, 0.5], timeout_s=0).code == ErrorCode.INVALID_INPUT


def test_spec_and_registration():
    spec = PlanPath.spec
    assert spec.name == "plan_path" and spec.category == "planning"
    assert [p.name for p in spec.params] == [
        "grid_ref", "start", "goal", "robot_radius", "unknown_is_free", "timeout_s"]
    assert {p.name for p in spec.params if p.required} == {
        "grid_ref", "start", "goal", "robot_radius"}
    assert get_family("plan_path") is PlanPath


def test_prepare_then_run_as_the_worker_does(tmp_path):
    fam = PlanPath()
    inputs = {"grid_ref": write_grid(tmp_path, L_ROWS), "start": [0.5, 2.5], "goal": [4.5, 0.5],
              "robot_radius": 0}
    prepared = fam.prepare(inputs)
    assert prepared["timeout_s"] == 5.0 and prepared["unknown_is_free"] is False
    res = fam.run(**prepared)
    assert res.ok and res.data["path"] == [[0.5, 2.5], [4.5, 2.5], [4.5, 0.5]]
    with pytest.raises(ValueError):
        fam.prepare({"grid_ref": "x"})


# --- starts inside the inflation margin ------------------------------------------------------


def map_rows(cells):
    """Pixel rows for write_grid from an array indexed [iy, ix] with iy = 0 at the bottom."""
    return np.asarray(cells, dtype=np.uint8)[::-1].tolist()


def test_escape_leaves_the_margin_by_the_short_way(tmp_path):
    # res 0.1, wall in columns ix 0..1, robot radius 0.4 m = 4 cells. Start at ix 3 is 0.2 m
    # from the wall: clear of it but inside the margin. The goal lies up and along the wall.
    cells = np.full((20, 20), F)
    cells[:, :2] = O
    grid = write_grid(tmp_path, map_rows(cells), resolution=0.1)
    start, goal = [0.35, 0.25], [1.55, 1.85]  # cells (3, 2) and (15, 18)
    res = plan(grid, start, goal, 0.4)
    assert res.ok and res.data["start_in_inflation"] is True
    path, k = res.data["path"], res.data["escape_end"]
    assert path[0] == start and k > 0
    # straight out, perpendicular to the wall: ix 3 -> 5 inside the margin, then the first
    # free column ix 6 (the last step may be diagonal; it costs no more and heads to the goal)
    assert path[1:k] == [pytest.approx([0.55, 0.25])]
    assert path[k] == pytest.approx([0.65, 0.35])
    # nothing on the escape segment is inside the wall
    for (x0, _), (x1, _) in zip(path[:k], path[1:k + 1]):
        assert min(x0, x1) >= 0.2
    # after the escape the path stays clear of the margin (x >= 0.6)
    assert all(x >= 0.6 - 1e-9 for x, _ in path[k:])


def test_escape_start_in_a_real_obstacle_is_start_occupied(tmp_path):
    cells = np.full((10, 10), F)
    cells[:, :2] = O
    grid = write_grid(tmp_path, map_rows(cells), resolution=0.1)
    res = plan(grid, [0.15, 0.55], [0.85, 0.55], 0.4)
    assert res.code == ErrorCode.START_OCCUPIED and "inside an obstacle" in res.message


def _two_rooms(tmp_path):
    # wall at ix 10 splits a 20x21 grid; one gap of 3 cells (0.3 m) at iy 9..11
    cells = np.full((21, 20), F)
    cells[:, 10] = O
    cells[9:12, 10] = F
    return write_grid(tmp_path, map_rows(cells), resolution=0.1)


def test_escape_never_runs_through_a_gap_narrower_than_the_robot(tmp_path):
    from hitool.grid import astar, load_grid

    grid = _two_rooms(tmp_path)
    start, goal = [0.85, 1.05], [1.75, 1.05]  # cell (8, 10) at the gap's mouth; (17, 10)
    assert plan(grid, start, goal, 0.1).ok  # a thin robot fits through
    res = plan(grid, start, goal, 0.4)  # 0.8 m wide: it does not
    assert res.code == ErrorCode.NO_VALID_PATH
    assert "margin" in res.message and "robot_radius" in res.message
    # the bound is what stops it: with the whole margin passable A* would use the gap
    g = load_grid(grid)
    margin = g.blocked_mask(0.4) & ~g.blocked_mask(0.0)
    assert astar(g.blocked_mask(0.4), (8, 10), (17, 10), escape=margin)[0] == "ok"
    # and the start itself can still escape into its own room
    assert plan(grid, start, [0.25, 1.05], 0.4).ok


def test_escape_from_a_pocket_with_no_way_out_is_no_valid_path(tmp_path):
    # a 3x3 free pocket closed by a one-cell wall, inside open space; radius 0.2 m = 2 cells
    cells = np.full((15, 15), F)
    cells[5:10, 5:10] = O
    cells[6:9, 6:9] = F
    grid = write_grid(tmp_path, map_rows(cells), resolution=0.1)
    res = plan(grid, [0.75, 0.75], [0.15, 0.15], 0.2)
    assert res.code == ErrorCode.NO_VALID_PATH and not res.ok
    assert "within robot_radius" in res.message
