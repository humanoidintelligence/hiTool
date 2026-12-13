import numpy as np
import pytest

from hitool.families.base import get_family
from hitool.families.frontiers.family_frontiers import Frontiers
from hitool.families.plan_path.family_plan_path import PlanPath
from hitool.result import ErrorCode

F, O, U = 255, 0, 205  # pixel values: free, occupied, unknown


def write_grid(tmp_path, rows, resolution=0.1, origin=(0.0, 0.0, 0.0), extra=None,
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


def frontiers(grid, radius=0.0, **kw):
    return Frontiers().run(grid_ref=grid, robot_radius=radius, **kw)


def plan(grid, start, goal, radius):
    return PlanPath().run(grid_ref=grid, start=start, goal=goal, robot_radius=radius)


# Free room on the left, unknown space on the right: one frontier along column 6.
ROOM = [[F] * 7 + [U] * 5 for _ in range(9)]
ROOM_START = [0.25, 0.45]  # cell (2, 4), well inside the free part

# A corridor with unknown space at both ends, of different sizes. The left end is a full
# unknown column (frontier: 5 cells); the right end is unknown only in its top two rows,
# with occupied cells below (frontier: 3 cells, the third touching the unknown diagonally).
CORRIDOR = [[U, U] + [F] * 26 + [U, U] for _ in range(2)] + [
    [U, U] + [F] * 26 + [O, O] for _ in range(3)
]


def test_registered_as_builtin():
    assert get_family("frontiers") is Frontiers


def test_every_point_is_a_goal_plan_path_accepts(tmp_path):
    # The acceptance test for the tool: the cluster centroid sits against unknown space and
    # is blocked once inflated, so a tool returning centroids would hand plan_path a goal it
    # rejects. Every returned point must plan, with the same radius, from the same start.
    grid = write_grid(tmp_path, ROOM)
    radius = 0.15
    for kw in ({}, {"from_pos": ROOM_START}):
        res = frontiers(grid, radius, min_cluster_m=0.0, **kw)
        assert res.ok and res.data["count"] >= 1
        for f in res.data["frontiers"]:
            assert plan(grid, ROOM_START, f["point"], radius).ok, f
    # and the test is not vacuous: the centroid really is unusable as a goal
    centroid = res.data["frontiers"][0]["centroid"]
    assert plan(grid, ROOM_START, centroid, radius).code == ErrorCode.GOAL_OCCUPIED


def test_from_pos_inside_inflation_returns_goals_plan_path_accepts(tmp_path):
    # ROOM with a wall along its bottom row; from_pos 0.2 m above the wall with radius 0.25
    # is clear of the wall but inside the margin. Both tools escape it the same way.
    rows = [list(r) for r in ROOM]
    rows[-1][:7] = [O] * 7
    grid = write_grid(tmp_path, rows)
    radius, start = 0.25, [0.25, 0.25]  # cell (2, 2); the wall is iy 0
    assert plan(grid, start, ROOM_START, radius).data["start_in_inflation"] is True
    res = frontiers(grid, radius, from_pos=start, min_cluster_m=0.0)
    assert res.ok and res.data["start_in_inflation"] is True and res.data["count"] >= 1
    for f in res.data["frontiers"]:
        p = plan(grid, start, f["point"], radius)
        assert p.ok, f
        # distance is the geometric A* length, not the escape-weighted cost (start and
        # points are cell centres here, so it equals the length of plan_path's polyline)
        pts = np.array(p.data["path"])
        length = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
        assert f["distance"] == pytest.approx(length)
    # a free from_pos reports false; a from_pos in the wall is START_OCCUPIED
    assert frontiers(grid, radius, from_pos=ROOM_START).data["start_in_inflation"] is False
    res = frontiers(grid, radius, from_pos=[0.25, 0.05])
    assert res.code == ErrorCode.START_OCCUPIED


def test_sort_then_truncate(tmp_path):
    grid = write_grid(tmp_path, CORRIDOR)
    # no from_pos: by size, largest first, so max_results=1 keeps the 5-cell left end
    res = frontiers(grid, min_cluster_m=0.0)
    assert [f["size"] for f in res.data["frontiers"]] == [5, 3]
    assert all(f["distance"] is None for f in res.data["frontiers"])
    assert frontiers(grid, min_cluster_m=0.0, max_results=1).data["frontiers"][0]["size"] == 5
    # from_pos near the right end: the smaller, nearer frontier must survive the truncation
    near_right = [2.55, 0.25]  # cell (25, 2)
    res = frontiers(grid, from_pos=near_right, min_cluster_m=0.0)
    d = [f["distance"] for f in res.data["frontiers"]]
    assert d == sorted(d) and res.data["frontiers"][0]["size"] == 3
    one = frontiers(grid, from_pos=near_right, min_cluster_m=0.0, max_results=1)
    assert one.data["count"] == 1 and one.data["frontiers"][0]["size"] == 3


def test_min_cluster_m_is_a_length(tmp_path):
    # the right end of CORRIDOR is 3 cells. 0.4 m drops it at 0.1 m/cell (needs 4 cells)
    # and keeps it at 0.2 m/cell (needs 2 cells): the same metres, different cell counts.
    fine = write_grid(tmp_path, CORRIDOR, resolution=0.1, name="fine.yaml")
    coarse = write_grid(tmp_path, CORRIDOR, resolution=0.2, name="coarse.yaml")
    r = frontiers(fine, min_cluster_m=0.4)
    assert [f["size"] for f in r.data["frontiers"]] == [5] and r.data["skipped_small"] == 1
    r = frontiers(coarse, min_cluster_m=0.4)
    assert sorted(f["size"] for f in r.data["frontiers"]) == [3, 5]
    assert r.data["skipped_small"] == 0
    f = r.data["frontiers"][0]
    assert abs(f["size_m"] - f["size"] * 0.2) < 1e-9


def test_explored_map_is_success_with_nothing_skipped(tmp_path):
    grid = write_grid(tmp_path, [[F] * 6 for _ in range(4)])
    res = frontiers(grid, from_pos=[0.25, 0.15])
    assert res.ok and res.code == ErrorCode.OK
    assert res.data["frontiers"] == [] and res.data["count"] == 0
    assert res.data["skipped_unreachable"] == 0 and res.data["skipped_small"] == 0


def test_unreachable_is_counted_with_from_pos(tmp_path):
    # robot in the left room; the only frontier is behind a solid wall
    rows = [[F] * 4 + [O] + [F] * 4 + [U, U] for _ in range(5)]
    grid = write_grid(tmp_path, rows)
    res = frontiers(grid, from_pos=[0.15, 0.25], min_cluster_m=0.0)
    assert res.ok and res.data["count"] == 0
    assert res.data["skipped_unreachable"] == 1
    # without from_pos the same frontier is standable, so it is returned, not skipped
    res = frontiers(grid, min_cluster_m=0.0)
    assert res.data["count"] == 1 and res.data["skipped_unreachable"] == 0


def test_unreachable_is_counted_without_from_pos(tmp_path):
    # a one-cell-wide free strip between unknown and a wall: with radius 0.15 every cell of
    # it is blocked, so the frontier has no standable cell even with no start given
    rows = [[U] * 10, [F] * 10, [O] * 10, [O] * 10]
    grid = write_grid(tmp_path, rows)
    res = frontiers(grid, 0.15, min_cluster_m=0.0)
    assert res.ok and res.data["count"] == 0
    assert res.data["skipped_unreachable"] == 1 and res.data["skipped_small"] == 0


def test_from_pos_errors_match_plan_path(tmp_path):
    grid = write_grid(tmp_path, ROOM)
    assert frontiers(grid, from_pos=[50.0, 50.0]).code == ErrorCode.START_OUTSIDE_MAP
    assert frontiers(grid, from_pos=[1.0, 0.45]).code == ErrorCode.START_OCCUPIED  # unknown
    assert frontiers(grid, min_cluster_m=-1.0).code == ErrorCode.INVALID_INPUT
    assert frontiers(grid, max_results=0).code == ErrorCode.INVALID_INPUT


def test_map_ids_are_echoed_by_both_tools(tmp_path):
    ids = {"map_id": "floor3", "map_version": 7, "map_epoch": 2}
    grid = write_grid(tmp_path, ROOM, extra=ids)
    for data in (frontiers(grid).data, plan(grid, ROOM_START, [0.45, 0.45], 0.0).data):
        assert {k: data[k] for k in ids} == ids
    bare = write_grid(tmp_path, ROOM, name="bare.yaml")
    assert frontiers(bare).data["map_epoch"] is None
    assert plan(bare, ROOM_START, [0.45, 0.45], 0.0).data["map_epoch"] is None


def test_bad_map_epoch_is_invalid_input(tmp_path):
    for bad in ("x", "true", "1.5"):
        grid = write_grid(tmp_path, ROOM, extra={"map_epoch": bad}, name=f"e{bad}.yaml")
        assert frontiers(grid).code == ErrorCode.INVALID_INPUT, bad
