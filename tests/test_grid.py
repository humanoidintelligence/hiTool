import numpy as np
import pytest

from hitool import grid as g
from hitool.grid import FREE, OCCUPIED, UNKNOWN, GridError, load_grid

F, O, U = 255, 0, g.UNKNOWN_VALUE  # pixel values: free, occupied, unknown


def write_grid(tmp_path, rows, resolution=1.0, origin=(0.0, 0.0, 0.0), fmt="P5", extra=None,
               image="map.pgm", name="map.yaml"):
    """Write a PGM (rows listed top of the image first) and a yaml; return the yaml path."""
    pix = np.array(rows, dtype=np.uint8)
    h, w = pix.shape
    if fmt == "P5":
        (tmp_path / image).write_bytes(f"P5\n{w} {h}\n255\n".encode() + pix.tobytes())
    else:
        body = "\n".join(" ".join(str(v) for v in r) for r in pix.tolist())
        (tmp_path / image).write_text(f"P2\n# a comment\n{w} {h}\n255\n{body}\n")
    lines = [f"image: {image}", f"resolution: {resolution}", f"origin: {list(origin)}",
             "negate: 0", "occupied_thresh: 0.65", "free_thresh: 0.196"]
    lines += [f"{k}: {v}" for k, v in (extra or {}).items()]
    p = tmp_path / name
    p.write_text("\n".join(lines) + "\n")
    return p


ROWS = [  # 4 wide, 3 high; image top row first
    [O, F, F, F],
    [F, F, U, F],
    [F, F, F, F],
]


@pytest.mark.parametrize("fmt", ["P5", "P2"])
def test_load_and_vertical_flip(tmp_path, fmt):
    grid = load_grid(write_grid(tmp_path, ROWS, fmt=fmt))
    assert (grid.width, grid.height) == (4, 3)
    # data row 0 is the BOTTOM of the map = last image row
    assert grid.data[0].tolist() == [FREE] * 4
    assert grid.data[1].tolist() == [FREE, FREE, UNKNOWN, FREE]
    assert grid.data[2].tolist() == [OCCUPIED, FREE, FREE, FREE]  # image top row, top of map


def test_thresholds_and_negate():
    pix = np.array([[0, 100, 205, 240, 255]], dtype=np.uint8)
    assert g.classify(pix).tolist() == [[OCCUPIED, UNKNOWN, UNKNOWN, FREE, FREE]]
    # negate flips the image: white is occupied, black is free
    inv = g.classify(pix, negate=True)
    assert inv[0, 0] == FREE and inv[0, 4] == OCCUPIED
    # constants live in the module and drive the result
    assert g.UNKNOWN_VALUE == 205 and g.OCCUPIED_THRESH == 0.65 and g.FREE_THRESH == 0.196
    assert g.NEGATE == 0


def test_world_cell_roundtrip_asymmetric(tmp_path):
    # origin (-2, 10), res 0.5: cell (3, 1) covers x in [-0.5, 0), y in [10.5, 11)
    grid = load_grid(write_grid(tmp_path, ROWS, resolution=0.5, origin=(-2.0, 10.0, 0.0)))
    assert grid.world_to_cell(-0.25, 10.75) == (3, 1)
    assert grid.cell_to_world(3, 1) == (-0.25, 10.75)
    assert grid.world_to_cell(-2.0, 10.0) == (0, 0)  # lower-left corner of the map
    # y grows upward: the image's top-left occupied pixel is cell (0, 2), at the highest y
    assert grid.data[2, 0] == OCCUPIED
    assert grid.world_to_cell(-1.9, 11.4) == (0, 2)
    # off the grid: right of, above, left of, below
    assert grid.world_to_cell(0.0, 10.5) is None
    assert grid.world_to_cell(-1.0, 11.5) is None
    assert grid.world_to_cell(-2.01, 10.5) is None
    assert grid.world_to_cell(-1.0, 9.99) is None
    for ix in range(grid.width):
        for iy in range(grid.height):
            assert grid.world_to_cell(*grid.cell_to_world(ix, iy)) == (ix, iy)


def test_extra_fields(tmp_path):
    extra = {"map_id": "floor3", "map_version": 7, "stamp": "'2026-12-01T10:00:00+08:00'"}
    grid = load_grid(write_grid(tmp_path, ROWS, extra=extra))
    assert (grid.map_id, grid.map_version) == ("floor3", 7)
    assert grid.stamp == "2026-12-01T10:00:00+08:00"
    plain = load_grid(write_grid(tmp_path, ROWS, name="b.yaml"))
    assert plain.map_id is None and plain.map_version is None


def test_image_path_is_relative_to_yaml(tmp_path):
    sub = tmp_path / "maps"
    sub.mkdir()
    write_grid(sub, ROWS)
    assert load_grid(sub / "map.yaml").width == 4


def test_rejects_nonzero_yaw(tmp_path):
    with pytest.raises(GridError, match="yaw"):
        load_grid(write_grid(tmp_path, ROWS, origin=(0.0, 0.0, 0.3)))


def test_rejects_png(tmp_path):
    with pytest.raises(GridError, match="pgm"):
        load_grid(write_grid(tmp_path, ROWS, image="map.png"))


@pytest.mark.parametrize("missing", ["image", "resolution", "origin"])
def test_rejects_missing_field(tmp_path, missing):
    p = write_grid(tmp_path, ROWS)
    kept = [ln for ln in p.read_text().splitlines() if not ln.startswith(missing + ":")]
    p.write_text("\n".join(kept) + "\n")
    with pytest.raises(GridError, match=missing):
        load_grid(p)


def test_rejects_bad_files(tmp_path):
    with pytest.raises(GridError, match="not found"):
        load_grid(tmp_path / "nope.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("image: [unclosed\n")
    with pytest.raises(GridError, match="YAML"):
        load_grid(bad)
    bad.write_text("- just\n- a list\n")
    with pytest.raises(GridError):
        load_grid(bad)
    p = write_grid(tmp_path, ROWS, name="r.yaml", resolution=0)
    with pytest.raises(GridError, match="resolution"):
        load_grid(p)
    with pytest.raises(GridError, match=".yaml"):
        load_grid(tmp_path / "map.pgm")


def test_rejects_truncated_pgm(tmp_path):
    p = write_grid(tmp_path, ROWS)
    (tmp_path / "map.pgm").write_bytes(b"P5\n4 3\n255\n" + bytes(5))
    with pytest.raises(GridError, match="truncated"):
        load_grid(p)
    (tmp_path / "map.pgm").write_bytes(b"P6\n4 3\n255\n" + bytes(36))
    with pytest.raises(GridError, match="PGM"):
        load_grid(p)


def test_inflate_disk():
    m = np.zeros((9, 9), dtype=bool)
    m[4, 4] = True
    out = g.inflate(m, 2.0)
    assert out[4, 6] and out[4, 2] and out[6, 4] and out[2, 4]
    assert out[5, 5] and out[3, 3]  # (1,1): distance 1.41
    assert not out[6, 6]  # (2,2): distance 2.83
    assert not out[4, 7]
    assert out.sum() == 13  # lattice points within radius 2 of the centre
    assert g.inflate(m, 0.99).sum() == 1  # less than one cell: no growth
    assert g.inflate(m, 1.0).sum() == 5


def test_inflate_clips_at_edges_and_keeps_input():
    m = np.zeros((3, 5), dtype=bool)
    m[0, 0] = True
    out = g.inflate(m, 1.0)
    assert out.sum() == 3 and out[0, 1] and out[1, 0]
    assert m.sum() == 1


def test_blocked_mask_uses_radius_over_resolution(tmp_path):
    # one occupied cell at map cell (2, 1); resolution 0.5, radius 1.0 m = 2 cells
    rows = [[F] * 5, [F] * 5, [F, F, O, F, F], [F] * 5, [F] * 5]  # image row 2 = iy 2... top first
    grid = load_grid(write_grid(tmp_path, rows, resolution=0.5))
    assert grid.data[2, 2] == OCCUPIED
    blocked = grid.blocked_mask(1.0)
    assert blocked[2, 0] and blocked[2, 4] and blocked[0, 2] and blocked[4, 2]
    assert not blocked[0, 0]
    assert grid.blocked_mask(0.4).sum() == 1
    unk = np.full((2, 2), UNKNOWN, dtype=np.int8)
    ug = g.OccupancyGrid(unk, 1.0, (0.0, 0.0))
    assert ug.blocked_mask(0.0).all()
    assert not ug.blocked_mask(0.0, unknown_is_free=True).any()


def test_astar_straight_and_detour():
    blocked = np.zeros((3, 5), dtype=bool)
    status, cells, _ = g.astar(blocked, (0, 0), (4, 0))
    assert status == "ok" and cells == [(i, 0) for i in range(5)]
    blocked[0, 2] = True  # wall on the bottom row at ix=2
    status, cells, _ = g.astar(blocked, (0, 0), (4, 0))
    assert status == "ok" and (2, 0) not in cells and cells[0] == (0, 0) and cells[-1] == (4, 0)


def test_astar_no_corner_cutting_and_no_path():
    blocked = np.zeros((2, 2), dtype=bool)
    blocked[0, 1] = blocked[1, 0] = True  # two diagonal walls: the diagonal step is a squeeze
    assert g.astar(blocked, (0, 0), (1, 1))[0] == "no_path"


def test_astar_timeout_checked_inside_loop():
    blocked = np.zeros((200, 200), dtype=bool)
    ticks = iter(range(10**9))
    # a fake clock that advances 1 s per call: the deadline passes while the search runs
    status, cells, expansions = g.astar(
        blocked, (0, 0), (199, 199), timeout_s=3.0, check_every=10, clock=lambda: next(ticks)
    )
    assert status == "timeout" and cells == []
    assert 0 < expansions <= 50


def test_merge_collinear():
    cells = [(0, 0), (1, 0), (2, 0), (3, 1), (4, 2), (4, 3)]
    assert g.merge_collinear(cells) == [(0, 0), (2, 0), (4, 2), (4, 3)]
    assert g.merge_collinear([(0, 0)]) == [(0, 0)]
    assert g.merge_collinear([(0, 0), (1, 1)]) == [(0, 0), (1, 1)]


def _set_yaml(p, **kv):
    lines = [ln for ln in p.read_text().splitlines() if ln.split(":")[0] not in kv]
    p.write_text("\n".join(lines + [f"{k}: {v}" for k, v in kv.items()]) + "\n")


def test_file_thresholds_are_used_not_required(tmp_path):
    p = write_grid(tmp_path, [[0, 100, 205, 250]])
    # pixel 100 has p = 0.608: occupied under 0.5, unknown under the default 0.65
    _set_yaml(p, occupied_thresh=0.5)
    assert load_grid(p).data[0].tolist() == [OCCUPIED, OCCUPIED, UNKNOWN, FREE]
    # 205 stays unknown for any occupied_thresh above 0.196
    _set_yaml(p, occupied_thresh=0.9)
    assert load_grid(p).data[0].tolist() == [OCCUPIED, UNKNOWN, UNKNOWN, FREE]
    # missing keys fall back to the module defaults
    lines = [ln for ln in p.read_text().splitlines() if "thresh" not in ln and "negate" not in ln]
    p.write_text("\n".join(lines) + "\n")
    assert load_grid(p).data[0].tolist() == [OCCUPIED, UNKNOWN, UNKNOWN, FREE]


@pytest.mark.parametrize("kv", [
    {"occupied_thresh": 1.5}, {"free_thresh": -0.1},
    {"free_thresh": 0.7, "occupied_thresh": 0.65}, {"free_thresh": 0.5, "occupied_thresh": 0.5},
])
def test_rejects_unusable_thresholds(tmp_path, kv):
    p = write_grid(tmp_path, ROWS)
    _set_yaml(p, **kv)
    with pytest.raises(GridError, match="thresh"):
        load_grid(p)


def test_rejects_negate_one(tmp_path):
    p = write_grid(tmp_path, ROWS)
    _set_yaml(p, negate=1)
    with pytest.raises(GridError, match="negate"):
        load_grid(p)


# --- frontiers -----------------------------------------------------------------------------


def test_frontier_cells_strip(tmp_path):
    rows = [  # unknown on top; the frontier is the free row just below it
        [U, U, U, U, U],
        [F, F, F, F, F],
        [F, F, F, F, F],
        [O, O, O, O, O],
    ]
    grid = load_grid(write_grid(tmp_path, rows))
    fr = g.frontier_cells(grid)
    # image row 1 is iy = 2 (the image is flipped): only that row, never the unknown row itself
    assert {(int(x), int(y)) for y, x in zip(*np.nonzero(fr))} == {(x, 2) for x in range(5)}


def test_frontier_cells_diagonal_neighbour_and_occupied(tmp_path):
    rows = [
        [F, F, F, F],
        [F, F, U, F],
        [F, O, F, F],
        [F, F, F, F],
    ]
    grid = load_grid(write_grid(tmp_path, rows))
    fr = g.frontier_cells(grid)
    # unknown at image (row 1, col 2) = cell (2, 2); occupied at image (row 2, col 1) = (1, 1)
    expect = {(1, 3), (2, 3), (3, 3), (1, 2), (3, 2), (2, 1), (3, 1)}
    assert {(int(x), int(y)) for y, x in zip(*np.nonzero(fr))} == expect
    assert not fr[1, 1]  # the occupied cell, although it touches the unknown one
    assert not fr[2, 2]  # the unknown cell itself


def test_frontier_cells_grid_edge_is_not_unknown(tmp_path):
    grid = load_grid(write_grid(tmp_path, [[F, F, F], [F, F, F]]))
    assert not g.frontier_cells(grid).any()


def test_cluster_cells_eight_connected():
    mask = np.zeros((5, 6), dtype=bool)
    mask[0, 0] = mask[1, 1] = mask[2, 2] = True  # a diagonal run is one cluster
    mask[4, 5] = True  # a lone cell
    mask[0, 4] = mask[0, 5] = True  # a pair, far from the others
    clusters = g.cluster_cells(mask)
    assert sorted(len(c) for c in clusters) == [1, 2, 3]
    diag = next(c for c in clusters if len(c) == 3)
    assert {tuple(int(v) for v in c) for c in diag} == {(0, 0), (1, 1), (2, 2)}
    assert g.cluster_cells(np.zeros((3, 3), dtype=bool)) == []


def test_reachable_mask_matches_astar_rules():
    blocked = np.zeros((3, 4), dtype=bool)
    blocked[:, 2] = True  # a wall splits the grid
    reach = g.reachable_mask(blocked, (0, 0))
    assert reach[:, :2].all() and not reach[:, 2:].any()
    squeeze = np.zeros((2, 2), dtype=bool)
    squeeze[0, 1] = squeeze[1, 0] = True  # the diagonal step would cut a corner
    assert g.reachable_mask(squeeze, (0, 0)).sum() == 1
    assert not g.reachable_mask(squeeze, (1, 0)).any()  # blocked start
    rng = np.random.default_rng(0)
    rnd = rng.random((12, 12)) < 0.3
    rnd[0, 0] = False
    reach = g.reachable_mask(rnd, (0, 0))
    for iy in range(12):
        for ix in range(12):
            if not rnd[iy, ix]:
                assert (g.astar(rnd, (0, 0), (ix, iy))[0] == "ok") == bool(reach[iy, ix])


def test_escape_mask(tmp_path):
    # 1-cell wall at ix 0, res 1, radius 2: the margin is ix 1..2
    rows = [[O] + [F] * 7 for _ in range(5)]
    grid = load_grid(write_grid(tmp_path, rows))
    assert g.escape_mask(grid, 2.0, (5, 2)) is None  # free start: nothing to escape
    assert not g.escape_mask(grid, 2.0, (0, 2)).any()  # in the wall: no escape either
    e = g.escape_mask(grid, 2.0, (1, 2))
    # margin cells within 2 cells of the start; never the wall itself
    want = np.zeros((5, 8), dtype=bool)
    for iy in range(5):
        for ix in (1, 2):
            want[iy, ix] = (ix - 1) ** 2 + (iy - 2) ** 2 <= 4
    assert (e == want).all()


def test_astar_and_reach_with_escape():
    blocked = np.zeros((5, 8), dtype=bool)
    blocked[:, :3] = True  # wall ix 0, margin ix 1..2 (all treated as blocked here)
    escape = np.zeros_like(blocked)
    escape[:, 1:3] = True
    status, cells, _ = g.astar(blocked, (1, 2), (6, 2), escape=escape)
    assert status == "ok" and cells[:3] == [(1, 2), (2, 2), (3, 2)]
    assert g.astar(blocked, (1, 2), (6, 2))[0] == "no_path"  # no escape: start is blocked
    # an escape step costs ESCAPE_COST times more, so the path leaves the zone at once even
    # when running along the zone is the shorter route to the goal
    status, cells, _ = g.astar(blocked, (2, 0), (2, 4), escape=escape)
    assert status == "ok" and cells[1][0] == 3 and cells[-2][0] == 3
    reach = g.reachable_mask(blocked, (1, 2), escape)
    assert reach[:, 1:].all() and not reach[:, 0].any()
    assert not g.reachable_mask(blocked, (1, 2)).any()
    # reachable_mask agrees with astar under the escape mask on a random grid
    rng = np.random.default_rng(1)
    rnd = rng.random((12, 12)) < 0.35
    esc = rnd & (rng.random((12, 12)) < 0.5)
    rnd[0, 0] = False
    reach = g.reachable_mask(rnd, (0, 0), esc)
    for iy in range(12):
        for ix in range(12):
            if not rnd[iy, ix] or esc[iy, ix]:
                ok = g.astar(rnd, (0, 0), (ix, iy), escape=esc)[0] == "ok"
                assert ok == bool(reach[iy, ix])
