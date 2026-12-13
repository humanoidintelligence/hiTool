"""``back_project``: pixels + depth or a plane -> 3D points (CPU, numpy)."""

import math

import numpy as np
import pytest

from hitool import geometry as geo
from hitool.families.back_project.family_back_project import BackProject, depth_at
from hitool.families.base import get_family
from hitool.result import ErrorCode
from hitool.worker.server import WorkerServer

W, H = 64, 48
K = [[50.0, 0.0, 31.5], [0.0, 50.0, 23.5], [0.0, 0.0, 1.0]]
# camera 1 m above the base origin looking straight down: camera x = base x, y = -y, z = -z
LOOK_DOWN = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]


@pytest.fixture
def server(tmp_path):
    fam = BackProject()
    fam.output_dir = tmp_path
    fam.load()
    srv = WorkerServer(fam, port=0)
    yield srv
    srv.server_close()


def test_registered_and_spec():
    assert get_family("back_project") is BackProject
    spec = BackProject.spec
    assert spec.name == "back_project" and spec.category == "geometry"
    assert spec.input_schema()["required"] == ["pixels", "K"]
    assert {p.name for p in spec.outputs} == {"points", "valid", "depth_used", "count_valid"}
    assert spec.annotations()["readOnlyHint"] is True
    for words in ("x right, y down, z forward", "top-left", "qx, qy, qz, qw", "stale pose"):
        assert words in spec.description


def test_depth_mode_camera_frame(server):
    depth = np.full((H, W), 2.0)
    res = server.run_tool({"pixels": [[31.5, 23.5], [41.5, 13.5]], "depth": depth.tolist(),
                           "K": K})
    assert res.ok, res.message
    assert np.allclose(res.data["points"], [[0, 0, 2], [0.4, -0.4, 2]])
    assert res.data["valid"].tolist() == [True, True] and res.data["count_valid"] == 2
    assert np.allclose(res.data["depth_used"], [2, 2])
    assert res.frames["points"] == "camera" and res.frames["depth_used"] == "camera"


def test_pixel_rounds_to_nearest(server):
    depth = np.zeros((H, W))
    depth[10, 20] = 1.0
    res = server.run_tool({"pixels": [[20.4, 9.6], [20.6, 10.0]], "depth": depth.tolist(),
                           "K": K})
    # the ray goes through the given (sub-pixel) location; only the depth lookup rounds
    assert res.data["valid"].tolist() == [True, False]
    assert np.allclose(res.data["points"][0], [(20.4 - 31.5) / 50, (9.6 - 23.5) / 50, 1.0])


def test_window_median_fills_a_hole():
    depth = np.full((H, W), 1.0)
    depth[9:12, 9:12] = [[1.0, 1.2, 1.0], [1.2, 0.0, 1.2], [1.0, 1.2, 9.0]]
    z, inside = depth_at(depth, np.array([[10.0, 10.0]]), 0)
    assert inside[0] and np.isnan(z[0])
    z, _ = depth_at(depth, np.array([[10.0, 10.0]]), 1)
    assert z[0] == pytest.approx(1.2)   # median of the 8 readings (the 9.0 outlier too), hole ignored
    z, _ = depth_at(depth, np.array([[0.0, 0.0]]), 2)   # window clipped at the corner
    assert z[0] == pytest.approx(1.0)


def test_window_through_the_tool(server):
    depth = np.full((H, W), 1.5)
    depth[20, 30] = 0.0
    args = {"pixels": [[30, 20]], "depth": depth.tolist(), "K": K}
    assert server.run_tool(args).data["count_valid"] == 0
    res = server.run_tool({**args, "window": 1})
    assert res.data["count_valid"] == 1 and res.data["depth_used"][0] == pytest.approx(1.5)
    bad = server.run_tool({**args, "window": -1})
    assert bad.code == ErrorCode.INVALID_INPUT


def test_outside_pixel_and_no_reading_are_invalid_not_errors(server):
    depth = np.full((H, W), 1.0)
    depth[5, 5] = np.nan
    res = server.run_tool({"pixels": [[-1, 5], [W - 0.4, 5], [5, 5], [10, 10]],
                           "depth": depth.tolist(), "K": K})
    assert res.ok
    assert res.data["valid"].tolist() == [False, False, False, True]
    assert np.isnan(res.data["points"][:3]).all() and np.isnan(res.data["depth_used"][:3]).all()
    assert "outside the image: 2" in res.message and "no depth reading: 1" in res.message


def test_all_invalid_is_success_with_zero(server):
    res = server.run_tool({"pixels": [[5, 5]], "depth": np.zeros((H, W)).tolist(), "K": K})
    assert res.ok and res.data["count_valid"] == 0
    assert "0 of 1" in res.message and "no depth reading" in res.message


def test_plane_mode_table_in_base(server):
    # table z = 0 in base, camera 1 m above it looking down; the centre pixel hits (0, 0, 0)
    res = server.run_tool({"pixels": [[31.5, 23.5], [41.5, 13.5]], "plane": [0, 0, 1, 0],
                           "K": K, "camera_pose": LOOK_DOWN, "frame": "base"})
    assert res.ok, res.message
    # pixel (+10, -10) is camera (+0.2, -0.2) at 1 m, i.e. base (+0.2, +0.2)
    assert np.allclose(res.data["points"], [[0, 0, 0], [0.2, 0.2, 0]])
    assert np.allclose(res.data["depth_used"], [1, 1])
    assert res.frames["points"] == "base"


def test_plane_scaled_and_custom_frame(server):
    # the same plane written as 2z - 0.2 = 0 (z = 0.1): normalised, hits at 0.9 m
    res = server.run_tool({"pixels": [[31.5, 23.5]], "plane": [0, 0, 2, -0.2], "K": K,
                           "camera_pose": LOOK_DOWN, "frame": "odom"})
    assert np.allclose(res.data["points"], [[0, 0, 0.1]]) and res.frames["points"] == "odom"


def test_plane_behind_or_parallel_is_invalid(server):
    # camera frame: plane z = -1 is behind; plane y = 0 contains the centre ray (parallel)
    res = server.run_tool({"pixels": [[31.5, 23.5]], "plane": [0, 0, 1, 1], "K": K})
    assert res.ok and res.data["valid"].tolist() == [False]
    res = server.run_tool({"pixels": [[31.5, 23.5]], "plane": [0, 1, 0, 0], "K": K})
    assert res.data["valid"].tolist() == [False] and "plane" in res.message


def test_both_or_neither_depth_and_plane(server):
    depth = np.ones((H, W)).tolist()
    for args in ({}, {"depth": depth, "plane": [0, 0, 1, -1]}):
        res = server.run_tool({"pixels": [[1, 1]], "K": K, **args})
        assert not res.ok and res.code == ErrorCode.INVALID_INPUT
        assert "exactly one" in res.message


@pytest.mark.parametrize("args", [
    {"pixels": [1, 1]},
    {"pixels": [[1, float("nan")]]},
    {"K": np.eye(3).T.tolist() + [[0, 0, 0]]},
    {"plane": [0, 0, 0, 1]},
    {"distortion": {"model": "brown_conrady", "coeffs": [1, 2]}},
    {"camera_pose": [0, 0, 0, 0, 0, 0, 0]},
    {"camera_pose": LOOK_DOWN, "frame": ""},
])
def test_bad_inputs(server, args):
    full = {"pixels": [[1, 1]], "K": K, "plane": [0, 0, 1, -1], **args}
    res = server.run_tool(full)
    assert not res.ok and res.code == ErrorCode.INVALID_INPUT


def test_invalid_rows_reach_the_mcp_client_as_null(tmp_path):
    """NaN rows go through the gateway's formatting and the MCP SDK as JSON null, and the
    published outputSchema still validates the result."""
    pytest.importorskip("mcp")
    import asyncio
    import threading

    import jsonschema
    from mcp.client import Client

    from hitool.gateway import Gateway, build_server

    fam = BackProject()
    fam.output_dir = tmp_path
    srv = WorkerServer(fam, port=0, tool_name="back_project", family_name="back_project")
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        gateway = Gateway({"back_project": srv.url}, tmp_path / "gw")
        depth = np.full((8, 8), 2.0).tolist()
        args = {"pixels": [[3, 3], [-5, 0]], "depth": depth,
                "K": [[10.0, 0, 3.5], [0, 10.0, 3.5], [0, 0, 1]]}

        # the gateway inlines small arrays with tolist(), so NaN is still there
        _, structured, _ = gateway.format("back_project", gateway.call("back_project", args))
        assert math.isnan(structured["data"]["points"][1][0])

        async def go():
            async with Client(build_server(gateway)) as client:
                listed = await client.list_tools()
                res = await client.call_tool("back_project", args)
                return listed.tools[0].output_schema, res

        schema, res = asyncio.run(go())
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)
    data = res.structured_content["data"]
    # the MCP SDK serialises the result with pydantic, which writes NaN as JSON null
    assert data["valid"] == [True, False]
    assert data["points"][1] == [None, None, None] and data["depth_used"][1] is None
    assert data["points"][0] == pytest.approx([-0.1, -0.1, 2.0])
    jsonschema.validate(res.structured_content, schema)


def test_distorted_pixel_round_trips_through_project():
    d = {"model": "brown_conrady", "coeffs": [0.1, -0.25, 0.001, -0.0005, 0.1]}
    p = np.array([[0.2, -0.1, 1.2]])
    uv, _ = geo.project(p, np.array(K), geo.check_distortion(d))
    depth = np.full((H, W), 1.2)
    res = BackProject().run(pixels=uv, K=K, depth=depth, distortion=d)
    assert np.allclose(res.data["points"], p, atol=1e-9)
