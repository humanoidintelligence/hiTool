"""``project_points``: 3D points -> pixels (CPU, numpy)."""

import numpy as np
import pytest

from hitool.families.back_project.family_back_project import BackProject
from hitool.families.base import get_family
from hitool.families.project_points.family_project_points import ProjectPoints
from hitool.result import ErrorCode
from hitool.worker.server import WorkerServer

K = [[50.0, 0.0, 31.5], [0.0, 50.0, 23.5], [0.0, 0.0, 1.0]]
LOOK_DOWN = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]   # 1 m above the base origin, looking down


@pytest.fixture
def server(tmp_path):
    fam = ProjectPoints()
    fam.output_dir = tmp_path
    srv = WorkerServer(fam, port=0)
    yield srv
    srv.server_close()


def test_registered_and_spec():
    assert get_family("project_points") is ProjectPoints
    spec = ProjectPoints.spec
    assert spec.name == "project_points" and spec.category == "geometry"
    assert spec.input_schema()["required"] == ["points", "K"]
    assert {p.name for p in spec.outputs} == {"pixels", "in_front", "in_image", "depth"}
    assert "stale pose" in spec.description


def test_camera_frame_projection(server):
    res = server.run_tool({"points": [[0, 0, 2], [0.4, -0.4, 2], [0, 0, -1]], "K": K})
    assert res.ok, res.message
    px = res.data["pixels"]
    assert np.allclose(px[:2], [[31.5, 23.5], [41.5, 13.5]]) and np.isnan(px[2]).all()
    assert res.data["in_front"].tolist() == [True, True, False]
    assert np.allclose(res.data["depth"], [2, 2, -1])
    assert "in_image" not in res.data
    assert res.frames == {"points": "camera", "pixels": "image", "depth": "camera"}


def test_base_frame_with_pose_and_in_image(server):
    res = server.run_tool({"points": [[0, 0, 0], [0.2, 0.2, 0], [5, 0, 0], [0, 0, 2]],
                           "K": K, "camera_pose": LOOK_DOWN, "image_size": [64, 48]})
    assert res.ok
    assert np.allclose(res.data["pixels"][:2], [[31.5, 23.5], [41.5, 13.5]])
    assert res.data["in_front"].tolist() == [True, True, True, False]   # z=2 is above it
    assert res.data["in_image"].tolist() == [True, True, False, False]
    assert np.allclose(res.data["depth"][:3], [1, 1, 1])
    assert res.frames["points"] == "base"


def test_round_trip_with_back_project():
    pts = np.array([[0.1, 0.05, 0.0], [-0.2, 0.1, 0.0]])
    proj = ProjectPoints().run(points=pts, K=K, camera_pose=LOOK_DOWN)
    back = BackProject().run(pixels=proj.data["pixels"], K=K, plane=[0, 0, 1, 0],
                             camera_pose=LOOK_DOWN)
    assert np.allclose(back.data["points"], pts)


def test_in_image_edges():
    res = ProjectPoints().run(points=[[-32.0 / 50, 0, 1], [-31.9 / 50, 0, 1]], K=K,
                              image_size=[64, 48])
    # u = -0.5 is the left edge of pixel 0 (inside); just past it is outside
    assert res.data["in_image"].tolist() == [True, True]
    res = ProjectPoints().run(points=[[-32.1 / 50, 0, 1]], K=K, image_size=[64, 48])
    assert res.data["in_image"].tolist() == [False]


@pytest.mark.parametrize("args", [
    {"points": [[1, 2]]},
    {"points": [[1, 2, float("inf")]]},
    {"image_size": [64]},
    {"image_size": [64.5, 48]},
    {"image_size": [0, 48]},
    {"camera_pose": [0, 0, 0, 0, 0, 0]},
])
def test_bad_inputs(server, args):
    res = server.run_tool({"points": [[0, 0, 1]], "K": K, **args})
    assert not res.ok and res.code == ErrorCode.INVALID_INPUT
