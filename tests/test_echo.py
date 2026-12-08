import numpy as np
import pytest

from hitool.families import Family, get_family, list_families, register
from hitool.result import ErrorCode
from hitool.spec import ToolSpec


def test_registry_has_echo():
    assert "echo" in list_families()
    assert get_family("echo").spec.name == "echo"
    with pytest.raises(KeyError):
        get_family("nope")


def test_register_requires_spec():
    with pytest.raises(TypeError):
        @register("bad_no_spec")
        class Bad(Family):
            pass


def test_register_custom_family():
    @register("custom_test_family")
    class Custom(Family):
        spec = ToolSpec(name="custom", description="", category="planning")

    assert get_family("custom_test_family") is Custom


def test_echo_text_only():
    echo = get_family("echo")()
    echo.load()
    r = echo.run(**echo.prepare({"text": "hi"}))
    assert r.ok and r.code is ErrorCode.OK
    assert r.data == {"text": "hi"}
    assert r.files == {}


def test_echo_small_array_inline(tmp_path):
    echo = get_family("echo")()
    echo.output_dir = tmp_path
    r = echo.run(**echo.prepare({"text": "x", "array": [[1, 2], [3, 4]]}))
    assert r.data["shape"] == [2, 2]
    assert r.data["sum"] == 10.0
    assert r.files == {}


def test_echo_large_array_to_file(tmp_path):
    echo = get_family("echo")(inline_max=4)
    echo.output_dir = tmp_path
    r = echo.run(**echo.prepare({"text": "x", "array": list(range(10))}))
    path = r.files["array"]
    assert path.startswith(str(tmp_path))
    np.testing.assert_array_equal(np.load(path), np.arange(10, dtype=float))


def test_prepare_npy_path(tmp_path):
    p = tmp_path / "a.npy"
    np.save(p, np.ones((2, 3)))
    echo = get_family("echo")()
    inputs = echo.prepare({"text": "x", "array": str(p)})
    assert inputs["array"].shape == (2, 3)


def test_prepare_rejects_bad_input(tmp_path):
    echo = get_family("echo")()
    with pytest.raises(ValueError, match="missing"):
        echo.prepare({})
    with pytest.raises(ValueError, match="unknown"):
        echo.prepare({"text": "x", "other": 1})
    with pytest.raises(ValueError, match="not found"):
        echo.prepare({"text": "x", "array": str(tmp_path / "missing.npy")})
    with pytest.raises(ValueError, match=".npy"):
        echo.prepare({"text": "x", "array": "foo.txt"})
    with pytest.raises(ValueError):
        echo.prepare({"text": "x", "array": ["a", "b"]})
