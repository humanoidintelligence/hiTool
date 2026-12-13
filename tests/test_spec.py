import pytest

from hitool.result import ErrorCode, ToolResult
from hitool.spec import ArraySpec, ParamSpec, ToolSpec


def _spec():
    return ToolSpec(
        name="t",
        description="a tool",
        category="planning",
        params=(
            ParamSpec("text", "string", description="some text"),
            ParamSpec("k", "integer", required=False, default=3),
            ParamSpec("mode", "string", required=False, enum=("a", "b")),
            ParamSpec("mask", "array", array=ArraySpec("uint8", (None, None))),
        ),
        outputs=(
            ParamSpec("label", "string", description="a label"),
            ParamSpec("n", "integer", required=False),
            ParamSpec("points", "array", description="waypoints"),
            ParamSpec("saved", "string", in_files=True, description="path of the saved array"),
        ),
        frames={"mask": "camera"},
    )


def test_input_schema():
    schema = _spec().input_schema()
    assert schema["type"] == "object"
    assert schema["required"] == ["text", "mask"]
    assert schema["additionalProperties"] is False
    props = schema["properties"]
    assert props["text"] == {"type": "string", "description": "some text"}
    assert props["k"]["default"] == 3
    assert props["mode"]["enum"] == ["a", "b"]
    assert props["mask"]["anyOf"] == [{"type": "string"}, {"type": "array"}]
    assert "uint8 array, (N, N)" in props["mask"]["description"]


def test_output_schema_describes_the_envelope():
    schema = _spec().output_schema()
    # the fixed result envelope, not the raw outputs at the root
    assert schema["type"] == "object"
    assert schema["required"] == ["ok", "code", "message", "data", "frames"]
    assert "files" not in schema["properties"]
    assert schema["additionalProperties"] is False
    data = schema["properties"]["data"]
    # outputs live under data.properties; the in_files one (saved) arrives as a resource
    # reference that data's open properties accept, so it is not listed
    assert set(data["properties"]) == {"label", "n", "points"}
    saved = next(p for p in _spec().outputs if p.name == "saved")
    assert saved.output_json_schema()["required"] == ["uri", "path"]
    # nothing under data is required: a failed call carries data: {}
    assert "required" not in data
    # an array output is a nested list or a resource reference {uri, path, dtype, shape}
    assert data["properties"]["points"]["anyOf"][0] == {"type": "array"}
    assert data["properties"]["points"]["anyOf"][1]["required"] == ["uri", "path"]
    # frames is an open string map
    assert schema["properties"]["frames"]["additionalProperties"] == {"type": "string"}


def test_output_schema_none_without_outputs():
    spec = ToolSpec(name="t", description="", category="planning")
    assert spec.output_schema() is None


def test_annotations_are_read_only():
    assert ToolSpec.annotations() == {
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    }


def test_dict_roundtrip():
    spec = _spec()
    assert ToolSpec.from_dict(spec.to_dict()) == spec


def test_validation():
    with pytest.raises(ValueError):
        ToolSpec(name="x", description="", category="action")
    with pytest.raises(ValueError):
        ParamSpec("p", "tensor")
    with pytest.raises(ValueError):
        ToolSpec(name="x", description="", category="perception",
                 params=(ParamSpec("a"), ParamSpec("a")))


def test_array_spec_check():
    a = ArraySpec("float32", (None, 3))
    assert a.check((10, 3)) is None
    assert a.check((10, 4)) is not None
    assert a.check((10,)) is not None
    assert ArraySpec().check((1, 2, 3)) is None


def test_result_roundtrip_and_codes():
    r = ToolResult.failure(ErrorCode.NO_VALID_PATH, "blocked")
    assert not r.ok
    back = ToolResult.from_dict(r.to_dict())
    assert back.code is ErrorCode.NO_VALID_PATH
    assert back.message == "blocked"
    assert ToolResult.from_dict({"ok": False, "code": "WHAT"}).code is ErrorCode.INTERNAL
    with pytest.raises(ValueError):
        ToolResult.failure(ErrorCode.OK, "no")
    for name in ("OK", "INVALID_INPUT", "FRAME_MISMATCH", "BACKEND_UNAVAILABLE", "BUSY", "TIMEOUT",
                 "INTERNAL", "START_OCCUPIED", "GOAL_OCCUPIED", "START_OUTSIDE_MAP",
                 "GOAL_OUTSIDE_MAP", "NO_VALID_PATH"):
        assert ErrorCode(name).value == name


def test_result_images_roundtrip_over_protocol():
    from hitool.worker import protocol

    r = ToolResult.success("x", images={"annotated": b"\x89PNG..."})
    back = ToolResult.from_dict(protocol.unpack(protocol.pack(r.to_dict())))
    assert back.images == {"annotated": b"\x89PNG..."}
    assert ToolResult.from_dict({"ok": True}).images == {}
