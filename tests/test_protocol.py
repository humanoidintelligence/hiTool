import numpy as np
import pytest

from hitool.worker import protocol


def test_array_roundtrip():
    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    out = protocol.decode_array(protocol.encode_array(arr))
    assert out.dtype == np.float32
    assert out.shape == (3, 4)
    np.testing.assert_array_equal(out, arr)
    out[0, 0] = 99  # decoded arrays are writable
    assert arr[0, 0] == 0


def test_non_contiguous_array():
    arr = np.arange(12).reshape(3, 4).T
    np.testing.assert_array_equal(protocol.decode_array(protocol.encode_array(arr)), arr)


def test_refuses_object_dtype():
    with pytest.raises(ValueError):
        protocol.encode_array(np.array([object()], dtype=object))
    with pytest.raises(ValueError):
        protocol.decode_array({"__ndarray__": b"", "dtype": "O", "shape": [0]})


def test_refuses_string_dtype_and_base64():
    with pytest.raises(ValueError):
        protocol.decode_array({"__ndarray__": b"ab", "dtype": "<U1", "shape": [0]})
    with pytest.raises(TypeError):
        protocol.decode_array({"__ndarray__": "AAAA", "dtype": "uint8", "shape": [3]})


def test_pack_unpack_tree():
    payload = {
        "a": np.ones((2, 2), dtype=np.uint8),
        "b": [np.float64(1.5), {"c": np.zeros(3, dtype=bool)}],
        "s": "text",
        "n": None,
    }
    out = protocol.unpack(protocol.pack(payload))
    np.testing.assert_array_equal(out["a"], payload["a"])
    assert out["b"][0] == 1.5
    assert out["b"][1]["c"].dtype == bool
    assert out["s"] == "text"
    assert out["n"] is None


def test_unpack_malformed():
    with pytest.raises(ValueError):
        protocol.unpack(b"\xc1")
    with pytest.raises(ValueError):
        protocol.unpack(protocol._msgpack().packb({"__ndarray__": "x", "dtype": "uint8"}))


def test_protocol_version_is_int():
    assert isinstance(protocol.PROTOCOL_VERSION, int)
