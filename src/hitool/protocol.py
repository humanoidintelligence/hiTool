"""Wire format between the gateway and the tool workers.

This protocol is internal to hiTool: the gateway (:mod:`hitool.gateway`) and the
workers (:mod:`hitool.serving.worker`) share this module, so both sides always
agree. Agents never see it; they talk MCP to the gateway.

Payloads are msgpack. An ndarray is a dict ``{"__ndarray__": <raw bytes>, "dtype",
"shape"}``. We deliberately do **not** use pickle and refuse ``object``-dtype
arrays, so decoding a payload can never run code.
"""

from __future__ import annotations

from typing import Any

import numpy as np

MSGPACK_MEDIA_TYPE = "application/msgpack"

#: Version of the worker wire format, reported by ``/metadata`` as
#: ``protocol_version``. The gateway refuses a worker with another version.
PROTOCOL_VERSION = 1

# dtype kinds we are willing to (de)serialize: bool, int, uint, float. 'O'
# (object) is excluded on purpose, as are strings, datetimes and voids.
_SAFE_KINDS = set("biuf")


def encode_array(arr: np.ndarray) -> dict[str, Any]:
    """Encode an ndarray as a dict of raw bytes + dtype + shape."""
    arr = np.asarray(arr)
    if arr.dtype.kind == "O":
        raise ValueError("refusing to serialize object-dtype array (unsafe)")
    if arr.dtype.kind not in _SAFE_KINDS:
        raise ValueError(f"refusing to serialize dtype {arr.dtype!r}")
    return {
        "__ndarray__": np.ascontiguousarray(arr).tobytes(),
        "dtype": str(arr.dtype),
        "shape": list(arr.shape),
    }


def decode_array(obj: dict[str, Any]) -> np.ndarray:
    """Inverse of :func:`encode_array`, rejecting unsafe dtypes."""
    dtype = np.dtype(obj["dtype"])
    if dtype.kind == "O":
        raise ValueError("refusing to deserialize object-dtype array (unsafe)")
    if dtype.kind not in _SAFE_KINDS:
        raise ValueError(f"refusing to deserialize dtype {dtype!r}")
    raw = obj["__ndarray__"]
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raise TypeError("array data must be raw bytes")
    # copy() so the result is writable and does not pin the message buffer
    return np.frombuffer(raw, dtype=dtype).reshape(obj["shape"]).copy()


def is_encoded_array(obj: Any) -> bool:
    """True if ``obj`` looks like an :func:`encode_array` payload."""
    return isinstance(obj, dict) and "__ndarray__" in obj


def encode_tree(value: Any) -> Any:
    """Encode every ndarray inside nested dicts / lists; numpy scalars become Python scalars."""
    if isinstance(value, np.ndarray):
        return encode_array(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: encode_tree(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode_tree(v) for v in value]
    return value


def decode_tree(value: Any) -> Any:
    """Inverse of :func:`encode_tree`: encoded arrays at any depth become ndarrays."""
    if is_encoded_array(value):
        return decode_array(value)
    if isinstance(value, dict):
        return {k: decode_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [decode_tree(v) for v in value]
    return value


def pack(payload: Any) -> bytes:
    """Pack a payload as msgpack bytes. ndarrays anywhere in it are encoded first."""
    return _msgpack().packb(encode_tree(payload), use_bin_type=True)


def unpack(data: bytes) -> Any:
    """Unpack msgpack bytes and decode arrays; malformed input raises ``ValueError``."""
    try:
        obj = _msgpack().unpackb(data, raw=False)
    except Exception as exc:  # msgpack raises several types; normalize them
        raise ValueError(f"malformed msgpack payload: {exc}") from exc
    try:
        return decode_tree(obj)
    except (KeyError, TypeError) as exc:
        raise ValueError(f"malformed array in payload: {exc!r}") from exc


def _msgpack():
    try:
        import msgpack
    except ImportError as exc:  # pragma: no cover - import guard
        raise ImportError("the worker wire format needs msgpack: pip install msgpack") from exc
    return msgpack
