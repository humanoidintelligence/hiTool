"""``echo``: a stand-in tool for testing the whole chain without a GPU, weights or network.

It returns ``text`` unchanged and, if ``array`` is given, its shape and sum. An array with
more than ``inline_max`` elements (an ``args`` entry, default 16) is also saved as a
``.npy`` file under the worker's output directory and returned in ``files``.
"""

from __future__ import annotations

import tempfile
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from hitool.families.base import Family, register
from hitool.result import ToolResult
from hitool.spec import ArraySpec, ParamSpec, ToolSpec


@register("echo")
class Echo(Family):
    spec = ToolSpec(
        name="echo",
        description=(
            "Test tool: returns the text unchanged and, if an array is given, its shape "
            "and sum. A large array is saved to a .npy file and its path returned."
        ),
        category="perception",
        params=(
            ParamSpec("text", "string", required=True, description="Text to echo back."),
            ParamSpec(
                "array",
                "array",
                required=False,
                description="Optional numeric array.",
                array=ArraySpec(dtype="float64", shape=None),
            ),
        ),
        outputs=(
            ParamSpec("text", "string", description="The input text."),
            ParamSpec("shape", "array", required=False, description="Shape of the array."),
            ParamSpec("sum", "number", required=False, description="Sum of the array."),
            ParamSpec("array", "string", required=False, in_files=True,
                      description="Path of the saved array."),
        ),
    )

    def __init__(self, inline_max: int = 16, **args: Any) -> None:
        super().__init__(inline_max=inline_max, **args)
        self.inline_max = int(inline_max)

    def run(self, text: str, array: np.ndarray | None = None) -> ToolResult:
        data: dict = {"text": text}
        files: dict = {}
        if array is not None:
            arr = np.asarray(array)
            data["shape"] = list(arr.shape)
            data["sum"] = float(arr.sum())
            if arr.size > self.inline_max:
                files["array"] = str(self._save(arr))
        return ToolResult.success(f"echoed {len(text)} characters", data=data, files=files)

    def _save(self, arr: np.ndarray) -> Path:
        out = self.output_dir or Path(tempfile.gettempdir()) / "hitool"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"echo-{uuid.uuid4().hex[:12]}.npy"
        np.save(path, arr, allow_pickle=False)
        return path.resolve()
