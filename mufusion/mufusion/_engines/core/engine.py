# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 mu-files
"""CoreEngine — Python Engine adapter over the abi3 native extension."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np

from ..._timing import PerfTimer
from ..graph import EngineTiming, get_engine_timing
from . import _engine_load, binding

if TYPE_CHECKING:
    from ..._array import Array
    from ..build import OpNode


# The engine reads an array whose channels are on axis 0 as a stack of
# frames of one channel each, so a node whose input 0 is such an array
# names its channels by these frame attrs instead.
_FRAME_ATTRS = {
    "dest_channels": "dest_frames",
    "dest_channels_source": "dest_frames_source",
    "src_channels": "src_frames",
    "channel_reps": "frame_reps",
    "channel_before": "frame_before",
    "channel_after": "frame_after",
}
_SCALAR_OPS = frozenset({"add_scalar", "sub_scalar", "mul_scalar", "div_scalar"})


def _engine_attrs(node: "OpNode") -> Dict[str, Any]:
    """The attrs of ``node`` as the engine reads them.

    A node with no attributes stores ``None``.
    """
    if node.attrs is None:
        return {}
    attrs = dict(node.attrs)
    if not node.inputs or node.inputs[0].meta.channel_axis != 0:
        return attrs
    lowered = {_FRAME_ATTRS.get(key, key): value for key, value in attrs.items()}
    if "frame_reps" in lowered:
        lowered["channel_reps"] = 1
    constants = attrs.get("constant_values")
    if node.op == "pad" and constants is not None and len(constants) == 6:
        # The engine reads the frame fills after the channel fills.
        lowered["constant_values"] = np.concatenate(
            [constants[:4], np.zeros(2, constants.dtype), constants[4:]]
        )
    if node.op in _SCALAR_OPS and len(attrs["value"]) > 1:
        lowered["per_frame"] = True
    return lowered


class CoreEngine:
    """Python adapter over the abi3 ``_core_engine`` extension (via ``_engine_load``)."""

    def __init__(self) -> None:
        self._supported_ops: frozenset[str] | None = None

    @property
    def supported_ops(self) -> frozenset[str]:
        if self._supported_ops is None:
            from ..ops import OPS_BY_NAME

            self._supported_ops = frozenset(OPS_BY_NAME)
        return self._supported_ops

    def execute(
        self,
        nodes: List["Array"],
        values: Dict[int, np.ndarray],
        root: "Array",
        output: np.ndarray | None = None,
    ) -> None:
        """Run ``nodes``; write ``root`` into ``values``.

        Every array in ``values`` has its ``meta.buffer_shape``, so a 1D
        array is a one-row ``(1, N)`` buffer.

        ``output``, when given, is the buffer for ``root``. It already has
        ``root``'s buffer shape, dtype, and a layout this engine can bind.
        """
        produced = {id(t) for t in nodes}
        input_arrays: List["Array"] = []
        seen_in: set[int] = set()
        for t in nodes:
            assert t._node is not None
            for inp in t._node.inputs:
                iid = id(inp)
                if iid not in produced and iid not in seen_in:
                    input_arrays.append(inp)
                    seen_in.add(iid)

        all_arrays = input_arrays + nodes
        id_of = {id(t): i for i, t in enumerate(all_arrays)}

        root_id = id(root)
        in_binds: Dict[int, np.ndarray] = {}
        for t in input_arrays:
            tid = id(t)
            if tid not in values:
                raise ValueError(f"missing materialized input for array {tid}")
            in_binds[id_of[tid]] = values[tid]
        for t in nodes:
            tid = id(t)
            if tid in values and tid != root_id:
                in_binds[id_of[tid]] = values[tid]

        # Kernels write every dest pixel, so do not spend a pass zeroing arr.
        if output is None:
            out = np.empty(root.meta.buffer_shape, dtype=root.meta.dtype)
        else:
            out = output
        values[root_id] = out

        array_descs = []
        for t in all_arrays:
            m = t.meta
            if m.size == 0:
                raise NotImplementedError(
                    f"CoreEngine cannot run an array of shape {m.shape}; an empty "
                    "array has no node to run"
                )
            origin_row, origin_col = m.origin
            canvas_x0, canvas_y0, canvas_width, canvas_height = m.canvas
            # The engine reads a CHW array as frames on axis 0 with one
            # channel each, a 4-axis stack as frames on axis 0, and any
            # other array with its channels last.
            array_descs.append(
                {
                    "id": id_of[id(t)],
                    "dtype": m.dtype.num,
                    "shape": list(m.buffer_shape),
                    "frame_axis": 0 if m.channel_axis == 0 or m.ndim == 4 else -1,
                    "origin_y": origin_row,
                    "origin_x": origin_col,
                    "canvas_x0": canvas_x0,
                    "canvas_y0": canvas_y0,
                    "canvas_width": canvas_width,
                    "canvas_height": canvas_height,
                    "oob_valid": bool(m.oob_valid),
                }
            )

        graph_nodes = []
        for t in nodes:
            assert t._node is not None
            graph_nodes.append(
                {
                    "id": len(graph_nodes),
                    "op": t._node.op,
                    "inputs": [id_of[id(inp)] for inp in t._node.inputs],
                    "outputs": [id_of[id(t)]],
                    "attrs": _engine_attrs(t._node),
                }
            )

        graph = {
            "array_descs": array_descs,
            "inputs": [id_of[id(t)] for t in input_arrays],
            "output": id_of[root_id],
            "nodes": graph_nodes,
        }
        # OPS detail attaches under the open graph_compute step (stack top).
        record_ops = (
            get_engine_timing() >= EngineTiming.OPS and PerfTimer.current() is not None
        )
        timings = _engine_load.execute_graph(graph, in_binds, out, record_ops)
        if record_ops and timings:
            timer = PerfTimer.current()
            assert timer is not None
            steps = [
                (_timing_row_name(row), row["exclusive_ns"] * 1e-9) for row in timings
            ]
            timer.add_completed_steps(steps)

    def is_bindable(self, arr: np.ndarray, channel_axis: Optional[int] = None) -> bool:
        """True when the core engine can read or write ``arr`` as it is."""
        return binding.is_bindable(arr, channel_axis)

    def bound_source(
        self, arr: np.ndarray, channel_axis: Optional[int]
    ) -> Optional["Array"]:
        """An array that reads ``arr`` when it is not bindable, or ``None`` to copy."""
        return binding.bound_source(arr, channel_axis)

    def bound_output(
        self, result: "Array", out: np.ndarray
    ) -> Optional[Tuple["Array", np.ndarray]]:
        """The array to run and the buffer to write so ``out`` shows ``result``.

        ``None`` means the caller copies into ``out``.
        """
        return binding.bound_output(result, out)


def _timing_row_name(row: Dict) -> str:
    """Name for ``--timing ops``: the engine's label for the row, then
    ``(engine)``. The label names every op the engine fused into the row.
    It is ``(engine, passed through)`` when the engine called no kernel
    and passed the input through, ``(engine, not run)`` when it did
    neither, and ``(engine, not sampled)`` when the kernel ran but none of
    its calls was timed, so its time is unknown."""
    name = row["label"]
    if row["calls"] == 0:
        if row["passed_through"]:
            return f"{name} (engine, passed through)"
        return f"{name} (engine, not run)"
    if row["timed_calls"] == 0:
        return f"{name} (engine, not sampled)"
    return f"{name} (engine)"
