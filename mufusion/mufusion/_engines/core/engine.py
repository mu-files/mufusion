# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 mu-files
"""CoreEngine — Python Engine adapter over the abi3 native extension."""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np

from ..._timing import PerfTimer
from .. import graph as _graph_module
from ..build import resolve_wire
from ..graph import EngineTiming
from ..ops import Op, catalog_op
from . import _engine_load, binding

if TYPE_CHECKING:
    from ..._array import Array
    from ..build import OpNode


# The integer wire. A graph is ``(words, sides)``. ``words`` is one int32
# buffer and ``sides`` holds the values that are not integers.
#
# words:
#   n_descs, n_inputs, output_id, n_nodes
#   n_descs times the fifteen integers of a desc: id, dtype, ndim, four
#     shape lengths, frame_axis, origin_y, origin_x, canvas_x0,
#     canvas_y0, canvas_width, canvas_height, oob_valid. The bytes except
#     the id are ``ArrayMeta.wire_desc``; the id is written into the copy.
#   n_inputs ids
#   each node: its ``Op`` value, n_inputs, n_attrs, its input ids, its
#     output id, and n_attrs times (key_index, tag, payload)
# A tag is 0 for an i32, 1 for an enum index, 2 for a dtype number, and
# 3 for a side value, whose payload is the index into ``sides``.
_TAG_SIDE = 3


def _desc_bytes(array: "Array", wire_id: int) -> bytes:
    """``array``'s desc bytes, with ``wire_id`` in the first slot."""
    meta = array.meta
    if meta.size == 0:
        raise NotImplementedError(
            f"CoreEngine cannot run an array of shape {meta.shape}; an empty "
            "array has no node to run"
        )
    raw = bytearray(meta.wire_desc)
    struct.pack_into("i", raw, 0, wire_id)
    return bytes(raw)


def _attr_parts(
    node: "OpNode",
) -> Tuple[Tuple[Tuple[int, int, int], ...], Tuple[Any, ...]]:
    """The integer attrs and the side values of ``node``."""
    if node.wire is not None:
        return node.wire  # type: ignore[return-value]
    if not node.attrs:
        return (), ()
    spec = catalog_op(node.op.name)
    if spec is None:
        raise ValueError(f"unknown op {node.op!r}")
    resolved = resolve_wire(spec, node.inputs, node.attrs)
    if resolved is None:
        return (), ()
    return resolved


def _node_bytes(
    node: "OpNode",
    input_ids: Tuple[int, ...] | List[int],
    output_id: int,
    sides: List[Any],
) -> bytes:
    """``node`` as wire integers, appending its non-integer values to ``sides``."""
    ints, side_values = _attr_parts(node)
    values = [int(node.op), len(input_ids), len(ints), *input_ids, output_id]
    for key_index, tag, payload in ints:
        if tag == _TAG_SIDE:
            values.extend((key_index, tag, len(sides)))
            sides.append(side_values[payload])
        else:
            values.extend((key_index, tag, int(payload)))
    return struct.pack(f"{len(values)}i", *values)


def wire_graph(payload: Tuple[np.ndarray, List[Any]]) -> Dict[str, Any]:
    """The graph ``payload`` describes, with each op's catalog name.

    Tests read this. The engine reads ``payload`` itself.
    """
    words = [int(value) for value in payload[0].tolist()]
    at = 0

    def take() -> int:
        nonlocal at
        value = words[at]
        at += 1
        return value

    n_descs = take()
    n_inputs = take()
    output = take()
    n_nodes = take()
    descs = []
    for _ in range(n_descs):
        ident = take()
        dtype = take()
        ndim = take()
        shape = [take() for _ in range(4)]
        frame_axis = take()
        origin_y = take()
        origin_x = take()
        canvas_x0 = take()
        canvas_y0 = take()
        canvas_width = take()
        canvas_height = take()
        oob_valid = take()
        descs.append(
            {
                "id": ident,
                "dtype": dtype,
                "shape": shape[:ndim],
                "frame_axis": frame_axis,
                "origin_y": origin_y,
                "origin_x": origin_x,
                "canvas_x0": canvas_x0,
                "canvas_y0": canvas_y0,
                "canvas_width": canvas_width,
                "canvas_height": canvas_height,
                "oob_valid": bool(oob_valid),
            }
        )
    inputs = [take() for _ in range(n_inputs)]
    nodes = []
    for index in range(n_nodes):
        op = Op(take())
        n_in = take()
        n_attrs = take()
        node_inputs = [take() for _ in range(n_in)]
        node_output = take()
        for _ in range(n_attrs * 3):
            take()
        nodes.append(
            {
                "id": index,
                "op": op.name,
                "inputs": node_inputs,
                "outputs": [node_output],
            }
        )
    return {
        "array_descs": descs,
        "inputs": inputs,
        "output": output,
        "nodes": nodes,
    }


def _binary_call(
    node_array: "Array",
    values: Dict[int, np.ndarray],
    output: np.ndarray | None,
) -> (
    Tuple[Tuple[np.ndarray, Tuple[Any, ...]], List[np.ndarray | None], np.ndarray]
    | None
):
    """The one-node call for two distinct inputs and no side attrs.

    The bytes are fixed for that node: header, the two input descs, the
    result desc, input ids 0 and 1, and the node record. ``None`` when the
    node is not that shape, and the general pack builds the call.
    """
    node = node_array._node
    if node is None or node.wire is not None or len(node.inputs) != 2:
        return None
    left, right = node.inputs
    if left is right:
        return None
    left_meta = left.meta
    right_meta = right.meta
    out_meta = node_array.meta
    if left_meta.size == 0 or right_meta.size == 0 or out_meta.size == 0:
        return None
    # 4 header ints, 3 descs of 15, 2 input ids, 6 node ints.
    raw = bytearray(228)
    view = memoryview(raw)
    struct.pack_into("4i", raw, 0, 3, 2, 2, 1)
    view[16:76] = left_meta.wire_desc
    view[76:136] = right_meta.wire_desc
    struct.pack_into("i", raw, 76, 1)
    view[136:196] = out_meta.wire_desc
    struct.pack_into("i", raw, 136, 2)
    struct.pack_into("8i", raw, 196, 0, 1, int(node.op), 2, 0, 0, 1, 2)
    words = np.frombuffer(bytes(raw), dtype=np.int32)
    left_id = id(left)
    right_id = id(right)
    if left_id not in values or right_id not in values:
        raise ValueError(f"missing materialized input for array {left_id}")
    binds: List[np.ndarray | None] = [values[left_id], values[right_id], None]
    out = _bind_output(node_array, output, values)
    return (words, ()), binds, out


def _bind_output(
    root: "Array", output: np.ndarray | None, values: Dict[int, np.ndarray]
) -> np.ndarray:
    """The buffer ``root`` is written to, recorded in ``values``."""
    if output is None:
        # Kernels write every dest pixel, so do not spend a pass zeroing it.
        output = np.empty(root.meta.buffer_shape, dtype=root.meta.dtype)
    values[id(root)] = output
    return output


def _assembled_call(
    nodes: List["Array"],
    values: Dict[int, np.ndarray],
    root: "Array",
    output: np.ndarray | None,
) -> Tuple[Tuple[np.ndarray, List[Any]], List[np.ndarray | None], np.ndarray]:
    """The call for ``nodes``, numbered in this call's order."""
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
    count = len(all_arrays)
    n_inputs = len(input_arrays)
    # The ids are positions in ``all_arrays``: the inputs, then the nodes.
    # One node therefore needs no map. A larger graph maps an array to its
    # position once, for the inputs of each node.
    one_node = len(nodes) == 1
    id_of = (
        None
        if one_node
        else {id(array): index for index, array in enumerate(all_arrays)}
    )

    root_id = id(root)
    binds: List[np.ndarray | None] = [None] * count
    for index, array in enumerate(input_arrays):
        tid = id(array)
        if tid not in values:
            raise ValueError(f"missing materialized input for array {tid}")
        binds[index] = values[tid]
    for index, array in enumerate(nodes):
        tid = id(array)
        if tid in values and tid != root_id:
            binds[n_inputs + index] = values[tid]

    out = _bind_output(root, output, values)
    output_id = n_inputs if one_node else id_of[root_id]
    parts: List[bytes | bytearray] = [
        struct.pack("4i", count, n_inputs, output_id, len(nodes))
    ]
    for index, array in enumerate(all_arrays):
        parts.append(_desc_bytes(array, index))
    if n_inputs:
        parts.append(struct.pack(f"{n_inputs}i", *range(n_inputs)))
    sides: List[Any] = []
    for index, array in enumerate(nodes):
        assert array._node is not None
        if one_node:
            # A repeated input, as in ``x * x``, is the same position twice.
            input_ids = []
            for inp in array._node.inputs:
                for found, item in enumerate(input_arrays):
                    if item is inp:
                        input_ids.append(found)
                        break
            node_output = n_inputs
        else:
            assert id_of is not None
            input_ids = [id_of[id(inp)] for inp in array._node.inputs]
            node_output = n_inputs + index
        parts.append(_node_bytes(array._node, input_ids, node_output, sides))
    return (np.frombuffer(b"".join(parts), dtype=np.int32), sides), binds, out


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

        One node with two distinct inputs and no side attrs writes its call
        in one buffer. Every other call is packed from the same fields.
        """
        packed = _binary_call(nodes[0], values, output) if len(nodes) == 1 else None
        if packed is None:
            graph, binds, out = _assembled_call(nodes, values, root, output)
        else:
            graph, binds, out = packed
        # OPS detail attaches under the open graph_compute step (stack top).
        record_ops = (
            _graph_module.engine_timing >= EngineTiming.OPS
            and PerfTimer.current() is not None
        )
        timings = _engine_load.execute_graph(graph, binds, out, record_ops)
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
