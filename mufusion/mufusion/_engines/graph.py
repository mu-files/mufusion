# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 mu-files
"""muraw compute graph: OpNode / Array DAG, engine protocol, and orchestration.

Pipeline code (e.g. ``raw_render``) builds this portable DAG, and the
default engine runs it in one call per ``realize()``. Python code that is
not an engine op runs on a realized array.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Dict, List, Optional, Protocol, Tuple, runtime_checkable

import numpy as np

from .._array import Array, ArrayMeta, _seal_ndarray, supported_dtype
from .._timing import PerfTimer
from .build import OpNode, check_engine_layout, emit, op
from .ops import Op

__all__ = [
    "Engine",
    "EngineTiming",
    "OpNode",
    "check_engine_layout",
    "emit",
    "engine_timing",
    "get_default_engine",
    "get_engine_timing",
    "op",
    "realize",
    "set_default_engine",
    "set_engine_timing",
]

# ---------------------------------------------------------------------------
# Engine timing policy
# ---------------------------------------------------------------------------


class EngineTiming(IntEnum):
    """How much detail ``graph.realize`` / execute should record."""

    OFF = 0
    SEGMENTS = 1  # one row per engine execute
    OPS = 2  # + per-op rows inside an engine segment


engine_timing: EngineTiming = EngineTiming.OFF


def get_engine_timing() -> EngineTiming:
    return engine_timing


def set_engine_timing(level: EngineTiming | int | str) -> None:
    """Set engine compute timing detail."""
    global engine_timing
    if isinstance(level, str):
        engine_timing = EngineTiming[level.strip().upper()]
    else:
        engine_timing = EngineTiming(level)


# ---------------------------------------------------------------------------
# Engine protocol + default registry
# ---------------------------------------------------------------------------

_default_engine: Optional["Engine"] = None


@runtime_checkable
class Engine(Protocol):
    """Backend that executes contiguous engine-affinity graph segments."""

    @property
    def supported_ops(self) -> frozenset[str]:
        """Op names this engine can execute."""
        ...

    def execute(
        self,
        nodes: List[Array],
        values: dict[int, np.ndarray],
        root: Array,
        output: Optional[np.ndarray] = None,
    ) -> None:
        """Run ``nodes``; write ``root`` into ``values`` (and any needed intermediates).

        Every array in ``values`` has its ``meta.buffer_shape``, so a 1D
        array is a one-row ``(1, N)`` buffer.

        ``output``, when given, is the buffer for ``root``. It already has
        ``root``'s buffer shape, dtype, and a layout this engine can bind.

        At engine timing OPS, record per-op ``{op} (engine)`` children under the
        current ``graph_compute`` step via ``PerfTimer.current()``.
        """
        ...

    def is_bindable(self, arr: np.ndarray, channel_axis: Optional[int] = None) -> bool:
        """True when this engine can read or write ``arr`` as it is."""
        ...

    def bound_source(
        self, arr: np.ndarray, channel_axis: Optional[int]
    ) -> Optional[Array]:
        """An array that reads ``arr`` when it is not bindable, or ``None`` to copy."""
        ...

    def bound_output(
        self, result: Array, out: np.ndarray
    ) -> Optional[Tuple[Array, np.ndarray]]:
        """The array to run and the buffer to write so ``out`` shows ``result``.

        ``None`` means the caller copies into ``out``.
        """
        ...


def get_default_engine() -> Engine:
    if _default_engine is None:
        raise RuntimeError(
            "no engine is installed. import mufusion installs the core engine, "
            "or pass one to set_default_engine"
        )
    return _default_engine


def set_default_engine(engine: Engine) -> None:
    global _default_engine
    _default_engine = engine


def _run_op_arrays(
    op_arrays: List[Array],
    values: Dict[int, np.ndarray],
    root: Array,
    output: Optional[np.ndarray] = None,
) -> None:
    """Run ``op_arrays`` as one engine call that writes ``root``."""
    if engine_timing < EngineTiming.SEGMENTS:
        get_default_engine().execute(op_arrays, values, root, output=output)
        return
    parent = PerfTimer.current()
    timing = PerfTimer.inactive
    if parent is not None:
        timing = parent.start_step("graph_compute")
    try:
        get_default_engine().execute(op_arrays, values, root, output=output)
    finally:
        timing.close()


def _sources_only(node: OpNode) -> bool:
    """True when every input of ``node`` is a source array.

    The graph is then this one op. A source has no node, so the op cannot
    be part of a cycle and there is no order to find.
    """
    for inp in node.inputs:
        if inp._node is not None:
            return False
    return True


def _source_values(node: OpNode) -> Dict[int, np.ndarray]:
    """The pixels of ``node``'s inputs, one entry per array."""
    values: Dict[int, np.ndarray] = {}
    for inp in node.inputs:
        if inp._data is None:
            raise ValueError("source Array has no data")
        values[id(inp)] = inp._data
    return values


def _ordered_ops(
    root: Array, force_recompute: bool
) -> Tuple[Dict[int, np.ndarray], List[Array]]:
    """``root``'s ops in dependency order, and the pixels already computed.

    A source's pixels are included. An op realized earlier is included
    too, unless ``force_recompute`` drops that cache. The walk raises
    when an op reads itself, through any chain of inputs.
    """
    values: Dict[int, np.ndarray] = {}
    op_arrays: List[Array] = []
    done: set[int] = set()
    visiting: set[int] = set()
    stack: List[Array] = [root]
    while stack:
        current = stack[-1]
        tid = id(current)
        if tid in done:
            stack.pop()
            continue
        if current._node is None:
            if current._data is None:
                raise ValueError("source Array has no data")
            values[tid] = current._data
            done.add(tid)
            stack.pop()
            continue
        if tid not in visiting:
            visiting.add(tid)
            for inp in reversed(current._node.inputs):
                inp_id = id(inp)
                if inp_id in visiting and inp_id not in done:
                    raise ValueError("cycle detected in compute graph")
                if inp_id not in done:
                    stack.append(inp)
            continue
        op_arrays.append(current)
        if current._data is not None and not force_recompute:
            values[tid] = current._data
        visiting.remove(tid)
        done.add(tid)
        stack.pop()
    return values, op_arrays


def _store_result(
    root: Array,
    requested: Array,
    bound: Optional[np.ndarray],
    values: Dict[int, np.ndarray],
    out: Optional[np.ndarray],
    force_recompute: bool,
) -> np.ndarray:
    """Keep or copy the pixels ``values`` holds for ``root``."""
    root_pixels = values.get(id(root))
    if root_pixels is None:
        raise RuntimeError("realize finished without materializing root")
    if bound is None and root is requested:
        root._data = _seal_ndarray(root_pixels)
        return _result(_as_numpy_shape(root), out)
    if force_recompute:
        requested._data = None
    if bound is not None:
        return out
    return _result(root_pixels.reshape(root.meta.shape), out)


def realize(
    root: Array,
    *,
    force_recompute: bool = False,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Run the graph if needed and return ``root``'s pixels.

    Only ``root`` keeps its pixels. The engine's buffers for the other
    arrays are dropped on return. ``out`` is the exception: when the engine
    writes it directly, those pixels stay in the caller's array and are not
    kept on ``root``.

    ``out`` must have ``root``'s shape and be writeable. For a different
    dtype the result is ``root.astype(out.dtype)``, which must be a
    ``same_kind`` cast; a ``root`` realized earlier is cast that way too.
    ``out`` may share memory with a buffer the graph reads, as NumPy's
    ``out=`` may; the engine then writes its own buffer and copies it into
    ``out`` after the run. The engine writes ``out`` when it can bind that
    buffer, and when ``out`` flips or permutes the axes of a buffer it can
    bind: ``root`` gets the same flip and transpose, and the engine writes
    that buffer. Anything else is copied into ``out``, including a negative
    stride that skips elements, such as ``[:, ::-2]``. The written buffer
    is neither sealed nor kept on ``root``. With ``force_recompute``, a
    cache ``root`` already had is
    dropped unless the new pixels replace it, so a later ``realize()``
    never returns the old pixels.

    An array the caller realized earlier has ``_data``, which is handed to
    the engine as an extra bind. The engine skips a producer when that
    buffer covers the array's canvas. ``force_recompute`` omits those binds
    and reruns every op.

    A reshape of pixels is ``np.reshape`` of those pixels, a view. When
    ``root`` is only reshapes of some array, that array is realized and
    the result is its pixels reshaped. The engine would otherwise copy:
    a ``reshape`` that is the last node has the caller's buffer to fill
    and its producer's buffer to fill it from.

    An array that several row-by-row ops read is not stored as a whole
    image: the engine computes its rows as the readers need them. Where
    the reads of one row are far apart, as with a flip of the array or a
    shifted read, the row is computed again for the later read. To compute
    such an array once, realize it first; later graphs read its pixels.
    An array read by a tiled or whole-image op (``rot90``, ``transpose``)
    is still stored as a whole image.
    """
    requested = root
    if out is not None:
        _check_realize_out(requested, out)
        if out.dtype != requested.dtype:
            root = requested.astype(out.dtype)
    if root._data is not None and not force_recompute:
        return _result(_as_numpy_shape(root), out)

    bound = None
    if out is not None:
        root, bound = _prepare_output(root, out)

    # One op on sources, written straight into ``out``. The reshape walk
    # and the result store are for every other graph.
    node = root._node
    if (
        out is not None
        and bound is out
        and node is not None
        and node.op is not Op.reshape
        and _sources_only(node)
    ):
        _run_op_arrays([root], _source_values(node), root, output=out)
        if force_recompute:
            requested._data = None
        return out

    source = root
    while source._node is not None and source._node.op is Op.reshape:
        if source._data is not None and not force_recompute:
            break
        source = source._node.inputs[0]
    if source is not root:
        realize(source, force_recompute=force_recompute)
        root._data = _seal_ndarray(np.reshape(source._data, root.meta.buffer_shape))
        return _result(_as_numpy_shape(root), out)

    node = root._node
    if node is not None and _sources_only(node):
        values = _source_values(node)
        op_arrays = [root]
    else:
        values, op_arrays = _ordered_ops(root, force_recompute)
        if not op_arrays:
            return _result(_as_numpy_shape(root), out)

    _run_op_arrays(op_arrays, values, root, output=bound)
    return _store_result(root, requested, bound, values, out, force_recompute)


def _as_numpy_shape(array: Array) -> np.ndarray:
    """``array``'s cached buffer in its NumPy shape: ``(N,)`` for a 1D array."""
    assert array._data is not None
    if array.meta.is_1d:
        return array._data.reshape(array.meta.shape)
    return array._data


def _result(pixels: np.ndarray, out: Optional[np.ndarray]) -> np.ndarray:
    """``pixels``, or ``out`` with ``pixels`` copied into it. ``pixels``
    has ``out``'s dtype."""
    if out is None:
        return pixels
    np.copyto(out, pixels)
    return out


def _check_realize_out(root: Array, out: np.ndarray) -> None:
    """Raise unless ``out`` can receive ``root``'s pixels."""
    if not isinstance(out, np.ndarray):
        raise TypeError("realize out= must be a numpy ndarray")
    if out.shape != root.shape:
        raise ValueError(
            f"realize out= shape {out.shape} does not match result shape {root.shape}"
        )
    if not out.flags.writeable:
        raise ValueError("realize out= array is read-only")
    if out.dtype != root.dtype:
        if not np.can_cast(root.dtype, out.dtype, casting="same_kind"):
            raise TypeError(
                f"realize out= cannot cast {root.dtype} to {out.dtype} "
                "with casting 'same_kind'"
            )
        supported_dtype(out.dtype)


def _prepare_output(root: Array, out: np.ndarray) -> Tuple[Array, Optional[np.ndarray]]:
    """The graph to run and the buffer the engine writes.

    The buffer is ``out`` when the engine can bind it, or the buffer under
    ``out`` that ``bound_output`` finds. ``None`` means the engine writes
    its own buffer and the pixels are copied into ``out``.
    """
    if _engine_can_write(root.meta, out):
        return root, out
    laid = get_default_engine().bound_output(root, out)
    return laid if laid is not None else (root, None)


def _engine_can_write(meta: ArrayMeta, out: np.ndarray) -> bool:
    """True when the engine can write ``out`` as ``meta``'s buffer.

    ``out`` has to have ``meta``'s buffer shape and dtype. A 1D result's
    buffer is ``(1, N)``, so an ``(N,)`` ``out`` is copied into instead.
    NumPy records a packed, element-aligned array on its flags, and that
    array is this buffer. A layout the flags do not settle, such as a
    padded row, is asked of the engine.
    """
    if out.dtype != meta.dtype or tuple(out.shape) != meta.buffer_shape:
        return False
    flags = out.flags
    if flags.c_contiguous and flags.aligned:
        return True
    return get_default_engine().is_bindable(out, meta.channel_axis)
