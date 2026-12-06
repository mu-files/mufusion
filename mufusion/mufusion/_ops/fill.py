# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 mu-files
"""Arrays of a value or a ramp: ``zeros``, ``ones``, ``full``, ``arange``,
``linspace`` and ``meshgrid``."""

from __future__ import annotations

import operator
from math import ceil as math_ceil
from typing import Any, Tuple

import numpy as np
from numpy.typing import DTypeLike

from .._array import Array, ArrayLike, _empty_array, _values_only
from .._engines import ops as catalog
from .._engines.build import emit
from .._meta import ArrayMeta, _as_shape, _meta_from_shape, supported_dtype
from .geometry import broadcast_to


def _dtype_from_fill(fill_value: Any) -> np.dtype:
    """The dtype of ``full(..., dtype=None)``: NumPy's, the dtype of
    ``np.asarray(fill_value)``, with float32 for float64."""
    dtype = np.asarray(fill_value).dtype
    if dtype == np.float64:
        return np.dtype(np.float32)
    try:
        return supported_dtype(dtype)
    except NotImplementedError:
        raise NotImplementedError(
            f"full with the fill value {fill_value!r} and no dtype is {dtype.name} in "
            "NumPy, which mufusion does not store; pass dtype=np.float32, or another "
            "dtype mufusion stores"
        ) from None


def _fill_samples(fill_value: Any, channels: int) -> list[float]:
    """Scalar or length-``channels`` vector as a flat f32 list."""
    arr = np.asarray(fill_value)
    if arr.ndim == 0:
        return [float(arr.item())]
    if arr.ndim != 1:
        raise ValueError("fill_value must be a scalar or a length-C vector")
    if arr.size == 1:
        return [float(arr.reshape(-1)[0])]
    if arr.size == channels:
        return [float(v) for v in arr]
    raise ValueError(
        f"fill_value length {arr.size} does not match channel count {channels}"
    )


def _emit_fill(meta: ArrayMeta, fill_value: Any) -> "Array":
    if meta.size == 0:
        _fill_samples(fill_value, meta.channels)
        return _empty_array(meta)
    return emit(
        catalog.fill, Array(_meta=meta), value=_fill_samples(fill_value, meta.channels)
    )


def zeros(shape: Any, dtype: DTypeLike = np.float32) -> "Array":
    """Lazy array filled with 0. Same arguments as ``numpy.zeros`` for image rank."""
    _values_only(shape, "mu.zeros's shape")
    return _emit_fill(_meta_from_shape(_as_shape(shape), supported_dtype(dtype)), 0)


def ones(shape: Any, dtype: DTypeLike = np.float32) -> "Array":
    """Lazy array filled with 1. Same arguments as ``numpy.ones`` for image rank."""
    _values_only(shape, "mu.ones's shape")
    return _emit_fill(_meta_from_shape(_as_shape(shape), supported_dtype(dtype)), 1)


def full(shape: Any, fill_value: Any, dtype: DTypeLike | None = None) -> "Array":
    """Lazy array filled with a constant. Same arguments as ``numpy.full`` for image rank.

    With no ``dtype``, the dtype is NumPy's, the dtype of the fill value,
    with float32 for a Python float. A Python int is int64 in NumPy, which
    mufusion does not store, so ``full(shape, 5)`` raises
    ``NotImplementedError``; ``full(shape, 5, dtype=np.float32)`` is NumPy's
    result.
    """
    _values_only(shape, "mu.full's shape")
    _values_only(fill_value, "mu.full's fill_value")
    et = supported_dtype(dtype) if dtype is not None else _dtype_from_fill(fill_value)
    return _emit_fill(_meta_from_shape(_as_shape(shape), et), fill_value)


def zeros_like(array: "Array", dtype: DTypeLike | None = None) -> "Array":
    """Lazy zeros with ``array``'s shape (and dtype unless ``dtype`` is set)."""
    et = array.dtype if dtype is None else supported_dtype(dtype)
    return zeros(array.shape, dtype=et)


def ones_like(array: "Array", dtype: DTypeLike | None = None) -> "Array":
    """Lazy ones with ``array``'s shape (and dtype unless ``dtype`` is set)."""
    et = array.dtype if dtype is None else supported_dtype(dtype)
    return ones(array.shape, dtype=et)


def _emit_ramp(
    meta: ArrayMeta,
    start: list[float],
    step: list[float],
    stop: list[float] | None,
) -> "Array":
    """A 1D ``meta`` ramps along its columns; a 2D one down its rows."""
    if meta.size == 0:
        return _empty_array(meta)
    along = "columns" if len(meta.shape) == 1 else "rows"
    attrs: dict[str, Any] = {"along": along, "start": start, "step": step}
    if stop is not None:
        attrs["stop"] = stop
    return emit(catalog.ramp, Array(_meta=meta), **attrs)


def arange(
    start: Any,
    stop: Any = None,
    step: Any = 1,
    *,
    dtype: DTypeLike | None = None,
) -> "Array":
    """Samples ``start + i * step`` for ``i`` below ``ceil((stop - start) / step)``.

    One argument is the stop, with start 0 and step 1, as in ``numpy.arange``.
    With no ``dtype``, a float argument gives float32 where NumPy gives
    float64, and integer arguments raise ``NotImplementedError``, since
    NumPy's result is int64, which mufusion does not store:
    ``arange(5, dtype=np.float32)`` is NumPy's result. The samples are
    computed in float32, so a float result can differ from NumPy's
    float64 by a few float32 rounding steps. ``uint8`` and ``uint16``
    saturate where NumPy wraps. A step of 0 raises.
    """
    for name, value in (("start", start), ("stop", stop), ("step", step)):
        _values_only(value, f"mu.arange's {name}")

    def require_number(value: Any, name: str) -> float:
        """A real Python or NumPy number, or a bool, as NumPy takes them.
        A sequence raises TypeError, as in NumPy. A complex number raises
        NotImplementedError with no dtype, since NumPy's result is complex,
        and NumPy's TypeError with one."""
        if isinstance(value, (str, bytes)):
            raise TypeError(f"arange {name} must be a number")
        arr = np.asarray(value)
        if arr.ndim != 0 or arr.dtype.kind not in "biufc":
            raise TypeError(f"arange {name} must be a number")
        if arr.dtype.kind == "c":
            if dtype is None:
                raise NotImplementedError(
                    "arange of a complex number is complex in NumPy, which mufusion "
                    "does not store"
                )
            raise TypeError(f"arange {name} must be a real number, not complex")
        return float(arr)

    if stop is None:
        stop = start
        start = 0
    start_v = require_number(start, "start")
    stop_v = require_number(stop, "stop")
    step_v = require_number(step, "step")
    if step_v == 0.0:
        raise ZeroDivisionError("arange step must not be 0")
    count = max(math_ceil((stop_v - start_v) / step_v), 0)
    if dtype is None:
        if not any(
            np.asarray(value).dtype.kind == "f" for value in (start, stop, step)
        ):
            raise NotImplementedError(
                "arange of integers with no dtype is int64 in NumPy, which mufusion "
                "does not store; pass dtype=np.float32, or another dtype mufusion "
                "stores, such as arange(5, dtype=np.float32)"
            )
        dtype = np.float32
    numpy_dtype = supported_dtype(dtype)
    if np.issubdtype(numpy_dtype, np.integer):
        # NumPy stores start and start + step as the integer dtype, then
        # steps by their difference, so the step is an integer too.
        first, second = np.array([start_v, start_v + step_v]).astype(numpy_dtype)
        start_v = float(first)
        step_v = float(second) - start_v
    meta = _meta_from_shape((count,), numpy_dtype)
    return _emit_ramp(meta, [start_v], [step_v], None)


def _linspace_components(start: Any, stop: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Broadcast ``start`` and ``stop`` to one float64 vector each.

    Two scalars come back with shape ``(1,)`` and the caller still reports
    ``(N,)``. A length-1 sequence stays length 1 so the result is ``(N, 1)``.
    """
    if isinstance(start, (bool, np.bool_)) or isinstance(stop, (bool, np.bool_)):
        raise TypeError("linspace start and stop must be numbers")
    start_arr = np.asarray(start)
    stop_arr = np.asarray(stop)
    if start_arr.dtype.kind not in "iuf" or stop_arr.dtype.kind not in "iuf":
        raise TypeError("linspace start and stop must be numbers")
    if start_arr.ndim > 1 or stop_arr.ndim > 1:
        raise ValueError("linspace start and stop must be scalars or 1D")
    try:
        start_b, stop_b = np.broadcast_arrays(start_arr, stop_arr)
    except ValueError as exc:
        raise ValueError("linspace start and stop must be the same length") from exc
    if start_b.ndim == 0:
        start_b = start_b.reshape(1)
        stop_b = stop_b.reshape(1)
    return (
        np.ascontiguousarray(start_b, dtype=np.float64),
        np.ascontiguousarray(stop_b, dtype=np.float64),
    )


def linspace(
    start: Any,
    stop: Any,
    num: Any = 50,
    *,
    endpoint: bool = True,
    dtype: DTypeLike = np.float32,
    axis: int = 0,
) -> "Array":
    """``num`` samples from ``start`` to ``stop``, like ``numpy.linspace``.

    A scalar ``start`` and ``stop`` return ``(num,)``. A length-``C`` pair
    returns ``(num, C)``: row ``y``, column ``c`` runs from ``start[c]`` to
    ``stop[c]``. ``endpoint`` true writes ``stop`` into the last sample.
    ``num`` of 1 is ``start``. ``axis`` other than 0 raises. The samples are
    computed in float32, so they can differ from NumPy by a few float32
    rounding steps.
    """
    for name, value in (("start", start), ("stop", stop), ("num", num)):
        _values_only(value, f"mu.linspace's {name}")
    if isinstance(num, bool) or isinstance(axis, bool):
        raise TypeError("linspace num and axis must be ints")
    try:
        count = operator.index(num)
        axis_i = operator.index(axis)
    except TypeError as exc:
        raise TypeError("linspace num and axis must be ints") from exc
    if count < 0:
        raise ValueError(f"Number of samples, {count}, must be non-negative.")
    if axis_i != 0:
        raise ValueError(f"linspace axis must be 0, got {axis_i}")
    if not isinstance(endpoint, (bool, np.bool_)):
        raise TypeError("linspace endpoint must be a bool")
    start_v, stop_v = _linspace_components(start, stop)
    scalar = np.ndim(start) == 0 and np.ndim(stop) == 0
    if count <= 1:
        step_v = np.zeros_like(start_v)
        stop_arg = None
    elif endpoint:
        step_v = (stop_v - start_v) / (count - 1)
        stop_arg = [float(value) for value in stop_v]
    else:
        step_v = (stop_v - start_v) / count
        stop_arg = None
    if scalar:
        meta = _meta_from_shape((count,), supported_dtype(dtype))
    else:
        meta = _meta_from_shape((count, int(start_v.shape[0])), supported_dtype(dtype))
    return _emit_ramp(
        meta,
        [float(value) for value in start_v],
        [float(value) for value in step_v],
        stop_arg,
    )


def full_like(
    array: "Array", fill_value: Any, dtype: DTypeLike | None = None
) -> "Array":
    """Lazy constant with ``array``'s shape. ``dtype`` defaults to the reference."""
    _values_only(fill_value, "mu.full_like's fill_value")
    et = array.dtype if dtype is None else supported_dtype(dtype)
    return full(array.shape, fill_value, dtype=et)


def meshgrid(
    *xi: ArrayLike, sparse: bool = False, indexing: str = "xy"
) -> Tuple["Array", "Array"]:
    """Coordinate grids from two 1D vectors, like ``numpy.meshgrid``.

    Under ``xy`` indexing, ``x`` is the column samples and ``y`` the row
    samples, and both results are ``(len(y), len(x))``. Under ``ij`` both
    are ``(len(x), len(y))``. ``sparse=True`` returns the size-1 views
    instead, which broadcast to the full grid. Exactly two 1D inputs are
    accepted: NumPy's other counts do not give two images, and a rank-2
    input is an image, not a coordinate vector.
    """
    if indexing not in ("xy", "ij"):
        raise ValueError(f"meshgrid indexing must be 'xy' or 'ij', got {indexing!r}")
    if len(xi) != 2:
        raise ValueError(f"meshgrid takes two 1D arrays, got {len(xi)}")
    # A zero-dimensional input is one coordinate, as NumPy's meshgrid
    # flattens it.
    x, y = (Array(vector) for vector in xi)
    x, y = (vector.reshape(1) if vector.ndim == 0 else vector for vector in (x, y))
    for name, vector in (("x", x), ("y", y)):
        if len(vector.shape) != 1:
            raise ValueError(f"meshgrid {name} must be 1D, got shape {vector.shape}")
    if indexing == "xy":
        first, second = x[None, :], y[:, None]
        shape = (y.shape[0], x.shape[0])
    else:
        first, second = x[:, None], y[None, :]
        shape = (x.shape[0], y.shape[0])
    if sparse:
        return first, second
    return broadcast_to(first, shape), broadcast_to(second, shape)
