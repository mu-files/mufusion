# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 mu-files
"""Operands of the math ops, and the dtype of their results (NumPy's rules,
NEP 50)."""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np
from numpy.typing import DTypeLike

from ._array import (
    Array,
    ArrayLike,
    _constant_operands,
    _empty_array,
    _numpy_shape,
    _reshape_layout,
    _stand_in,
)
from ._engines import ops as catalog
from ._engines.build import OpNode, emit, out_dtype
from ._engines.ops import CatalogOp, Op
from ._locks import lock_buffer
from ._meta import SUPPORTED_DTYPES, ArrayMeta, supported_dtype


def _engine_readable(meta: ArrayMeta) -> bool:
    """True when the engine reads an array of ``meta`` from its shape.

    The same rule as the node builder. A rank below 3 has no channel
    axis. A 3-axis array is channels-last or channels-first. A 4-axis stack
    is ``(N, H, W, C)``.
    """
    ndim = len(meta.shape)
    if ndim < 3:
        return True
    axis = meta.channel_axis
    if ndim == 3:
        return axis != 1
    return axis == 3


def _same_shape_binary(
    spec: CatalogOp, left: "Array", right: "Array"
) -> Optional["Array"]:
    """``spec`` when ``left`` and ``right`` share a shape, a dtype, and a
    layout the engine reads, and the op writes ``left``'s meta.

    ``None`` otherwise, so the caller keeps the general path: a broadcast,
    a dtype promotion, a bool, an empty array, or a layout the engine does
    not read.
    """
    if not spec.writes_input_meta():
        return None
    meta = left._meta
    other = right._meta
    if (
        meta.shape != other.shape
        or meta.dtype is not other.dtype
        or meta.dtype.kind == "b"
        or (meta.channel_axis == 0) != (other.channel_axis == 0)
        or 0 in meta.shape
        or not _engine_readable(meta)
        or not _engine_readable(other)
    ):
        return None
    return Array(
        _meta=meta,
        _node=OpNode(spec.meta.op, (left, right), None, meta),
    )


def _is_integer(dtype: np.dtype) -> bool:
    return dtype.kind == "u"


def _is_bool(dtype: np.dtype) -> bool:
    return dtype.kind == "b"


def _operand_is_bool(other: Any) -> bool:
    if isinstance(other, Array):
        return _is_bool(other.dtype)
    return np.asarray(other).dtype.kind == "b"


def _logical_operand(value: Any) -> "Array":
    """``value`` as an Array. A scalar is a zero-dimensional one."""
    if isinstance(value, Array):
        return value
    return Array(np.asarray(value))


# The most bytes a constant ndarray holds, at the dtype a node reads it, for
# the node to read a copy of it. A 4x4 float32 matrix is 64 bytes.
_COPIED_CONSTANT_BYTES = 64


def _constant_array(
    constant: Any, values: np.ndarray, channel_axis: Optional[int] = -1
) -> "Array":
    """The source Array a node reads in place of the caller's ``constant``,
    which is not an Array. ``values`` is the constant as the node reads it:
    the caller's ndarray itself, or a new array made from it, such as a
    cast.

    Where ``values`` holds at most 64 bytes, the node reads a copy and the
    caller's ndarray stays writable: as in NumPy, writing it after the call
    does not change the result. A larger ndarray is read-only while the
    Array lives, as ``mu.Array`` makes the ndarray it is given, whether the
    node reads it or a new array made from it: writing it after building
    the node never changes the result, so the write raises.
    """
    if not isinstance(constant, np.ndarray):
        return Array(values, channel_axis=channel_axis)
    if values.nbytes <= _COPIED_CONSTANT_BYTES:
        if np.may_share_memory(values, constant):
            values = values.copy()
        return Array(values, channel_axis=channel_axis)
    array = Array(values, channel_axis=channel_axis)
    # Where values is the caller's ndarray, the Array has locked it. A cast,
    # a reshape or another view of it has a .base that skips the caller's
    # ndarray, so it is locked here.
    if values is not constant:
        lock = lock_buffer(constant)
        if lock is not None:
            array._locks = (*array._locks, lock)
    return array


def _operand_dtype(value: Any) -> np.dtype:
    """The dtype NumPy gives ``value`` alone: an Array's own, int64 for a
    Python int and float64 for a Python float."""
    if isinstance(value, Array):
        return value.dtype
    return np.asarray(value).dtype


def _operand_array(value: Any, dtype: np.dtype) -> "Array":
    """``value``, a constant, as an Array of ``dtype``, through
    ``_constant_array``. A scalar is a zero-dimensional Array."""
    if type(value) in (int, float):
        return Array(np.array(value, dtype=dtype))
    return _constant_array(value, np.asarray(value).astype(dtype, copy=False))


def _float_unary(spec: CatalogOp, x: ArrayLike) -> "Array":
    if not isinstance(x, Array):
        x = Array(x)
    return emit(spec, x)


def _copy_integral_unary(spec: CatalogOp, x: ArrayLike) -> "Array":
    """``spec`` of ``x``. A bool or integer array is returned unchanged."""
    if not isinstance(x, Array):
        x = Array(x)
    if x.dtype.kind != "f":
        return x
    return emit(spec, x)


def _bitwise_unary(spec: CatalogOp, ufunc: Any, x: Any) -> "Array":
    """``spec`` of ``x`` when ``x`` is bool, uint8, or uint16.

    A float raises ``TypeError``, NumPy's own. ``bitwise_count`` writes uint8.
    """
    _constant_operands(spec.meta.name, x)
    dtype = _operand_dtype(x)
    ufunc(np.empty(0, dtype))
    if dtype not in (
        np.dtype(np.bool_),
        np.dtype(np.uint8),
        np.dtype(np.uint16),
    ):
        raise NotImplementedError(
            f"{spec.meta.name} of {dtype.name} is not supported; "
            "mufusion stores bool, uint8, and uint16"
        )
    return emit(spec, _logical_operand(x))


def _logical_binary(spec: CatalogOp, x1: Any, x2: Any) -> "Array":
    """``spec`` of ``x1`` and ``x2``. The result is bool.

    An Array is read at its own dtype, where a nonzero test gives NumPy's
    answer. A constant is made bool by NumPy, through ``_constant_array``.
    """
    _constant_operands(spec.meta.name, x1, x2)
    first, second = (
        x if isinstance(x, Array) else _constant_array(x, np.logical_or(x, False))
        for x in (x1, x2)
    )
    first, second = _broadcast_pair(spec.meta.name, first, second)
    return emit(spec, first, second)


def _broadcast_pair(
    name: str, first: "Array", second: "Array"
) -> tuple["Array", "Array"]:
    """``first`` and ``second`` at NumPy's broadcast shape.

    A missing leading axis becomes size 1. Both must be CHW, or both packed.
    """
    if first.shape != second.shape:
        shape = np.broadcast_shapes(first.shape, second.shape)
        channel_axis = None
        if len(shape) == 3:
            channel_axis = next(
                operand.meta.channel_axis
                for operand in (first, second)
                if operand.meta.ndim == 3
            )
        operands = []
        for operand in (first, second):
            padded = (1,) * (len(shape) - operand.meta.ndim) + operand.shape
            operands.append(_reshape_layout(operand, padded, channel_axis))
        first, second = operands
    if (first.meta.channel_axis == 0) != (second.meta.channel_axis == 0):
        raise NotImplementedError(
            f"{name} of shape {first.shape} with channel_axis {first.meta.channel_axis} "
            f"and shape {second.shape} with channel_axis {second.meta.channel_axis} "
            "is not supported yet; give both arrays the same channel_axis"
        )
    return first, second


# Each comparison with its two arguments exchanged: ``a < b`` is ``b > a``.
_SWAPPED_COMPARISONS = {
    Op.equal: catalog.equal,
    Op.not_equal: catalog.not_equal,
    Op.less: catalog.greater,
    Op.less_equal: catalog.greater_equal,
    Op.greater: catalog.less,
    Op.greater_equal: catalog.less_equal,
}


def _filled(meta: ArrayMeta, answer: bool) -> "Array":
    """A bool array of ``meta``'s shape and layout that holds ``answer``."""
    meta = meta.copy(dtype=np.dtype(np.bool_))
    if meta.size == 0:
        return _empty_array(meta)
    return emit(catalog.fill, Array(_meta=meta), value=[float(answer)])


def _comparison_bounds(
    op: Op, dtype: np.dtype, values: np.ndarray
) -> np.ndarray | bool:
    """Constants that the comparison ``op`` of each sample of ``dtype``
    against them answers as against ``values``, float64 numbers NumPy
    compares at a dtype mu does not store, such as an integer array
    against a Python float, which NumPy compares in float64.

    For a float ``dtype``, each value becomes the nearest value of
    ``dtype`` on its side: ``x < 0.1`` is ``x`` less than the smallest
    float32 at or above 0.1, and a value ``dtype`` does not hold is NaN for
    ``equal`` and ``not_equal``, which no sample equals. For bool, uint8
    or uint16 it becomes the integer it means, held in the dtype's range:
    ``x < 2.5`` is ``x < 3``. Where no integer of the range answers as the
    value does, as for ``x < 300`` of uint8 or a NaN, a single value gives
    the answer itself, the same for every sample, and an array of values
    becomes float32 values between the same integers, which float32 holds
    exactly: ``x == 2.5`` is ``x == 2.5`` in float32, false everywhere.
    """
    is_less, is_greater = (
        op in (Op.less, Op.greater_equal),
        op in (Op.less_equal, Op.greater),
    )
    if dtype.kind == "f":
        with np.errstate(all="ignore"):
            nearest = values.astype(dtype)
            wide = nearest.astype(np.float64)
            above = np.nextafter(nearest, np.array(np.inf, dtype))
            below = np.nextafter(nearest, np.array(-np.inf, dtype))
        if is_less:
            return np.where(wide < values, above, nearest)
        if is_greater:
            return np.where(wide > values, below, nearest)
        return np.where(wide == values, nearest, np.array(np.nan, dtype))
    low, high = (0, 1) if dtype.kind == "b" else (0, np.iinfo(dtype).max)
    with np.errstate(invalid="ignore"):
        up, down = np.ceil(values), np.floor(values)
    nan = np.isnan(values)
    if is_less:
        # x < v is x < ceil(v) and x >= v is x >= ceil(v); past the top,
        # every x is less.
        outside, past = up > high, op is Op.less
        bounds = np.maximum(up, low)
    elif is_greater:
        # x <= v is x <= floor(v) and x > v is x > floor(v); below the
        # bottom, every x is greater.
        outside, past = down < low, op is Op.greater
        bounds = np.minimum(down, high)
    else:
        outside, past = (
            (values != down) | (values < low) | (values > high),
            op is Op.not_equal,
        )
        bounds = values
    if not (outside | nan).any():
        return bounds.astype(dtype)
    if values.ndim == 0:
        return bool(past) if outside else op is Op.not_equal
    with np.errstate(invalid="ignore"):
        between = np.where(values == down, values, down + 0.5)
    return np.where(
        values > high, high + 0.5, np.where(values < low, low - 0.5, between)
    ).astype(np.float32)


def _compare(
    spec: CatalogOp, operation: Any, array: "Array", other: Any, reverse: bool = False
) -> "Array":
    """The comparison ``spec`` of ``array`` and ``other``, NumPy's
    ``operation(array, other)``, an operator such as ``operator.lt`` or
    NumPy's function of the same name; with ``reverse``, NumPy's
    ``operation(other, array)``, and ``spec`` is the comparison with its
    arguments exchanged.

    NumPy runs ``operation`` on one-sample stand-ins first, so that it
    raises its own error for a pair it refuses, such as ``<`` of a number
    and a string. A constant is compared as NumPy compares it, at NumPy's
    dtype, with a Python number weak (NEP 50): it is made at the dtype
    NumPy compares in where mufusion stores that dtype, and otherwise the
    bounds of ``_comparison_bounds`` stand in for it. Where every sample
    gets one answer, such as ``==`` of a number and ``None`` or of uint8
    and 300, the result is a fill of it. A complex constant, and an array
    of strings or objects, raise ``NotImplementedError``. The node reads
    the constant, or its bounds, through ``_constant_array``.
    """
    _constant_operands(spec.meta.name, other)
    name = spec.meta.name
    with np.errstate(all="ignore"):
        pair = (np.zeros((), array.dtype), _stand_in(other))
        answer = operation(*(pair[::-1] if reverse else pair))
    _numpy_shape(array, other)
    if isinstance(other, Array):
        return emit(spec, *_broadcast_pair(name, array, other))
    weak = type(other) in (bool, int, float)
    const = None if weak else np.asarray(other)
    if const is not None and const.dtype.kind not in "biuf":
        if other is None or isinstance(other, (str, bytes)):
            return _filled(array.meta, bool(answer))
        # NumPy compares an array of objects sample by sample, and raises
        # for a sample it cannot compare, such as None in ``<``; the
        # stand-in holds no sample of it.
        with np.errstate(all="ignore"):
            pair = (np.zeros((), array.dtype), const)
            operation(*(pair[::-1] if reverse else pair))
        raise NotImplementedError(
            f"{name} of a mu.Array and a {const.dtype.name} constant is not "
            "implemented; mufusion compares numbers"
        )
    dtype = array.dtype
    if weak:
        compared = np.result_type(np.zeros((), dtype), other)
    else:
        compared = np.result_type(dtype, const.dtype)
    if compared in SUPPORTED_DTYPES and not (type(other) is int and dtype.kind != "f"):
        if weak:
            const = np.array(other, dtype=compared)
        elif const.dtype not in SUPPORTED_DTYPES:
            const = const.astype(compared)
        return emit(spec, *_broadcast_pair(name, array, _constant_array(other, const)))
    if type(other) is int:
        # Past the dtype's range by one, every comparison answers as it
        # would at any value further out.
        const = np.array(min(max(other, -1), 1 << 17))
    elif weak:
        const = np.array(other)
    values = const.astype(np.float64)
    bounds = _comparison_bounds(spec.meta.op, dtype, values)
    if isinstance(bounds, bool):
        return _filled(array.meta, bounds)
    return emit(spec, *_broadcast_pair(name, array, _constant_array(other, bounds)))


def _comparison(spec: CatalogOp, ufunc: np.ufunc, x1: Any, x2: Any) -> "Array":
    """NumPy's comparison ``ufunc`` of ``x1`` and ``x2``, as the op
    ``spec``. An Array second is compared first, with the comparison of
    its arguments exchanged. Two scalars that are not Arrays are
    ``NotImplementedError``, since neither is an array for mu to compute
    on; otherwise the one of more axes is ingested."""
    _constant_operands(spec.meta.name, x1, x2)
    if isinstance(x1, Array):
        return _compare(spec, ufunc, x1, x2)
    swapped = _SWAPPED_COMPARISONS[spec.meta.op]
    if isinstance(x2, Array):
        return _compare(swapped, ufunc, x2, x1, reverse=True)
    with np.errstate(all="ignore"):
        ufunc(_stand_in(x1), _stand_in(x2))
    if np.ndim(x1) == np.ndim(x2) == 0:
        raise NotImplementedError(
            f"{spec.meta.name} of two scalars has no array to compute on; call "
            f"np.{spec.meta.name}, or make one operand a zero-dimensional "
            "mu.Array, such as mu.Array(np.float32(2.5))"
        )
    if np.ndim(x1) >= np.ndim(x2):
        return _compare(spec, ufunc, Array(x1), x2)
    return _compare(swapped, ufunc, Array(x2), x1, reverse=True)


def _numpy_result_dtype(name: str, x1: Any, x2: Any, **kwargs: Any) -> np.dtype:
    """The dtype NumPy's function ``name`` gives ``x1`` and ``x2``.

    NumPy runs on zero-dimensional stand-ins of each operand's dtype, and
    on a Python number or NumPy scalar as it is, so NumPy types it and
    raises its own errors, such as ``OverflowError`` for a Python int an
    integer result does not hold. ``kwargs`` go to the function.
    """
    stand_ins = []
    for x in (x1, x2):
        if isinstance(x, Array):
            stand_ins.append(np.zeros((), x.dtype))
        else:
            const = np.asarray(x)
            stand_ins.append(np.zeros((), const.dtype) if const.ndim else x)
    with np.errstate(all="ignore"):
        return getattr(np, name)(*stand_ins, **kwargs).dtype


def _requested_dtype(spec: CatalogOp, x1: Any, x2: Any, dtype: DTypeLike) -> np.dtype:
    """The dtype NumPy's function of ``spec``'s name writes for ``x1`` and
    ``x2`` with ``dtype=dtype``, with float32 for float64.

    NumPy's ufunc runs on zero-dimensional stand-ins, so NumPy raises its
    own errors, such as for an operand it may not cast to ``dtype``. A
    result mu does not store, or an Array whose values the result does
    not all hold, is ``NotImplementedError``: the engine casts an array
    only to a dtype that holds it.
    """
    name = spec.meta.name
    result = _numpy_result_dtype(name, x1, x2, dtype=dtype)
    if result == np.float64:
        result = np.dtype(np.float32)
    try:
        result = supported_dtype(result)
    except NotImplementedError:
        raise NotImplementedError(
            f"{name} with dtype={result.name} is not supported; mufusion stores "
            "bool, uint8, uint16, float16 and float32"
        ) from None
    for x in (x1, x2):
        if not isinstance(x, Array):
            continue
        if not np.can_cast(x.dtype, result, "safe"):
            raise NotImplementedError(
                f"{name} of a {x.dtype.name} array with dtype={result.name} is "
                f"not supported, since {result.name} does not hold every "
                f"{x.dtype.name} value; cast the array first with astype"
            )
    return result


def _binary_function(
    spec: CatalogOp,
    x1: Any,
    x2: Any,
    dtype: DTypeLike | None,
    stored: Tuple[np.dtype, ...],
    **attrs: Any,
) -> "Array":
    """NumPy's function of ``spec``'s name of ``x1`` and ``x2``, as the
    op ``spec`` between two arrays, for an op with no scalar form.

    The result dtype is NumPy's, with float32 where NumPy's is float64,
    or ``dtype``, NumPy's ``dtype=``. A constant becomes an Array of the
    result dtype, as NumPy casts it; an Array is read at its own dtype.
    A result dtype outside ``stored``, the dtypes the op writes, is
    ``NotImplementedError``, and so are two scalars, whose result NumPy
    gives as a zero-dimensional array. ``attrs`` are the op's other
    attrs, such as ``power``'s ``fast``.
    """
    name = spec.meta.name
    _constant_operands(name, x1, x2)
    requested = None
    if dtype is not None:
        result = requested = _requested_dtype(spec, x1, x2, dtype)
    else:
        result = _numpy_result_dtype(name, x1, x2)
        if result == np.float64:
            result = np.dtype(np.float32)
    if result not in stored:
        raise NotImplementedError(
            f"{name} result dtype {result.name} is not supported; mufusion stores "
            + ", ".join(stored_dtype.name for stored_dtype in stored)
        )
    if (
        not any(isinstance(x, Array) for x in (x1, x2))
        and np.ndim(x1) == np.ndim(x2) == 0
    ):
        raise NotImplementedError(
            f"{name} of two scalars has no array to compute on; call np.{name}, "
            "or make one operand a zero-dimensional mu.Array, such as "
            "mu.Array(np.float32(2.5))"
        )
    x1, x2 = (
        x if isinstance(x, Array) else _operand_array(x, result) for x in (x1, x2)
    )
    return _elementwise(spec, x1, x2, requested, **attrs)


def _elementwise(
    spec: CatalogOp,
    first: "Array",
    second: "Array",
    dtype: Optional[np.dtype] = None,
    **attrs: Any,
) -> "Array":
    """The op ``spec`` between two arrays, with NumPy's broadcasting and
    dtype promotion. Integer or bool division gives float32. ``dtype``,
    from ``_requested_dtype``, is the result dtype in place of the
    promoted one. ``attrs`` are the op's other attrs, such as ``power``'s
    ``fast``.

    Without ``dtype``, two bools give what NumPy gives: its own
    ``TypeError`` for ``subtract``, the logical op where NumPy writes
    bool for an arithmetic op, the op itself for a bitwise op, and
    ``NotImplementedError`` for a result mu does not store, such as
    ``floor_divide``'s int8.
    """
    name = spec.meta.name
    first, second = _broadcast_pair(name, first, second)
    if dtype is not None:
        if dtype != out_dtype(spec, first, None, second):
            attrs["dtype"] = dtype.name
        return emit(spec, first, second, **attrs)
    if _is_bool(first.dtype) and _is_bool(second.dtype):
        stand_in = np.zeros((), np.bool_)
        with np.errstate(all="ignore"):
            result = getattr(np, name)(stand_in, stand_in).dtype
        logical = {
            Op.add: catalog.logical_or,
            Op.maximum: catalog.logical_or,
            Op.multiply: catalog.logical_and,
            Op.minimum: catalog.logical_and,
        }
        if _is_bool(result) and spec.meta.op in logical:
            return emit(logical[spec.meta.op], first, second)
        if not _is_bool(result) and result.kind != "f":
            raise NotImplementedError(
                f"{name} of two bools is {result.name} in NumPy, which mufusion "
                "does not store"
            )
    return emit(spec, first, second, **attrs)
