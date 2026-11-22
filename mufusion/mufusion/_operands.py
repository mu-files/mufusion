# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 mu-files
"""Operands of the math ops, and the dtype of their results (NumPy's rules,
NEP 50)."""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np
from numpy.typing import DTypeLike

from ._array import Array, ArrayLike, _reshape_layout
from ._engines import ops as catalog
from ._engines.build import OpNode, emit, out_dtype
from ._engines.ops import CatalogOp, Op
from ._meta import ArrayMeta, supported_dtype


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


def _scalar_values(
    meta: ArrayMeta, const: np.ndarray
) -> Optional[Tuple[list[float], bool]]:
    """``const`` as the ``value`` attr of a scalar op on an array of
    ``meta``, and whether it holds one value per frame: one value, one per
    channel, or one per frame of a 4-axis stack. ``None`` when ``const``
    would change the array's shape or varies along any other axes, so it
    needs the op between two arrays.
    """
    shape = meta.shape
    try:
        if np.broadcast_shapes(const.shape, shape) != shape:
            return None
    except ValueError:
        return None
    padded_shape = (1,) * (len(shape) - const.ndim) + const.shape
    varying = [axis for axis, size in enumerate(padded_shape) if size > 1]
    values = [float(v) for v in const.reshape(-1)]
    if not varying or varying == [meta.channel_axis]:
        return values, False
    if meta.ndim == 4 and varying == [0]:
        return values, True
    return None


def _is_integer(dtype: np.dtype) -> bool:
    return dtype.kind == "u"


def _is_bool(dtype: np.dtype) -> bool:
    return dtype.kind == "b"


def _operand_is_bool(other: Any) -> bool:
    if isinstance(other, Array):
        return _is_bool(other.dtype)
    return np.asarray(other).dtype.kind == "b"


def _logical_operand(value: Any) -> "Array":
    """``value`` as an Array. A scalar gains one axis, since an Array has
    at least one."""
    if isinstance(value, Array):
        return value
    samples = np.asarray(value)
    if samples.ndim == 0:
        samples = samples.reshape(1)
    return Array(samples)


def _operand_dtype(value: Any, other: np.dtype | None) -> np.dtype:
    """The dtype NumPy gives ``value`` beside an array of ``other``.

    A Python int beside an unsigned array takes its dtype, and raises
    ``OverflowError`` when it does not fit. A Python int or float beside
    a float array takes its dtype. Otherwise a Python int is int64 and a
    float is float64.
    """
    if isinstance(value, Array):
        return value.dtype
    if type(value) is int:
        if other is not None and other.kind == "u":
            return np.array(value, dtype=other).dtype
        if other is not None and other.kind == "f":
            return other
        return np.dtype(np.int64)
    if type(value) is float and other is not None and other.kind == "f":
        return other
    return np.asarray(value).dtype


def _binary_result_dtype(ufunc: Any, x1: Any, x2: Any) -> np.dtype:
    """The dtype ``ufunc`` gives ``x1`` and ``x2``. A Python scalar takes
    its dtype from the other operand, so it is typed after that one. An
    operand NumPy rejects raises NumPy's own ``TypeError``."""
    scalar = (int, float)
    first = None if type(x1) in scalar else _operand_dtype(x1, None)
    second = None if type(x2) in scalar else _operand_dtype(x2, None)
    if first is None:
        first = _operand_dtype(x1, second)
    if second is None:
        second = _operand_dtype(x2, first)
    with np.errstate(all="ignore"):
        return ufunc(np.empty(0, first), np.empty(0, second)).dtype


def _operand_array(value: Any, dtype: np.dtype) -> "Array":
    """``value`` as an Array of ``dtype``. A constant is cast to ``dtype``
    first, and a scalar gains one axis."""
    if type(value) in (int, float):
        value = np.array(value, dtype=dtype)
    elif not isinstance(value, Array):
        value = np.asarray(value).astype(dtype, copy=False)
    return _logical_operand(value).astype(dtype)


def _float_unary(spec: CatalogOp, x: ArrayLike) -> "Array":
    if not isinstance(x, Array):
        x = Array(np.asarray(x))
    return emit(spec, x)


def _copy_integral_unary(spec: CatalogOp, x: ArrayLike) -> "Array":
    """``spec`` of ``x``. A bool or integer array is returned unchanged."""
    if not isinstance(x, Array):
        x = Array(np.asarray(x))
    if x.dtype.kind != "f":
        return x
    return emit(spec, x)


def _bitwise_binary(spec: CatalogOp, ufunc: Any, x1: Any, x2: Any) -> "Array":
    """``spec`` of ``x1`` and ``x2`` when the result is bool, uint8, or uint16.

    A shift stores uint8 or uint16. A result NumPy types as a signed
    integer or a float is ``NotImplementedError``. A float operand raises
    ``TypeError``, NumPy's own. The result dtype is known before either
    operand is stored, so an int64 operand is refused rather than ingested.
    """
    result = _binary_result_dtype(ufunc, x1, x2)
    shift = ufunc in (np.left_shift, np.right_shift)
    if shift:
        stored = result in (np.dtype(np.uint8), np.dtype(np.uint16))
        limit = "a shift stores uint8 or uint16"
    else:
        stored = result in (
            np.dtype(np.bool_),
            np.dtype(np.uint8),
            np.dtype(np.uint16),
        )
        limit = "mufusion stores bool, uint8, and uint16"
    if not stored:
        raise NotImplementedError(
            f"{spec.meta.name} result dtype {result.name} is not supported; {limit}"
        )
    first, second = _broadcast_pair(
        spec.meta.name, _operand_array(x1, result), _operand_array(x2, result)
    )
    return emit(spec, first, second)


def _bitwise_unary(spec: CatalogOp, ufunc: Any, x: Any) -> "Array":
    """``spec`` of ``x`` when ``x`` is bool, uint8, or uint16.

    A float raises ``TypeError``, NumPy's own. ``bitwise_count`` writes uint8.
    """
    dtype = _operand_dtype(x, None)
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
    answer. A constant is made bool by NumPy.
    """
    first, second = (
        x if isinstance(x, Array) else _logical_operand(np.logical_or(x, False))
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
    except ValueError:
        raise NotImplementedError(
            f"{name} with dtype={result.name} is not supported; mufusion stores "
            "uint8, uint16, float16 and float32"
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
            f"{name} of two scalars is a zero-dimensional array, which mu.Array "
            f"does not hold; call np.{name}"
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
    bool, and ``NotImplementedError`` for a result mu does not store,
    such as ``floor_divide``'s int8.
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
        if _is_bool(result):
            logical = {
                Op.add: catalog.logical_or,
                Op.maximum: catalog.logical_or,
                Op.multiply: catalog.logical_and,
                Op.minimum: catalog.logical_and,
            }
            return emit(logical[spec.meta.op], first, second)
        if result.kind != "f":
            raise NotImplementedError(
                f"{name} of two bools is {result.name} in NumPy, which mufusion "
                "does not store"
            )
    return emit(spec, first, second, **attrs)
