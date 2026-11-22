# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 mu-files
"""Arithmetic, logical, bitwise and unary math, ``clip``, ``round``,
``hypot`` and ``power``."""

from __future__ import annotations

import operator
from typing import Any

import numpy as np
from numpy.typing import DTypeLike

from .._array import ArithmeticOperand, Array, ArrayLike
from .._engines import ops as catalog
from .._engines.build import emit
from .._engines.ops import CatalogOp
from .._operands import (
    _binary_function,
    _bitwise_unary,
    _copy_integral_unary,
    _float_unary,
    _is_bool,
    _is_integer,
    _logical_binary,
    _logical_operand,
)


def _arithmetic_function(
    scalar_op: CatalogOp,
    array_op: CatalogOp,
    x1: ArithmeticOperand,
    x2: ArithmeticOperand,
    dtype: DTypeLike | None,
) -> "Array":
    """``array_op`` of ``x1`` and ``x2``, through ``Array._scalar_op``
    with the scalar op ``scalar_op``. ``x1`` is ingested when neither
    is an Array. A constant first is the scalar op's ``reverse`` when the
    op has one; the other ops are commutative."""
    if isinstance(x1, Array):
        return x1._scalar_op(scalar_op, array_op, x2, dtype=dtype)
    if isinstance(x2, Array):
        reverse = any(item["key"] == "reverse" for item in scalar_op.attr_specs)
        return x2._scalar_op(scalar_op, array_op, x1, reverse=reverse, dtype=dtype)
    return Array(np.asarray(x1))._scalar_op(scalar_op, array_op, x2, dtype=dtype)


def add(
    x1: ArithmeticOperand, x2: ArithmeticOperand, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``add``: ``x1 + x2``, broadcast. Integer results saturate,
    where NumPy's wrap. ``dtype`` is the result dtype, as in NumPy."""
    return _arithmetic_function(catalog.add_scalar, catalog.add, x1, x2, dtype)


def subtract(
    x1: ArithmeticOperand, x2: ArithmeticOperand, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``subtract``: ``x1 - x2``, broadcast. Integer results
    saturate, where NumPy's wrap. ``dtype`` is the result dtype, as in
    NumPy."""
    return _arithmetic_function(catalog.sub_scalar, catalog.subtract, x1, x2, dtype)


def multiply(
    x1: ArithmeticOperand, x2: ArithmeticOperand, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``multiply``: ``x1 * x2``, broadcast. Integer results
    saturate, where NumPy's wrap. ``dtype`` is the result dtype, as in
    NumPy."""
    return _arithmetic_function(catalog.mul_scalar, catalog.multiply, x1, x2, dtype)


def logical_and(x1: ArrayLike, x2: ArrayLike) -> "Array":
    """NumPy's ``logical_and``. Nonzero is true, including NaN and inf.
    ``+0`` and ``-0`` are false. The result is bool."""
    return _logical_binary(catalog.logical_and, x1, x2)


def logical_or(x1: ArrayLike, x2: ArrayLike) -> "Array":
    """NumPy's ``logical_or``. Nonzero is true, including NaN and inf.
    ``+0`` and ``-0`` are false. The result is bool."""
    return _logical_binary(catalog.logical_or, x1, x2)


def logical_xor(x1: ArrayLike, x2: ArrayLike) -> "Array":
    """NumPy's ``logical_xor``. Nonzero is true, including NaN and inf.
    ``+0`` and ``-0`` are false. The result is bool."""
    return _logical_binary(catalog.logical_xor, x1, x2)


def logical_not(x: ArrayLike) -> "Array":
    """NumPy's ``logical_not``. Nonzero is false, including NaN and inf.
    ``+0`` and ``-0`` are true. The result is bool."""
    return emit(catalog.logical_not, _logical_operand(x))


def bitwise_and(
    x1: ArrayLike | int, x2: ArrayLike | int, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``bitwise_and``. The result has the promoted integer dtype.
    A bool stays bool. A bool mixed with an integer is 0 or 1 in that
    integer dtype. ``dtype`` is the result dtype, as in NumPy."""
    return _binary_function(catalog.bitwise_and, x1, x2, dtype, _BITWISE_DTYPES)


def bitwise_or(
    x1: ArrayLike | int, x2: ArrayLike | int, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``bitwise_or``. The result has the promoted integer dtype.
    A bool stays bool. A bool mixed with an integer is 0 or 1 in that
    integer dtype. ``dtype`` is the result dtype, as in NumPy."""
    return _binary_function(catalog.bitwise_or, x1, x2, dtype, _BITWISE_DTYPES)


def bitwise_xor(
    x1: ArrayLike | int, x2: ArrayLike | int, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``bitwise_xor``. The result has the promoted integer dtype.
    A bool stays bool. A bool mixed with an integer is 0 or 1 in that
    integer dtype. ``dtype`` is the result dtype, as in NumPy."""
    return _binary_function(catalog.bitwise_xor, x1, x2, dtype, _BITWISE_DTYPES)


def bitwise_not(x: ArrayLike) -> "Array":
    """NumPy's ``bitwise_not``. An integer complements every bit. A bool
    exchanges 0 and 1. ``invert`` and ``bitwise_invert`` are this function."""
    return _bitwise_unary(catalog.bitwise_not, np.bitwise_not, x)


invert = bitwise_not
bitwise_invert = bitwise_not


def left_shift(
    x1: ArrayLike | int, x2: ArrayLike | int, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``left_shift``. The result has the promoted integer dtype,
    and a bool beside an integer is 0 or 1. Bits that leave the dtype are
    discarded. A count at or past the width stores 0. ``dtype`` is the
    result dtype, as in NumPy. ``bitwise_left_shift`` is this function."""
    return _binary_function(catalog.left_shift, x1, x2, dtype, _SHIFT_DTYPES)


def right_shift(
    x1: ArrayLike | int, x2: ArrayLike | int, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``right_shift``. The result has the promoted integer dtype,
    and a bool beside an integer is 0 or 1. Bits that leave the dtype are
    discarded. A count at or past the width stores 0. ``dtype`` is the
    result dtype, as in NumPy. ``bitwise_right_shift`` is this function."""
    return _binary_function(catalog.right_shift, x1, x2, dtype, _SHIFT_DTYPES)


bitwise_left_shift = left_shift
bitwise_right_shift = right_shift


def bitwise_count(x: ArrayLike) -> "Array":
    """NumPy's ``bitwise_count``. The number of set bits in each sample,
    written as uint8."""
    return _bitwise_unary(catalog.bitwise_count, np.bitwise_count, x)


def square(x: ArrayLike) -> "Array":
    """NumPy's ``square``: ``x * x``. Integer results saturate, where
    NumPy's wrap."""
    return multiply(x, x)


def divide(
    x1: ArithmeticOperand, x2: ArithmeticOperand, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``divide``: ``x1 / x2``, broadcast. Integer inputs give
    float32. ``dtype`` is the result dtype, as in NumPy."""
    return _arithmetic_function(catalog.div_scalar, catalog.divide, x1, x2, dtype)


def floor_divide(
    x1: ArithmeticOperand, x2: ArithmeticOperand, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``floor_divide``: ``x1 // x2``, the quotient toward negative
    infinity, broadcast. The result has the inputs' dtype. An integer
    division by zero is 0. A Python float beside an integer array is
    float32, where NumPy gives float64. ``dtype`` is the result dtype, as
    in NumPy."""
    return _arithmetic_function(
        catalog.floor_div_scalar, catalog.floor_divide, x1, x2, dtype
    )


def sqrt(x: ArrayLike) -> "Array":
    """NumPy's ``sqrt``. A negative float is NaN. A bool or uint8 input
    gives float16, and a uint16 input gives float32."""
    return _float_unary(catalog.sqrt, x)


def cbrt(x: ArrayLike) -> "Array":
    """NumPy's ``cbrt``, the cube root. A negative sample keeps its sign,
    so ``cbrt(-8)`` is -2, and ``-0`` stays ``-0``. A bool or uint8 input
    gives float16, and a uint16 input gives float32."""
    return _float_unary(catalog.cbrt, x)


def sin(x: ArrayLike) -> "Array":
    """NumPy's ``sin``, with the angle in radians. A bool or uint8 input
    gives float16, and a uint16 input gives float32."""
    return _float_unary(catalog.sin, x)


def cos(x: ArrayLike) -> "Array":
    """NumPy's ``cos``, with the angle in radians. A bool or uint8 input
    gives float16, and a uint16 input gives float32."""
    return _float_unary(catalog.cos, x)


def tan(x: ArrayLike) -> "Array":
    """NumPy's ``tan``, with the angle in radians. A bool or uint8 input
    gives float16, and a uint16 input gives float32."""
    return _float_unary(catalog.tan, x)


def arcsin(x: ArrayLike) -> "Array":
    """NumPy's ``arcsin`` and ``asin``, in radians in ``[-pi/2, pi/2]``.
    A sample outside ``[-1, 1]`` is NaN. A bool or uint8 input gives
    float16, and a uint16 input gives float32."""
    return _float_unary(catalog.arcsin, x)


asin = arcsin


def arccos(x: ArrayLike) -> "Array":
    """NumPy's ``arccos`` and ``acos``, in radians in ``[0, pi]``. A
    sample outside ``[-1, 1]`` is NaN. A bool or uint8 input gives
    float16, and a uint16 input gives float32."""
    return _float_unary(catalog.arccos, x)


acos = arccos


def arctan(x: ArrayLike) -> "Array":
    """NumPy's ``arctan`` and ``atan``, in radians in ``[-pi/2, pi/2]``.
    A bool or uint8 input gives float16, and a uint16 input gives float32."""
    return _float_unary(catalog.arctan, x)


atan = arctan


def exp(x: ArrayLike) -> "Array":
    """NumPy's ``exp``. ``+inf`` gives inf, ``-inf`` gives 0, and a NaN
    stays NaN. A bool or uint8 input gives float16, and a uint16 input
    gives float32."""
    return _float_unary(catalog.exp, x)


def exp2(x: ArrayLike) -> "Array":
    """NumPy's ``exp2``. An integer sample is that power of two, until it
    overflows. A bool or uint8 input gives float16, and a uint16 input
    gives float32."""
    return _float_unary(catalog.exp2, x)


def expm1(x: ArrayLike) -> "Array":
    """NumPy's ``expm1``: ``exp(x) - 1``, accurate for a small ``x``.
    ``-inf`` gives -1. A bool or uint8 input gives float16, and a uint16
    input gives float32."""
    return _float_unary(catalog.expm1, x)


def log(x: ArrayLike) -> "Array":
    """NumPy's ``log``, the natural logarithm. A negative sample is NaN,
    and 0 gives ``-inf``. A bool or uint8 input gives float16, and a
    uint16 input gives float32."""
    return _float_unary(catalog.log, x)


def log2(x: ArrayLike) -> "Array":
    """NumPy's ``log2``. A positive power of two is that integer. A
    negative sample is NaN, and 0 gives ``-inf``. A bool or uint8 input
    gives float16, and a uint16 input gives float32."""
    return _float_unary(catalog.log2, x)


def log10(x: ArrayLike) -> "Array":
    """NumPy's ``log10``. A negative sample is NaN, and 0 gives ``-inf``.
    A bool or uint8 input gives float16, and a uint16 input gives
    float32."""
    return _float_unary(catalog.log10, x)


def log1p(x: ArrayLike) -> "Array":
    """NumPy's ``log1p``: ``log(1 + x)``, accurate for a small ``x``.
    ``-1`` gives ``-inf``, and a sample below ``-1`` is NaN. A bool or
    uint8 input gives float16, and a uint16 input gives float32."""
    return _float_unary(catalog.log1p, x)


def arctan2(
    x1: ArithmeticOperand, x2: ArithmeticOperand, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``arctan2`` and ``atan2``: the signed angle in radians, in
    ``[-pi, pi]``, from the positive x-axis to ``(x2, x1)``, broadcast.
    The result is the narrowest float that holds both inputs, as in NumPy:
    float16 for bool or uint8 and float32 for uint16. Where NumPy gives
    float64, as for a Python ``float`` beside an integer, the result is
    float32. ``dtype`` is the result dtype, as in NumPy, with a constant
    cast to it as NumPy casts it.
    """
    return _binary_function(catalog.arctan2, x1, x2, dtype, _FLOAT_DTYPES)


atan2 = arctan2


def ceil(x: ArrayLike) -> "Array":
    """NumPy's ``ceil``. Each sample rounds toward positive infinity. The
    result has ``x``'s dtype. A bool or integer array is returned unchanged."""
    return _copy_integral_unary(catalog.ceil, x)


def floor(x: ArrayLike) -> "Array":
    """NumPy's ``floor``. Each sample rounds toward negative infinity. The
    result has ``x``'s dtype. A bool or integer array is returned unchanged."""
    return _copy_integral_unary(catalog.floor, x)


def trunc(x: ArrayLike) -> "Array":
    """NumPy's ``trunc``. Each sample rounds toward zero. The result has
    ``x``'s dtype. A bool or integer array is returned unchanged, and
    ``trunc(-0)`` stays ``-0``."""
    return _copy_integral_unary(catalog.trunc, x)


def abs(x: ArrayLike) -> "Array":
    """NumPy's ``abs``. The result has ``x``'s dtype. A bool or integer
    array is returned unchanged. ``-0`` becomes ``+0``, and a NaN stays
    a NaN."""
    return _copy_integral_unary(catalog.abs, x)


absolute = abs


def negative(x: ArrayLike) -> "Array":
    """NumPy's ``negative``, the unary ``-``. The result has ``x``'s dtype.
    ``+0`` becomes ``-0`` and ``-0`` becomes ``+0``. A uint8 or uint16
    result saturates, so every sample is 0, where NumPy wraps. A bool
    raises ``TypeError``."""
    if not isinstance(x, Array):
        x = Array(np.asarray(x))
    if _is_bool(x.dtype):
        raise TypeError(
            "boolean negative, the `-` operator, is not supported, use "
            "the `~` operator or the logical_not function instead"
        )
    return emit(catalog.negative, x)


def minimum(
    x1: ArithmeticOperand, x2: ArithmeticOperand, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``minimum``, broadcast. The result has the inputs' dtype.
    A NaN on either side gives NaN. Which NaN, and which zero where both
    are zero, is not specified, as in NumPy, whose answer differs between
    dtypes and CPUs. A Python float beside an integer array is float32,
    where NumPy gives float64. A Python integer that does not fit an unsigned
    array raises ``OverflowError``. ``dtype`` is the result dtype, as in
    NumPy."""
    return _arithmetic_function(catalog.minimum_scalar, catalog.minimum, x1, x2, dtype)


def maximum(
    x1: ArithmeticOperand, x2: ArithmeticOperand, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``maximum``, broadcast. The result has the inputs' dtype.
    A NaN on either side gives NaN. Which NaN, and which zero where both
    are zero, is not specified, as in NumPy, whose answer differs between
    dtypes and CPUs. A Python float beside an integer array is float32,
    where NumPy gives float64. A Python integer that does not fit an unsigned
    array raises ``OverflowError``. ``dtype`` is the result dtype, as in
    NumPy."""
    return _arithmetic_function(catalog.maximum_scalar, catalog.maximum, x1, x2, dtype)


_MISSING = object()


def clip(
    x: ArrayLike,
    a_min: Any = _MISSING,
    a_max: Any = _MISSING,
    out: Any = None,
    *,
    min: Any = _MISSING,
    max: Any = _MISSING,
) -> "Array":
    """NumPy's ``clip``. Values below ``a_min`` become ``a_min``, and
    values above ``a_max`` become ``a_max``. ``None`` skips that edge.
    When ``a_min`` is greater than ``a_max``, the result is ``a_max``.

    A Python integer at or outside an unsigned dtype's range is no bound
    on that edge, as NumPy does. A Python float beside an integer array
    is float32, where NumPy gives float64. ``out`` is not supported;
    ``realize(out=)`` writes the result. The result is ``maximum`` then
    ``minimum``, as NumPy defines ``clip``, with their rules for NaN and
    zero: a NaN sample or bound gives NaN, and a zero sample at a zero
    bound may come out as either zero.
    """
    if out is not None:
        raise NotImplementedError(
            "clip out= is not supported; realize(out=) writes the result"
        )
    if a_min is _MISSING and a_max is _MISSING:
        a_min = None if min is _MISSING else min
        a_max = None if max is _MISSING else max
    elif a_min is _MISSING:
        raise TypeError("clip() missing 1 required positional argument: 'a_min'")
    elif a_max is _MISSING:
        raise TypeError("clip() missing 1 required positional argument: 'a_max'")
    elif min is not _MISSING or max is not _MISSING:
        raise ValueError(
            "Passing `min` or `max` keyword argument when "
            "`a_min` and `a_max` are provided is forbidden."
        )
    if not isinstance(x, Array):
        x = Array(np.asarray(x))
    if _is_integer(x.dtype):
        info = np.iinfo(x.dtype)
        if type(a_min) is int and a_min <= int(info.min):
            a_min = None
        if type(a_max) is int and a_max >= int(info.max):
            a_max = None
    if a_min is None and a_max is None:
        return x
    if a_min is not None:
        x = maximum(x, a_min)
    if a_max is not None:
        x = minimum(x, a_max)
    return x


def rint(x: ArrayLike) -> "Array":
    """NumPy's ``rint``. Each sample rounds to the nearest integer, and a
    half rounds to the even integer. A float keeps its dtype. A bool or
    uint8 input gives float16, and a uint16 input gives float32."""
    return _float_unary(catalog.rint, x)


def round(x: ArrayLike, decimals: int = 0) -> "Array":
    """NumPy's ``round``. ``decimals`` is how many digits to keep after
    the decimal point, or to the left of it when negative. A half rounds
    to the even integer. The result has ``x``'s dtype, except a bool input
    at ``decimals=0``, which gives float16. An integer array with a
    non-negative ``decimals`` is returned unchanged."""
    decimals = operator.index(decimals)
    if not isinstance(x, Array):
        x = Array(np.asarray(x))
    if _is_bool(x.dtype):
        if decimals == 0:
            return rint(x)
        np.round(np.empty(0, np.bool_), decimals=decimals)
    if x.dtype.kind != "f" and decimals >= 0:
        return x
    if decimals == 0:
        return rint(x)
    return emit(catalog.round, x, decimals=decimals)


def hypot(
    x1: ArithmeticOperand, x2: ArithmeticOperand, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``hypot``: ``sqrt(x1**2 + x2**2)`` without overflow, broadcast.
    The result is the narrowest float that holds both inputs, as in NumPy:
    float16 for uint8 and float32 for uint16. Where NumPy gives float64,
    as for a Python ``float`` beside an integer, the result is float32.
    ``dtype`` is the result dtype, as in NumPy, with a constant cast to it
    as NumPy casts it."""
    return _binary_function(catalog.hypot, x1, x2, dtype, _FLOAT_DTYPES)


def power(
    base: ArithmeticOperand,
    exponent: ArithmeticOperand,
    *,
    fast: bool = False,
    dtype: DTypeLike | None = None,
) -> "Array":
    """NumPy's ``power`` and ``pow``: ``base ** exponent``, broadcast,
    in NumPy's promotion of the two dtypes.

    ``fast`` defaults to false, the real power. ``fast=True`` is faster
    and less accurate. A float power then computes
    ``exp2(exponent * log2(base))`` in float32, and a negative base is
    NaN, including when the exponent is an integer.

    An integer power ignores ``fast`` and wraps in the dtype. Where NumPy
    gives float64, as for a Python ``float`` beside an integer, the result
    is float32, the same difference as ``uint8 * 2.0``. ``dtype`` is the
    result dtype, as in NumPy, with a constant cast to it as NumPy casts
    it.
    """
    return _binary_function(
        catalog.power, base, exponent, dtype, _POWER_DTYPES, fast=bool(fast)
    )


pow = power

_SHIFT_DTYPES = (np.dtype(np.uint8), np.dtype(np.uint16))
_BITWISE_DTYPES = (np.dtype(np.bool_), *_SHIFT_DTYPES)
_FLOAT_DTYPES = (np.dtype(np.float16), np.dtype(np.float32))
_POWER_DTYPES = (*_SHIFT_DTYPES, *_FLOAT_DTYPES)
