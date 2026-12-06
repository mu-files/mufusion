# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 mu-files
"""Arithmetic, logical, bitwise and unary math, ``clip``, ``round``,
``hypot`` and ``power``."""

from __future__ import annotations

import operator
from typing import Any

import numpy as np
from numpy.typing import DTypeLike

from .._array import (
    ArithmeticOperand,
    Array,
    ArrayLike,
    _constant_operands,
    _values_only,
)
from .._engines import ops as catalog
from .._engines.build import emit
from .._engines.ops import CatalogOp
from .._operands import (
    _binary_function,
    _bitwise_unary,
    _comparison,
    _copy_integral_unary,
    _float_unary,
    _is_bool,
    _is_integer,
    _logical_binary,
    _logical_operand,
    _numpy_result_dtype,
)
from ._catalog_doc import with_catalog_definition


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
    op has one; the other ops are commutative. Two scalars raise
    ``NotImplementedError``, after NumPy's own error where it raises one,
    since neither is an array for mu to compute on."""
    name = array_op.meta.name
    _constant_operands(name, x1, x2)
    if isinstance(x1, Array):
        return x1._scalar_op(scalar_op, array_op, x2, dtype=dtype)
    if isinstance(x2, Array):
        reverse = any(item["key"] == "reverse" for item in scalar_op.attr_specs)
        return x2._scalar_op(scalar_op, array_op, x1, reverse=reverse, dtype=dtype)
    if np.ndim(x1) == np.ndim(x2) == 0:
        _numpy_result_dtype(name, x1, x2)
        raise NotImplementedError(
            f"{name} of two scalars has no array to compute on; call np.{name}, "
            "or make one operand a zero-dimensional mu.Array, such as "
            "mu.Array(np.float32(2.5))"
        )
    return Array(x1)._scalar_op(scalar_op, array_op, x2, dtype=dtype)


@with_catalog_definition(catalog.add)
def add(
    x1: ArithmeticOperand, x2: ArithmeticOperand, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``add``: ``x1 + x2``. ``dtype`` is NumPy's.

    A constant operand, such as a Python number, runs the catalog op
    ``add_scalar``, with the same rules. A Python ``float`` beside an
    integer array gives float32, where NumPy gives float64.
    """
    return _arithmetic_function(catalog.add_scalar, catalog.add, x1, x2, dtype)


@with_catalog_definition(catalog.subtract)
def subtract(
    x1: ArithmeticOperand, x2: ArithmeticOperand, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``subtract``: ``x1 - x2``. ``dtype`` is NumPy's.

    A constant operand runs the catalog op ``sub_scalar``, with the same
    rules, which ``add``'s definition gives. A Python ``float`` beside an
    integer array gives float32, where NumPy gives float64.
    """
    return _arithmetic_function(catalog.sub_scalar, catalog.subtract, x1, x2, dtype)


@with_catalog_definition(catalog.multiply)
def multiply(
    x1: ArithmeticOperand, x2: ArithmeticOperand, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``multiply``: ``x1 * x2``. ``dtype`` is NumPy's.

    A constant operand runs the catalog op ``mul_scalar``, with the same
    rules, which ``add``'s definition gives. A Python ``float`` beside an
    integer array gives float32, where NumPy gives float64.
    """
    return _arithmetic_function(catalog.mul_scalar, catalog.multiply, x1, x2, dtype)


@with_catalog_definition(catalog.logical_and)
def logical_and(x1: ArrayLike, x2: ArrayLike) -> "Array":
    """NumPy's ``logical_and``."""
    return _logical_binary(catalog.logical_and, x1, x2)


@with_catalog_definition(catalog.logical_or)
def logical_or(x1: ArrayLike, x2: ArrayLike) -> "Array":
    """NumPy's ``logical_or``. The rules are in ``logical_and``'s
    definition."""
    return _logical_binary(catalog.logical_or, x1, x2)


@with_catalog_definition(catalog.logical_xor)
def logical_xor(x1: ArrayLike, x2: ArrayLike) -> "Array":
    """NumPy's ``logical_xor``. The rules are in ``logical_and``'s
    definition."""
    return _logical_binary(catalog.logical_xor, x1, x2)


@with_catalog_definition(catalog.logical_not)
def logical_not(x: ArrayLike) -> "Array":
    """NumPy's ``logical_not``."""
    _constant_operands("logical_not", x)
    return emit(catalog.logical_not, _logical_operand(x))


@with_catalog_definition(catalog.equal)
def equal(x1: Any, x2: Any) -> "Array":
    """NumPy's ``equal``. A complex constant, and a constant array of
    strings or objects, raise ``NotImplementedError``."""
    return _comparison(catalog.equal, np.equal, x1, x2)


@with_catalog_definition(catalog.not_equal)
def not_equal(x1: Any, x2: Any) -> "Array":
    """NumPy's ``not_equal``. The rules are in ``equal``'s definition."""
    return _comparison(catalog.not_equal, np.not_equal, x1, x2)


@with_catalog_definition(catalog.less)
def less(x1: Any, x2: Any) -> "Array":
    """NumPy's ``less``. The rules are in ``equal``'s definition."""
    return _comparison(catalog.less, np.less, x1, x2)


@with_catalog_definition(catalog.less_equal)
def less_equal(x1: Any, x2: Any) -> "Array":
    """NumPy's ``less_equal``. The rules are in ``equal``'s definition."""
    return _comparison(catalog.less_equal, np.less_equal, x1, x2)


@with_catalog_definition(catalog.greater)
def greater(x1: Any, x2: Any) -> "Array":
    """NumPy's ``greater``. The rules are in ``equal``'s definition."""
    return _comparison(catalog.greater, np.greater, x1, x2)


@with_catalog_definition(catalog.greater_equal)
def greater_equal(x1: Any, x2: Any) -> "Array":
    """NumPy's ``greater_equal``. The rules are in ``equal``'s definition."""
    return _comparison(catalog.greater_equal, np.greater_equal, x1, x2)


@with_catalog_definition(catalog.bitwise_and)
def bitwise_and(
    x1: ArrayLike | int, x2: ArrayLike | int, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``bitwise_and``, of bool, uint8 and uint16. ``dtype`` is
    NumPy's."""
    return _binary_function(catalog.bitwise_and, x1, x2, dtype, _BITWISE_DTYPES)


@with_catalog_definition(catalog.bitwise_or)
def bitwise_or(
    x1: ArrayLike | int, x2: ArrayLike | int, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``bitwise_or``, of bool, uint8 and uint16. ``dtype`` is
    NumPy's. The rules are in ``bitwise_and``'s definition."""
    return _binary_function(catalog.bitwise_or, x1, x2, dtype, _BITWISE_DTYPES)


@with_catalog_definition(catalog.bitwise_xor)
def bitwise_xor(
    x1: ArrayLike | int, x2: ArrayLike | int, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``bitwise_xor``, of bool, uint8 and uint16. ``dtype`` is
    NumPy's. The rules are in ``bitwise_and``'s definition."""
    return _binary_function(catalog.bitwise_xor, x1, x2, dtype, _BITWISE_DTYPES)


@with_catalog_definition(catalog.bitwise_not)
def bitwise_not(x: ArrayLike) -> "Array":
    """NumPy's ``bitwise_not``, of bool, uint8 and uint16; a float raises
    NumPy's ``TypeError``. ``invert`` and ``bitwise_invert`` are this
    function."""
    return _bitwise_unary(catalog.bitwise_not, np.bitwise_not, x)


invert = bitwise_not
bitwise_invert = bitwise_not


@with_catalog_definition(catalog.left_shift)
def left_shift(
    x1: ArrayLike | int, x2: ArrayLike | int, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``left_shift``. ``dtype`` is NumPy's. ``bitwise_left_shift``
    is this function."""
    return _binary_function(catalog.left_shift, x1, x2, dtype, _SHIFT_DTYPES)


@with_catalog_definition(catalog.right_shift)
def right_shift(
    x1: ArrayLike | int, x2: ArrayLike | int, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``right_shift``. ``dtype`` is NumPy's.
    ``bitwise_right_shift`` is this function. The rules are in
    ``left_shift``'s definition."""
    return _binary_function(catalog.right_shift, x1, x2, dtype, _SHIFT_DTYPES)


bitwise_left_shift = left_shift
bitwise_right_shift = right_shift


@with_catalog_definition(catalog.bitwise_count)
def bitwise_count(x: ArrayLike) -> "Array":
    """NumPy's ``bitwise_count``, of bool, uint8 and uint16; a float
    raises NumPy's ``TypeError``."""
    return _bitwise_unary(catalog.bitwise_count, np.bitwise_count, x)


def square(x: ArrayLike) -> "Array":
    """NumPy's ``square``: ``x * x``. Integer results saturate, where
    NumPy's wrap."""
    return multiply(x, x)


@with_catalog_definition(catalog.divide)
def divide(
    x1: ArithmeticOperand, x2: ArithmeticOperand, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``divide``: ``x1 / x2``. ``dtype`` is NumPy's.

    A constant operand runs the catalog op ``div_scalar``, with the same
    rules, which ``add``'s definition gives. Integer inputs give float32,
    where NumPy gives float64.
    """
    return _arithmetic_function(catalog.div_scalar, catalog.divide, x1, x2, dtype)


@with_catalog_definition(catalog.floor_divide)
def floor_divide(
    x1: ArithmeticOperand, x2: ArithmeticOperand, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``floor_divide``: ``x1 // x2``. ``dtype`` is NumPy's.

    A constant operand runs the catalog op ``floor_div_scalar``, with the
    same rules. A Python ``float`` beside an integer array gives float32,
    where NumPy gives float64.
    """
    return _arithmetic_function(
        catalog.floor_div_scalar, catalog.floor_divide, x1, x2, dtype
    )


@with_catalog_definition(catalog.remainder)
def remainder(
    x1: ArithmeticOperand, x2: ArithmeticOperand, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``remainder``: ``x1 % x2``. ``mod`` is this function.
    ``dtype`` is NumPy's, with a constant cast to it as NumPy casts it.

    A constant operand runs the catalog op ``remainder_scalar``, with the
    same rules. Where NumPy gives float64, as for a Python ``float``
    beside an integer, the result is float32. A result NumPy gives in
    another dtype than uint8, uint16, float16 or float32, such as int8 for
    two bools, raises ``NotImplementedError``.
    """
    return _arithmetic_function(
        catalog.remainder_scalar, catalog.remainder, x1, x2, dtype
    )


mod = remainder


@with_catalog_definition(catalog.fmod)
def fmod(
    x1: ArithmeticOperand, x2: ArithmeticOperand, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``fmod``. ``dtype`` is NumPy's, with a constant cast to it
    as NumPy casts it.

    A constant operand runs the catalog op ``fmod_scalar``, with the same
    rules. Where NumPy gives float64, as for a Python ``float`` beside an
    integer, the result is float32. A result NumPy gives in another dtype
    than uint8, uint16, float16 or float32 raises ``NotImplementedError``.
    """
    return _arithmetic_function(catalog.fmod_scalar, catalog.fmod, x1, x2, dtype)


def divmod(
    x1: ArithmeticOperand, x2: ArithmeticOperand, *, dtype: DTypeLike | None = None
) -> tuple["Array", "Array"]:
    """NumPy's ``divmod``: the pair ``(floor_divide(x1, x2), remainder(x1,
    x2))``, each with its own rules. ``dtype`` is NumPy's, the dtype of
    both."""
    return (
        floor_divide(x1, x2, dtype=dtype),
        remainder(x1, x2, dtype=dtype),
    )


@with_catalog_definition(catalog.sqrt)
def sqrt(x: ArrayLike) -> "Array":
    """NumPy's ``sqrt``."""
    return _float_unary(catalog.sqrt, x)


@with_catalog_definition(catalog.cbrt)
def cbrt(x: ArrayLike) -> "Array":
    """NumPy's ``cbrt``."""
    return _float_unary(catalog.cbrt, x)


@with_catalog_definition(catalog.sin)
def sin(x: ArrayLike) -> "Array":
    """NumPy's ``sin``."""
    return _float_unary(catalog.sin, x)


@with_catalog_definition(catalog.cos)
def cos(x: ArrayLike) -> "Array":
    """NumPy's ``cos``."""
    return _float_unary(catalog.cos, x)


@with_catalog_definition(catalog.tan)
def tan(x: ArrayLike) -> "Array":
    """NumPy's ``tan``."""
    return _float_unary(catalog.tan, x)


@with_catalog_definition(catalog.arcsin)
def arcsin(x: ArrayLike) -> "Array":
    """NumPy's ``arcsin``. ``asin`` is this function."""
    return _float_unary(catalog.arcsin, x)


asin = arcsin


@with_catalog_definition(catalog.arccos)
def arccos(x: ArrayLike) -> "Array":
    """NumPy's ``arccos``. ``acos`` is this function."""
    return _float_unary(catalog.arccos, x)


acos = arccos


@with_catalog_definition(catalog.arctan)
def arctan(x: ArrayLike) -> "Array":
    """NumPy's ``arctan``. ``atan`` is this function."""
    return _float_unary(catalog.arctan, x)


atan = arctan


@with_catalog_definition(catalog.exp)
def exp(x: ArrayLike) -> "Array":
    """NumPy's ``exp``."""
    return _float_unary(catalog.exp, x)


@with_catalog_definition(catalog.exp2)
def exp2(x: ArrayLike) -> "Array":
    """NumPy's ``exp2``."""
    return _float_unary(catalog.exp2, x)


@with_catalog_definition(catalog.expm1)
def expm1(x: ArrayLike) -> "Array":
    """NumPy's ``expm1``: ``exp(x) - 1``, accurate for a small ``x``."""
    return _float_unary(catalog.expm1, x)


@with_catalog_definition(catalog.log)
def log(x: ArrayLike) -> "Array":
    """NumPy's ``log``."""
    return _float_unary(catalog.log, x)


@with_catalog_definition(catalog.log2)
def log2(x: ArrayLike) -> "Array":
    """NumPy's ``log2``."""
    return _float_unary(catalog.log2, x)


@with_catalog_definition(catalog.log10)
def log10(x: ArrayLike) -> "Array":
    """NumPy's ``log10``."""
    return _float_unary(catalog.log10, x)


@with_catalog_definition(catalog.log1p)
def log1p(x: ArrayLike) -> "Array":
    """NumPy's ``log1p``: ``log(1 + x)``, accurate for a small ``x``."""
    return _float_unary(catalog.log1p, x)


@with_catalog_definition(catalog.arctan2)
def arctan2(
    x1: ArithmeticOperand, x2: ArithmeticOperand, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``arctan2``. ``atan2`` is this function. ``dtype`` is
    NumPy's, with a constant cast to it as NumPy casts it.

    Where NumPy gives float64, as for a Python ``float`` beside an
    integer, the result is float32.
    """
    return _binary_function(catalog.arctan2, x1, x2, dtype, _FLOAT_DTYPES)


atan2 = arctan2


@with_catalog_definition(catalog.ceil)
def ceil(x: ArrayLike) -> "Array":
    """NumPy's ``ceil``. A bool or integer array is returned as it is,
    with no node."""
    return _copy_integral_unary(catalog.ceil, x)


@with_catalog_definition(catalog.floor)
def floor(x: ArrayLike) -> "Array":
    """NumPy's ``floor``. A bool or integer array is returned as it is,
    with no node."""
    return _copy_integral_unary(catalog.floor, x)


@with_catalog_definition(catalog.trunc)
def trunc(x: ArrayLike) -> "Array":
    """NumPy's ``trunc``. A bool or integer array is returned as it is,
    with no node."""
    return _copy_integral_unary(catalog.trunc, x)


@with_catalog_definition(catalog.abs)
def abs(x: ArrayLike) -> "Array":
    """NumPy's ``abs``. ``absolute`` is this function. A bool or integer
    array is returned as it is, with no node."""
    return _copy_integral_unary(catalog.abs, x)


absolute = abs


@with_catalog_definition(catalog.negative)
def negative(x: ArrayLike) -> "Array":
    """NumPy's ``negative``, the unary ``-``. A uint8 or uint16 result
    saturates, so every sample is 0, where NumPy wraps. A bool raises
    NumPy's ``TypeError``."""
    if not isinstance(x, Array):
        x = Array(x)
    if _is_bool(x.dtype):
        raise TypeError(
            "boolean negative, the `-` operator, is not supported, use "
            "the `~` operator or the logical_not function instead"
        )
    return emit(catalog.negative, x)


@with_catalog_definition(catalog.minimum)
def minimum(
    x1: ArithmeticOperand, x2: ArithmeticOperand, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``minimum``. ``dtype`` is NumPy's.

    A constant operand runs the catalog op ``minimum_scalar``, with the
    same rules. NumPy too leaves which NaN, and which zero, unspecified,
    and its answer differs between dtypes and CPUs. A Python ``float``
    beside an integer array gives float32, where NumPy gives float64, and
    a Python integer that does not fit an unsigned array raises
    ``OverflowError``.
    """
    return _arithmetic_function(catalog.minimum_scalar, catalog.minimum, x1, x2, dtype)


@with_catalog_definition(catalog.maximum)
def maximum(
    x1: ArithmeticOperand, x2: ArithmeticOperand, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``maximum``. ``dtype`` is NumPy's.

    A constant operand runs the catalog op ``maximum_scalar``, with the
    same rules. NumPy too leaves which NaN, and which zero, unspecified,
    and its answer differs between dtypes and CPUs. A Python ``float``
    beside an integer array gives float32, where NumPy gives float64, and
    a Python integer that does not fit an unsigned array raises
    ``OverflowError``.
    """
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
    _constant_operands("clip", a_min, a_max)
    if not isinstance(x, Array):
        x = Array(x)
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


@with_catalog_definition(catalog.rint)
def rint(x: ArrayLike) -> "Array":
    """NumPy's ``rint``."""
    return _float_unary(catalog.rint, x)


@with_catalog_definition(catalog.round)
def round(x: ArrayLike, decimals: int = 0) -> "Array":
    """NumPy's ``round``.

    ``decimals=0`` runs ``rint``, so a bool input gives float16 there, as
    NumPy's does. An integer array with a non-negative ``decimals`` is
    returned as it is, with no node.
    """
    _values_only(decimals, "mu.round's decimals")
    decimals = operator.index(decimals)
    if not isinstance(x, Array):
        x = Array(x)
    if _is_bool(x.dtype):
        if decimals == 0:
            return rint(x)
        np.round(np.empty(0, np.bool_), decimals=decimals)
    if x.dtype.kind != "f" and decimals >= 0:
        return x
    if decimals == 0:
        return rint(x)
    return emit(catalog.round, x, decimals=decimals)


@with_catalog_definition(catalog.hypot)
def hypot(
    x1: ArithmeticOperand, x2: ArithmeticOperand, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``hypot``. ``dtype`` is NumPy's, with a constant cast to it
    as NumPy casts it.

    Where NumPy gives float64, as for a Python ``float`` beside an
    integer, the result is float32.
    """
    return _binary_function(catalog.hypot, x1, x2, dtype, _FLOAT_DTYPES)


@with_catalog_definition(catalog.power)
def power(
    base: ArithmeticOperand,
    exponent: ArithmeticOperand,
    *,
    fast: bool = False,
    dtype: DTypeLike | None = None,
) -> "Array":
    """NumPy's ``power``: ``base ** exponent``. ``pow`` is this function.
    ``dtype`` is NumPy's, with a constant cast to it as NumPy casts it.

    ``fast`` is a mu extension, false by default: ``fast=True`` computes
    a float power as ``exp2(exponent * log2(base))``, faster and less
    accurate, and gives NaN for a negative base, as the definition below
    says. Where NumPy gives float64, as for a Python ``float`` beside an
    integer, the result is float32, the same difference as
    ``uint8 * 2.0``.
    """
    return _binary_function(
        catalog.power, base, exponent, dtype, _ARITHMETIC_DTYPES, fast=bool(fast)
    )


pow = power

_SHIFT_DTYPES = (np.dtype(np.uint8), np.dtype(np.uint16))
_BITWISE_DTYPES = (np.dtype(np.bool_), *_SHIFT_DTYPES)
_FLOAT_DTYPES = (np.dtype(np.float16), np.dtype(np.float32))
_ARITHMETIC_DTYPES = (*_SHIFT_DTYPES, *_FLOAT_DTYPES)
