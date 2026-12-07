"""The arithmetic ops between two arrays of different dtypes, bool among
them, and between an integer or bool array and a constant that makes the
result wider: one node, NumPy's result dtype, and NumPy's values with
integer results saturated. The logical ops between two arrays of
different dtypes: one node and NumPy's values. Every operator
``np.ndarray`` defines, binary, in-place and unary, with every kind of
operand: NumPy's result, NumPy's exception, or NotImplementedError."""

from __future__ import annotations

import builtins
import operator

import numpy as np
import pytest

import mufusion as mu
from mufusion._engines.ops import Op

_DTYPES = (np.uint8, np.uint16, np.float16, np.float32, np.bool_)
_NAMES = (
    "add",
    "subtract",
    "multiply",
    "divide",
    "floor_divide",
    "remainder",
    "fmod",
    "minimum",
    "maximum",
    "hypot",
)
# The second array's shapes: the first's, one pixel, and one channel.
_SECOND_SHAPES = ((5, 70, 3), (1, 1, 3), (5, 70, 1))


def _values(shape, dtype, low):
    """Whole numbers from ``low`` to 255, which every dtype holds. A bool
    is False at every third sample when ``low`` is 0, and True otherwise."""
    count = int(np.prod(shape))
    if dtype is np.bool_:
        return ((np.arange(count) % 3 != 0) | (low > 0)).reshape(shape)
    return (low + (np.arange(count) * 37) % (256 - low)).reshape(shape).astype(dtype)


def _apply(lib, name, first, second):
    """``name`` between ``first`` and ``second``."""
    return getattr(lib, name)(first, second)


def _expected(name, first, second):
    """NumPy's result, with integer results saturated instead of wrapped
    and an integer true division in float32."""
    dtype = _apply(np, name, first, second).dtype
    if name == "divide" and dtype == np.float64:
        dtype = np.dtype(np.float32)
    exact = _apply(np, name, first.astype(np.float64), second.astype(np.float64))
    if dtype.kind == "u":
        exact = np.clip(exact, 0, np.iinfo(dtype).max)
    return exact.astype(dtype)


@pytest.mark.parametrize("second_shape", _SECOND_SHAPES)
@pytest.mark.parametrize("second_dtype", _DTYPES)
@pytest.mark.parametrize("first_dtype", _DTYPES)
@pytest.mark.parametrize("name", _NAMES)
def test_mixed_dtypes_match_numpy(name, first_dtype, second_dtype, second_shape):
    """NumPy's dtype and values; NumPy's exception where NumPy raises, as
    for subtract of two bools; and NotImplementedError where NumPy's dtype
    is one mu does not store, as for floor_divide of two bools."""
    first = _values((5, 70, 3), first_dtype, 0)
    second = _values(second_shape, second_dtype, 1)
    try:
        want = _expected(name, first, second)
    except Exception as error:
        with pytest.raises(type(error)):
            _apply(mu, name, mu.Array(first), mu.Array(second))
        return
    if want.dtype not in _MU_DTYPES:
        with pytest.raises(NotImplementedError):
            _apply(mu, name, mu.Array(first), mu.Array(second))
        return
    got = _apply(mu, name, mu.Array(first), mu.Array(second))
    assert got.dtype == want.dtype
    rtol = {"f2": 1e-3, "f4": 1e-6}.get(want.dtype.str[1:], 0)
    np.testing.assert_allclose(got.realize(), want, rtol=rtol, atol=0)


@pytest.mark.parametrize("dtypes", ((np.uint8, np.float32), (np.bool_, np.uint16)))
@pytest.mark.parametrize("name", _NAMES)
def test_a_mixed_pair_is_one_node_on_the_arrays_given(name, dtypes):
    first_dtype, second_dtype = dtypes
    first = mu.Array(_values((5, 70, 3), first_dtype, 0))
    second = mu.Array(_values((5, 70, 3), second_dtype, 1))
    got = _apply(mu, name, first, second)
    assert got._node.op is Op[name]
    node_first, node_second = got._node.inputs
    assert node_first is first and node_second is second


@pytest.mark.parametrize("name", ("divide", "hypot"))
def test_two_bools_are_one_node_on_the_arrays_given(name):
    first = mu.Array(_values((5, 70, 3), np.bool_, 0))
    second = mu.Array(_values((5, 70, 3), np.bool_, 1))
    got = _apply(mu, name, first, second)
    assert got._node.op is Op[name]
    assert got._node.inputs == (first, second)
    assert not got._node.attrs


def _logical_values(shape, dtype):
    """``_values`` with zeros, and for a float also -0.0, NaN and
    infinities, which NumPy tests as nonzero but for -0.0."""
    values = _values(shape, dtype, 0)
    if dtype is np.bool_:
        return values
    values = np.where(np.arange(values.size).reshape(shape) % 5 == 1, 0, values)
    values = values.astype(dtype)
    if values.dtype.kind == "f":
        flat = values.reshape(-1)
        flat[2::11] = -0.0
        flat[3::13] = np.nan
        flat[4::17] = np.inf
        flat[5::19] = -np.inf
    return values


_LOGICAL_NAMES = ("logical_and", "logical_or", "logical_xor")


def _apply_constant(lib, name, array, value, reverse):
    """``name`` of ``array`` and the constant ``value``, with ``value``
    first when ``reverse``."""
    first, second = (value, array) if reverse else (array, value)
    return _apply(lib, name, first, second)


@pytest.mark.parametrize("second_shape", _SECOND_SHAPES)
@pytest.mark.parametrize("second_dtype", _DTYPES)
@pytest.mark.parametrize("first_dtype", _DTYPES)
@pytest.mark.parametrize("name", _LOGICAL_NAMES)
def test_a_logical_op_on_two_dtypes_matches_numpy(
    name, first_dtype, second_dtype, second_shape
):
    first = _logical_values((5, 70, 3), first_dtype)
    second = _logical_values(second_shape, second_dtype)
    got = _apply(mu, name, mu.Array(first), mu.Array(second))
    want = _apply(np, name, first, second)
    assert got.dtype == want.dtype
    np.testing.assert_array_equal(got.realize(), want)


# Every kind of constant beside an array in a logical op.
_LOGICAL_CONSTANTS = {
    "python bool": False,
    "python int": 3,
    "python float": 0.0,
    "nan": float("nan"),
    "np.float64": np.float64(-0.0),
    "np.int64": np.int64(0),
    "0-d array": np.array(2.5),
    "int list": [0, 2, 3],
}


@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize("constant", _LOGICAL_CONSTANTS)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("name", _LOGICAL_NAMES)
def test_a_logical_op_with_a_constant_matches_numpy(name, dtype, constant, reverse):
    array = _logical_values((5, 70, 3), dtype)
    value = _LOGICAL_CONSTANTS[constant]
    got = _apply_constant(mu, name, mu.Array(array), value, reverse)
    want = _apply_constant(np, name, array, value, reverse)
    assert got.dtype == want.dtype
    np.testing.assert_array_equal(got.realize(), want)


@pytest.mark.parametrize("name", _LOGICAL_NAMES)
def test_a_logical_op_on_two_dtypes_is_one_node_on_the_arrays_given(name):
    first = mu.Array(_logical_values((5, 70, 3), np.uint16))
    second = mu.Array(_logical_values((5, 70, 3), np.float16))
    got = _apply(mu, name, first, second)
    assert got._node.op is Op[name]
    assert got._node.inputs == (first, second)


def _ndarray_operators():
    """The binary operators ``np.ndarray`` defines, by their names in the
    ``operator`` module: each that has a reflected form (``__radd__``),
    and the six comparisons."""
    names = dir(np.ndarray)
    reflected = [
        name[3:-2]
        for name in names
        if name.startswith("__r") and name.endswith("__") and f"__{name[3:]}" in names
    ]
    comparisons = [
        name
        for name in ("eq", "ne", "lt", "le", "gt", "ge")
        if getattr(np.ndarray, f"__{name}__") is not getattr(object, f"__{name}__")
    ]
    return tuple(sorted(reflected + comparisons))


_OPERATORS = _ndarray_operators()
# The in-place operators ndarray defines: ``__iadd__`` for add.
_IN_PLACE = tuple(name for name in _OPERATORS if f"__i{name}__" in dir(np.ndarray))
# Python's unary operators, each of which ndarray defines.
_UNARY = ("neg", "pos", "invert", "abs")
# The operators of integer arithmetic, whose integer results saturate
# where NumPy's wrap, as minimum and maximum, which are functions.
_ARITHMETIC = ("add", "sub", "mul", "truediv", "floordiv")
# Operators this file does not run, with the reason.
_NOT_RUN = {"matmul": "its operand is a matrix, whose shapes test_matmul.py covers"}


def _operator(name):
    """The function of the operator ``name``: ``operator.add`` for add,
    ``operator.and_`` for and, and the builtin ``divmod``."""
    for attribute in (name, f"{name}_"):
        if hasattr(operator, attribute):
            return getattr(operator, attribute)
    return getattr(builtins, name)


def test_the_operators_set_aside_are_ndarray_operators():
    assert set(_NOT_RUN) <= set(_OPERATORS)
    assert {"add", "mod", "divmod", "lt", "pow", "lshift"} <= set(_OPERATORS)


def _apply_scalar(lib, name, array, value, reverse):
    """``name`` of ``array`` and the constant ``value``, with ``value``
    first when ``reverse``: an operator, or the function minimum or
    maximum."""
    first, second = (value, array) if reverse else (array, value)
    if name in ("minimum", "maximum"):
        return getattr(lib, name)(first, second)
    return _operator(name)(first, second)


def _expected_scalar(name, array, value, reverse):
    """NumPy's result, with float32 where NumPy writes float64, and the
    results of integer arithmetic saturated instead of wrapped. divmod's
    is the pair of floordiv's and mod's."""
    if name == "divmod":
        return tuple(
            _expected_scalar(part, array, value, reverse)
            for part in ("floordiv", "mod")
        )
    with np.errstate(all="ignore"):
        result = _apply_scalar(np, name, array, value, reverse)
    dtype = np.dtype(np.float32) if result.dtype == np.float64 else result.dtype
    if name not in (*_ARITHMETIC, "minimum", "maximum"):
        with np.errstate(over="ignore"):
            return result.astype(dtype)
    exact = _apply_scalar(np, name, array.astype(np.float64), value, reverse)
    if dtype.kind == "u":
        exact = np.clip(exact, 0, np.iinfo(dtype).max)
    with np.errstate(over="ignore"):
        return exact.astype(dtype)


@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize("value", (2.5, [2.5, 3.25, 4.0]))
@pytest.mark.parametrize("dtype", (np.uint8, np.uint16))
@pytest.mark.parametrize("name", (*_ARITHMETIC, "minimum", "maximum"))
def test_an_integer_array_with_a_float_constant_matches_numpy(
    name, dtype, value, reverse
):
    array = _values((5, 70, 3), dtype, 1)
    got = _apply_scalar(mu, name, mu.Array(array), value, reverse)
    want = _expected_scalar(name, array, value, reverse)
    assert got.dtype == want.dtype == np.float32
    np.testing.assert_allclose(got.realize(), want, rtol=1e-6, atol=0)


@pytest.mark.parametrize("name", ("minimum", "maximum"))
def test_a_wider_integer_constant_matches_numpy(name):
    array = _values((5, 70, 3), np.uint8, 0)
    value = np.uint16(300)
    got = _apply_scalar(mu, name, mu.Array(array), value, False)
    want = _expected_scalar(name, array, value, False)
    assert got.dtype == want.dtype == np.uint16
    np.testing.assert_array_equal(got.realize(), want)


def _full_range(shape, dtype):
    """Samples spread over the whole range of the integer ``dtype``."""
    count = int(np.prod(shape))
    top = np.iinfo(dtype).max + 1
    return ((np.arange(count) * 7919) % top).reshape(shape).astype(dtype)


_CHANNEL_VALUES = {np.uint8: (0, 3, 200, 255), np.uint16: (0, 3, 40000, 65535)}


# A row of 300 pixels runs more than one block of each integer loop and
# of each loaded block, and ends with samples the loops leave to the rest.
@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize("operand", ("pixel", "values"))
@pytest.mark.parametrize("operand_dtype", (np.uint8, np.uint16))
@pytest.mark.parametrize("dtype", (np.uint8, np.uint16))
@pytest.mark.parametrize("channels", (2, 3, 4))
@pytest.mark.parametrize("name", ("add", "sub", "mul", "minimum", "maximum"))
def test_an_integer_value_per_channel_matches_numpy(
    name, channels, dtype, operand_dtype, operand, reverse
):
    array = _full_range((3, 300, channels), dtype)
    values = np.array(_CHANNEL_VALUES[operand_dtype][:channels], operand_dtype)
    if operand == "pixel":
        values = values.reshape(1, 1, channels)
        mu_values = mu.Array(values)
    else:
        mu_values = values
    got = _apply_scalar(mu, name, mu.Array(array), mu_values, reverse)
    want = _expected_scalar(name, array, values, reverse)
    assert got.dtype == want.dtype
    np.testing.assert_array_equal(got.realize(), want)


_MU_DTYPES = {np.dtype(dtype) for dtype in _DTYPES}
# Every kind of operand beside an array: Python numbers, a NumPy scalar of
# each dtype, zero-dimensional arrays, lists, ndarrays, an mu.Array, and a
# zero-dimensional mu.Array of each dtype, which promotes as NumPy's
# zero-dimensional array of its dtype does.
_OPERANDS = {
    "python bool": True,
    "np.bool": np.bool_(True),
    "python int": 3,
    "python int above uint8": 300,
    "negative python int": -1,
    "python float": 2.5,
    "np.uint8": np.uint8(3),
    "np.uint16": np.uint16(300),
    "np.int16": np.int16(3),
    "np.int64": np.int64(3),
    "np.float16": np.float16(2.5),
    "np.float32": np.float32(2.5),
    "np.float64": np.float64(2.5),
    "0-d int array": np.array(3),
    "0-d float32 array": np.array(2.5, dtype=np.float32),
    "int list": [1, 2, 3],
    "float list": [2.5, 3.25, 4.0],
    "uint8 per channel": np.uint8([1, 2, 3]),
    "float16 per channel": np.float16([2.5, 3.25, 4.0]),
    "uint16 ndarray": _values((5, 70, 3), np.uint16, 1),
    "float32 ndarray": _values((5, 70, 1), np.float32, 1),
    # Broadcasts the array to more axes, which an in-place operator refuses.
    "uint8 frames ndarray": _values((2, 5, 70, 3), np.uint8, 1),
    **{
        f"{np.dtype(dtype).name} mu.Array": _values((5, 70, 3), dtype, 1)
        for dtype in _DTYPES
    },
    **{
        f"0-d {np.dtype(dtype).name} mu.Array": _values((), dtype, 3)
        for dtype in _DTYPES
    },
}


@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize("operand", _OPERANDS)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "name",
    (*(name for name in _OPERATORS if name not in _NOT_RUN), "minimum", "maximum"),
)
def test_an_array_with_any_operand_matches_numpy(name, dtype, operand, reverse):
    """NumPy's dtype and values, with float32 for float64 and integer
    results saturated; NumPy's exception where NumPy raises; and
    NotImplementedError where NumPy's dtype is one mu does not store.
    divmod's two results are checked each. An operator ndarray has and
    mu.Array lacks fails here until it is in _NOT_RUN."""
    array = _values((5, 70, 3), dtype, 1)
    value = _OPERANDS[operand]
    mu_value = mu.Array(value) if operand.endswith("mu.Array") else value
    try:
        want = _expected_scalar(name, array, value, reverse)
    except Exception as error:
        with pytest.raises(type(error)):
            _apply_scalar(mu, name, mu.Array(array), mu_value, reverse)
        return
    wants = want if isinstance(want, tuple) else (want,)
    if any(part.dtype not in _MU_DTYPES for part in wants):
        with pytest.raises(NotImplementedError):
            _apply_scalar(mu, name, mu.Array(array), mu_value, reverse)
        return
    got = _apply_scalar(mu, name, mu.Array(array), mu_value, reverse)
    gots = got if isinstance(got, tuple) else (got,)
    assert len(gots) == len(wants)
    for got_part, want_part in zip(gots, wants):
        assert got_part.dtype == want_part.dtype
        assert got_part.shape == want_part.shape
        rtol = {"f2": 1e-3, "f4": 1e-6}.get(want_part.dtype.str[1:], 0)
        np.testing.assert_allclose(got_part.realize(), want_part, rtol=rtol, atol=0)


def _apply_in_place(lib, name, array, value):
    """``array`` with the in-place operator of ``name`` and ``value``:
    ``array += value`` for add. NumPy writes ``array``, so its caller
    passes a copy."""
    return getattr(operator, f"i{name}")(array, value)


def _saturated(values, dtype):
    """``values`` cast to ``dtype``, held in an integer dtype's range."""
    if dtype.kind == "u":
        values = np.clip(values.astype(np.float64), 0, np.iinfo(dtype).max)
    with np.errstate(over="ignore"):
        return values.astype(dtype)


@pytest.mark.parametrize("operand", _OPERANDS)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "name", tuple(name for name in _IN_PLACE if name not in _NOT_RUN)
)
def test_an_in_place_operator_with_any_operand_matches_numpy(name, dtype, operand):
    """``array op= value`` keeps the array's dtype and shape, as in NumPy,
    with mu's result of ``array op value`` cast to it, saturated where
    NumPy wraps; NumPy's exception where NumPy refuses, as for a float
    result in an integer array or a value that broadcasts the array to more
    axes; and NotImplementedError where mu has no result for
    ``array op value``."""
    array = _values((5, 70, 3), dtype, 1)
    value = _OPERANDS[operand]
    mu_value = mu.Array(value) if operand.endswith("mu.Array") else value
    try:
        with np.errstate(all="ignore"):
            numpy_result = _apply_in_place(np, name, array.copy(), value)
    except Exception as error:
        with pytest.raises(type(error)):
            _apply_in_place(mu, name, mu.Array(array), mu_value)
        return
    forward = _expected_scalar(name, array, value, False)
    if forward.dtype not in _MU_DTYPES:
        with pytest.raises(NotImplementedError):
            _apply_in_place(mu, name, mu.Array(array), mu_value)
        return
    got = _apply_in_place(mu, name, mu.Array(array), mu_value)
    assert got.dtype == numpy_result.dtype == array.dtype
    assert got.shape == numpy_result.shape
    want = _saturated(forward, array.dtype)
    rtol = {"f2": 1e-3, "f4": 1e-6}.get(want.dtype.str[1:], 0)
    np.testing.assert_allclose(got.realize(), want, rtol=rtol, atol=0)


def test_an_in_place_operator_binds_the_name_to_a_new_array():
    """The old array keeps its values, where NumPy writes them."""
    array = mu.Array(_values((5, 70, 3), np.uint8, 1))
    before = array
    array += 1
    assert array is not before
    np.testing.assert_array_equal(before.realize(), _values((5, 70, 3), np.uint8, 1))


def _apply_unary(lib, name, array):
    """The unary operator ``name`` of ``array``: ``-array`` for neg."""
    return getattr(operator, name)(array)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("name", _UNARY)
def test_a_unary_operator_matches_numpy(name, dtype):
    """NumPy's dtype and values, with ``-`` of an unsigned array saturated
    to 0 where NumPy wraps, and NumPy's exception where NumPy raises, as
    for ``-`` and ``+`` of a bool array and ``~`` of a float array."""
    array = _values((5, 70, 3), dtype, 0)
    if array.dtype.kind == "f":
        array = array - array.dtype.type(100)
    try:
        want = _apply_unary(np, name, array)
    except Exception as error:
        with pytest.raises(type(error)):
            _apply_unary(mu, name, mu.Array(array))
        return
    if name == "neg" and want.dtype.kind == "u":
        want = np.zeros_like(want)
    got = _apply_unary(mu, name, mu.Array(array))
    assert got.dtype == want.dtype
    np.testing.assert_array_equal(got.realize(), want)


def _apply_function(lib, name, array, value, reverse):
    """``name`` of ``array`` and ``value``, with ``value`` first when
    ``reverse``."""
    first, second = (value, array) if reverse else (array, value)
    return getattr(lib, name)(first, second)


_BITWISE = ("bitwise_and", "bitwise_or", "bitwise_xor", "left_shift", "right_shift")


@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize("operand", _OPERANDS)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "name", ("hypot", "arctan2", "power", "remainder", "fmod", *_BITWISE)
)
def test_a_function_without_a_scalar_op_with_any_operand_matches_numpy(
    name, dtype, operand, reverse
):
    """NumPy's dtype and values, with float32 for float64; NumPy's
    exception where NumPy raises; and NotImplementedError where NumPy's
    dtype is one mu does not store."""
    array = _values((5, 70, 3), dtype, 1)
    value = _OPERANDS[operand]
    mu_value = mu.Array(value) if operand.endswith("mu.Array") else value
    try:
        with np.errstate(all="ignore"):
            want = _apply_function(np, name, array, value, reverse)
    except Exception as error:
        with pytest.raises(type(error)):
            _apply_function(mu, name, mu.Array(array), mu_value, reverse)
        return
    if want.dtype == np.float64:
        with np.errstate(over="ignore"):
            want = want.astype(np.float32)
    if want.dtype not in _MU_DTYPES:
        with pytest.raises(NotImplementedError):
            _apply_function(mu, name, mu.Array(array), mu_value, reverse)
        return
    got = _apply_function(mu, name, mu.Array(array), mu_value, reverse)
    assert got.dtype == want.dtype
    rtol = {"f2": 1e-3, "f4": 1e-6}.get(want.dtype.str[1:], 0)
    np.testing.assert_allclose(got.realize(), want, rtol=rtol, atol=0)


@pytest.mark.parametrize("name", ("hypot", "arctan2", "power", "remainder", "fmod"))
def test_a_function_of_two_scalars_is_not_implemented(name):
    """Neither operand is an array for mu to compute on; NumPy gives a
    scalar."""
    with pytest.raises(NotImplementedError, match="two scalars"):
        getattr(mu, name)(3.0, 2.0)


@pytest.mark.parametrize("name", ("add", "minimum"))
def test_a_wider_constant_is_one_node_on_the_array_given(name):
    """The op reads the uint8 array as it is, beside a float32 constant,
    with no cast of the array before it."""
    array = mu.Array(_values((5, 70, 3), np.uint8, 0))
    got = _apply_scalar(mu, name, array, 2.5, False)
    assert got._node.op is Op[name]
    first, constant = got._node.inputs
    assert first is array
    assert constant.shape == (1, 1, 1) and constant.dtype == np.float32
    assert got.dtype == np.float32


# Operands beside the array for the dtype= tests: Python numbers, a NumPy
# scalar, a list, and an mu.Array of each dtype.
_DTYPE_OPERANDS = {
    "python int": 3,
    "python float": 2.5,
    "np.uint16": np.uint16(300),
    "uint8 per channel": np.uint8([1, 2, 3]),
    **{
        f"{np.dtype(dtype).name} mu.Array": _values((5, 70, 3), dtype, 1)
        for dtype in _DTYPES
    },
}
_REQUESTED = (np.uint8, np.uint16, np.float16, np.float32, np.float64, np.int16)


def _apply_with_dtype(lib, name, array, value, reverse, dtype):
    """``name`` of ``array`` and ``value`` with ``dtype=dtype``, with
    ``value`` first when ``reverse``."""
    first, second = (value, array) if reverse else (array, value)
    return getattr(lib, name)(first, second, dtype=dtype)


@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize("dtype", _REQUESTED)
@pytest.mark.parametrize("operand", _DTYPE_OPERANDS)
@pytest.mark.parametrize("array_dtype", _DTYPES)
@pytest.mark.parametrize("name", (*_NAMES,))
def test_the_dtype_keyword_matches_numpy(name, array_dtype, operand, dtype, reverse):
    """NumPy's dtype, with float32 for float64, and NumPy's values with
    integer results saturated; NumPy's exception where NumPy raises; and
    NotImplementedError where the result is a dtype mu does not store or
    does not hold every value of an array."""
    array = _values((5, 70, 3), array_dtype, 1)
    value = _DTYPE_OPERANDS[operand]
    is_array = operand.endswith("mu.Array")
    mu_value = mu.Array(value) if is_array else value
    try:
        with np.errstate(over="ignore"):
            result = _apply_with_dtype(np, name, array, value, reverse, dtype).dtype
    except Exception as error:
        with pytest.raises(type(error)):
            _apply_with_dtype(mu, name, mu.Array(array), mu_value, reverse, dtype)
        return
    if result == np.float64:
        result = np.dtype(np.float32)
    arrays = (array, value) if is_array else (array,)
    if result not in _MU_DTYPES or not all(
        np.can_cast(operand_array.dtype, result, "safe") for operand_array in arrays
    ):
        with pytest.raises(NotImplementedError):
            _apply_with_dtype(mu, name, mu.Array(array), mu_value, reverse, dtype)
        return
    got = _apply_with_dtype(mu, name, mu.Array(array), mu_value, reverse, dtype)
    # NumPy casts each operand to the result dtype and computes there.
    first, second = (
        np.asarray(operand_value).astype(result).astype(np.float64)
        for operand_value in ((value, array) if reverse else (array, value))
    )
    exact = getattr(np, name)(first, second)
    if result.kind == "u":
        exact = np.clip(np.rint(exact), 0, np.iinfo(result).max)
    with np.errstate(over="ignore"):
        want = exact.astype(result)
    assert got.dtype == result
    rtol = {"f2": 1e-3, "f4": 1e-6}.get(result.str[1:], 0)
    np.testing.assert_allclose(got.realize(), want, rtol=rtol, atol=0)


@pytest.mark.parametrize("name", _NAMES)
def test_the_dtype_keyword_is_one_node_on_the_arrays_given(name):
    """The node has the dtype attr when the dtype differs from the one the
    op writes without it: float32 is that dtype for divide of uint8."""
    first = mu.Array(_values((5, 70, 3), np.uint8, 0))
    second = mu.Array(_values((5, 70, 3), np.uint8, 1))
    got = getattr(mu, name)(first, second, dtype=np.float32)
    without = getattr(mu, name)(first, second)
    assert got._node.op is Op[name]
    assert got._node.inputs == (first, second)
    want = None if without.dtype == np.float32 else "float32"
    assert (got._node.attrs or {}).get("dtype") == want
    assert got.dtype == np.float32


@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize("dtype", (np.bool_, np.uint8, np.uint16, np.int16, np.float32))
@pytest.mark.parametrize("operand", _DTYPE_OPERANDS)
@pytest.mark.parametrize("array_dtype", _DTYPES)
@pytest.mark.parametrize("name", _BITWISE)
def test_the_dtype_keyword_of_a_bitwise_op_matches_numpy(
    name, array_dtype, operand, dtype, reverse
):
    """NumPy's dtype and values; NumPy's exception where NumPy raises; and
    NotImplementedError where the result is a dtype mu does not store or
    does not hold every value of an array."""
    array = _values((5, 70, 3), array_dtype, 1)
    value = _DTYPE_OPERANDS[operand]
    is_array = operand.endswith("mu.Array")
    mu_value = mu.Array(value) if is_array else value
    try:
        want = _apply_with_dtype(np, name, array, value, reverse, dtype)
    except Exception as error:
        with pytest.raises(type(error)):
            _apply_with_dtype(mu, name, mu.Array(array), mu_value, reverse, dtype)
        return
    arrays = (array, value) if is_array else (array,)
    if want.dtype not in _MU_DTYPES or not all(
        np.can_cast(operand_array.dtype, want.dtype, "safe") for operand_array in arrays
    ):
        with pytest.raises(NotImplementedError):
            _apply_with_dtype(mu, name, mu.Array(array), mu_value, reverse, dtype)
        return
    got = _apply_with_dtype(mu, name, mu.Array(array), mu_value, reverse, dtype)
    assert got.dtype == want.dtype
    np.testing.assert_array_equal(got.realize(), want)


@pytest.mark.parametrize("name", _BITWISE)
def test_a_bitwise_op_of_a_mixed_pair_is_one_node_on_the_arrays_given(name):
    """The dtype attr is set only where it differs from the promoted
    dtype: uint16 for uint8 and uint16, and uint8 in place of a bool."""
    for first_dtype, second_dtype, dtype, attr in (
        (np.uint8, np.uint16, None, None),
        (np.uint8, np.uint16, np.uint16, None),
        (np.bool_, np.bool_, np.uint8, "uint8"),
    ):
        first = mu.Array(_values((5, 70, 3), first_dtype, 0))
        second = mu.Array(_values((5, 70, 3), second_dtype, 1))
        got = getattr(mu, name)(first, second, dtype=dtype)
        assert got._node.op is Op[name]
        assert got._node.inputs == (first, second)
        assert (got._node.attrs or {}).get("dtype") == attr
        assert got.dtype == np.dtype(dtype or np.uint16)
