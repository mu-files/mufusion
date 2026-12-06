"""The comparisons, ``==``, ``!=``, ``<``, ``<=``, ``>`` and ``>=`` and
``mu.equal`` to ``mu.greater_equal``, and ``in``, on the values where NumPy's rules
are hardest to follow: NaNs, both zeros and infinities, a Python number,
which is weak beside an array of any dtype (NEP 50), an integer array
beside an int past its range or a float, and constants NumPy compares at
a dtype mu does not store. Each gives NumPy's result, NumPy's exception,
or NotImplementedError."""

from __future__ import annotations

import operator
import warnings

import numpy as np
import pytest

import mufusion as mu
from mufusion._engines.ops import Op

_OPERATORS = {
    "equal": operator.eq,
    "not_equal": operator.ne,
    "less": operator.lt,
    "less_equal": operator.le,
    "greater": operator.gt,
    "greater_equal": operator.ge,
}
_DTYPES = (np.bool_, np.uint8, np.uint16, np.float16, np.float32)
_WIDTH = 12
_FLOAT_SPECIALS = (np.inf, -np.inf, np.nan)


def _samples(dtype):
    """The values of ``dtype`` where comparisons are easy to get wrong,
    cycled to ``_WIDTH`` samples: the limits, the integers beside the
    constants below, and for a float both zeros, infinities, NaN and the
    value nearest 0.1."""
    values = {
        np.bool_: [False, True],
        np.uint8: [0, 1, 2, 3, 127, 254, 255],
        np.uint16: [0, 1, 2, 3, 255, 256, 300, 65534, 65535],
        np.float16: [0.0, -0.0, 0.1, 1.0, 2.5, -2.5, 3.0, 65504.0, *_FLOAT_SPECIALS],
        np.float32: [0.0, -0.0, 0.1, 1.0, 2.5, -2.5, 2.0**24, 3e38, *_FLOAT_SPECIALS],
    }[dtype]
    return np.resize(np.array(values, dtype=dtype), _WIDTH)


# Every kind of constant beside an array, each at values where the
# answer depends on how it is compared.
_CONSTANTS = {
    "int 0": 0,
    "int 3": 3,
    "int -1": -1,
    "int 255": 255,
    "int 256": 256,
    "int 65535": 65535,
    "int 65536": 65536,
    "int 2**70": 2**70,
    "bool": True,
    "float 2.5": 2.5,
    "float -0.5": -0.5,
    "float 0.1": 0.1,
    "float 254.5": 254.5,
    "float 255.5": 255.5,
    "float 65535.00001": 65535.00001,
    "float 16777217": 16777217.0,
    "float 1e300": 1e300,
    "float -0.0": -0.0,
    "nan": float("nan"),
    "inf": float("inf"),
    "-inf": float("-inf"),
    "np.float64 0.1": np.float64(0.1),
    "np.float64 2.5": np.float64(2.5),
    "np.float32 0.1": np.float32(0.1),
    "np.float16 0.1": np.float16(0.1),
    "np.int16 -3": np.int16(-3),
    "np.int64 2**40": np.int64(2**40),
    "np.uint64 max": np.uint64(2**64 - 1),
    "np.uint16 300": np.uint16(300),
    "np.uint8 3": np.uint8(3),
    "np.bool": np.bool_(True),
    "0-d float64 nan": np.array(np.nan),
    "0-d int64 300": np.array(300),
    "float row": [
        -1.5,
        0.0,
        0.1,
        2.0,
        2.5,
        254.5,
        255.0,
        256.0,
        65535.5,
        *_FLOAT_SPECIALS,
    ],
    # Values float32 rounds onto an integer or a limit.
    "fine float row": [2.0000001, 254.9999999, 300.0000001, 65535.00001, -1e-9, 1e300]
    * 2,
    "int row": [-1, 0, 1, 2, 3, 255, 256, 300, 65535, 65536, 2**40, -(2**40)],
    "float16 row": np.resize(
        np.array([0.1, 2.5, -0.0, np.nan, 300.0], np.float16), _WIDTH
    ),
    "uint16 column": np.array([[1], [300]], np.uint16),
    "float column": [[-1.5], [2.5]],
    "None": None,
    "str": "a",
    "bytes": b"a",
    "complex": 1j,
    "object row": [None] * _WIDTH,
    "object numbers": np.array([1, 2.5] * (_WIDTH // 2), dtype=object),
    "str row": ["a"] * _WIDTH,
    "wrong width": [1.0, 2.0],
}
# Constants NumPy compares and mu does not.
_NOT_IMPLEMENTED = {"complex", "object row", "object numbers", "str row"}


def _compared(lib, name, array, value, reverse, function):
    """``name`` of ``array`` and ``value``, with ``value`` first when
    ``reverse``: the function ``lib.name`` when ``function``, and the
    operator otherwise."""
    first, second = (value, array) if reverse else (array, value)
    if function:
        return getattr(lib, name)(first, second)
    return _OPERATORS[name](first, second)


@pytest.mark.parametrize("function", (False, True), ids=("operator", "function"))
@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize("constant", _CONSTANTS)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("name", _OPERATORS)
def test_a_comparison_with_a_constant_matches_numpy(
    name, dtype, constant, reverse, function
):
    array = np.stack([_samples(dtype), _samples(dtype)[::-1]])
    value = _CONSTANTS[constant]
    with warnings.catch_warnings():
        # NumPy warns where a constant overflows the dtype it is cast to,
        # as 65535.00001 does float16; mu casts it the same way.
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            want = _compared(np, name, array, value, reverse, function)
        except Exception as error:
            with pytest.raises(type(error)):
                _compared(mu, name, mu.Array(array), value, reverse, function)
            return
        if constant in _NOT_IMPLEMENTED:
            with pytest.raises(NotImplementedError):
                _compared(mu, name, mu.Array(array), value, reverse, function)
            return
        got = _compared(mu, name, mu.Array(array), value, reverse, function)
    assert got.dtype == want.dtype == np.bool_
    assert got.shape == want.shape
    np.testing.assert_array_equal(got.realize(), want)


def _contained(lib, array, value):
    return value in array


@pytest.mark.parametrize(
    "constant",
    {**_CONSTANTS, "nan": np.nan, "-0.0": -0.0, "inf": np.inf}.items(),
    ids=lambda item: item[0],
)
@pytest.mark.parametrize("dtype", _DTYPES)
def test_in_names_realize_or_raises_numpy_s_error(dtype, constant):
    """``in`` would compare the samples, so for every kind of constant
    NumPy takes it raises ``NotImplementedError`` naming
    ``value in x.realize()``, and NumPy's exception type for one NumPy
    refuses."""
    array = _samples(dtype)
    _, value = constant
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            _contained(np, array, value)
        except Exception as error:
            with pytest.raises(type(error)):
                _contained(mu, mu.Array(array), value)
            return
    with pytest.raises(NotImplementedError, match=r"value in x\.realize\(\)"):
        _contained(mu, mu.Array(array), value)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_in_with_an_array_value_names_realize(dtype):
    array = _samples(dtype)
    for value in (array[:1], array[::-1], np.zeros(1, dtype)):
        _contained(np, array, value)
        with pytest.raises(NotImplementedError, match=r"value in x\.realize\(\)"):
            _contained(mu, mu.Array(array), mu.Array(value))


@pytest.mark.parametrize("second_dtype", _DTYPES)
@pytest.mark.parametrize("first_dtype", _DTYPES)
@pytest.mark.parametrize("name", _OPERATORS)
def test_two_arrays_of_special_values_match_numpy(name, first_dtype, second_dtype):
    """Every pair of the two arrays' values, with the first read as one
    sample per row and the second as one row, and with both in full. The
    rows are long enough for the engine's vector loops."""
    first = _samples(first_dtype).reshape(-1, 1)
    second = np.tile(_samples(second_dtype), 4).reshape(1, -1)
    shape = (first.shape[0], second.shape[1])
    full = (np.broadcast_to(first, shape).copy(), np.broadcast_to(second, shape).copy())
    for first_array, second_array in ((first, second), full):
        got = _compared(
            mu, name, mu.Array(first_array), mu.Array(second_array), False, True
        )
        want = _compared(np, name, first_array, second_array, False, True)
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(got.realize(), want)


def _integers():
    return mu.Array(np.arange(8, dtype=np.uint8).reshape(2, 4))


def test_an_integer_array_beside_a_float_compares_integers():
    """``x < 2.5`` is ``x < 3`` on the array's own dtype, with no cast."""
    x = _integers()
    got = x < 2.5
    assert got._node.op is Op.less
    array, bound = got._node.inputs
    assert array is x
    assert bound.dtype == np.uint8
    np.testing.assert_array_equal(np.asarray(bound.realize()).reshape(-1), [3])


@pytest.mark.parametrize(
    "compared",
    (
        lambda x: x == 2.5,
        lambda x: x < 300,
        lambda x: x != -1,
        lambda x: x > float("nan"),
        lambda x: x == None,  # noqa: E711
        lambda x: x != "a",
    ),
)
def test_a_comparison_with_one_answer_is_a_fill(compared):
    got = compared(_integers())
    assert got._node.op is Op.fill
    want = compared(np.arange(8, dtype=np.uint8).reshape(2, 4))
    np.testing.assert_array_equal(got.realize(), want)


def test_two_constants_with_a_scalar_result_are_not_implemented():
    assert np.less(2, 3)
    with pytest.raises(NotImplementedError):
        mu.less(2, 3)
