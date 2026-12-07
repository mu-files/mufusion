"""remainder, mod, fmod, % and divmod against NumPy."""

from __future__ import annotations

import builtins

import numpy as np
import pytest

import mufusion as mu
from mufusion._engines.ops import Op

_FLOAT32_MAX = float(np.finfo(np.float32).max)
_FLOAT32_TINY = float(np.finfo(np.float32).smallest_subnormal)

# Pairs of a dividend and a divisor: both signs, zeros of both signs,
# infinities, NaN, a dividend smaller than the divisor, quotients past
# 2**22, and a pair whose quotient a float32 division rounds up to the
# next whole number.
_FLOAT_PAIRS = (
    (7.5, 2.0),
    (-7.5, 2.0),
    (7.5, -2.0),
    (-7.5, -2.0),
    (6.0, 3.0),
    (-6.0, 3.0),
    (6.0, -3.0),
    (0.0, 3.0),
    (-0.0, 3.0),
    (0.0, -3.0),
    (1.0, 0.0),
    (1.0, -0.0),
    (0.0, 0.0),
    (np.inf, 2.0),
    (-np.inf, 2.0),
    (5.0, np.inf),
    (-5.0, np.inf),
    (5.0, -np.inf),
    (-5.0, -np.inf),
    (0.0, np.inf),
    (np.inf, np.inf),
    (np.nan, 2.0),
    (2.0, np.nan),
    (1.0, 2.5),
    (-1.0, 2.5),
    (3.0e7, 7.0),
    (-3.0e7, 7.0),
    (_FLOAT32_MAX, 1.5),
    (_FLOAT32_MAX, _FLOAT32_MAX),
    (1.0, _FLOAT32_TINY),
    (0.0, _FLOAT32_TINY),
    (1446.7459716796875, 0.6328722834587097),
    (11820.8115234375, 9.487008094787598),
    (100.0, 0.1),
)


def _remainder(lib, x1, x2):
    """``remainder(x1, x2)``."""
    with np.errstate(all="ignore"):
        return lib.remainder(x1, x2)


def _mod(lib, x1, x2):
    """``mod(x1, x2)``, the same function as remainder."""
    with np.errstate(all="ignore"):
        return lib.mod(x1, x2)


def _fmod(lib, x1, x2):
    """``fmod(x1, x2)``."""
    with np.errstate(all="ignore"):
        return lib.fmod(x1, x2)


def _by_operator(lib, x1, x2):
    """``x1 % x2`` through the operator."""
    del lib
    with np.errstate(all="ignore"):
        return x1 % x2


def _divmod(lib, x1, x2):
    """``divmod(x1, x2)`` of the library."""
    with np.errstate(all="ignore"):
        return lib.divmod(x1, x2)


def _by_builtin(lib, x1, x2):
    """``divmod(x1, x2)`` through Python's builtin."""
    del lib
    with np.errstate(all="ignore"):
        return builtins.divmod(x1, x2)


def _floor_divide(lib, x1, x2):
    """``floor_divide(x1, x2)``."""
    with np.errstate(all="ignore"):
        return lib.floor_divide(x1, x2)


_REMAINDERS = (_remainder, _mod, _fmod, _by_operator)
_DIVMODS = (_divmod, _by_builtin)
# The divisions whose integer form by a constant divides by a multiplier.
_INTEGER_DIVISIONS = (_remainder, _fmod, _by_operator, _floor_divide)


def _check(got, want):
    """The same dtype, shape and values, NaN where NumPy gives NaN, and
    the same sign on every result that is not NaN, zeros included."""
    assert got.dtype == want.dtype
    assert got.shape == want.shape
    realized = got.realize()
    np.testing.assert_array_equal(realized, want)
    number = ~np.isnan(want)
    np.testing.assert_array_equal(
        np.signbit(realized[number]), np.signbit(want[number])
    )


def _float_pairs(dtype):
    """The dividends and the divisors of ``_FLOAT_PAIRS`` in ``dtype``, as
    two images of 2 rows of 17 samples."""
    with np.errstate(over="ignore", under="ignore"):
        pairs = np.array(_FLOAT_PAIRS, dtype=dtype)
    return pairs[:, 0].reshape(2, 17), pairs[:, 1].reshape(2, 17)


@pytest.mark.parametrize("function", _REMAINDERS)
@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_a_float_remainder_matches_numpy(function, dtype):
    first, second = _float_pairs(dtype)
    _check(function(mu, mu.Array(first), mu.Array(second)), function(np, first, second))


@pytest.mark.parametrize(
    "constant",
    [2.0, -2.5, -0.0, np.inf, np.float32(_FLOAT32_MAX), np.float32(_FLOAT32_TINY)],
    ids=["2", "-2.5", "-0", "inf", "float32 max", "float32 subnormal"],
)
@pytest.mark.parametrize("function", _REMAINDERS)
@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_a_float_remainder_by_a_constant_matches_numpy(function, dtype, constant):
    first, second = _float_pairs(dtype)
    _check(function(mu, mu.Array(first), constant), function(np, first, constant))
    _check(function(mu, constant, mu.Array(second)), function(np, constant, second))


@pytest.mark.parametrize("function", _REMAINDERS)
@pytest.mark.parametrize("dtype", ["uint8", "uint16"])
def test_an_integer_remainder_matches_numpy(function, dtype):
    """A divisor of 0 gives 0, as in NumPy."""
    top = np.iinfo(dtype).max
    first = ((np.arange(96) * 7919) % (top + 1)).astype(dtype).reshape(2, 16, 3)
    second = ((np.arange(96) * 37) % 11).astype(dtype).reshape(2, 16, 3)
    _check(function(mu, mu.Array(first), mu.Array(second)), function(np, first, second))
    _check(function(mu, mu.Array(first), 7), function(np, first, 7))
    _check(function(mu, 200, mu.Array(second)), function(np, 200, second))


@pytest.mark.parametrize("channels", [3, 4])
@pytest.mark.parametrize("function", _REMAINDERS)
@pytest.mark.parametrize("dtype", ["uint8", "uint16", "float16", "float32"])
def test_a_remainder_by_one_channel_matches_numpy(dtype, function, channels):
    """An array of one channel, each pixel's sample read for all of its
    channels, as the divisor and as the dividend, on rows of 21 pixels."""
    full = (np.arange(2 * 21 * channels) * 7 % 250).astype(dtype)
    full = full.reshape(2, 21, channels)
    mono = (np.arange(2 * 21) % 9 + 1).astype(dtype).reshape(2, 21, 1)
    if dtype.startswith("float"):
        full = full - np.asarray(100, dtype)
        mono = mono * np.asarray(-0.75, dtype)
    _check(function(mu, mu.Array(full), mu.Array(mono)), function(np, full, mono))
    _check(function(mu, mu.Array(mono), mu.Array(full)), function(np, mono, full))


def _integer_divisors(dtype):
    """Every uint8 value, or uint16 divisors of each form a division by
    a multiplier takes: 0, 1, each power of two and the integers beside
    it, 65535, and others."""
    if dtype == "uint8":
        return list(range(256))
    divisors = {0, 1, 3, 7, 10, 255, 641, 6700, 65535}
    for exponent in range(1, 16):
        divisors.update((2**exponent - 1, 2**exponent, 2**exponent + 1))
    return sorted(divisors)


@pytest.mark.parametrize("function", _INTEGER_DIVISIONS)
@pytest.mark.parametrize("dtype", ["uint8", "uint16"])
def test_an_integer_division_by_each_constant_matches_numpy(function, dtype):
    """Every value of the dtype, on a row of 3 channels whose length leaves
    samples past the last whole vector, by each divisor, a Python int,
    which keeps the array's dtype."""
    values = np.arange(np.iinfo(dtype).max + 1, dtype=dtype)
    first = np.concatenate([values, values[:5]]).reshape(1, -1, 3)
    for divisor in _integer_divisors(dtype):
        _check(function(mu, mu.Array(first), divisor), function(np, first, divisor))


@pytest.mark.parametrize("function", _INTEGER_DIVISIONS)
@pytest.mark.parametrize(
    "dtype, divisors",
    [
        ("uint8", (7, 0, 255)),
        ("uint8", (3, 1, 2, 128)),
        ("uint16", (7, 65535, 0)),
        ("uint16", (641, 1, 32769, 3)),
    ],
)
def test_an_integer_division_by_a_constant_per_channel_matches_numpy(
    function, dtype, divisors
):
    """A divisor per channel, as an ndarray of the array's dtype, and the
    divisor first."""
    channels = len(divisors)
    count = 1000 * channels
    first = ((np.arange(count) * 7919) % (np.iinfo(dtype).max + 1)).astype(dtype)
    first = first.reshape(10, 100, channels)
    divisor = np.array(divisors, dtype=dtype)
    _check(function(mu, mu.Array(first), divisor), function(np, first, divisor))
    _check(function(mu, divisor, mu.Array(first)), function(np, divisor, first))


def test_a_remainder_by_a_constant_is_one_node_with_a_one_pixel_input():
    """A constant is a one-pixel input of remainder or fmod, in the place
    it has in the call, and a constant per channel is one value per
    channel."""
    array = mu.Array(np.arange(12, dtype=np.uint8).reshape(2, 2, 3))
    per_channel = np.array([3, 5, 7], dtype=np.uint8)
    for got, op, values, constant_first in (
        (array % 7, Op.remainder, [[[7]]], False),
        (mu.mod(array, 7), Op.remainder, [[[7]]], False),
        (7 % array, Op.remainder, [[[7]]], True),
        (mu.fmod(array, 7), Op.fmod, [[[7]]], False),
        (mu.fmod(7, array), Op.fmod, [[[7]]], True),
        (array % per_channel, Op.remainder, [[[3, 5, 7]]], False),
        (divmod(array, 7)[1], Op.remainder, [[[7]]], False),
    ):
        assert got._node.op is op
        first, second = got._node.inputs
        constant, other = (first, second) if constant_first else (second, first)
        assert other is array
        assert constant._node is None
        np.testing.assert_array_equal(constant._data, np.array(values, np.uint8))


@pytest.mark.parametrize("function", _DIVMODS)
@pytest.mark.parametrize("dtype", ["uint8", "float16", "float32"])
def test_divmod_matches_numpy(function, dtype):
    if dtype == "uint8":
        first = np.arange(48, dtype=dtype).reshape(1, 16, 3)
        second = (np.arange(48, dtype=dtype) % np.uint8(5)).reshape(1, 16, 3)
    else:
        first, second = _float_pairs(dtype)
    for got, want in (
        (function(mu, mu.Array(first), mu.Array(second)), function(np, first, second)),
        (function(mu, mu.Array(first), 3), function(np, first, 3)),
        (function(mu, 3, mu.Array(second)), function(np, 3, second)),
    ):
        assert isinstance(got, tuple) and len(got) == 2
        for got_part, want_part in zip(got, want):
            _check(got_part, want_part)


def test_remainder_and_fmod_are_one_node_on_the_arrays_given():
    first = mu.Array(np.arange(12, dtype=np.uint8).reshape(2, 2, 3))
    second = mu.Array(np.arange(1, 13, dtype=np.float32).reshape(2, 2, 3))
    for got, op in (
        (first % second, Op.remainder),
        (mu.mod(first, second), Op.remainder),
        (mu.fmod(first, second), Op.fmod),
    ):
        assert got._node.op is op
        assert got._node.inputs == (first, second)
    quotient, remainder = divmod(first, second)
    assert quotient._node.op is Op.floor_divide
    assert remainder._node.op is Op.remainder
    assert remainder._node.inputs == (first, second)


@pytest.mark.parametrize("function", (*_REMAINDERS, *_DIVMODS))
@pytest.mark.parametrize("dtype", ["uint8", "uint16"])
def test_an_integer_divisor_out_of_range_raises_numpy_s_error(function, dtype):
    values = np.arange(4, dtype=dtype)
    for first, second in ((values, -1), (-1, values)):
        with pytest.raises(OverflowError):
            function(np, first, second)
        mu_first, mu_second = (
            mu.Array(value) if isinstance(value, np.ndarray) else value
            for value in (first, second)
        )
        with pytest.raises(OverflowError):
            function(mu, mu_first, mu_second)


@pytest.mark.parametrize("function", (*_REMAINDERS, *_DIVMODS))
def test_a_remainder_of_two_bools_is_not_implemented(function):
    """NumPy gives int8, which mu does not store."""
    values = np.array([True, False, True])
    assert np.asarray(function(np, values, values)[0]).dtype == np.int8
    with pytest.raises(NotImplementedError):
        function(mu, mu.Array(values), mu.Array(values))
