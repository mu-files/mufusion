"""sqrt, hypot, square, and power against NumPy."""

from __future__ import annotations

import numpy as np
import pytest

import mufusion as mu


def _sqrt_line(lib, src):
    """Square root of a two-row line.

    A negative is NaN. NumPy warns on that square root; the value is still NaN.
    """
    with np.errstate(invalid="ignore"):
        return lib.sqrt(src)


def _sqrt_count(lib, dtype):
    """Square root of ``0 .. 39`` in two rows."""
    return lib.sqrt(lib.arange(40, dtype=dtype).reshape(2, 20))


def _hypot_lines(lib, dtype):
    """Hypot of two 40-sample lines, in two rows."""
    first = lib.linspace(0.0, 8.0, 40, dtype=dtype).reshape(2, 20)
    second = lib.linspace(1.0, 5.0, 40, dtype=dtype).reshape(2, 20)
    return lib.hypot(first, second)


def _hypot_broadcast(lib):
    """A column of 4 against a row of 20."""
    column = lib.arange(4, dtype=np.float32).reshape(4, 1)
    row = lib.linspace(0.0, 8.0, 20, dtype=np.float32).reshape(1, 20)
    return lib.hypot(column, row)


def _hypot_counts(lib, dtype):
    """Hypot of ``0 .. 11`` and ``1 .. 12``."""
    first = lib.arange(12, dtype=dtype).reshape(3, 4)
    second = lib.arange(1, 13, dtype=dtype).reshape(3, 4)
    return lib.hypot(first, second)


def _hypot_large(lib):
    """Hypot of a pair of ``1e20`` samples."""
    src = lib.full((2, 8), np.float32(1.0e20), np.float32)
    return lib.hypot(src, src)


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_sqrt_matches_numpy(dtype):
    src = np.linspace(-1.0, 9.0, 40, dtype=dtype).reshape(2, 20)
    got = _sqrt_line(mu, mu.Array(src))
    want = _sqrt_line(np, src)
    assert got.dtype == want.dtype
    # float16 is one rounding of that dtype. float32 of these samples matches.
    rtol = 1e-3 if dtype == "float16" else 1e-6
    np.testing.assert_allclose(got.realize(), want, rtol=rtol, atol=0, equal_nan=True)


@pytest.mark.parametrize("dtype", ["uint8", "uint16"])
def test_sqrt_of_integers_matches_numpy(dtype):
    """uint8 gives float16, as NumPy does. uint16 gives float32."""
    got = _sqrt_count(mu, dtype)
    want = _sqrt_count(np, dtype)
    assert got.dtype == want.dtype
    rtol = 1e-3 if dtype == "uint8" else 1e-6
    np.testing.assert_allclose(got.realize(), want, rtol=rtol, atol=0)


def test_sqrt_of_bool_matches_numpy():
    src = np.array([[False, True, False], [True, True, False]])
    got = _sqrt_line(mu, mu.Array(src))
    want = _sqrt_line(np, src)
    assert got.dtype == want.dtype
    np.testing.assert_array_equal(got.realize(), want)


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_hypot_matches_numpy(dtype):
    got = _hypot_lines(mu, dtype)
    want = _hypot_lines(np, dtype)
    assert got.dtype == want.dtype
    rtol = 1e-3 if dtype == "float16" else 1e-6
    np.testing.assert_allclose(got.realize(), want, rtol=rtol, atol=0)


def test_hypot_broadcast_matches_numpy():
    got = _hypot_broadcast(mu)
    want = _hypot_broadcast(np)
    np.testing.assert_allclose(got.realize(), want, rtol=1e-6, atol=0)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_hypot_of_integers_matches_numpy(dtype):
    """uint8 inputs give float16 and uint16 inputs float32, as in NumPy."""
    got = _hypot_counts(mu, dtype)
    want = _hypot_counts(np, dtype)
    assert got.dtype == want.dtype
    np.testing.assert_allclose(got.realize(), want, rtol=1e-3, atol=0)


def test_hypot_of_large_values_stays_finite():
    got = _hypot_large(mu)
    want = _hypot_large(np)
    np.testing.assert_allclose(got.realize(), want, rtol=1e-5, atol=0)
    assert np.isfinite(got.realize()).all()


def _square(lib, src):
    """``src`` squared."""
    return lib.square(src)


def _square_count(lib, dtype):
    """Square of ``0 .. 15``."""
    return lib.square(lib.arange(16, dtype=dtype).reshape(4, 4))


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_square_matches_numpy(dtype):
    src = np.linspace(-3.0, 4.0, 40, dtype=dtype).reshape(2, 20)
    got = _square(mu, mu.Array(src))
    want = _square(np, src)
    assert got.dtype == want.dtype
    rtol = 1e-3 if dtype == "float16" else 1e-6
    np.testing.assert_allclose(got.realize(), want, rtol=rtol, atol=0)


@pytest.mark.parametrize("dtype", ["uint8", "uint16"])
def test_square_of_integers_matches_numpy_when_it_fits(dtype):
    """``0 .. 15`` squared fits both integer dtypes."""
    got = _square_count(mu, dtype)
    want = _square_count(np, dtype)
    assert got.dtype == want.dtype
    np.testing.assert_array_equal(got.realize(), want)


@pytest.mark.parametrize("dtype,value", [("uint8", 16), ("uint16", 256)])
def test_square_of_integers_saturates(dtype, value):
    """A square past the dtype's range saturates. NumPy wraps."""
    src = np.array([value, 1], dtype=dtype)
    got = mu.square(mu.Array(src)).realize()
    top = np.iinfo(dtype).max
    np.testing.assert_array_equal(got, np.array([top, 1], dtype=dtype))


def _power(lib, base, exponent):
    """``base`` raised to ``exponent``.

    NumPy warns on a zero to a negative power and on a negative to a
    non-integer. The value is still the one ``power`` returns.
    """
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return lib.power(base, exponent)


def _powered(lib, base, exponent):
    """``base ** exponent``."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return base**exponent


@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_power_matches_numpy(dtype):
    base = np.linspace(0.05, 4.0, 40, dtype=dtype).reshape(2, 20)
    exponent = np.float32(2.2) if dtype == "float32" else np.float16(2.2)
    got = _power(mu, mu.Array(base), exponent)
    want = _power(np, base, exponent)
    assert got.dtype == want.dtype
    rtol = 1e-3 if dtype == "float16" else 1e-6
    np.testing.assert_allclose(got.realize(), want, rtol=rtol, atol=0, equal_nan=True)


def test_power_specials_match_numpy():
    """The default is the real power. NumPy has no ``fast`` argument."""
    base = np.array(
        [np.nan, 1.0, -1.0, -2.0, -2.0, 0.0, np.inf, -0.0], dtype=np.float32
    )
    exponent = np.array(
        [0.0, np.nan, np.inf, 3.0, 2.5, -1.0, 0.0, -1.0], dtype=np.float32
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        got = mu.power(mu.Array(base), mu.Array(exponent))
        want = np.power(base, exponent)
    np.testing.assert_allclose(got.realize(), want, rtol=1e-6, atol=0, equal_nan=True)


def test_power_of_a_power_of_two_base_matches_numpy():
    """A power-of-two base with an exponent that puts
    ``exponent * log2(base)`` on an exact half step of the exp2 table,
    such as ``4 ** -0.4453125`` and ``2 ** (1 / 64)``, as well as every
    other exponent of 1 / 1024 steps."""
    exponent = np.arange(-2048, 2049, dtype=np.float32) / np.float32(1024)
    base = np.array([0.25, 0.5, 2.0, 4.0, 16.0], dtype=np.float32)[:, None]
    base = np.broadcast_to(base, (5, exponent.size)).copy()
    got = _power(mu, mu.Array(base), mu.Array(exponent))
    want = _power(np, base, exponent)
    np.testing.assert_allclose(got.realize(), want, rtol=1e-6, atol=0)


def test_power_of_integers_wraps():
    """``255 ** 2`` in uint8 is 1. ``2 ** 16`` in uint16 is 0. ``0 ** 0`` is 1."""
    base = np.array([0, 1, 2, 255, 3], dtype=np.uint8)
    exponent = np.array([0, 0, 8, 2, 1], dtype=np.uint8)
    got = _power(mu, mu.Array(base), mu.Array(exponent))
    want = _power(np, base, exponent)
    assert got.dtype == np.uint8
    np.testing.assert_array_equal(got.realize(), want)
    accurate = mu.power(mu.Array(base), mu.Array(exponent), fast=False)
    np.testing.assert_array_equal(accurate.realize(), want)
    wide = np.array([2, 3], dtype=np.uint16)
    got_wide = _power(mu, mu.Array(wide), np.uint16(16))
    want_wide = _power(np, wide, np.uint16(16))
    np.testing.assert_array_equal(got_wide.realize(), want_wide)


def test_power_broadcast_matches_numpy():
    column = np.linspace(0.5, 2.0, 4, dtype=np.float32).reshape(4, 1)
    row = np.linspace(0.25, 3.0, 7, dtype=np.float32).reshape(1, 7)
    got = _power(mu, mu.Array(column), mu.Array(row))
    want = _power(np, column, row)
    np.testing.assert_allclose(got.realize(), want, rtol=1e-6, atol=0)


def test_fast_power_drops_the_real_power_specials():
    """``fast=True`` is faster and does not support a negative base."""
    base = np.array([0.0, -2.0, -0.0, 1.0], dtype=np.float32)
    exponent = np.array([0.0, 3.0, -1.0, np.inf], dtype=np.float32)
    got = mu.power(mu.Array(base), mu.Array(exponent), fast=True).realize()
    assert np.isnan(got[0])
    assert np.isnan(got[1])
    assert np.isposinf(got[2])
    assert np.isnan(got[3])
    accurate = mu.power(mu.Array(base), mu.Array(exponent)).realize()
    assert accurate[0] == np.float32(1.0)
    assert accurate[1] == np.float32(-8.0)


def test_power_operator_and_reflected_power():
    src = np.arange(8, dtype=np.float32).reshape(2, 4) + np.float32(0.5)
    got = _powered(mu, mu.Array(src), 2)
    want = _powered(np, src, 2)
    assert got.dtype == np.float32
    np.testing.assert_allclose(got.realize(), want, rtol=1e-6, atol=0)
    got_reflected = _powered(mu, 2, mu.Array(src))
    want_reflected = _powered(np, 2, src)
    assert got_reflected.dtype == np.float32
    np.testing.assert_allclose(
        got_reflected.realize(), want_reflected, rtol=1e-6, atol=0
    )


def test_pow_is_power():
    src = np.arange(4, dtype=np.float32) + np.float32(1.0)
    got = mu.pow(mu.Array(src), np.float32(3.0)).realize()
    want = mu.power(mu.Array(src), np.float32(3.0)).realize()
    np.testing.assert_array_equal(got, want)


def test_python_float_beside_uint8_is_float32():
    """``uint8 ** 2.0`` is float64 in NumPy and float32 here."""
    src = np.arange(4, dtype=np.uint8)
    got = _power(mu, mu.Array(src), 2.0)
    assert got.dtype == np.float32
    want = _power(np, src.astype(np.float32), np.float32(2.0))
    np.testing.assert_allclose(got.realize(), want, rtol=1e-6, atol=0)


def test_negative_exponent_overflows():
    src = np.arange(4, dtype=np.uint8)

    def _negative(lib, base):
        return lib.power(base, -1)

    with pytest.raises(OverflowError):
        _negative(mu, mu.Array(src))
    with pytest.raises(OverflowError):
        _negative(np, src)


def test_bool_power_is_not_implemented():
    src = np.array([True, False])
    with pytest.raises(NotImplementedError):
        mu.power(mu.Array(src), 2)


def test_uint8_power_int64_is_not_implemented():
    src = np.arange(4, dtype=np.uint8)
    with pytest.raises(NotImplementedError):
        mu.power(mu.Array(src), np.int64(2))


_DTYPES = (np.bool_, np.uint8, np.uint16, np.float16, np.float32)


def _power_source(dtype, shape, exponent):
    """Bases up to 9 and exponents up to 2, so no power overflows, and
    float exponents of both signs."""
    count = int(np.prod(shape))
    index = np.arange(count)
    if dtype is np.bool_:
        values = index % 3 == 0
    elif np.dtype(dtype).kind == "u":
        values = index % 3 if exponent else (index * 7) % 10
    else:
        values = (
            np.linspace(-1.0, 2.0, count) if exponent else np.linspace(0.5, 9.0, count)
        )
    return values.astype(dtype).reshape(shape)


def _power_as(lib, base, exponent, dtype):
    """``power(base, exponent, dtype=dtype)``."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return lib.power(base, exponent, dtype=dtype)


@pytest.mark.parametrize("base_dtype", _DTYPES)
@pytest.mark.parametrize("exponent_dtype", _DTYPES)
def test_power_of_two_dtypes_matches_numpy(base_dtype, exponent_dtype):
    """Each array is read at its own dtype; the result has NumPy's
    promotion of the two."""
    if base_dtype is np.bool_ and exponent_dtype is np.bool_:
        pytest.skip("two bools give int8 in NumPy")
    base = _power_source(base_dtype, (2, 20, 3), exponent=False)
    for exponent_shape in ((2, 20, 3), (3,)):
        exponent = _power_source(exponent_dtype, exponent_shape, exponent=True)
        got = _power(mu, mu.Array(base), mu.Array(exponent))
        want = _power(np, base, exponent)
        assert got.dtype == want.dtype
        rtol = 1e-3 if want.dtype == np.float16 else 1e-6
        np.testing.assert_allclose(got.realize(), want, rtol=rtol, atol=0)


def test_power_of_two_integer_dtypes_wraps():
    """``255 ** 3`` and ``3 ** 11`` wrap in uint16, the promoted dtype."""
    base = np.array([255, 3, 2], dtype=np.uint8)
    exponent = np.array([3, 11, 15], dtype=np.uint16)
    got = _power(mu, mu.Array(base), mu.Array(exponent))
    want = _power(np, base, exponent)
    assert got.dtype == want.dtype == np.uint16
    np.testing.assert_array_equal(got.realize(), want)


def test_power_dtype_matches_numpy():
    u8 = _power_source(np.uint8, (2, 20), exponent=False)
    f16 = _power_source(np.float16, (2, 20), exponent=True)
    boolean = _power_source(np.bool_, (2, 20), exponent=True)
    cases = (
        (u8, u8, np.float32),
        (u8, f16, np.float32),
        (u8, boolean, np.uint16),
        (boolean, boolean, np.uint8),
    )
    for base, exponent, dtype in cases:
        got = _power_as(mu, mu.Array(base), mu.Array(exponent), dtype)
        want = _power_as(np, base, exponent, dtype)
        assert got.dtype == want.dtype == dtype
        np.testing.assert_allclose(got.realize(), want, rtol=1e-6, atol=0)
    got_constant = _power_as(mu, mu.Array(u8), 2, np.float32)
    want_constant = _power_as(np, u8, 2, np.float32)
    assert got_constant.dtype == want_constant.dtype
    np.testing.assert_allclose(got_constant.realize(), want_constant, rtol=1e-6)


def test_power_float_to_integer_dtype_raises_numpys_type_error():
    f32 = _power_source(np.float32, (2, 20), exponent=False)
    with pytest.raises(TypeError):
        _power_as(mu, mu.Array(f32), mu.Array(f32), np.uint8)
    with pytest.raises(TypeError):
        _power_as(np, f32, f32, np.uint8)


def test_power_with_a_modulus_is_not_implemented():
    src = mu.Array(np.arange(4, dtype=np.uint8))
    with pytest.raises(NotImplementedError):
        pow(src, 2, 3)
