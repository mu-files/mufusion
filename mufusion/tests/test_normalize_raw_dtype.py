"""``mu.cfa_normalize_raw`` and ``mu.rgb_normalize_raw`` with ``dtype``.

The reference is the catalog's definition, (x - black) / (white - black)
clamped to [0, 1], computed in float64. A uint16 or float16 result of a
uint16 image may run at that dtype's depth on the core engine; its
docstring gives the bounds the tests hold.
"""

from __future__ import annotations

import numpy as np
import pytest

import mufusion as mu

# A 14-bit CFA whose black has a fraction in two of its four phases.
_CFA_ATTRS = {
    "black_level": [1024.0, 1023.5, 1027.25, 1020.0],
    "black_repeat_rows": 2,
    "black_repeat_cols": 2,
    "white_level": [16383.0],
}

# Three channels with ranges of different sizes.
_RGB_ATTRS = {
    "black_level": [512.0, 600.25, 700.0],
    "black_repeat_rows": 1,
    "black_repeat_cols": 1,
    "white_level": [65535.0, 60000.0, 16383.0],
}


def _image(shape) -> np.ndarray:
    """Every uint16 code, then random ones, in ``shape``."""
    size = int(np.prod(shape))
    codes = np.arange(size, dtype=np.int64) % 65536
    rng = np.random.default_rng(7)
    codes[65536:] = rng.integers(0, 65536, max(size - 65536, 0))
    return codes.astype(np.uint16).reshape(shape)


def _exact(src: np.ndarray, attrs) -> np.ndarray:
    """The catalog's result in float64, for a CFA or an RGB image."""
    black = np.asarray(attrs["black_level"], dtype=np.float64)
    white = np.asarray(attrs["white_level"], dtype=np.float64)
    if src.ndim == 3:
        levels_black = black.reshape(1, 1, 3)
        levels_white = np.resize(white, 3).reshape(1, 1, 3)
    else:
        rows, cols = src.shape
        pattern = black.reshape(2, 2)
        levels_black = np.tile(pattern, (rows // 2, cols // 2))
        levels_white = white[0]
    return np.clip((src - levels_black) / (levels_white - levels_black), 0.0, 1.0)


_CASES = [
    pytest.param("cfa_normalize_raw", (512, 256), _CFA_ATTRS, id="cfa"),
    pytest.param("rgb_normalize_raw", (256, 96, 3), _RGB_ATTRS, id="rgb"),
]


@pytest.mark.parametrize("op_name, shape, attrs", _CASES)
@pytest.mark.parametrize("dtype", [None, np.uint16, np.float16, np.float32, "uint16"])
def test_the_result_has_the_dtype(op_name, shape, attrs, dtype):
    src = _image(shape)
    out = getattr(mu, op_name)(mu.Array(src), dtype=dtype, **attrs)
    want = np.dtype(np.float32 if dtype is None else dtype)
    assert out.dtype == want
    assert out.realize().dtype == want


@pytest.mark.parametrize("op_name, shape, attrs", _CASES)
def test_a_uint16_result_is_within_two_codes(op_name, shape, attrs):
    src = _image(shape)
    got = getattr(mu, op_name)(mu.Array(src), dtype=np.uint16, **attrs).realize()
    error = np.abs(got.astype(np.float64) - _exact(src, attrs) * 65535.0)
    assert error.max() <= 2.0


@pytest.mark.parametrize("op_name, shape, attrs", _CASES)
def test_a_float16_result_is_within_three_roundings(op_name, shape, attrs):
    src = _image(shape)
    exact = _exact(src, attrs)
    got = getattr(mu, op_name)(mu.Array(src), dtype=np.float16, **attrs).realize()
    error = np.abs(got.astype(np.float64) - exact)
    # Three roundings to 11 significant bits of a value no larger than
    # the sample's distance from the whole part of its black, which is
    # within one code of the exact value, and half of float16's smallest
    # step.
    black = np.asarray(attrs["black_level"], dtype=np.float64)
    one_code = 1.0 / (np.asarray(attrs["white_level"]).min() - black.max())
    bound = 3 * 2.0**-11 * (exact + one_code) + 2.0**-25
    assert np.all(error <= bound)


@pytest.mark.parametrize("op_name, shape, attrs", _CASES)
def test_a_float32_result_is_the_definition(op_name, shape, attrs):
    src = _image(shape)
    got = getattr(mu, op_name)(mu.Array(src), **attrs).realize()
    np.testing.assert_allclose(got, _exact(src, attrs), rtol=0, atol=1e-6)


@pytest.mark.parametrize("op_name, shape, attrs", _CASES)
def test_precision_high_rounds_the_float32_result_to_uint16(op_name, shape, attrs):
    src = _image(shape)
    got = getattr(mu, op_name)(
        mu.Array(src), dtype=np.uint16, precision="high", **attrs
    ).realize()
    error = np.abs(got.astype(np.float64) - _exact(src, attrs) * 65535.0)
    # Half a code for the rounding, and the float32 math's error on a
    # value of at most 65535.
    assert error.max() <= 0.5 + 65535.0 * 2.0**-21


@pytest.mark.parametrize("op_name, shape, attrs", _CASES)
def test_precision_high_rounds_the_float32_result_to_float16(op_name, shape, attrs):
    src = _image(shape)
    exact = _exact(src, attrs)
    got = getattr(mu, op_name)(
        mu.Array(src), dtype=np.float16, precision="high", **attrs
    ).realize()
    error = np.abs(got.astype(np.float64) - exact)
    # One rounding to 11 significant bits, half of float16's smallest
    # step, and the float32 math's error.
    assert np.all(error <= 2.0**-11 * exact + 2.0**-25 + 2.0**-21 * exact)


@pytest.mark.parametrize("dtype", [np.uint16, np.float16, np.float32])
def test_a_linearization_table_reads_through_the_table(dtype):
    table = np.minimum(np.arange(4096) ** 2 // 256, 65535).astype(np.int32)
    attrs = {
        "black_level": [64.0, 100.5, 0.0],
        "black_repeat_rows": 1,
        "black_repeat_cols": 1,
        "white_level": [60000.0, 50000.0, 65535.0],
        "linearization_table": table,
    }
    src = _image((64, 64, 3)) % 5000
    linear = table[np.minimum(src, table.size - 1)].astype(np.float64)
    exact = _exact(linear, attrs)
    got = mu.rgb_normalize_raw(mu.Array(src), dtype=dtype, **attrs).realize()
    if dtype is np.uint16:
        want = np.rint(exact * 65535.0)
        assert np.abs(got.astype(np.float64) - want).max() <= 1.0
    else:
        np.testing.assert_allclose(got, exact, rtol=2.0**-11, atol=1e-6)


@pytest.mark.parametrize("dtype", [np.uint8, np.int32, np.float64, bool])
def test_a_dtype_the_op_does_not_define_raises(dtype):
    src = mu.Array(_image((4, 4)))
    with pytest.raises(TypeError, match="uint16, float16 or float32"):
        mu.cfa_normalize_raw(src, dtype=dtype, **_CFA_ATTRS)
