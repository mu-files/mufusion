"""The arithmetic ops between two arrays of different dtypes: one node,
NumPy's result dtype, and NumPy's values with integer results saturated."""

from __future__ import annotations

import numpy as np
import pytest

import mufusion as mu
from mufusion._engines.ops import Op

_DTYPES = (np.uint8, np.uint16, np.float16, np.float32)
_NAMES = (
    "add",
    "subtract",
    "multiply",
    "divide",
    "floor_divide",
    "minimum",
    "maximum",
    "hypot",
)
# The second array's shapes: the first's, one pixel, and one channel.
_SECOND_SHAPES = ((5, 70, 3), (1, 1, 3), (5, 70, 1))


def _values(shape, dtype, low):
    """Whole numbers from ``low`` to 255, which every dtype holds."""
    count = int(np.prod(shape))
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
    first = _values((5, 70, 3), first_dtype, 0)
    second = _values(second_shape, second_dtype, 1)
    got = _apply(mu, name, mu.Array(first), mu.Array(second))
    want = _expected(name, first, second)
    assert got.dtype == want.dtype
    rtol = {"f2": 1e-3, "f4": 1e-6}.get(want.dtype.str[1:], 0)
    np.testing.assert_allclose(got.realize(), want, rtol=rtol, atol=0)


@pytest.mark.parametrize("name", _NAMES)
def test_a_mixed_pair_is_one_node_on_the_arrays_given(name):
    first = mu.Array(_values((5, 70, 3), np.uint8, 0))
    second = mu.Array(_values((5, 70, 3), np.float32, 1))
    got = _apply(mu, name, first, second)
    assert got._node.op is Op[name]
    node_first, node_second = got._node.inputs
    assert node_first is first and node_second is second
