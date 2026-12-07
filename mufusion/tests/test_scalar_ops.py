"""+, -, *, / between an Array and a number or a per-channel constant."""

from __future__ import annotations

import operator

import numpy as np
import pytest

import mufusion as mu
from mufusion._engines.ops import Op

_OPS = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "div": operator.truediv,
}


def _saturate(values: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Round to nearest, a half to even, and clamp to ``dtype``'s range, as
    the integer kernels do."""
    top = np.iinfo(dtype).max
    return np.clip(np.rint(values), 0, top).astype(dtype)


def _source(dtype: str) -> np.ndarray:
    rng = np.random.default_rng(7)
    if dtype == "uint8":
        return rng.integers(0, 256, (5, 9)).astype(np.uint8)
    if dtype == "uint16":
        return rng.integers(0, 65536, (5, 9)).astype(np.uint16)
    return rng.uniform(-2.0, 2.0, (5, 9)).astype(dtype)


def _check(got: mu.Array, want: np.ndarray) -> None:
    """``got`` has ``want``'s dtype and values, a division's included."""
    assert got.dtype == want.dtype
    np.testing.assert_array_equal(np.asarray(got), want)


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "float16", "float32"])
@pytest.mark.parametrize("name", list(_OPS))
@pytest.mark.parametrize("reflected", [False, True])
def test_a_float_constant_matches_numpy(dtype, name, reflected):
    src = _source(dtype)
    fn = _OPS[name]
    const = 0.75
    if reflected:
        got = fn(const, mu.Array(src))
        want = fn(const, src)
    else:
        got = fn(mu.Array(src), const)
        want = fn(src, const)
    if dtype in ("uint8", "uint16"):
        f32 = src.astype(np.float32)
        want = fn(np.float32(const), f32) if reflected else fn(f32, np.float32(const))
    _check(got, want)


_FLOAT16_OPS = {
    **_OPS,
    "floordiv": operator.floordiv,
    "minimum": np.minimum,
    "maximum": np.maximum,
}


@pytest.mark.parametrize("name", list(_FLOAT16_OPS))
@pytest.mark.parametrize("reflected", [False, True])
@pytest.mark.parametrize("const", [0.1, 1 / 3, 2.2e-5])
def test_a_float16_array_rounds_a_constant_to_float16_as_numpy_does(
    name, reflected, const
):
    """NumPy casts a Python float beside a float16 array to float16, so
    ``x / 0.1`` divides by 0.0999755859375."""
    src = np.random.default_rng(3).uniform(-4.0, 4.0, (8, 41, 3)).astype(np.float16)
    fn = _FLOAT16_OPS[name]
    if reflected:
        got = fn(const, mu.Array(src))
        want = fn(const, src)
    else:
        got = fn(mu.Array(src), const)
        want = fn(src, const)
    _check(got, want)


@pytest.mark.parametrize("dtype", ["uint8", "uint16"])
@pytest.mark.parametrize("name", ["add", "sub", "mul"])
@pytest.mark.parametrize("reflected", [False, True])
def test_an_int_constant_keeps_the_integer_dtype_and_saturates(dtype, name, reflected):
    src = _source(dtype)
    fn = _OPS[name]
    const = 3
    got = fn(const, mu.Array(src)) if reflected else fn(mu.Array(src), const)
    f32 = src.astype(np.float32)
    exact = fn(np.float32(const), f32) if reflected else fn(f32, np.float32(const))
    _check(got, _saturate(exact, np.dtype(dtype)))


@pytest.mark.parametrize("dtype", ["uint8", "uint16"])
def test_integer_division_gives_float32(dtype):
    src = _source(dtype) + 1
    got = mu.Array(src) / 3
    _check(got, src.astype(np.float32) / np.float32(3))
    got = 3 / mu.Array(src)
    _check(got, np.float32(3) / src.astype(np.float32))


@pytest.mark.parametrize("dtype", ["uint8", "uint16"])
@pytest.mark.parametrize("const", [3, 0.75])
def test_integer_division_reads_the_integers_and_writes_float32(dtype, const):
    got = mu.Array(_source(dtype)) / const
    assert got._node.op is Op.divide
    assert got.dtype == np.float32
    array, constant = got._node.inputs
    assert array.dtype == np.dtype(dtype)
    assert constant.dtype == np.float32


def test_uint8_results_saturate_at_both_ends():
    src = np.array([[10, 200]], dtype=np.uint8)
    _check(mu.Array(src) - 5, np.array([[5, 195]], dtype=np.uint8))
    _check(mu.Array(src) - 20, np.array([[0, 180]], dtype=np.uint8))
    _check(mu.Array(src) * 2, np.array([[20, 255]], dtype=np.uint8))
    _check(100 - mu.Array(src), np.array([[90, 0]], dtype=np.uint8))


def test_a_value_per_channel_scales_each_channel_of_a_packed_array():
    src = np.random.default_rng(1).uniform(0, 1, (4, 6, 3)).astype(np.float32)
    gains = [1.0, 1.5, 2.5]
    _check(mu.Array(src) * gains, src * np.float32(gains))
    _check(mu.Array(src) - np.array(gains), src - np.float32(gains))


def test_an_int_list_on_a_uint8_array_is_not_stored():
    """NumPy reads the list as int64, and its result is int64."""
    src = np.full((2, 2, 3), 250, dtype=np.uint8)
    with pytest.raises(NotImplementedError, match="dtype=np.uint8"):
        mu.Array(src) + [1, 2, 10]


def test_a_uint8_list_on_a_uint8_array_keeps_uint8():
    src = np.full((2, 2, 3), 250, dtype=np.uint8)
    got = mu.Array(src) + np.uint8([1, 2, 10])
    want = np.broadcast_to(np.array([251, 252, 255], dtype=np.uint8), (2, 2, 3))
    _check(got, want)


@pytest.mark.parametrize("dtype", ["uint8", "float32"])
def test_a_value_per_channel_scales_each_channel_of_a_chw_array(dtype):
    chw = (np.arange(3 * 4 * 5) % 50).reshape(3, 4, 5).astype(dtype)
    gains = np.array([1, 2, 3], dtype=dtype).reshape(3, 1, 1)
    got = mu.Array(chw, channel_axis=0) * gains
    assert got.meta.channel_axis == 0
    if dtype == "uint8":
        want = _saturate(chw.astype(np.float32) * gains, np.dtype(dtype))
    else:
        want = chw * gains
    _check(got, want)


def _operator_chain(image):
    """``(2 - image * gains) / 4 + 1``. The constants are float32, so NumPy
    does not promote the chain to float64."""
    gains = np.float32([0.5, 1.0, 2.0])
    return (np.float32(2.0) - image * gains) / np.float32(4.0) + np.float32(1.0)


def test_a_lazy_chain_of_operators_matches_numpy():
    src = np.random.default_rng(2).uniform(0, 1, (6, 8, 3)).astype(np.float32)
    _check(_operator_chain(mu.Array(src)), _operator_chain(src))


def test_a_constant_of_strings_is_rejected():
    arr = mu.Array(np.zeros((4, 6), dtype=np.float32))
    with pytest.raises(TypeError, match="expected a number"):
        arr + "a"
