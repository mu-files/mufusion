"""+, -, *, / between two arrays, with NumPy broadcasting and dtype promotion."""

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
_DTYPES = ["uint8", "uint16", "float16", "float32"]


def _source(dtype: str, shape: tuple[int, ...], seed: int) -> np.ndarray:
    """Values away from zero, so a division stays finite."""
    rng = np.random.default_rng(seed)
    if dtype == "uint8":
        return rng.integers(1, 256, shape).astype(np.uint8)
    if dtype == "uint16":
        return rng.integers(1, 65536, shape).astype(np.uint16)
    return rng.uniform(0.25, 2.0, shape).astype(dtype)


def _expected(fn, first: np.ndarray, second: np.ndarray, divide: bool) -> np.ndarray:
    """NumPy's result, except that integer results saturate and integer
    division is float32."""
    dtype = np.result_type(first, second)
    if dtype.kind == "f":
        return fn(first.astype(dtype), second.astype(dtype))
    exact = fn(first.astype(np.float32), second.astype(np.float32))
    if divide:
        return exact
    top = np.iinfo(dtype).max
    return np.clip(np.floor(exact + np.float32(0.5)), 0, top).astype(dtype)


def _check(got: mu.Array, want: np.ndarray) -> None:
    """``got`` has ``want``'s dtype, shape and values, a division's included."""
    assert got.dtype == want.dtype
    assert got.shape == want.shape
    np.testing.assert_array_equal(np.asarray(got), want)


@pytest.mark.parametrize("second_dtype", _DTYPES)
@pytest.mark.parametrize("first_dtype", _DTYPES)
@pytest.mark.parametrize("name", list(_OPS))
def test_each_operator_matches_numpy_for_every_dtype_pair(
    name, first_dtype, second_dtype
):
    first = _source(first_dtype, (4, 9, 3), 1)
    second = _source(second_dtype, (4, 9, 3), 2)
    fn = _OPS[name]
    got = fn(mu.Array(first), mu.Array(second))
    _check(got, _expected(fn, first, second, name == "div"))


@pytest.mark.parametrize("second_channels", ["full", 1, "one sample"])
@pytest.mark.parametrize("channels", [3, 4])
@pytest.mark.parametrize("dtype", ["uint8", "uint16"])
@pytest.mark.parametrize("name", ["add", "sub", "mul"])
def test_integer_results_saturate_on_rows_wider_than_a_vector(
    name, dtype, channels, second_channels
):
    """Rows of 40 pixels, with second values that keep some results in
    range and saturate others."""
    rng = np.random.default_rng(3)
    top = np.iinfo(dtype).max
    first = rng.integers(0, top + 1, (3, 40, channels)).astype(dtype)
    second_shape = {"full": first.shape, 1: (3, 40, 1), "one sample": (1, 1, 1)}[
        second_channels
    ]
    second = rng.choice([0, 1, 2, 3, top // 2, top], second_shape).astype(dtype)
    fn = _OPS[name]
    _check(fn(mu.Array(first), mu.Array(second)), _expected(fn, first, second, False))
    _check(fn(mu.Array(second), mu.Array(first)), _expected(fn, second, first, False))


@pytest.mark.parametrize("value", [0, 3, 200])
@pytest.mark.parametrize("dtype", ["uint8", "uint16"])
@pytest.mark.parametrize("name", ["add", "sub", "mul"])
def test_integer_constants_saturate_on_rows_wider_than_a_vector(name, dtype, value):
    rng = np.random.default_rng(4)
    first = rng.integers(0, np.iinfo(dtype).max + 1, (3, 40, 3)).astype(dtype)
    constant = np.asarray(value, dtype=dtype)
    fn = _OPS[name]
    _check(fn(mu.Array(first), value), _expected(fn, first, constant, False))
    _check(fn(value, mu.Array(first)), _expected(fn, constant, first, False))


_BROADCAST_SHAPES = [
    ((5, 7), (1, 7)),
    ((5, 7), (5, 1)),
    ((5, 7), (1, 1)),
    ((5, 7), (7,)),
    ((1, 7), (5, 1)),
    ((5, 7, 3), (5, 7, 1)),
    ((5, 7, 3), (7, 3)),
    ((5, 1, 3), (1, 7, 1)),
]


@pytest.mark.parametrize("first_shape,second_shape", _BROADCAST_SHAPES)
@pytest.mark.parametrize("name", list(_OPS))
def test_broadcast_shapes_match_numpy(name, first_shape, second_shape):
    fn = _OPS[name]
    first = _source("float32", first_shape, 3)
    second = _source("float32", second_shape, 4)
    _check(fn(mu.Array(first), mu.Array(second)), fn(first, second))
    _check(fn(mu.Array(second), mu.Array(first)), fn(second, first))


@pytest.mark.parametrize("name", list(_OPS))
def test_an_ndarray_on_either_side_stays_lazy(name):
    fn = _OPS[name]
    arr = _source("float32", (5, 7), 5)
    other = _source("float32", (5, 7), 6)
    for got, want in [
        (fn(mu.Array(arr), other), fn(arr, other)),
        (fn(other, mu.Array(arr)), fn(other, arr)),
    ]:
        assert isinstance(got, mu.Array)
        _check(got, want)


def test_an_int64_ndarray_on_a_uint8_array_is_not_stored():
    """NumPy's result is int64."""
    arr = np.full((2, 3), 250, dtype=np.uint8)
    with pytest.raises(NotImplementedError, match="dtype=np.uint8"):
        mu.Array(arr) + np.array([[1, 2, 10], [0, 5, 6]])


def test_a_uint8_ndarray_keeps_a_uint8_array_uint8():
    arr = np.full((2, 3), 250, dtype=np.uint8)
    got = mu.Array(arr) + np.array([[1, 2, 10], [0, 5, 6]], dtype=np.uint8)
    _check(got, np.array([[251, 252, 255], [250, 255, 255]], dtype=np.uint8))


def test_a_float_ndarray_makes_a_uint8_array_float32():
    arr = np.full((2, 3), 10, dtype=np.uint8)
    other = np.arange(6, dtype=np.float64).reshape(2, 3) / 4
    _check(mu.Array(arr) * other, arr.astype(np.float32) * other.astype(np.float32))


def test_a_constant_is_an_input_of_the_array_op():
    """A constant is a source of the result dtype that the array op reads
    as its other input: one value per channel is one pixel."""
    arr = mu.Array(np.ones((4, 5, 3), dtype=np.float32))
    for got, shape in (
        (arr * [1.0, 1.5, 2.5], (1, 1, 3)),
        (arr * np.ones((4, 5, 1)), (4, 5, 1)),
    ):
        assert got._node.op is Op.multiply
        first, second = got._node.inputs
        assert first is arr
        assert second.shape == shape and second.dtype == np.float32
        assert second._node is None


def test_chw_arrays_broadcast_per_channel():
    chw = _source("float32", (3, 4, 5), 7)
    rows = _source("float32", (3, 4, 1), 8)
    got = mu.Array(chw, channel_axis=0) * mu.Array(rows, channel_axis=0)
    assert got.meta.channel_axis == 0
    _check(got, chw * rows)
    mono = _source("float32", (4, 5), 9)
    _check(mu.Array(chw, channel_axis=0) - mu.Array(mono), chw - mono)


def test_arrays_read_differently_by_the_engine_are_not_supported_yet():
    chw = _source("float32", (3, 4, 5), 7)
    with pytest.raises(NotImplementedError, match="channel_axis"):
        mu.Array(chw, channel_axis=0) + mu.Array(chw)


def test_sparse_meshgrid_sum_builds_no_full_grid():
    x, y = mu.meshgrid(mu.linspace(-1.0, 1.0, 7), mu.linspace(0.0, 2.0, 4), sparse=True)
    got = x + y
    assert got._node.op is Op.add
    assert [inp.shape for inp in got._node.inputs] == [(1, 7), (4, 1)]
    _check(got, np.asarray(x) + np.asarray(y))


def _vignette(lib, height, width):
    """Squared distance from the center, from ``lib.meshgrid`` and ``lib.arange``."""
    cx = np.float32((width - 1) / 2)
    cy = np.float32((height - 1) / 2)
    x, y = lib.meshgrid(
        lib.arange(width, dtype=np.float32),
        lib.arange(height, dtype=np.float32),
    )
    return (x - cx) * (x - cx) + (y - cy) * (y - cy)


def test_vignette_matches_numpy():
    _check(_vignette(mu, 6, 9), _vignette(np, 6, 9))


def test_shapes_that_do_not_broadcast_raise():
    with pytest.raises(ValueError):
        mu.Array(np.zeros((4, 5), np.float32)) + mu.Array(np.zeros((3, 5), np.float32))


@pytest.mark.parametrize(
    "fn,op",
    [(mu.add, operator.add), (mu.subtract, operator.sub), (mu.multiply, operator.mul)],
)
def test_numpy_function_names(fn, op):
    first = _source("float32", (3, 4), 10)
    second = _source("float32", (1, 4), 11)
    _check(fn(mu.Array(first), second), op(first, second))
    _check(fn(first, mu.Array(second)), op(first, second))
    _check(fn(mu.Array(first), 2.0), op(first, np.float32(2.0)))


def test_divide_function():
    first = _source("uint8", (3, 4), 12)
    second = _source("uint8", (3, 4), 13)
    got = mu.divide(mu.Array(first), mu.Array(second))
    _check(got, first.astype(np.float32) / second.astype(np.float32))


def _divided(lib, x1, x2):
    """``x1 / x2``."""
    del lib
    return x1 / x2


def test_a_float16_division_by_one_channel_of_small_divisors_matches_numpy():
    """Each quotient is in float16's range, though the reciprocal of each
    divisor is past it."""
    first = np.full((2, 21, 3), 1e-3, np.float16)
    second = np.linspace(1e-5, 1.4e-5, 42).astype(np.float16).reshape(2, 21, 1)
    want = _divided(np, first, second)
    assert np.isfinite(want).all()
    _check(_divided(mu, mu.Array(first), mu.Array(second)), want)


@pytest.mark.parametrize("dtype", ["uint8", "uint16"])
def test_integer_division_reads_the_integers_and_writes_float32(dtype):
    first = mu.Array(_source(dtype, (3, 4), 14))
    second = mu.Array(_source(dtype, (3, 4), 15))
    got = first / second
    assert got._node.op is Op.divide
    assert got.dtype == np.float32
    assert got.meta is not first.meta
    assert [inp.dtype for inp in got._node.inputs] == [np.dtype(dtype)] * 2


def test_a_same_shape_sum_keeps_the_input_meta(monkeypatch):
    """The result meta is the first input's, and its layout is not checked again."""

    def reject(meta):
        raise AssertionError(f"layout rechecked for shape {meta.shape}")

    monkeypatch.setattr("mufusion._engines.build.check_engine_layout", reject)
    cases = [
        (np.zeros((8, 8), np.float32), None),
        (np.zeros((3, 4, 5), np.float32), 0),
        (np.zeros((4, 5, 3), np.float32), -1),
        (np.zeros((2, 4, 5, 3), np.float32), 3),
    ]
    for pixels, axis in cases:
        kwargs = {} if axis is None else {"channel_axis": axis}
        x = mu.Array(pixels, **kwargs)
        y = mu.Array(pixels + np.float32(1), **kwargs)
        got = x + y
        assert got.meta is x.meta
        assert got._node.out_meta is x.meta
        assert got._node.op is Op.add


def test_a_same_shape_subtract_builds_the_node_directly(monkeypatch):
    """The shape and the dtype already agree, so the node is built without
    ``emit``'s general result rules."""

    def reject(*_args, **_kwargs):
        raise AssertionError("same-shape subtract went through emit")

    monkeypatch.setattr("mufusion._operands.emit", reject)
    x = mu.Array(np.arange(20, dtype=np.float32).reshape(4, 5))
    y = mu.Array(np.arange(20, dtype=np.float32).reshape(4, 5) + np.float32(1))
    got = x - y
    assert got.meta is x.meta
    assert got._node.op is Op.subtract
    assert got._node.inputs == (x, y)
    assert got._node.attrs is None
    np.testing.assert_array_equal(got.realize(), np.asarray(x) - np.asarray(y))


def test_a_same_shape_sum_does_not_apply_an_input_rule(monkeypatch):
    """``add`` has no channel count and is not an rgb or cfa op."""

    def reject(*_args, **_kwargs):
        raise AssertionError("add checked an input rule")

    monkeypatch.setattr("mufusion._engines.build._check_input", reject)
    x = mu.Array(np.zeros((8, 8), np.float32))
    y = mu.Array(np.ones((8, 8), np.float32))
    got = x + y
    assert got.meta is x.meta
    assert got._node.attrs is None


def test_a_transpose_onto_axis_1_raises_from_its_result_meta(monkeypatch):
    """The geometry computes the channel axis, and rejects axis 1 there."""

    def reject(*_args, **_kwargs):
        raise AssertionError("transpose checked an input rule")

    monkeypatch.setattr("mufusion._engines.build._check_input", reject)
    src = np.zeros((4, 5, 3), np.float32)
    with pytest.raises(NotImplementedError, match="channel_axis 1"):
        mu.transpose(mu.Array(src), (0, 2, 1))


def test_a_same_shape_sum_with_channels_on_axis_1_raises():
    pixels = np.ascontiguousarray(np.moveaxis(np.zeros((4, 5, 3), np.float32), -1, 1))
    x = mu.Array(pixels, channel_axis=1)
    y = mu.Array(pixels, channel_axis=1)
    with pytest.raises(NotImplementedError, match="channel_axis 1"):
        x + y


def test_a_same_shape_logical_and_of_bools_keeps_the_input_meta():
    x = mu.Array(np.ones((4, 4), np.bool_))
    y = mu.Array(np.ones((4, 4), np.bool_))
    assert mu.logical_and(x, y).meta is x.meta


def test_a_same_shape_logical_and_of_floats_writes_bool():
    x = mu.Array(np.ones((4, 4), np.float32))
    y = mu.Array(np.ones((4, 4), np.float32))
    got = mu.logical_and(x, y)
    assert got.dtype == np.dtype(np.bool_)
    assert got.meta is not x.meta
