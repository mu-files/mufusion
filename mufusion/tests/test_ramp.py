"""arange and linspace, and the indexes that turn (N, C) into an image."""

import numpy as np
import pytest

import mufusion as mu
from mufusion._array import Array

C0 = np.array([0.0, 0.0, 0.2], dtype=np.float32)
C1 = np.array([1.0, 0.5, 0.0], dtype=np.float32)


def _assert_ramp_close(got, ref):
    """The ramp computes in float32, so allow a few rounding steps of the
    largest sample. An integer dtype can floor one lower than NumPy's."""
    ref = np.asarray(ref)
    assert got.shape == ref.shape
    assert got.dtype == ref.dtype
    if np.issubdtype(got.dtype, np.integer):
        atol = 1.0
    else:
        scale = max(1.0, float(np.max(np.abs(ref.astype(np.float64)))))
        atol = 4 * float(np.finfo(got.dtype).eps) * scale
    np.testing.assert_allclose(
        got.astype(np.float64), ref.astype(np.float64), rtol=0, atol=atol
    )


def _numpy_arange(*args):
    """NumPy's float64 arange, stored as float32 like ``mu.arange``."""
    return np.arange(*args).astype(np.float32)


def _arange_float32(lib, *args):
    """``lib.arange(*args)`` as float32."""
    return lib.arange(*args, dtype=np.float32)


@pytest.mark.parametrize("args", ((5,), (2, 8), (5, 0, -1), (np.uint8(5),)))
def test_arange_of_integers_as_float32_is_numpy_s(args):
    got = _arange_float32(mu, *args).realize()
    want = _arange_float32(np, *args)
    assert got.dtype == want.dtype
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("args", ((5,), (2, 8), (5, 0, -1), (np.uint8(5),)))
def test_arange_of_integers_with_no_dtype_is_not_implemented(args):
    """NumPy's result is int64, which mu does not store."""
    assert np.arange(*args).dtype == np.int64
    with pytest.raises(NotImplementedError, match="dtype=np.float32"):
        mu.arange(*args)


def test_arange_with_a_float_argument_is_float32():
    """NumPy's result is float64, which mu gives as float32."""
    assert np.arange(0, 5, 0.5).dtype == np.float64
    assert mu.arange(0, 5, 0.5).dtype == np.float32
    assert mu.arange(np.float16(5)).dtype == np.float32


def test_arange_float_step():
    _assert_ramp_close(mu.arange(0, 1, 0.3).realize(), _numpy_arange(0, 1, 0.3))


def test_arange_length_is_numpy_ceil_rule():
    got = mu.arange(1, 1.3, 0.1).realize()
    assert got.shape == np.arange(1, 1.3, 0.1).shape == (4,)
    _assert_ramp_close(got, _numpy_arange(1, 1.3, 0.1))


def test_arange_matches_numpy_over_many_ranges():
    rng = np.random.default_rng(7)
    for _ in range(200):
        start = float(rng.uniform(-10, 10))
        step = float(rng.choice([-1, 1]) * rng.uniform(0.01, 2))
        stop = start + step * float(rng.uniform(1, 300))
        got = mu.arange(start, stop, step).realize()
        _assert_ramp_close(got, _numpy_arange(start, stop, step))


def test_arange_float16_matches_numpy():
    got = mu.arange(-3, 40, 0.37, dtype="float16").realize()
    _assert_ramp_close(got, np.arange(-3, 40, 0.37, dtype=np.float16))


def test_arange_integer_dtypes_fill_like_numpy():
    for args in ((0, 250, 10.7), (3.9, 200, 7.2), (200, 3, -9.5)):
        for dtype in (np.uint8, np.uint16):
            got = mu.arange(*args, dtype=dtype.__name__).realize()
            np.testing.assert_array_equal(got, np.arange(*args, dtype=dtype))


def test_arange_rejects_zero_step_and_a_list_and_complex():
    with pytest.raises(ZeroDivisionError):
        mu.arange(0, 1, 0)
    with pytest.raises(TypeError):
        mu.arange([0, 1, 2])
    with pytest.raises(TypeError):
        mu.arange(1j, dtype=np.float32)


def test_arange_of_a_complex_number_with_no_dtype_is_not_implemented():
    """NumPy's result is complex, which mu does not store."""
    assert np.arange(1j).dtype.kind == "c"
    with pytest.raises(NotImplementedError):
        mu.arange(1j)


@pytest.mark.parametrize("args", ((True,), (True, 5), (0, 5, True)))
def test_arange_takes_a_bool_as_numpy_does(args):
    got = _arange_float32(mu, *args).realize()
    np.testing.assert_array_equal(got, _arange_float32(np, *args))
    with pytest.raises(NotImplementedError):
        mu.arange(*args)


def test_linspace_scalar_endpoint():
    got = mu.linspace(0, 1, 5).realize()
    assert got.shape == (5,)
    _assert_ramp_close(got, np.linspace(0, 1, 5, dtype=np.float32))
    assert got[-1] == np.float32(1)


def test_linspace_matches_numpy_over_many_ranges():
    rng = np.random.default_rng(11)
    for _ in range(200):
        start, stop = (float(value) for value in rng.uniform(-10, 10, 2))
        num = int(rng.integers(2, 300))
        endpoint = bool(rng.integers(0, 2))
        got = mu.linspace(start, stop, num, endpoint=endpoint).realize()
        ref = np.linspace(start, stop, num, endpoint=endpoint, dtype=np.float32)
        _assert_ramp_close(got, ref)


def test_linspace_matches_numpy_for_float32_inputs():
    rng = np.random.default_rng(13)
    for _ in range(200):
        start = rng.uniform(-10, 10, 3).astype(np.float32)
        stop = rng.uniform(-10, 10, 3).astype(np.float32)
        num = int(rng.integers(2, 300))
        endpoint = bool(rng.integers(0, 2))
        got = mu.linspace(start, stop, num, endpoint=endpoint).realize()
        _assert_ramp_close(got, np.linspace(start, stop, num, endpoint=endpoint))


def test_linspace_excludes_the_endpoint_and_num_one_is_start():
    got = mu.linspace(0, 1, 5, endpoint=False).realize()
    ref = np.linspace(0, 1, 5, endpoint=False, dtype=np.float32)
    _assert_ramp_close(got, ref)
    assert got[-1] != np.float32(1)
    one = mu.linspace(0.25, 1, 1).realize()
    assert one.shape == (1,)
    assert one[0] == np.float32(0.25)


def test_linspace_integer_dtypes_floor_like_numpy():
    for dtype in (np.uint8, np.uint16):
        got = mu.linspace(0, 200, 7, dtype=dtype.__name__).realize()
        _assert_ramp_close(got, np.linspace(0, 200, 7, dtype=dtype))


def test_linspace_colors_match_numpy_and_the_image_indexes():
    got = mu.linspace(C0, C1, 4).realize()
    ref = np.linspace(C0, C1, 4, dtype=np.float32)
    assert got.shape == (4, 3)
    _assert_ramp_close(got, ref)
    assert np.all(got[-1] == C1)

    row = mu.linspace(C0, C1, 6)[None, ...]
    assert row.shape == (1, 6, 3)
    _assert_ramp_close(
        row.realize(), np.linspace(C0, C1, 6, dtype=np.float32)[None, ...]
    )
    column = mu.linspace(C0, C1, 5)[:, None, :]
    assert column.shape == (5, 1, 3)
    _assert_ramp_close(
        column.realize(), np.linspace(C0, C1, 5, dtype=np.float32)[:, None, :]
    )


def test_linspace_broadcasts_a_scalar_and_keeps_a_length_one_sequence():
    got = mu.linspace(0, C1, 4).realize()
    _assert_ramp_close(got, np.linspace(0, C1, 4, dtype=np.float32))
    seq = mu.linspace([0.0], [1.0], 5).realize()
    assert seq.shape == (5, 1)
    _assert_ramp_close(seq, np.linspace([0.0], [1.0], 5, dtype=np.float32))


def test_linspace_rejects_axis_rank_and_a_negative_count():
    with pytest.raises(ValueError, match="axis"):
        mu.linspace(0, 1, 4, axis=-1)
    with pytest.raises(ValueError, match="1D"):
        mu.linspace([[0, 1]], [[1, 2]], 3)
    for lib in (np, mu):
        with pytest.raises(ValueError, match="non-negative"):
            lib.linspace(0, 1, -1)


@pytest.mark.parametrize(
    "call",
    [
        lambda lib: lib.arange(5, 0, dtype=np.float32),
        lambda lib: lib.arange(0, 5, -1, dtype=np.float32),
        lambda lib: lib.linspace(0, 1, 0),
        lambda lib: lib.linspace([0, 1], [1, 2], 0),
        lambda lib: lib.linspace(0, 1, 0, endpoint=False),
    ],
)
def test_an_empty_ramp_matches_numpy(call):
    assert call(mu).realize().shape == call(np).shape


def test_inserted_axis_on_a_concrete_array_matches_numpy():
    src = np.arange(12, dtype=np.float32).reshape(3, 4)
    bound = Array(src)
    np.testing.assert_array_equal(bound[None, ...].realize(), src[None, ...])
    np.testing.assert_array_equal(bound[:, None, :].realize(), src[:, None, :])
    np.testing.assert_array_equal(bound[None, 1:].realize(), src[None, 1:])
