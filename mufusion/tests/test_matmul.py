"""``x @ B`` between an Array and a small constant matrix."""

from __future__ import annotations

import numpy as np
import pytest

import mufusion as mu
from mufusion._engines.ops import Op


def _image(dtype: str, channels: int, shape: tuple[int, ...] = (5, 9)) -> np.ndarray:
    rng = np.random.default_rng(3)
    full_shape = shape + (channels,)
    if dtype == "uint8":
        return rng.integers(0, 256, full_shape).astype(np.uint8)
    if dtype == "uint16":
        return rng.integers(0, 65536, full_shape).astype(np.uint16)
    return rng.uniform(-2.0, 2.0, full_shape).astype(dtype)


def _matrix(input_channels: int, output_channels: int) -> np.ndarray:
    rng = np.random.default_rng(input_channels * 100 + output_channels)
    return rng.uniform(-1.0, 1.0, (input_channels, output_channels)).astype(np.float32)


def _check_close(got: mu.Array, want: np.ndarray) -> None:
    assert got.shape == want.shape
    assert got.dtype == want.dtype
    tolerance = 2e-3 if want.dtype == np.float16 else 1e-5
    np.testing.assert_allclose(
        np.asarray(got).astype(np.float32),
        want.astype(np.float32),
        rtol=tolerance,
        atol=tolerance,
    )


@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("shape", [(3, 3), (4, 4), (4, 3), (3, 1), (1, 3), (32, 32)])
def test_float_image_matches_numpy(dtype: str, shape: tuple[int, int]) -> None:
    image = _image(dtype, shape[0])
    matrix = _matrix(*shape).astype(dtype)
    _check_close(mu.Array(image) @ matrix, image @ matrix)


@pytest.mark.parametrize("dtype", ["uint8", "uint16"])
def test_integer_matrix_keeps_the_dtype_and_saturates(dtype: str) -> None:
    image = _image(dtype, 4)
    matrix = np.array([[1, 0, 0], [0, 2, 0], [0, 0, 1], [1, 1, 0]], dtype=dtype)
    want = image.astype(np.float32) @ matrix.astype(np.float32)
    want = np.clip(want, 0, np.iinfo(dtype).max).astype(dtype)
    got = mu.Array(image) @ matrix
    assert got.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(np.asarray(got), want)


_DTYPES = ["bool", "uint8", "uint16", "float16", "float32"]


def _times(lib, image, matrix):
    """``image @ matrix`` through ``lib.matmul``."""
    return lib.matmul(image, matrix)


def _small_values(dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    """Values of ``dtype`` whose 3-channel sums fit every result dtype."""
    rng = np.random.default_rng(len(shape))
    if dtype == "bool":
        return rng.integers(0, 2, shape).astype(bool)
    if dtype in ("uint8", "uint16"):
        return rng.integers(0, 8, shape).astype(dtype)
    return rng.uniform(0.0, 4.0, shape).astype(dtype)


@pytest.mark.parametrize("matrix_dtype", _DTYPES)
@pytest.mark.parametrize("image_dtype", _DTYPES[1:])
def test_the_result_dtype_is_numpys(image_dtype: str, matrix_dtype: str) -> None:
    image = _small_values(image_dtype, (5, 9, 3))
    matrix = _small_values(matrix_dtype, (3, 2))
    got = _times(mu, mu.Array(image), matrix)
    want = _times(np, image, matrix)
    _check_close(got, want)


@pytest.mark.parametrize("matrix_dtype", _DTYPES)
@pytest.mark.parametrize("image_dtype", _DTYPES[1:])
def test_the_matmul_reads_the_image_as_it_is(
    image_dtype: str, matrix_dtype: str
) -> None:
    image = mu.Array(_small_values(image_dtype, (5, 9, 3)))
    got = _times(mu, image, _small_values(matrix_dtype, (3, 2)))
    assert got._node.op is Op.matmul
    (pixels,) = got._node.inputs
    assert pixels.dtype == image.dtype


@pytest.mark.parametrize("image_dtype", _DTYPES[1:])
def test_a_float64_matrix_gives_float32(image_dtype: str) -> None:
    image = _small_values(image_dtype, (5, 9, 3))
    weights = [0.25, 0.5, 0.125]
    got = _times(mu, mu.Array(image), weights)
    want = _times(np, image, weights)
    assert want.dtype == np.float64
    _check_close(got, want.astype(np.float32))


@pytest.mark.parametrize(
    "matrix", [[[1, 0], [0, 1], [1, 1]], np.eye(3, 2, dtype=np.int32)]
)
def test_a_result_mu_does_not_store_is_not_implemented(matrix) -> None:
    image = _small_values("uint8", (5, 9, 3))
    assert _times(np, image, matrix).dtype.kind == "i"
    with pytest.raises(NotImplementedError, match="does not store"):
        _times(mu, mu.Array(image), matrix)


def test_a_bool_image_is_not_implemented() -> None:
    image = _small_values("bool", (5, 9, 3))
    with pytest.raises(NotImplementedError, match="bool array"):
        _times(mu, mu.Array(image), _matrix(3, 2))


# x @ M for BT.709 RGB to YCbCr without the chroma offset.
_YCBCR = np.array(
    [
        [0.2126, -0.114572, 0.5],
        [0.7152, -0.385428, -0.454153],
        [0.0722, 0.5, -0.045847],
    ],
    np.float32,
)


def _stored(want: np.ndarray, dtype: str) -> np.ndarray:
    """``want`` stored in ``dtype``: an integer rounded half away from zero
    and saturated."""
    if dtype in ("uint8", "uint16"):
        rounded = np.sign(want) * np.floor(np.abs(want) + 0.5)
        return np.clip(rounded, 0, np.iinfo(dtype).max).astype(dtype)
    return want.astype(dtype)


@pytest.mark.parametrize(
    ("dtype", "tolerance"),
    [("uint8", 1), ("uint16", 10), ("float16", 1e-2), ("float32", 1e-5)],
)
@pytest.mark.parametrize("matrix", [_YCBCR, _YCBCR[:, :1]], ids=["3x3", "3x1"])
def test_fast_keeps_the_image_dtype_within_its_error(
    dtype: str, tolerance: float, matrix: np.ndarray
) -> None:
    image = _image(dtype, 3, shape=(7, 45))
    got = mu.matmul(mu.Array(image), matrix, fast=True)
    want = _stored(
        _times(np, image.astype(np.float64), matrix.astype(np.float64)), dtype
    )
    assert got.dtype == np.dtype(dtype)
    assert got.shape == want.shape
    np.testing.assert_allclose(
        np.asarray(got).astype(np.float64),
        want.astype(np.float64),
        rtol=0,
        atol=tolerance,
    )


def test_fast_sends_the_flag_and_no_dtype() -> None:
    got = mu.matmul(mu.Array(_image("uint8", 3)), _YCBCR, fast=True)
    assert got._node.op is Op.matmul
    assert got._node.attrs["fast"] == 1
    assert "dtype" not in got._node.attrs


def test_fast_on_a_bool_image_is_not_implemented() -> None:
    image = mu.Array(_small_values("bool", (5, 9, 3)))
    with pytest.raises(NotImplementedError, match="bool array"):
        mu.matmul(image, _YCBCR, fast=True)


@pytest.mark.parametrize("dtype", ["uint8", "uint16"])
def test_float_matrix_makes_an_integer_image_float32(dtype: str) -> None:
    image = _image(dtype, 3)
    matrix = _matrix(3, 3)
    _check_close(mu.Array(image) @ matrix, image.astype(np.float32) @ matrix)


def test_a_1d_matrix_drops_the_channel_axis() -> None:
    image = _image("float32", 3)
    weights = [0.299, 0.587, 0.114]
    got = mu.Array(image) @ weights
    assert got.shape == (5, 9)
    _check_close(got, image @ np.float32(weights))


def test_a_list_matrix_and_mi_matmul_match_the_operator() -> None:
    image = _image("float32", 3)
    matrix = _matrix(3, 3)
    want = image @ matrix
    _check_close(mu.matmul(mu.Array(image), matrix.tolist()), want)
    _check_close(mu.matmul(image, matrix), want)


def test_a_concrete_mi_array_can_be_the_matrix() -> None:
    image = _image("float32", 3)
    matrix = _matrix(3, 3)
    _check_close(mu.Array(image) @ mu.Array(matrix), image @ matrix)
    _check_close(image @ mu.Array(matrix), image @ matrix)


def test_a_lazy_image_is_transformed() -> None:
    image = _image("float32", 4)
    matrix = _matrix(4, 3)
    got = (mu.Array(image) * 2.0) @ matrix
    _check_close(got, (image * np.float32(2.0)) @ matrix)


def test_2d_and_1d_arrays_are_rows_of_channels() -> None:
    rows = _image("float32", 4, shape=(6,))
    matrix = _matrix(4, 3)
    _check_close(mu.Array(rows) @ matrix, rows @ matrix)
    vector = rows[0]
    _check_close(mu.Array(vector) @ matrix, vector @ matrix)


def test_a_2d_array_reaches_the_engine_as_one_row_of_pixels() -> None:
    got = mu.Array(_image("float32", 4, shape=(6,))) @ _matrix(4, 3)
    node = got._node
    while node.op is not Op.matmul:
        node = node.inputs[0]._node
    assert node.inputs[0].shape == (1, 6, 4)


def test_matrix_times_a_1d_array() -> None:
    vector = _image("float32", 4, shape=())
    matrix = _matrix(3, 4)
    _check_close(matrix @ mu.Array(vector), matrix @ vector)


def test_a_mismatched_matrix_raises_numpy_value_error() -> None:
    image = _image("float32", 3)
    with pytest.raises(ValueError, match="mismatch in its core dimension 0"):
        mu.Array(image) @ _matrix(4, 3)


def test_a_scalar_operand_raises_numpy_value_error() -> None:
    with pytest.raises(ValueError, match="does not have enough dimensions"):
        mu.Array(_image("float32", 3)) @ 2.0


@pytest.mark.parametrize("shape", [(33, 3), (3, 33)])
def test_more_than_32_channels_is_not_implemented(shape: tuple[int, int]) -> None:
    image = _image("float32", shape[0])
    with pytest.raises(NotImplementedError, match="np.matmul"):
        mu.Array(image) @ _matrix(*shape)


def test_channels_not_on_the_last_axis_is_not_implemented() -> None:
    chw = np.moveaxis(_image("float32", 3), -1, 0)
    image = mu.Array(chw, channel_axis=0)
    with pytest.raises(NotImplementedError, match="channel_axis"):
        image @ _matrix(image.shape[-1], 3)


def test_a_lazy_matrix_is_not_implemented() -> None:
    matrix = mu.Array(_matrix(3, 3)) * 2.0
    with pytest.raises(NotImplementedError, match="realize"):
        mu.Array(_image("float32", 3)) @ matrix


def test_matrix_times_an_image_is_not_implemented() -> None:
    image = mu.Array(_image("float32", 3))
    with pytest.raises(NotImplementedError, match="second-to-last axis"):
        _matrix(9, 5) @ image


def test_two_1d_arrays_are_not_implemented() -> None:
    with pytest.raises(NotImplementedError, match="np.dot"):
        mu.Array(np.ones(3, np.float32)) @ [1.0, 2.0, 3.0]
