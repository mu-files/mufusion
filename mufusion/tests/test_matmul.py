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
    """``want`` stored in ``dtype``: an integer rounded to nearest, a half
    to even, as ``np.rint`` rounds, and saturated."""
    if dtype in ("uint8", "uint16"):
        return np.clip(np.rint(want), 0, np.iinfo(dtype).max).astype(dtype)
    return want.astype(dtype)


@pytest.mark.parametrize("matrix", [_YCBCR, _YCBCR[:, :1]], ids=["3x3", "3x1"])
def test_default_precision_of_a_float16_product_is_within_its_error(
    matrix: np.ndarray,
) -> None:
    """A float16 array times a float16 matrix is float16 in NumPy, so with
    ``precision="default"`` the engine may multiply in float16."""
    image = _image("float16", 3, shape=(7, 45))
    matrix = matrix.astype(np.float16)
    got = mu.matmul(mu.Array(image), matrix, precision="default")
    want = _times(np, image.astype(np.float64), matrix.astype(np.float64))
    assert got.dtype == np.float16
    assert got.shape == want.shape
    np.testing.assert_allclose(
        np.asarray(got).astype(np.float64), want, rtol=0, atol=1e-2
    )


def test_precision_is_high_unless_asked() -> None:
    image = mu.Array(_image("uint8", 3))
    assert mu.matmul(image, _YCBCR)._node.attrs["precision"] == "high"
    got = mu.matmul(image, _YCBCR, precision="default")
    assert got._node.op is Op.matmul
    assert got._node.attrs["precision"] == "default"


def test_an_unknown_precision_is_rejected() -> None:
    image = mu.Array(_image("uint8", 3))
    with pytest.raises(ValueError, match="precision"):
        mu.matmul(image, _YCBCR, precision="fast")


def _product_in(lib, image, matrix, dtype):
    return lib.matmul(image, matrix, dtype=dtype)


@pytest.mark.parametrize(
    ("src", "dtype"), [("uint8", "float32"), ("float32", "float16")]
)
def test_dtype_sets_the_result_dtype(src: str, dtype: str) -> None:
    image = _image(src, 3)
    got = _product_in(mu, mu.Array(image), _YCBCR, dtype)
    want = _product_in(np, image, _YCBCR, dtype)
    assert got.dtype == want.dtype
    np.testing.assert_allclose(
        np.asarray(got).astype(np.float64), want.astype(np.float64), atol=1e-2
    )


def test_dtype_numpy_cannot_cast_to_raises_numpys_error() -> None:
    """NumPy will not store a float matrix's product in uint8."""
    image = _image("uint8", 3)
    with pytest.raises(TypeError) as numpy_error:
        _product_in(np, image, _YCBCR, "uint8")
    with pytest.raises(numpy_error.type):
        _product_in(mu, mu.Array(image), _YCBCR, "uint8")


def test_a_bool_image_at_default_precision_is_not_implemented() -> None:
    image = mu.Array(_small_values("bool", (5, 9, 3)))
    with pytest.raises(NotImplementedError, match="bool array"):
        mu.matmul(image, _YCBCR, precision="default")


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


@pytest.mark.parametrize("computed", [False, True], ids=["from an ndarray", "computed"])
def test_an_mi_array_matrix_is_not_implemented(computed) -> None:
    """The matrix takes values, so an mu.Array holding one raises, naming
    np.asarray, whether it was computed or made from an ndarray."""
    image = _image("float32", 3)
    matrix = mu.Array(_matrix(3, 3))
    if computed:
        matrix = matrix * 2.0
    with pytest.raises(NotImplementedError, match="matmul's matrix.*np.asarray"):
        mu.Array(image) @ matrix
    with pytest.raises(NotImplementedError, match="matmul's matrix.*np.asarray"):
        image @ matrix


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


def test_matrix_times_an_image_is_not_implemented() -> None:
    image = mu.Array(_image("float32", 3))
    with pytest.raises(NotImplementedError, match="second-to-last axis"):
        _matrix(9, 5) @ image


def test_two_1d_arrays_are_not_implemented() -> None:
    with pytest.raises(NotImplementedError, match="np.dot"):
        mu.Array(np.ones(3, np.float32)) @ [1.0, 2.0, 3.0]


def _matmul_in_place(lib, image, matrix):
    """``image @= matrix``."""
    image @= matrix
    return image


@pytest.mark.parametrize("matrix_dtype", ["uint8", "float16", "float32"])
@pytest.mark.parametrize("image_dtype", ["uint8", "uint16", "float16", "float32"])
@pytest.mark.parametrize("shape", [(3, 3), (3, 4)])
def test_matmul_in_place_matches_numpy(
    image_dtype: str, matrix_dtype: str, shape: tuple[int, int]
) -> None:
    """The image's dtype and shape: NumPy's UFuncTypeError where the result
    does not cast to the image's dtype under the same-kind rule, its
    ValueError where the result has another shape, and otherwise mu's
    ``image @ matrix`` cast to the image's dtype."""
    image = _image(image_dtype, shape[0])
    matrix = _matrix(*shape)
    if matrix_dtype == "uint8":
        matrix = np.eye(*shape, dtype=np.uint8)
    matrix = matrix.astype(matrix_dtype)
    try:
        want = _matmul_in_place(np, image.copy(), matrix)
    except Exception as error:
        with pytest.raises(type(error)):
            _matmul_in_place(mu, mu.Array(image), matrix)
        return
    got = _matmul_in_place(mu, mu.Array(image), matrix)
    _check_close(got, (mu.Array(image) @ matrix).astype(image.dtype).realize())
    assert got.dtype == want.dtype
