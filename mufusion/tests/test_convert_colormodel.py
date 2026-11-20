"""``convert_colormodel`` between RGB, GRAY, YUV and YCrCb.

The reference is the docstring's formulas in NumPy, in float64, stored
in the result's dtype. HSV and HLS are named and not computed yet.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

import mufusion as mu
from mufusion._engines.ops import Op

_KR, _KB = 0.2126, 0.0722
_KG = 1.0 - _KR - _KB
_MODELS = ("RGB", "GRAY", "YUV", "YCrCb")
_PAIRS = list(itertools.permutations(_MODELS, 2))
_DTYPES = ("uint8", "uint16", "float16", "float32")


def _channels(model: str) -> int:
    return 1 if model == "GRAY" else 3


def _image(dtype: str, shape: tuple[int, ...] = (5, 9, 3)) -> np.ndarray:
    rng = np.random.default_rng(3)
    if dtype == "uint8":
        return rng.integers(0, 256, shape, dtype=np.uint8)
    if dtype == "uint16":
        return rng.integers(0, 65536, shape, dtype=np.uint16)
    return rng.uniform(0.0, 1.0, shape).astype(dtype)


def _source(model: str, dtype: str) -> np.ndarray:
    shape = (5, 9) if model == "GRAY" else (5, 9, 3)
    return _image(dtype, shape)


def _range(dtype: np.dtype) -> float:
    return float(np.iinfo(dtype).max) if dtype.kind == "u" else 1.0


def _delta(dtype: np.dtype) -> float:
    return {1: 128.0, 2: 32768.0}[dtype.itemsize] if dtype.kind == "u" else 0.5


def _luma(rgb: np.ndarray) -> np.ndarray:
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return _KR * red + _KG * green + _KB * blue


def _from_rgb(rgb: np.ndarray, model: str, delta: float) -> np.ndarray:
    """``rgb``, float64 channels last, in ``model``."""
    red, blue = rgb[..., 0], rgb[..., 2]
    luma = _luma(rgb)
    if model == "RGB":
        return rgb
    if model == "GRAY":
        return luma
    if model == "YUV":
        first = 0.436 * (blue - luma) / (1.0 - _KB)
        second = 0.615 * (red - luma) / (1.0 - _KR)
    else:
        first = (red - luma) / (2.0 * (1.0 - _KR))
        second = (blue - luma) / (2.0 * (1.0 - _KB))
    return np.stack([luma, first + delta, second + delta], axis=-1)


def _to_rgb(values: np.ndarray, model: str, delta: float) -> np.ndarray:
    """``values``, float64 in ``model``, as RGB channels last."""
    if model == "RGB":
        return values
    if model == "GRAY":
        return np.stack([values] * 3, axis=-1)
    luma = values[..., 0]
    first, second = values[..., 1] - delta, values[..., 2] - delta
    if model == "YUV":
        blue = luma + first * (1.0 - _KB) / 0.436
        red = luma + second * (1.0 - _KR) / 0.615
    else:
        red = luma + first * 2.0 * (1.0 - _KR)
        blue = luma + second * 2.0 * (1.0 - _KB)
    green = (luma - _KR * red - _KB * blue) / _KG
    return np.stack([red, green, blue], axis=-1)


def _converted(x: np.ndarray, src: str, dst: str, dtype: np.dtype) -> np.ndarray:
    """``x`` in ``src`` as ``dst`` in ``dtype``, exact and unrounded."""
    rgb = _to_rgb(x.astype(np.float64), src, _delta(x.dtype))
    scaled = rgb * (_range(dtype) / _range(x.dtype))
    return _from_rgb(scaled, dst, _delta(dtype))


def _stored(values: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """``values`` rounded half away from zero and saturated for an integer
    ``dtype``, or as they are for a float."""
    if dtype.kind == "u":
        rounded = np.sign(values) * np.floor(np.abs(values) + 0.5)
        return np.clip(rounded, 0, np.iinfo(dtype).max)
    return values


def _check(got: mu.Array, want: np.ndarray, dtype: np.dtype, tolerance: float) -> None:
    assert got.dtype == dtype
    assert got.shape == want.shape
    np.testing.assert_allclose(
        got.realize().astype(np.float64), _stored(want, dtype), rtol=0, atol=tolerance
    )


# The float32 formula rounded once is within one code of the exact value
# rounded, which a value near a half can round the other way. float16 is
# the float32 value rounded to float16.
_FLOAT32_TOLERANCE = {"uint8": 1, "uint16": 1, "float16": 1e-3, "float32": 1e-5}
# The tolerances the docstring states for fast.
_FAST_TOLERANCE = {"uint8": 1, "uint16": 13, "float16": 2e-3, "float32": 1e-5}


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(("src", "dst"), _PAIRS)
def test_without_fast_a_pair_is_the_formulas_rounded_once(
    src: str, dst: str, dtype: str
) -> None:
    x = _source(src, dtype)
    got = mu.convert_colormodel(x, src, dst, fast=False)
    want = _converted(x, src, dst, np.dtype(dtype))
    _check(got, want, np.dtype(dtype), _FLOAT32_TOLERANCE[dtype])


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(("src", "dst"), _PAIRS)
def test_fast_is_within_its_stated_error(src: str, dst: str, dtype: str) -> None:
    x = _source(src, dtype)
    got = mu.convert_colormodel(x, src, dst)
    want = _converted(x, src, dst, np.dtype(dtype))
    _check(got, want, np.dtype(dtype), _FAST_TOLERANCE[dtype])


@pytest.mark.parametrize(
    ("src_dtype", "out_dtype"),
    [
        ("uint8", "float32"),
        ("float32", "uint8"),
        ("uint16", "uint8"),
        ("uint8", "float16"),
    ],
)
@pytest.mark.parametrize(("src", "dst"), _PAIRS)
def test_a_dtype_converts_the_range(
    src: str, dst: str, src_dtype: str, out_dtype: str
) -> None:
    x = _source(src, src_dtype)
    got = mu.convert_colormodel(x, src, dst, dtype=out_dtype)
    want = _converted(x, src, dst, np.dtype(out_dtype))
    _check(got, want, np.dtype(out_dtype), _FLOAT32_TOLERANCE[out_dtype])


@pytest.mark.parametrize(("src", "dst"), _PAIRS)
def test_a_pair_is_one_node(src: str, dst: str) -> None:
    got = mu.convert_colormodel(_source(src, "uint8"), src, dst, dtype=np.float32)
    assert got._node is not None
    assert got._node.op is Op.convert_colormodel
    assert got._node.attrs["dtype"] == "float32"
    assert got._node.attrs["fast"] == 1


def test_fast_false_is_sent_and_no_dtype_when_it_is_the_same() -> None:
    got = mu.convert_colormodel(_image("uint8"), "RGB", "YUV", np.uint8, fast=False)
    assert got._node.attrs["fast"] == 0
    assert "dtype" not in got._node.attrs


def test_a_float_result_is_not_clamped() -> None:
    red = np.array([[[1.0, 0.0, 0.0]]], dtype=np.float32)
    got = mu.convert_colormodel(red, "RGB", "YUV").realize()
    assert got[0, 0, 2] == pytest.approx(0.5 + 0.615, abs=1e-6)


def test_uint8_primaries_round_half_away_from_zero() -> None:
    rgb = np.zeros((1, 3, 3), dtype=np.uint8)
    rgb[0, 0, 0] = 255
    rgb[0, 1, 1] = 255
    rgb[0, 2, 2] = 255
    got = mu.convert_colormodel(rgb, "RGB", "GRAY", fast=False).realize()
    np.testing.assert_array_equal(got, [[54, 182, 18]])


@pytest.mark.parametrize("dtype", _DTYPES)
def test_gray_to_rgb_copies_the_channel(dtype: str) -> None:
    gray = _image(dtype, (5, 9))
    got = mu.convert_colormodel(gray, "GRAY", "RGB")
    assert got.shape == (5, 9, 3)
    assert got.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(got.realize(), np.stack([gray, gray, gray], axis=-1))


def test_channels_first_rgb_becomes_gray_without_a_channel_axis() -> None:
    rgb = _image("float32").transpose(2, 0, 1)
    got = mu.convert_colormodel(mu.Array(rgb, channel_axis=0), "RGB", "GRAY")
    want = _converted(np.moveaxis(rgb, 0, -1), "RGB", "GRAY", np.dtype(np.float32))
    _check(got, want, np.dtype(np.float32), 1e-6)


@pytest.mark.parametrize("dst", ["RGB", "YUV", "YCrCb"])
def test_channels_first_three_channels_name_moveaxis(dst: str) -> None:
    src = "YUV" if dst == "RGB" else "RGB"
    image = mu.Array(_image("float32").transpose(2, 0, 1), channel_axis=0)
    with pytest.raises(NotImplementedError, match="moveaxis"):
        mu.convert_colormodel(image, src, dst)


def test_a_stack_drops_the_channel_axis() -> None:
    rgb = _image("uint8", (2, 4, 6, 3))
    got = mu.convert_colormodel(rgb, "RGB", "GRAY", fast=False)
    assert got.shape == (2, 4, 6)
    assert got.meta.channel_axis == 0
    _check(
        got, _converted(rgb, "RGB", "GRAY", np.dtype(np.uint8)), np.dtype(np.uint8), 1
    )


def test_a_stack_keeps_its_layout() -> None:
    rgb = _image("float32", (2, 4, 6, 3))
    got = mu.convert_colormodel(rgb, "RGB", "YCrCb")
    _check(
        got,
        _converted(rgb, "RGB", "YCrCb", np.dtype(np.float32)),
        np.dtype(np.float32),
        1e-5,
    )


@pytest.mark.parametrize("dst", ["RGB", "YUV"])
def test_one_channel_gray_is_the_same_input(dst: str) -> None:
    gray = _image("float32", (4, 6))
    want = _converted(gray, "GRAY", dst, np.dtype(np.float32))
    last = mu.convert_colormodel(gray[..., None], "GRAY", dst)
    first = mu.convert_colormodel(mu.Array(gray[None], channel_axis=0), "GRAY", dst)
    _check(last, want, np.dtype(np.float32), 1e-5)
    _check(first, want, np.dtype(np.float32), 1e-5)


def test_the_same_model_returns_the_array() -> None:
    rgb = mu.Array(_image("uint8"))
    assert mu.convert_colormodel(rgb, "RGB", "RGB") is rgb
    assert mu.convert_colormodel(rgb, "HSV", "HSV") is rgb
    assert mu.convert_colormodel(rgb, "YUV", "YUV", dtype=np.uint8) is rgb


def test_the_same_model_in_another_dtype_converts_the_range() -> None:
    rgb = mu.Array(_image("uint8"))
    got = mu.convert_colormodel(rgb, "YCrCb", "YCrCb", dtype=np.float32)
    assert got._node.op is Op.convert_dtype
    np.testing.assert_array_equal(got.realize(), rgb.convert_type(np.float32).realize())


def test_a_view_keeps_its_placement() -> None:
    image = mu.Array(_image("float32", (8, 10, 3)))
    window = image[2:6, 1:7]
    got = mu.convert_colormodel(window, "RGB", "YUV")
    assert (got.meta.origin, got.meta.canvas, got.meta.oob_valid) == (
        window.meta.origin,
        window.meta.canvas,
        window.meta.oob_valid,
    )
    want = _converted(np.asarray(window), "RGB", "YUV", np.dtype(np.float32))
    _check(got, want, np.dtype(np.float32), 1e-5)


def test_an_unknown_name_is_rejected() -> None:
    rgb = _image("uint8")
    with pytest.raises(ValueError, match="src_model"):
        mu.convert_colormodel(rgb, "rgb", "GRAY")
    with pytest.raises(ValueError, match="dst_model"):
        mu.convert_colormodel(rgb, "RGB", "Bgr")


def test_a_bool_is_not_supported() -> None:
    rgb = np.zeros((2, 3, 3), dtype=bool)
    with pytest.raises(NotImplementedError, match="bool"):
        mu.convert_colormodel(rgb, "RGB", "GRAY")
    with pytest.raises(NotImplementedError, match="bool"):
        mu.convert_colormodel(_image("uint8"), "RGB", "YUV", dtype=bool)


def test_a_fourth_channel_is_not_supported() -> None:
    rgb = np.zeros((2, 3, 4), dtype=np.uint8)
    with pytest.raises(NotImplementedError, match="3 channels"):
        mu.convert_colormodel(rgb, "RGB", "GRAY")


def test_channels_on_axis_1_names_moveaxis() -> None:
    rgb = np.zeros((4, 3, 5), dtype=np.float32)
    with pytest.raises(NotImplementedError, match="moveaxis"):
        mu.convert_colormodel(mu.Array(rgb, channel_axis=1), "RGB", "GRAY")


def test_a_stack_that_is_not_nhwc_names_the_layout() -> None:
    rgb = np.zeros((2, 3, 4, 5), dtype=np.float32)
    with pytest.raises(NotImplementedError, match=r"\(N, H, W, C\)"):
        mu.convert_colormodel(mu.Array(rgb, channel_axis=1), "RGB", "GRAY")


@pytest.mark.parametrize(
    ("src", "dst"), [("RGB", "HSV"), ("HLS", "RGB"), ("YUV", "HSV")]
)
def test_hsv_and_hls_are_not_supported_yet(src: str, dst: str) -> None:
    with pytest.raises(NotImplementedError, match="not supported yet"):
        mu.convert_colormodel(_image("float32"), src, dst)


def test_a_1d_array_is_not_supported() -> None:
    gray = np.zeros(8, dtype=np.float32)
    with pytest.raises(NotImplementedError, match=r"\(8,\)"):
        mu.convert_colormodel(gray, "GRAY", "RGB")
