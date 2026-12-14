"""``convert_colormodel`` between RGB, GRAY, YUV, YCrCb, HSV and HLS.

The reference is the docstring's formulas in NumPy, in float64, stored
in the result's dtype. A hue is compared around the circle, so 359.9
degrees is near 0.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

import mufusion as mu
from mufusion._engines.ops import Op

_KR, _KB = 0.2126, 0.0722
_KG = 1.0 - _KR - _KB
_MODELS = ("RGB", "GRAY", "YUV", "YCrCb", "HSV", "HLS")
_HUE_MODELS = ("HSV", "HLS")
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
    """An image in ``model`` and ``dtype``, inside the model's ranges: a
    hue within one turn, and luma and chroma of an RGB image in 0 to 1,
    since an RGB far outside it makes the HLS saturation divide by
    nearly 0."""
    if model == "GRAY":
        return _image(dtype, (5, 9))
    rgb = _image(dtype)
    if model == "RGB":
        return rgb
    values = _converted(rgb, "RGB", model, rgb.dtype)
    if model in _HUE_MODELS:
        values[..., 0] %= 360.0 / _degrees_per_hue_code(rgb.dtype)
    return _stored(values, rgb.dtype).astype(dtype)


def _range(dtype: np.dtype) -> float:
    return float(np.iinfo(dtype).max) if dtype.kind == "u" else 1.0


def _delta(dtype: np.dtype) -> float:
    return {1: 128.0, 2: 32768.0}[dtype.itemsize] if dtype.kind == "u" else 0.5


def _degrees_per_hue_code(dtype: np.dtype) -> float:
    """A ``uint8`` hue is stored in half degrees, a ``uint16`` in 65536ths
    of a turn, and a float in degrees."""
    if dtype == np.uint8:
        return 2.0
    if dtype == np.uint16:
        return 360.0 / 65536.0
    return 1.0


def _rgb_to_hue_model(rgb: np.ndarray, model: str) -> np.ndarray:
    """``rgb``, float64 channels in 0 to 1, as the hue in degrees and the
    other two channels of ``model`` in 0 to 1."""
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    top, bottom = rgb.max(axis=-1), rgb.min(axis=-1)
    gap = top - bottom
    gray = gap == 0
    with np.errstate(divide="ignore", invalid="ignore"):
        sixths = np.where(
            top == red,
            (green - blue) / gap,
            np.where(top == green, 2.0 + (blue - red) / gap, 4.0 + (red - green) / gap),
        )
        sixths = np.where(sixths < 0, sixths + 6.0, sixths)
        hue = np.where(gray, 0.0, sixths * 60.0)
        if model == "HSV":
            saturation = np.where(gray, 0.0, gap / top)
            return np.stack([hue, saturation, top], axis=-1)
        total = top + bottom
        lightness = total / 2.0
        divisor = np.where(lightness < 0.5, total, 2.0 - total)
        saturation = np.where(gray, 0.0, gap / divisor)
        return np.stack([hue, lightness, saturation], axis=-1)


def _hue_model_to_rgb(values: np.ndarray, model: str) -> np.ndarray:
    """``values``, the hue in degrees and the other two channels of
    ``model`` in 0 to 1, as RGB in 0 to 1. Each channel is the largest
    value less a share of the gap, by its distance around the circle from
    the hue."""
    sixths = (values[..., 0] / 60.0) % 6.0
    if model == "HSV":
        saturation, top = values[..., 1], values[..., 2]
        bottom = top - top * saturation
    else:
        lightness, saturation = values[..., 1], values[..., 2]
        top = np.where(
            lightness <= 0.5,
            lightness * (1.0 + saturation),
            lightness + saturation - lightness * saturation,
        )
        bottom = 2.0 * lightness - top
    channels = []
    for peak in (5.0, 3.0, 1.0):
        distance = (peak + sixths) % 6.0
        share = np.clip(np.minimum(distance, 4.0 - distance), 0.0, 1.0)
        channels.append(top - (top - bottom) * share)
    return np.stack(channels, axis=-1)


def _luma(rgb: np.ndarray) -> np.ndarray:
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return _KR * red + _KG * green + _KB * blue


def _from_rgb(rgb: np.ndarray, model: str, dtype: np.dtype) -> np.ndarray:
    """``rgb``, float64 channels last in ``dtype``'s range, in ``model``
    in ``dtype``'s ranges."""
    if model in _HUE_MODELS:
        values = _rgb_to_hue_model(rgb / _range(dtype), model)
        scale = [1.0 / _degrees_per_hue_code(dtype), _range(dtype), _range(dtype)]
        return values * np.array(scale)
    delta = _delta(dtype)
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


def _to_rgb(values: np.ndarray, model: str, dtype: np.dtype) -> np.ndarray:
    """``values``, float64 in ``model`` in ``dtype``'s ranges, as RGB
    channels last in ``dtype``'s range."""
    if model in _HUE_MODELS:
        scale = [_degrees_per_hue_code(dtype), 1.0 / _range(dtype), 1.0 / _range(dtype)]
        return _hue_model_to_rgb(values * np.array(scale), model) * _range(dtype)
    delta = _delta(dtype)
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
    rgb = _to_rgb(x.astype(np.float64), src, x.dtype)
    scaled = rgb * (_range(dtype) / _range(x.dtype))
    return _from_rgb(scaled, dst, dtype)


def _stored(values: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """``values`` rounded to nearest, a half to even, and saturated for an
    integer ``dtype``, or as they are for a float."""
    if dtype.kind == "u":
        return np.clip(np.rint(values), 0, np.iinfo(dtype).max)
    return values


def _check(
    got: mu.Array, want: np.ndarray, dtype: np.dtype, tolerance: float, dst: str = "RGB"
) -> None:
    """``got`` is ``want`` stored in ``dtype``, within ``tolerance``. The
    hue of an HSV or HLS ``dst`` is compared around the circle, within
    ``_HUE_TOLERANCE``."""
    assert got.dtype == dtype
    assert got.shape == want.shape
    got_values = got.realize().astype(np.float64)
    want_values = _stored(want, dtype)
    if dst in _HUE_MODELS:
        turn = 360.0 / _degrees_per_hue_code(dtype)
        hue_difference = np.abs(got_values[..., 0] - want_values[..., 0]) % turn
        hue_difference = np.minimum(hue_difference, turn - hue_difference)
        assert hue_difference.max() <= _HUE_TOLERANCE[dtype.name], hue_difference.max()
        got_values, want_values = got_values[..., 1:], want_values[..., 1:]
    np.testing.assert_allclose(got_values, want_values, rtol=0, atol=tolerance)


# The float32 formula rounded once is within one code of the exact value
# rounded, which a value near a half can round the other way. float16 is
# the float32 value rounded to float16.
_FLOAT32_TOLERANCE = {"uint8": 1, "uint16": 1, "float16": 1e-3, "float32": 1e-5}
# The tolerances the docstring states for precision "default".
_DEFAULT_TOLERANCE = {"uint8": 1, "uint16": 13, "float16": 2e-3, "float32": 1e-5}
# A hue, in its stored unit: one code for an integer, float16's spacing
# below 512 degrees, and OpenCV's float32 error.
_HUE_TOLERANCE = {"uint8": 1, "uint16": 1, "float16": 0.25, "float32": 0.005}


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(("src", "dst"), _PAIRS)
def test_at_high_precision_a_pair_is_the_formulas_rounded_once(
    src: str, dst: str, dtype: str
) -> None:
    x = _source(src, dtype)
    got = mu.convert_colormodel(x, src, dst, precision="high")
    want = _converted(x, src, dst, np.dtype(dtype))
    _check(got, want, np.dtype(dtype), _FLOAT32_TOLERANCE[dtype], dst)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(("src", "dst"), _PAIRS)
def test_default_precision_is_within_its_stated_error(
    src: str, dst: str, dtype: str
) -> None:
    x = _source(src, dtype)
    got = mu.convert_colormodel(x, src, dst)
    want = _converted(x, src, dst, np.dtype(dtype))
    _check(got, want, np.dtype(dtype), _DEFAULT_TOLERANCE[dtype], dst)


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
    _check(got, want, np.dtype(out_dtype), _FLOAT32_TOLERANCE[out_dtype], dst)


@pytest.mark.parametrize(("src", "dst"), _PAIRS)
def test_a_pair_is_one_node(src: str, dst: str) -> None:
    got = mu.convert_colormodel(_source(src, "uint8"), src, dst, dtype=np.float32)
    assert got._node is not None
    assert got._node.op is Op.convert_colormodel
    assert got._node.attrs["dtype"] == "float32"
    assert got._node.attrs["precision"] == "default"


def test_precision_is_sent_and_no_dtype_when_it_is_the_same() -> None:
    image = _image("uint8")
    got = mu.convert_colormodel(image, "RGB", "YUV", np.uint8, precision="high")
    assert got._node.attrs["precision"] == "high"
    assert "dtype" not in got._node.attrs


def test_an_unknown_precision_is_rejected() -> None:
    with pytest.raises(ValueError, match="precision"):
        mu.convert_colormodel(_image("uint8"), "RGB", "YUV", precision="fast")


def test_a_float_result_is_not_clamped() -> None:
    red = np.array([[[1.0, 0.0, 0.0]]], dtype=np.float32)
    got = mu.convert_colormodel(red, "RGB", "YUV").realize()
    assert got[0, 0, 2] == pytest.approx(0.5 + 0.615, abs=1e-6)


@pytest.mark.parametrize("model", _HUE_MODELS)
@pytest.mark.parametrize("dtype", ["uint8", "float32"])
def test_hsv_and_hls_match_opencv(model: str, dtype: str) -> None:
    """OpenCV's ``cvtColor`` within one code for ``uint8``, and within
    0.005 degrees of hue and 1e-5 elsewhere for ``float32``, both ways."""
    cv2 = pytest.importorskip("cv2")
    forward = getattr(cv2, f"COLOR_RGB2{model}")
    backward = getattr(cv2, f"COLOR_{model}2RGB")
    rgb = _image(dtype, (16, 37, 3))
    tolerance = 1 if dtype == "uint8" else 1e-5
    got = mu.convert_colormodel(rgb, "RGB", model)
    _check(
        got,
        cv2.cvtColor(rgb, forward).astype(np.float64),
        np.dtype(dtype),
        tolerance,
        model,
    )
    values = cv2.cvtColor(rgb, forward)
    got = mu.convert_colormodel(values, model, "RGB")
    _check(
        got,
        cv2.cvtColor(values, backward).astype(np.float64),
        np.dtype(dtype),
        tolerance,
    )


@pytest.mark.parametrize("model", _HUE_MODELS)
@pytest.mark.parametrize("dtype", _DTYPES)
def test_a_round_trip_through_float32_gives_the_input(model: str, dtype: str) -> None:
    rgb = _image(dtype)
    values = mu.convert_colormodel(rgb, "RGB", model, dtype=np.float32)
    back = mu.convert_colormodel(values, model, "RGB", dtype=dtype).realize()
    if np.dtype(dtype).kind == "u":
        np.testing.assert_array_equal(back, rgb)
    else:
        tolerance = 1e-3 if dtype == "float16" else 1e-6
        np.testing.assert_allclose(back, rgb, rtol=0, atol=tolerance)


@pytest.mark.parametrize("model", _HUE_MODELS)
def test_a_uint16_hue_takes_65536_codes_to_the_turn(model: str) -> None:
    # Green, blue and magenta: 120, 240 and 300 degrees.
    rgb = np.array([[[0, 65535, 0], [0, 0, 65535], [65535, 0, 65535]]], np.uint16)
    got = mu.convert_colormodel(rgb, "RGB", model).realize()
    np.testing.assert_array_equal(got[0, :, 0], [21845, 43691, 54613])
    # One hue code moves a channel by up to 65535 * 6 / 65536 codes, so a
    # hue rounded to its code gives each channel back within 3.
    back = mu.convert_colormodel(got, model, "RGB").realize().astype(np.int64)
    np.testing.assert_allclose(back, rgb, rtol=0, atol=3)


@pytest.mark.parametrize("model", _HUE_MODELS)
def test_a_hue_drops_its_whole_turns(model: str) -> None:
    values = mu.convert_colormodel(_image("float32"), "RGB", model).realize()
    want = mu.convert_colormodel(values, model, "RGB").realize()
    for turns in (-3, -1, 1, 2, 5):
        shifted = values.copy()
        shifted[..., 0] += np.float32(360 * turns)
        got = mu.convert_colormodel(shifted, model, "RGB").realize()
        np.testing.assert_allclose(got, want, rtol=0, atol=5e-5)


@pytest.mark.parametrize("model", _HUE_MODELS)
def test_a_nan_gives_nan_in_every_channel(model: str) -> None:
    rgb = np.array(
        [[[np.nan, 0.5, 0.2], [0.1, 0.5, np.nan], [0.3, 0.6, 0.9]]], np.float32
    )
    got = mu.convert_colormodel(rgb, "RGB", model).realize()
    assert np.isnan(got[0, :2]).all()
    assert not np.isnan(got[0, 2]).any()


def test_uint8_primaries_round_to_nearest() -> None:
    rgb = np.zeros((1, 3, 3), dtype=np.uint8)
    rgb[0, 0, 0] = 255
    rgb[0, 1, 1] = 255
    rgb[0, 2, 2] = 255
    got = mu.convert_colormodel(rgb, "RGB", "GRAY", precision="high").realize()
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
    got = mu.convert_colormodel(rgb, "RGB", "GRAY", precision="high")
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


_DTYPE_PAIRS = [(a, b) for a in _DTYPES for b in _DTYPES if a != b]


@pytest.mark.parametrize(("src_dtype", "out_dtype"), _DTYPE_PAIRS)
@pytest.mark.parametrize("model", _MODELS)
def test_the_same_model_in_another_dtype_is_its_encoding_in_that_dtype(
    model: str, src_dtype: str, out_dtype: str
) -> None:
    # RGB and GRAY scale as convert_type does. YUV and YCrCb center their
    # chroma on 128, 32768 or 0.5, and HSV and HLS keep a hue in half
    # degrees, 65536ths of a turn or degrees, which convert_type would
    # scale as any other channel.
    x = _source(model, src_dtype)
    got = mu.convert_colormodel(x, model, model, dtype=out_dtype, precision="high")
    want_op = Op.convert_dtype if model in ("RGB", "GRAY") else Op.convert_colormodel
    assert got._node.op is want_op
    want = _converted(x, model, model, np.dtype(out_dtype))
    _check(got, want, np.dtype(out_dtype), _FLOAT32_TOLERANCE[out_dtype], model)


@pytest.mark.parametrize("model", _HUE_MODELS)
def test_a_hue_to_another_dtype_is_read_modulo_a_turn(model: str) -> None:
    # A hue is read modulo 360 degrees, as the conversion to RGB reads it,
    # and one that rounds to a full turn saturates to the last code, as
    # the conversion from RGB stores it.
    degrees = np.array([-10.0, 0.0, 179.0, 359.0, 359.9, 370.0, 720.0], np.float32)
    image = np.stack(
        [degrees, np.full_like(degrees, 0.5), np.full_like(degrees, 0.25)], -1
    )
    image = image[None]
    want_degrees = np.array([350.0, 0.0, 179.0, 359.0, 359.9, 10.0, 0.0])
    for dtype, codes_per_degree, last in (
        ("uint8", 0.5, 180),
        ("uint16", 65536.0 / 360.0, 65535),
    ):
        got = mu.convert_colormodel(image, model, model, dtype=dtype).realize()
        want = np.minimum(np.rint(want_degrees * codes_per_degree), last)
        np.testing.assert_array_equal(got[0, :, 0], want)
        back = mu.convert_colormodel(got, model, model, dtype=np.float32).realize()
        np.testing.assert_allclose(
            back[0, :, 0], (want / codes_per_degree) % 360.0, atol=1e-3
        )


def test_a_window_keeps_its_placement() -> None:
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


def test_a_1d_array_is_not_supported() -> None:
    gray = np.zeros(8, dtype=np.float32)
    with pytest.raises(NotImplementedError, match=r"\(8,\)"):
        mu.convert_colormodel(gray, "GRAY", "RGB")
