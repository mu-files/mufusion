"""The HueSatMap ops read and write HSV as convert_colormodel does.

An HSV side gives what converting that side with ``mu.convert_colormodel``
around the RGB op gives, within float32 rounding.
"""

from __future__ import annotations

import numpy as np
import pytest

import mufusion as mu

_HUE, _SAT, _VAL = 12, 5, 4


def _map(planes: int) -> np.ndarray:
    rng = np.random.default_rng(planes)
    shape = (planes, _HUE, _SAT)
    return np.stack(
        [
            rng.uniform(-20.0, 20.0, shape),
            rng.uniform(0.7, 1.3, shape),
            rng.uniform(0.8, 1.2, shape),
        ],
        axis=-1,
    ).astype(np.float32)


_OPS = {
    "rgb_apply_hue_sat_map": dict(
        map_data=_map(1).ravel(), hue_divs=_HUE, sat_divs=_SAT
    ),
    "rgb_apply_hue_sat_val_map": dict(
        map_data=_map(_VAL).ravel(), hue_divs=_HUE, sat_divs=_SAT, val_divs=_VAL
    ),
}


def _rgb() -> mu.Array:
    rng = np.random.default_rng(7)
    return mu.Array(rng.uniform(0.0, 1.0, (24, 37, 3)).astype(np.float32))


def _apply(op: str, x: mu.Array, **models: str) -> mu.Array:
    return getattr(mu, op)(x, **_OPS[op], precision="high", **models)


def _to_hsv(x: mu.Array) -> mu.Array:
    return mu.convert_colormodel(x, "RGB", "HSV")


def _to_rgb(x: mu.Array) -> mu.Array:
    return mu.convert_colormodel(x, "HSV", "RGB")


@pytest.mark.parametrize("op", sorted(_OPS))
def test_an_hsv_input_is_the_map_of_its_rgb(op: str) -> None:
    hsv = mu.Array(_to_hsv(_rgb()).realize())
    got = _apply(op, hsv, src_model="HSV").realize()
    expected = _apply(op, _to_rgb(hsv)).realize()
    np.testing.assert_allclose(got, expected, atol=2e-6)


@pytest.mark.parametrize("op", sorted(_OPS))
def test_an_hsv_output_is_the_hsv_of_the_rgb_result(op: str) -> None:
    rgb = _rgb()
    got = _apply(op, rgb, dst_model="HSV").realize()
    assert got[..., 0].min() >= 0.0 and got[..., 0].max() <= 360.0
    np.testing.assert_allclose(
        _to_rgb(mu.Array(got)).realize(), _apply(op, rgb).realize(), atol=2e-6
    )


@pytest.mark.parametrize("op", sorted(_OPS))
def test_hsv_in_and_out_is_the_map_between_conversions(op: str) -> None:
    hsv = mu.Array(_to_hsv(_rgb()).realize())
    got = _apply(op, hsv, src_model="HSV", dst_model="HSV").realize()
    np.testing.assert_allclose(
        _to_rgb(mu.Array(got)).realize(), _apply(op, _to_rgb(hsv)).realize(), atol=2e-6
    )


@pytest.mark.parametrize("op", sorted(_OPS))
def test_an_hsv_hue_is_read_modulo_a_turn(op: str) -> None:
    hsv = _to_hsv(_rgb()).realize()
    turned = hsv.copy()
    turned[..., 0] += np.float32(720.0)
    got = _apply(op, mu.Array(turned), src_model="HSV").realize()
    expected = _apply(op, mu.Array(hsv), src_model="HSV").realize()
    np.testing.assert_allclose(got, expected, atol=1e-4)


@pytest.mark.parametrize("op", sorted(_OPS))
def test_an_hsv_side_gives_the_exact_lookup_at_default_precision(op: str) -> None:
    hsv = mu.Array(_to_hsv(_rgb()).realize())
    ops = getattr(mu, op)
    default = ops(hsv, **_OPS[op], src_model="HSV").realize()
    high = ops(hsv, **_OPS[op], src_model="HSV", precision="high").realize()
    np.testing.assert_array_equal(default, high)


@pytest.mark.parametrize("model", ["GRAY", "YUV", "YCrCb", "HLS"])
def test_a_model_other_than_rgb_or_hsv_is_rejected(model: str) -> None:
    op = "rgb_apply_hue_sat_map"
    with pytest.raises(ValueError, match="src_model"):
        getattr(mu, op)(_rgb(), **_OPS[op], src_model=model)


_SIXTEEN_BIT = [np.uint16, np.float16]


@pytest.mark.parametrize("dtype", _SIXTEEN_BIT, ids=lambda d: np.dtype(d).name)
@pytest.mark.parametrize("op", sorted(_OPS))
def test_a_16_bit_image_is_the_float32_op_between_conversions(op: str, dtype) -> None:
    # A float16 image is read and written as convert_type does, so it gives
    # the bits of converting it to float32, the op, and back. A uint16 image
    # keeps V in its codes rather than scaling it to 0 to 1, so a result
    # within a half code of a rounding boundary may land one code away.
    image = _rgb().convert_type(dtype).realize()
    got = _apply(op, mu.Array(image)).realize()
    assert got.dtype == np.dtype(dtype)
    as_float = _apply(op, mu.Array(image).convert_type(np.float32))
    expected = as_float.convert_type(dtype).realize()
    if np.dtype(dtype) == np.uint16:
        np.testing.assert_allclose(
            got.astype(np.int32), expected.astype(np.int32), atol=1
        )
    else:
        np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("op", sorted(_OPS))
def test_dtype_sets_the_result_dtype(op: str) -> None:
    image = _rgb().convert_type(np.uint16).realize()
    # A catalog op bound as it is takes its dtype attr by name.
    got = _apply(op, mu.Array(image), dtype="float32").realize()
    assert got.dtype == np.float32
    expected = _apply(op, mu.Array(image).convert_type(np.float32)).realize()
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("op", sorted(_OPS))
def test_a_uint16_hsv_image_is_the_map_of_its_rgb(op: str) -> None:
    # A uint16 hue is in 65536ths of a turn, as convert_colormodel writes it;
    # the kernel reaches sixths through degrees where convert_colormodel
    # scales to them directly, so the two differ by a rounding at most.
    hsv = mu.convert_colormodel(_rgb(), "RGB", "HSV", np.uint16).realize()
    got = _apply(op, mu.Array(hsv), src_model="HSV").realize()
    rgb = mu.convert_colormodel(mu.Array(hsv), "HSV", "RGB", np.float32)
    expected = _apply(op, rgb).convert_type(np.uint16).realize()
    np.testing.assert_allclose(got.astype(np.int32), expected.astype(np.int32), atol=1)


_DTYPES = [np.uint8, np.uint16, np.float16, np.float32]


def _source(model: str, dtype) -> np.ndarray:
    if model == "HSV":
        return mu.convert_colormodel(_rgb(), "RGB", "HSV", dtype).realize()
    return _rgb().convert_type(dtype).realize()


def _degrees_per_hue_code(dtype: np.dtype) -> float:
    """A uint8 hue is in half degrees, a uint16 one in 65536ths of a
    turn, and a float one in degrees."""
    return {"uint8": 2.0, "uint16": 360.0 / 65536.0}.get(dtype.name, 1.0)


def _units(image: np.ndarray, model: str) -> np.ndarray:
    """``image`` in float64, an HSV hue in degrees and every other channel
    0 to 1."""
    values = image.astype(np.float64)
    if image.dtype.kind == "u":
        values /= np.iinfo(image.dtype).max
        if model == "HSV":
            values[..., 0] = image[..., 0] * _degrees_per_hue_code(image.dtype)
    return values


def _model_attrs(src: str, dst: str) -> dict:
    return {"src_model": src, "dst_model": dst}


_MODELS = [("RGB", "RGB"), ("RGB", "HSV"), ("HSV", "RGB"), ("HSV", "HSV")]


@pytest.mark.parametrize("result", _DTYPES, ids=lambda d: np.dtype(d).name)
@pytest.mark.parametrize("source", _DTYPES, ids=lambda d: np.dtype(d).name)
@pytest.mark.parametrize("models", _MODELS, ids="-".join)
@pytest.mark.parametrize("op", sorted(_OPS))
def test_dtype_gives_the_float32_map_in_the_result_dtype(
    op, models, source, result
) -> None:
    # Each pair of dtypes and models gives the float32 map of the input,
    # in the result's dtype and range, within that dtype's rounding. An
    # HSV side converts its dtype as convert_colormodel from HSV to HSV
    # does, its hue from one dtype's unit to the other's.
    src, dst = models
    result = np.dtype(result)
    image = _source(src, source)
    got = _apply(op, mu.Array(image), dtype=result.name, **_model_attrs(src, dst))
    got = got.realize()
    assert got.dtype == result
    as_rgb = (
        mu.convert_colormodel(mu.Array(image), "HSV", "RGB", np.float32)
        if src == "HSV"
        else mu.Array(image).convert_type(np.float32)
    )
    expected = (
        _apply(op, as_rgb, **_model_attrs("RGB", dst)).realize().astype(np.float64)
    )
    got = _units(got, dst)
    if result.kind == "u":
        # One code for uint8, and two for uint16, whose code is finer than
        # a float32 result of a 16-bit input holds.
        codes = 1 if result == np.uint8 else 2
        tolerance = dict(atol=codes / np.iinfo(result).max, rtol=0.0)
        hue_atol = codes * _degrees_per_hue_code(result)
    elif result == np.float16:
        tolerance = dict(atol=2.0**-14, rtol=2.0**-10)
        hue_atol = 2.0**-14 * 360.0
    else:
        tolerance = dict(atol=1e-5, rtol=1e-6)
        hue_atol = 1e-5 * 360.0
    if dst == "HSV":
        hue_got, hue_expected = got[..., 0], expected[..., 0]
        turn = np.round((hue_got - hue_expected) / 360.0) * 360.0
        np.testing.assert_allclose(
            hue_got - turn, hue_expected, rtol=tolerance["rtol"], atol=hue_atol
        )
        got, expected = got[..., 1:], expected[..., 1:]
    np.testing.assert_allclose(got, expected, **tolerance)


@pytest.mark.parametrize("op", sorted(_OPS))
def test_a_uint8_hsv_image_is_its_own_dtype_without_dtype(op) -> None:
    # A uint8 HSV image, whose hue is in half degrees, gives a uint8 HSV
    # result, the float32 map within a code.
    image = _source("HSV", np.uint8)
    got = _apply(op, mu.Array(image), **_model_attrs("HSV", "HSV")).realize()
    assert got.dtype == np.uint8
    expected = _apply(
        op, mu.Array(image), dtype="uint8", **_model_attrs("HSV", "HSV")
    ).realize()
    np.testing.assert_array_equal(got, expected)


# The core engine's bounds at precision "default", in codes of 65535: a
# uint16 image runs in fixed point and a float16 image in float16
# arithmetic, where the CPU has the instructions, and both run the float32
# path elsewhere. On these images the largest differences from "high" are
# 15 codes for uint16 and 96 for float16, three float16 steps near 1.
_DEFAULT_BOUND_CODES = {"uint16": 16.0, "float16": 128.0}


@pytest.mark.parametrize("dtype", _SIXTEEN_BIT, ids=lambda d: np.dtype(d).name)
@pytest.mark.parametrize("models", _MODELS, ids="-".join)
@pytest.mark.parametrize("op", sorted(_OPS))
def test_default_precision_is_within_the_core_engines_bound(op, models, dtype) -> None:
    dtype = np.dtype(dtype)
    src, dst = models
    image = mu.Array(_source(src, dtype))
    call = getattr(mu, op)
    got = call(image, **_OPS[op], **_model_attrs(src, dst)).realize()
    high = call(image, **_OPS[op], precision="high", **_model_attrs(src, dst)).realize()
    assert got.dtype == dtype
    off = np.abs(got.astype(np.float64) - high.astype(np.float64))
    if dst == "HSV":
        # A hue around the circle, in 65535ths of a turn.
        turn = 65536.0 if dtype == np.uint16 else 360.0
        off[..., 0] = np.minimum(off[..., 0], turn - off[..., 0]) * 65535.0 / turn
    if dtype == np.float16:
        off[..., 1:] *= 65535.0
        if dst != "HSV":
            off[..., 0] *= 65535.0
    assert off.max() <= _DEFAULT_BOUND_CODES[dtype.name]
