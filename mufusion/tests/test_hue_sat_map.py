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
    assert got[..., 0].min() >= 0.0 and got[..., 0].max() < 360.0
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
_RESULTS = [np.uint16, np.float16, np.float32]
_HUE_SAT_DTYPES = {np.dtype(np.uint16), np.dtype(np.float16), np.dtype(np.float32)}


def _source(model: str, dtype) -> np.ndarray:
    if model == "HSV":
        return mu.convert_colormodel(_rgb(), "RGB", "HSV", dtype).realize()
    return _rgb().convert_type(dtype).realize()


def _units(image: np.ndarray, model: str) -> np.ndarray:
    """``image`` in float64, an HSV hue in degrees and every other channel
    0 to 1."""
    values = image.astype(np.float64)
    if image.dtype == np.uint16:
        values /= 65535.0
        if model == "HSV":
            values[..., 0] *= 65535.0 * 360.0 / 65536.0
    return values


def _runs(src: str, dst: str, source, result) -> bool:
    """Whether the core engine runs the map from ``src`` in ``source`` to
    ``dst`` in ``result``: an HSV side is uint16, float16 or float32, and
    only floats convert from an HSV input to an HSV output."""
    source, result = np.dtype(source), np.dtype(result)
    if src == "HSV" and source not in _HUE_SAT_DTYPES:
        return False
    if dst == "HSV" and result not in _HUE_SAT_DTYPES:
        return False
    both_hsv = src == dst == "HSV"
    return not both_hsv or source == result or (source.kind == result.kind == "f")


_MODELS = [("RGB", "RGB"), ("RGB", "HSV"), ("HSV", "RGB"), ("HSV", "HSV")]
_RUN_CASES = [
    pytest.param(
        models,
        source,
        result,
        id=f"{'-'.join(models)}-{np.dtype(source)}-{np.dtype(result)}",
    )
    for models in _MODELS
    for source in _DTYPES
    for result in _RESULTS
    if _runs(*models, source, result)
]


@pytest.mark.parametrize("models, source, result", _RUN_CASES)
@pytest.mark.parametrize("op", sorted(_OPS))
def test_dtype_gives_the_float32_map_in_the_result_dtype(
    op, models, source, result
) -> None:
    # Each pair of dtypes and models gives the float32 map of the input,
    # in the result's dtype and range, within that dtype's rounding.
    src, dst = models
    image = _source(src, source)
    got = _apply(
        op, mu.Array(image), dtype=np.dtype(result).name, **_model_attrs(src, dst)
    )
    got = got.realize()
    assert got.dtype == np.dtype(result)
    as_rgb = (
        mu.convert_colormodel(mu.Array(image), "HSV", "RGB", np.float32)
        if src == "HSV"
        else mu.Array(image).convert_type(np.float32)
    )
    expected = (
        _apply(op, as_rgb, **_model_attrs("RGB", dst)).realize().astype(np.float64)
    )
    got = _units(got, dst)
    if np.dtype(result) == np.uint16:
        # A float RGB input is quantized to uint16 before an HSV uint16
        # result is mapped from it, since no convert is right after it.
        codes = (
            8 if src == "RGB" and dst == "HSV" and np.dtype(source).kind == "f" else 2
        )
        tolerance = dict(atol=codes / 65535.0, rtol=0.0)
    elif np.dtype(result) == np.float16:
        tolerance = dict(atol=2.0**-14, rtol=2.0**-10)
    else:
        tolerance = dict(atol=1e-5, rtol=1e-6)
    if dst == "HSV":
        hue_got, hue_expected = got[..., 0], expected[..., 0]
        turn = np.round((hue_got - hue_expected) / 360.0) * 360.0
        hue_tolerance = dict(tolerance, atol=tolerance["atol"] * 360.0)
        np.testing.assert_allclose(hue_got - turn, hue_expected, **hue_tolerance)
        got, expected = got[..., 1:], expected[..., 1:]
    np.testing.assert_allclose(got, expected, **tolerance)


def _model_attrs(src: str, dst: str) -> dict:
    return {"src_model": src, "dst_model": dst}


@pytest.mark.parametrize(
    "models, source, result",
    [
        (("HSV", "RGB"), np.uint8, None),
        (("RGB", "HSV"), np.uint8, None),
        (("HSV", "HSV"), np.uint8, None),
        (("HSV", "HSV"), np.uint16, np.float32),
        (("HSV", "HSV"), np.float32, np.uint16),
        (("HSV", "HSV"), np.float16, np.uint16),
    ],
)
@pytest.mark.parametrize("op", sorted(_OPS))
def test_an_hsv_side_it_cannot_convert_raises(op, models, source, result) -> None:
    # A uint8 hue is in half degrees and a uint16 one in 65536ths of a
    # turn, which a convert of the dtype does not rescale.
    src, dst = models
    image = mu.Array(_source(src, source))
    dtype = {} if result is None else {"dtype": np.dtype(result).name}
    with pytest.raises(NotImplementedError, match="HSV"):
        _apply(op, image, **_model_attrs(src, dst), **dtype)
