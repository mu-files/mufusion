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
