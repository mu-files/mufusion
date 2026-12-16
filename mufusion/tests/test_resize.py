"""resize: ``mu.resize`` against a NumPy reference of its definition.

NumPy has no resize, so each check compares ``mu.resize`` with
``_reference`` or ``_bilinear_reference``, which compute the definition
with ``np.pad`` and ``np.take``. Where OpenCV is installed, ``nearest`` is
also compared with ``cv2.INTER_NEAREST_EXACT``, and ``bilinear`` with
``cv2.INTER_LINEAR``.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

import mufusion as mu
from mufusion._array import Array

DTYPES = (np.uint8, np.uint16, np.float16, np.float32)

# The most a uint16 bilinear resize, or an area resize that grows an axis,
# differs from the exact result rounded, in codes, on the inputs of these
# tests. On the core engine it runs in 16-bit fixed point.
UINT16_GROW_CODES = 3
MODES = ("reflect", "symmetric", "edge", "constant")
# The pad mode of a call to mu.resize that passes none, which the
# references below take when they are given none.
DEFAULT_MODE = inspect.signature(mu.resize).parameters["mode"].default


def _image(shape, dtype=np.float32):
    rng = np.random.default_rng(11)
    if np.dtype(dtype).kind == "f":
        return rng.random(shape).astype(dtype)
    return rng.integers(0, np.iinfo(dtype).max, shape, endpoint=True).astype(dtype)


def _source_indices(input_len, output_len, scale, mode, first, readable_len):
    """The index into the ``readable_len`` readable samples each output
    index on one axis reads, or -1 where ``constant`` fills. The input is
    ``input_len`` samples from readable sample ``first``."""
    dest = np.arange(output_len)
    if scale is None:
        index = (2 * dest + 1) * input_len // (2 * output_len)
    else:
        index = np.floor((dest + 0.5) / scale).astype(np.intp)
    return _readable_indices(index + first, mode, readable_len)


def _readable_indices(index, mode, readable_len):
    """``index`` into the ``readable_len`` readable samples, mapped past
    them by ``mode``, or -1 where ``constant`` fills."""
    before = max(0, -int(index.min()))
    after = max(0, int(index.max()) - readable_len + 1)
    kwargs = {"constant_values": -1} if mode == "constant" else {}
    padded = np.pad(np.arange(readable_len), (before, after), mode, **kwargs)
    return padded[index + before]


def _reference(
    readable,
    size,
    scale=None,
    mode=DEFAULT_MODE,
    constant_values=0,
    channel_axis=None,
    window=None,
):
    """Nearest resize of the window ``(top, left, rows, cols)`` of
    ``readable`` to ``size``, reading ``readable`` past the window and
    padding past ``readable``. Without ``window`` the window is all of
    ``readable``."""
    rows_axis, cols_axis = (1, 2) if channel_axis == 0 else (0, 1)
    if window is None:
        window = (0, 0, readable.shape[rows_axis], readable.shape[cols_axis])
    top, left, in_rows, in_cols = window
    scale_rows, scale_cols = (None, None) if scale is None else scale
    rows = _source_indices(
        in_rows, size[0], scale_rows, mode, top, readable.shape[rows_axis]
    )
    cols = _source_indices(
        in_cols, size[1], scale_cols, mode, left, readable.shape[cols_axis]
    )
    out = np.take(
        np.take(readable, np.maximum(rows, 0), rows_axis),
        np.maximum(cols, 0),
        cols_axis,
    )
    fill_mask = (rows[:, None] < 0) | (cols[None, :] < 0)
    if channel_axis == 0:
        fill = np.broadcast_to(np.ravel(constant_values), (out.shape[0],))
        out[:, fill_mask] = fill[:, None]
    else:
        out[fill_mask] = constant_values
    return out


def _bilinear_indices(input_len, output_len, scale, mode, first, readable_len):
    """The two readable indices each output index on one axis reads, -1
    where ``constant`` fills, and the weight of the second, as
    ``_source_indices`` places the input."""
    dest = np.arange(output_len, dtype=np.float64)
    if scale is None:
        source = ((2 * dest + 1) * input_len - output_len) / (2 * output_len)
    else:
        source = (dest + 0.5) / scale - 0.5
    index = np.floor(source)
    weight = (source - index).astype(np.float32)
    index = index.astype(np.intp) + first
    return (
        _readable_indices(index, mode, readable_len),
        _readable_indices(index + 1, mode, readable_len),
        weight,
    )


def _bilinear_reference(
    readable, size, scale=None, mode=DEFAULT_MODE, constant_values=0, window=None
):
    """Bilinear resize, in float64, of the window ``(top, left, rows,
    cols)`` of ``readable``, channels last, as ``_reference`` reads it.
    An integer result is rounded and saturated to ``readable``'s dtype."""
    if window is None:
        window = (0, 0, readable.shape[0], readable.shape[1])
    top, left, in_rows, in_cols = window
    scale_rows, scale_cols = (None, None) if scale is None else scale
    row_first, row_second, row_weight = _bilinear_indices(
        in_rows, size[0], scale_rows, mode, top, readable.shape[0]
    )
    col_first, col_second, col_weight = _bilinear_indices(
        in_cols, size[1], scale_cols, mode, left, readable.shape[1]
    )
    src = readable.astype(np.float64)
    fill = np.ravel(constant_values).astype(np.float64)
    if src.ndim == 2:
        fill = fill[0]
    row_weight = row_weight.reshape((-1,) + (1,) * (src.ndim - 1))
    col_weight = col_weight.reshape((-1,) + (1,) * (src.ndim - 2))

    def samples(rows, cols):
        out = src[np.maximum(rows, 0)][:, np.maximum(cols, 0)]
        out[(rows[:, None] < 0) | (cols[None, :] < 0)] = fill
        return out

    def along_cols(rows):
        first = samples(rows, col_first)
        return first + col_weight * (samples(rows, col_second) - first)

    upper = along_cols(row_first)
    out = upper + row_weight * (along_cols(row_second) - upper)
    dtype = readable.dtype
    if dtype.kind in "iu":
        info = np.iinfo(dtype)
        return np.clip(np.rint(out), info.min, info.max).astype(dtype)
    return out.astype(dtype)


def _area_taps(input_len, output_len, scale, mode, first, readable_len):
    """The readable indices each output index on one axis averages, -1
    where ``constant`` fills, and their weights, as ``(output_len, k)``
    arrays padded with weight 0: output index ``d`` covers ``d / scale``
    to ``(d + 1) / scale``, and input index ``i`` weighs its overlap with
    that times ``scale``."""
    if scale is None:
        scale = output_len / input_len
    taps = []
    for dest in range(output_len):
        start, end = dest / scale, (dest + 1) / scale
        index = np.arange(np.floor(start), np.ceil(end))
        overlap = np.minimum(end, index + 1) - np.maximum(start, index)
        keep = overlap > 1e-9
        taps.append((index[keep].astype(np.intp), overlap[keep] * scale))
    width = max(len(index) for index, _ in taps)
    indices = np.zeros((output_len, width), np.intp)
    weights = np.zeros((output_len, width))
    for dest, (index, weight) in enumerate(taps):
        indices[dest, : len(index)] = index
        weights[dest, : len(weight)] = weight
    return _readable_indices(indices + first, mode, readable_len), weights


def _area_two_tap_taps(input_len, output_len, scale, mode, first, readable_len):
    """OpenCV's ``INTER_AREA`` where an axis grows, as ``_area_taps``
    gives taps: output index ``d`` reads ``s = floor(d / scale)`` and
    ``s + 1``, and the weight of ``s + 1`` is the part of ``f = d + 1 -
    (s + 1) scale`` past its integer part when ``f`` is positive."""
    dest = np.arange(output_len)
    if scale is None:
        first_index = dest * input_len // output_len
        reach = ((dest + 1) * input_len - (first_index + 1) * output_len) / input_len
    else:
        first_index = np.floor(dest / scale).astype(np.intp)
        reach = (dest + 1) - (first_index + 1) * scale
    weight = np.where(reach <= 1e-9, 0.0, reach - np.floor(reach))
    indices = np.stack([first_index, first_index + 1], 1) + first
    weights = np.stack([1 - weight, weight], 1)
    return _readable_indices(indices, mode, readable_len), weights


def _bilinear_taps(input_len, output_len, scale, mode, first, readable_len):
    """``_bilinear_indices`` as ``_area_taps`` gives taps."""
    first_index, second, weight = _bilinear_indices(
        input_len, output_len, scale, mode, first, readable_len
    )
    weight = weight.astype(np.float64)
    return np.stack([first_index, second], 1), np.stack([1 - weight, weight], 1)


def _taps_reference(readable, rows, cols, constant_values=0):
    """The separable resize of ``readable``, channels last, in float64:
    output ``(r, c)`` sums the samples the taps ``rows[r]`` and ``cols[c]``
    name times both weights, with ``constant_values`` for a tap at -1. An
    integer result is rounded and saturated to ``readable``'s dtype."""
    src = readable.astype(np.float64)

    def matrix(taps, length):
        index, weight = taps
        out = np.zeros((index.shape[0], length))
        valid = index >= 0
        np.add.at(out, (np.nonzero(valid)[0], index[valid]), weight[valid])
        return out

    row_matrix = matrix(rows, src.shape[0])
    col_matrix = matrix(cols, src.shape[1])
    out = np.einsum("ri,ij...,cj->rc...", row_matrix, src, col_matrix)
    fill = np.ravel(constant_values).astype(np.float64)
    if src.ndim == 2:
        fill = fill[0]
    filled = 1 - row_matrix.sum(1)[:, None] * col_matrix.sum(1)[None, :]
    out = out + filled.reshape(filled.shape + (1,) * (src.ndim - 2)) * fill
    dtype = readable.dtype
    if dtype.kind in "iu":
        info = np.iinfo(dtype)
        return np.clip(np.rint(out), info.min, info.max).astype(dtype)
    return out.astype(dtype)


def _filtered_reference(
    readable,
    size,
    filters,
    scale=None,
    mode=DEFAULT_MODE,
    constant_values=0,
    window=None,
):
    """``_taps_reference`` of the window ``(top, left, rows, cols)`` of
    ``readable``, as ``_bilinear_reference`` reads it, with the taps of
    each axis from ``filters``, a pair of tap functions such as
    ``_area_taps``."""
    if window is None:
        window = (0, 0, readable.shape[0], readable.shape[1])
    top, left, in_rows, in_cols = window
    scale_rows, scale_cols = (None, None) if scale is None else scale
    row_filter, col_filter = filters
    rows = row_filter(in_rows, size[0], scale_rows, mode, top, readable.shape[0])
    cols = col_filter(in_cols, size[1], scale_cols, mode, left, readable.shape[1])
    return _taps_reference(readable, rows, cols, constant_values)


def _auto_filters(input_shape, size, scale=None):
    """The tap function ``auto`` uses on each axis: area where the axis
    shrinks, bilinear otherwise."""
    scales = (
        (size[0] / input_shape[0], size[1] / input_shape[1]) if scale is None else scale
    )
    return tuple(_area_taps if axis < 1 else _bilinear_taps for axis in scales)


def _grow_codes(dtype):
    """How many codes an integer resize that grows an axis may differ by."""
    return UINT16_GROW_CODES if np.dtype(dtype) == np.uint16 else 1


def _assert_bilinear_close(got, expected, codes=1):
    """Integers within ``codes``, float16 and float32 within their
    rounding."""
    assert got.dtype == expected.dtype
    if got.dtype.kind in "iu":
        diff = np.abs(got.astype(np.int64) - expected.astype(np.int64))
        assert diff.max() <= codes
    elif got.dtype == np.float16:
        np.testing.assert_allclose(got, expected, rtol=2e-3, atol=1e-3)
    else:
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("shape", [(8, 10, 3), (8, 10), (37, 53, 4)])
@pytest.mark.parametrize("size", [(3, 4), (13, 17), (3, 25), (1, 1), (64, 7)])
def test_nearest_with_size_matches_reference(shape, size):
    x = _image(shape)
    got = mu.resize(Array(x), size, interpolation="nearest").realize()
    np.testing.assert_array_equal(got, _reference(x, size))


@pytest.mark.parametrize(
    "scale, expected_size",
    [(0.5, (5, 3)), ((1.5, 2.25), (15, 15)), (3, (30, 21)), ((0.3, 1), (3, 7))],
)
def test_nearest_with_scale_alone_takes_the_integer_part(scale, expected_size):
    x = _image((10, 7, 3))
    got = mu.resize(Array(x), scale=scale, interpolation="nearest").realize()
    assert got.shape[:2] == expected_size
    np.testing.assert_array_equal(got, _reference(x, expected_size))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "size, scale", [((9, 14), (0.5, 1.5)), ((12, 3), (2.0, 0.25)), ((4, 6), (0.3, 0.7))]
)
def test_nearest_past_the_edge_follows_the_pad_mode(mode, size, scale):
    x = _image((5, 6, 3))
    got = mu.resize(
        Array(x),
        size,
        scale=scale,
        interpolation="nearest",
        mode=mode,
        constant_values=0.25,
    ).realize()
    np.testing.assert_array_equal(
        got, _reference(x, size, scale, mode, constant_values=0.25)
    )


def test_constant_fills_one_value_per_channel():
    x = _image((5, 6, 3))
    fill = [0.1, 0.2, 0.3]
    got = mu.resize(
        Array(x),
        (9, 14),
        scale=(0.5, 1.5),
        interpolation="nearest",
        mode="constant",
        constant_values=fill,
    ).realize()
    np.testing.assert_array_equal(
        got,
        _reference(
            x, (9, 14), (0.5, 1.5), "constant", constant_values=np.float32(fill)
        ),
    )


@pytest.mark.parametrize("mode", MODES)
def test_channels_first(mode):
    x = _image((3, 5, 6))
    fill = [0.1, 0.2, 0.3]
    got = mu.resize(
        Array(x, channel_axis=0),
        (9, 14),
        scale=(0.5, 1.5),
        interpolation="nearest",
        mode=mode,
        constant_values=fill,
    ).realize()
    expected = _reference(
        x, (9, 14), (0.5, 1.5), mode, constant_values=np.float32(fill), channel_axis=0
    )
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", ["reflect", "constant"])
def test_every_dtype_copies_its_samples(dtype, mode):
    x = _image((9, 11, 3), dtype)
    got = mu.resize(
        Array(x),
        (7, 20),
        scale=(0.7, 1.7),
        interpolation="nearest",
        mode=mode,
        constant_values=7,
    ).realize()
    assert got.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(
        got, _reference(x, (7, 20), (0.7, 1.7), mode, constant_values=7)
    )


def test_a_window_reads_its_parent_past_its_edge_and_pads_past_the_canvas():
    parent = _image((12, 15, 3))
    window = (4, 5, 3, 4)
    top, left, rows, cols = window
    for mode in MODES:
        windowed = Array(parent).window(left=left, top=top, width=cols, height=rows)
        got = mu.resize(
            windowed, (9, 13), scale=(0.4, 0.5), interpolation="nearest", mode=mode
        ).realize()
        expected = _reference(parent, (9, 13), (0.4, 0.5), mode, window=window)
        np.testing.assert_array_equal(got, expected, err_msg=mode)


@pytest.mark.parametrize("mode", MODES)
def test_a_slice_resizes_as_a_copy_of_it(mode):
    x = _image((12, 15, 3))
    sliced = mu.resize(
        Array(x)[4:7, 5:9],
        (9, 13),
        scale=(0.4, 0.5),
        interpolation="nearest",
        mode=mode,
    ).realize()
    copied = mu.resize(
        Array(x[4:7, 5:9].copy()),
        (9, 13),
        scale=(0.4, 0.5),
        interpolation="nearest",
        mode=mode,
    ).realize()
    np.testing.assert_array_equal(sliced, copied)


@pytest.mark.parametrize("size", [(12, 7), (6, 21), (18, 14)])
def test_area_growing_by_whole_numbers_is_nearest(size):
    x = _image((6, 7, 3))
    area = mu.resize(Array(x), size, interpolation="area").realize()
    nearest = mu.resize(Array(x), size, interpolation="nearest").realize()
    np.testing.assert_array_equal(area, nearest)


@pytest.mark.parametrize("interpolation", ["auto", "nearest", "area", "bilinear"])
@pytest.mark.parametrize(
    "size, scale", [((6, 7), None), (None, 1), ((6, 7), 1.0), ((6, 7), (1, 1))]
)
def test_a_copy_is_the_input_itself(interpolation, size, scale):
    x = Array(_image((6, 7, 3)))
    assert mu.resize(x, size, scale=scale, interpolation=interpolation) is x


def test_a_copy_checks_its_arguments():
    x = Array(_image((6, 7, 3)))
    with pytest.raises(ValueError):
        mu.resize(x, (6, 7), interpolation="cubic")
    with pytest.raises(ValueError):
        mu.resize(x, (6, 7), mode="wrap")


def test_the_same_size_at_another_scale_is_not_a_copy():
    x = _image((6, 7, 3))
    got = mu.resize(Array(x), (6, 7), scale=0.5, interpolation="nearest").realize()
    np.testing.assert_array_equal(got, _reference(x, (6, 7), (0.5, 0.5)))
    assert not np.array_equal(got, x)


@pytest.mark.parametrize("shape", [(8, 10, 3), (8, 10), (37, 53, 4)])
@pytest.mark.parametrize("size", [(3, 4), (13, 17), (3, 25), (1, 1), (64, 7)])
def test_bilinear_with_size_matches_reference(shape, size):
    x = _image(shape)
    got = mu.resize(Array(x), size, interpolation="bilinear").realize()
    _assert_bilinear_close(got, _bilinear_reference(x, size))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "size, scale", [((9, 14), (0.5, 1.5)), ((12, 3), (2.0, 0.25)), ((4, 6), (0.3, 0.7))]
)
def test_bilinear_past_the_edge_follows_the_pad_mode(mode, size, scale):
    x = _image((5, 6, 3))
    fill = [0.1, 0.2, 0.3]
    got = mu.resize(
        Array(x),
        size,
        scale=scale,
        interpolation="bilinear",
        mode=mode,
        constant_values=fill,
    ).realize()
    _assert_bilinear_close(
        got, _bilinear_reference(x, size, scale, mode, constant_values=fill)
    )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", ["reflect", "constant"])
def test_bilinear_of_every_dtype_rounds_to_its_dtype(dtype, mode):
    x = _image((9, 11, 3), dtype)
    got = mu.resize(
        Array(x),
        (7, 20),
        scale=(0.7, 1.7),
        interpolation="bilinear",
        mode=mode,
        constant_values=7 if np.dtype(dtype).kind == "u" else 0.25,
    ).realize()
    expected = _bilinear_reference(
        x,
        (7, 20),
        (0.7, 1.7),
        mode,
        constant_values=7 if np.dtype(dtype).kind == "u" else 0.25,
    )
    _assert_bilinear_close(got, expected, _grow_codes(dtype))


def test_bilinear_of_channels_first():
    x = _image((3, 5, 6))
    got = mu.resize(
        Array(x, channel_axis=0), (9, 14), interpolation="bilinear"
    ).realize()
    expected = np.moveaxis(_bilinear_reference(np.moveaxis(x, 0, -1), (9, 14)), -1, 0)
    _assert_bilinear_close(got, expected)


def test_bilinear_of_a_window_reads_its_parent_past_its_edge():
    parent = _image((12, 15, 3))
    window = (4, 5, 3, 4)
    top, left, rows, cols = window
    for mode in MODES:
        windowed = Array(parent).window(left=left, top=top, width=cols, height=rows)
        got = mu.resize(
            windowed, (9, 13), scale=(2.5, 0.5), interpolation="bilinear", mode=mode
        ).realize()
        expected = _bilinear_reference(parent, (9, 13), (2.5, 0.5), mode, window=window)
        _assert_bilinear_close(got, expected)


@pytest.mark.parametrize("size", [(13, 7), (12, 14), (6, 20)])
def test_auto_with_no_shrinking_axis_is_bilinear(size):
    x = _image((6, 7, 3))
    auto = mu.resize(Array(x), size).realize()
    bilinear = mu.resize(Array(x), size, interpolation="bilinear").realize()
    np.testing.assert_array_equal(auto, bilinear)


AREA = (_area_taps, _area_taps)
TWO_TAP = (_area_two_tap_taps, _area_two_tap_taps)


@pytest.mark.parametrize("shape", [(8, 10, 3), (8, 10), (37, 53, 4)])
@pytest.mark.parametrize("size", [(3, 4), (8, 5), (4, 10), (3, 1), (5, 7)])
def test_area_with_size_matches_reference(shape, size):
    x = _image(shape)
    got = mu.resize(Array(x), size, interpolation="area").realize()
    _assert_bilinear_close(got, _filtered_reference(x, size, AREA))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "size, scale", [((4, 5), (0.3, 0.35)), ((6, 12), (0.5, 1.0)), ((3, 4), (0.25, 0.3))]
)
def test_area_past_the_edge_follows_the_pad_mode(mode, size, scale):
    x = _image((10, 12, 3))
    fill = [0.1, 0.2, 0.3]
    got = mu.resize(
        Array(x),
        size,
        scale=scale,
        interpolation="area",
        mode=mode,
        constant_values=fill,
    ).realize()
    expected = _filtered_reference(x, size, AREA, scale, mode, constant_values=fill)
    _assert_bilinear_close(got, expected)


@pytest.mark.parametrize(
    "size, scale",
    [((9, 8), None), ((15, 20), None), ((9, 3), None), ((10, 13), (1.7, 1.6))],
)
def test_area_where_an_axis_grows_is_the_two_tap_filter(size, scale):
    x = _image((6, 8, 3))
    got = mu.resize(Array(x), size, scale=scale, interpolation="area").realize()
    _assert_bilinear_close(got, _filtered_reference(x, size, TWO_TAP, scale))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "size, scale",
    [((4, 30), None), ((25, 5), None), ((4, 30), (0.35, 2.3)), ((3, 7), None)],
)
def test_auto_shrinks_by_area_and_grows_by_bilinear(mode, size, scale):
    x = _image((10, 12, 3))
    got = mu.resize(Array(x), size, scale=scale, mode=mode).realize()
    filters = _auto_filters(x.shape, size, scale)
    _assert_bilinear_close(got, _filtered_reference(x, size, filters, scale, mode))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("size", [(4, 5), (5, 14)])
def test_area_of_every_dtype_rounds_to_its_dtype(dtype, size):
    x = _image((9, 11, 3), dtype)
    got = mu.resize(Array(x), size, interpolation="area").realize()
    grows = max(size[0] / 9, size[1] / 11) > 1
    filters = TWO_TAP if grows else AREA
    codes = _grow_codes(dtype) if grows else 1
    _assert_bilinear_close(got, _filtered_reference(x, size, filters), codes)


def test_area_of_channels_first():
    x = _image((3, 10, 12))
    got = mu.resize(Array(x, channel_axis=0), (4, 5), interpolation="area").realize()
    expected = np.moveaxis(
        _filtered_reference(np.moveaxis(x, 0, -1), (4, 5), AREA), -1, 0
    )
    _assert_bilinear_close(got, expected)


@pytest.mark.parametrize(
    "interpolation, size, scale",
    [
        ("area", (3, 4), (0.4, 0.5)),
        ("auto", (3, 9), (0.4, 1.5)),
        ("auto", (9, 3), (1.5, 0.4)),
    ],
)
def test_area_of_a_window_reads_its_parent_past_its_edge(interpolation, size, scale):
    parent = _image((16, 18, 3))
    window = (4, 5, 6, 6)
    top, left, rows, cols = window
    filters = (
        AREA if interpolation == "area" else _auto_filters((rows, cols), size, scale)
    )
    for mode in MODES:
        windowed = Array(parent).window(left=left, top=top, width=cols, height=rows)
        got = mu.resize(
            windowed, size, scale=scale, interpolation=interpolation, mode=mode
        ).realize()
        expected = _filtered_reference(
            parent, size, filters, scale, mode, window=window
        )
        _assert_bilinear_close(got, expected)


@pytest.mark.parametrize("factor", [16, 32, 256, 4096])
def test_a_large_area_shrink_is_the_block_mean(factor):
    x = _image((2 * factor, 3))
    got = mu.resize(Array(x), (2, 3), interpolation="area").realize()
    expected = x.reshape(2, factor, 3).mean(axis=1, dtype=np.float64).astype(np.float32)
    np.testing.assert_allclose(got, expected, rtol=1e-5)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "size, scale, interpolation",
    [
        ((2, 7), None, "area"),
        ((1, 1), None, "area"),
        ((3, 4), None, "area"),
        ((2, 14), None, "auto"),
        ((6, 7), (0.05, 1.0), "auto"),
        ((4, 3), (0.04, 0.3), "area"),
    ],
)
def test_a_large_area_shrink_matches_reference(mode, size, scale, interpolation):
    x = _image((83, 7, 3))
    fill = [0.1, 0.2, 0.3]
    got = mu.resize(
        Array(x),
        size,
        scale=scale,
        interpolation=interpolation,
        mode=mode,
        constant_values=fill,
    ).realize()
    filters = AREA if interpolation == "area" else _auto_filters(x.shape, size, scale)
    expected = _filtered_reference(x, size, filters, scale, mode, constant_values=fill)
    _assert_bilinear_close(got, expected)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"size": (0, 4)},
        {"size": (4, -1)},
        {"size": (4, 4, 4)},
        {"scale": 0},
        {"scale": (1.0, -2.0)},
        {"scale": float("inf")},
        {"scale": 0.01},
        {"size": (4, 4), "mode": "constant", "constant_values": [1, 2]},
    ],
)
def test_invalid_arguments_raise_value_error(kwargs):
    x = Array(_image((6, 7, 3)))
    with pytest.raises(ValueError):
        mu.resize(x, interpolation="nearest", **kwargs)


def test_size_or_scale_is_required():
    with pytest.raises(TypeError):
        mu.resize(Array(_image((6, 7))))


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize("size", [(3, 4), (13, 17), (5, 31), (100, 3)])
def test_nearest_matches_opencv_nearest_exact(dtype, size):
    cv2 = pytest.importorskip("cv2")
    x = _image((37, 29, 3), dtype)
    got = mu.resize(Array(x), size, interpolation="nearest").realize()
    expected = cv2.resize(x, (size[1], size[0]), interpolation=cv2.INTER_NEAREST_EXACT)
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("size", [(3, 4), (13, 17), (5, 31), (100, 3)])
def test_bilinear_matches_opencv_linear(dtype, size):
    """In the default mode, ``edge``, as OpenCV reads past the edge."""
    cv2 = pytest.importorskip("cv2")
    x = _image((37, 29, 3), dtype)
    got = mu.resize(Array(x), size, interpolation="bilinear").realize()
    expected = cv2.resize(x, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)
    _assert_bilinear_close(got, expected)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize(
    "size",
    [
        (16, 12),
        (4, 3),
        (13, 7),
        (5, 20),
        (19, 14),
        (60, 45),
        (100, 3),
        (74, 29),
        (1, 1),
    ],
)
def test_area_matches_opencv_area(dtype, size):
    """Shrinks by whole numbers and not, grows, and a grow with a shrink.
    OpenCV drops a part of a pixel under 1e-3 from an average, and runs
    its integer paths in fixed point."""
    _assert_area_matches_opencv(_image((32, 24, 3), dtype), size)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("size", [(7, 5), (1, 1), (37, 3), (3, 400), (2, 900)])
def test_a_large_area_shrink_matches_opencv_area(dtype, size):
    """Windows of up to 600 rows, which run as levels of at most 16, and
    a shrink of the rows with a grow of the columns."""
    _assert_area_matches_opencv(_image((600, 400, 3), dtype), size)


def _assert_area_matches_opencv(x, size):
    """``mu.resize`` of ``x`` to ``size`` by area is ``cv2.INTER_AREA``,
    within 1 for an integer dtype, ``_grow_codes`` where an axis grows,
    and 1e-3 for float32."""
    cv2 = pytest.importorskip("cv2")
    got = mu.resize(Array(x), size, interpolation="area").realize()
    expected = cv2.resize(x, (size[1], size[0]), interpolation=cv2.INTER_AREA)
    assert got.dtype == expected.dtype
    if x.dtype.kind == "u":
        grows = size[0] > x.shape[0] or size[1] > x.shape[1]
        diff = np.abs(got.astype(np.int64) - expected.astype(np.int64))
        assert diff.max() <= (_grow_codes(x.dtype) if grows else 1)
    else:
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-3)
