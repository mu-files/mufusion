"""``composite(base, (origin, source), ...)`` against NumPy slice assignment.

``origin`` is ``(row, col)``, or ``(col,)`` on a 1D base. A placement may
end with the dest channel of each of that source's channels, on a packed
or a CHW base.
"""

from __future__ import annotations

import numpy as np
import pytest

import mufusion as mu
from mufusion._array import Array
from mufusion._engines.ops import Op

_RNG = np.random.default_rng(4)


def _image(shape, dtype):
    if np.dtype(dtype).kind == "f":
        return _RNG.random(shape).astype(dtype)
    return _RNG.integers(0, 256, shape).astype(dtype)


def test_mono_and_rgb_match_slice_assignment():
    for dtype in (np.uint8, np.float32, np.bool_):
        mono_base = _image((6, 8), dtype)
        mono_src = _image((3, 4), dtype)
        mono = mono_base.copy()
        mono[1:4, 2:6] = mono_src
        got = mu.composite(mono_base, ((1, 2), mono_src)).realize()
        np.testing.assert_array_equal(got, mono)

        rgb_base = _image((6, 8, 3), dtype)
        rgb_src = _image((3, 4, 3), dtype)
        rgb = rgb_base.copy()
        rgb[1:4, 2:6] = rgb_src
        got = Array(rgb_base).composite(((1, 2), rgb_src)).realize()
        np.testing.assert_array_equal(got, rgb)


def test_a_later_source_overwrites_the_overlap():
    base = np.zeros((6, 8), np.float32)
    expected = base.copy()
    expected[1:5, 1:5] = 1
    expected[2:5, 3:6] = 2
    got = (
        Array(base)
        .composite(
            ((1, 1), np.full((4, 4), 1, np.float32)),
            ((2, 3), np.full((3, 3), 2, np.float32)),
        )
        .realize()
    )
    np.testing.assert_array_equal(got, expected)


def test_a_source_covering_the_base_replaces_it():
    base = _image((4, 5, 3), np.float32)
    src = _image((4, 5, 3), np.float32)
    got = Array(base).composite(((0, 0), src)).realize()
    np.testing.assert_array_equal(got, src)


def test_a_view_and_a_lazy_source_match_their_pixels():
    other = _image((8, 10, 4), np.uint8)
    base = np.zeros((4, 5, 3), np.uint8)
    viewed = other[:4, :5, :3]
    expected = base.copy()
    expected[:] = viewed
    np.testing.assert_array_equal(
        Array(base).composite(((0, 0), viewed)).realize(), expected
    )

    strided = other[::2, ::-1, :3]
    canvas = np.zeros(strided.shape, np.uint8)
    canvas[:] = strided
    got = Array(np.zeros_like(canvas)).composite(((0, 0), strided)).realize()
    np.testing.assert_array_equal(got, canvas)

    patch = np.arange(12, dtype=np.float32).reshape(3, 4)
    lazy_base = np.ones((5, 6), np.float32)
    lazy = lazy_base.copy()
    lazy[1:4, 1:5] = patch * np.float32(2)
    got = Array(lazy_base).composite(((1, 1), Array(patch) * np.float32(2))).realize()
    np.testing.assert_array_equal(got, lazy)


_DTYPES = (np.uint8, np.uint16, np.float16, np.float32, np.bool_)


def _values(dtype, shape):
    """Samples of ``dtype`` with fractions, negatives and values past the
    smaller dtypes' ranges where ``dtype`` has them."""
    cycle = {
        np.bool_: [0, 1, 1],
        np.uint8: [0, 1, 7, 200, 255],
        np.uint16: [0, 1, 300, 40000, 65535],
        np.float16: [0.0, -1.5, 2.75, 300.5, 60000.0, 0.25],
        np.float32: [0.0, -1.5, 2.75, 300.5, 1e6, -7.25, 70000.0, 0.4],
    }[dtype]
    size = int(np.prod(shape))
    return np.resize(np.array(cycle), size).reshape(shape).astype(dtype)


def _saturated(base_dtype, values):
    """``values`` as NumPy assigns them into ``base_dtype``, with a value
    outside an integer dtype's range saturated to it rather than wrapped."""
    if np.dtype(base_dtype).kind == "u":
        info = np.iinfo(base_dtype)
        values = np.clip(np.trunc(values.astype(np.float64)), info.min, info.max)
    return values


def _placed(base, source):
    """``source`` written into ``base`` at rows 1.. and columns 2.."""
    return mu.composite(base, ((1, 2), source))


def _assigned_into(base, source):
    """``_placed`` as a NumPy slice assignment."""
    out = base.copy()
    height, width = source.shape[:2]
    out[1 : 1 + height, 2 : 2 + width] = source
    return out


def test_a_source_of_every_dtype_is_cast_into_every_base_dtype():
    for base_dtype in _DTYPES:
        for source_dtype in _DTYPES:
            for base_shape, source_shape in (((4, 6), (2, 3)), ((4, 6, 3), (2, 3, 3))):
                base = _values(base_dtype, base_shape)[::-1].copy()
                source = _values(source_dtype, source_shape)
                got = _placed(Array(base), Array(source))
                assert got.dtype == base_dtype
                assert got._node.op is Op.composite
                assert got._node.inputs[1].dtype == source_dtype
                with np.errstate(over="ignore"):  # 1e6 is inf in float16, in mu too.
                    expected = _assigned_into(base, _saturated(base_dtype, source))
                np.testing.assert_array_equal(
                    got.realize(), expected, err_msg=f"{source_dtype} into {base_dtype}"
                )


def test_a_cast_source_matches_numpy_where_numpy_does_not_wrap():
    """Where NumPy's assignment neither wraps nor is undefined, ``mu``
    matches it with no saturation step in between."""
    base = np.zeros((3, 5, 3), np.uint8)
    source = np.array([[0.0, 1.9, 254.99], [7.5, 100.25, 3.0]], np.float32)
    source = np.repeat(source[..., None], 3, axis=-1)
    np.testing.assert_array_equal(
        _placed(Array(base), Array(source)).realize(), _assigned_into(base, source)
    )


def test_rgb_into_rgba_leaves_alpha():
    base = np.zeros((4, 5, 4), np.float32)
    base[..., 3] = 0.5
    rgb = _image((3, 4, 3), np.float32)
    expected = base.copy()
    expected[1:4, 1:5, :3] = rgb
    got = Array(base).composite(((1, 1), rgb)).realize()
    np.testing.assert_array_equal(got, expected)


def test_three_mono_sources_match_stack():
    channels = [_image((3, 4), np.float32) for _ in range(3)]
    base = mu.zeros((3, 4, 3), dtype=np.float32)
    got = base.composite(
        ((0, 0), channels[0], [0]),
        ((0, 0), channels[1], [1]),
        ((0, 0), channels[2], [2]),
    ).realize()
    np.testing.assert_array_equal(got, np.stack(channels, axis=-1))


def test_scatter_channels_write_the_named_dest_channels():
    base = np.zeros((2, 3, 4), np.float32)
    two = _image((2, 3, 2), np.float32)
    expected = base.copy()
    expected[:, :, [0, 2]] = two
    got = Array(base).composite(((0, 0), two, [0, 2])).realize()
    np.testing.assert_array_equal(got, expected)


def test_full_and_broadcast_to_are_sources():
    base = mu.zeros((5, 6, 3), dtype=np.float32)
    color = mu.full((2, 3, 3), (0.2, 0.7, 0.4))
    mono = Array(np.full((2, 3, 1), 0.5, np.float32))
    stretched = mu.broadcast_to(mono, (2, 3, 3))
    got = base.composite(((1, 1), color), ((3, 2), stretched)).realize()
    expected = np.zeros((5, 6, 3), np.float32)
    expected[1:3, 1:4] = (0.2, 0.7, 0.4)
    expected[3:5, 2:5] = 0.5
    np.testing.assert_array_equal(got, expected)


def test_a_one_dimensional_origin_is_the_column():
    base = np.arange(8, dtype=np.float32)
    src = np.array([9, 8, 7], np.float32)
    expected = base.copy()
    expected[2:5] = src
    np.testing.assert_array_equal(
        Array(base).composite(((2,), src)).realize(), expected
    )


def test_the_result_keeps_the_base_origin_and_leaves_the_base_unchanged():
    raw = np.zeros((4, 5), np.float32)
    base = Array(raw, origin=(3, 7))
    out = base.composite(((1, 2), np.ones((2, 2), np.float32)))
    assert out.shape == base.shape
    assert out.dtype == base.dtype
    assert out.meta.origin == (3, 7)
    assert out.meta.canvas == base.meta.canvas
    out.realize()
    np.testing.assert_array_equal(raw, np.zeros((4, 5), np.float32))


def test_a_source_past_the_edge_raises_numpys_error():
    base = np.zeros((4, 5, 3), np.float32)
    patch = np.zeros((2, 2, 3), np.float32)
    for row, col in ((3, 0), (0, 4), (-1, 0)):
        with pytest.raises(ValueError):
            base.copy()[row : row + 2, col : col + 2] = patch
        with pytest.raises(ValueError):
            mu.composite(base, ((row, col), patch))
    with pytest.raises(IndexError):
        base.copy()[0:2, 0:2, [1, 2, 3]] = patch
    with pytest.raises(IndexError):
        mu.composite(base, ((0, 0), patch, [1, 2, 3]))


def test_a_negative_origin_that_fits_counts_from_the_end():
    base = np.zeros((4, 5, 3), np.float32)
    patch = _image((2, 2, 3), np.float32)
    expected = base.copy()
    expected[-4:-2, -5:-3, [-1, 0, 1]] = patch
    got = mu.composite(base, ((-4, -5), patch, [-1, 0, 1])).realize()
    np.testing.assert_array_equal(got, expected)


def test_a_one_row_source_wholly_past_the_edge_is_not_supported():
    base = np.zeros((4, 5), np.float32)
    row = np.ones((1, 5), np.float32)
    base.copy()[4:5, 0:5] = row
    with pytest.raises(NotImplementedError):
        mu.composite(base, ((4, 0), row))


def _chw(samples):
    return Array(samples, channel_axis=0)


def test_a_chw_base_matches_slice_assignment():
    for dtype in (np.uint8, np.float32, np.bool_):
        base = _image((3, 6, 8), dtype)
        rgb = _image((3, 2, 3), dtype)
        mono = _image((2, 3), dtype)
        expected = base.copy()
        expected[:, 1:3, 2:5] = rgb
        expected[2, 3:5, 4:7] = mono
        got = _chw(base).composite(((1, 2), _chw(rgb)), ((3, 4), mono, [2])).realize()
        np.testing.assert_array_equal(got, expected)


def test_the_same_placements_on_a_packed_and_a_chw_base():
    base = _image((6, 8, 3), np.float32)
    rgb = _image((2, 3, 3), np.float32)
    mono = _image((2, 3), np.float32)
    placements = (((1, 2), rgb), ((3, 4), mono, [2]))
    packed = Array(base).composite(*placements).realize()
    chw_placements = (((1, 2), _chw(rgb.transpose(2, 0, 1).copy())), placements[1])
    chw = _chw(base.transpose(2, 0, 1).copy()).composite(*chw_placements).realize()
    np.testing.assert_array_equal(chw, packed.transpose(2, 0, 1))


def test_three_mono_sources_stack_into_chw_channels():
    channels = [_image((3, 4), np.float32) for _ in range(3)]
    base = _chw(np.zeros((3, 3, 4), np.float32))
    got = base.composite(
        *(((0, 0), mono, [c]) for c, mono in enumerate(channels))
    ).realize()
    np.testing.assert_array_equal(got, np.stack(channels, axis=0))


def test_chw_scatter_channels_write_the_named_channels():
    base = np.zeros((4, 2, 3), np.float32)
    two = _image((2, 2, 3), np.float32)
    expected = base.copy()
    expected[[0, 2]] = two
    got = _chw(base).composite(((0, 0), _chw(two), [0, 2])).realize()
    np.testing.assert_array_equal(got, expected)


def test_a_packed_base_takes_planes_from_a_chw_array():
    """Channels 0 and 2 of a packed base are the first and third planes of a CHW array."""
    base = _image((6, 8, 3), np.float32)
    planes = _image((3, 6, 8), np.float32)
    expected = base.copy()
    expected[:, :, 0] = planes[0]
    expected[:, :, 2] = planes[2]
    got = (
        Array(base)
        .composite(
            ((0, 0), planes[0], [0]),
            ((0, 0), planes[2], [2]),
        )
        .realize()
    )
    np.testing.assert_array_equal(got, expected)


def test_a_chw_base_takes_a_region_from_packed_channels():
    """A window of channels 0 and 2 on a CHW base comes from a packed array."""
    base = _image((3, 6, 8), np.float32)
    packed = _image((4, 5, 3), np.float32)
    expected = base.copy()
    expected[0, 1:5, 2:7] = packed[:, :, 0]
    expected[2, 1:5, 2:7] = packed[:, :, 2]
    got = (
        _chw(base)
        .composite(
            ((1, 2), packed[:, :, 0], [0]),
            ((1, 2), packed[:, :, 2], [2]),
        )
        .realize()
    )
    np.testing.assert_array_equal(got, expected)


def test_a_source_of_the_other_layout_raises_naming_the_transpose():
    packed_src = _image((2, 2, 3), np.float32)
    chw_base = _chw(np.zeros((3, 4, 5), np.float32))
    with pytest.raises(ValueError, match=r"transpose\(2, 0, 1\)"):
        chw_base.composite(((0, 0), packed_src))
    got = chw_base.composite(((0, 0), Array(packed_src).transpose(2, 0, 1))).realize()
    np.testing.assert_array_equal(got[:, :2, :2], packed_src.transpose(2, 0, 1))

    packed_base = Array(np.zeros((4, 5, 3), np.float32))
    with pytest.raises(ValueError, match=r"transpose\(1, 2, 0\)"):
        packed_base.composite(((0, 0), _chw(np.zeros((3, 2, 2), np.float32))))


def test_a_placement_without_its_own_tuple_raises():
    base = Array(np.zeros((4, 5), np.float32))
    with pytest.raises(TypeError, match=r"composite\(base, \(\(row, col\), source\)\)"):
        base.composite((1, 2), np.ones((2, 2), np.float32))


def test_a_call_without_a_source_raises():
    base = Array(np.zeros((2, 2), np.float32))
    with pytest.raises(ValueError, match="at least"):
        base.composite()


def _assigned(base, chw, *placements):
    """``base`` with each placement written by NumPy assignment. ``base``
    and each source are ndarrays in the base's layout; an origin entry is
    an int offset or an index list or mask."""
    out = base.copy()
    for (row, col), src in placements:
        height, width = src.shape[1:3] if chw and src.ndim == 3 else src.shape[:2]
        if isinstance(row, int) and isinstance(col, int):
            key = (slice(row, row + height), slice(col, col + width))
        elif isinstance(row, int):
            key = (slice(row, row + height), np.asarray(col))
        elif isinstance(col, int):
            key = (np.asarray(row), slice(col, col + width))
        else:
            key = np.ix_(row, col)
        out[(slice(None), *key) if chw else key] = src
    return out


def _composited(base, chw, *placements):
    """The same placements as ``_assigned``, through ``mu.composite``."""
    wrap = _chw if chw else Array
    sources = [
        (origin, wrap(src) if src.ndim == 3 else src) for origin, src in placements
    ]
    return wrap(base).composite(*sources).realize()


def _assert_lists_match(base_shape, *placements):
    """Packed and CHW, from the same packed samples."""
    base = _image(base_shape, np.float32)
    np.testing.assert_array_equal(
        _composited(base, False, *placements), _assigned(base, False, *placements)
    )
    if base.ndim == 3:
        planar = base.transpose(2, 0, 1).copy()
        chw_placements = [
            (origin, src.transpose(2, 0, 1).copy() if src.ndim == 3 else src)
            for origin, src in placements
        ]
        np.testing.assert_array_equal(
            _composited(planar, True, *chw_placements),
            _assigned(planar, True, *chw_placements),
        )


def test_index_lists_on_both_axes_match_np_ix():
    for channels in ((), (3,)):
        src = _image((3, 4, *channels), np.float32)
        _assert_lists_match((7, 9, *channels), (([5, 0, 2], [8, 1, 6, 2]), src))
        _assert_lists_match((7, 9, *channels), (([6, 5, 4], [3, 2, 1, 0]), src))


def test_an_index_list_on_one_axis_matches_assignment():
    src = _image((3, 4, 3), np.float32)
    _assert_lists_match((7, 9, 3), (([6, 0, 3], 2), src))
    _assert_lists_match((7, 9, 3), ((1, [8, 0, 4, 2]), src))
    _assert_lists_match((7, 9), (([6, 0, 3], 2), src[..., 0]))


def test_repeated_indices_write_the_later_source_row_and_column():
    src = _image((3, 4, 3), np.float32)
    _assert_lists_match((5, 6, 3), (([1, 3, 1], [0, 5, 0, 2]), src))


def test_negative_indices_count_from_the_end():
    src = _image((2, 3), np.float32)
    base = _image((6, 7), np.float32)
    expected = _assigned(base, False, (([4, 1], [6, 0, 2]), src))
    got = _composited(base, False, (([-2, 1], [-1, 0, -5]), src))
    np.testing.assert_array_equal(got, expected)


def test_a_boolean_mask_selects_rows_and_columns():
    rows = np.array([True, False, True, False, False, True])
    cols = np.array([False, True, True, False, False, True, False])
    src = _image((3, 3, 3), np.float32)
    _assert_lists_match((6, 7, 3), ((rows, cols), src))
    _assert_lists_match((6, 7, 3), ((rows, 4), src))


def test_a_listed_source_over_and_under_a_rect_source():
    listed = _image((3, 4, 3), np.float32)
    rect = _image((3, 3, 3), np.float32)
    _assert_lists_match((7, 9, 3), (([5, 0, 2], [8, 1, 6, 2]), listed), ((1, 1), rect))
    _assert_lists_match((7, 9, 3), ((1, 1), rect), (([5, 0, 2], [8, 1, 6, 2]), listed))
    _assert_lists_match(
        (7, 9, 3), (([5, 0, 2], [8, 1, 6, 2]), listed), (([2, 3, 4], 0), rect)
    )


def test_one_array_placed_several_ways():
    """One ``mu.Array`` placed by an offset, by index lists, and by an
    offset again is three inputs of the node, each with its own entry."""
    src = _image((2, 3, 3), np.float32)
    origins = ((0, 0), ([5, 3], [7, 4, 6]), (2, 2))
    for chw in (False, True):
        base = _image((6, 8, 3), np.float32)
        samples = src
        if chw:
            base, samples = (
                base.transpose(2, 0, 1).copy(),
                src.transpose(2, 0, 1).copy(),
            )
        placed = (_chw if chw else Array)(samples)
        got = (_chw if chw else Array)(base).composite(
            *((origin, placed) for origin in origins)
        )
        assert all(source is placed for source in got._node.inputs[1:])
        expected = _assigned(base, chw, *((origin, samples) for origin in origins))
        np.testing.assert_array_equal(got.realize(), expected)


def test_a_consecutive_list_is_an_offset():
    src = _image((2, 3), np.float32)
    got = mu.composite(np.zeros((5, 6), np.float32), (([1, 2], [3, 4, 5]), src))
    assert "by_row_col" not in got._node.attrs
    np.testing.assert_array_equal(got._node.attrs["by_position"], [1, 3])
    expected = np.zeros((5, 6), np.float32)
    expected[1:3, 3:6] = src
    np.testing.assert_array_equal(got.realize(), expected)


def test_bad_index_lists_raise_what_numpy_raises():
    src = _image((2, 3), np.float32)
    cases = [
        (IndexError, ([0, 6], 0)),
        (IndexError, ([-7, 0], 0)),
        (IndexError, (np.array([True, False]), 0)),
        (ValueError, ([0, 1, 2], 0)),
        (IndexError, ([0.0, 1.0], 0)),
    ]
    for error, origin in cases:
        base = np.zeros((6, 7), np.float32)
        with pytest.raises(error):
            _assigned(base, False, (origin, src))
        with pytest.raises(error):
            _composited(base, False, (origin, src))
