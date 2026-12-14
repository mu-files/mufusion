"""mu.Array's methods and protocols match ndarray's: rot90, flip, fliplr,
flipud, transpose, reshape and the other moves of axes, astype, view,
and truth, len, size, in, hash and iteration."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

import mufusion as mu
from mufusion._array import Array
from mufusion._engines.ops import Op
from mufusion._ops.axes import flip, fliplr, flipud, rot90


def _mono() -> np.ndarray:
    return np.arange(5 * 7, dtype=np.float32).reshape(5, 7) + 1.0


def _rgb() -> np.ndarray:
    h, w = 5, 7
    mono = np.arange(h * w, dtype=np.float32).reshape(h, w)
    return np.stack([mono, mono + 100.0, mono + 200.0], axis=-1)


@pytest.mark.parametrize("src", [_mono(), _rgb()], ids=["mono", "rgb"])
@pytest.mark.parametrize("k", [0, 1, 2, 3, 4, -1, 5])
def test_rot90_matches_numpy(src, k):
    np.testing.assert_array_equal(rot90(Array(src), k), np.rot90(src, k))


_AXIS_PAIRS_3D = list(itertools.permutations(range(3), 2)) + [(-1, 0)]


@pytest.mark.parametrize("channel_axis", [0, 2])
@pytest.mark.parametrize("axes", _AXIS_PAIRS_3D, ids=str)
@pytest.mark.parametrize("k", [1, 2, 3])
def test_rot90_any_axes_matches_numpy(channel_axis, axes, k):
    """A quarter turn swaps the two axes; one that would leave the
    channels on axis 1 raises."""
    src = np.moveaxis(_rgb(), -1, channel_axis).copy()
    first, second = (axis % 3 for axis in axes)
    swapped = {first: second, second: first}
    turned_channel_axis = (
        channel_axis if k == 2 else swapped.get(channel_axis, channel_axis)
    )
    if turned_channel_axis == 1:
        with pytest.raises(NotImplementedError, match="channel_axis 1"):
            rot90(Array(src, channel_axis=channel_axis), k, axes)
        return
    got = rot90(Array(src, channel_axis=channel_axis), k, axes)
    np.testing.assert_array_equal(got.realize(), np.rot90(src, k, axes))


@pytest.mark.parametrize("k", [1, 3])
def test_rot90_reversed_spatial_axes_matches_numpy(k):
    src = _mono()
    got = rot90(Array(src), k, axes=(1, 0))
    assert got._node.op is Op.orientation
    np.testing.assert_array_equal(got.realize(), np.rot90(src, k, axes=(1, 0)))


def test_chw_rot90_in_the_spatial_plane_is_orientation():
    src = np.moveaxis(_rgb(), -1, 0).copy()
    got = rot90(Array(src, channel_axis=0), 1, axes=(1, 2))
    assert got._node.op is Op.orientation
    np.testing.assert_array_equal(got.realize(), np.rot90(src, 1, axes=(1, 2)))


@pytest.mark.parametrize(
    ("axes", "message"),
    [
        ((0,), r"len\(axes\) must be 2"),
        ((1, 1), "Axes must be different"),
        ((0, 2), "Axes must be different"),
        ((0, 3), r"Axes=\(0, 3\) out of range for array of ndim=2"),
    ],
    ids=["one_axis", "same_axis", "same_axis_wrapped", "out_of_range"],
)
def test_rot90_rejects_bad_axes_like_numpy(axes, message):
    with pytest.raises(ValueError, match=message):
        np.rot90(_mono(), 1, axes)
    with pytest.raises(ValueError, match=message):
        rot90(Array(_mono()), 1, axes)


@pytest.mark.parametrize("src", [_mono(), _rgb()], ids=["mono", "rgb"])
def test_fliplr_matches_numpy(src):
    np.testing.assert_array_equal(fliplr(Array(src)), np.fliplr(src))


@pytest.mark.parametrize("src", [_mono(), _rgb()], ids=["mono", "rgb"])
def test_flipud_matches_numpy(src):
    np.testing.assert_array_equal(flipud(Array(src)), np.flipud(src))


@pytest.mark.parametrize("src", [_mono(), _rgb()], ids=["mono", "rgb"])
@pytest.mark.parametrize("axis", [None, 0, 1, -1, (0, 1)], ids=str)
def test_flip_matches_numpy(src, axis):
    np.testing.assert_array_equal(flip(Array(src), axis).realize(), np.flip(src, axis))


def test_flip_of_the_channel_axis_matches_numpy():
    src = _rgb()
    np.testing.assert_array_equal(flip(Array(src), 2).realize(), np.flip(src, 2))


def test_flip_rejects_an_axis_out_of_range_like_numpy():
    with pytest.raises(np.exceptions.AxisError):
        flip(Array(_mono()), 2)


@pytest.mark.parametrize("src", [_mono(), _rgb()], ids=["mono", "rgb"])
def test_rot90_then_fliplr_matches_numpy(src):
    np.testing.assert_array_equal(
        fliplr(rot90(Array(src), 1)), np.fliplr(np.rot90(src, 1))
    )


def test_flips_and_rot180_are_windows():
    src = Array(_mono())
    assert fliplr(src)._node is not None and fliplr(src)._node.op is Op.window
    assert flipud(src)._node is not None and flipud(src)._node.op is Op.window
    assert rot90(src, 2)._node is not None and rot90(src, 2)._node.op is Op.window
    quarter = rot90(src, 1)
    assert quarter._node is not None and quarter._node.op is Op.orientation
    assert rot90(src, 3)._node is not None and rot90(src, 3)._node.op is Op.orientation


def test_flipud_keeps_parent_canvas_reachable():
    src = _mono()
    windowed = Array(src).window(left=1, top=1, width=4, height=3)
    flipped = flipud(windowed)
    extra = flipped.window(left=0, top=-1, width=4, height=4)
    np.testing.assert_array_equal(extra.realize(), src[4:0:-1, 1:5])


def test_fliplr_keeps_parent_canvas_reachable():
    src = _mono()
    windowed = Array(src).window(left=1, top=1, width=4, height=3)
    flipped = fliplr(windowed)
    extra = flipped.window(left=-1, top=0, width=5, height=3)
    np.testing.assert_array_equal(extra.realize(), src[1:4, 5:0:-1])


def test_flipud_fuses_as_span_not_orientation(monkeypatch):
    from mufusion._engines.core import _engine_load

    calls: list[dict] = []
    real = _engine_load.execute_graph

    def wrap(graph, in_binds, out_binds, record_ops=False):
        calls.append(graph)
        return real(graph, in_binds, out_binds, record_ops)

    monkeypatch.setattr(_engine_load, "execute_graph", wrap)

    src = _mono()
    out = flipud((Array(src) - 1.0) * 2.0).realize()
    from mufusion._engines.core.engine import wire_graph

    assert [n["op"] for n in wire_graph(calls[0])["nodes"]] == [
        "subtract",
        "multiply",
        "window",
    ]
    np.testing.assert_array_equal(out, np.flipud((src - 1.0) * 2.0))


def test_transpose_and_T_match_numpy_2d():
    src = _mono()
    t = Array(src)
    want = src.T
    np.testing.assert_array_equal(t.transpose(), want)
    np.testing.assert_array_equal(t.T, want)
    np.testing.assert_array_equal(t.transpose(1, 0), want)
    np.testing.assert_array_equal(t.transpose((1, 0)), want)


def test_transpose_spatial_matches_numpy_rgb():
    src = _rgb()
    t = Array(src)
    assert t.T.shape == (3, 7, 5)
    np.testing.assert_array_equal(t.transpose(), src.T)
    np.testing.assert_array_equal(t.T, src.T)
    np.testing.assert_array_equal(t.transpose(1, 0, 2), src.transpose(1, 0, 2))


def _op_names(t: Array) -> list[str]:
    ops = []
    while t._node is not None:
        ops.append(t._node.op.name)
        t = t._node.inputs[0]
    return ops


_V = np.arange(6, dtype=np.float32)
_SHAPES = {"1d": _V, "mono": _mono(), "mono1": _mono()[..., None], "rgb": _rgb()}

# Each call takes the module (np or mu), the array, and the array's rank. It
# returns None when the permutation would move the channel axis at that rank.
_SPATIAL_CALLS = [
    ("transpose_2d", lambda m, a, ndim: m.transpose(a, (1, 0)) if ndim == 2 else None),
    (
        "transpose_3d",
        lambda m, a, ndim: m.transpose(a, (1, 0, 2)) if ndim == 3 else None,
    ),
    (
        "transpose_negative",
        lambda m, a, ndim: m.transpose(a, (-2, -3, -1)) if ndim == 3 else None,
    ),
    ("transpose_identity", lambda m, a, ndim: m.transpose(a, tuple(range(ndim)))),
    ("transpose_none", lambda m, a, ndim: m.transpose(a)),
    (
        "permute_dims",
        lambda m, a, ndim: m.permute_dims(a, (1, 0, 2)) if ndim == 3 else None,
    ),
    ("swapaxes", lambda m, a, ndim: m.swapaxes(a, 0, 1) if ndim >= 2 else None),
    (
        "swapaxes_negative",
        lambda m, a, ndim: m.swapaxes(a, -2, 0) if ndim == 2 else None,
    ),
    ("swapaxes_same", lambda m, a, ndim: m.swapaxes(a, 0, -ndim)),
    ("moveaxis", lambda m, a, ndim: m.moveaxis(a, 0, 1) if ndim >= 2 else None),
    (
        "moveaxis_sequence",
        lambda m, a, ndim: m.moveaxis(a, (0, 1), (1, 0)) if ndim >= 2 else None,
    ),
    ("moveaxis_1d", lambda m, a, ndim: m.moveaxis(a, 0, -1) if ndim == 1 else None),
]


@pytest.mark.parametrize("shape", list(_SHAPES), ids=list(_SHAPES))
@pytest.mark.parametrize(
    "call", [c for _, c in _SPATIAL_CALLS], ids=[n for n, _ in _SPATIAL_CALLS]
)
def test_spatial_permutations_match_numpy(shape, call):
    import mufusion as mu

    src = _SHAPES[shape]
    want = call(np, src, src.ndim)
    if want is None:
        pytest.skip("not a spatial permutation for this rank")
    got = call(mu, Array(src), src.ndim)
    assert got.shape == want.shape
    np.testing.assert_array_equal(got.realize(), want)


def test_identity_permutation_returns_the_same_array():
    import mufusion as mu

    t = Array(_rgb())
    assert mu.transpose(t, (0, 1, 2)) is t
    assert mu.swapaxes(t, 2, 2) is t
    assert mu.moveaxis(t, -1, 2) is t
    v = Array(_V)
    assert mu.transpose(v) is v


def test_spatial_permutations_emit_one_orientation():
    import mufusion as mu

    t = Array(_rgb())
    for got in (
        mu.transpose(t, (1, 0, 2)),
        mu.swapaxes(t, 0, 1),
        mu.moveaxis(t, 1, 0),
        t.transpose(1, 0, 2),
        t.swapaxes(1, 0),
    ):
        assert _op_names(got) == ["orientation"]
        assert got._node.attrs["orientation"] == 5


# The permutations of an (H, W, C) array that do not move its channels to
# axis 1.
_PERMUTATIONS = [
    order for order in itertools.permutations(range(3)) if order.index(2) != 1
]


@pytest.mark.parametrize("order", _PERMUTATIONS)
def test_each_permutation_emits_one_node_and_realizes_c_contiguous(order):
    import mufusion as mu

    src = _rgb()
    t = Array(src)
    got = mu.transpose(t, order)
    if order == (0, 1, 2):
        assert got is t
    elif order == (1, 0, 2):
        assert _op_names(got) == ["orientation"]
    else:
        assert _op_names(got) == ["transpose"]
        assert list(got._node.attrs["axes"]) == list(order)
    assert got.meta.channel_axis == order.index(2)
    out = got.realize()
    assert out.flags.c_contiguous
    np.testing.assert_array_equal(out, src.transpose(order))


@pytest.mark.parametrize("order", _PERMUTATIONS)
def test_a_permutation_and_its_inverse_emit_nothing(order):
    import mufusion as mu

    lazy = Array(_rgb()) * 2.0
    inverse = tuple(int(axis) for axis in np.argsort(order))
    assert mu.transpose(mu.transpose(lazy, order), inverse) is lazy


def test_permutations_compose_into_one_node():
    import mufusion as mu

    t = Array(_rgb())
    got = mu.swapaxes(mu.moveaxis(t, -1, 0), 1, 2)
    assert _op_names(got) == ["transpose"]
    assert list(got._node.attrs["axes"]) == [2, 1, 0]
    np.testing.assert_array_equal(
        got.realize(), np.swapaxes(np.moveaxis(_rgb(), -1, 0), 1, 2)
    )


def test_channel_axis_follows_the_channels():
    import mufusion as mu

    chw = np.ascontiguousarray(np.moveaxis(_rgb(), -1, 0))
    bound = Array(chw, channel_axis=0)
    assert bound._node is None and np.shares_memory(bound._data, chw)
    assert bound.meta.channel_axis == 0
    assert (bound.meta.height, bound.meta.width, bound.meta.channels) == (5, 7, 3)
    moved = mu.moveaxis(Array(_rgb()), -1, 0)
    assert moved.meta.channel_axis == 0
    assert mu.moveaxis(moved, 1, 2).meta.channel_axis == 0


@pytest.mark.parametrize(
    "call",
    [
        lambda m, a: m.moveaxis(a, 1, 2),
        lambda m, a: m.swapaxes(a, 1, 2),
        lambda m, a: m.transpose(a, (0, 2, 1)),
        lambda m, a: m.permute_dims(a, (1, 2, 0)),
        lambda m, a: m.moveaxis(m.moveaxis(a, -1, 0), 0, 1),
        lambda m, a: m.rot90(a, 1, (1, 2)),
    ],
    ids=[
        "moveaxis",
        "swapaxes",
        "transpose",
        "permute_dims",
        "chw_moveaxis",
        "rot90",
    ],
)
def test_an_op_that_would_put_the_channels_on_axis_1_raises(call):
    """NumPy allows ``(H, C, W)``; the engine does not, so the call whose
    op would write one raises."""
    import mufusion as mu

    with pytest.raises(NotImplementedError, match="channel_axis 1"):
        call(mu, Array(_rgb()))


@pytest.mark.parametrize(
    "make, expect",
    [
        (
            lambda m: m.expand_dims(Array(_mono()), 1),
            lambda: np.expand_dims(_mono(), 1),
        ),
        (
            lambda m: m.expand_dims((Array(_rgb()) * 2)[:, :, 0], 1),
            lambda: np.expand_dims(_rgb()[:, :, 0] * 2, 1),
        ),
        (
            lambda m: Array(
                np.ascontiguousarray(np.moveaxis(_rgb(), -1, 1)), channel_axis=1
            ),
            lambda: np.moveaxis(_rgb(), -1, 1),
        ),
    ],
    ids=["expand_dims", "lazy_expand_dims", "channel_axis_keyword"],
)
def test_an_array_with_channels_on_axis_1_raises_when_an_op_reads_it(make, expect):
    """An array may have its channels on axis 1, as in NumPy, and a reshape
    to one realizes; an op that reads it raises."""
    import mufusion as mu

    array = make(mu)
    np.testing.assert_array_equal(array.realize(), expect())
    with pytest.raises(NotImplementedError, match="channel_axis 1"):
        array * 2


def test_channel_axis_keyword_is_checked():
    chw = np.zeros((3, 5, 7), np.float32)
    with pytest.raises(np.exceptions.AxisError, match="channel_axis"):
        Array(chw, channel_axis=3)
    with pytest.raises(ValueError, match="only valid when ingesting"):
        Array(Array(chw), channel_axis=0)
    assert Array(_mono(), channel_axis=0).meta.channel_axis is None


def test_swapping_rows_and_columns_of_a_chw_array_runs_per_channel():
    import mufusion as mu

    chw = np.ascontiguousarray(np.moveaxis(_rgb(), -1, 0))
    got = mu.swapaxes(Array(chw, channel_axis=0), 1, 2)
    assert _op_names(got) == ["orientation"]
    np.testing.assert_array_equal((got * 2.0).realize(), np.swapaxes(chw, 1, 2) * 2.0)


@pytest.mark.parametrize("src", [_mono(), _rgb()], ids=["mono", "rgb"])
def test_ops_before_and_after_swapaxes_match_numpy(src):
    import mufusion as mu

    got = mu.swapaxes(Array(src) * 2.0, 0, 1)[1:4, ::2] * 0.5
    want = np.swapaxes(src * 2.0, 0, 1)[1:4, ::2] * 0.5
    np.testing.assert_array_equal(got.realize(), want)


_SIZE_ONE_CASES = [
    ("expand_1d_front", _V, lambda m, a: m.expand_dims(a, 0)),
    ("expand_1d_back", _V, lambda m, a: m.expand_dims(a, 1)),
    ("expand_1d_negative", _V, lambda m, a: m.expand_dims(a, -1)),
    ("expand_1d_two", _V, lambda m, a: m.expand_dims(a, (0, 1))),
    ("expand_mono_channel", _mono(), lambda m, a: m.expand_dims(a, -1)),
    ("expand_mono_front", _mono(), lambda m, a: m.expand_dims(a, 0)),
    ("squeeze_row", _V[None, :], lambda m, a: m.squeeze(a)),
    ("squeeze_column", _V[:, None], lambda m, a: m.squeeze(a, axis=1)),
    ("squeeze_channel", _mono()[..., None], lambda m, a: m.squeeze(a, -1)),
    ("squeeze_pixel_rgb", _rgb()[:1, :1], lambda m, a: m.squeeze(a)),
    ("squeeze_column_rgb", _rgb()[:, :1], lambda m, a: m.squeeze(a, 1)),
    ("squeeze_nothing", _mono(), lambda m, a: m.squeeze(a)),
]


@pytest.mark.parametrize(
    "src, call",
    [(s, c) for _, s, c in _SIZE_ONE_CASES],
    ids=[n for n, _, _ in _SIZE_ONE_CASES],
)
@pytest.mark.parametrize("lazy", [False, True], ids=["source", "lazy"])
def test_expand_dims_and_squeeze_match_numpy(src, call, lazy):
    import mufusion as mu

    want = call(np, src * 2.0 if lazy else src)
    got = call(mu, Array(src) * 2.0 if lazy else Array(src))
    assert got.shape == want.shape
    np.testing.assert_array_equal(got.realize(), want)


def test_squeeze_method_matches_numpy():
    src = _mono()[..., None]
    np.testing.assert_array_equal(Array(src).squeeze().realize(), src.squeeze())


def test_size_one_axis_change_is_a_reshape_node():
    """A lazy shape change that changes the engine's desc of the buffer is
    a ``reshape`` node on the array, and a reshape of it reads the array
    again where that gives the same result. A change that leaves the desc
    as it was, as ``(N,)`` to ``(1, N)``, is the array's own node with the
    new shape. The same shape is the array itself."""
    import mufusion as mu

    mono = Array(_mono()) * 2.0
    expanded = mu.expand_dims(mono, -1)
    assert expanded._node.op is Op.reshape
    assert expanded._node.inputs == (mono,)
    assert mu.squeeze(expanded) is mono
    assert mu.squeeze(mono) is mono
    line = Array(_V) * 2.0
    row = mu.expand_dims(line, 0)
    assert row.shape == (1,) + line.shape
    assert row._node is line._node


def test_realizing_a_reshape_reshapes_the_realized_pixels():
    """A root that is only reshapes realizes the array under them and
    returns its pixels reshaped, a view, whether that array was realized
    before or not. A lazy op after the reshape goes through the engine."""
    import mufusion as mu
    from mufusion._array import _reshape_layout

    src = _mono()
    rows, cols = src.shape
    doubled = Array(src) * 2.0
    column = _reshape_layout(doubled, (rows * cols, 1))
    got = column.realize()
    pixels = doubled.realize()
    np.testing.assert_array_equal(got, pixels.reshape(-1, 1))
    assert np.shares_memory(got, pixels)
    for reshaped in (
        _reshape_layout(doubled, (rows * cols, 1)),
        mu.squeeze(mu.expand_dims(column, 0)),
    ):
        got = reshaped.realize()
        np.testing.assert_array_equal(got, pixels.reshape(reshaped.shape))
        assert np.shares_memory(got, pixels)
    scaled = column * 3.0
    np.testing.assert_array_equal(scaled.realize(), pixels.reshape(-1, 1) * 3.0)


def _reshapes(lib):
    """``lib.reshape`` and the ``reshape`` method, with ``-1`` and an int shape."""
    flat = lib.arange(24, dtype=np.float32)
    image = lib.reshape(flat, (2, 4, 3))
    return [
        image,
        flat.reshape(2, 4, 3),
        flat.reshape((4, -1)),
        lib.reshape(image * 2, (-1, 6)),
        image.reshape(24),
    ]


def test_reshape_matches_numpy():
    import mufusion as mu

    for got, want in zip(_reshapes(mu), _reshapes(np)):
        assert got.shape == want.shape
        np.testing.assert_array_equal(got.realize(), want)


def test_a_reshape_of_a_column_crop_is_read_only():
    """A column crop's pixels are not contiguous, so its reshape copies
    them on the host. The copy is read-only, as every buffer an Array
    reads is, so a write to its pixels raises and the Array keeps its
    values."""
    src = np.arange(24, dtype=np.float32).reshape(4, 6)
    got = mu.Array(src[:, 1:5]).reshape(-1)
    assert got._node is None and not np.shares_memory(got._data, src)
    pixels = got.realize()
    with pytest.raises(ValueError, match="read-only"):
        pixels[0] = 99
    np.testing.assert_array_equal((got + 0).realize(), src[:, 1:5].reshape(-1))


def test_reshape_rejects_what_numpy_rejects():
    import mufusion as mu

    for lib in (np, mu):
        flat = lib.arange(24, dtype=np.float32)
        with pytest.raises(ValueError):
            lib.reshape(flat, (5, -1))
        with pytest.raises(ValueError):
            lib.reshape(flat, (-1, -1, 6))
        with pytest.raises(ValueError):
            lib.reshape(flat, (2, 4, 4))


@pytest.mark.parametrize("lazy", [False, True], ids=["source", "lazy"])
def test_the_axis_expand_dims_adds_to_a_2d_array_is_the_channel_axis(lazy):
    import mufusion as mu

    mono = Array(_mono()) * 2.0 if lazy else Array(_mono())
    for axis in (0, 2):
        expanded = mu.expand_dims(mono, axis)
        assert expanded.meta.channel_axis == axis
        assert (expanded.meta.height, expanded.meta.width) == (5, 7)
        assert mu.squeeze(expanded, axis).meta.channel_axis is None
    assert Array(_rgb())[:, :, 0].meta.channel_axis is None


def test_squeeze_of_a_source_column_shares_memory():
    import mufusion as mu

    src = _V[:, None].copy()
    got = mu.squeeze(src)
    assert got._node is None
    assert np.shares_memory(got._data, src)


@pytest.mark.parametrize(
    "src, call",
    [
        (_mono(), lambda m, a: m.squeeze(a, 0)),
        (_mono(), lambda m, a: m.expand_dims(a, 3)),
        (_mono(), lambda m, a: m.expand_dims(a, (0, 0))),
        (_rgb(), lambda m, a: m.squeeze(a, 5)),
        (_rgb()[:1, :1], lambda m, a: m.squeeze(a, (0, 0))),
        (_mono()[:1], lambda m, a: m.squeeze(a, 1.0)),
    ],
    ids=[
        "squeeze_not_one",
        "expand_out_of_range",
        "expand_repeated",
        "squeeze_out_of_range",
        "squeeze_repeated",
        "squeeze_float_axis",
    ],
)
def test_expand_dims_and_squeeze_errors_match_numpy(src, call):
    import mufusion as mu

    with pytest.raises(Exception) as want:
        call(np, src)
    with pytest.raises(type(want.value)) as got:
        call(mu, Array(src))
    assert str(got.value) == str(want.value)


def test_squeeze_to_no_axes_is_zero_dimensional_and_expand_past_four_axes_raises():
    import mufusion as mu

    assert mu.squeeze(np.zeros((1, 1), np.float32)).shape == ()
    assert mu.squeeze(np.zeros((1, 1, 1), np.float32)).shape == ()
    with pytest.raises(ValueError, match="at most 4"):
        mu.expand_dims(_rgb(), (0, 1))


def test_ndarray_input_is_ingested():
    import mufusion as mu

    src = _mono()
    np.testing.assert_array_equal(mu.transpose(src).realize(), src.T)
    rgb = _rgb()
    np.testing.assert_array_equal(rot90(rgb).realize(), np.rot90(rgb))
    np.testing.assert_array_equal(fliplr(rgb).realize(), np.fliplr(rgb))
    np.testing.assert_array_equal(flipud(rgb).realize(), np.flipud(rgb))


@pytest.mark.parametrize(
    "call",
    [
        lambda m, a: m.transpose(a, (0, 0, 1)),
        lambda m, a: m.transpose(a, (0, 1)),
        lambda m, a: m.transpose(a, (0, 1, 3)),
        lambda m, a: m.swapaxes(a, 0, 3),
        lambda m, a: m.moveaxis(a, (0, 1), 2),
        lambda m, a: m.moveaxis(a, 0, 3),
        lambda m, a: m.moveaxis(a, (0, 0), (1, 2)),
    ],
    ids=[
        "repeated",
        "too_few",
        "out_of_range",
        "swap_out_of_range",
        "count_mismatch",
        "move_out_of_range",
        "move_repeated",
    ],
)
def test_invalid_axes_raise_like_numpy(call):
    import mufusion as mu

    src = _rgb()
    with pytest.raises(Exception) as want:
        call(np, src)
    with pytest.raises(type(want.value)) as got:
        call(mu, Array(src))
    assert str(got.value) == str(want.value)


def test_1d_transpose_with_bad_axis_raises_like_numpy():
    with pytest.raises(np.exceptions.AxisError):
        Array(_V).transpose(1)


@pytest.mark.parametrize(
    "call",
    [
        lambda m, a: m.transpose(a),
        lambda m, a: m.transpose(a, (2, 0, 1)),
        lambda m, a: m.moveaxis(a, -1, 0),
        lambda m, a: m.swapaxes(a, 0, 2),
        lambda m, a: m.permute_dims(a, (2, 1, 0)),
    ],
    ids=[
        "transpose_none",
        "transpose_chw",
        "moveaxis_chw",
        "swapaxes_cwh",
        "permute_dims",
    ],
)
def test_moving_the_channel_axis_matches_numpy(call):
    import mufusion as mu

    want = call(np, _rgb())
    got = call(mu, Array(_rgb()))
    assert got.shape == want.shape
    out = got.realize()
    assert out.flags.c_contiguous
    np.testing.assert_array_equal(out, want)


_DTYPES = (np.bool_, np.uint8, np.uint16, np.float16, np.float32)


def _cast_values(dtype):
    """Samples of ``dtype`` at and past the ranges of the other dtypes:
    0 and the edges of uint8 and uint16, and for a float, fractions on both
    sides of zero, -0.0, NaN and the infinities."""
    values = np.array([0, 1, 127, 254, 255, 256, 300, 65535, 65536, 70000], np.float64)
    if np.dtype(dtype).kind == "f":
        fractions = [-0.0, -1, -2.7, 2.7, 0.5, 254.5, 255.5, 1e-8, 3e38]
        values = np.concatenate([values, fractions, [np.nan, np.inf, -np.inf]])
    elif np.dtype(dtype).kind == "u":
        values = np.clip(values, 0, np.iinfo(dtype).max)
    with np.errstate(over="ignore"):
        return values.astype(dtype).reshape(1, -1)


def _astype(lib, x, dtype):
    """``x.astype(dtype)``."""
    return x.astype(dtype)


def _held(values, dest):
    """``values`` as float64, held in the range of an integer ``dest``
    with NaN as 0, so that NumPy's cast of them is mu's saturating cast.
    Other dests take ``values`` as they are."""
    if np.dtype(dest).kind != "u":
        return values
    held = np.nan_to_num(values.astype(np.float64), nan=0.0)
    return np.clip(held, 0, np.iinfo(dest).max)


@pytest.mark.parametrize("dest", _DTYPES)
@pytest.mark.parametrize("source", _DTYPES)
def test_astype_matches_numpy_with_integers_saturated(source, dest):
    """NumPy's cast, a float truncated toward zero; a value outside an
    integer dtype's range saturates, and NaN becomes 0, where NumPy wraps
    or gives what the CPU gives."""
    x = _cast_values(source)
    got = _astype(mu, Array(x), dest)
    with np.errstate(invalid="ignore", over="ignore"):
        want = _astype(np, _held(x, dest), dest)
    assert got.dtype == want.dtype
    np.testing.assert_array_equal(got.realize(), want)


# Dtypes NumPy has and mu.Array does not hold.
_NOT_STORED = (
    np.int8,
    np.int32,
    np.int64,
    np.float64,
    ">u2",
    np.complex64,
    "U3",
    object,
)


def _array_of(lib, dtype):
    """An array of ``dtype``: an ndarray made into ``lib``'s array."""
    x = np.zeros((2, 3), dtype)
    return mu.Array(x) if lib is mu else x


@pytest.mark.parametrize("dtype", _NOT_STORED, ids=str)
def test_a_dtype_mu_does_not_store_is_not_implemented(dtype):
    _astype(np, _mono(), dtype)
    _array_of(np, dtype)
    with pytest.raises(NotImplementedError):
        _astype(mu, Array(_mono()), dtype)
    with pytest.raises(NotImplementedError):
        _array_of(mu, dtype)


def test_a_value_that_is_not_a_dtype_raises_numpy_s_type_error():
    for lib, x in ((np, _mono()), (mu, Array(_mono()))):
        with pytest.raises(TypeError):
            _astype(lib, x, "rgb8")


# Shapes of every layout mu.Array holds, with one sample, and with none.
_PROTOCOL_SHAPES = (
    (7,),
    (1,),
    (5, 7),
    (1, 1),
    (5, 7, 3),
    (1, 1, 1),
    (2, 5, 7, 3),
    (0, 3),
)


def _source(lib, x):
    """``x`` as ``lib``'s array."""
    return mu.Array(x) if lib is mu else x


def _truth(lib, x):
    return bool(_source(lib, x))


@pytest.mark.parametrize("shape", _PROTOCOL_SHAPES)
def test_truth_names_realize_or_raises_numpy_s_error(shape):
    """The truth of one sample would compute the array, so it raises
    ``NotImplementedError`` naming ``bool(x.realize())``; more samples, or
    none, raise NumPy's ``ValueError``."""
    x = np.full(shape, 2.0, np.float32)
    try:
        _truth(np, x)
    except Exception as error:
        with pytest.raises(type(error)):
            _truth(mu, x)
        return
    with pytest.raises(NotImplementedError, match=r"bool\(x\.realize\(\)\)"):
        _truth(mu, x)


@pytest.mark.parametrize("shape", _PROTOCOL_SHAPES)
def test_len_and_size_match_numpy(shape):
    x = np.zeros(shape, np.float32)
    for lib in (np, mu):
        assert len(_source(lib, x)) == len(x)
        assert _source(lib, x).size == x.size


def _contains(lib, x, value):
    return value in _source(lib, x)


@pytest.mark.parametrize(
    "value",
    (1.0, 7, 0.5, float("nan"), "a", None, [1.0, 2.0], [[1.0]], [[8.0, 1.0, 9.0]]),
    ids=repr,
)
@pytest.mark.parametrize("shape", ((7,), (5, 7), (5, 7, 3)))
def test_in_names_realize_or_raises_numpy_s_error(shape, value):
    """``in`` would compare the samples, so it raises
    ``NotImplementedError`` naming ``value in x.realize()``, also for a
    string or ``None``; a value that does not broadcast against the array
    raises NumPy's ValueError."""
    x = (np.arange(np.prod(shape)) % 7).astype(np.float32).reshape(shape)
    try:
        _contains(np, x, value)
    except Exception as error:
        with pytest.raises(type(error)):
            _contains(mu, x, value)
        return
    with pytest.raises(NotImplementedError, match=r"value in x\.realize\(\)"):
        _contains(mu, x, value)


def test_an_array_is_unhashable_as_an_ndarray_is():
    for lib in (np, mu):
        with pytest.raises(TypeError):
            hash(_source(lib, _rgb()))
        with pytest.raises(TypeError):
            {_source(lib, _rgb()): 1}


def _rows(lib, x):
    """The arrays ``iter`` gives, realized."""
    return [np.asarray(row) for row in _source(lib, x)]


@pytest.mark.parametrize("shape", ((5, 7), (5, 7, 3), (2, 5, 7, 3)))
def test_iteration_gives_the_rows_as_numpy_does(shape):
    x = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    got, want = _rows(mu, x), _rows(np, x)
    assert len(got) == len(want)
    for got_row, want_row in zip(got, want):
        np.testing.assert_array_equal(got_row, want_row)


def test_convert_type_rescales_pixel_range():
    src = np.array([[0, 128, 255]], dtype=np.uint8)
    out = Array(src).convert_type("float32").realize()
    np.testing.assert_allclose(
        out, np.array([[0.0, 128.0 / 255.0, 1.0]], dtype=np.float32)
    )


def test_convert_type_src_bits_scales_count_valued_float():
    src = np.array([[0.0, 65535.0]], dtype=np.float32)
    out = Array(src).convert_type("float32", src_bits=16).realize()
    np.testing.assert_allclose(out, np.array([[0.0, 1.0]], dtype=np.float32))


def test_array_constructor_aliases_existing_array():
    src = Array(_mono())
    assert Array(src) is src
    lazy = src.astype("uint8")
    assert lazy._node is not None
    assert Array(lazy) is lazy
    assert lazy._data is None


def test_astype_same_dtype_is_identity():
    t = Array(_mono())
    assert t.astype("float32") is t


def test_convert_type_same_dtype_no_attrs_is_identity():
    t = Array(_mono())
    assert t.convert_type("float32") is t


def _viewed(lib, x, flip, *args, **kwargs):
    """``x.view(*args, **kwargs)``, of ``x`` with its columns reversed
    when ``flip`` is true, so that ``x`` is computed in mu."""
    if flip:
        x = x[:, ::-1]
    return x.view(*args, **kwargs)


@pytest.mark.parametrize("flip", [False, True], ids=["source", "computed"])
@pytest.mark.parametrize("own_dtype", [False, True], ids=["no dtype", "own dtype"])
@pytest.mark.parametrize("dtype", _DTYPES, ids=lambda dtype: np.dtype(dtype).name)
def test_view_as_its_own_dtype_matches_numpy(dtype, own_dtype, flip):
    src = _cast_values(dtype)
    args = (np.dtype(dtype),) if own_dtype else ()
    x = mu.Array(src)
    got = _viewed(mu, x, flip, *args)
    want = _viewed(np, src, flip, *args)
    assert got is not x
    assert (got.dtype, got.shape) == (want.dtype, want.shape)
    np.testing.assert_array_equal(got.realize(), want)


def _same_size_source(dtype):
    """Samples of ``dtype`` whose bytes NumPy's view keeps: bool bytes that
    are neither 0 nor 1, and float16 NaNs of other payloads and signs,
    infinities and both zeros."""
    if np.dtype(dtype).itemsize == 1:
        bits = np.array([[0, 1, 2, 255, 128], [7, 64, 127, 254, 3]], np.uint8)
    else:
        bits = np.array(
            [
                [0x0000, 0x8000, 0x7C00, 0xFC00, 0x7E00],
                [0x7C01, 0xFE01, 0x3C00, 0xFFFF, 0x1234],
            ],
            np.uint16,
        )
    return bits.view(dtype)


def _bits(samples):
    """``samples`` read as the unsigned integers of their size, which every
    layout of an ndarray can be read as, so that NaNs compare by their
    bits."""
    return samples.view(f"u{samples.dtype.itemsize}")


@pytest.mark.parametrize("flip", [False, True], ids=["source", "computed"])
@pytest.mark.parametrize(
    "dtype, view_dtype",
    [
        (np.bool_, np.uint8),
        (np.uint8, np.bool_),
        (np.uint16, np.float16),
        (np.float16, np.uint16),
    ],
    ids=lambda dtype: np.dtype(dtype).name,
)
def test_a_view_as_a_dtype_of_the_same_size_keeps_every_byte(dtype, view_dtype, flip):
    src = _same_size_source(dtype)
    got = _viewed(mu, mu.Array(src), flip, view_dtype)
    want = _viewed(np, src, flip, view_dtype)
    assert (got.dtype, got.shape) == (want.dtype, want.shape)
    if flip:
        assert got._node.op is Op.view
    else:
        assert got._node is None and np.shares_memory(got._data, src)
    np.testing.assert_array_equal(_bits(got.realize()), _bits(want))


@pytest.mark.parametrize(
    "args, kwargs, error",
    [
        (("foo",), {}, TypeError),
        ((np.uint16,), {}, ValueError),
        ((None,), {}, ValueError),
        ((), {"type": None}, ValueError),
        ((), {"type": int}, ValueError),
        ((np.s_[1:3],), {}, TypeError),
        ((), {"left": 1}, TypeError),
    ],
    ids=[
        "not a dtype",
        "a size that does not divide the last axis",
        "None, which is float64",
        "type None",
        "a type that is not an ndarray",
        "a slice",
        "a window keyword",
    ],
)
def test_view_rejects_what_numpy_rejects(args, kwargs, error):
    src = np.zeros((2, 5), np.uint8)
    for lib, x in ((mu, mu.Array(src)), (np, src)):
        with pytest.raises(error):
            _viewed(lib, x, False, *args, **kwargs)


def _viewed_rows(lib, x, flip, dtype):
    """``x.view(dtype)``, of ``x`` with its rows reversed when ``flip`` is
    true, so that ``x`` is computed in mu while its last axis stays
    contiguous in NumPy, as NumPy's view of another size needs."""
    if flip:
        x = x[::-1]
    return x.view(dtype)


@pytest.mark.parametrize("flip", [False, True], ids=["source", "computed"])
@pytest.mark.parametrize(
    "dtype, view_dtype",
    [
        (np.uint8, np.uint16),
        (np.uint16, np.uint8),
        (np.float32, np.uint8),
        (np.uint16, np.bool_),
        (np.bool_, np.uint16),
        (np.float32, np.float16),
        (np.float16, np.float32),
    ],
    ids=lambda dtype: np.dtype(dtype).name,
)
def test_a_view_as_a_dtype_of_another_size_raises_not_implemented(
    dtype, view_dtype, flip
):
    # A dtype of another size changes the length of the last axis, as
    # (2, 4) uint8 read as uint16 is (2, 2), which mu does not do yet.
    src = np.zeros((2, 4), dtype)
    _viewed_rows(np, src, flip, view_dtype)
    with pytest.raises(NotImplementedError, match="another size"):
        _viewed_rows(mu, mu.Array(src), flip, view_dtype)


def test_the_view_op_as_a_dtype_of_another_size_raises_not_implemented():
    x = mu.Array(np.zeros((2, 4), np.float32))
    with pytest.raises(NotImplementedError, match="another size"):
        mu.view(x, dtype="uint8")


def test_the_view_op_rejects_the_attrs_of_the_window():
    # mu.view was the window until it took NumPy's meaning, so an old call
    # raises rather than read the window's attrs as something else.
    x = mu.Array(np.zeros((4, 6), np.float32))
    with pytest.raises(ValueError, match="unknown attrs"):
        mu.view(x, left=1, top=1, width=2, height=2)


@pytest.mark.parametrize(
    "dtype, args, kwargs",
    [
        (np.uint16, (np.int16,), {}),
        (np.float32, (np.uint32,), {}),
        (np.uint16, (">u2",), {}),
        (np.float32, (np.ndarray,), {}),
        (np.float32, (), {"type": np.ndarray}),
    ],
    ids=[
        "uint16 as int16",
        "float32 as uint32",
        "big-endian uint16",
        "ndarray as the dtype",
        "ndarray as the type",
    ],
)
def test_a_view_numpy_gives_and_mu_does_not_raises_not_implemented(dtype, args, kwargs):
    src = np.zeros((2, 4), dtype)
    _viewed(np, src, False, *args, **kwargs)
    with pytest.raises(NotImplementedError):
        _viewed(mu, mu.Array(src), False, *args, **kwargs)
