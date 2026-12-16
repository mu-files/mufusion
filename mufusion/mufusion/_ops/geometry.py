# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 mu-files
"""``pad``, ``tile``, ``repeat``, ``take``, ``resize`` and ``broadcast_to``."""

from __future__ import annotations

import operator
from math import isfinite
from typing import Any, Optional, Tuple

import numpy as np
from numpy.lib.array_utils import normalize_axis_index

from .._array import (
    Array,
    ArrayLike,
    _empty_array,
    _empty_with_shape,
    _reshape_layout,
    _values_only,
    _with_meta,
)
from .._engines import ops as catalog
from .._engines.build import emit
from .._meta import ArrayMeta, _as_shape
from .axes import reshape, squeeze


def _expand_pad(
    value: Any, name: str, axes: int, *, nonneg: bool = False
) -> list[int] | list[float]:
    """NumPy ``pad_width`` / ``constant_values`` broadcast to ``axes`` pairs.

    Returns ``[before, after]`` for each axis, flattened. An int is every
    side. A pair is ``(before, after)`` on every axis.
    """
    try:
        pairs = np.broadcast_to(np.asarray(value), (axes, 2))
    except ValueError:
        if axes >= 3:
            detail = "one (before, after) pair per axis"
        elif axes == 1:
            detail = "((before, after),)"
        else:
            detail = "((top, bottom), (left, right))"
        raise ValueError(
            f"{name}: expected an int, a pair, or {detail}; got {value!r}"
        ) from None
    sides = [pair.item() for pair in pairs.flat]
    if nonneg and any(side < 0 for side in sides):
        raise ValueError(f"{name}: values must be non-negative; got {sides}")
    return sides


def _per_channel_fill(
    meta: "ArrayMeta", mode: str, constant_values: Any
) -> list[float] | None:
    """``constant_values`` as one fill per channel, or ``None`` when it is
    NumPy's form. Only a flat list of one value per channel on 3 or more
    channels is the per-channel form: NumPy rejects it, and reads one or
    two values as pairs on every axis."""
    if mode != "constant" or meta.channel_axis is None:
        return None
    channels = meta.shape[meta.channel_axis]
    values = np.asarray(constant_values)
    if channels < 3 or values.shape != (channels,):
        return None
    return [float(value) for value in values]


def _repeated_axes(arr: np.ndarray) -> Optional[Tuple[np.ndarray, Tuple[int, ...]]]:
    """Strip axes that repeat one sample, or ``None`` when nothing does.

    An axis longer than 1 with stride 0 is a NumPy broadcast. Index 0 of
    that axis is the sample, and the axis stays so the rank does not change.
    The returned counts are the repeat of each axis, 1 where the stride
    was not 0.
    """
    if arr.ndim == 0 or not any(
        int(length) > 1 and int(stride) == 0
        for length, stride in zip(arr.shape, arr.strides)
    ):
        return None
    slices = []
    reps = []
    for length, stride in zip(arr.shape, arr.strides):
        length = int(length)
        if length > 1 and int(stride) == 0:
            slices.append(slice(0, 1))
            reps.append(length)
        else:
            slices.append(slice(None))
            reps.append(1)
    return arr[tuple(slices)], tuple(reps)


def _tile_reps(meta: ArrayMeta, reps: Any) -> tuple[int, int, int, int]:
    """Right-align ``reps`` onto ``meta.shape`` and return ``(frame, row,
    col, channel)``.

    An int is the last axis. Missing leading counts are 1. A longer tuple
    would add an axis. A rank-2 array has no channel axis, so that count
    stays 1. A 1D array has only a column count. Only a 4-axis stack has a
    frame count other than 1.
    """
    shape = meta.shape
    if np.iterable(reps):
        counts = tuple(operator.index(value) for value in reps)
    else:
        counts = (operator.index(reps),)
    if len(counts) > len(shape):
        raise ValueError(f"tile reps {reps!r} would add an axis on shape {shape}")
    if any(count < 0 for count in counts):
        raise ValueError("negative dimensions are not allowed")
    if len(shape) == 1:
        return 1, 1, counts[0], 1
    counts = (1,) * (len(shape) - len(counts)) + counts
    if meta.channel_axis is None:
        return 1, counts[0], counts[1], 1
    rows_axis, cols_axis = meta.spatial_axes
    frame_reps = counts[0] if meta.ndim == 4 else 1
    return frame_reps, counts[rows_axis], counts[cols_axis], counts[meta.channel_axis]


def tile(array: ArrayLike, reps: Any) -> "Array":
    """Repeat ``array`` like ``numpy.tile``.

    A negative count raises ``ValueError``. ``reps`` longer than the rank
    raises too, except 3 counts on a 1D array: NumPy promotes ``(N,)``
    to ``(1, 1, N)``, so the length becomes the channel count. A
    zero-dimensional array becomes one axis of length 1 for each count,
    as NumPy promotes it, and no counts give the array itself.
    """
    _values_only(reps, "mu.tile's reps")
    array = Array(array)
    if isinstance(reps, (str, bytes)):
        raise TypeError(f"tile reps must be an int or a sequence of ints, got {reps!r}")
    if np.iterable(reps):
        reps = tuple(reps)
    reps_count = len(reps) if isinstance(reps, tuple) else 1
    if array.meta.ndim == 0:
        if reps_count == 0:
            return array
        array = _reshape_layout(array, (1,) * reps_count)
    is_1d = array.meta.is_1d
    if is_1d and reps_count == 3:
        # NumPy promotes (N,) to (1, 1, N), so the length becomes channels.
        array = _reshape_layout(array, (1, 1, array.shape[0]))
    elif is_1d and reps_count == 2:
        # NumPy promotes (N,) to (1, N), which is this array's buffer.
        array = _with_meta(array, array.meta.with_size(ndim=2))
    frame_reps, row_reps, col_reps, channel_reps = _tile_reps(array.meta, reps)
    if 0 in (frame_reps, row_reps, col_reps, channel_reps):
        meta = array.meta
        return _empty_array(
            meta.with_size(
                height=meta.height * row_reps,
                width=meta.width * col_reps,
                channels=meta.channels * channel_reps,
                frames=meta.frames * frame_reps,
            )
        )
    return emit(
        catalog.tile,
        array,
        row_reps=row_reps,
        col_reps=col_reps,
        channel_reps=channel_reps,
        frame_reps=frame_reps if frame_reps != 1 else None,
    )


# The keyword arguments numpy.pad accepts with each mode.
_NUMPY_PAD_KWARGS: dict[str, tuple[str, ...]] = {
    "constant": ("constant_values",),
    "edge": (),
    "reflect": ("reflect_type",),
    "symmetric": ("reflect_type",),
    "wrap": (),
    "empty": (),
    "linear_ramp": ("end_values",),
    "maximum": ("stat_length",),
    "mean": ("stat_length",),
    "median": ("stat_length",),
    "minimum": ("stat_length",),
}


def pad(
    array: ArrayLike, pad_width: Any, mode: str = "constant", **kwargs: Any
) -> "Array":
    """Grow the array, like ``numpy.pad``.

    As in NumPy, an int or a single ``(before, after)`` pair pads every
    axis, channels included; ``((0, 0), (1, 1), (1, 1))`` pads only the
    rows and columns of a CHW array. The pair on the channel axis adds
    channels. On a CHW array that pad works in any ``mode``; with the
    channels on another axis it requires ``mode="constant"``. The pair on
    axis 0 of a 4-axis stack adds frames, in any ``mode``.

    ``mode`` is ``"constant"``, ``"edge"``, ``"reflect"`` or
    ``"symmetric"``; NumPy's other modes, and ``reflect_type="odd"``,
    raise ``NotImplementedError``.

    Unlike NumPy, ``constant_values`` may also be one value per channel,
    on an array of 3 or more channels: ``mu.pad(x, ((1, 1), (1, 1), (0,
    0)), constant_values=(255, 0, 0))`` pads an RGB image with red. Every
    padded sample of channel ``c`` is ``constant_values[c]``. NumPy
    rejects that call. One or two values keep NumPy's meaning: two are
    ``(before, after)`` on every axis, also on 2 channels. A per-channel
    fill cannot fill added channels, so it needs a ``(0, 0)`` pair on the
    channel axis.
    """
    _values_only(pad_width, "mu.pad's pad_width")
    for name, value in kwargs.items():
        _values_only(value, f"mu.pad's {name}")
    array = Array(array)
    meta = array.meta
    if callable(mode):
        raise NotImplementedError("pad with a function as mode is not supported")
    if mode not in _NUMPY_PAD_KWARGS:
        raise ValueError(f"mode '{mode}' is not supported")
    unsupported = set(kwargs) - set(_NUMPY_PAD_KWARGS[mode])
    if unsupported:
        raise ValueError(
            f"unsupported keyword arguments for mode '{mode}': {unsupported}"
        )
    if mode not in ("constant", "edge", "reflect", "symmetric"):
        raise NotImplementedError(
            f"pad mode {mode!r} is not supported; constant, edge, reflect and "
            "symmetric are"
        )
    if kwargs.get("reflect_type") == "odd":
        raise NotImplementedError("pad with reflect_type 'odd' is not supported")
    constant_values = kwargs.get("constant_values", 0)

    fill_values = _per_channel_fill(meta, mode, constant_values)
    if fill_values is not None:
        channel_axis = meta.channel_axis
        channel_pad = _expand_pad(pad_width, "pad_width", meta.ndim, nonneg=True)
        if any(channel_pad[2 * channel_axis : 2 * channel_axis + 2]):
            raise ValueError(
                "constant_values: one value per channel cannot fill added "
                "channels; pad the channel axis in a separate call"
            )
    if meta.size == 0:
        # The result holds only constants, which NumPy places from the
        # shape alone. NumPy rejects a mode that reads pixels.
        if fill_values is not None:
            padded = np.pad(np.empty(array.shape, array.dtype), pad_width, mode)
            fill_shape = [1] * padded.ndim
            fill_shape[meta.channel_axis] = len(fill_values)
            padded[...] = np.reshape(fill_values, fill_shape)
        else:
            padded = np.pad(
                np.empty(array.shape, array.dtype), pad_width, mode, **kwargs
            )
        if padded.size == 0:
            return _empty_with_shape(array, padded.shape)
        axis = meta.channel_axis
        return Array(padded, channel_axis=-1 if axis is None else axis)
    if meta.is_1d:
        left, right = (
            int(v) for v in _expand_pad(pad_width, "pad_width", 1, nonneg=True)
        )
        consts = [float(v) for v in _expand_pad(constant_values, "constant_values", 1)]
        return emit(
            catalog.pad,
            array,
            top=0,
            bottom=0,
            left=left,
            right=right,
            mode=mode,
            constant_values=[0.0, 0.0] + consts,
        )
    # The engine takes the sides as rows, columns, then channels.
    if meta.channel_axis is None:
        axis_order: Tuple[int, ...] = (0, 1)
    else:
        rows_axis, cols_axis = meta.spatial_axes
        axis_order = (rows_axis, cols_axis, meta.channel_axis)

    def by_engine_side(values: list[Any]) -> list[Any]:
        return [values[2 * axis + side] for axis in axis_order for side in (0, 1)]

    ndim = meta.ndim
    all_sides = _expand_pad(pad_width, "pad_width", ndim, nonneg=True)
    sides = [int(v) for v in by_engine_side(all_sides)]
    attrs: dict[str, Any] = dict(zip(("top", "bottom", "left", "right"), sides))
    if ndim >= 3:
        attrs["channel_before"], attrs["channel_after"] = sides[4:]
    if ndim == 4 and any(all_sides[:2]):
        attrs["frame_before"], attrs["frame_after"] = (int(v) for v in all_sides[:2])
    if fill_values is not None:
        return emit(catalog.pad, array, mode=mode, fill_values=fill_values, **attrs)
    all_consts = _expand_pad(constant_values, "constant_values", ndim)
    consts = [float(v) for v in by_engine_side(all_consts)]
    if "frame_before" in attrs:
        consts += [float(v) for v in all_consts[:2]]
    return emit(catalog.pad, array, mode=mode, constant_values=consts, **attrs)


def repeat(a: ArrayLike, repeats: Any, axis: Optional[int] = None) -> "Array":
    """Repeat each element of ``a`` along ``axis``, like ``numpy.repeat``.

    ``axis=None`` repeats the flattened array. ``repeats`` may be one count
    or a count per element, and a count may be 0.
    """
    _values_only(repeats, "mu.repeat's repeats")
    _values_only(axis, "mu.repeat's axis")
    a = Array(a)
    if a.meta.ndim == 0:
        # NumPy repeats a zero-dimensional array as one of shape (1,).
        a = reshape(a, 1)
    if axis is None:
        a = reshape(a, -1)
        axis = 0
    meta = a.meta
    axis = normalize_axis_index(operator.index(axis), meta.ndim, "repeat axis")
    length = meta.shape[axis]
    indices = np.repeat(np.arange(length), repeats)
    if indices.size == 0:
        shape = list(meta.shape)
        shape[axis] = 0
        return _empty_with_shape(a, tuple(shape))
    counts = np.bincount(indices, minlength=length)
    spatial = axis != meta.channel_axis and not (meta.ndim == 4 and axis == 0)
    if not spatial or not (counts == counts[0]).all():
        return _take_along(a, indices.tolist(), axis)
    along_rows = not meta.is_1d and axis == meta.spatial_axes[0]
    count = int(counts[0])
    if count == 1:
        return a
    return emit(
        catalog.tile,
        a,
        row_reps=1,
        col_reps=1,
        channel_reps=1,
        row_repeats=count if along_rows else None,
        col_repeats=None if along_rows else count,
    )


def take(
    a: ArrayLike, indices: Any, axis: Optional[int] = None, mode: str = "raise"
) -> "Array":
    """The elements of ``a`` at ``indices`` along ``axis``, like ``numpy.take``.

    ``axis=None`` takes from the flattened array. ``mode`` is ``"raise"``,
    ``"wrap"``, or ``"clip"``, as in NumPy. ``indices`` is one int, which
    drops the axis, or a 1-D sequence of ints; an index array with more
    axes raises ``NotImplementedError``.
    """
    _values_only(axis, "mu.take's axis")
    a = Array(a)
    if a.meta.ndim == 0:
        # NumPy takes from a zero-dimensional array as from one of shape (1,).
        a = reshape(a, 1)
    if axis is None:
        a = reshape(a, -1)
        axis = 0
    axis = normalize_axis_index(operator.index(axis), a.meta.ndim, "take axis")
    if isinstance(indices, Array):
        # NumPy rejects a float index array by its dtype, so a stand-in of
        # its shape and dtype gives NumPy's TypeError first.
        stand_in = np.broadcast_to(np.zeros((), indices.dtype), indices.shape)
        np.take(np.arange(a.meta.shape[axis]), stand_in, mode=mode)
    _values_only(indices, "mu.take's indices")
    src_indices = np.take(np.arange(a.meta.shape[axis]), indices, mode=mode)
    if src_indices.ndim > 1:
        raise NotImplementedError(
            f"take with indices of shape {src_indices.shape} is not supported; "
            "only one int or a 1-D sequence is"
        )
    if src_indices.size == 0:
        shape = list(a.shape)
        shape[axis] = 0
        return _empty_with_shape(a, tuple(shape))
    taken = _take_along(a, src_indices.reshape(-1).tolist(), axis)
    return squeeze(taken, axis) if src_indices.ndim == 0 else taken


def _take_along(a: "Array", indices: list[int], axis: int) -> "Array":
    """``a`` gathered at ``indices`` on ``axis``. Every index is in
    ``0 .. a.shape[axis] - 1``."""
    meta = a.meta
    if axis == meta.channel_axis or (meta.ndim == 4 and axis == 0):
        if indices == list(range(meta.shape[axis])):
            return a
        key: list[Any] = [slice(None)] * meta.ndim
        key[axis] = indices
        return a[tuple(key)]
    if not meta.is_1d and axis == meta.spatial_axes[0]:
        return _take_spatial(a, indices, None)
    return _take_spatial(a, None, indices)


def _take_spatial(
    a: "Array", row_indices: Optional[list[int]], col_indices: Optional[list[int]]
) -> "Array":
    """One ``take`` of ``a``: dest row ``y`` reads source row
    ``row_indices[y]`` and dest column ``x`` reads source column
    ``col_indices[x]``. A list that is ``None`` or the identity leaves that
    axis as it is; ``a`` itself when both do."""
    if row_indices == list(range(a.meta.height)):
        row_indices = None
    if col_indices == list(range(a.meta.width)):
        col_indices = None
    if row_indices is None and col_indices is None:
        return a
    return emit(catalog.take, a, row_indices=row_indices, col_indices=col_indices)


def _resize_scales(scale: Any) -> Tuple[float, float]:
    """``resize``'s ``scale``, one number or ``(scale_rows, scale_cols)``,
    as two floats. A Python number or a pair of them is read without
    NumPy, which is slow on so few values; any other value goes through
    ``np.broadcast_to``, which raises for a shape that is not one value
    or two."""
    number = (int, float)
    if isinstance(scale, number):
        scales = (float(scale), float(scale))
    elif (
        isinstance(scale, (tuple, list))
        and len(scale) == 2
        and isinstance(scale[0], number)
        and isinstance(scale[1], number)
    ):
        scales = (float(scale[0]), float(scale[1]))
    else:
        values = np.broadcast_to(np.asarray(scale, dtype=np.float64), (2,))
        scales = (float(values[0]), float(values[1]))
    if not all(isfinite(value) and value > 0 for value in scales):
        raise ValueError(f"resize: scale {scale!r} must be finite and positive")
    return scales


def resize(
    image: ArrayLike,
    size: Any = None,
    *,
    scale: Any = None,
    interpolation: str = "auto",
    mode: str = "edge",
    constant_values: Any = 0,
) -> "Array":
    """Resample the rows and columns of a 2D image.

    ``size`` is ``(out_rows, out_cols)``. ``scale`` is output pixels per
    input pixel, one number for both axes or ``(scale_rows, scale_cols)``.
    Set one of them, or both:

    - ``size`` alone maps the whole input onto the whole output.
    - ``scale`` alone makes each output length the integer part of the
      input length times the scale, then maps as ``size`` does.
    - Both give the output ``size`` and map each output pixel back with
      ``scale``, so a pixel may read past the edge of the input.

    An output pixel is placed by its center: source row
    ``(row + 0.5) / scale_rows - 0.5``, and the same for columns.
    ``interpolation`` is

    - ``"nearest"``: the nearest source sample, the later one at a tie;
    - ``"bilinear"``: the 2 x 2 interpolant;
    - ``"area"``: a box filter. When no axis grows, the
      average of the source pixels each output pixel covers, weighted by
      their overlap. When either axis grows, both axes take two samples:
      output index ``d`` reads source index ``s = floor(d / scale)`` and
      ``s + 1``, and with ``f = d + 1 - (s + 1) * scale`` the weight of
      ``s + 1`` is 0 when ``f <= 0`` and ``f - floor(f)`` otherwise. On an
      axis that grows that is the part of the output pixel inside
      ``s + 1``, so a whole-number grow repeats each sample;
    - ``"auto"``: per axis, the area average when it shrinks, bilinear
      when it grows, and a copy when its scale is exactly 1.

    When the output has the input's size and each scale is ``None`` or
    exactly 1, every interpolation gives the input, and the result is
    ``image`` itself.

    A read past the edge of the image takes the pad ``mode``, as
    ``np.pad`` computes it: ``"edge"``, the default, as OpenCV reads past
    the edge, ``"reflect"``, ``"symmetric"`` or ``"constant"``. A crop
    that keeps its parent's canvas, such as a ``mu.Array.window``, reads
    the parent's pixels past its edge and pads past the canvas.
    ``constant_values`` is one value or one per channel.

    Each channel and each frame is resampled the same way. The result has
    the input's dtype; an integer result is rounded and saturated. On the
    core engine, a ``uint16`` bilinear resize, and an area resize of
    ``uint16`` that grows an axis, run in 16-bit fixed point, and the same
    resizes of ``float16`` run in float16 arithmetic, of 11 significant
    bits, on a CPU that has it, as does an area resize of ``float16``
    whose every axis keeps its size or shrinks by exactly 2 or 4.

    Differences from ``cv2.resize``: ``size`` is ``(rows, cols)``, not
    ``(width, height)``. ``"nearest"`` is ``INTER_NEAREST_EXACT``, not
    ``INTER_NEAREST``. With ``fx`` and ``fy`` alone OpenCV rounds the output size to nearest and
    keeps the factors for the mapping, and with ``dsize`` set it ignores
    them. ``"bilinear"`` in the default ``mode`` is ``INTER_LINEAR``. OpenCV's
    ``INTER_AREA`` drops a part of a source pixel smaller than 1e-3 from
    an average, which moves a float32 result by up to about 1e-3 of a
    sample; past the edge of the image it averages only the part of the
    window inside it.
    """
    _values_only(size, "mu.resize's size")
    _values_only(scale, "mu.resize's scale")
    _values_only(constant_values, "mu.resize's constant_values")
    image = Array(image)
    meta = image.meta
    if size is None and scale is None:
        raise TypeError("resize: pass size, scale, or both")
    scale_rows = scale_cols = None
    if scale is not None:
        scale_rows, scale_cols = _resize_scales(scale)
    if size is not None:
        if len(size) != 2:
            raise ValueError(f"resize: size must be (out_rows, out_cols), got {size!r}")
        out_rows, out_cols = (operator.index(length) for length in size)
    else:
        out_rows = int(meta.height * scale_rows)
        out_cols = int(meta.width * scale_cols)
        scale_rows = scale_cols = None
    fill_values = None
    if mode == "constant":
        fill_values = [float(value) for value in np.ravel(constant_values)]
        channels = meta.channels if meta.channel_axis is not None else 1
        if len(fill_values) not in (1, channels):
            raise ValueError(
                f"resize: constant_values must be one value or one per channel "
                f"({channels}), got {len(fill_values)}"
            )
    # Built even for a copy, so that a copy checks its arguments as any
    # resize does.
    resized = emit(
        catalog.resize,
        image,
        out_rows=out_rows,
        out_cols=out_cols,
        scale_rows=scale_rows,
        scale_cols=scale_cols,
        interpolation=interpolation,
        mode=mode,
        constant_values=fill_values,
    )
    if (
        (out_rows, out_cols) == (meta.height, meta.width)
        and scale_rows in (None, 1.0)
        and scale_cols in (None, 1.0)
    ):
        return image
    return resized


def broadcast_to(array: ArrayLike, shape: Any) -> "Array":
    """Stretch size-1 axes to ``shape``, like ``numpy.broadcast_to``.

    Shapes are right-aligned. A missing leading axis counts as length 1.
    Each source axis must be 1 or already the destination length. The
    stretch is ``tile`` with those repeat counts. A source whose axes land
    on a different height, width, or channel count is reshaped first, as a
    view of the same samples. ``(8, 8, 3)`` to ``(1080, 1920, 3)`` raises;
    repeating a patch is ``tile``.
    """
    _values_only(shape, "mu.broadcast_to's shape")
    array = Array(array)
    dest = _as_shape(shape)
    src = array.shape
    if len(dest) < len(src):
        raise ValueError(
            f"cannot broadcast shape {src} to {dest}: the source has more axes"
        )
    padded = (1,) * (len(dest) - len(src)) + src
    reps = []
    for src_len, dest_len in zip(padded, dest):
        if src_len == dest_len:
            reps.append(1)
        elif src_len == 1:
            reps.append(dest_len)
        else:
            raise ValueError(f"cannot broadcast shape {src} to {dest}")
    if padded != src:
        array = _reshape_layout(array, padded)
    if all(count == 1 for count in reps):
        return array
    return tile(array, tuple(reps))
