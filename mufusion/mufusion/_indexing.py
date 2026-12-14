# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 mu-files
"""Index keys and gathers, for ``Array.__getitem__`` and ``take``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np

from ._array import Array, _reshape_layout, _values_only
from ._meta import ArrayMeta
from ._ops.geometry import _take_spatial


def _slice_span(slc: slice, length: int, name: str) -> Tuple[int, int, int]:
    """Return ``(start, size, step)`` for a 1-d slice on an axis of ``length``.

    ``start`` is the first sample. ``size`` is the sample count. ``step``
    is the source step, including -1.
    """
    start, stop, step = slc.indices(length)
    n = len(range(start, stop, step))
    if n == 0:
        raise _EmptySelection
    return start, n, step


class _EmptySelection(Exception):
    """An index selects nothing on one axis, so the result is empty.
    ``Array.window`` catches it and returns an empty array."""


def _as_axis_int(value: Any, name: str) -> int:
    """Require a real integer for a window keyword (bool is not an int)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return int(value)


def _wrap_index(value: Any, size: int, axis: int, what: str) -> int:
    """NumPy wrap of one index on axis ``axis``, of length ``size``, into
    ``0 .. size-1``. ``what`` names the axis's entries in errors:
    ``"channel"`` or ``"frame"``."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{what} index must be an int")
    raw = int(value)
    index = raw + size if raw < 0 else raw
    if index < 0 or index >= size:
        raise IndexError(
            f"index {value} is out of bounds for axis {axis} with size {size}"
        )
    return index


def _selection_key(
    key: Any, size: int, axis: int, what: str
) -> Tuple[Optional[list[int]], bool]:
    """The source indices that ``key``, the index on axis ``axis`` of
    length ``size``, reads, and whether it drops that axis. ``what`` names
    the axis's entries in errors: ``"row"``, ``"column"``, ``"channel"``,
    or ``"frame"``.

    The list is ``None`` when it is identity ``0..size-1``. An integer
    index drops the axis, as in NumPy; a slice or a sequence keeps it,
    even for one entry. A boolean mask reads the indices where it is
    true. An index array of more than one axis raises
    ``NotImplementedError``.
    """
    rank_drop = _is_int_index(key)
    if isinstance(key, slice):
        start, stop, step = key.indices(size)
        indices = list(range(start, stop, step))
        if not indices:
            raise _EmptySelection
    else:
        if isinstance(key, (np.ndarray, list, tuple)):
            index = np.asarray(key)
            if index.dtype.kind == "b" and index.ndim == 1:
                if index.size != size:
                    raise IndexError(
                        f"boolean index did not match indexed array along axis {axis}; "
                        f"size of axis is {size} but size of corresponding boolean axis "
                        f"is {index.size}"
                    )
                index = np.flatnonzero(index)
            if index.ndim > 1:
                raise NotImplementedError(
                    f"indexing with an index array of shape {index.shape} is not "
                    "supported; only a 1-D index array is"
                )
            rank_drop = index.ndim == 0
            values = index.reshape(-1).tolist()
        elif rank_drop:
            values = [int(key)]
        else:
            raise TypeError(
                f"{what} index must be an int, a slice, or a sequence of ints"
            )
        if not values:
            raise _EmptySelection
        indices = [_wrap_index(value, size, axis, what) for value in values]
    if indices == list(range(size)):
        return None, rank_drop
    return indices, rank_drop


def _expand_index_key(
    key: Any, meta: ArrayMeta
) -> Tuple[Tuple[Any, ...], Tuple[int, ...]]:
    """Split an index key into one entry per axis of ``meta.shape`` and the
    new axes.

    At most one Ellipsis is replaced with ``slice(None)``,
    and a short key such as ``t[:]`` or ``t[10:90]`` is padded on the right
    with ``slice(None)``, as in NumPy.

    Each ``None`` (``np.newaxis``) adds an axis of length 1. The second
    value is the position of each new axis in the result's shape, so
    ``(H, W)[:, None, :]`` gives ``(1,)`` and ``(N,)[None, :, None]`` gives
    ``(0, 2)``. The result may have at most 4 axes.

    Every axis may be an int (which drops that axis), a slice, an index
    array, or a boolean mask. ``_gather_per_axis`` decides which index
    arrays NumPy reads one axis at a time, and ``_take_spatial_indices``
    lowers what is not a slice on the rows and the columns.
    """
    ndim = meta.ndim
    items: Tuple[Any, ...] = key if isinstance(key, tuple) else (key,)

    n_ellipsis = sum(item is Ellipsis for item in items)
    if n_ellipsis > 1:
        raise IndexError("an index can only have a single ellipsis ('...')")
    n_explicit = sum(item is not Ellipsis and item is not None for item in items)
    if n_explicit > ndim:
        raise IndexError(
            f"too many indices for array: array is {ndim}-dimensional, "
            f"but {n_explicit} were indexed"
        )
    fill = (slice(None),) * (ndim - n_explicit)
    empty_ellipsis_at = None
    if n_ellipsis == 1:
        ellipsis_at = next(at for at, item in enumerate(items) if item is Ellipsis)
        items = items[:ellipsis_at] + fill + items[ellipsis_at + 1 :]
        if not fill:
            empty_ellipsis_at = ellipsis_at
    else:
        items = items + fill
    if any(not isinstance(item, slice) and np.ndim(item) > 0 for item in items):
        if _raise_what_numpy_raises(meta.shape, items) == 0:
            # NumPy checks no index when the index arrays select nothing.
            raise _EmptySelection
        items = _gather_per_axis(items, empty_ellipsis_at)

    axes = []
    new_axes = []
    rank = 0
    for item in items:
        if item is None:
            new_axes.append(rank)
            rank += 1
            continue
        axes.append(item)
        if isinstance(item, slice) or np.ndim(item) > 0:
            rank += 1
    if rank > 4:
        raise NotImplementedError(
            f"newaxis would give {rank} axes; an array has at most 4 (N, H, W, C)"
        )
    spatial = axes if ndim < 3 else [axes[axis] for axis in meta.spatial_axes]
    for item in spatial:
        if isinstance(item, slice):
            continue
        index = _index_array(item)
        if index.dtype.kind not in "iub":
            raise IndexError(
                "only integers, slices (`:`), ellipsis (`...`), numpy.newaxis (`None`) "
                f"and integer or boolean arrays are valid indices, got {item!r}"
            )
    return tuple(axes), tuple(new_axes)


def _index_key_stand_ins(key: Any) -> Optional[Any]:
    """``key``, an index key, with each Array entry as a stand-in of its
    shape and dtype that holds one sample, true for a mask and 0 for
    indices, or ``None`` when it has no Array. NumPy checks the stand-ins
    as it would the arrays, without their values. A list that holds an
    Array raises ``NotImplementedError``, as NumPy would read its values."""
    items = key if isinstance(key, tuple) else (key,)
    if not any(isinstance(item, Array) for item in items):
        for item in items:
            _values_only(item, "an index")
        return None
    stand_ins = []
    for item in items:
        if isinstance(item, Array):
            sample = (
                np.ones((), bool) if item.dtype == bool else np.zeros((), item.dtype)
            )
            item = np.broadcast_to(sample, item.shape)
        else:
            _values_only(item, "an index")
        stand_ins.append(item)
    return tuple(stand_ins) if isinstance(key, tuple) else stand_ins[0]


def _index_array(item: Any) -> np.ndarray:
    """``item``, an index entry, as an ndarray. NumPy reads an empty list
    as integer indices, which ``np.asarray`` would make float64."""
    if isinstance(item, list) and not item:
        return np.zeros(0, np.intp)
    return np.asarray(item)


def _is_int_index(item: Any) -> bool:
    return isinstance(item, (int, np.integer)) and not isinstance(
        item, (bool, np.bool_)
    )


def _raise_what_numpy_raises(shape: Tuple[int, ...], items: Tuple[Any, ...]) -> int:
    """Index a stand-in of ``shape`` with ``items``, so a key NumPy rejects
    raises NumPy's own error. The stand-in has no memory of its own, and
    each slice is cut to one entry, so only the result of the index arrays
    is allocated. Returns the size of that result, which is 0 when the
    result of ``items`` is empty because of its index arrays or an axis of
    length 0."""
    stand_in = np.broadcast_to(np.zeros((), dtype=bool), shape)
    cut = tuple(slice(0, 1) if isinstance(item, slice) else item for item in items)
    return stand_in[cut].size


def _gather_per_axis(
    items: Tuple[Any, ...], empty_ellipsis_at: Optional[int] = None
) -> Tuple[Any, ...]:
    """``items``, a key with one entry per axis and its ``None`` entries,
    with each index array as the 1-D list it gathers on its own axis.
    ``empty_ellipsis_at`` is the position of the entry that followed an
    ``...`` that stood for no axes; NumPy still counts it as separating
    the entries on either side.

    When a key has an index array and another int or index array, NumPy
    broadcasts them together. The result is a gather on each axis in turn
    only when the arrays form an open mesh, as ``np.ix_`` builds: K arrays
    of K axes, array ``k`` of length 1 on every axis but ``k``. A single
    1-D array or 1-D boolean mask is a mesh of one. NumPy also has to keep
    the gathered axes where the gather puts them: in place when the
    indexed entries are adjacent in the key, and in front of the other
    axes when a slice or a ``None`` separates them. Any other key raises
    ``NotImplementedError``.
    """
    indexed = [
        at
        for at, item in enumerate(items)
        if item is not None and not isinstance(item, slice)
    ]
    arrays = [at for at in indexed if np.ndim(items[at]) > 0]
    if not arrays or indexed == arrays[:1]:
        return items
    meshes = [_index_array(items[at]) for at in arrays]
    count = len(meshes)
    is_mesh = all(
        mesh.ndim == count
        and (count == 1 or mesh.dtype.kind != "b")
        and all(size == 1 for dim, size in enumerate(mesh.shape) if dim != k)
        for k, mesh in enumerate(meshes)
    )
    if not is_mesh:
        shapes = ", ".join(str(mesh.shape) for mesh in meshes)
        raise NotImplementedError(
            f"indexing with index arrays of shapes {shapes} is not supported; only one "
            "1-D index array is, or an open mesh such as np.ix_(rows, cols)"
        )
    adjacent = indexed == list(range(indexed[0], indexed[-1] + 1)) and not (
        empty_ellipsis_at is not None and indexed[0] < empty_ellipsis_at <= indexed[-1]
    )
    kept_before_last_array = any(
        item is None or isinstance(item, slice) for item in items[: arrays[-1]]
    )
    if not adjacent and kept_before_last_array:
        raise NotImplementedError(
            "indexing with index arrays on axes that are not adjacent is not supported; "
            "NumPy moves the indexed axes to the front. Index one axis at a time, for "
            "example a[rows][:, :, chans]"
        )
    key = list(items)
    for at, mesh in zip(arrays, meshes):
        key[at] = mesh.reshape(-1)
    return tuple(key)


def _take_spatial_indices(
    a: "Array", axes: Tuple[Any, ...]
) -> Tuple["Array", Tuple[Any, ...], Tuple[int, ...]]:
    """Lower what is not a slice on the rows or the columns of ``axes``,
    the key ``_expand_index_key`` gives for ``a``, to a slice.

    The index lists on the rows and the columns become one ``take`` of
    ``a``. An int becomes the slice of that one row or column, and its
    axis is listed for the caller to squeeze after the window. Returns the
    array to take the window of, the new key, and the axes to squeeze.
    """
    meta = a.meta
    spatial = range(meta.ndim) if meta.ndim < 3 else meta.spatial_axes
    key = list(axes)
    squeezed = []
    lists: dict[int, Optional[list[int]]] = {}
    for axis in spatial:
        if isinstance(axes[axis], slice):
            continue
        size = meta.shape[axis]
        what = "row" if meta.ndim > 1 and axis == spatial[0] else "column"
        indices, drops_axis = _selection_key(axes[axis], size, axis, what)
        if drops_axis:
            start = indices[0] if indices else 0
            key[axis] = slice(start, start + 1)
            squeezed.append(axis)
            continue
        lists[axis] = indices
        key[axis] = slice(None)
    if meta.is_1d:
        a = _take_spatial(a, None, lists.get(0))
    else:
        rows_axis, cols_axis = spatial
        a = _take_spatial(a, lists.get(rows_axis), lists.get(cols_axis))
    return a, tuple(key), tuple(squeezed)


@dataclass(frozen=True)
class _Window:
    """Spatial box plus optional channel and frame gathers.

    ``left`` and ``top`` are the first sample. ``row_step`` and ``col_step``
    are the source steps, including -1. ``src_channels`` is ``None`` when
    the channel axis is identity, and ``src_frames`` when the frame axis of
    a 4-axis stack is. ``drops_channel_axis`` and ``drops_frame_axis`` are
    true when an integer index removes that axis. ``left`` and ``top`` may
    be negative so a later window can reach back into the parent canvas.
    """

    left: int
    top: int
    width: int
    height: int
    row_step: int = 1
    col_step: int = 1
    src_channels: Optional[list[int]] = None
    drops_channel_axis: bool = False
    src_frames: Optional[list[int]] = None
    drops_frame_axis: bool = False

    def is_full(self, meta: ArrayMeta) -> bool:
        return (
            self.left == 0
            and self.top == 0
            and self.width == meta.width
            and self.height == meta.height
            and self.row_step == 1
            and self.col_step == 1
            and self.src_channels is None
            and self.src_frames is None
        )


def _window_from_slices(
    meta: ArrayMeta, rows: Any, cols: Any, channels: Any = None, frames: Any = None
) -> _Window:
    src_channels = None
    drops_channel_axis = False
    if channels is not None:
        if len(meta.shape) < 3:
            raise IndexError("too many indices for a (H, W) array")
        src_channels, drops_channel_axis = _selection_key(
            channels, meta.channels, meta.channel_axis, "channel"
        )
    src_frames = None
    drops_frame_axis = False
    if frames is not None:
        src_frames, drops_frame_axis = _selection_key(frames, meta.frames, 0, "frame")
    top, height, row_step = _slice_span(rows, meta.height, "rows")
    left, width, col_step = _slice_span(cols, meta.width, "cols")
    return _Window(
        left=left,
        top=top,
        width=width,
        height=height,
        row_step=row_step,
        col_step=col_step,
        src_channels=src_channels,
        drops_channel_axis=drops_channel_axis,
        src_frames=src_frames,
        drops_frame_axis=drops_frame_axis,
    )


def _window_from_rect(
    left: int | None,
    top: int | None,
    width: int | None,
    height: int | None,
) -> _Window:
    """The box given as ``left``, ``top``, ``width``, ``height`` keywords.

    ``width`` and ``height`` must be at least 1.
    """
    rect = (left, top, width, height)
    if any(v is None for v in rect):
        raise TypeError(
            "window requires a slice region or left, top, width, and height"
        )
    left_i = _as_axis_int(left, "left")
    top_i = _as_axis_int(top, "top")
    width_i = _as_axis_int(width, "width")
    height_i = _as_axis_int(height, "height")
    if width_i < 1 or height_i < 1:
        raise ValueError(
            f"window: invalid box top={top_i} left={left_i} "
            f"width={width_i} height={height_i}"
        )
    return _Window(left=left_i, top=top_i, width=width_i, height=height_i)


def _without_dropped_axes(array: "Array", window: _Window) -> "Array":
    """``array``, the window op of ``window``, without the axes that integer
    indices in ``window`` drop. A stack that loses its frame axis is one
    ``(H, W, C)`` image; one that loses its channel axis is ``(N, H, W)``,
    a frame per index of axis 0 as in a CHW array."""
    meta = array.meta
    dropped = set()
    if window.drops_frame_axis:
        dropped.add(0)
    if window.drops_channel_axis:
        dropped.add(meta.channel_axis)
    if not dropped:
        return array
    shape = tuple(size for axis, size in enumerate(meta.shape) if axis not in dropped)
    channel_axis = None
    if len(shape) == 3:
        channel_axis = 0 if window.drops_channel_axis else 2
    return _reshape_layout(array, shape, channel_axis)
