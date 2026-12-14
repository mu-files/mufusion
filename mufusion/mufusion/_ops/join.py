# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 mu-files
"""``composite`` and the joins built on it: ``concatenate``, ``stack``,
``vstack``, ``hstack`` and ``dstack``."""

from __future__ import annotations

import operator
from typing import Any, Callable, Optional, Sequence, Tuple

import numpy as np
from numpy.lib.array_utils import normalize_axis_index

from .._array import Array, ArrayLike, _empty_with_shape, _values_only
from .._engines import ops as catalog
from .._engines.build import emit
from .._indexing import _index_array, _is_int_index
from .._meta import _meta_from_shape, supported_dtype
from .fill import _emit_fill


def _placement_axis(
    entry: Any, dest_len: int, src_len: int, axis: str
) -> Tuple[int, Optional[np.ndarray]]:
    """One entry of a composite origin, as ``(start, indices)``. An int is
    the first of ``src_len`` consecutive dest indices, ``(entry, None)``.
    A 1D list, ndarray or boolean mask is the dest index of each source
    index, as a NumPy index of an axis of ``dest_len``, and ``indices`` is
    those dest indices as an int32 array; a list of consecutive ascending
    indices is returned as its start."""
    if _is_int_index(entry):
        start = operator.index(entry)
        placed = range(dest_len)[start : start + src_len]
        if len(placed) == src_len:
            return placed.start, None
        if not placed and src_len == 1:
            raise NotImplementedError(
                f"composite source of length 1 at {axis} {start} lies past the edge of "
                f"a base of length {dest_len} and writes nothing; drop the placement"
            )
        raise ValueError(
            f"could not broadcast a source of length {src_len} on the {axis} axis "
            f"into the {len(placed)} {axis}s from {start} of a base of length {dest_len}"
        )
    if isinstance(entry, Array):
        raise NotImplementedError(
            f"composite {axis} index from an mu.Array is not supported; pass a list "
            "or an ndarray"
        )
    if not isinstance(entry, (list, tuple, np.ndarray)) or np.ndim(entry) == 0:
        raise NotImplementedError(
            f"composite {axis} origin must be an int, a 1D index list or a boolean "
            f"mask, got {entry!r}"
        )
    indices = np.arange(dest_len, dtype=np.int32)[_index_array(entry)]
    if indices.ndim != 1:
        raise NotImplementedError(
            f"composite {axis} index of shape {indices.shape} is not supported; "
            "pass a 1D index list"
        )
    if len(indices) != src_len:
        if src_len == 1:
            raise NotImplementedError(
                f"composite source of length 1 on the {axis} axis is not repeated over "
                f"{len(indices)} indices; repeat it first with mu.broadcast_to"
            )
        raise ValueError(
            f"could not broadcast a source of length {src_len} on the {axis} axis "
            f"into {len(indices)} indices"
        )
    if len(indices) and np.array_equal(indices, indices[0] + np.arange(len(indices))):
        return int(indices[0]), None
    return 0, indices


def composite(base: ArrayLike, *placements: tuple) -> "Array":
    """Write each source onto ``base``. ``base`` is unchanged.

    A placement is ``(origin, source)`` or ``(origin, source, channels)``.
    ``origin`` is ``(row, col)`` in ``base``, in NumPy index order, not
    ``(x, y)`` as in PIL or OpenCV; it is ``(col,)`` when ``base`` is 1D.
    ``channels`` is the dest channel of each of that source's channels.
    Without it, source channel ``i`` is written to dest channel ``i``. A
    later placement overwrites an earlier one where they overlap.

    The same placements work on a packed base ``(h, w, c)`` and a CHW
    base ``(c, h, w)``. For a source of height ``h`` and width ``w``, a
    placement is the NumPy assignment::

        ((r, c), src)          packed: out[r:r+h, c:c+w, :] = src
                               CHW:    out[:, r:r+h, c:c+w] = src
        ((r, c), src, chans)   packed: out[r:r+h, c:c+w, chans] = src
                               CHW:    out[chans, r:r+h, c:c+w] = src

    Either entry of the origin may instead be a list of dest indices, one
    per source row or column (packed shown; CHW adds ``:`` first)::

        (([5, 0, 2], [8, 1, 6, 2]), src)   out[np.ix_([5, 0, 2], [8, 1, 6, 2])] = src
        (([5, 0, 2], c), src)              out[[5, 0, 2], c:c+w] = src
        ((r, [8, 1, 6, 2]), src)           out[r:r+h, [8, 1, 6, 2]] = src

    Here ``src`` has 3 rows and 4 columns: source row 0 goes to dest row
    5, row 1 to row 0, row 2 to row 2. A list may also be a boolean mask
    of the base's rows or columns, with as many ``True`` entries as the
    source has rows or columns. Negative indices count from the end.
    Where a list repeats an index, the later source row or column is the
    one written.

    A source has the base's layout. A 2D source is one channel and fits
    either layout. A 3D source of the other layout raises ``ValueError``;
    transpose it first.

    The result has the base's dtype, and a source of another dtype is cast
    to it as NumPy's assignment casts: ``uint8`` 200 in a ``float32`` base
    is 200.0, not rescaled, and a float in an integer base is truncated
    toward zero. A value outside the base's range saturates to it, where
    NumPy's assignment wraps or is undefined. Rescaling a source to the
    base's range is ``mu.convert_dtype`` on the source first.
    """
    base = Array(base)
    base_chw = base.meta.channel_axis == 0
    sources: list[Array] = []
    # Each table attr, as its entries, each an int32 array, and the source
    # of each entry. The entries are joined end to end into the attr, and
    # the engine reads the source list as the attr's ``_source``. An entry
    # stays an array, as the attr is, so that a list of 1000 indices is not
    # made into 1000 Python ints and checked one at a time.
    tables: dict[str, tuple[list[np.ndarray], list[int]]] = {
        key: ([], []) for key in ("by_position", "by_row_col", "dest_channels")
    }

    def add_entry(key: str, entry: Sequence[int] | np.ndarray) -> None:
        table, entry_sources = tables[key]
        table.append(np.asarray(entry, dtype=np.int32))
        entry_sources.append(len(sources) - 1)

    for placement in placements:
        if (
            not isinstance(placement, tuple)
            or not 2 <= len(placement) <= 3
            or not isinstance(placement[0], (tuple, list))
        ):
            raise TypeError(
                "a composite placement is (origin, source) or "
                "(origin, source, channels), as in "
                f"composite(base, ((row, col), source)), got {placement!r}"
            )
        origin, source, *channels = placement
        source = Array(source)
        if 4 in (base.meta.ndim, source.meta.ndim):
            raise NotImplementedError(
                f"composite of a 4-axis stack is not supported (base {base.shape}, "
                f"source {source.shape})"
            )
        if source.meta.ndim == 3 and (source.meta.channel_axis == 0) != base_chw:
            if base_chw:
                source_layout, axes = "packed", "(2, 0, 1)"
            else:
                source_layout, axes = "CHW", "(1, 2, 0)"
            raise ValueError(
                f"composite source of shape {source.shape} is {source_layout} and the base "
                f"of shape {base.shape} is not; give it the base's layout with "
                f"source.transpose{axes}"
            )
        if len(origin) == 2:
            row, col = origin
        elif len(origin) == 1 and base.meta.is_1d:
            row, col = 0, origin[0]
        else:
            expected = "(col,)" if base.meta.is_1d else "(row, col)"
            raise ValueError(
                f"composite origin for shape {base.shape} must be {expected}, got {origin!r}"
            )
        top, rows = _placement_axis(row, base.meta.height, source.meta.height, "row")
        left, cols = _placement_axis(col, base.meta.width, source.meta.width, "column")
        if source.meta.size == 0:
            continue
        sources.append(source)
        if rows is None and cols is None:
            add_entry("by_position", (top, left))
        else:
            if rows is None:
                rows = np.arange(top, top + source.meta.height, dtype=np.int32)
            if cols is None:
                cols = np.arange(left, left + source.meta.width, dtype=np.int32)
            add_entry("by_row_col", np.concatenate((rows, cols)))
        if channels:
            _values_only(channels[0], "mu.composite's channels")
            dest_channels = [operator.index(channel) for channel in channels[0]]
            if base.meta.channel_axis is not None:
                # NumPy's own IndexError for a channel the base does not have.
                dest_channels = np.arange(base.meta.channels)[dest_channels].tolist()
            add_entry("dest_channels", dest_channels)
    if placements and not sources:
        return base
    attrs: dict[str, Any] = {}
    for key, (table, entry_sources) in tables.items():
        if entry_sources:
            attrs[key] = np.concatenate(table)
            attrs[f"{key}_source"] = entry_sources
    return emit(catalog.composite, base, *sources, **attrs)


def _image_sequence(name: str, arrays: Sequence[ArrayLike]) -> list["Array"]:
    """The arrays in ``arrays``. An ndarray is the sequence of its first-axis
    slices, as in NumPy. An ``Array`` is lazy and is not iterated."""
    if isinstance(arrays, (Array, str, bytes)):
        raise TypeError(
            f"{name} takes a sequence of arrays, got {type(arrays).__name__}"
        )
    items = [Array(item) for item in arrays]
    if not items:
        raise ValueError(f"need at least one array to {name}")
    return items


def _empty_join(
    join: Callable[[list[np.ndarray]], np.ndarray], images: Sequence["Array"]
) -> "Array":
    """The result of ``join``, a NumPy join such as ``np.concatenate``, of
    ``images``, which are all empty. NumPy joins empty stand-ins, so it
    checks the shapes and gives the result's shape and dtype."""
    joined = join([np.empty(image.shape, image.dtype) for image in images])
    dtype = supported_dtype(joined.dtype)
    if joined.ndim > 4:
        raise NotImplementedError(
            f"the result has {joined.ndim} axes; an array has at most 4 (N, H, W, C)"
        )
    return _empty_with_shape(images[0], joined.shape, dtype)


def _join_channels(name: str, images: Sequence["Array"], channel_axis: int) -> "Array":
    """One ``fill`` of the 3-axis result, with each image written at
    ``(0, 0)`` into the channels after the images before it.

    ``channel_axis`` is the result's channel axis. A ``(N,)`` or ``(H, W)``
    image is one channel; a 3-axis image has the result's layout. The
    result is that fill: origin ``(0, 0)`` and a canvas the size of the
    result. The dtype is NumPy's promotion, and ``composite`` casts an
    image of another dtype to it as it writes the image.
    """
    height, width = images[0].meta.height, images[0].meta.width
    for image in images[1:]:
        if image.meta.height != height or image.meta.width != width:
            shapes = [tuple(image.shape) for image in images]
            raise ValueError(
                f"{name} inputs must have the same height and width, got shapes {shapes}"
            )
    dtype = supported_dtype(np.result_type(*(image.dtype for image in images)))
    shape = [height, width]
    shape.insert(channel_axis, sum(image.meta.channels for image in images))
    base = _emit_fill(_meta_from_shape(tuple(shape), dtype, channel_axis), 0)
    start = 0
    placements = []
    for image in images:
        count = image.meta.channels
        placements.append(((0, 0), image, list(range(start, start + count))))
        start += count
    return composite(base, *placements)


def _join_rows_or_columns(name: str, images: Sequence["Array"], axis: int) -> "Array":
    """One ``fill`` of the result, with each image written after the images
    before it along ``axis``, the rows or the columns axis of every image.

    The images have one layout and match on every other axis, as in NumPy.
    A 1D image's one axis is its columns. Dtype, origin, and canvas are as
    in ``_join_channels``.
    """
    first = images[0].meta
    for image in images[1:]:
        if any(
            size != first_size
            for index, (size, first_size) in enumerate(zip(image.shape, first.shape))
            if index != axis
        ):
            shapes = [tuple(image.shape) for image in images]
            raise ValueError(
                f"{name} inputs must match on every axis but axis {axis}, got shapes {shapes}"
            )
    along_rows = not first.is_1d and axis == first.spatial_axes[0]
    dtype = supported_dtype(np.result_type(*(image.dtype for image in images)))
    shape = list(first.shape)
    shape[axis] = sum(image.shape[axis] for image in images)
    base = _emit_fill(_meta_from_shape(tuple(shape), dtype, first.channel_axis), 0)
    offset = 0
    placements = []
    for image in images:
        if first.is_1d:
            origin: Tuple[int, ...] = (offset,)
        elif along_rows:
            origin = (offset, 0)
        else:
            origin = (0, offset)
        placements.append((origin, image))
        offset += image.shape[axis]
    return composite(base, *placements)


def concatenate(arrays: Sequence[ArrayLike], axis: int = 0) -> "Array":
    """Join arrays along an existing axis, as ``np.concatenate``.

    The inputs have the same number of axes and match on every axis but
    ``axis``, which may be the channel axis, the rows, or the columns. A
    3-axis input has the same channel axis as the others. The result is
    its own array at origin ``(0, 0)``, with a canvas the size of the
    result.

    The dtype is NumPy's promotion. uint8 ``255`` joined with float32 is
    ``255.0``.
    """
    _values_only(axis, "mu.concatenate's axis")
    images = _image_sequence("concatenate", arrays)
    if all(image.meta.size == 0 for image in images):
        return _empty_join(
            lambda stand_ins: np.concatenate(stand_ins, axis=axis), images
        )
    shapes = [tuple(image.shape) for image in images]
    if len({image.ndim for image in images}) != 1:
        raise ValueError(
            f"concatenate inputs must have the same number of axes, got shapes {shapes}"
        )
    ndim = images[0].ndim
    if ndim == 0:
        # NumPy's own error: zero-dimensional arrays cannot be concatenated.
        np.concatenate([np.zeros((), image.dtype) for image in images], axis=axis)
    if ndim == 4:
        raise NotImplementedError(
            f"concatenate of a 4-axis stack is not supported (shape {images[0].shape})"
        )
    if len({image.meta.channel_axis for image in images}) != 1:
        raise NotImplementedError(
            f"concatenate of arrays with their channels on different axes is not "
            f"supported, got shapes {shapes}; give them one layout with mu.moveaxis"
        )
    resolved = normalize_axis_index(axis, ndim, "concatenate axis")
    if resolved == images[0].meta.channel_axis:
        return _join_channels("concatenate", images, resolved)
    return _join_rows_or_columns("concatenate", images, resolved)


def stack(arrays: Sequence[ArrayLike], axis: int = 0) -> "Array":
    """Stack zero-dimensional, 1D or ``(H, W)`` arrays along a new axis, as
    ``np.stack``.

    ``K`` zero-dimensional arrays give ``(K,)``. ``K`` arrays of shape ``(N,)`` give ``(K, N)`` for ``axis`` ``0``,
    NumPy's default, and ``(N, K)`` for ``axis`` ``1``. ``K`` arrays of
    shape ``(H, W)`` give ``(K, H, W)`` for ``axis`` ``0`` and
    ``(H, W, K)`` for ``axis`` ``-1``. The inputs share a shape. Dtype,
    origin, and canvas match ``concatenate``.
    """
    _values_only(axis, "mu.stack's axis")
    images = _image_sequence("stack", arrays)
    if all(image.meta.size == 0 for image in images):
        return _empty_join(lambda stand_ins: np.stack(stand_ins, axis=axis), images)
    if len({tuple(image.shape) for image in images}) != 1:
        shapes = [tuple(image.shape) for image in images]
        raise ValueError(f"stack inputs must have the same shape, got shapes {shapes}")
    ndim = images[0].ndim
    if ndim == 0:
        normalize_axis_index(axis, 1, "stack axis")
        return _join_rows_or_columns(
            "stack", [image.reshape(1, 1) for image in images], 1
        ).reshape(len(images))
    if ndim == 1:
        resolved = normalize_axis_index(axis, 2, "stack axis")
        new_shape = (1, -1) if resolved == 0 else (-1, 1)
        return _join_rows_or_columns(
            "stack", [image.reshape(new_shape) for image in images], resolved
        )
    if ndim != 2:
        raise NotImplementedError(
            f"stack of shape {images[0].shape} is not supported; only "
            "zero-dimensional, 1D and (H, W) arrays can be stacked"
        )
    resolved = normalize_axis_index(axis, 3, "stack axis")
    return _join_channels("stack", images, resolved)


def vstack(arrays: Sequence[ArrayLike]) -> "Array":
    """Join arrays along axis 0, as ``np.vstack``. A ``(N,)`` input is the
    row ``(1, N)``, and a zero-dimensional input ``(1, 1)``. Dtype, origin,
    and canvas match ``concatenate``."""
    images = _image_sequence("vstack", arrays)
    rows = [image.reshape(1, -1) if image.ndim <= 1 else image for image in images]
    return concatenate(rows, axis=0)


def hstack(arrays: Sequence[ArrayLike]) -> "Array":
    """Join arrays along axis 1, as ``np.hstack``, or along axis 0 when the
    first input is 1D. A zero-dimensional input is ``(1,)``. Dtype, origin,
    and canvas match ``concatenate``."""
    images = [
        image.reshape(1) if image.ndim == 0 else image
        for image in _image_sequence("hstack", arrays)
    ]
    return concatenate(images, axis=0 if images[0].ndim == 1 else 1)


def dstack(arrays: Sequence[ArrayLike]) -> "Array":
    """Join arrays along axis 2, as ``np.dstack``.

    A ``(N,)`` input is one channel of a one-row image and a ``(H, W)``
    input is one channel. When every input has 3 axes, this is
    ``concatenate`` along axis 2: the channels of ``(H, W, C)`` inputs,
    the columns of ``(C, H, W)`` inputs. Dtype, origin, and canvas match
    ``concatenate``.
    """
    images = _image_sequence("dstack", arrays)
    if all(image.meta.size == 0 for image in images):
        return _empty_join(np.dstack, images)
    if all(image.ndim == 3 for image in images):
        return concatenate(images, axis=2)
    for image in images:
        if image.ndim >= 3 and image.meta.channel_axis != 2:
            raise NotImplementedError(
                f"dstack of shape {image.shape} with channel_axis "
                f"{image.meta.channel_axis} and a 1D or 2D input is not supported; "
                "a 1D or 2D input is joined as one channel, so put the channels "
                "last with mu.moveaxis"
            )
    return _join_channels("dstack", images, 2)
