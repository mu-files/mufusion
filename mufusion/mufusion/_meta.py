# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 mu-files
"""Dtypes and ``ArrayMeta``: the shape, dtype and layout of an array,
without its pixels."""

from __future__ import annotations

import operator
import struct
from dataclasses import dataclass, field, replace
from math import prod
from typing import Any, Optional, Tuple

import numpy as np
from numpy.lib.array_utils import normalize_axis_index
from numpy.typing import DTypeLike

# The dtypes an array can hold.
SUPPORTED_DTYPES = tuple(
    np.dtype(t) for t in (np.float32, np.float16, np.uint8, np.uint16, np.bool_)
)
_SUPPORTED_DTYPE_NAMES = ", ".join(dtype.name for dtype in SUPPORTED_DTYPES)


def supported_dtype(value: DTypeLike) -> np.dtype:
    """``value`` (a dtype, scalar type, or string such as ``"f4"``) as a
    native-byte-order ``np.dtype`` that an array can hold.

    A dtype that NumPy has and an array cannot hold raises
    ``NotImplementedError`` with a message that says how to convert the
    input. No input is converted automatically. A value that is not a
    dtype raises NumPy's ``TypeError``, and ``None`` is float64, as NumPy
    reads them.
    """
    # Identity, not ==: ``==`` converts a string or a type to a dtype
    # first, which is the slow path below.
    for supported_type in SUPPORTED_DTYPES:
        if value is supported_type:
            return supported_type
    dtype = np.dtype(value)
    for supported_type in SUPPORTED_DTYPES:
        if dtype == supported_type:
            return supported_type
    if dtype.kind == "f" and dtype.itemsize == 8:
        raise NotImplementedError(
            "float64 is not supported; mufusion computes in float32. "
            "Convert with arr.astype(np.float32)."
        )
    if not dtype.isnative and dtype.newbyteorder("=") in SUPPORTED_DTYPES:
        raise NotImplementedError(
            f"big-endian {dtype.str} is not supported. Convert to native byte order "
            'with arr.astype(arr.dtype.newbyteorder("=")).'
        )
    raise NotImplementedError(
        f"dtype {dtype} is not supported. Supported dtypes: {_SUPPORTED_DTYPE_NAMES}."
    )


def _base_chain(arr: np.ndarray | None) -> list[np.ndarray]:
    """``arr`` then every ndarray along ``.base``.

    ``None`` is an empty chain. An array whose ``.base`` is ``None`` is
    that one array.
    """
    if arr is None:
        return []
    if arr.base is None:
        return [arr]
    chain: list[np.ndarray] = []
    seen: set[int] = set()
    current: Any = arr
    while isinstance(current, np.ndarray) and id(current) not in seen:
        seen.add(id(current))
        chain.append(current)
        current = current.base
    return chain


def _seal_ndarray(arr: np.ndarray) -> np.ndarray:
    """Mark ``arr`` and every ndarray along ``.base`` read-only. Do not copy."""
    if type(arr) is np.ndarray and arr.base is None:
        arr.setflags(write=False)
        return arr
    arr = np.asarray(arr)
    for current in _base_chain(arr):
        if current.flags.writeable:
            current.setflags(write=False)
    return arr


def _wire_desc(meta: "ArrayMeta") -> bytes:
    """The fifteen int32s of ``meta``'s wire desc, with the id slot zero.

    The shape is the buffer the engine reads, so a 1D array is one row.
    """
    shape = meta.buffer_shape
    ndim = len(shape)
    origin_row, origin_col = meta.origin
    canvas_x0, canvas_y0, canvas_width, canvas_height = meta.canvas
    frame_axis = 0 if meta.channel_axis == 0 or meta.ndim == 4 else -1
    return struct.pack(
        "15i",
        0,
        int(meta.dtype.num),
        ndim,
        int(shape[0]),
        int(shape[1]) if ndim > 1 else 0,
        int(shape[2]) if ndim > 2 else 0,
        int(shape[3]) if ndim > 3 else 0,
        frame_axis,
        int(origin_row),
        int(origin_col),
        int(canvas_x0),
        int(canvas_y0),
        int(canvas_width),
        int(canvas_height),
        1 if meta.oob_valid else 0,
    )


@dataclass(frozen=True)
class ArrayMeta:
    # One of ``SUPPORTED_DTYPES``. Any value ``supported_dtype`` accepts is
    # converted on construction.
    dtype: np.dtype
    # The NumPy shape: ``()``, ``(N,)``, ``(H, W)``, three axes, or a stack
    # of frames on axis 0 and three axes per frame, ``(N, H, W, C)``. A mono
    # array can be ``(H, W)`` or ``(H, W, 1)``. A zero-dimensional array
    # holds one sample, which the engine reads as one pixel of one channel.
    shape: Tuple[int, ...]
    # Buffer top-left in the shared canvas coordinate system, as (row, col).
    origin: Tuple[int, int] = (0, 0)
    # Rect in that same system: (x0, y0, width, height). The image this
    # array was cut from: ops that read pixel positions, such as a
    # vignette's optical center, measure them in it. A window keeps its
    # parent's canvas; a window with ``mode="crop_reset_canvas"`` starts a
    # new one at its own rect, at origin (0, 0). When this array is the
    # whole canvas, (x0, y0) is (origin col, origin row).
    canvas: Tuple[int, int, int, int] = (0, 0, 0, 0)
    # The axis of a 3- or 4-axis shape that holds the channels: 2 for
    # ``(H, W, C)``, 1 for ``(H, C, W)``, 0 for ``(C, H, W)``, and 3 for
    # ``(N, H, W, C)``. A 4-axis shape has its frames on axis 0, so its
    # channels are on axis 1, 2, or 3. The other two axes are the rows and
    # the columns, in that order. ``None`` means the last axis, and a
    # negative axis counts from the end. A shape with fewer axes has no
    # channel axis, so ``channel_axis`` is ``None``.
    channel_axis: Optional[int] = None
    # Whether a read past this array's rows and columns, such as the halo
    # of a demosaic, may take the canvas's pixels there. When false, it is
    # padded at this array's edge, as for an array of its own. A NumPy
    # slice is false; a ``window`` with the default ``mode="crop_oob_valid"``
    # keeps its parent's value. An array that is its whole canvas is true.
    oob_valid: bool = True
    # Fifteen int32s of the wire desc, with the id slot zero. Realize
    # copies these bytes and writes the id. Built here, where the fields
    # are already in hand.
    wire_desc: bytes = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", supported_dtype(self.dtype))
        shape = tuple(int(v) for v in self.shape)
        if len(shape) > 4:
            raise NotImplementedError(
                f"shape {shape} has {len(shape)} axes; an array has at most 4 "
                "(N, H, W, C)"
            )
        object.__setattr__(self, "shape", shape)
        if len(shape) >= 3:
            ndim = len(shape)
            axis = (
                ndim - 1
                if self.channel_axis is None
                else operator.index(self.channel_axis)
            )
            axis = normalize_axis_index(axis, ndim, "channel_axis")
            if ndim == 4 and axis == 0:
                raise ValueError(
                    f"shape {shape}: axis 0 of a 4-axis array holds its frames, "
                    "not its channels"
                )
            object.__setattr__(self, "channel_axis", axis)
        elif self.channel_axis is not None:
            raise ValueError(
                f"shape {shape} has no channel axis, got channel_axis={self.channel_axis}"
            )
        if any(size < 0 for size in shape):
            raise ValueError(f"negative dimensions are not allowed, got {shape}")
        # An omitted canvas is this array at the origin. A canvas the caller
        # passed stays as they passed it.
        if self.origin == (0, 0) and self.canvas == (0, 0, 0, 0):
            object.__setattr__(self, "canvas", (0, 0, self.width, self.height))
        object.__setattr__(self, "wire_desc", _wire_desc(self))

    @property
    def size(self) -> int:
        """The number of elements, as ``ndarray.size``."""
        return prod(self.shape)

    @property
    def spatial_axes(self) -> Tuple[int, int]:
        """The axes of ``shape`` that hold the rows and the columns.

        A 1D array's one axis is its columns, and it has one row.
        """
        if self.channel_axis is None:
            return (0, 1)
        first_axis = 1 if self.ndim == 4 else 0
        rows_axis, cols_axis = (
            axis for axis in range(first_axis, self.ndim) if axis != self.channel_axis
        )
        return (rows_axis, cols_axis)

    @property
    def frames(self) -> int:
        """Frames in a 4-axis stack, its axis 0. Any other array is one frame."""
        return self.shape[0] if self.ndim == 4 else 1

    @property
    def height(self) -> int:
        """Rows in the buffer. A 1D or zero-dimensional array is one row."""
        return 1 if self.ndim <= 1 else self.shape[self.spatial_axes[0]]

    @property
    def width(self) -> int:
        """Columns in the buffer. A 1D array's length is its width, and a
        zero-dimensional array is one column."""
        if self.ndim <= 1:
            return self.shape[0] if self.ndim else 1
        return self.shape[self.spatial_axes[1]]

    @property
    def channels(self) -> int:
        return 1 if self.channel_axis is None else self.shape[self.channel_axis]

    @property
    def is_1d(self) -> bool:
        return len(self.shape) == 1

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def readable(self) -> Tuple[int, int, int, int]:
        """The rect a read of this array may reach, as ``canvas`` is
        given: the canvas when ``oob_valid`` is true, and this array's own
        rows and columns when it is false."""
        if self.oob_valid:
            return self.canvas
        origin_row, origin_col = self.origin
        return (origin_col, origin_row, self.width, self.height)

    @property
    def buffer_shape(self) -> Tuple[int, ...]:
        """The shape of the buffer the engine reads and writes.

        It equals ``shape`` except for a 1D array, whose buffer is ``(1, N)``,
        and a zero-dimensional one, whose buffer is ``(1, 1)``.
        """
        if self.ndim <= 1:
            return (1, self.width)
        return self.shape

    def copy(self, **changes: Any) -> "ArrayMeta":
        return replace(self, **changes)

    def with_size(
        self,
        *,
        height: Optional[int] = None,
        width: Optional[int] = None,
        channels: Optional[int] = None,
        frames: Optional[int] = None,
        ndim: Optional[int] = None,
        **changes: Any,
    ) -> "ArrayMeta":
        """A copy with a new height, width, channel count, frame count, or
        rank.

        Each size that is not given keeps this array's value. ``ndim``
        defaults to this array's rank, except that more than one channel
        always needs a channel axis. A 3- or 4-axis result of this array's
        rank keeps its channel axis; otherwise the channels are last.
        ``frames`` is the size of axis 0 of a 4-axis result. A 1D result
        must be one row and one channel, and a zero-dimensional result one
        sample. ``changes`` sets other fields, as in ``copy``.
        """
        height = self.height if height is None else height
        width = self.width if width is None else width
        channels = self.channels if channels is None else channels
        frames = self.frames if frames is None else frames
        ndim = self.ndim if ndim is None else ndim
        if channels > 1 and ndim == 2:
            ndim = 3
        channel_axis = None
        if ndim == 0:
            if height != 1 or width != 1 or channels != 1:
                raise ValueError(
                    "a zero-dimensional array has one sample; got "
                    f"height={height}, width={width}, channels={channels}"
                )
            shape: Tuple[int, ...] = ()
        elif ndim == 1:
            if height != 1 or channels != 1:
                raise ValueError(
                    "a 1D array has one row and one channel; got "
                    f"height={height}, channels={channels}"
                )
            shape = (width,)
        elif ndim == 2:
            shape = (height, width)
        else:
            channel_axis = self.channel_axis if self.ndim == ndim else ndim - 1
            first_axis = ndim - 3
            sizes = [height, width]
            sizes.insert(channel_axis - first_axis, channels)
            shape = tuple([frames] * first_axis + sizes)
        return replace(self, shape=shape, channel_axis=channel_axis, **changes)


def meta_from_array(arr: np.ndarray, channel_axis: Optional[int] = -1) -> ArrayMeta:
    """Whole-canvas meta for ``arr``. ``channel_axis`` applies to 3 or 4 axes only."""
    return _meta_from_shape(
        arr.shape, supported_dtype(arr.dtype), channel_axis if arr.ndim >= 3 else None
    )


def spatial_reading(meta: ArrayMeta) -> Tuple[bool, Tuple[int, int, int]]:
    """Which axes of an array of ``meta`` are its rows, columns, and
    channels: whether its channels come first, and its (rows, columns,
    channels).

    An array has an origin and a canvas, so it has to say which of its
    axes are spatial. A 3-axis array whose channel axis is 0 is CHW:
    channels, then rows, then columns. Every other array is packed: rows,
    then columns, then channels if there is a channel axis, after the
    frames of a 4-axis stack.
    """
    return meta.channel_axis == 0, (meta.height, meta.width, meta.channels)


def _as_shape(shape: Any, size: Optional[int] = None) -> Tuple[int, ...]:
    """A ``shape`` argument as a tuple of ints. One int is a 1-tuple.

    With ``size``, one dimension may be ``-1``, as in ``np.reshape``: it
    becomes the size that gives the shape ``size`` samples. ``ArrayMeta``
    checks the rank and sizes, so every constructor rejects the same shapes
    with the same messages.
    """
    if isinstance(shape, (str, bytes, bool, np.bool_)):
        raise TypeError(f"shape must be an int or a sequence of ints, got {shape!r}")
    try:
        if isinstance(shape, (int, np.integer)):
            dims = (operator.index(shape),)
        else:
            dims = tuple(operator.index(dim) for dim in shape)
    except TypeError:
        raise TypeError(
            f"shape must be an int or a sequence of ints, got {shape!r}"
        ) from None
    if size is not None and -1 in dims:
        unknown = dims.index(-1)
        others = dims[:unknown] + dims[unknown + 1 :]
        known = int(np.prod(others))
        if -1 in others or known <= 0 or size % known:
            raise ValueError(f"cannot reshape array of size {size} into shape {shape}")
        dims = dims[:unknown] + (size // known,) + dims[unknown + 1 :]
    ArrayMeta(dtype=np.dtype(np.float32), shape=dims)
    return dims


def _meta_from_shape(
    shape: Tuple[int, ...], dtype: DTypeLike, channel_axis: Optional[int] = None
) -> ArrayMeta:
    """Build whole-canvas meta for ``()``, ``(N,)``, ``(H, W)``, 3 axes or 4.

    ``channel_axis`` is as in ``ArrayMeta``: ``None`` on 3 axes means 2.
    """
    return ArrayMeta(dtype=dtype, shape=tuple(shape), channel_axis=channel_axis)


def reshaped_meta(
    old: ArrayMeta, shape: Tuple[int, ...], channel_axis: Optional[int] = None
) -> ArrayMeta:
    """The meta of an array of ``old`` reshaped to ``shape`` with
    ``channel_axis`` (as in ``ArrayMeta``: ``None`` on 3 axes means 2).

    The sample count must not change. The origin stays. The canvas and
    ``oob_valid`` stay when the rows and the columns do (``(H, W)`` to
    ``(H, W, 1)``); otherwise the old canvas means nothing on the new
    shape, and the canvas is the new array at the old origin.
    """
    new = _meta_from_shape(shape, old.dtype, channel_axis)
    if int(np.prod(old.shape)) != int(np.prod(new.shape)):
        raise ValueError(
            f"cannot reshape {old.shape} to {new.shape}: the sample count differs"
        )
    row, col = old.origin
    if spatial_reading(new)[1][:2] != spatial_reading(old)[1][:2]:
        return new.copy(origin=old.origin, canvas=(col, row, new.width, new.height))
    return new.copy(origin=old.origin, canvas=old.canvas, oob_valid=old.oob_valid)
