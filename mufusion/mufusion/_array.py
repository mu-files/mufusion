# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 mu-files
"""Array handle: concrete ndarray buffer and/or lazy engine graph node."""

from __future__ import annotations

import operator
import struct
from dataclasses import dataclass, field, replace
from math import ceil as math_ceil
from math import isfinite, prod
from typing import Any, Callable, Optional, Sequence, Tuple

import numpy as np
from numpy.lib.array_utils import normalize_axis_index, normalize_axis_tuple
from numpy.typing import DTypeLike

from ._engines import ops as catalog
from ._engines.build import OpNode, emit, out_dtype
from ._engines.ops import CatalogOp, Op

# The dtypes an array can hold.
SUPPORTED_DTYPES = tuple(
    np.dtype(t) for t in (np.float32, np.float16, np.uint8, np.uint16, np.bool_)
)
_SUPPORTED_DTYPE_NAMES = ", ".join(dtype.name for dtype in SUPPORTED_DTYPES)


def supported_dtype(value: DTypeLike) -> np.dtype:
    """``value`` (a dtype, scalar type, or string such as ``"f4"``) as a
    native-byte-order ``np.dtype`` that an array can hold.

    An unsupported dtype raises ``ValueError`` with a message that says how
    to convert the input. No input is converted automatically.
    """
    # Identity, not ==: ``==`` converts a string or a type to a dtype
    # first, which is the slow path below.
    for supported_type in SUPPORTED_DTYPES:
        if value is supported_type:
            return supported_type
    dtype = None
    if value is not None:
        try:
            dtype = np.dtype(value)
        except TypeError:
            pass
    if dtype is None:
        raise ValueError(
            f"{value!r} is not a dtype. Supported dtypes: {_SUPPORTED_DTYPE_NAMES}."
        )
    for supported_type in SUPPORTED_DTYPES:
        if dtype == supported_type:
            return supported_type
    if dtype.kind == "f" and dtype.itemsize == 8:
        raise ValueError(
            "float64 is not supported; mufusion computes in float32. "
            "Convert with arr.astype(np.float32)."
        )
    if not dtype.isnative and dtype.newbyteorder("=") in SUPPORTED_DTYPES:
        raise ValueError(
            f"big-endian {dtype.str} is not supported. Convert to native byte order "
            'with arr.astype(arr.dtype.newbyteorder("=")).'
        )
    raise ValueError(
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


# An array argument: an ``Array``, or an ndarray that is ingested with ``Array(...)``.
type ArrayLike = Array | np.ndarray

# An operand of +, -, *, /: an array, a number, or a (nested) list of numbers.
# A float annotation also accepts int and bool. Complex numbers are rejected.
type ArithmeticOperand = (
    ArrayLike | float | np.integer | np.floating | np.bool_ | Sequence[Any]
)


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
    # The NumPy shape: ``(N,)``, ``(H, W)``, three axes, or a stack of
    # frames on axis 0 and three axes per frame, ``(N, H, W, C)``. A mono
    # array can be ``(H, W)`` or ``(H, W, 1)``.
    shape: Tuple[int, ...]
    # Buffer top-left in the shared canvas coordinate system, as (row, col).
    origin: Tuple[int, int] = (0, 0)
    # Rect in that same system: (x0, y0, width, height). The image this
    # array was cut from: ops that read pixel positions, such as a
    # vignette's optical center, measure them in it. A view keeps its
    # parent's canvas; a view with ``mode="crop_reset_canvas"`` starts a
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
    # slice is false; a ``view`` with the default ``mode="crop_oob_valid"``
    # keeps its parent's value. An array that is its whole canvas is true.
    oob_valid: bool = True
    # Fifteen int32s of the wire desc, with the id slot zero. Realize
    # copies these bytes and writes the id. Built here, where the fields
    # are already in hand.
    wire_desc: bytes = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", supported_dtype(self.dtype))
        shape = tuple(int(v) for v in self.shape)
        if not 1 <= len(shape) <= 4:
            raise ValueError("array must be (N,), (H,W), 3 axes, or 4 axes")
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
        if min(shape) < 0:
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
        """Rows in the buffer. A 1D array is one row."""
        return 1 if self.is_1d else self.shape[self.spatial_axes[0]]

    @property
    def width(self) -> int:
        """Columns in the buffer. A 1D array's length is its width."""
        return self.shape[0] if self.is_1d else self.shape[self.spatial_axes[1]]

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

        It equals ``shape`` except for a 1D array, whose buffer is ``(1, N)``.
        """
        return (1, self.shape[0]) if self.is_1d else self.shape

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
        must be one row and one channel. ``changes`` sets other fields, as
        in ``copy``.
        """
        height = self.height if height is None else height
        width = self.width if width is None else width
        channels = self.channels if channels is None else channels
        frames = self.frames if frames is None else frames
        ndim = self.ndim if ndim is None else ndim
        if channels > 1 and ndim == 2:
            ndim = 3
        channel_axis = None
        if ndim == 1:
            if height != 1 or channels != 1:
                raise ValueError(
                    "a 1D array has one row and one channel; got "
                    f"height={height}, channels={channels}"
                )
            shape: Tuple[int, ...] = (width,)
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


def _arithmetic_function(
    scalar_op: CatalogOp,
    array_op: CatalogOp,
    x1: ArithmeticOperand,
    x2: ArithmeticOperand,
    dtype: DTypeLike | None,
) -> "Array":
    """``array_op`` of ``x1`` and ``x2``, through ``Array._scalar_op``
    with the scalar op ``scalar_op``. ``x1`` is ingested when neither
    is an Array. A constant first is the scalar op's ``reverse`` when the
    op has one; the other ops are commutative."""
    if isinstance(x1, Array):
        return x1._scalar_op(scalar_op, array_op, x2, dtype=dtype)
    if isinstance(x2, Array):
        reverse = any(item["key"] == "reverse" for item in scalar_op.attr_specs)
        return x2._scalar_op(scalar_op, array_op, x1, reverse=reverse, dtype=dtype)
    return Array(np.asarray(x1))._scalar_op(scalar_op, array_op, x2, dtype=dtype)


def add(
    x1: ArithmeticOperand, x2: ArithmeticOperand, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``add``: ``x1 + x2``, broadcast. Integer results saturate,
    where NumPy's wrap. ``dtype`` is the result dtype, as in NumPy."""
    return _arithmetic_function(catalog.add_scalar, catalog.add, x1, x2, dtype)


def subtract(
    x1: ArithmeticOperand, x2: ArithmeticOperand, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``subtract``: ``x1 - x2``, broadcast. Integer results
    saturate, where NumPy's wrap. ``dtype`` is the result dtype, as in
    NumPy."""
    return _arithmetic_function(catalog.sub_scalar, catalog.subtract, x1, x2, dtype)


def multiply(
    x1: ArithmeticOperand, x2: ArithmeticOperand, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``multiply``: ``x1 * x2``, broadcast. Integer results
    saturate, where NumPy's wrap. ``dtype`` is the result dtype, as in
    NumPy."""
    return _arithmetic_function(catalog.mul_scalar, catalog.multiply, x1, x2, dtype)


def logical_and(x1: ArrayLike, x2: ArrayLike) -> "Array":
    """NumPy's ``logical_and``. Nonzero is true, including NaN and inf.
    ``+0`` and ``-0`` are false. The result is bool."""
    return _logical_binary(catalog.logical_and, x1, x2)


def logical_or(x1: ArrayLike, x2: ArrayLike) -> "Array":
    """NumPy's ``logical_or``. Nonzero is true, including NaN and inf.
    ``+0`` and ``-0`` are false. The result is bool."""
    return _logical_binary(catalog.logical_or, x1, x2)


def logical_xor(x1: ArrayLike, x2: ArrayLike) -> "Array":
    """NumPy's ``logical_xor``. Nonzero is true, including NaN and inf.
    ``+0`` and ``-0`` are false. The result is bool."""
    return _logical_binary(catalog.logical_xor, x1, x2)


def logical_not(x: ArrayLike) -> "Array":
    """NumPy's ``logical_not``. Nonzero is false, including NaN and inf.
    ``+0`` and ``-0`` are true. The result is bool."""
    return emit(catalog.logical_not, _logical_operand(x))


def bitwise_and(x1: ArrayLike | int, x2: ArrayLike | int) -> "Array":
    """NumPy's ``bitwise_and``. The result has the promoted integer dtype.
    A bool stays bool. A bool mixed with an integer is 0 or 1 in that
    integer dtype."""
    return _bitwise_binary(catalog.bitwise_and, np.bitwise_and, x1, x2)


def bitwise_or(x1: ArrayLike | int, x2: ArrayLike | int) -> "Array":
    """NumPy's ``bitwise_or``. The result has the promoted integer dtype.
    A bool stays bool. A bool mixed with an integer is 0 or 1 in that
    integer dtype."""
    return _bitwise_binary(catalog.bitwise_or, np.bitwise_or, x1, x2)


def bitwise_xor(x1: ArrayLike | int, x2: ArrayLike | int) -> "Array":
    """NumPy's ``bitwise_xor``. The result has the promoted integer dtype.
    A bool stays bool. A bool mixed with an integer is 0 or 1 in that
    integer dtype."""
    return _bitwise_binary(catalog.bitwise_xor, np.bitwise_xor, x1, x2)


def bitwise_not(x: ArrayLike) -> "Array":
    """NumPy's ``bitwise_not``. An integer complements every bit. A bool
    exchanges 0 and 1. ``invert`` and ``bitwise_invert`` are this function."""
    return _bitwise_unary(catalog.bitwise_not, np.bitwise_not, x)


invert = bitwise_not
bitwise_invert = bitwise_not


def left_shift(x1: ArrayLike | int, x2: ArrayLike | int) -> "Array":
    """NumPy's ``left_shift``. Bits that leave the dtype are discarded. A
    count at or past the width stores 0. ``bitwise_left_shift`` is this
    function."""
    return _bitwise_binary(catalog.left_shift, np.left_shift, x1, x2)


def right_shift(x1: ArrayLike | int, x2: ArrayLike | int) -> "Array":
    """NumPy's ``right_shift``. Bits that leave the dtype are discarded. A
    count at or past the width stores 0. ``bitwise_right_shift`` is this
    function."""
    return _bitwise_binary(catalog.right_shift, np.right_shift, x1, x2)


bitwise_left_shift = left_shift
bitwise_right_shift = right_shift


def bitwise_count(x: ArrayLike) -> "Array":
    """NumPy's ``bitwise_count``. The number of set bits in each sample,
    written as uint8."""
    return _bitwise_unary(catalog.bitwise_count, np.bitwise_count, x)


def square(x: ArrayLike) -> "Array":
    """NumPy's ``square``: ``x * x``. Integer results saturate, where
    NumPy's wrap."""
    return multiply(x, x)


def divide(
    x1: ArithmeticOperand, x2: ArithmeticOperand, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``divide``: ``x1 / x2``, broadcast. Integer inputs give
    float32. ``dtype`` is the result dtype, as in NumPy."""
    return _arithmetic_function(catalog.div_scalar, catalog.divide, x1, x2, dtype)


def floor_divide(
    x1: ArithmeticOperand, x2: ArithmeticOperand, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``floor_divide``: ``x1 // x2``, the quotient toward negative
    infinity, broadcast. The result has the inputs' dtype. An integer
    division by zero is 0. A Python float beside an integer array is
    float32, where NumPy gives float64. ``dtype`` is the result dtype, as
    in NumPy."""
    return _arithmetic_function(
        catalog.floor_div_scalar, catalog.floor_divide, x1, x2, dtype
    )


def sqrt(x: ArrayLike) -> "Array":
    """NumPy's ``sqrt``. A negative float is NaN. A bool or uint8 input
    gives float16, and a uint16 input gives float32."""
    return _float_unary(catalog.sqrt, x)


def cbrt(x: ArrayLike) -> "Array":
    """NumPy's ``cbrt``, the cube root. A negative sample keeps its sign,
    so ``cbrt(-8)`` is -2, and ``-0`` stays ``-0``. A bool or uint8 input
    gives float16, and a uint16 input gives float32."""
    return _float_unary(catalog.cbrt, x)


def sin(x: ArrayLike) -> "Array":
    """NumPy's ``sin``, with the angle in radians. A bool or uint8 input
    gives float16, and a uint16 input gives float32."""
    return _float_unary(catalog.sin, x)


def cos(x: ArrayLike) -> "Array":
    """NumPy's ``cos``, with the angle in radians. A bool or uint8 input
    gives float16, and a uint16 input gives float32."""
    return _float_unary(catalog.cos, x)


def tan(x: ArrayLike) -> "Array":
    """NumPy's ``tan``, with the angle in radians. A bool or uint8 input
    gives float16, and a uint16 input gives float32."""
    return _float_unary(catalog.tan, x)


def arcsin(x: ArrayLike) -> "Array":
    """NumPy's ``arcsin`` and ``asin``, in radians in ``[-pi/2, pi/2]``.
    A sample outside ``[-1, 1]`` is NaN. A bool or uint8 input gives
    float16, and a uint16 input gives float32."""
    return _float_unary(catalog.arcsin, x)


asin = arcsin


def arccos(x: ArrayLike) -> "Array":
    """NumPy's ``arccos`` and ``acos``, in radians in ``[0, pi]``. A
    sample outside ``[-1, 1]`` is NaN. A bool or uint8 input gives
    float16, and a uint16 input gives float32."""
    return _float_unary(catalog.arccos, x)


acos = arccos


def arctan(x: ArrayLike) -> "Array":
    """NumPy's ``arctan`` and ``atan``, in radians in ``[-pi/2, pi/2]``.
    A bool or uint8 input gives float16, and a uint16 input gives float32."""
    return _float_unary(catalog.arctan, x)


atan = arctan


def exp(x: ArrayLike) -> "Array":
    """NumPy's ``exp``. ``+inf`` gives inf, ``-inf`` gives 0, and a NaN
    stays NaN. A bool or uint8 input gives float16, and a uint16 input
    gives float32."""
    return _float_unary(catalog.exp, x)


def exp2(x: ArrayLike) -> "Array":
    """NumPy's ``exp2``. An integer sample is that power of two, until it
    overflows. A bool or uint8 input gives float16, and a uint16 input
    gives float32."""
    return _float_unary(catalog.exp2, x)


def expm1(x: ArrayLike) -> "Array":
    """NumPy's ``expm1``: ``exp(x) - 1``, accurate for a small ``x``.
    ``-inf`` gives -1. A bool or uint8 input gives float16, and a uint16
    input gives float32."""
    return _float_unary(catalog.expm1, x)


def log(x: ArrayLike) -> "Array":
    """NumPy's ``log``, the natural logarithm. A negative sample is NaN,
    and 0 gives ``-inf``. A bool or uint8 input gives float16, and a
    uint16 input gives float32."""
    return _float_unary(catalog.log, x)


def log2(x: ArrayLike) -> "Array":
    """NumPy's ``log2``. A positive power of two is that integer. A
    negative sample is NaN, and 0 gives ``-inf``. A bool or uint8 input
    gives float16, and a uint16 input gives float32."""
    return _float_unary(catalog.log2, x)


def log10(x: ArrayLike) -> "Array":
    """NumPy's ``log10``. A negative sample is NaN, and 0 gives ``-inf``.
    A bool or uint8 input gives float16, and a uint16 input gives
    float32."""
    return _float_unary(catalog.log10, x)


def log1p(x: ArrayLike) -> "Array":
    """NumPy's ``log1p``: ``log(1 + x)``, accurate for a small ``x``.
    ``-1`` gives ``-inf``, and a sample below ``-1`` is NaN. A bool or
    uint8 input gives float16, and a uint16 input gives float32."""
    return _float_unary(catalog.log1p, x)


def arctan2(x1: ArithmeticOperand, x2: ArithmeticOperand) -> "Array":
    """NumPy's ``arctan2`` and ``atan2``: the signed angle in radians, in
    ``[-pi, pi]``, from the positive x-axis to ``(x2, x1)``, broadcast. A
    bool or uint8 pair gives float16, and a uint16 pair gives float32. A
    Python ``float`` beside an integer gives float32, where NumPy gives
    float64.
    """
    dtype = _arctan2_dtype(x1, x2)
    d1 = None if type(x1) in (int, float, bool) else _operand_dtype(x1, None)
    d2 = None if type(x2) in (int, float, bool) else _operand_dtype(x2, None)
    stored = d1 if d1 is not None and d1 == d2 and d1.kind in ("u", "b") else dtype
    first, second = _broadcast_pair(
        "arctan2", _operand_array(x1, stored), _operand_array(x2, stored)
    )
    return emit(catalog.arctan2, first, second)


atan2 = arctan2


def ceil(x: ArrayLike) -> "Array":
    """NumPy's ``ceil``. Each sample rounds toward positive infinity. The
    result has ``x``'s dtype. A bool or integer array is returned unchanged."""
    return _copy_integral_unary(catalog.ceil, x)


def floor(x: ArrayLike) -> "Array":
    """NumPy's ``floor``. Each sample rounds toward negative infinity. The
    result has ``x``'s dtype. A bool or integer array is returned unchanged."""
    return _copy_integral_unary(catalog.floor, x)


def trunc(x: ArrayLike) -> "Array":
    """NumPy's ``trunc``. Each sample rounds toward zero. The result has
    ``x``'s dtype. A bool or integer array is returned unchanged, and
    ``trunc(-0)`` stays ``-0``."""
    return _copy_integral_unary(catalog.trunc, x)


def abs(x: ArrayLike) -> "Array":
    """NumPy's ``abs``. The result has ``x``'s dtype. A bool or integer
    array is returned unchanged. ``-0`` becomes ``+0``, and a NaN stays
    a NaN."""
    return _copy_integral_unary(catalog.abs, x)


absolute = abs


def negative(x: ArrayLike) -> "Array":
    """NumPy's ``negative``, the unary ``-``. The result has ``x``'s dtype.
    ``+0`` becomes ``-0`` and ``-0`` becomes ``+0``. A uint8 or uint16
    result saturates, so every sample is 0, where NumPy wraps. A bool
    raises ``TypeError``."""
    if not isinstance(x, Array):
        x = Array(np.asarray(x))
    if _is_bool(x.dtype):
        raise TypeError(
            "boolean negative, the `-` operator, is not supported, use "
            "the `~` operator or the logical_not function instead"
        )
    return emit(catalog.negative, x)


def minimum(
    x1: ArithmeticOperand, x2: ArithmeticOperand, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``minimum``, broadcast. The result has the inputs' dtype.
    A NaN on either side gives NaN, and the minimum of ``+0`` and ``-0``
    is ``-0``. NumPy does not specify which zero it returns, and its
    answer differs between dtypes and CPUs. A Python float beside an
    integer array is float32, where
    NumPy gives float64. A Python integer that does not fit an unsigned
    array raises ``OverflowError``. ``dtype`` is the result dtype, as in
    NumPy."""
    return _arithmetic_function(catalog.minimum_scalar, catalog.minimum, x1, x2, dtype)


def maximum(
    x1: ArithmeticOperand, x2: ArithmeticOperand, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``maximum``, broadcast. The result has the inputs' dtype.
    A NaN on either side gives NaN, and the maximum of ``+0`` and ``-0``
    is ``+0``. NumPy does not specify which zero it returns, and its
    answer differs between dtypes and CPUs. A Python float beside an
    integer array is float32, where
    NumPy gives float64. A Python integer that does not fit an unsigned
    array raises ``OverflowError``. ``dtype`` is the result dtype, as in
    NumPy."""
    return _arithmetic_function(catalog.maximum_scalar, catalog.maximum, x1, x2, dtype)


_MISSING = object()


def clip(
    x: ArrayLike,
    a_min: Any = _MISSING,
    a_max: Any = _MISSING,
    out: Any = None,
    *,
    min: Any = _MISSING,
    max: Any = _MISSING,
) -> "Array":
    """NumPy's ``clip``. Values below ``a_min`` become ``a_min``, and
    values above ``a_max`` become ``a_max``. ``None`` skips that edge.
    When ``a_min`` is greater than ``a_max``, the result is ``a_max``.

    A Python integer at or outside an unsigned dtype's range is no bound
    on that edge, as NumPy does. A Python float beside an integer array
    is float32, where NumPy gives float64. ``out`` is not supported;
    ``realize(out=)`` writes the result. A lower bound of ``+0`` turns
    ``-0`` into ``+0``, where NumPy's clip may keep ``-0``, because the
    result is ``maximum`` then ``minimum``.
    """
    if out is not None:
        raise NotImplementedError(
            "clip out= is not supported; realize(out=) writes the result"
        )
    if a_min is _MISSING and a_max is _MISSING:
        a_min = None if min is _MISSING else min
        a_max = None if max is _MISSING else max
    elif a_min is _MISSING:
        raise TypeError("clip() missing 1 required positional argument: 'a_min'")
    elif a_max is _MISSING:
        raise TypeError("clip() missing 1 required positional argument: 'a_max'")
    elif min is not _MISSING or max is not _MISSING:
        raise ValueError(
            "Passing `min` or `max` keyword argument when "
            "`a_min` and `a_max` are provided is forbidden."
        )
    if not isinstance(x, Array):
        x = Array(np.asarray(x))
    if _is_integer(x.dtype):
        info = np.iinfo(x.dtype)
        if type(a_min) is int and a_min <= int(info.min):
            a_min = None
        if type(a_max) is int and a_max >= int(info.max):
            a_max = None
    if a_min is None and a_max is None:
        return x
    if a_min is not None:
        x = maximum(x, a_min)
    if a_max is not None:
        x = minimum(x, a_max)
    return x


def rint(x: ArrayLike) -> "Array":
    """NumPy's ``rint``. Each sample rounds to the nearest integer, and a
    half rounds to the even integer. A float keeps its dtype. A bool or
    uint8 input gives float16, and a uint16 input gives float32."""
    return _float_unary(catalog.rint, x)


def round(x: ArrayLike, decimals: int = 0) -> "Array":
    """NumPy's ``round``. ``decimals`` is how many digits to keep after
    the decimal point, or to the left of it when negative. A half rounds
    to the even integer. The result has ``x``'s dtype, except a bool input
    at ``decimals=0``, which gives float16. An integer array with a
    non-negative ``decimals`` is returned unchanged."""
    decimals = operator.index(decimals)
    if not isinstance(x, Array):
        x = Array(np.asarray(x))
    if _is_bool(x.dtype):
        if decimals == 0:
            return rint(x)
        np.round(np.empty(0, np.bool_), decimals=decimals)
    if x.dtype.kind != "f" and decimals >= 0:
        return x
    if decimals == 0:
        return rint(x)
    return emit(catalog.round, x, decimals=decimals)


def hypot(
    x1: ArithmeticOperand, x2: ArithmeticOperand, *, dtype: DTypeLike | None = None
) -> "Array":
    """NumPy's ``hypot``: ``sqrt(x1**2 + x2**2)`` without overflow, broadcast.
    The result is the narrowest float that holds both inputs, as in NumPy:
    float16 for uint8 and float32 for uint16. ``dtype`` is the result
    dtype, as in NumPy, with a constant cast to it as NumPy casts it."""
    requested = None
    if dtype is not None:
        requested = _requested_dtype(catalog.hypot, x1, x2, dtype)
    if not isinstance(x1, Array):
        x1 = _logical_operand(np.asarray(x1, dtype=requested))
    if not isinstance(x2, Array):
        x2 = _logical_operand(np.asarray(x2, dtype=requested))
    return _elementwise(catalog.hypot, x1, x2, requested)


def power(
    base: ArithmeticOperand, exponent: ArithmeticOperand, *, fast: bool = False
) -> "Array":
    """NumPy's ``power`` and ``pow``: ``base ** exponent``, broadcast.

    ``fast`` defaults to false, the real power. ``fast=True`` is faster
    and less accurate. A float power then computes
    ``exp2(exponent * log2(base))`` in float32, and a negative base is
    NaN, including when the exponent is an integer.

    An integer power ignores ``fast`` and wraps in the dtype. A Python
    ``float`` beside an integer gives float32, where NumPy gives float64,
    the same difference as ``uint8 * 2.0``.
    """
    dtype = _binary_result_dtype(np.power, base, exponent)
    if dtype == np.float64 and float in (type(base), type(exponent)):
        dtype = np.dtype(np.float32)
    if dtype not in _POWER_DTYPES:
        raise NotImplementedError(
            f"power result dtype {dtype.name} is not supported; "
            "mufusion stores uint8, uint16, float16, and float32"
        )
    first, second = _broadcast_pair(
        "power", _operand_array(base, dtype), _operand_array(exponent, dtype)
    )
    return emit(catalog.power, first, second, fast=bool(fast))


pow = power

_POWER_DTYPES = (
    np.dtype(np.uint8),
    np.dtype(np.uint16),
    np.dtype(np.float16),
    np.dtype(np.float32),
)


# The most input channels, and the most output channels, of a matmul.
_MATMUL_MAX_CHANNELS = 32

# NumPy's signature for matmul, quoted in its error messages.
_MATMUL_SIGNATURE = "(n?,k),(k,m?)->(n?,m?)"


def matmul(
    x1: ArrayLike | Sequence[Any], x2: ArrayLike | Sequence[Any], *, fast: bool = False
) -> "Array":
    """NumPy's ``matmul``: ``x1 @ x2``, for a per-pixel channel transform.

    One operand is an array whose last axis is its channels, and the other
    is a constant matrix of at most 32 by 32: ``rgb @ M.T`` applies ``M``
    to every pixel, ``rgba @ B`` with a ``(4, 3)`` ``B`` gives RGB, and
    ``rgb @ [0.299, 0.587, 0.114]`` gives an ``(H, W)`` luma image.
    ``B @ v`` works for a 1D ``v``. Other uses raise
    ``NotImplementedError``; ``np.matmul(x.realize(), B)`` runs them.

    The result has NumPy's dtype for the array and the matrix, with
    float32 where NumPy's is float64, as for a list of Python floats. A
    result mu does not store, such as int64 from a list of Python ints,
    raises ``NotImplementedError``. The sum is computed in float32. An
    integer result rounds to nearest, half away from zero, and
    saturates, where NumPy wraps. A bool array raises
    ``NotImplementedError``.

    ``fast=True`` is a mu extension: the result keeps the array's dtype,
    and the multiply may run at that depth, faster and less precise than
    in float32.
    """
    if _matmul_array_is_second(x1, x2):
        return _matmul_matrix_first(_matmul_constant(x1, 0), x2, fast)
    array = x1 if isinstance(x1, Array) else Array(np.asarray(x1))
    return _matmul_array_first(array, _matmul_constant(x2, 1), fast)


def _is_lazy(operand: Any) -> bool:
    return isinstance(operand, Array) and operand._node is not None


def _matmul_array_is_second(x1: Any, x2: Any) -> bool:
    """Whether ``x2`` is the array and ``x1`` the matrix in ``x1 @ x2``.
    A computed ``x2`` is the array unless ``x1`` is computed too. A concrete
    ``x2`` is the array when ``x1`` is not an ``mu.Array`` and has at most
    2 axes, so ``M @ mu.Array(v)`` and ``rgb @ mu.Array(M)`` both work."""
    if not isinstance(x2, Array):
        return False
    if _is_lazy(x2):
        return not _is_lazy(x1)
    return not isinstance(x1, Array) and np.ndim(x1) <= 2


def _matmul_constant(operand: Any, index: int) -> np.ndarray:
    """``operand`` as the constant matrix of a matmul, where ``index`` is
    its position in ``x1 @ x2``."""
    if _is_lazy(operand):
        raise NotImplementedError(
            "matmul with a computed mu.Array as the matrix is not supported yet; "
            "realize() the matrix first"
        )
    matrix = np.asarray(operand)
    if matrix.dtype.kind not in "biuf":
        raise TypeError(f"matmul: expected an array of numbers, got {operand!r}")
    if matrix.ndim == 0:
        raise ValueError(
            f"matmul: Input operand {index} does not have enough dimensions "
            f"(has 0, gufunc core with signature {_MATMUL_SIGNATURE} requires 1)"
        )
    if matrix.ndim > 2:
        raise NotImplementedError(
            f"matmul with a matrix of shape {matrix.shape} is not supported; "
            "use np.matmul(x.realize(), matrix)"
        )
    return matrix


def _matmul_array_first(array: "Array", matrix: np.ndarray, fast: bool) -> "Array":
    """``array @ matrix``: each pixel's channels times ``matrix``. With
    ``fast`` the result has ``array``'s dtype."""
    meta = array.meta
    input_channels = array.shape[-1]
    if matrix.shape[0] != input_channels:
        raise ValueError(
            "matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc "
            f"signature {_MATMUL_SIGNATURE} (size {matrix.shape[0]} is different from "
            f"{input_channels})"
        )
    if meta.ndim == 1 and matrix.ndim == 1:
        raise NotImplementedError(
            "matmul of two 1D arrays is one number, which mu.Array does not hold; "
            "use np.dot(x.realize(), matrix)"
        )
    columns = matrix.shape[1] if matrix.ndim == 2 else 1
    dtype = _matmul_result_dtype(array.dtype, matrix.dtype)
    if fast:
        dtype = array.dtype
    out_shape = array.shape[:-1] + ((columns,) if matrix.ndim == 2 else ())
    # A stack whose channels are summed away is (N, H, W): mono frames.
    out_channel_axis = 0 if len(out_shape) == 3 and meta.ndim == 4 else None
    if matrix.size == 0 or meta.size == 0:
        # A sum over no channels is 0, as in NumPy.
        return _emit_fill(_meta_from_shape(out_shape, dtype, out_channel_axis), 0)
    if meta.ndim >= 3 and meta.channel_axis != meta.ndim - 1:
        raise NotImplementedError(
            f"matmul of shape {array.shape} with channel_axis {meta.channel_axis} is not "
            "supported: NumPy sums over the last axis, which is not the channel axis. "
            "Move the channels last with mu.moveaxis, or use np.matmul(x.realize(), matrix)"
        )
    if max(input_channels, columns) > _MATMUL_MAX_CHANNELS:
        raise NotImplementedError(
            f"matmul with a matrix of shape {matrix.shape} is not supported: at most "
            f"{_MATMUL_MAX_CHANNELS} input and output channels. "
            "Use np.matmul(x.realize(), matrix)"
        )
    if meta.ndim >= 3:
        pixels_shape = array.shape
    else:
        # The kernels run a row at a time, so a list of pixels is one row.
        pixels_shape = (1, meta.size // input_channels, input_channels)
    pixels = _reshape_layout(array, pixels_shape)
    attrs: dict[str, Any] = {}
    if dtype != array.dtype:
        attrs["dtype"] = dtype.name
    if fast:
        attrs["fast"] = True
    out = emit(
        catalog.matmul,
        pixels,
        matrix=[float(value) for value in matrix.reshape(-1)],
        columns=columns,
        **attrs,
    )
    return _reshape_layout(out, out_shape, out_channel_axis)


def _matmul_result_dtype(array_dtype: np.dtype, matrix_dtype: np.dtype) -> np.dtype:
    """The dtype mu stores for an array of ``array_dtype`` times a matrix
    of ``matrix_dtype``: NumPy's, with float32 for float64."""
    if _is_bool(array_dtype):
        raise NotImplementedError(
            "matmul of a bool array is not supported; "
            "convert it with x.astype(np.uint8) or x.astype(np.float32)"
        )
    dtype = np.result_type(array_dtype, matrix_dtype)
    if dtype == np.float64:
        return np.dtype(np.float32)
    try:
        return supported_dtype(dtype)
    except ValueError:
        raise NotImplementedError(
            f"matmul of a {array_dtype.name} array and a {matrix_dtype.name} matrix is "
            f"{dtype.name} in NumPy, which mufusion does not store; give the matrix "
            f"the array's dtype, such as np.asarray(matrix, dtype=np.{array_dtype.name}), "
            "or a float32 dtype"
        ) from None


def _matmul_matrix_first(matrix: np.ndarray, array: "Array", fast: bool) -> "Array":
    """``matrix @ array``. NumPy sums over ``array``'s second-to-last axis,
    which is a spatial axis unless ``array`` is 1D, so only a 1D ``array``
    is supported: ``matrix @ v`` is ``v @ matrix.T``."""
    if array.meta.ndim != 1:
        raise NotImplementedError(
            f"matmul of a matrix and an array of shape {array.shape} is not supported: "
            "NumPy sums over the array's second-to-last axis, which is not its channels. "
            "Use array @ matrix.T, or np.matmul(matrix, x.realize())"
        )
    if matrix.ndim == 1:
        raise NotImplementedError(
            "matmul of two 1D arrays is one number, which mu.Array does not hold; "
            "use np.dot(matrix, x.realize())"
        )
    if matrix.shape[1] != array.shape[0]:
        raise ValueError(
            "matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc "
            f"signature {_MATMUL_SIGNATURE} (size {array.shape[0]} is different from "
            f"{matrix.shape[1]})"
        )
    return _matmul_array_first(array, matrix.T, fast)


def _color_model_name(value: Any, key: str) -> str:
    """``value`` as the ``key`` model name, or the catalog's rejection."""
    specs = catalog.convert_colormodel.attr_specs
    allowed = next(spec["values"] for spec in specs if spec["key"] == key)
    if not isinstance(value, str):
        raise TypeError(f"attr {key!r} must be a str")
    if value not in allowed:
        raise ValueError(f"attr {key!r} must be one of {list(allowed)}, got {value!r}")
    return value


def convert_colormodel(
    src: ArrayLike,
    src_model: str,
    dst_model: str,
    dtype: DTypeLike | None = None,
    fast: bool = True,
) -> "Array":
    """Convert ``src`` from the color model ``src_model`` to ``dst_model``.

    ``mu.convert_colormodel(x, "RGB", "YCrCb")``. The names are ``RGB``,
    ``GRAY``, ``YUV``, ``YCrCb``, ``HSV``, and ``HLS``. ``RGB`` is sRGB,
    its curve already in the values, and every matrix is built from the
    BT.709 weights ``Kr = 0.2126``, ``Kb = 0.0722``,
    ``Kg = 1 - Kr - Kb = 0.7152``, applied to the values as stored.
    OpenCV's ``cvtColor`` uses the BT.601 weights ``0.299, 0.587,
    0.114`` instead, with the same offsets, ranges and rounding.

    RGB to gray drops the channel axis::

        Y = 0.2126 R + 0.7152 G + 0.0722 B

    An ``(H, W, 3)`` or ``(3, H, W)`` image becomes ``(H, W)``, and a
    stack ``(N, H, W, 3)`` becomes ``(N, H, W)``. Gray to RGB writes
    that channel into R, G, and B, so an ``(H, W)`` image becomes
    ``(H, W, 3)``. It is not an inverse of the weights. ``(H, W, 1)``
    and ``(1, H, W)`` are the same gray input.

    YUV is full-range analog YUV, channels Y, U, V, and YCrCb is
    full-range YCbCr, channels Y, Cr, Cb::

        U  = 0.436 (B - Y) / (1 - Kb) + delta
        V  = 0.615 (R - Y) / (1 - Kr) + delta
        Cr = (R - Y) / (2 (1 - Kr)) + delta
        Cb = (B - Y) / (2 (1 - Kb)) + delta

    ``delta`` is 128 for ``uint8``, 32768 for ``uint16`` and 0.5 for a
    float, as OpenCV centers the chroma. The inverse subtracts ``delta``
    and applies the inverse matrix. A float result is not clamped: red's
    V is 1.115. Between two of GRAY, YUV and YCrCb, the result is the
    inverse into RGB and then the forward conversion, as one matrix.
    HSV and HLS are named and not computed yet.

    The result has ``src``'s dtype, or ``dtype``. A ``dtype`` other than
    ``src``'s converts the value range as ``convert_type`` does, so
    ``mu.convert_colormodel(x, "RGB", "YCrCb", dtype=np.float32)`` of a
    ``uint8`` image is the formulas on ``x / 255``. The sum is computed
    in float32. An integer result rounds to nearest, half away from
    zero, and saturates. A float16 result is that float32 value rounded
    to float16.

    ``fast``, the default, lets the engine multiply a ``uint8``,
    ``uint16`` or ``float16`` image at its own depth when the result
    keeps ``src``'s dtype, which is faster and less precise. On the
    core engine a ``uint8`` result is within one code of the exact
    value rounded, a ``uint16`` result within 13 codes, and a
    ``float16`` result within 0.002. ``fast=False`` computes in float32
    and rounds once. A ``float32`` image, or a ``dtype`` other than
    ``src``'s, computes in float32 either way.

    ``uint8``, ``uint16``, ``float16``, and ``float32`` run. A bool
    raises ``NotImplementedError``. The same name on both sides returns
    ``src.convert_type(dtype)``, which is ``src``, with no node, when
    the dtype is the same.
    """
    src_name = _color_model_name(src_model, "src_model")
    dst_name = _color_model_name(dst_model, "dst_model")
    array = src if isinstance(src, Array) else Array(np.asarray(src))
    out_dtype = array.dtype if dtype is None else supported_dtype(dtype)
    if _is_bool(array.dtype) or _is_bool(out_dtype):
        raise NotImplementedError(
            "convert_colormodel of a bool array is not supported; "
            "the dtypes are uint8, uint16, float16, and float32"
        )
    if src_name == dst_name:
        return array.convert_type(out_dtype)
    # The engine reads axis 0 of a 3-axis array as frames, so a
    # channels-first image converted to gray is moved to channels last
    # before the node.
    if (
        dst_name == "GRAY"
        and array.meta.ndim == 3
        and array.meta.channel_axis == 0
        and array.meta.channels == 3
    ):
        array = moveaxis(array, 0, -1)
    attrs: dict[str, Any] = {"fast": bool(fast)}
    if out_dtype != array.dtype:
        attrs["dtype"] = out_dtype.name
    return emit(
        catalog.convert_colormodel,
        array,
        src_model=src_name,
        dst_model=dst_name,
        **attrs,
    )


def _engine_readable(meta: ArrayMeta) -> bool:
    """True when the engine reads an array of ``meta`` from its shape.

    The same rule as the node builder. A rank below 3 has no channel
    axis. A 3-axis array is channels-last or channels-first. A 4-axis stack
    is ``(N, H, W, C)``.
    """
    ndim = len(meta.shape)
    if ndim < 3:
        return True
    axis = meta.channel_axis
    if ndim == 3:
        return axis != 1
    return axis == 3


def _same_shape_binary(
    spec: CatalogOp, left: "Array", right: "Array"
) -> Optional["Array"]:
    """``spec`` when ``left`` and ``right`` share a shape, a dtype, and a
    layout the engine reads, and the op writes ``left``'s meta.

    ``None`` otherwise, so the caller keeps the general path: a broadcast,
    a dtype promotion, a bool, an empty array, or a layout the engine does
    not read.
    """
    if not spec.writes_input_meta():
        return None
    meta = left._meta
    other = right._meta
    if (
        meta.shape != other.shape
        or meta.dtype is not other.dtype
        or meta.dtype.kind == "b"
        or (meta.channel_axis == 0) != (other.channel_axis == 0)
        or 0 in meta.shape
        or not _engine_readable(meta)
        or not _engine_readable(other)
    ):
        return None
    return Array(
        _meta=meta,
        _node=OpNode(spec.meta.op, (left, right), None, meta),
    )


def _scalar_values(
    meta: ArrayMeta, const: np.ndarray
) -> Optional[Tuple[list[float], bool]]:
    """``const`` as the ``value`` attr of a scalar op on an array of
    ``meta``, and whether it holds one value per frame: one value, one per
    channel, or one per frame of a 4-axis stack. ``None`` when ``const``
    would change the array's shape or varies along any other axes, so it
    needs the op between two arrays.
    """
    shape = meta.shape
    try:
        if np.broadcast_shapes(const.shape, shape) != shape:
            return None
    except ValueError:
        return None
    padded_shape = (1,) * (len(shape) - const.ndim) + const.shape
    varying = [axis for axis, size in enumerate(padded_shape) if size > 1]
    values = [float(v) for v in const.reshape(-1)]
    if not varying or varying == [meta.channel_axis]:
        return values, False
    if meta.ndim == 4 and varying == [0]:
        return values, True
    return None


def _is_integer(dtype: np.dtype) -> bool:
    return dtype.kind == "u"


def _is_bool(dtype: np.dtype) -> bool:
    return dtype.kind == "b"


def _operand_is_bool(other: Any) -> bool:
    if isinstance(other, Array):
        return _is_bool(other.dtype)
    return np.asarray(other).dtype.kind == "b"


def _logical_operand(value: Any) -> "Array":
    """``value`` as an Array. A scalar gains one axis, since an Array has
    at least one."""
    if isinstance(value, Array):
        return value
    samples = np.asarray(value)
    if samples.ndim == 0:
        samples = samples.reshape(1)
    return Array(samples)


def _operand_dtype(value: Any, other: np.dtype | None) -> np.dtype:
    """The dtype NumPy gives ``value`` beside an array of ``other``.

    A Python int beside an unsigned array takes its dtype, and raises
    ``OverflowError`` when it does not fit. A Python int or float beside
    a float array takes its dtype. Otherwise a Python int is int64 and a
    float is float64.
    """
    if isinstance(value, Array):
        return value.dtype
    if type(value) is int:
        if other is not None and other.kind == "u":
            return np.array(value, dtype=other).dtype
        if other is not None and other.kind == "f":
            return other
        return np.dtype(np.int64)
    if type(value) is float and other is not None and other.kind == "f":
        return other
    return np.asarray(value).dtype


def _binary_result_dtype(ufunc: Any, x1: Any, x2: Any) -> np.dtype:
    """The dtype ``ufunc`` gives ``x1`` and ``x2``. A Python scalar takes
    its dtype from the other operand, so it is typed after that one. An
    operand NumPy rejects raises NumPy's own ``TypeError``."""
    scalar = (int, float)
    first = None if type(x1) in scalar else _operand_dtype(x1, None)
    second = None if type(x2) in scalar else _operand_dtype(x2, None)
    if first is None:
        first = _operand_dtype(x1, second)
    if second is None:
        second = _operand_dtype(x2, first)
    with np.errstate(all="ignore"):
        return ufunc(np.empty(0, first), np.empty(0, second)).dtype


def _operand_array(value: Any, dtype: np.dtype) -> "Array":
    """``value`` as an Array of ``dtype``. A Python scalar is cast to
    ``dtype`` first and gains one axis."""
    if type(value) in (int, float):
        value = np.array(value, dtype=dtype)
    return _logical_operand(value).astype(dtype)


def _float_unary(spec: CatalogOp, x: ArrayLike) -> "Array":
    if not isinstance(x, Array):
        x = Array(np.asarray(x))
    return emit(spec, x)


def _copy_integral_unary(spec: CatalogOp, x: ArrayLike) -> "Array":
    """``spec`` of ``x``. A bool or integer array is returned unchanged."""
    if not isinstance(x, Array):
        x = Array(np.asarray(x))
    if x.dtype.kind != "f":
        return x
    return emit(spec, x)


def _arctan2_dtype(x1: Any, x2: Any) -> np.dtype:
    """The float dtype ``arctan2(x1, x2)`` stores. A Python ``float``
    beside an integer is float32, where NumPy gives float64."""

    def _probe(value: Any) -> Any:
        if isinstance(value, Array):
            return np.empty(0, value.dtype)
        if type(value) in (int, float, bool):
            return value
        return np.empty(0, np.asarray(value).dtype)

    if type(x1) is int and type(x2) is int:
        dtype = np.dtype(np.float64)
    else:
        with np.errstate(all="ignore"):
            dtype = np.asarray(np.arctan2(_probe(x1), _probe(x2))).dtype
    if dtype == np.float64 and float in (type(x1), type(x2)):
        dtype = np.dtype(np.float32)
    if dtype not in (np.dtype(np.float16), np.dtype(np.float32)):
        raise NotImplementedError(
            f"arctan2 result dtype {dtype.name} is not supported; "
            "mufusion stores float16 and float32"
        )
    return dtype


def _bitwise_binary(spec: CatalogOp, ufunc: Any, x1: Any, x2: Any) -> "Array":
    """``spec`` of ``x1`` and ``x2`` when the result is bool, uint8, or uint16.

    A shift stores uint8 or uint16. A result NumPy types as a signed
    integer or a float is ``NotImplementedError``. A float operand raises
    ``TypeError``, NumPy's own. The result dtype is known before either
    operand is stored, so an int64 operand is refused rather than ingested.
    """
    result = _binary_result_dtype(ufunc, x1, x2)
    shift = ufunc in (np.left_shift, np.right_shift)
    if shift:
        stored = result in (np.dtype(np.uint8), np.dtype(np.uint16))
        limit = "a shift stores uint8 or uint16"
    else:
        stored = result in (
            np.dtype(np.bool_),
            np.dtype(np.uint8),
            np.dtype(np.uint16),
        )
        limit = "mufusion stores bool, uint8, and uint16"
    if not stored:
        raise NotImplementedError(
            f"{spec.meta.name} result dtype {result.name} is not supported; {limit}"
        )
    first, second = _broadcast_pair(
        spec.meta.name, _operand_array(x1, result), _operand_array(x2, result)
    )
    return emit(spec, first, second)


def _bitwise_unary(spec: CatalogOp, ufunc: Any, x: Any) -> "Array":
    """``spec`` of ``x`` when ``x`` is bool, uint8, or uint16.

    A float raises ``TypeError``, NumPy's own. ``bitwise_count`` writes uint8.
    """
    dtype = _operand_dtype(x, None)
    ufunc(np.empty(0, dtype))
    if dtype not in (
        np.dtype(np.bool_),
        np.dtype(np.uint8),
        np.dtype(np.uint16),
    ):
        raise NotImplementedError(
            f"{spec.meta.name} of {dtype.name} is not supported; "
            "mufusion stores bool, uint8, and uint16"
        )
    return emit(spec, _logical_operand(x))


def _logical_binary(spec: CatalogOp, x1: Any, x2: Any) -> "Array":
    """``spec`` of ``x1`` and ``x2``. The result is bool.

    An Array is read at its own dtype, where a nonzero test gives NumPy's
    answer. A constant is made bool by NumPy.
    """
    first, second = (
        x if isinstance(x, Array) else _logical_operand(np.logical_or(x, False))
        for x in (x1, x2)
    )
    first, second = _broadcast_pair(spec.meta.name, first, second)
    return emit(spec, first, second)


def _broadcast_pair(
    name: str, first: "Array", second: "Array"
) -> tuple["Array", "Array"]:
    """``first`` and ``second`` at NumPy's broadcast shape.

    A missing leading axis becomes size 1. Both must be CHW, or both packed.
    """
    if first.shape != second.shape:
        shape = np.broadcast_shapes(first.shape, second.shape)
        channel_axis = None
        if len(shape) == 3:
            channel_axis = next(
                operand.meta.channel_axis
                for operand in (first, second)
                if operand.meta.ndim == 3
            )
        operands = []
        for operand in (first, second):
            padded = (1,) * (len(shape) - operand.meta.ndim) + operand.shape
            operands.append(_reshape_layout(operand, padded, channel_axis))
        first, second = operands
    if (first.meta.channel_axis == 0) != (second.meta.channel_axis == 0):
        raise NotImplementedError(
            f"{name} of shape {first.shape} with channel_axis {first.meta.channel_axis} "
            f"and shape {second.shape} with channel_axis {second.meta.channel_axis} "
            "is not supported yet; give both arrays the same channel_axis"
        )
    return first, second


def _requested_dtype(spec: CatalogOp, x1: Any, x2: Any, dtype: DTypeLike) -> np.dtype:
    """The dtype NumPy's function of ``spec``'s name writes for ``x1`` and
    ``x2`` with ``dtype=dtype``, with float32 for float64.

    NumPy's ufunc runs on zero-dimensional stand-ins, so NumPy raises its
    own errors, such as for an operand it may not cast to ``dtype``. A
    result mu does not store, or an Array whose values the result does
    not all hold, is ``NotImplementedError``: the engine casts an array
    only to a dtype that holds it.
    """
    name = spec.meta.name
    stand_ins = []
    for x in (x1, x2):
        if isinstance(x, Array):
            stand_ins.append(np.zeros((), x.dtype))
        else:
            const = np.asarray(x)
            stand_ins.append(np.zeros((), const.dtype) if const.ndim else x)
    with np.errstate(all="ignore"):
        result = getattr(np, name)(*stand_ins, dtype=dtype).dtype
    if result == np.float64:
        result = np.dtype(np.float32)
    try:
        result = supported_dtype(result)
    except ValueError:
        raise NotImplementedError(
            f"{name} with dtype={result.name} is not supported; mufusion stores "
            "uint8, uint16, float16 and float32"
        ) from None
    for x in (x1, x2):
        if not isinstance(x, Array):
            continue
        if not np.can_cast(x.dtype, result, "safe"):
            raise NotImplementedError(
                f"{name} of a {x.dtype.name} array with dtype={result.name} is "
                f"not supported, since {result.name} does not hold every "
                f"{x.dtype.name} value; cast the array first with astype"
            )
    return result


def _elementwise(
    spec: CatalogOp, first: "Array", second: "Array", dtype: Optional[np.dtype] = None
) -> "Array":
    """The op ``spec`` between two arrays, with NumPy's broadcasting and
    dtype promotion. Integer or bool division gives float32. ``dtype``,
    from ``_requested_dtype``, is the result dtype in place of the
    promoted one.

    Without ``dtype``, two bools give what NumPy gives: its own
    ``TypeError`` for ``subtract``, the logical op where NumPy writes
    bool, and ``NotImplementedError`` for a result mu does not store,
    such as ``floor_divide``'s int8.
    """
    name = spec.meta.name
    first, second = _broadcast_pair(name, first, second)
    if dtype is not None:
        attrs = {}
        if dtype != out_dtype(spec, first, None, second):
            attrs["dtype"] = dtype.name
        return emit(spec, first, second, **attrs)
    if _is_bool(first.dtype) and _is_bool(second.dtype):
        stand_in = np.zeros((), np.bool_)
        with np.errstate(all="ignore"):
            result = getattr(np, name)(stand_in, stand_in).dtype
        if _is_bool(result):
            logical = {
                Op.add: catalog.logical_or,
                Op.maximum: catalog.logical_or,
                Op.multiply: catalog.logical_and,
                Op.minimum: catalog.logical_and,
            }
            return emit(logical[spec.meta.op], first, second)
        if result.kind != "f":
            raise NotImplementedError(
                f"{name} of two bools is {result.name} in NumPy, which mufusion "
                "does not store"
            )
    return emit(spec, first, second)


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
    ``Array.view`` catches it and returns an empty array."""


def _as_axis_int(value: Any, name: str) -> int:
    """Require a real integer for a view keyword (bool is not an int)."""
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
    axis is listed for the caller to squeeze after the view. Returns the
    array to view, the new key, and the axes to squeeze.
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
    be negative so a later view can reach back into the parent canvas.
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
        raise TypeError("view requires a slice region or left, top, width, and height")
    left_i = _as_axis_int(left, "left")
    top_i = _as_axis_int(top, "top")
    width_i = _as_axis_int(width, "width")
    height_i = _as_axis_int(height, "height")
    if width_i < 1 or height_i < 1:
        raise ValueError(
            f"view: invalid box top={top_i} left={left_i} "
            f"width={width_i} height={height_i}"
        )
    return _Window(left=left_i, top=top_i, width=width_i, height=height_i)


def _without_dropped_axes(array: "Array", window: _Window) -> "Array":
    """``array``, the view of ``window``, without the axes that integer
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


def rot90(m: ArrayLike, k: int = 1, axes: Tuple[int, int] = (0, 1)) -> "Array":
    """Rotate by 90° ``k`` times, from the first of ``axes`` toward the
    second. Same arguments as ``numpy.rot90``.

    A half turn is a canvas-keeping flip. A quarter turn in the plane of the
    rows and the columns is ``orientation``, per channel on a CHW array. Any
    other quarter turn is a flip and a permutation.
    """
    m = Array(m)
    axes = tuple(axes)
    ndim = m.meta.ndim
    if len(axes) != 2:
        raise ValueError("len(axes) must be 2.")
    if axes[0] == axes[1] or axes[0] - axes[1] in (ndim, -ndim):
        raise ValueError("Axes must be different.")
    if not all(-ndim <= axis < ndim for axis in axes):
        raise ValueError(f"Axes={axes} out of range for array of ndim={ndim}.")
    first, second = (axis % ndim for axis in axes)
    turns = int(k) % 4
    if turns == 0:
        return m
    if turns == 2:
        return flip(m, (first, second))
    rows_axis, cols_axis = m.meta.spatial_axes
    if {first, second} == {rows_axis, cols_axis}:
        import mufusion as mu

        # A quarter turn from the rows toward the columns is 90° CCW, TIFF
        # orientation 8. The other direction is 90° CW, orientation 6.
        counterclockwise = (turns == 1) == (first == rows_axis)
        return mu.orientation(m, orientation=8 if counterclockwise else 6)
    order = list(range(ndim))
    order[first], order[second] = second, first
    if turns == 1:
        return _permute(flip(m, second), tuple(order))
    return flip(_permute(m, tuple(order)), second)


def flip(m: ArrayLike, axis: Any = None) -> "Array":
    """Reverse the samples along ``axis``. Same arguments as ``numpy.flip``.

    ``axis=None`` flips every axis. A canvas-keeping view, so a later crop
    can still reach the parent.
    """
    m = Array(m)
    ndim = m.meta.ndim
    flipped = range(ndim) if axis is None else normalize_axis_tuple(axis, ndim)
    key = tuple(
        slice(None, None, -1) if position in flipped else slice(None)
        for position in range(ndim)
    )
    return m.view(key, mode="crop_oob_valid")


def fliplr(m: ArrayLike) -> "Array":
    """Flip axis 1. Same as ``numpy.fliplr``."""
    m = Array(m)
    if m.meta.is_1d:
        raise ValueError("Input must be >= 2-d.")
    return flip(m, 1)


def flipud(m: ArrayLike) -> "Array":
    """Flip axis 0. Same as ``numpy.flipud``: on a 1D array, reverse it."""
    return flip(m, 0)


def _node_permutation(array: "Array") -> Optional[Tuple[int, ...]]:
    """The axis order of the permutation that produced ``array``, or ``None``.

    A ``transpose`` node and an ``orientation`` 5 node, which swaps the rows
    and the columns, are permutations. ``array`` must present its node's
    output unchanged: an ingested array with an ``origin`` is not one.
    """
    node = array._node
    if node is None or array.meta != node.out_meta:
        return None
    if node.op is Op.transpose:
        return tuple(int(axis) for axis in node.attrs["axes"])
    if node.op is not Op.orientation or int(node.attrs["orientation"]) != 5:
        return None
    input_meta = node.inputs[0].meta
    rows_axis, cols_axis = input_meta.spatial_axes
    order = list(range(input_meta.ndim))
    order[rows_axis], order[cols_axis] = cols_axis, rows_axis
    return tuple(order)


def _permute(array: "Array", order: Tuple[int, ...]) -> "Array":
    """``array`` with its axes in ``order``: axis ``i`` of the result is axis
    ``order[i]`` of ``array``, as in ``numpy.transpose``.

    A permutation of a permutation is one permutation of the first one's
    input, so a permutation and its inverse give back that input. The
    identity returns ``array``. A swap of the rows and the columns that
    keeps the channel axis, and the frame axis of a stack, in place is
    ``orientation`` 5. Every other permutation is one ``transpose``.
    """
    inner_order = _node_permutation(array)
    if inner_order is not None:
        combined = tuple(inner_order[axis] for axis in order)
        return _permute(array._node.inputs[0], combined)
    meta = array.meta
    if order == tuple(range(meta.ndim)):
        return array
    if meta.size == 0:
        channel_axis = (
            None if meta.channel_axis is None else order.index(meta.channel_axis)
        )
        if meta.ndim == 4:
            # Axis 0 of a 4-axis array holds its frames.
            channel_axis = 3
        return _empty_array(
            meta.copy(
                shape=tuple(meta.shape[axis] for axis in order),
                channel_axis=channel_axis,
            )
        )
    if meta.ndim == 2 or (
        order[meta.channel_axis] == meta.channel_axis
        and (meta.ndim < 4 or order[0] == 0)
    ):
        return emit(catalog.orientation, array, orientation=5)
    if meta.ndim == 4:
        raise NotImplementedError(
            f"a permutation {list(order)} of a 4-axis stack of shape {meta.shape} that "
            "moves its frames or its channels is not supported"
        )
    return emit(catalog.transpose, array, axes=list(order))


def transpose(a: ArrayLike, axes: Any = None) -> "Array":
    """Permute the axes. Same arguments as ``numpy.transpose``.

    ``axes=None`` reverses the axes, so ``(H, W, C)`` becomes ``(C, W, H)``.
    """
    a = Array(a)
    if axes is None:
        return _permute(a, tuple(reversed(range(a.meta.ndim))))
    axes = tuple(axes)
    if len(axes) != a.meta.ndim:
        raise ValueError("axes don't match array")
    order = normalize_axis_tuple(axes, a.meta.ndim, allow_duplicate=True)
    if len(set(order)) != len(order):
        raise ValueError("repeated axis in transpose")
    return _permute(a, order)


def permute_dims(a: ArrayLike, axes: Any = None) -> "Array":
    """NumPy 2's array API name for ``transpose``."""
    return transpose(a, axes)


def swapaxes(a: ArrayLike, axis1: int, axis2: int) -> "Array":
    """Swap two axes. Same arguments as ``numpy.swapaxes``."""
    a = Array(a)
    first = normalize_axis_index(int(axis1), a.meta.ndim, "axis1")
    second = normalize_axis_index(int(axis2), a.meta.ndim, "axis2")
    order = list(range(a.meta.ndim))
    order[first], order[second] = order[second], order[first]
    return _permute(a, tuple(order))


def moveaxis(a: ArrayLike, source: Any, destination: Any) -> "Array":
    """Move axes to new positions. Same arguments as ``numpy.moveaxis``."""
    a = Array(a)
    sources = normalize_axis_tuple(source, a.meta.ndim, "source")
    destinations = normalize_axis_tuple(destination, a.meta.ndim, "destination")
    if len(sources) != len(destinations):
        raise ValueError(
            "`source` and `destination` arguments must have the same number of elements"
        )
    order = [axis for axis in range(a.meta.ndim) if axis not in sources]
    for dest, src in sorted(zip(destinations, sources)):
        order.insert(dest, src)
    return _permute(a, tuple(order))


def expand_dims(a: ArrayLike, axis: Any) -> "Array":
    """Insert axes of length 1. Same arguments as ``numpy.expand_dims``.

    Adding a length-1 axis keeps the samples in the same order, so the
    result reads the same buffer. A result with more than 4 axes raises.
    The axis added to a 2D array is the channel axis.
    """
    a = Array(a)
    axes = tuple(axis) if isinstance(axis, (tuple, list)) else (axis,)
    out_ndim = len(axes) + a.meta.ndim
    new_axes = normalize_axis_tuple(axes, out_ndim)
    sizes = iter(a.shape)
    shape = tuple(
        1 if position in new_axes else next(sizes) for position in range(out_ndim)
    )
    if len(shape) > 4:
        raise ValueError(
            f"expand_dims of shape {a.shape} gives {len(shape)} axes; an Array has at most 4"
        )
    channel_axis = new_axes[0] if a.meta.ndim == 2 and out_ndim == 3 else None
    return _reshape_layout(a, shape, channel_axis)


def squeeze(a: ArrayLike, axis: Any = None) -> "Array":
    """Remove axes of length 1. Same arguments as ``numpy.squeeze``.

    Removing a length-1 axis keeps the samples in the same order, so the
    result reads the same buffer. Squeezing every axis away raises, because
    an ``Array`` has at least one axis.
    """
    a = Array(a)
    if axis is None:
        removed = {position for position, size in enumerate(a.shape) if size == 1}
    else:
        if not isinstance(axis, (tuple, list)):
            axis = operator.index(axis)
        axes = normalize_axis_tuple(axis, a.meta.ndim, allow_duplicate=True)
        if len(set(axes)) != len(axes):
            raise ValueError("duplicate value in 'axis'")
        if any(a.shape[position] != 1 for position in axes):
            raise ValueError(
                "cannot select an axis to squeeze out which has size not equal to one"
            )
        removed = set(axes)
    shape = tuple(
        size for position, size in enumerate(a.shape) if position not in removed
    )
    if not shape:
        raise ValueError(f"squeeze of shape {a.shape} would leave no axes")
    return _reshape_layout(a, shape)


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
    """Build whole-canvas meta for ``(N,)``, ``(H, W)``, or 3 axes.

    ``channel_axis`` is as in ``ArrayMeta``: ``None`` on 3 axes means 2.
    """
    return ArrayMeta(dtype=dtype, shape=tuple(shape), channel_axis=channel_axis)


def _with_meta(array: "Array", meta: ArrayMeta) -> "Array":
    """The same buffer or node as ``array``, presented with ``meta``.

    ``meta`` must describe the same buffer (same ``buffer_shape`` and dtype).
    """
    out = object.__new__(Array)
    out._take_fields(array, meta)
    return out


def _empty_array(meta: ArrayMeta) -> "Array":
    """A source Array described by ``meta``, which has no elements.

    An empty array is never a node and never reaches an engine; its result
    is this empty buffer.
    """
    out = object.__new__(Array)
    out._meta = meta
    out._data = _seal_ndarray(np.empty(meta.buffer_shape, meta.dtype))
    out._node = None
    return out


def _empty_with_shape(
    like: "Array", shape: Tuple[int, ...], dtype: Any = None
) -> "Array":
    """An empty Array of ``shape``. A 3- or 4-axis result keeps ``like``'s
    channel axis when ``like`` has as many axes, and puts it last otherwise.
    """
    channel_axis = like.meta.channel_axis if len(shape) == like.ndim else None
    if len(shape) >= 3 and channel_axis is None:
        channel_axis = len(shape) - 1
    meta = ArrayMeta(
        shape=tuple(int(n) for n in shape),
        dtype=np.dtype(like.dtype if dtype is None else dtype),
        channel_axis=channel_axis if len(shape) >= 3 else None,
    )
    return _empty_array(meta)


def _dtype_from_fill(fill_value: Any) -> np.dtype:
    """Element type of ``fill_value`` when ``full(..., dtype=None)``."""
    if isinstance(fill_value, bool):
        return np.dtype(np.bool_)
    if isinstance(fill_value, np.generic) or (
        isinstance(fill_value, np.ndarray) and fill_value.ndim == 0
    ):
        return supported_dtype(np.asarray(fill_value).dtype)
    if isinstance(fill_value, np.ndarray):
        try:
            return supported_dtype(fill_value.dtype)
        except ValueError:
            pass
    if isinstance(fill_value, (int, float, list, tuple)):
        return np.dtype(np.float32)
    raise TypeError(f"unsupported fill_value type: {type(fill_value).__name__}")


def _fill_samples(fill_value: Any, channels: int) -> list[float]:
    """Scalar or length-``channels`` vector as a flat f32 list."""
    arr = np.asarray(fill_value)
    if arr.ndim == 0:
        return [float(arr.item())]
    if arr.ndim != 1:
        raise ValueError("fill_value must be a scalar or a length-C vector")
    if arr.size == 1:
        return [float(arr.reshape(-1)[0])]
    if arr.size == channels:
        return [float(v) for v in arr]
    raise ValueError(
        f"fill_value length {arr.size} does not match channel count {channels}"
    )


def _emit_fill(meta: ArrayMeta, fill_value: Any) -> "Array":
    if meta.size == 0:
        _fill_samples(fill_value, meta.channels)
        return _empty_array(meta)
    return emit(
        catalog.fill, Array(_meta=meta), value=_fill_samples(fill_value, meta.channels)
    )


def zeros(shape: Any, dtype: DTypeLike = np.float32) -> "Array":
    """Lazy array filled with 0. Same arguments as ``numpy.zeros`` for image rank."""
    return _emit_fill(_meta_from_shape(_as_shape(shape), supported_dtype(dtype)), 0)


def ones(shape: Any, dtype: DTypeLike = np.float32) -> "Array":
    """Lazy array filled with 1. Same arguments as ``numpy.ones`` for image rank."""
    return _emit_fill(_meta_from_shape(_as_shape(shape), supported_dtype(dtype)), 1)


def full(shape: Any, fill_value: Any, dtype: DTypeLike | None = None) -> "Array":
    """Lazy array filled with a constant. Same arguments as ``numpy.full`` for image rank."""
    et = supported_dtype(dtype) if dtype is not None else _dtype_from_fill(fill_value)
    return _emit_fill(_meta_from_shape(_as_shape(shape), et), fill_value)


def zeros_like(array: "Array", dtype: DTypeLike | None = None) -> "Array":
    """Lazy zeros with ``array``'s shape (and dtype unless ``dtype`` is set)."""
    et = array.dtype if dtype is None else supported_dtype(dtype)
    return zeros(array.shape, dtype=et)


def ones_like(array: "Array", dtype: DTypeLike | None = None) -> "Array":
    """Lazy ones with ``array``'s shape (and dtype unless ``dtype`` is set)."""
    et = array.dtype if dtype is None else supported_dtype(dtype)
    return ones(array.shape, dtype=et)


def _emit_ramp(
    meta: ArrayMeta,
    start: list[float],
    step: list[float],
    stop: list[float] | None,
) -> "Array":
    """A 1D ``meta`` ramps along its columns; a 2D one down its rows."""
    if meta.size == 0:
        return _empty_array(meta)
    along = "columns" if len(meta.shape) == 1 else "rows"
    attrs: dict[str, Any] = {"along": along, "start": start, "step": step}
    if stop is not None:
        attrs["stop"] = stop
    return emit(catalog.ramp, Array(_meta=meta), **attrs)


def arange(
    start: Any,
    stop: Any = None,
    step: Any = 1,
    *,
    dtype: DTypeLike = np.float32,
) -> "Array":
    """Samples ``start + i * step`` for ``i`` below ``ceil((stop - start) / step)``.

    One argument is the stop, with start 0 and step 1, as in ``numpy.arange``.
    The samples are computed in float32, so they can differ from NumPy's
    float64 by a few float32 rounding steps. ``uint8`` and ``uint16``
    saturate where NumPy wraps. A step of 0 raises. An empty range raises:
    there are no empty images.
    """

    def require_number(value: Any, name: str) -> float:
        """A real Python or NumPy number. A sequence raises."""
        if isinstance(value, (bool, np.bool_, str, bytes)):
            raise TypeError(f"arange {name} must be a number")
        arr = np.asarray(value)
        if arr.ndim != 0 or arr.dtype.kind not in "iuf":
            raise TypeError(f"arange {name} must be a number")
        return float(arr)

    if stop is None:
        stop = start
        start = 0
    start_v = require_number(start, "start")
    stop_v = require_number(stop, "stop")
    step_v = require_number(step, "step")
    if step_v == 0.0:
        raise ZeroDivisionError("arange step must not be 0")
    count = max(math_ceil((stop_v - start_v) / step_v), 0)
    numpy_dtype = supported_dtype(dtype)
    if np.issubdtype(numpy_dtype, np.integer):
        # NumPy stores start and start + step as the integer dtype, then
        # steps by their difference, so the step is an integer too.
        first, second = np.array([start_v, start_v + step_v]).astype(numpy_dtype)
        start_v = float(first)
        step_v = float(second) - start_v
    meta = _meta_from_shape((count,), numpy_dtype)
    return _emit_ramp(meta, [start_v], [step_v], None)


def _linspace_components(start: Any, stop: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Broadcast ``start`` and ``stop`` to one float64 vector each.

    Two scalars come back with shape ``(1,)`` and the caller still reports
    ``(N,)``. A length-1 sequence stays length 1 so the result is ``(N, 1)``.
    """
    if isinstance(start, (bool, np.bool_)) or isinstance(stop, (bool, np.bool_)):
        raise TypeError("linspace start and stop must be numbers")
    start_arr = np.asarray(start)
    stop_arr = np.asarray(stop)
    if start_arr.dtype.kind not in "iuf" or stop_arr.dtype.kind not in "iuf":
        raise TypeError("linspace start and stop must be numbers")
    if start_arr.ndim > 1 or stop_arr.ndim > 1:
        raise ValueError("linspace start and stop must be scalars or 1D")
    try:
        start_b, stop_b = np.broadcast_arrays(start_arr, stop_arr)
    except ValueError as exc:
        raise ValueError("linspace start and stop must be the same length") from exc
    if start_b.ndim == 0:
        start_b = start_b.reshape(1)
        stop_b = stop_b.reshape(1)
    return (
        np.ascontiguousarray(start_b, dtype=np.float64),
        np.ascontiguousarray(stop_b, dtype=np.float64),
    )


def linspace(
    start: Any,
    stop: Any,
    num: Any = 50,
    *,
    endpoint: bool = True,
    dtype: DTypeLike = np.float32,
    axis: int = 0,
) -> "Array":
    """``num`` samples from ``start`` to ``stop``, like ``numpy.linspace``.

    A scalar ``start`` and ``stop`` return ``(num,)``. A length-``C`` pair
    returns ``(num, C)``: row ``y``, column ``c`` runs from ``start[c]`` to
    ``stop[c]``. ``endpoint`` true writes ``stop`` into the last sample.
    ``num`` of 1 is ``start``. ``axis`` other than 0 raises. The samples are
    computed in float32, so they can differ from NumPy by a few float32
    rounding steps.
    """
    if isinstance(num, bool) or isinstance(axis, bool):
        raise TypeError("linspace num and axis must be ints")
    try:
        count = operator.index(num)
        axis_i = operator.index(axis)
    except TypeError as exc:
        raise TypeError("linspace num and axis must be ints") from exc
    if count < 0:
        raise ValueError(f"Number of samples, {count}, must be non-negative.")
    if axis_i != 0:
        raise ValueError(f"linspace axis must be 0, got {axis_i}")
    if not isinstance(endpoint, (bool, np.bool_)):
        raise TypeError("linspace endpoint must be a bool")
    start_v, stop_v = _linspace_components(start, stop)
    scalar = np.ndim(start) == 0 and np.ndim(stop) == 0
    if count <= 1:
        step_v = np.zeros_like(start_v)
        stop_arg = None
    elif endpoint:
        step_v = (stop_v - start_v) / (count - 1)
        stop_arg = [float(value) for value in stop_v]
    else:
        step_v = (stop_v - start_v) / count
        stop_arg = None
    if scalar:
        meta = _meta_from_shape((count,), supported_dtype(dtype))
    else:
        meta = _meta_from_shape((count, int(start_v.shape[0])), supported_dtype(dtype))
    return _emit_ramp(
        meta,
        [float(value) for value in start_v],
        [float(value) for value in step_v],
        stop_arg,
    )


def full_like(
    array: "Array", fill_value: Any, dtype: DTypeLike | None = None
) -> "Array":
    """Lazy constant with ``array``'s shape. ``dtype`` defaults to the reference."""
    et = array.dtype if dtype is None else supported_dtype(dtype)
    return full(array.shape, fill_value, dtype=et)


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


def _reshape_layout(
    array: "Array", shape: Tuple[int, ...], channel_axis: Optional[int] = None
) -> "Array":
    """The same samples as ``array``, as ``shape`` with ``channel_axis``.

    The same shape is ``array`` itself. An array that has its pixels, a
    source or a realized one, is reshaped on the host, as ``np.reshape``.
    A lazy array gets a ``reshape`` node; the engine reads the producer's
    buffer as the new shape without a copy.
    """
    from types import MappingProxyType

    if tuple(shape) == array.shape:
        return array
    meta = reshaped_meta(array.meta, shape, channel_axis)
    if array._data is not None:
        out = object.__new__(Array)
        out._meta = meta
        out._data = np.reshape(array._data, meta.buffer_shape)
        out._node = None
        return out
    shape_attr = np.asarray(meta.buffer_shape, dtype=np.int32)
    return Array(
        _meta=meta,
        _node=OpNode(
            op=Op.reshape,
            inputs=(array,),
            attrs=MappingProxyType({"shape": shape_attr}),
            out_meta=meta,
        ),
    )


def reshape(a: ArrayLike, /, shape: Any, order: str = "C") -> "Array":
    """The same samples as ``shape``, as ``np.reshape(a, shape)``.

    ``shape`` is an int or a sequence of ints, and one size may be ``-1``.
    A 3- or 4-axis result has its channels on the last axis. Only
    ``order="C"`` is supported.
    """
    a = Array(a)
    if order != "C":
        raise NotImplementedError(
            f"reshape order {order!r} is not supported; use order='C'"
        )
    return _reshape_layout(a, _as_shape(shape, int(np.prod(a.shape))))


def _bool_as_uint8(array: "Array") -> "Array":
    """The same bytes as a realized bool ``array``, read as uint8."""
    meta = array.meta.copy(dtype=np.dtype(np.uint8))
    out = object.__new__(Array)
    out._meta = meta
    out._data = _seal_ndarray(array._data.view(np.uint8))
    out._node = None
    return out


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
    to ``(1, 1, N)``, so the length becomes the channel count.
    """
    array = Array(array)
    is_1d = array.meta.is_1d
    if isinstance(reps, (str, bytes)):
        raise TypeError(f"tile reps must be an int or a sequence of ints, got {reps!r}")
    if np.iterable(reps):
        reps = tuple(reps)
    reps_count = len(reps) if isinstance(reps, tuple) else 1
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
    a = Array(a)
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
    a = Array(a)
    if axis is None:
        a = reshape(a, -1)
        axis = 0
    axis = normalize_axis_index(operator.index(axis), a.meta.ndim, "take axis")
    if isinstance(indices, Array):
        # NumPy casts the indices of an array-like that is not an ndarray,
        # floats included, and rejects a float ndarray.
        indices = indices.realize()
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
    mode: str = "reflect",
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
    ``np.pad`` computes it: ``"reflect"``, ``"symmetric"``, ``"edge"`` or
    ``"constant"``. A crop that keeps its parent's canvas, such as an
    ``mu.view``, reads the parent's pixels past its edge and pads past
    the canvas. ``constant_values`` is one value or one per channel.

    Each channel and each frame is resampled the same way. The result has
    the input's dtype; an integer result is rounded and saturated.

    Differences from ``cv2.resize``: ``size`` is ``(rows, cols)``, not
    ``(width, height)``. ``"nearest"`` is ``INTER_NEAREST_EXACT``, not
    ``INTER_NEAREST``. OpenCV reads past the edge as ``"edge"``. With
    ``fx`` and ``fy`` alone OpenCV rounds the output size to nearest and
    keeps the factors for the mapping, and with ``dsize`` set it ignores
    them. ``"bilinear"`` with ``mode="edge"`` is ``INTER_LINEAR``. OpenCV's
    ``INTER_AREA`` drops a part of a source pixel smaller than 1e-3 from
    an average, which moves a float32 result by up to about 1e-3 of a
    sample; past the edge of the image it averages only the part of the
    window inside it.
    """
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


def meshgrid(
    *xi: ArrayLike, sparse: bool = False, indexing: str = "xy"
) -> Tuple["Array", "Array"]:
    """Coordinate grids from two 1D vectors, like ``numpy.meshgrid``.

    Under ``xy`` indexing, ``x`` is the column samples and ``y`` the row
    samples, and both results are ``(len(y), len(x))``. Under ``ij`` both
    are ``(len(x), len(y))``. ``sparse=True`` returns the size-1 views
    instead, which broadcast to the full grid. Exactly two 1D inputs are
    accepted: NumPy's other counts do not give two images, and a rank-2
    input is an image, not a coordinate vector.
    """
    if indexing not in ("xy", "ij"):
        raise ValueError(f"meshgrid indexing must be 'xy' or 'ij', got {indexing!r}")
    if len(xi) != 2:
        raise ValueError(f"meshgrid takes two 1D arrays, got {len(xi)}")
    x, y = (Array(vector) for vector in xi)
    for name, vector in (("x", x), ("y", y)):
        if len(vector.shape) != 1:
            raise ValueError(f"meshgrid {name} must be 1D, got shape {vector.shape}")
    if indexing == "xy":
        first, second = x[None, :], y[:, None]
        shape = (y.shape[0], x.shape[0])
    else:
        first, second = x[:, None], y[None, :]
        shape = (x.shape[0], y.shape[0])
    if sparse:
        return first, second
    return broadcast_to(first, shape), broadcast_to(second, shape)


def _placement_axis(
    entry: Any, dest_len: int, src_len: int, axis: str
) -> Tuple[int, Optional[list[int]]]:
    """One entry of a composite origin, as ``(start, indices)``. An int is
    the first of ``src_len`` consecutive dest indices, ``(entry, None)``.
    A 1D list, ndarray or boolean mask is the dest index of each source
    index, as a NumPy index of an axis of ``dest_len``; a list of
    consecutive ascending indices is returned as its start."""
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
    indices = np.arange(dest_len)[_index_array(entry)]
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
    return 0, [int(index) for index in indices]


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
    # Each table attr, as its entries end to end and the source of each
    # entry; the engine reads the source list as the attr's ``_source``.
    tables: dict[str, tuple[list[int], list[int]]] = {
        key: ([], []) for key in ("by_position", "by_row_col", "dest_channels")
    }

    def add_entry(key: str, entry: Sequence[int]) -> None:
        table, entry_sources = tables[key]
        table.extend(entry)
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
                rows = list(range(top, top + source.meta.height))
            if cols is None:
                cols = list(range(left, left + source.meta.width))
            add_entry("by_row_col", rows + cols)
        if channels:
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
            attrs[key], attrs[f"{key}_source"] = table, entry_sources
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
    """Stack 1D or ``(H, W)`` arrays along a new axis, as ``np.stack``.

    ``K`` arrays of shape ``(N,)`` give ``(K, N)`` for ``axis`` ``0``,
    NumPy's default, and ``(N, K)`` for ``axis`` ``1``. ``K`` arrays of
    shape ``(H, W)`` give ``(K, H, W)`` for ``axis`` ``0`` and
    ``(H, W, K)`` for ``axis`` ``-1``. The inputs share a shape. Dtype,
    origin, and canvas match ``concatenate``.
    """
    images = _image_sequence("stack", arrays)
    if all(image.meta.size == 0 for image in images):
        return _empty_join(lambda stand_ins: np.stack(stand_ins, axis=axis), images)
    if len({tuple(image.shape) for image in images}) != 1:
        shapes = [tuple(image.shape) for image in images]
        raise ValueError(f"stack inputs must have the same shape, got shapes {shapes}")
    ndim = images[0].ndim
    if ndim == 1:
        resolved = normalize_axis_index(axis, 2, "stack axis")
        new_shape = (1, -1) if resolved == 0 else (-1, 1)
        return _join_rows_or_columns(
            "stack", [image.reshape(new_shape) for image in images], resolved
        )
    if ndim != 2:
        raise NotImplementedError(
            f"stack of shape {images[0].shape} is not supported; only 1D and (H, W) "
            "arrays can be stacked"
        )
    resolved = normalize_axis_index(axis, 3, "stack axis")
    return _join_channels("stack", images, resolved)


def vstack(arrays: Sequence[ArrayLike]) -> "Array":
    """Join arrays along axis 0, as ``np.vstack``. A ``(N,)`` input is the
    row ``(1, N)``. Dtype, origin, and canvas match ``concatenate``."""
    images = _image_sequence("vstack", arrays)
    rows = [image.reshape(1, -1) if image.ndim == 1 else image for image in images]
    return concatenate(rows, axis=0)


def hstack(arrays: Sequence[ArrayLike]) -> "Array":
    """Join arrays along axis 1, as ``np.hstack``, or along axis 0 when the
    first input is 1D. Dtype, origin, and canvas match ``concatenate``."""
    images = _image_sequence("hstack", arrays)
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


class Array:
    """Lazy array handle: a source buffer and/or an engine op result.

    Do not mutate an array after wrapping it. Ingest seals the array and its
    ndarray ``.base`` root. ``realize()`` caches pixels on this handle.
    """

    __slots__ = ("_meta", "_data", "_node")

    # Above ndarray's, so ``ndarray + Array`` calls ``Array.__radd__`` and
    # stays lazy instead of realizing this array.
    __array_priority__ = 1000

    def __new__(
        cls,
        data: Optional[np.ndarray | Array] = None,
        *,
        origin: Optional[Tuple[int, int]] = None,
        channel_axis: Optional[int] = -1,
        _meta: Optional[ArrayMeta] = None,
        _node: Optional["OpNode"] = None,
    ):
        if isinstance(data, Array):
            if origin is not None:
                raise ValueError("origin= is only valid when ingesting a source buffer")
            if channel_axis != -1:
                raise ValueError(
                    "channel_axis= is only valid when ingesting a source buffer"
                )
            if _meta is not None or _node is not None:
                raise ValueError("Array(Array) cannot take _meta= or _node=")
            return data
        return super().__new__(cls)

    def __init__(
        self,
        data: Optional[np.ndarray | Array] = None,
        *,
        origin: Optional[Tuple[int, int]] = None,
        channel_axis: Optional[int] = -1,
        _meta: Optional[ArrayMeta] = None,
        _node: Optional["OpNode"] = None,
    ):
        """``channel_axis`` is the axis of a 3- or 4-axis ``data`` that
        holds the channels. Axis 0 of a 4-axis ``data`` holds its frames;
        the other two axes are the rows and the columns, in that order. It
        is ignored for fewer axes.

        ``_meta`` with ``data`` stores that meta on this array. The buffer
        is the meta's own: a 1D meta accepts ``(N,)`` or ``(1, N)``.
        """
        if isinstance(data, Array):
            return
        if data is not None and _meta is not None:
            if _node is not None:
                raise ValueError("source Array cannot also have an op node")
            if origin is not None:
                raise ValueError("origin= is only valid when ingesting a source buffer")
            if channel_axis != -1:
                raise ValueError(
                    "channel_axis= is only valid when ingesting a source buffer"
                )
            arr = np.asarray(data)
            if tuple(arr.shape) != _meta.buffer_shape:
                if not (_meta.is_1d and tuple(arr.shape) == _meta.shape):
                    raise ValueError(
                        f"buffer shape {tuple(arr.shape)} does not match "
                        f"{_meta.buffer_shape}"
                    )
                arr = arr.reshape(_meta.buffer_shape)
            self._meta = _meta
            self._data = _seal_ndarray(arr)
            self._node = None
            return
        if data is not None:
            if _node is not None:
                raise ValueError("source Array cannot also have an op node")
            arr = np.asarray(data)
            meta = meta_from_array(arr, channel_axis)
            if meta.size == 0:
                self._take_fields(_empty_array(meta), meta)
                return
            repeated = _repeated_axes(arr)
            if repeated is not None:
                core, reps = repeated
                stretched = tile(
                    Array(core, origin=origin, channel_axis=meta.channel_axis), reps
                )
                self._take_fields(stretched, stretched._meta)
                return
            if origin is not None:
                row, col = int(origin[0]), int(origin[1])
                meta = meta.copy(
                    origin=(row, col),
                    canvas=(col, row, meta.width, meta.height),
                )
            # A 1D (N,) ndarray is bound as one row. Adding a leading axis of
            # length 1 is always a view, so this never copies. Other arrays
            # are not reshaped, because sealing must mark the caller's array.
            if meta.is_1d:
                arr = arr.reshape(meta.buffer_shape)
            engine = get_default_engine()
            if not engine.is_bindable(arr, meta.channel_axis):
                source = engine.bound_source(arr, meta.channel_axis)
                if source is not None:
                    _seal_ndarray(arr)
                    self._take_fields(source, meta)
                    return
                # "A" copies a misaligned array too. A one-row array can be
                # C-contiguous and still start on a byte that is not a
                # multiple of its item size.
                arr = np.require(arr, requirements=["C", "A"])
            self._meta = meta
            self._data = _seal_ndarray(arr)
            self._node = None
        elif _meta is not None:
            if origin is not None:
                raise ValueError("origin= is only valid for source Arrays")
            self._meta = _meta
            self._data = None
            self._node = _node
        else:
            raise ValueError("Array requires an ndarray source or _meta=")

    def _take_fields(self, other: "Array", meta: ArrayMeta) -> None:
        """Make this handle ``other``'s buffer and node, presented with ``meta``.

        Every place that builds one handle from another goes through here,
        so a new slot is copied in one place.
        """
        self._meta = meta
        self._data = other._data
        self._node = other._node

    @property
    def dtype(self) -> np.dtype:
        return self._meta.dtype

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._meta.shape

    @property
    def ndim(self) -> int:
        return len(self._meta.shape)

    @property
    def meta(self) -> ArrayMeta:
        return self._meta

    def _scalar_op(
        self,
        scalar_op: CatalogOp,
        array_op: CatalogOp,
        other: ArithmeticOperand,
        reverse: bool = False,
        dtype: DTypeLike | None = None,
    ) -> "Array":
        """``self`` and ``other`` with the scalar op ``scalar_op``, or
        ``array_op`` when ``other`` is an Array or a constant that is not
        one value or one per channel. ``reverse`` puts ``other`` first.

        The result dtype is NumPy's, with float32 where NumPy writes
        float64: a Python int keeps the array's dtype and a Python float
        makes an integer array float32, and a NumPy scalar or an array
        constant promotes by its dtype. A Python int outside an unsigned
        array's range raises OverflowError, as in NumPy. ``dtype`` is
        NumPy's ``dtype=``: the result dtype, with a constant cast to it
        as NumPy casts it. The op reads the array as it is; it is not cast
        first. Integer results saturate instead of wrapping.
        """
        requested = None
        if dtype is not None:
            first, second = (other, self) if reverse else (self, other)
            requested = _requested_dtype(array_op, first, second, dtype)
            if not isinstance(other, Array):
                other = np.asarray(other).astype(requested)
        if isinstance(other, Array) and requested is None:
            first, second = (other, self) if reverse else (self, other)
            built = _same_shape_binary(array_op, first, second)
            if built is not None:
                return built
        if requested is None and _is_bool(self.dtype) and _operand_is_bool(other):
            other = _logical_operand(other)
            first, second = (other, self) if reverse else (self, other)
            return _elementwise(array_op, first, second)
        if not isinstance(other, Array):
            const = np.asarray(other)
            if const.dtype.kind not in "biuf":
                raise TypeError(
                    f"{scalar_op.meta.name}: expected a number, an array of numbers, or an Array, "
                    f"got {other!r}"
                )
            if requested is not None:
                dtype = requested
            else:
                # NumPy's ufunc on zero-dimensional stand-ins gives NumPy's
                # result dtype: a Python int or float stays weak, an
                # integer true division is float64, and NumPy raises its
                # own errors, such as OverflowError for a Python int
                # outside an unsigned dtype.
                stand_in = np.zeros((), self.dtype)
                const_stand_in = np.zeros((), const.dtype) if const.ndim else other
                pair = (
                    (const_stand_in, stand_in)
                    if reverse
                    else (stand_in, const_stand_in)
                )
                with np.errstate(all="ignore"):
                    dtype = getattr(np, array_op.meta.name)(*pair).dtype
                if dtype == np.float64:
                    dtype = np.dtype(np.float32)
                try:
                    dtype = supported_dtype(dtype)
                except ValueError:
                    raise NotImplementedError(
                        f"{array_op.meta.name} of a {self.dtype.name} array and a "
                        f"{const.dtype.name} constant is {dtype.name} in NumPy, which "
                        "mufusion does not store; give the constant the array's "
                        f"dtype, such as np.asarray(values, dtype=np.{self.dtype.name}), "
                        "or pass a Python number"
                    ) from None
            scalar = _scalar_values(self._meta, const)
            if scalar is not None:
                values, per_frame = scalar
                attrs: dict[str, Any] = {"value": values}
                if per_frame:
                    attrs["per_frame"] = True
                if reverse:
                    attrs["reverse"] = True
                # The op casts the array to a wider dtype attr as it reads it.
                if dtype != out_dtype(scalar_op, self, None):
                    attrs["dtype"] = dtype.name
                return emit(scalar_op, self, **attrs)
            channel_axis = (
                self.meta.channel_axis if const.ndim == self.meta.ndim else None
            )
            other = Array(
                np.ascontiguousarray(const, dtype=dtype),
                channel_axis=channel_axis,
            )
        first, second = (other, self) if reverse else (self, other)
        return _elementwise(array_op, first, second, requested)

    def __neg__(self) -> "Array":
        return negative(self)

    def __add__(self, other: ArithmeticOperand) -> "Array":
        return self._scalar_op(catalog.add_scalar, catalog.add, other)

    def __radd__(self, other: ArithmeticOperand) -> "Array":
        return self._scalar_op(catalog.add_scalar, catalog.add, other)

    def __sub__(self, other: ArithmeticOperand) -> "Array":
        return self._scalar_op(catalog.sub_scalar, catalog.subtract, other)

    def __rsub__(self, other: ArithmeticOperand) -> "Array":
        return self._scalar_op(
            catalog.sub_scalar, catalog.subtract, other, reverse=True
        )

    def __mul__(self, other: ArithmeticOperand) -> "Array":
        return self._scalar_op(catalog.mul_scalar, catalog.multiply, other)

    def __rmul__(self, other: ArithmeticOperand) -> "Array":
        return self._scalar_op(catalog.mul_scalar, catalog.multiply, other)

    def __truediv__(self, other: ArithmeticOperand) -> "Array":
        return self._scalar_op(catalog.div_scalar, catalog.divide, other)

    def __rtruediv__(self, other: ArithmeticOperand) -> "Array":
        return self._scalar_op(catalog.div_scalar, catalog.divide, other, reverse=True)

    def __floordiv__(self, other: ArithmeticOperand) -> "Array":
        return self._scalar_op(catalog.floor_div_scalar, catalog.floor_divide, other)

    def __rfloordiv__(self, other: ArithmeticOperand) -> "Array":
        return self._scalar_op(
            catalog.floor_div_scalar, catalog.floor_divide, other, reverse=True
        )

    def __matmul__(self, other: ArrayLike | Sequence[Any]) -> "Array":
        return matmul(self, other)

    def __rmatmul__(self, other: ArrayLike | Sequence[Any]) -> "Array":
        return matmul(other, self)

    def __pow__(self, other: Any, modulo: Any = None) -> "Array":
        if modulo is not None:
            raise NotImplementedError("power with a modulus is not supported")
        return power(self, other)

    def __rpow__(self, other: Any) -> "Array":
        return power(other, self)

    def __and__(self, other: ArrayLike | int) -> "Array":
        return bitwise_and(self, other)

    def __rand__(self, other: ArrayLike | int) -> "Array":
        return bitwise_and(other, self)

    def __or__(self, other: ArrayLike | int) -> "Array":
        return bitwise_or(self, other)

    def __ror__(self, other: ArrayLike | int) -> "Array":
        return bitwise_or(other, self)

    def __xor__(self, other: ArrayLike | int) -> "Array":
        return bitwise_xor(self, other)

    def __rxor__(self, other: ArrayLike | int) -> "Array":
        return bitwise_xor(other, self)

    def __invert__(self) -> "Array":
        return bitwise_not(self)

    def __lshift__(self, other: ArrayLike | int) -> "Array":
        return left_shift(self, other)

    def __rlshift__(self, other: ArrayLike | int) -> "Array":
        return left_shift(other, self)

    def __rshift__(self, other: ArrayLike | int) -> "Array":
        return right_shift(self, other)

    def __rrshift__(self, other: ArrayLike | int) -> "Array":
        return right_shift(other, self)

    def view(
        self,
        region: slice | tuple[Any, ...] | None = None,
        *,
        left: int | None = None,
        top: int | None = None,
        width: int | None = None,
        height: int | None = None,
        mode: str = "crop_oob_valid",
    ) -> "Array":
        """Window into this array.

        ``mode`` sets the result's canvas and how far a read past its
        edge may reach:

        - ``"crop_oob_valid"``: the canvas stays this array's, and a read
          past the window, such as a demosaic's halo, takes the pixels
          there, as far as this array may read.
        - ``"crop_oob_invalid"``: the canvas stays this array's, and a read
          past the window is padded at its edge, as for a NumPy slice.
        - ``"crop_reset_canvas"``: the window is the canvas, at origin
          ``(0, 0)``: an image of its own.

        A ``None`` in ``region`` adds an axis of length 1, as in NumPy.
        """
        if region is None:
            if self._meta.is_1d:
                raise TypeError(
                    "a 1D array is viewed with a slice, not left, top, width, height"
                )
            window = _window_from_rect(left, top, width, height)
            return self._view_window(window, mode=mode)
        if any(v is not None for v in (left, top, width, height)):
            raise TypeError("cannot mix a slice region with left, top, width, height")
        if self._meta.size == 0:
            return self._empty_view(region)
        try:
            return self._view_region(region, mode=mode)
        except _EmptySelection:
            return self._empty_view(region)
        except NotImplementedError:
            # A key this array cannot gather still gives NumPy's result
            # when that result is empty.
            if self._indexed_shape(region) is None:
                raise
            return self._empty_view(region)

    def _indexed_shape(self, region: Any) -> Optional[Tuple[int, ...]]:
        """The shape of NumPy's result of indexing this array with
        ``region`` when it is empty, else ``None``. NumPy indexes a
        stand-in of this array's shape, which holds one byte, so it raises
        what NumPy raises; only its result is allocated."""
        stand_in = np.broadcast_to(np.zeros((), bool), self.shape)
        shape = stand_in[region].shape
        return shape if prod(shape) == 0 else None

    def _empty_view(self, region: Any) -> "Array":
        """The empty result of indexing this array with ``region``."""
        shape = self._indexed_shape(region)
        if shape is None:
            raise NotImplementedError(
                f"indexing an empty array of shape {self.shape} with {region!r} "
                "gives a result that is not empty, which is not supported"
            )
        if len(shape) > 4:
            raise NotImplementedError(
                f"indexing gives {len(shape)} axes; an array has at most 4 (N, H, W, C)"
            )
        return _empty_with_shape(self, shape)

    def _view_region(self, region: Any, *, mode: str) -> "Array":
        """``view`` of an index key ``region``, when no axis is empty."""
        axes, new_axes = _expand_index_key(region, self._meta)
        source, axes, squeezed = _take_spatial_indices(self, axes)
        meta = source._meta
        if meta.is_1d:
            row = _reshape_layout(source, (1, meta.width))
            window = _window_from_slices(row._meta, slice(None), axes[0])
            viewed = row._view_window(window, mode=mode)
            shape = [viewed.meta.width]
        else:
            if meta.channel_axis is None:
                window = _window_from_slices(meta, *axes)
            else:
                rows_axis, cols_axis = meta.spatial_axes
                window = _window_from_slices(
                    meta,
                    axes[rows_axis],
                    axes[cols_axis],
                    axes[meta.channel_axis],
                    axes[0] if meta.ndim == 4 else None,
                )
            viewed = source._view_window(window, mode=mode)
            shape = list(viewed.shape)
        # The viewed array has every axis of the key that an int does not
        # drop, and each squeezed row or column as length 1.
        kept = [
            axis
            for axis, item in enumerate(axes)
            if isinstance(item, slice) or np.ndim(item) > 0
        ]
        shape = [size for size, axis in zip(shape, kept) if axis not in squeezed]
        if not shape and not new_axes:
            raise NotImplementedError(
                "indexing every axis with an int gives a scalar, which mu.Array does "
                "not hold; slice one axis instead, for example a[i, j : j + 1]"
            )
        for position in new_axes:
            shape.insert(position, 1)
        return _reshape_layout(viewed, tuple(shape))

    def _view_window(self, window: _Window, *, mode: str) -> "Array":
        """The ``view`` op for ``window``, or this array when it is all of it."""
        import mufusion as mu

        if window.is_full(self._meta) and mode != "crop_reset_canvas":
            return _without_dropped_axes(self, window)

        attrs: dict[str, Any] = {
            "left": window.left,
            "top": window.top,
            "width": window.width,
            "height": window.height,
            "mode": mode,
        }
        if window.src_channels is not None:
            attrs["src_channels"] = window.src_channels
        if window.src_frames is not None:
            attrs["src_frames"] = window.src_frames
        if window.row_step != 1:
            attrs["row_step"] = window.row_step
        if window.col_step != 1:
            attrs["col_step"] = window.col_step

        return _without_dropped_axes(mu.view(self, **attrs), window)

    def crop(
        self,
        region: slice | tuple[Any, ...] | None = None,
        *,
        left: int | None = None,
        top: int | None = None,
        width: int | None = None,
        height: int | None = None,
    ) -> "Array":
        """Hard window: same as ``view(..., mode="crop_oob_invalid")``."""
        return self.view(
            region,
            left=left,
            top=top,
            width=width,
            height=height,
            mode="crop_oob_invalid",
        )

    def composite(self, *placements: tuple) -> "Array":
        """``composite(self, *placements)``."""
        return composite(self, *placements)

    def __getitem__(self, key: Any) -> "Array":
        """NumPy spatial slice: a hard crop of this array."""
        if key is None:
            # crop reads region=None as "no region given".
            key = (None,)
        return self.crop(key)

    def transpose(self, *axes: Any) -> "Array":
        """Permute the axes, as ``ndarray.transpose``: ``a.transpose(1, 0, 2)``
        or ``a.transpose((1, 0, 2))``.

        With no axes, every axis is reversed, so ``(H, W, C)`` becomes
        ``(C, W, H)``. A 1D array is returned unchanged, as in NumPy.
        """
        if len(axes) == 1 and (
            axes[0] is None or not isinstance(axes[0], (int, np.integer))
        ):
            axes = () if axes[0] is None else tuple(axes[0])
        return transpose(self, axes or None)

    def reshape(self, *shape: Any, order: str = "C") -> "Array":
        """The same samples as a new shape, as ``ndarray.reshape``:
        ``a.reshape(2, 4, 3)`` or ``a.reshape((2, 4, 3))``."""
        return reshape(self, shape[0] if len(shape) == 1 else shape, order=order)

    def repeat(self, repeats: Any, axis: Optional[int] = None) -> "Array":
        """Repeat each element along ``axis``, as ``ndarray.repeat``."""
        return repeat(self, repeats, axis)

    def take(
        self, indices: Any, axis: Optional[int] = None, mode: str = "raise"
    ) -> "Array":
        """The elements at ``indices`` along ``axis``, as ``ndarray.take``."""
        return take(self, indices, axis, mode=mode)

    def swapaxes(self, axis1: int, axis2: int) -> "Array":
        """Swap two axes, as ``ndarray.swapaxes``."""
        return swapaxes(self, axis1, axis2)

    def squeeze(self, axis: Any = None) -> "Array":
        """Remove axes of length 1, as ``ndarray.squeeze``."""
        return squeeze(self, axis)

    @property
    def T(self) -> "Array":
        """Every axis reversed. Same as ``transpose()``."""
        return self.transpose()

    def astype(self, dtype: DTypeLike) -> "Array":
        """Numeric cast. ``255`` uint8 becomes ``255.0`` float32.

        ``0`` and float ``-0`` become false, and every other value,
        including NaN and inf, becomes true. A bool becomes ``0`` or ``1``
        in the destination dtype. ``bool`` to ``uint8`` of an array that
        already has pixels is those same bytes. A lazy bool stays a
        ``cast_dtype`` node until ``realize()``.
        """
        import mufusion as mu

        dest = supported_dtype(dtype)
        if dest is self.dtype:
            return self
        if (
            _is_bool(self.dtype)
            and dest == np.dtype(np.uint8)
            and self._data is not None
        ):
            return _bool_as_uint8(self)
        return mu.cast_dtype(self, dtype=dest.name)

    def convert_type(
        self,
        dtype: DTypeLike,
        src_bits: int | None = None,
        dst_bits: int | None = None,
        clip_max: float | None = None,
    ) -> "Array":
        """Pixel-range convert. ``255`` uint8, ``65535`` uint16, and ``1.0`` float16 become ``1.0`` float32.

        If the values are already float but not yet in that 0..1 range, pass
        ``src_bits`` / ``dst_bits`` to name the integer range they still use.
        """
        import mufusion as mu

        dest = supported_dtype(dtype)
        if (
            dest is self.dtype
            and src_bits is None
            and dst_bits is None
            and clip_max is None
        ):
            return self
        attrs: dict[str, Any] = {"dest_dtype": dest.name}
        if src_bits is not None:
            attrs["src_bits"] = int(src_bits)
        if dst_bits is not None:
            attrs["dst_bits"] = int(dst_bits)
        if clip_max is not None:
            attrs["clip_max"] = float(clip_max)
        return mu.convert_dtype(self, **attrs)

    def realize(
        self,
        *,
        force_recompute: bool = False,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Run the graph if needed and return this array's pixels.

        Without ``out``, the returned array is read-only and kept on this
        handle. With ``out``, the pixels are written into that array and
        ``out`` is returned. ``out`` must have this array's shape and be
        writeable. It may share memory with a buffer the graph reads, as
        NumPy's ``out=`` may, and gets the same pixels. A different dtype is
        ``self.astype(out.dtype)``, which must be a ``same_kind`` cast. The
        engine writes ``out`` when it can bind
        it, or the buffer under it when ``out`` flips or permutes that
        buffer's axes. Any other ``out``, such as ``[:, ::-2]``, is filled
        by a copy.

        An array that several row-by-row ops read is computed row by row as
        they need it, and computed again where its reads are far apart (a
        flip of it, a shifted read). Realizing it first keeps one computed
        copy.
        """
        return _realize_graph(self, force_recompute=force_recompute, out=out)

    def __array__(self, dtype: Any = None) -> np.ndarray:
        """NumPy array protocol: getting the array materializes the graph."""
        arr = self.realize()
        if dtype is None:
            return arr
        return np.asarray(arr, dtype=dtype)


# The graph module imports names from this one, so it is imported once they
# all exist. ``mufusion/__init__.py`` imports this module first.
from ._engines.graph import get_default_engine  # noqa: E402
from ._engines.graph import realize as _realize_graph  # noqa: E402
