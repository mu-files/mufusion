# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 mu-files
"""Array handle: concrete ndarray buffer and/or lazy engine graph node."""

from __future__ import annotations

from math import prod
from typing import Any, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import DTypeLike

from ._engines import ops as catalog
from ._engines.build import OpNode, emit, out_dtype
from ._engines.ops import CatalogOp, Op
from ._meta import (
    ArrayMeta,
    _seal_ndarray,
    meta_from_array,
    reshaped_meta,
    supported_dtype,
)

# An array argument: an ``Array``, or an ndarray that is ingested with ``Array(...)``.
type ArrayLike = Array | np.ndarray

# An operand of +, -, *, /: an array, a number, or a (nested) list of numbers.
# A float annotation also accepts int and bool. Complex numbers are rejected.
type ArithmeticOperand = (
    ArrayLike | float | np.integer | np.floating | np.bool_ | Sequence[Any]
)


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


# The graph module and the op modules import names from this one, so they
# are imported once those names exist. ``mufusion/__init__.py`` imports this
# module first.
from ._engines.graph import get_default_engine  # noqa: E402
from ._engines.graph import realize as _realize_graph  # noqa: E402
from ._indexing import (  # noqa: E402
    _EmptySelection,
    _expand_index_key,
    _take_spatial_indices,
    _Window,
    _window_from_rect,
    _window_from_slices,
    _without_dropped_axes,
)
from ._operands import (  # noqa: E402
    _elementwise,
    _is_bool,
    _logical_operand,
    _operand_is_bool,
    _requested_dtype,
    _same_shape_binary,
    _scalar_values,
)
from ._ops.axes import reshape, squeeze, swapaxes, transpose  # noqa: E402
from ._ops.color import matmul  # noqa: E402
from ._ops.geometry import (  # noqa: E402
    _bool_as_uint8,
    _repeated_axes,
    repeat,
    take,
    tile,
)
from ._ops.join import composite  # noqa: E402
from ._ops.math import (  # noqa: E402
    bitwise_and,
    bitwise_not,
    bitwise_or,
    bitwise_xor,
    left_shift,
    negative,
    power,
    right_shift,
)
