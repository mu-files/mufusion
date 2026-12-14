# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 mu-files
"""Array handle: concrete ndarray buffer and/or lazy engine graph node."""

from __future__ import annotations

import operator
from inspect import isclass
from math import prod
from typing import Any, Iterator, NoReturn, Optional, Sequence, Tuple

import numpy as np
from numpy.lib.stride_tricks import as_strided
from numpy.typing import DTypeLike

from ._engines import ops as catalog
from ._engines.build import OpNode
from ._engines.ops import CatalogOp, Op
from ._locks import lock_buffer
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


class NotImplementedAttributeError(NotImplementedError, AttributeError):
    """A public name that NumPy or ``np.ndarray`` has and mufusion does not.

    It is a ``NotImplementedError``, as every limit of mufusion is, and an
    ``AttributeError``, so ``hasattr`` is false for the name and
    ``getattr(lib, name, default)`` gives the default.
    """


# The public names of NumPy and of ``np.ndarray``. Reaching one of them that
# mufusion lacks raises ``NotImplementedAttributeError``.
_NUMPY_NAMES = frozenset(name for name in dir(np) if not name.startswith("_"))
_NDARRAY_NAMES = frozenset(name for name in dir(np.ndarray) if not name.startswith("_"))


def _missing_name(name: str, *, module: bool) -> AttributeError:
    """The error for a name that ``mufusion`` (``module``) or ``mu.Array``
    lacks: ``NotImplementedAttributeError`` where NumPy or ``np.ndarray``
    has the name, and Python's own ``AttributeError`` otherwise."""
    if module:
        numpy_names, owner, numpy_owner = _NUMPY_NAMES, "mufusion", "NumPy"
        plain = f"module 'mufusion' has no attribute {name!r}"
    else:
        numpy_names, owner, numpy_owner = _NDARRAY_NAMES, "mu.Array", "np.ndarray"
        plain = f"'Array' object has no attribute {name!r}"
    if name in numpy_names:
        error: AttributeError = NotImplementedAttributeError(
            f"{owner} has no {name!r}, which {numpy_owner} has; it is not implemented"
        )
    else:
        error = AttributeError(plain)
    error.name = name
    return error


def _holds_array(value: Any) -> bool:
    """Whether ``value`` is an Array, or a list or tuple that holds one."""
    if isinstance(value, Array):
        return True
    return isinstance(value, (list, tuple)) and any(_holds_array(v) for v in value)


def _array_values_error(name: str) -> NotImplementedError:
    """The error for an Array as ``name``, a parameter that takes values."""
    return NotImplementedError(
        f"{name} takes values, such as a number, a list or an ndarray, not a "
        "mu.Array; convert the array with np.asarray"
    )


def _realize_first_error(call: str, instead: str) -> NotImplementedError:
    """The error for ``call``, a conversion of an Array to a Python value,
    which would compute the array. mu computes only when the caller asks,
    with ``realize()``; ``instead`` is the same call on its result."""
    return NotImplementedError(
        f"{call} would compute a mu.Array, which mu does only in realize(); "
        f"use {instead}"
    )


def _values_only(value: Any, name: str) -> None:
    """Raise ``NotImplementedError`` naming ``name`` where ``value``, a
    parameter mu reads as values when it builds a node, such as a table, a
    count or a constant operand, is an Array or a list or tuple that holds
    one. Such a parameter takes numbers, lists and ndarrays. The caller
    converts an Array with ``np.asarray``, so that whatever computing that
    takes happens in the caller's code, where it can be seen."""
    if isinstance(value, Array):
        raise _array_values_error(name)
    if _holds_array(value):
        raise NotImplementedError(
            f"{name} is a list that holds a mu.Array; combine arrays with mu.stack, "
            "or convert each with np.asarray"
        )


def _constant_operands(name: str, *operands: Any) -> None:
    """Raise ``NotImplementedError`` where an operand of the op ``name``
    that is not an Array is a list or tuple that holds one, as
    ``_values_only`` says. An Array operand is an input of the op."""
    for operand in operands:
        if not isinstance(operand, Array):
            _values_only(operand, f"the operand of {name}")


def _stand_in(operand: Any) -> Any:
    """``operand`` as NumPy reads its dtype, holding one sample: an Array or
    an array-like is a 0-d array of its dtype, and a scalar stays itself,
    since NumPy reads a Python number's value (300 does not fit uint8)."""
    if isinstance(operand, Array):
        return np.zeros((), operand.dtype)
    if isinstance(operand, (np.ndarray, list, tuple)):
        return np.zeros((), np.asarray(operand).dtype)
    return operand


def _numpy_shape(array: "Array", other: Any) -> Tuple[int, ...]:
    """The shape ``array`` and ``other`` broadcast to, or NumPy's
    ``ValueError`` where they do not."""
    other_shape = other.shape if isinstance(other, Array) else np.shape(other)
    return np.broadcast_shapes(array.shape, other_shape)


def _locks_with(locks: Tuple[Any, ...], arr: np.ndarray) -> Tuple[Any, ...]:
    """``locks`` and a lock that keeps ``arr``, a caller's ndarray an Array
    reads, read-only while the Array holds it."""
    lock = lock_buffer(arr)
    return locks if lock is None else (*locks, lock)


# The default of an argument whose absence NumPy tells apart from None.
_MISSING = object()


def _with_meta(array: "Array", meta: ArrayMeta) -> "Array":
    """The same buffer or node as ``array``, presented with ``meta``.

    ``meta`` must describe the same buffer (same ``buffer_shape`` and dtype).
    """
    out = object.__new__(Array)
    out._take_fields(array, meta)
    return out


def _host_array(
    meta: ArrayMeta, data: np.ndarray, locks: Tuple[Any, ...] = ()
) -> "Array":
    """An Array of ``data``, a buffer on the host that ``meta`` describes,
    with no node. ``data`` and every ndarray along its ``.base`` become
    read-only, as every buffer an Array reads is. ``locks`` are the locks
    of the caller's ndarrays that ``data`` reads, as ``Array._locks`` holds
    them."""
    out = object.__new__(Array)
    out._meta = meta
    out._data = _seal_ndarray(data)
    out._node = None
    out._locks = locks
    return out


def _empty_array(meta: ArrayMeta) -> "Array":
    """A source Array described by ``meta``, which has no elements.

    An empty array is never a node and never reaches an engine; its result
    is this empty buffer.
    """
    return _host_array(meta, np.empty(meta.buffer_shape, meta.dtype))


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
    buffer as the new shape without a copy. A reshape of a lazy reshape
    reads that reshape's input instead, where the result's meta is the
    same either way, so a chain of them, as indexing every axis of an
    array builds, is one node, or none where the result is that input. A
    reshape that leaves the engine's desc of the buffer as it was, such as
    ``(1, N)`` to ``(N,)`` or ``(1, 1)`` to ``()``, is the same node
    presented with the new meta.
    """
    from types import MappingProxyType

    if tuple(shape) == array.shape:
        return array
    meta = reshaped_meta(array.meta, shape, channel_axis)
    while (
        array._data is None
        and array._node is not None
        and array._node.op is Op.reshape
        and reshaped_meta(array._node.inputs[0].meta, shape, channel_axis) == meta
    ):
        array = array._node.inputs[0]
    if array.meta == meta:
        return array
    if array._data is not None:
        return _host_array(
            meta, np.reshape(array._data, meta.buffer_shape), array._locks
        )
    if meta.wire_desc == array.meta.wire_desc:
        return _with_meta(array, meta)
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

    An Array reads the ndarray it is made from where it is, when it is
    realized, so that ndarray, and every ndarray along its ``.base``, is
    read-only for as long as an Array can read it: a write to it raises
    rather than change a result. Once no Array can read it, as when the
    names of the Array and of every array computed from it are gone, it
    is writable again. ``realize()`` caches pixels on this handle.

    An Array is never written. An in-place operator, such as ``x += y``,
    gives a new array, ``x + y`` cast to ``x``'s dtype as NumPy casts it,
    and binds the name ``x`` to it, so another name for the old array keeps
    its values, where in NumPy it sees the change. Item assignment,
    ``x[key] = value``, raises ``NotImplementedError``.

    mu computes only when the caller asks for values: with ``realize()``,
    or by handing the array to NumPy, as ``np.asarray(x)`` does. A
    conversion to a Python value, which would compute the array, raises
    ``NotImplementedError`` naming the same call on ``x.realize()``:
    ``float(x)``, ``int(x)``, ``complex(x)``, ``bool(x)``, an ``if`` or a
    ``while`` on ``x``, ``operator.index(x)``, ``x.item()``,
    ``format(x, spec)`` and ``value in x``. So ``if y[0, 0, 0] > 0:`` is
    written ``if y[0, 0, 0].realize() > 0:``, which shows where the graph
    runs. Where NumPy refuses the conversion for the array's shape or
    dtype, mu raises NumPy's error.

    A zero-dimensional Array, of shape ``()``, holds one sample. mu gives
    one where NumPy gives a scalar: from indexing every axis with an int,
    ``x[i, j, k]``, and from an op whose array operands are all
    zero-dimensional. Its dtype and value are those of NumPy's scalar, and
    as an operand it promotes as an array of its dtype, as a NumPy scalar
    does.
    """

    # ``_locks`` holds a lock for each caller's ndarray the Array reads
    # without a node, which keeps that ndarray read-only while the Array
    # lives (``mufusion/_locks.py``).
    __slots__ = ("_meta", "_data", "_node", "_locks")

    # Unhashable, as an ndarray is: ``==`` compares samples, not handles.
    __hash__ = None  # type: ignore[assignment]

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
        is the meta's own: a 1D meta accepts ``(N,)`` or ``(1, N)``, and a
        zero-dimensional one ``()`` or ``(1, 1)``.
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
            locks = _locks_with((), arr)
            if tuple(arr.shape) != _meta.buffer_shape:
                if not (_meta.ndim <= 1 and tuple(arr.shape) == _meta.shape):
                    raise ValueError(
                        f"buffer shape {tuple(arr.shape)} does not match "
                        f"{_meta.buffer_shape}"
                    )
                arr = arr.reshape(_meta.buffer_shape)
            self._meta = _meta
            self._data = arr
            self._node = None
            self._locks = locks
            return
        if data is not None:
            if _node is not None:
                raise ValueError("source Array cannot also have an op node")
            _values_only(data, "an array argument")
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
                self._locks = _locks_with(self._locks, arr)
                return
            if origin is not None:
                row, col = int(origin[0]), int(origin[1])
                meta = meta.copy(
                    origin=(row, col),
                    canvas=(col, row, meta.width, meta.height),
                )
            # The caller's array is locked before it is reshaped or copied:
            # the .base of a reshape skips any view between it and the
            # buffer, so a lock of the reshape would leave the caller's view
            # writable.
            locks = _locks_with((), arr)
            # A 1D (N,) ndarray is bound as one row, and a zero-dimensional
            # one as one row of one column. Adding leading axes of length 1
            # is always a view, so this never copies.
            if meta.ndim <= 1:
                arr = arr.reshape(meta.buffer_shape)
            engine = get_default_engine()
            if not engine.is_bindable(arr, meta.channel_axis):
                source = engine.bound_source(arr, meta.channel_axis)
                if source is not None:
                    self._take_fields(source, meta)
                    self._locks = (*source._locks, *locks)
                    return
                # "A" copies a misaligned array too. A one-row array can be
                # C-contiguous and still start on a byte that is not a
                # multiple of its item size. The copy is mu's own, and stays
                # read-only.
                arr = _seal_ndarray(np.require(arr, requirements=["C", "A"]))
            self._meta = meta
            self._data = arr
            self._node = None
            self._locks = locks
        elif _meta is not None:
            if origin is not None:
                raise ValueError("origin= is only valid for source Arrays")
            self._meta = _meta
            self._data = None
            self._node = _node
            self._locks = ()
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
        self._locks = other._locks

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
    def size(self) -> int:
        """The number of samples, as ``ndarray.size``."""
        return self._meta.size

    @property
    def meta(self) -> ArrayMeta:
        return self._meta

    def __getattr__(self, name: str) -> Any:
        # Python calls this only when the ordinary lookup fails, so a name
        # the class has costs nothing more.
        raise _missing_name(name, module=False)

    def _shape_stand_in(self) -> np.ndarray:
        """An ndarray of this array's shape and dtype that holds one
        sample, for NumPy to raise its own error for a call it rejects by
        the shape or the dtype alone."""
        return np.broadcast_to(np.zeros((), self.dtype), self.shape)

    def __len__(self) -> int:
        """The length of the first axis, as ``len`` of an ndarray. A
        zero-dimensional array raises NumPy's ``TypeError``."""
        return len(self._shape_stand_in())

    def __iter__(self) -> Iterator["Array"]:
        """Each index of the first axis, ``self[0]``, ``self[1]``, …, as
        iterating an ndarray gives. A zero-dimensional array raises
        NumPy's ``TypeError``."""
        if self.ndim == 0:
            iter(self._shape_stand_in())
        return (self[index] for index in range(self.shape[0]))

    # A conversion to a Python value, which NumPy gives from the samples,
    # raises NotImplementedError naming the same call on realize()'s
    # result, so that the caller sees where the graph runs. It first calls
    # the conversion on a stand-in of this shape and dtype, so a call NumPy
    # refuses raises NumPy's own error.

    def __float__(self) -> NoReturn:
        """Raises ``NotImplementedError`` naming ``float(x.realize())``. A
        shape other than ``()`` raises NumPy's ``TypeError``."""
        float(self._shape_stand_in())
        raise _realize_first_error("float(x)", "float(x.realize())")

    def __int__(self) -> NoReturn:
        """Raises ``NotImplementedError`` naming ``int(x.realize())``. A
        shape other than ``()`` raises NumPy's ``TypeError``."""
        int(self._shape_stand_in())
        raise _realize_first_error("int(x)", "int(x.realize())")

    def __complex__(self) -> NoReturn:
        """Raises ``NotImplementedError`` naming ``complex(x.realize())``.
        A shape other than ``()`` raises NumPy's ``TypeError``."""
        complex(self._shape_stand_in())
        raise _realize_first_error("complex(x)", "complex(x.realize())")

    def __index__(self) -> NoReturn:
        """Raises ``NotImplementedError`` naming
        ``operator.index(x.realize())``, for the array as an index or a
        count. A float dtype, or a shape other than ``()``, raises NumPy's
        ``TypeError``."""
        operator.index(self._shape_stand_in())
        raise _realize_first_error(
            "operator.index(x), as an index or a count takes it,",
            "operator.index(x.realize())",
        )

    def item(self, *args: Any) -> NoReturn:
        """Raises ``NotImplementedError`` naming ``x.realize().item()``.
        Arguments ``ndarray.item`` refuses for this shape raise NumPy's
        error."""
        for arg in args:
            _values_only(arg, "an index of item")
        self._shape_stand_in().item(*args)
        shown = ", ".join(repr(arg) for arg in args)
        raise _realize_first_error(f"x.item({shown})", f"x.realize().item({shown})")

    def __format__(self, format_spec: str) -> str:
        """An empty ``format_spec`` gives ``str`` of the handle, as for any
        object. Any other raises ``NotImplementedError`` naming
        ``format(x.realize(), format_spec)``, and a spec NumPy refuses for
        this shape raises NumPy's error."""
        if not format_spec:
            return str(self)
        format(self._shape_stand_in(), format_spec)
        raise _realize_first_error(
            f"format(x, {format_spec!r})", f"format(x.realize(), {format_spec!r})"
        )

    def __bool__(self) -> NoReturn:
        """Raises ``NotImplementedError`` naming ``bool(x.realize())``, for
        ``bool(x)`` and for an ``if`` or a ``while`` on ``x``. More samples
        than one raise NumPy's ``ValueError``. Without this method Python
        would take the truth from ``__len__``."""
        bool(self._shape_stand_in())
        raise _realize_first_error(
            "bool(x), or an if or a while on x,", "bool(x.realize())"
        )

    def __eq__(self, other: Any) -> "Array":  # type: ignore[override]
        return _compare(catalog.equal, operator.eq, self, other)

    def __ne__(self, other: Any) -> "Array":  # type: ignore[override]
        return _compare(catalog.not_equal, operator.ne, self, other)

    def __lt__(self, other: Any) -> "Array":
        return _compare(catalog.less, operator.lt, self, other)

    def __le__(self, other: Any) -> "Array":
        return _compare(catalog.less_equal, operator.le, self, other)

    def __gt__(self, other: Any) -> "Array":
        return _compare(catalog.greater, operator.gt, self, other)

    def __ge__(self, other: Any) -> "Array":
        return _compare(catalog.greater_equal, operator.ge, self, other)

    def __contains__(self, value: Any) -> NoReturn:
        """Raises ``NotImplementedError`` naming ``value in x.realize()``,
        since ``in`` compares the samples. A value whose shape does not
        broadcast with this array's raises NumPy's ``ValueError``. Without
        this method Python would compare each ``x[i]`` with ``value``."""
        if isinstance(value, Array):
            shape, value = value.shape, np.zeros((1,) * value.ndim, value.dtype)
        else:
            _values_only(value, "the value of in")
            shape = np.shape(value)
        # NumPy's in compares with ==. Its error for shapes that do not
        # broadcast comes from broadcast_shapes, and its error for a value it
        # cannot compare with this dtype, such as 2**70 with bool, from a
        # compare with one sample, so no sample of the array is compared.
        # That compare's warnings, such as an overflow casting 1e300 to
        # float16, are not the caller's, since no sample is compared.
        np.broadcast_shapes(self.shape, shape)
        with np.errstate(all="ignore"):
            value in np.zeros((1,) * self.ndim, self.dtype)
        raise _realize_first_error("value in x", "value in x.realize()")

    def _arithmetic(
        self,
        array_op: CatalogOp,
        other: ArithmeticOperand,
        reverse: bool = False,
        dtype: DTypeLike | None = None,
    ) -> "Array":
        """The op ``array_op`` of ``self`` and ``other``. ``reverse`` puts
        ``other`` first.

        The result dtype is NumPy's, with float32 where NumPy writes
        float64: a Python int keeps the array's dtype and a Python float
        makes an integer array float32, and a NumPy scalar or an array
        constant promotes by its dtype. A Python int outside an unsigned
        array's range raises OverflowError, as in NumPy. ``dtype`` is
        NumPy's ``dtype=``: the result dtype, with a constant cast to it
        as NumPy casts it. A constant is an Array of the result dtype, a
        source the node reads as its other input, so one value is a
        one-pixel array; the op reads the array as it is, not cast first.
        A constant ndarray of at most 64 bytes is copied, and a larger one
        is read-only while the node can read it (``_constant_array``).
        Integer results saturate instead of wrapping.
        """
        _constant_operands(array_op.meta.name, other)
        constant = other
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
            if not isinstance(other, Array):
                other = _constant_array(other, np.asarray(other))
            first, second = (other, self) if reverse else (self, other)
            return _elementwise(array_op, first, second)
        if not isinstance(other, Array):
            const = np.asarray(other)
            if const.dtype.kind not in "biuf":
                raise TypeError(
                    f"{array_op.meta.name}: expected a number, an array of numbers, or an Array, "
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
                except NotImplementedError:
                    raise NotImplementedError(
                        f"{array_op.meta.name} of a {self.dtype.name} array and a "
                        f"{const.dtype.name} constant is {dtype.name} in NumPy, which "
                        "mufusion does not store; give the constant the array's "
                        f"dtype, such as np.asarray(values, dtype=np.{self.dtype.name}), "
                        "or pass a Python number"
                    ) from None
            channel_axis = (
                self.meta.channel_axis if const.ndim == self.meta.ndim else None
            )
            # A constant past the dtype's range is inf, as NumPy's cast
            # gives, with no warning: where mu computes in float32 and NumPy
            # in float64, NumPy's result does not overflow.
            with np.errstate(over="ignore"):
                const = np.asarray(const, dtype=dtype)
            other = _constant_array(constant, const, channel_axis)
        first, second = (other, self) if reverse else (self, other)
        return _elementwise(array_op, first, second, requested)

    def __neg__(self) -> "Array":
        return negative(self)

    def __pos__(self) -> "Array":
        """This array: it is never written, so it serves as NumPy's copy.
        A bool array raises NumPy's ``TypeError``, as ``np.positive`` does."""
        np.positive(np.zeros((), self.dtype))
        return self

    def __abs__(self) -> "Array":
        return absolute(self)

    def __add__(self, other: ArithmeticOperand) -> "Array":
        return self._arithmetic(catalog.add, other)

    def __radd__(self, other: ArithmeticOperand) -> "Array":
        return self._arithmetic(catalog.add, other, reverse=True)

    def __sub__(self, other: ArithmeticOperand) -> "Array":
        return self._arithmetic(catalog.subtract, other)

    def __rsub__(self, other: ArithmeticOperand) -> "Array":
        return self._arithmetic(catalog.subtract, other, reverse=True)

    def __mul__(self, other: ArithmeticOperand) -> "Array":
        return self._arithmetic(catalog.multiply, other)

    def __rmul__(self, other: ArithmeticOperand) -> "Array":
        return self._arithmetic(catalog.multiply, other, reverse=True)

    def __truediv__(self, other: ArithmeticOperand) -> "Array":
        return self._arithmetic(catalog.divide, other)

    def __rtruediv__(self, other: ArithmeticOperand) -> "Array":
        return self._arithmetic(catalog.divide, other, reverse=True)

    def __floordiv__(self, other: ArithmeticOperand) -> "Array":
        return self._arithmetic(catalog.floor_divide, other)

    def __rfloordiv__(self, other: ArithmeticOperand) -> "Array":
        return self._arithmetic(catalog.floor_divide, other, reverse=True)

    def __mod__(self, other: ArithmeticOperand) -> "Array":
        return remainder(self, other)

    def __rmod__(self, other: ArithmeticOperand) -> "Array":
        return remainder(other, self)

    def __divmod__(self, other: ArithmeticOperand) -> Tuple["Array", "Array"]:
        return self // other, self % other

    def __rdivmod__(self, other: ArithmeticOperand) -> Tuple["Array", "Array"]:
        return self.__rfloordiv__(other), self.__rmod__(other)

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

    def _in_place(self, ufunc: np.ufunc, operation: Any, other: Any) -> "Array":
        """``operation(self, other)`` cast to this array's dtype: the result
        of NumPy's ``ufunc(self, other, out=self)``, as a new array.

        Where NumPy refuses, the error is NumPy's own, from ``ufunc`` on
        one-sample stand-ins: a result that does not cast to this dtype
        under the same-kind rule, and then ``other`` broadcasting this array
        to a larger shape. An integer result saturates, as ``astype`` does.
        """
        _constant_operands(ufunc.__name__, other)
        with np.errstate(all="ignore"):
            ufunc(
                np.zeros((), self.dtype),
                _stand_in(other),
                out=np.zeros((), self.dtype),
            )
        shape = _numpy_shape(self, other)
        if shape != self.shape:
            raise ValueError(
                f"non-broadcastable output operand with shape {self.shape} doesn't "
                f"match the broadcast shape {shape}"
            )
        return operation(self, other).astype(self.dtype)

    def __iadd__(self, other: ArithmeticOperand) -> "Array":
        return self._in_place(np.add, operator.add, other)

    def __isub__(self, other: ArithmeticOperand) -> "Array":
        return self._in_place(np.subtract, operator.sub, other)

    def __imul__(self, other: ArithmeticOperand) -> "Array":
        return self._in_place(np.multiply, operator.mul, other)

    def __itruediv__(self, other: ArithmeticOperand) -> "Array":
        return self._in_place(np.true_divide, operator.truediv, other)

    def __ifloordiv__(self, other: ArithmeticOperand) -> "Array":
        return self._in_place(np.floor_divide, operator.floordiv, other)

    def __imod__(self, other: ArithmeticOperand) -> "Array":
        return self._in_place(np.remainder, operator.mod, other)

    def __ipow__(self, other: Any) -> "Array":
        return self._in_place(np.power, operator.pow, other)

    def __iand__(self, other: ArrayLike | int) -> "Array":
        return self._in_place(np.bitwise_and, operator.and_, other)

    def __ior__(self, other: ArrayLike | int) -> "Array":
        return self._in_place(np.bitwise_or, operator.or_, other)

    def __ixor__(self, other: ArrayLike | int) -> "Array":
        return self._in_place(np.bitwise_xor, operator.xor, other)

    def __ilshift__(self, other: ArrayLike | int) -> "Array":
        return self._in_place(np.left_shift, operator.lshift, other)

    def __irshift__(self, other: ArrayLike | int) -> "Array":
        return self._in_place(np.right_shift, operator.rshift, other)

    def __imatmul__(self, other: ArrayLike | Sequence[Any]) -> "Array":
        """``self @ other`` cast to this array's dtype, as NumPy's
        ``np.matmul(self, other, out=self)``. NumPy's error, from 1x1
        stand-ins, where the result does not cast to this dtype under the
        same-kind rule, and its ``ValueError`` where the result has
        another shape."""
        _constant_operands("matmul", other)
        other_dtype = (
            other.dtype if isinstance(other, Array) else np.asarray(other).dtype
        )
        np.matmul(
            np.zeros((1, 1), self.dtype),
            np.zeros((1, 1), other_dtype),
            out=np.zeros((1, 1), self.dtype),
        )
        result = matmul(self, other)
        if result.shape != self.shape:
            raise ValueError(
                f"matmul: the output operand has shape {self.shape}, and the "
                f"result has shape {result.shape}"
            )
        return result.astype(self.dtype)

    def window(
        self,
        region: slice | tuple[Any, ...] | None = None,
        *,
        left: int | None = None,
        top: int | None = None,
        width: int | None = None,
        height: int | None = None,
        mode: str = "crop_oob_valid",
    ) -> "Array":
        """A window into this array: the rect of ``left``, ``top``,
        ``width`` and ``height``, or the slice key ``region``, as
        ``x[region]`` takes it.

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
            if self._meta.ndim == 0:
                raise TypeError(
                    "a zero-dimensional array has no rows or columns for a window"
                )
            if self._meta.is_1d:
                raise TypeError(
                    "the window of a 1D array is a slice, not left, top, width, height"
                )
            window = _window_from_rect(left, top, width, height)
            return self._window_op(window, mode=mode)
        if any(v is not None for v in (left, top, width, height)):
            raise TypeError("cannot mix a slice region with left, top, width, height")
        stand_ins = _index_key_stand_ins(region)
        if stand_ins is not None:
            # NumPy raises its own error for a key it rejects by its shapes
            # and dtypes, which the stand-ins have.
            self._indexed_shape(stand_ins)
            raise _array_values_error("an index")
        if self._meta.ndim == 0:
            # Every key of a zero-dimensional array selects its one sample
            # or none: (), ..., None or a bool. NumPy indexes a stand-in, so
            # it raises its own error for any other key.
            shape = np.broadcast_to(np.zeros((), bool), ())[region].shape
            if prod(shape) == 0:
                return _empty_with_shape(self, shape)
            return _reshape_layout(self, shape)
        if self._meta.size == 0:
            return self._empty_window(region)
        try:
            return self._window_region(region, mode=mode)
        except _EmptySelection:
            return self._empty_window(region)
        except NotImplementedError:
            # A key this array cannot gather still gives NumPy's result
            # when that result is empty.
            if self._indexed_shape(region) is None:
                raise
            return self._empty_window(region)

    def _indexed_shape(self, region: Any) -> Optional[Tuple[int, ...]]:
        """The shape of NumPy's result of indexing this array with
        ``region`` when it is empty, else ``None``. NumPy indexes a
        stand-in of this array's shape, which holds one byte, so it raises
        what NumPy raises; only its result is allocated."""
        stand_in = np.broadcast_to(np.zeros((), bool), self.shape)
        shape = stand_in[region].shape
        return shape if prod(shape) == 0 else None

    def _empty_window(self, region: Any) -> "Array":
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

    def _window_region(self, region: Any, *, mode: str) -> "Array":
        """``window`` of an index key ``region``, when no axis is empty."""
        axes, new_axes = _expand_index_key(region, self._meta)
        source, axes, squeezed = _take_spatial_indices(self, axes)
        meta = source._meta
        if meta.is_1d:
            row = _reshape_layout(source, (1, meta.width))
            window = _window_from_slices(row._meta, slice(None), axes[0])
            windowed = row._window_op(window, mode=mode)
            shape = [windowed.meta.width]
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
            windowed = source._window_op(window, mode=mode)
            shape = list(windowed.shape)
        # The windowed array has every axis of the key that an int does not
        # drop, and each squeezed row or column as length 1.
        kept = [
            axis
            for axis, item in enumerate(axes)
            if isinstance(item, slice) or np.ndim(item) > 0
        ]
        shape = [size for size, axis in zip(shape, kept) if axis not in squeezed]
        for position in new_axes:
            shape.insert(position, 1)
        return _reshape_layout(windowed, tuple(shape))

    def _window_op(self, window: _Window, *, mode: str) -> "Array":
        """The ``window`` op for ``window``, or this array when it is all of it."""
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

        return _without_dropped_axes(mu.window(self, **attrs), window)

    def crop(
        self,
        region: slice | tuple[Any, ...] | None = None,
        *,
        left: int | None = None,
        top: int | None = None,
        width: int | None = None,
        height: int | None = None,
    ) -> "Array":
        """Hard window: same as ``window(..., mode="crop_oob_invalid")``."""
        return self.window(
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
        """NumPy's indexing: a hard crop of this array. An int for every
        axis gives a zero-dimensional array, where NumPy gives a scalar;
        ``x[i, j, k].realize().item()`` gives the number."""
        if key is None:
            # crop reads region=None as "no region given".
            key = (None,)
        return self.crop(key)

    def __setitem__(self, key: Any, value: Any) -> NoReturn:
        """Raises ``NotImplementedError``: an Array is a handle to an array
        it never writes. A key or a value NumPy rejects raises NumPy's
        error."""
        # NumPy assigns into a stand-in of this shape that holds one
        # sample, so its errors are its own and in its own order: the value
        # is checked before the key. It costs a store per selected sample.
        # An Array value is a stand-in too, and so is an Array in the key,
        # so neither is realized.
        target = as_strided(
            np.zeros(1, self.dtype),
            shape=self.shape,
            strides=(0,) * self.ndim,
            writeable=True,
        )
        if isinstance(value, Array):
            value = np.broadcast_to(np.zeros((), value.dtype), value.shape)
        if not isinstance(value, Array):
            _values_only(value, "an assigned value")
        stand_ins = _index_key_stand_ins(key)
        target[key if stand_ins is None else stand_ins] = value
        raise NotImplementedError(
            "item assignment is not supported: a mu.Array is a handle to an array "
            "it never writes; build the result with an op, such as mu.composite, "
            "or realize the array and assign into the ndarray"
        )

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
        """Numeric cast, as ``ndarray.astype``. ``255`` uint8 becomes
        ``255.0`` float32.

        A float becomes an integer truncated toward zero, as in NumPy. A
        value outside the integer dtype's range saturates to it, and NaN
        becomes 0, where NumPy wraps or gives a value that depends on the
        CPU: uint16 ``300`` becomes uint8 ``255``, where NumPy gives
        ``44``. A dtype mufusion does not store, such as int64 or
        float64, raises ``NotImplementedError``.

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
            return _host_array(
                self.meta.copy(dtype=dest), self._data.view(dest), self._locks
            )
        return mu.cast_dtype(self, dtype=dest.name)

    def view(self, dtype: Any = _MISSING, type: Any = _MISSING) -> "Array":
        """NumPy's ``view``: this array's samples, read as ``dtype``.

        ``x.view()`` and ``x.view(x.dtype)`` give a new handle to the same
        samples. A bool array read as ``uint8`` keeps every byte, as in
        NumPy, and so does a ``uint8`` array read as ``bool`` where the
        array has its pixels, as a source array does: the bool shares
        them. What an operation gives for a bool byte other than 0 or 1 is
        not specified. A computed ``uint8`` array read as ``bool``, another
        ``dtype``, and a ``type`` such as ``np.ndarray``, raise
        ``NotImplementedError``; ``x.realize().view(...)`` gives NumPy's
        result. An argument NumPy rejects raises NumPy's error.

        The window of a rect or a slice is ``window``.
        """
        given = {}
        if dtype is not _MISSING:
            given["dtype"] = dtype
        if type is not _MISSING:
            given["type"] = type
        # NumPy views a stand-in of this array's last axis, so it raises its
        # own error for an argument it rejects, such as a dtype whose size
        # does not divide the last axis.
        stand_in = np.empty((1,) * (self.ndim - 1) + self.shape[-1:], self.dtype)
        result = stand_in.view(**given)
        if "type" in given or (isclass(dtype) and issubclass(dtype, np.ndarray)):
            raise NotImplementedError(
                "mu.Array.view takes no type: an mu.Array is not an ndarray; "
                "x.realize() gives the ndarray"
            )
        if result.dtype == self.dtype:
            return _with_meta(self, self._meta)
        bool_and_uint8 = {np.dtype(np.bool_), np.dtype(np.uint8)}
        if self._data is not None and {self.dtype, result.dtype} == bool_and_uint8:
            return _host_array(
                self.meta.copy(dtype=result.dtype),
                self._data.view(result.dtype),
                self._locks,
            )
        if _is_bool(self.dtype) and result.dtype == np.dtype(np.uint8):
            # Temporary: a bitcast node replaces this once the engine has
            # one. Until then the bytes are kept only because cast_dtype
            # copies each bool byte, which test_array_numpy.py's
            # test_a_bool_array_viewed_as_uint8_keeps_every_byte checks.
            return self.astype(np.uint8)
        if self.dtype == np.dtype(np.uint8) and _is_bool(result.dtype):
            raise NotImplementedError(
                "view of a computed uint8 array as bool is not supported: the "
                "engine has no op that reads an array's bytes as another dtype; "
                "x.astype(bool) gives the same bools where each byte is 0 or 1"
            )
        raise NotImplementedError(
            f"view of a {self.dtype} array as {result.dtype} is not supported: "
            "mu.Array.view reads an array as its own dtype, bool as uint8, or "
            "a uint8 source array as bool; x.realize().view(dtype) gives "
            "NumPy's result"
        )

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
        _values_only(src_bits, "Array.convert_type's src_bits")
        _values_only(dst_bits, "Array.convert_type's dst_bits")
        _values_only(clip_max, "Array.convert_type's clip_max")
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
    _index_key_stand_ins,
    _take_spatial_indices,
    _Window,
    _window_from_rect,
    _window_from_slices,
    _without_dropped_axes,
)
from ._operands import (  # noqa: E402
    _compare,
    _constant_array,
    _elementwise,
    _is_bool,
    _operand_is_bool,
    _requested_dtype,
    _same_shape_binary,
)
from ._ops.axes import reshape, squeeze, swapaxes, transpose  # noqa: E402
from ._ops.color import matmul  # noqa: E402
from ._ops.geometry import (  # noqa: E402
    _repeated_axes,
    repeat,
    take,
    tile,
)
from ._ops.join import composite  # noqa: E402
from ._ops.math import (  # noqa: E402
    absolute,
    bitwise_and,
    bitwise_not,
    bitwise_or,
    bitwise_xor,
    left_shift,
    negative,
    power,
    remainder,
    right_shift,
)
