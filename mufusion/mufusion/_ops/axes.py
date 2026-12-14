# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 mu-files
"""Axis moves: ``rot90``, ``flip``, ``transpose``, ``moveaxis``,
``expand_dims``, ``squeeze`` and ``reshape``."""

from __future__ import annotations

import operator
from typing import Any, Optional, Tuple

import numpy as np
from numpy.lib.array_utils import normalize_axis_index, normalize_axis_tuple

from .._array import Array, ArrayLike, _empty_array, _reshape_layout, _values_only
from .._engines import ops as catalog
from .._engines.build import emit
from .._engines.ops import Op
from .._meta import _as_shape


def rot90(m: ArrayLike, k: int = 1, axes: Tuple[int, int] = (0, 1)) -> "Array":
    """Rotate by 90° ``k`` times, from the first of ``axes`` toward the
    second. Same arguments as ``numpy.rot90``.

    A half turn is a canvas-keeping flip. A quarter turn in the plane of the
    rows and the columns is ``orientation``, per channel on a CHW array. Any
    other quarter turn is a flip and a permutation.
    """
    _values_only(k, "mu.rot90's k")
    _values_only(axes, "mu.rot90's axes")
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

    ``axis=None`` flips every axis. A canvas-keeping window, so a later crop
    can still reach the parent.
    """
    _values_only(axis, "mu.flip's axis")
    m = Array(m)
    ndim = m.meta.ndim
    flipped = range(ndim) if axis is None else normalize_axis_tuple(axis, ndim)
    key = tuple(
        slice(None, None, -1) if position in flipped else slice(None)
        for position in range(ndim)
    )
    return m.window(key, mode="crop_oob_valid")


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
    _values_only(axes, "mu.transpose's axes")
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
    _values_only(axis1, "mu.swapaxes's axis1")
    _values_only(axis2, "mu.swapaxes's axis2")
    a = Array(a)
    first = normalize_axis_index(int(axis1), a.meta.ndim, "axis1")
    second = normalize_axis_index(int(axis2), a.meta.ndim, "axis2")
    order = list(range(a.meta.ndim))
    order[first], order[second] = order[second], order[first]
    return _permute(a, tuple(order))


def moveaxis(a: ArrayLike, source: Any, destination: Any) -> "Array":
    """Move axes to new positions. Same arguments as ``numpy.moveaxis``."""
    _values_only(source, "mu.moveaxis's source")
    _values_only(destination, "mu.moveaxis's destination")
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
    _values_only(axis, "mu.expand_dims's axis")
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
    result reads the same buffer. Squeezing every axis away gives a
    zero-dimensional array.
    """
    _values_only(axis, "mu.squeeze's axis")
    a = Array(a)
    if (
        a.meta.ndim == 0
        and axis is not None
        and not isinstance(axis, (tuple, list))
        and operator.index(axis) in (0, -1)
    ):
        # NumPy takes axis 0 or -1 of a zero-dimensional array as no axis.
        return a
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
    return _reshape_layout(a, shape)


def reshape(a: ArrayLike, /, shape: Any, order: str = "C") -> "Array":
    """The same samples as ``shape``, as ``np.reshape(a, shape)``.

    ``shape`` is an int or a sequence of ints, and one size may be ``-1``.
    A 3- or 4-axis result has its channels on the last axis. Only
    ``order="C"`` is supported.
    """
    _values_only(shape, "mu.reshape's shape")
    a = Array(a)
    if order != "C":
        raise NotImplementedError(
            f"reshape order {order!r} is not supported; use order='C'"
        )
    return _reshape_layout(a, _as_shape(shape, int(np.prod(a.shape))))
