# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 mu-files
"""``matmul`` and ``convert_colormodel``."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from numpy.typing import DTypeLike

from .._array import Array, ArrayLike, _reshape_layout
from .._engines import ops as catalog
from .._engines.build import emit
from .._meta import _meta_from_shape, supported_dtype
from .._operands import _is_bool
from .axes import moveaxis
from .fill import _emit_fill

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
    integer result rounds to nearest, a half to even as ``np.rint``
    rounds, and saturates, where NumPy wraps. A bool array raises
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
    in float32. An integer result rounds to nearest, a half to even as
    ``np.rint`` rounds, and saturates. A float16 result is that float32 value rounded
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
