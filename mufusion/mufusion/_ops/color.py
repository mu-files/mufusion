# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 mu-files
"""``matmul`` and ``convert_colormodel``."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from numpy.typing import DTypeLike

from .._array import (
    Array,
    ArrayLike,
    _constant_operands,
    _reshape_layout,
    _values_only,
)
from .._engines import ops as catalog
from .._engines.build import emit
from .._meta import _meta_from_shape, supported_dtype
from .._operands import _is_bool
from ._catalog_doc import with_catalog_definition
from .axes import moveaxis
from .fill import _emit_fill

# The most input channels, and the most output channels, of a matmul.
_MATMUL_MAX_CHANNELS = 32

# NumPy's signature for matmul, quoted in its error messages.
_MATMUL_SIGNATURE = "(n?,k),(k,m?)->(n?,m?)"


@with_catalog_definition(catalog.matmul)
def matmul(
    x1: ArrayLike | Sequence[Any],
    x2: ArrayLike | Sequence[Any],
    *,
    dtype: DTypeLike | None = None,
    precision: str = "high",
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

    ``dtype`` is NumPy's: the result's dtype, where NumPy's casting rule
    allows it, and NumPy's error where it does not, as for a ``uint8``
    result of a float matrix.

    ``precision`` is a mu extension, ``"high"`` or ``"default"``.
    ``"high"``, the default here so that the result is NumPy's,
    computes in float32. ``"default"`` lets the engine multiply a
    ``uint8``, ``uint16`` or ``float16`` array at its own depth when the
    result has the array's dtype, which is faster and less precise; on
    the core engine a ``uint8`` result is within one code of the float32
    result, a ``uint16`` result within 13 codes, and a ``float16`` result
    within 0.002.

    The array and the matrix become the catalog op defined below, with
    no ``offset``, and ``precision`` set on it.
    """
    precision = _precision(precision)
    _constant_operands("matmul", x1, x2)
    if _matmul_array_is_second(x1, x2):
        return _matmul_matrix_first(_matmul_constant(x1, 0), x2, dtype, precision)
    array = x1 if isinstance(x1, Array) else Array(x1)
    return _matmul_array_first(array, _matmul_constant(x2, 1), dtype, precision)


_PRECISIONS = ("default", "high")


def _precision(precision: Any) -> str:
    """``precision`` checked against the catalog's names."""
    if not isinstance(precision, str):
        raise TypeError(f"precision must be a str, got {precision!r}")
    if precision not in _PRECISIONS:
        raise ValueError(
            f"precision must be one of {list(_PRECISIONS)}, got {precision!r}"
        )
    return precision


def _matmul_array_is_second(x1: Any, x2: Any) -> bool:
    """Whether ``x2`` is the array and ``x1`` the matrix in ``x1 @ x2``: an
    ``mu.Array`` ``x2`` beside an ``x1`` that is not one and has at most 2
    axes, as in ``M @ mu.Array(v)``. The matrix takes values, so an
    ``mu.Array`` in its place, as in ``rgb @ mu.Array(M)``, raises."""
    return isinstance(x2, Array) and not isinstance(x1, Array) and np.ndim(x1) <= 2


def _matmul_constant(operand: Any, index: int) -> np.ndarray:
    """``operand`` as the constant matrix of a matmul, where ``index`` is
    its position in ``x1 @ x2``."""
    _values_only(operand, "matmul's matrix")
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


def _matmul_array_first(
    array: "Array", matrix: np.ndarray, dtype: DTypeLike | None, precision: str
) -> "Array":
    """``array @ matrix``: each pixel's channels times ``matrix``, in
    NumPy's result dtype or ``dtype``."""
    meta = array.meta
    if meta.ndim == 0:
        raise ValueError(
            "matmul: Input operand 0 does not have enough dimensions "
            f"(has 0, gufunc core with signature {_MATMUL_SIGNATURE} requires 1)"
        )
    input_channels = array.shape[-1]
    if matrix.shape[0] != input_channels:
        raise ValueError(
            "matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc "
            f"signature {_MATMUL_SIGNATURE} (size {matrix.shape[0]} is different from "
            f"{input_channels})"
        )
    if meta.ndim == 1 and matrix.ndim == 1:
        raise NotImplementedError(
            "matmul of two 1D arrays is a sum over the array, which mu does not "
            "compute yet; use np.dot(x.realize(), matrix)"
        )
    columns = matrix.shape[1] if matrix.ndim == 2 else 1
    dtype = _matmul_result_dtype(array.dtype, matrix.dtype, dtype)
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
    attrs: dict[str, Any] = {"precision": precision}
    if dtype != array.dtype:
        attrs["dtype"] = dtype.name
    out = emit(
        catalog.matmul,
        pixels,
        matrix=[float(value) for value in matrix.reshape(-1)],
        columns=columns,
        **attrs,
    )
    return _reshape_layout(out, out_shape, out_channel_axis)


def _matmul_result_dtype(
    array_dtype: np.dtype, matrix_dtype: np.dtype, requested: DTypeLike | None = None
) -> np.dtype:
    """The dtype mu stores for an array of ``array_dtype`` times a matrix
    of ``matrix_dtype``, with NumPy's ``dtype=`` ``requested``: NumPy's,
    with float32 for float64. NumPy's own matmul of one-element stand-ins
    decides it, so a ``requested`` dtype NumPy's casting rule rejects
    raises NumPy's error."""
    if _is_bool(array_dtype):
        raise NotImplementedError(
            "matmul of a bool array is not supported; "
            "convert it with x.astype(np.uint8) or x.astype(np.float32)"
        )
    if requested is None:
        dtype = np.result_type(array_dtype, matrix_dtype)
    else:
        stand_ins = (np.zeros((1, 1), array_dtype), np.zeros((1, 1), matrix_dtype))
        dtype = np.matmul(*stand_ins, dtype=requested).dtype
    if dtype == np.float64:
        return np.dtype(np.float32)
    try:
        return supported_dtype(dtype)
    except NotImplementedError:
        raise NotImplementedError(
            f"matmul of a {array_dtype.name} array and a {matrix_dtype.name} matrix is "
            f"{dtype.name} in NumPy, which mufusion does not store; give the matrix "
            f"the array's dtype, such as np.asarray(matrix, dtype=np.{array_dtype.name}), "
            "or a float32 dtype"
        ) from None


def _matmul_matrix_first(
    matrix: np.ndarray, array: "Array", dtype: DTypeLike | None, precision: str
) -> "Array":
    """``matrix @ array``. NumPy sums over ``array``'s second-to-last axis,
    which is a spatial axis unless ``array`` is 1D, so only a 1D ``array``
    is supported: ``matrix @ v`` is ``v @ matrix.T``."""
    if array.meta.ndim == 0:
        raise ValueError(
            "matmul: Input operand 1 does not have enough dimensions "
            f"(has 0, gufunc core with signature {_MATMUL_SIGNATURE} requires 1)"
        )
    if array.meta.ndim != 1:
        raise NotImplementedError(
            f"matmul of a matrix and an array of shape {array.shape} is not supported: "
            "NumPy sums over the array's second-to-last axis, which is not its channels. "
            "Use array @ matrix.T, or np.matmul(matrix, x.realize())"
        )
    if matrix.ndim == 1:
        raise NotImplementedError(
            "matmul of two 1D arrays is a sum over the array, which mu does not "
            "compute yet; use np.dot(matrix, x.realize())"
        )
    if matrix.shape[1] != array.shape[0]:
        raise ValueError(
            "matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc "
            f"signature {_MATMUL_SIGNATURE} (size {array.shape[0]} is different from "
            f"{matrix.shape[1]})"
        )
    return _matmul_array_first(array, matrix.T, dtype, precision)


def _color_model_name(value: Any, key: str) -> str:
    """``value`` as the ``key`` model name, or the catalog's rejection."""
    specs = catalog.convert_colormodel.attr_specs
    allowed = next(spec["values"] for spec in specs if spec["key"] == key)
    if not isinstance(value, str):
        raise TypeError(f"attr {key!r} must be a str")
    if value not in allowed:
        raise ValueError(f"attr {key!r} must be one of {list(allowed)}, got {value!r}")
    return value


# The models whose channels are not all scaled as convert_type scales them:
# YUV and YCrCb center their chroma on each dtype's own delta, and HSV and
# HLS have a hue unit of their own in each dtype. A change of dtype within
# one of them is a convert_colormodel node.
_ENCODED_MODELS = ("YUV", "YCrCb", "HSV", "HLS")


@with_catalog_definition(catalog.convert_colormodel)
def convert_colormodel(
    src: ArrayLike,
    src_model: str,
    dst_model: str,
    dtype: DTypeLike | None = None,
    precision: str = "default",
) -> "Array":
    """Convert ``src`` from the color model ``src_model`` to ``dst_model``.

    ``mu.convert_colormodel(x, "RGB", "YCrCb")``. The names are ``RGB``,
    ``GRAY``, ``YUV``, ``YCrCb``, ``HSV``, and ``HLS``. The arguments
    are the attrs of the catalog op defined below, which gives each
    model's formulas, its ranges and how a result is rounded. ``dtype``
    is any dtype ``mu.Array`` stores, and a different one converts the
    value range as ``convert_type`` does, so
    ``mu.convert_colormodel(x, "RGB", "YCrCb", dtype=np.float32)`` of a
    ``uint8`` image is the formulas on ``x / 255``. An integer result
    rounds as ``np.rint`` does.

    OpenCV's ``cvtColor`` builds GRAY, YUV and YCrCb from the BT.601
    weights ``0.299, 0.587, 0.114``, where mu uses BT.709's, with the
    same offsets, ranges and rounding.

    ``precision`` is ``"default"`` or ``"high"``. With ``"default"``, on
    the core engine, a matrix model's ``uint8`` result is within one
    code of the exact value rounded, a ``uint16`` result within 13
    codes, and a ``float16`` result within 0.002. HSV and HLS run at the
    image's own depth there:

    - a ``uint8`` image, on a CPU with float16 arithmetic, in float16,
      within one code of the float32 result;
    - a ``uint16`` image, where the CPU has NEON, in integers: the hue in
      65536ths of a turn, the divides of the conversion to HSV or HLS in
      float32, and the conversion back to RGB in 15-bit fixed point;
    - a ``float16`` image, on a CPU with float16 arithmetic, in float16,
      of 11 significant bits, with the hue of the conversion back to RGB
      in 65536ths of a turn.

    A ``float32`` image, or a ``dtype`` other than ``src``'s, computes
    in float32 either way.

    ``uint8``, ``uint16``, ``float16``, and ``float32`` run. A bool
    raises ``NotImplementedError``. The same name on both sides with the
    same dtype returns ``src``, with no node. For RGB and GRAY the same
    name on both sides is ``src.convert_type(dtype)``; for YUV, YCrCb, HSV
    and HLS it is not, since ``convert_type`` would scale a chroma
    centered on 128 or a hue in half degrees as any other channel.
    """
    src_name = _color_model_name(src_model, "src_model")
    dst_name = _color_model_name(dst_model, "dst_model")
    array = src if isinstance(src, Array) else Array(src)
    out_dtype = array.dtype if dtype is None else supported_dtype(dtype)
    if _is_bool(array.dtype) or _is_bool(out_dtype):
        raise NotImplementedError(
            "convert_colormodel of a bool array is not supported; "
            "the dtypes are uint8, uint16, float16, and float32"
        )
    if src_name == dst_name and (
        out_dtype == array.dtype or src_name not in _ENCODED_MODELS
    ):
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
    attrs: dict[str, Any] = {"precision": _precision(precision)}
    if out_dtype != array.dtype:
        attrs["dtype"] = out_dtype.name
    return emit(
        catalog.convert_colormodel,
        array,
        src_model=src_name,
        dst_model=dst_name,
        **attrs,
    )


@with_catalog_definition(catalog.rgb_apply_hue_sat_map)
def rgb_apply_hue_sat_map(x: ArrayLike, /, **attrs: Any) -> "Array":
    """Apply a DNG HueSatMap of one value plane to ``x``.

    The keyword arguments are the attrs of the catalog op defined below.
    ``uint8``, ``uint16``, ``float16`` and ``float32`` images run, and
    ``dtype`` sets the result's.

    ``precision`` is ``"default"`` or ``"high"``. On the core engine,
    ``"high"``, and a ``float32`` image at either, runs in float32 on a
    table of float32 values. ``"default"`` trades precision for speed on
    16-bit images:

    - a ``uint16`` image, where the CPU has NEON, runs in integers: the
      table is held as 16-bit fixed-point offsets with up to 14 fraction
      bits, the hue in 65536ths of a turn, and S, V and the result in
      15-bit fixed point;
    - a ``float16`` image, on a CPU with float16 arithmetic, runs S, V,
      the table's blend and the result in float16, of 11 significant
      bits, on float16 table offsets, with the hue in 65536ths of a turn.

    A ``uint8`` image runs as ``uint16``, or as ``float32`` with an HSV
    side. How far a 16-bit result is from ``"high"``'s depends on the
    table: a table steep in hue turns a small difference in the hue into
    a larger one in the result.
    """
    return emit(catalog.rgb_apply_hue_sat_map, x, **attrs)


@with_catalog_definition(catalog.rgb_apply_hue_sat_val_map)
def rgb_apply_hue_sat_val_map(x: ArrayLike, /, **attrs: Any) -> "Array":
    """Apply a DNG HueSatMap or LookTable of two or more value planes to
    ``x``.

    The keyword arguments are the attrs of the catalog op defined below.
    ``uint8``, ``uint16``, ``float16`` and ``float32`` images run, and
    ``dtype`` sets the result's.

    ``precision`` is ``"default"`` or ``"high"``. On the core engine,
    ``"high"``, and a ``float32`` image at either, runs in float32 on a
    table of float32 values. ``"default"`` trades precision for speed on
    16-bit images:

    - a ``uint16`` image, where the CPU has NEON, runs in integers: the
      table is held as 16-bit fixed-point offsets with up to 14 fraction
      bits, the hue in 65536ths of a turn, and S, V and the result in
      15-bit fixed point;
    - a ``float16`` image, on a CPU with float16 arithmetic, runs S, V,
      the table's blend and the result in float16, of 11 significant
      bits, on float16 table offsets, with the hue in 65536ths of a turn.

    A ``uint8`` image runs as ``uint16``, or as ``float32`` with an HSV
    side. How far a 16-bit result is from ``"high"``'s depends on the
    table: a table steep in hue turns a small difference in the hue into
    a larger one in the result.
    """
    return emit(catalog.rgb_apply_hue_sat_val_map, x, **attrs)
