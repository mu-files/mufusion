# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 mu-files
"""``cfa_normalize_raw``, ``rgb_normalize_raw``, ``cfa_demosaic`` and
``map_polynomial``."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import DTypeLike

from .._array import Array, ArrayLike
from .._engines import ops as catalog
from .._engines.build import emit
from ._catalog_doc import with_catalog_definition

# The result dtypes the catalog defines for the two ops.
_RESULT_DTYPES = ("uint16", "float16", "float32")


def _normalize_raw(
    spec, x: ArrayLike, dtype: DTypeLike | None, attrs: dict[str, Any]
) -> Array:
    if dtype is not None:
        name = np.dtype(dtype).name
        if name not in _RESULT_DTYPES:
            raise TypeError(
                f"{spec.meta.name}: dtype must be uint16, float16 or float32, got {name}"
            )
        attrs["dtype"] = name
    return emit(spec, x, **attrs)


@with_catalog_definition(catalog.cfa_normalize_raw)
def cfa_normalize_raw(
    x: ArrayLike, /, *, dtype: DTypeLike | None = None, **attrs: Any
) -> Array:
    """Linearize a CFA or monochrome raw image ``x``.

    The other keyword arguments are the attrs of the catalog op defined
    below. ``uint16`` and ``float32`` images run, and ``dtype`` sets the
    result's: ``np.uint16``, ``np.float16`` or ``np.float32``, the
    default.

    ``precision`` is ``"default"`` or ``"high"``. On the core engine,
    ``"default"`` trades precision for speed on a ``uint16`` image with
    no deltas, no ``linearization_table`` and a black repeat of 1x1 or
    2x2:

    - a ``uint16`` result, where the CPU has NEON, runs in 16-bit fixed
      point where ``white - black`` has as many bits as ``white``, and is
      within 2 codes of the exact value;
    - a ``float16`` result, on a CPU with float16 arithmetic, runs in
      float16 arithmetic, of 11 significant bits, and is within
      3 * 2**-11 of its value from the exact one.

    With a ``linearization_table``, no deltas and a black repeat of 1x1,
    a ``uint16`` image reads one table per channel, of the results in
    ``dtype``.
    """
    return _normalize_raw(catalog.cfa_normalize_raw, x, dtype, attrs)


@with_catalog_definition(catalog.rgb_normalize_raw)
def rgb_normalize_raw(
    x: ArrayLike, /, *, dtype: DTypeLike | None = None, **attrs: Any
) -> Array:
    """Linearize a three-channel LinearRaw image ``x``.

    The other keyword arguments are the attrs of the catalog op defined
    below. ``uint16`` and ``float32`` images run, and ``dtype`` sets the
    result's: ``np.uint16``, ``np.float16`` or ``np.float32``, the
    default.

    ``precision`` is ``"default"`` or ``"high"``. On the core engine,
    ``"default"`` runs a ``uint16`` or ``float16`` result of a ``uint16``
    image with no deltas, no ``linearization_table`` and a black repeat
    of 1x1 at the depths ``cfa_normalize_raw`` gives. With a
    ``linearization_table``, no deltas and a black repeat of 1x1, a
    ``uint16`` image reads one table per channel, of the results in
    ``dtype``.
    """
    return _normalize_raw(catalog.rgb_normalize_raw, x, dtype, attrs)


@with_catalog_definition(catalog.cfa_demosaic)
def cfa_demosaic(x: ArrayLike, /, **attrs: Any) -> Array:
    """Demosaic the Bayer CFA ``x`` to RGB.

    The keyword arguments are the attrs of the catalog op defined below.
    ``uint16``, ``float16`` and ``float32`` images run, and a ``uint8``
    image runs as ``uint16``.

    On the core engine, a ``uint16`` image runs in 16-bit integer
    arithmetic. There ``bilinear`` and ``ea_fast`` take the mean of two
    or four codes as OpenCV's Bayer demosaics take it, with a half
    rounded up, and give OpenCV's result away from the edges. A
    ``float16`` image runs in float16 arithmetic, of 11 significant bits,
    on a CPU that has it.
    """
    return emit(catalog.cfa_demosaic, x, **attrs)


@with_catalog_definition(catalog.map_polynomial)
def map_polynomial(x: ArrayLike, /, **attrs: Any) -> Array:
    """Apply a DNG MapPolynomial to ``x``.

    The keyword arguments are the attrs of the catalog op defined below.
    ``uint16``, ``float16`` and ``float32`` images run.

    ``precision`` is ``"default"`` or ``"high"``. On the core engine,
    ``"high"``, and a ``float32`` image at either, evaluates the
    polynomial in float32. ``"default"`` trades precision for speed on
    16-bit images, in an area whose every pixel changes in all its
    samples at a column pitch of 1, on an image of one to four channels or
    with one coefficient set:

    - a ``uint16`` image, where the CPU has NEON, runs in 16-bit fixed
      point: x is read with 15 bits, and each set's coefficients and
      partial sums are held with the most fraction bits that hold them,
      15 where the magnitudes of its coefficients sum to less than 1, and
      at least 12. Where a set's magnitudes sum to about 8 or more, the
      image runs in float32;
    - a ``float16`` image, on a CPU with float16 arithmetic, runs in
      float16 arithmetic, of 11 significant bits.

    Other areas run in float32.
    """
    return emit(catalog.map_polynomial, x, **attrs)
