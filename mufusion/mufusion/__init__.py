# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 mu-files
"""mufusion — ``import mufusion as mu``.

A lazy image compute graph with a NumPy interface::

    import mufusion as mu

    x = mu.Array(cfa)
    x = mu.cfa_demosaic(x, cfa_pattern="RGGB")
    x = mu.clip(x @ M.T, 0, 1)
    out = x.realize()

Every op in ``_engines/catalog/ops.yaml`` is a callable here. The catalog
stores each op as data, and this module binds the callable. Engines are
pluggable backends that execute the graph; pipeline code calls ``mu.<op>``.
The modules under ``mufusion`` are private; this module is the public surface.
"""

from __future__ import annotations

# The array loads first: it holds the dtypes and reads the catalog. The
# catalog is data and imports neither the array nor the graph. The graph
# loads after it, and the names that follow from the op modules (pad, tile,
# take, matmul, …) are wrappers and must win over the catalog callables. isort would
# reverse that (I001 is ignored for this file).
import mufusion._array  # noqa: F401 — load the array before the graph
from mufusion._engines import ops as _catalog
from mufusion._engines.build import call_op
from mufusion._engines.graph import (
    EngineTiming,
    emit,
    get_engine_timing,
    set_default_engine,
    set_engine_timing,
)


def _bind_catalog_op(spec):
    """A public callable for one catalog record, whose keyword arguments
    are the op's attrs and whose docstring is the catalog's definition."""

    def _call(x, /, *more, **attrs):
        return call_op(spec, x, *more, **attrs)

    _call.__name__ = spec.meta.name
    _call.__qualname__ = spec.meta.name
    _call.__doc__ = spec.doc or None
    return _call


for _spec in _catalog.OPS_BY_OP.values():
    globals()[_spec.meta.name] = _bind_catalog_op(_spec)

from mufusion._array import Array, ArrayLike
from mufusion._meta import ArrayMeta
from mufusion._ops.axes import (
    expand_dims,
    flip,
    fliplr,
    flipud,
    moveaxis,
    permute_dims,
    reshape,
    rot90,
    squeeze,
    swapaxes,
    transpose,
)
from mufusion._ops.color import (
    convert_colormodel,
    matmul,
    rgb_apply_hue_sat_map,
    rgb_apply_hue_sat_val_map,
)
from mufusion._ops.fill import (
    arange,
    full,
    full_like,
    linspace,
    meshgrid,
    ones,
    ones_like,
    zeros,
    zeros_like,
)
from mufusion._ops.geometry import broadcast_to, pad, repeat, resize, take, tile
from mufusion._ops.join import composite, concatenate, dstack, hstack, stack, vstack
from mufusion._ops.math import (
    abs,
    absolute,
    acos,
    add,
    arccos,
    arcsin,
    arctan,
    arctan2,
    asin,
    atan,
    atan2,
    bitwise_and,
    bitwise_count,
    bitwise_invert,
    bitwise_left_shift,
    bitwise_not,
    bitwise_or,
    bitwise_right_shift,
    bitwise_xor,
    cbrt,
    ceil,
    clip,
    cos,
    divide,
    divmod,
    equal,
    exp,
    exp2,
    expm1,
    floor,
    floor_divide,
    fmod,
    greater,
    greater_equal,
    hypot,
    invert,
    left_shift,
    less,
    less_equal,
    log,
    log10,
    log1p,
    log2,
    logical_and,
    logical_not,
    logical_or,
    logical_xor,
    maximum,
    minimum,
    mod,
    multiply,
    negative,
    not_equal,
    pow,
    power,
    remainder,
    right_shift,
    rint,
    round,
    sin,
    sqrt,
    square,
    subtract,
    tan,
    trunc,
)
from mufusion._ops.raw import (
    cfa_demosaic,
    cfa_normalize_raw,
    map_polynomial,
    rgb_normalize_raw,
)
from mufusion._timing import PerfTimer


def __getattr__(name: str):
    # Python calls this only for a name the module does not have. A public
    # NumPy name raises an error that is both NotImplementedError and
    # AttributeError, so hasattr stays false for it.
    from mufusion._array import _missing_name

    raise _missing_name(name, module=True)


# The repr and the pickles of a public class name mufusion, not the private
# module it is defined in, so they stay valid when that module moves.
Array.__module__ = "mufusion"
ArrayMeta.__module__ = "mufusion"
EngineTiming.__module__ = "mufusion"
PerfTimer.__module__ = "mufusion"

# The core engine is the one this package installs. The graph names no
# engine; a caller passes another one to set_default_engine. Installing it
# here loads the native binary during import, after the catalog and Array
# exist.
from mufusion._engines.core import CoreEngine

set_default_engine(CoreEngine())

__all__ = [
    "Array",
    "ArrayLike",
    "ArrayMeta",
    "EngineTiming",
    "PerfTimer",
    "emit",
    "get_engine_timing",
    "set_engine_timing",
    "abs",
    "absolute",
    "acos",
    "add",
    "arange",
    "arccos",
    "arcsin",
    "arctan",
    "arctan2",
    "asin",
    "atan",
    "atan2",
    "bitwise_and",
    "bitwise_count",
    "bitwise_invert",
    "bitwise_left_shift",
    "bitwise_not",
    "bitwise_or",
    "bitwise_right_shift",
    "bitwise_xor",
    "cos",
    "divide",
    "divmod",
    "equal",
    "expand_dims",
    "exp",
    "exp2",
    "expm1",
    "flip",
    "fliplr",
    "flipud",
    "floor",
    "floor_divide",
    "fmod",
    "full",
    "full_like",
    "greater",
    "greater_equal",
    "linspace",
    "log",
    "log10",
    "log1p",
    "log2",
    "matmul",
    "meshgrid",
    "minimum",
    "mod",
    "moveaxis",
    "multiply",
    "negative",
    "not_equal",
    "ones",
    "ones_like",
    "pad",
    "permute_dims",
    "pow",
    "power",
    "remainder",
    "broadcast_to",
    "cbrt",
    "ceil",
    "cfa_demosaic",
    "cfa_normalize_raw",
    "clip",
    "composite",
    "concatenate",
    "convert_colormodel",
    "dstack",
    "hstack",
    "hypot",
    "invert",
    "left_shift",
    "less",
    "less_equal",
    "logical_and",
    "logical_not",
    "logical_or",
    "logical_xor",
    "map_polynomial",
    "maximum",
    "repeat",
    "reshape",
    "resize",
    "rgb_apply_hue_sat_map",
    "rgb_apply_hue_sat_val_map",
    "rgb_normalize_raw",
    "right_shift",
    "rint",
    "rot90",
    "round",
    "sin",
    "squeeze",
    "square",
    "sqrt",
    "stack",
    "subtract",
    "swapaxes",
    "take",
    "tan",
    "trunc",
    "tile",
    "transpose",
    "vstack",
    "zeros",
    "zeros_like",
]
__all__ += [name for name in _catalog.__all__ if name not in __all__]
