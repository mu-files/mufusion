# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 mu-files
"""Build a lazy node from a catalog record.

The catalog stores an op's dtype rule, channel rule, and geometry name.
This module applies those rules when a node is built. It imports neither
the graph nor an engine. The array module imports this one while it is
still loading, so ``Array`` and the ops are imported when a function runs.
"""

from __future__ import annotations

import operator
from types import MappingProxyType
from typing import Any, Dict, Mapping, NamedTuple, Optional, Tuple

import numpy as np

from .._meta import _as_shape, _meta_from_shape, reshaped_meta, supported_dtype
from .ops import CatalogOp, Op, OpMeta


class OpNode(NamedTuple):
    """A catalog engine op applied to ``inputs``.

    ``op`` is the catalog op; the engine receives its integer value.
    ``attrs`` is ``None`` when the op has none. ``wire`` is the integer
    attrs and the values that are not integers, or ``None`` when the node
    has no attrs or was built without them resolved.
    """

    op: Op
    inputs: Tuple[Any, ...]
    attrs: Optional[Mapping[str, Any]]
    out_meta: Any
    wire: Optional[Tuple[Any, ...]] = None


# An array whose channels sit on axis 0 is a stack of frames. The node
# names those with the frame attrs; the catalog lists both.
_FRAME_ATTRS = {
    "dest_channels": "dest_frames",
    "dest_channels_source": "dest_frames_source",
    "src_channels": "src_frames",
    "channel_reps": "frame_reps",
    "channel_before": "frame_before",
    "channel_after": "frame_after",
}
_SCALAR_OPS = frozenset({"add_scalar", "sub_scalar", "mul_scalar", "div_scalar"})
_TAG_I32 = 0
_TAG_ENUM = 1
_TAG_DTYPE = 2
_TAG_SIDE = 3


def _engine_attr_dict(
    name: str, inputs: Tuple[Any, ...], attrs: Mapping[str, Any]
) -> Dict[str, Any]:
    """``attrs`` as the engine reads them.

    On an array whose channels are on axis 0, a channel attr is the frame
    attr of the same meaning. A scalar op with one value per frame says so.
    """
    if not inputs or inputs[0].meta.channel_axis != 0:
        return dict(attrs)
    lowered = {_FRAME_ATTRS.get(key, key): value for key, value in attrs.items()}
    if "frame_reps" in lowered:
        lowered["channel_reps"] = 1
    constants = attrs.get("constant_values")
    if name == "pad" and constants is not None and len(constants) == 6:
        lowered["constant_values"] = np.concatenate(
            [constants[:4], np.zeros(2, constants.dtype), constants[4:]]
        )
    if name in _SCALAR_OPS and len(attrs["value"]) > 1:
        lowered["per_frame"] = True
    return lowered


def resolve_wire(
    spec: CatalogOp, inputs: Tuple[Any, ...], attrs: Optional[Mapping[str, Any]]
) -> Optional[Tuple[Tuple[Tuple[int, int, int], ...], Tuple[Any, ...]]]:
    """The integers the wire carries for ``attrs``, and the other values.

    An integer attr is its catalog index, a tag, and the value: an ``i32``
    or a bool, an enum value's integer in the catalog, or ``dtype.num`` for
    ``dest_dtype`` and ``dtype``. A float, an array, or a free string is one of the
    values beside the integers, and the third number is its position there.
    ``None`` when the op has no attrs.
    """
    if not attrs:
        return None
    mapping = _engine_attr_dict(spec.meta.name, inputs, attrs)
    key_of = {item["key"]: index for index, item in enumerate(spec.attr_specs)}
    ints: list[Tuple[int, int, int]] = []
    sides: list[Any] = []
    for key, value in mapping.items():
        index = key_of[key]
        item = spec.attr_specs[index]
        typ = item["type"]
        if typ in ("i32", "bool"):
            ints.append((index, _TAG_I32, int(value)))
        elif typ == "string" and item.get("values"):
            ints.append((index, _TAG_ENUM, item["values"][value]))
        elif typ == "string" and key in ("dest_dtype", "dtype"):
            ints.append((index, _TAG_DTYPE, int(np.dtype(value).num)))
        else:
            ints.append((index, _TAG_SIDE, len(sides)))
            sides.append(value)
    return (tuple(ints), tuple(sides))


def _float_of(dtype: np.dtype) -> np.dtype:
    """``dtype`` when it is a float, and float32 when it is an integer or
    bool."""
    if dtype.kind == "f":
        return dtype
    return np.dtype(np.float32)


def _float_holding(dtype: np.dtype) -> np.dtype:
    """The narrowest float that holds every value of ``dtype`` exactly."""
    if dtype in (np.dtype(np.uint8), np.dtype(np.bool_)):
        return np.dtype(np.float16)
    return _float_of(dtype)


def out_dtype(
    spec: CatalogOp, x: Any, attrs: Optional[Mapping[str, Any]], *more: Any
) -> np.dtype:
    """The result dtype ``spec`` writes for ``x`` and the inputs ``more``
    after it.

    ``same`` is ``x``'s dtype. ``float_of_input`` is that dtype when it is a
    float, and float32 when it is an integer or bool, as NumPy's true division
    writes a float. ``float_holding_input`` is the narrowest float that
    holds every value of ``x`` exactly: bool and uint8 are float16, uint16
    is float32, and a float stays itself. ``promoted`` is NumPy's
    promotion of the dtypes of ``x`` and the next input, and
    ``float_of_promoted`` and ``float_holding_promoted`` apply the two
    float rules to it. ``dtype:<name>`` is that dtype. ``attr:<key>`` is
    the dtype named by that attr. ``attr:<key>|<rule>`` is that too when
    the attr is set, and ``<rule>`` otherwise.
    """
    rule = spec.dtype
    if rule.startswith("attr:") and "|" in rule:
        rule, default = rule.split("|", 1)
        if attrs is None or attrs.get(rule[5:]) is None:
            rule = default
    if rule == "same":
        return x.meta.dtype
    if rule == "float_of_input":
        return _float_of(x.meta.dtype)
    if rule == "float_holding_input":
        return _float_holding(x.meta.dtype)
    if rule in ("promoted", "float_of_promoted", "float_holding_promoted"):
        promoted = supported_dtype(np.result_type(x.meta.dtype, more[0].meta.dtype))
        if rule == "float_of_promoted":
            return _float_of(promoted)
        if rule == "float_holding_promoted":
            return _float_holding(promoted)
        return promoted
    if rule.startswith("attr:"):
        key = rule[5:]
        val = None if attrs is None else attrs.get(key)
        try:
            return supported_dtype(val)
        except ValueError as e:
            raise ValueError(f"attr {key!r}: {e}") from e
    if rule.startswith("dtype:"):
        return supported_dtype(rule[6:])
    raise ValueError(f"op {spec.meta.name!r}: unknown dtype rule {rule!r}")


def out_channels(spec: CatalogOp, x: Any, attrs: Optional[Mapping[str, Any]]) -> int:
    """The result channel count ``spec`` writes for ``x``.

    ``same`` is ``x``'s count. ``n:<count>`` is that count. ``attr:<key>``
    is the integer value of that attr.
    """
    rule = spec.channels
    if rule == "same":
        return x.meta.channels
    if rule.startswith("n:"):
        return int(rule[2:])
    if rule.startswith("attr:"):
        key = rule[5:]
        if attrs is None or key not in attrs:
            raise ValueError(f"attr {key!r}: missing")
        return int(attrs[key])
    raise ValueError(f"op {spec.meta.name!r}: unknown channel rule {rule!r}")


def _sample_box(origin: int, count: int, step: int) -> Tuple[int, int]:
    """Bounding box of ``count`` samples starting at ``origin`` with ``step``."""
    last = origin + (count - 1) * step
    start = min(origin, last)
    return start, abs(last - origin) + 1


def _reflected_canvas(
    canvas: Tuple[int, int, int, int],
    sample_col: int,
    sample_row: int,
    col_step: int,
    row_step: int,
    origin_col: int,
    origin_row: int,
) -> Tuple[int, int, int, int]:
    """Parent canvas in dest coordinates.

    Dest ``(0, 0)`` is the first sample. One dest step on an axis moves by
    that axis's source step, which is ±1.
    """

    def axis(
        parent_start: int,
        parent_len: int,
        sample: int,
        step: int,
        dest_origin: int,
    ) -> Tuple[int, int]:
        start, length = _sample_box((parent_start - sample) * step, parent_len, step)
        return dest_origin + start, length

    cx, cy, cw, ch = canvas
    x0, width = axis(cx, cw, sample_col, col_step, origin_col)
    y0, height = axis(cy, ch, sample_row, row_step, origin_row)
    return (x0, y0, width, height)


def _out_meta_view(x: Any, attrs: Dict[str, Any]) -> Any:
    """Geometry policy ``view``: H/W from attrs. Canvas stays in this array's system.

    View attrs ``left``/``top`` are dest-relative. The sample bounding box
    is checked in the shared canvas system (dest ``(0, 0)`` is ``origin``).
    ``width`` and ``height`` are sample counts. ``row_step`` and ``col_step``
    default to 1. A step of -1 keeps the parent canvas, reflected so dest
    +1 follows that step. A step whose absolute value is greater than 1
    puts the result on its own canvas at origin ``(0, 0)``.
    ``mode`` ``crop_oob_valid`` (the default) and ``crop_oob_invalid``
    give ``origin' = origin + (top, left)``, the first sample, and the
    parent's canvas. The result's ``oob_valid`` is the parent's for
    ``crop_oob_valid``, so a view of a NumPy slice never reads past the
    slice, and false for ``crop_oob_invalid``. ``crop_reset_canvas`` sets
    origin ``(0, 0)`` and starts a new canvas on the view rect, with
    nothing past it to read. The box must sit inside the parent's
    ``readable`` rect.
    """
    left, top = int(attrs["left"]), int(attrs["top"])
    width, height = int(attrs["width"]), int(attrs["height"])
    row_step = int(attrs.get("row_step", 1))
    col_step = int(attrs.get("col_step", 1))
    if width < 1 or height < 1:
        raise ValueError(
            f"view: invalid box top={top} left={left} width={width} height={height}"
        )
    if row_step == 0 or col_step == 0:
        raise ValueError(
            f"view: step must be non-zero, got row={row_step} col={col_step}"
        )
    rx, ry, rw, rh = x.meta.readable
    base_row, base_col = x.meta.origin
    box_left, box_width = _sample_box(left, width, col_step)
    box_top, box_height = _sample_box(top, height, row_step)
    shared_left = box_left + base_col
    shared_top = box_top + base_row
    if (
        shared_left < rx
        or shared_top < ry
        or shared_left + box_width > rx + rw
        or shared_top + box_height > ry + rh
    ):
        raise ValueError(
            f"view: box top={top} left={left} width={width} height={height} "
            f"row_step={row_step} col_step={col_step} "
            f"is outside the readable rect {(rx, ry, rw, rh)}"
        )
    decimated = abs(row_step) > 1 or abs(col_step) > 1
    reflected = row_step != 1 or col_step != 1
    first_row, first_col = base_row + top, base_col + left
    mode = attrs.get("mode", "crop_oob_valid")
    if decimated or mode == "crop_reset_canvas":
        origin = (0, 0)
        canvas = (0, 0, width, height)
        oob_valid = True
    else:
        oob_valid = mode == "crop_oob_valid" and x.meta.oob_valid
        origin = (first_row, first_col)
        if reflected:
            canvas = _reflected_canvas(
                x.meta.canvas,
                first_col,
                first_row,
                col_step,
                row_step,
                first_col,
                first_row,
            )
        else:
            canvas = x.meta.canvas
    channels = x.meta.channels
    if "src_channels" in attrs:
        src_channels = attrs["src_channels"]
        channels = len(src_channels)
        if any(not 0 <= int(value) < x.meta.channels for value in src_channels):
            raise IndexError(
                f"view: src_channels {list(src_channels)} has an index out of bounds "
                f"for {x.meta.channels} channel(s)"
            )
    frames = x.meta.frames
    if "src_frames" in attrs:
        src_frames = attrs["src_frames"]
        frames = len(src_frames)
        if any(not 0 <= int(value) < x.meta.frames for value in src_frames):
            raise IndexError(
                f"view: src_frames {list(src_frames)} has an index out of bounds "
                f"for {x.meta.frames} frame(s)"
            )
    return x.meta.with_size(
        height=height,
        width=width,
        channels=channels,
        frames=frames,
        origin=origin,
        canvas=canvas,
        oob_valid=oob_valid,
    )


def _raise_if_empty_grows(op_name: str, x: Any, result: Any) -> Any:
    """``result``, or raise when ``x`` is empty and ``result`` is not.

    An empty array is never sent to the engine. ``pad`` and ``resize`` are
    the ops whose geometry can replace a zero axis with a positive size.
    """
    if 0 in x.shape and 0 not in result.shape:
        raise NotImplementedError(
            f"op {op_name!r}: input 0 of shape {x.shape} is "
            f"empty and the result of shape {result.shape} is not"
        )
    return result


def _out_meta_pad(x: Any, attrs: Dict[str, Any]) -> Any:
    """Geometry policy ``pad``: grow H/W, and channels or frames when those
    attrs are set.

    Dest ``(left, top)`` is src ``(0, 0)``. The result is an image of its
    own: origin ``(0, 0)`` and a canvas that is the padded array.
    """
    top = int(attrs["top"])
    bottom = int(attrs["bottom"])
    left = int(attrs["left"])
    right = int(attrs["right"])
    channel_before = int(attrs.get("channel_before", 0))
    channel_after = int(attrs.get("channel_after", 0))
    frame_before = int(attrs.get("frame_before", 0))
    frame_after = int(attrs.get("frame_after", 0))
    sides = [
        top,
        bottom,
        left,
        right,
        channel_before,
        channel_after,
        frame_before,
        frame_after,
    ]
    if min(sides) < 0:
        raise ValueError(
            "pad: top/bottom/left/right/channel_before/channel_after/frame_before/"
            f"frame_after {sides} must be non-negative"
        )
    if (frame_before or frame_after) and x.meta.ndim != 4:
        raise ValueError(f"pad: a frame pad needs a 4-axis stack, got shape {x.shape}")
    mode = attrs.get("mode", "constant")
    if (
        (channel_before or channel_after)
        and mode != "constant"
        and x.meta.channel_axis != 0
    ):
        raise ValueError(
            f"pad: a channel pad requires mode 'constant' unless the channels are "
            f"on axis 0, got {mode!r}"
        )
    dest_h = x.meta.height + top + bottom
    dest_w = x.meta.width + left + right
    if channel_before or channel_after:
        ndim = max(3, x.meta.ndim)
    elif x.meta.is_1d and (top or bottom):
        ndim = 2
    else:
        ndim = x.meta.ndim
    return _raise_if_empty_grows(
        "pad",
        x,
        x.meta.with_size(
            height=dest_h,
            width=dest_w,
            channels=x.meta.channels + channel_before + channel_after,
            frames=x.meta.frames + frame_before + frame_after,
            ndim=ndim,
            origin=(0, 0),
            canvas=(0, 0, dest_w, dest_h),
            oob_valid=True,
        ),
    )


def _out_meta_tile(x: Any, attrs: Dict[str, Any]) -> Any:
    """Geometry policy ``tile``: each axis grows by its repeat counts, the
    rows and the columns by ``row_repeats`` and ``col_repeats`` too.

    The first copy keeps the source origin. Canvas grows to the right
    and down from that origin.
    """
    row_reps = int(attrs["row_reps"])
    col_reps = int(attrs["col_reps"])
    channel_reps = int(attrs["channel_reps"])
    if min(row_reps, col_reps, channel_reps) < 1:
        raise ValueError(
            "tile: row_reps/col_reps/channel_reps "
            f"{[row_reps, col_reps, channel_reps]} must be >= 1"
        )
    frame_reps = int(attrs.get("frame_reps", 1))
    if frame_reps < 1:
        raise ValueError(f"tile: frame_reps {frame_reps} must be >= 1")
    row_repeats = int(attrs.get("row_repeats", 1))
    col_repeats = int(attrs.get("col_repeats", 1))
    if min(row_repeats, col_repeats) < 1:
        raise ValueError(
            f"tile: row_repeats/col_repeats {[row_repeats, col_repeats]} must be >= 1"
        )
    dest_h = x.meta.height * row_repeats * row_reps
    dest_w = x.meta.width * col_repeats * col_reps
    origin_row, origin_col = x.meta.origin
    return x.meta.with_size(
        height=dest_h,
        width=dest_w,
        channels=x.meta.channels * channel_reps,
        frames=x.meta.frames * frame_reps,
        ndim=2 if x.meta.is_1d and row_reps > 1 else x.meta.ndim,
        canvas=(origin_col, origin_row, dest_w, dest_h),
    )


def _out_meta_take(x: Any, attrs: Dict[str, Any]) -> Any:
    """Geometry policy ``take``: the rows and columns are the lengths of
    ``row_indices`` and ``col_indices``, each axis unchanged without its
    list. The result is its own canvas at origin ``(0, 0)``, as a view
    with a step.
    """
    sizes = {"row_indices": x.meta.height, "col_indices": x.meta.width}
    dest = {}
    for key, size in sizes.items():
        indices = attrs.get(key)
        if indices is None:
            dest[key] = size
            continue
        if len(indices) == 0:
            raise ValueError(f"take: {key} is empty")
        if any(not 0 <= int(index) < size for index in indices):
            raise IndexError(f"take: {key} has an index out of bounds for size {size}")
        dest[key] = len(indices)
    dest_h, dest_w = dest["row_indices"], dest["col_indices"]
    return x.meta.with_size(
        height=dest_h,
        width=dest_w,
        origin=(0, 0),
        canvas=(0, 0, dest_w, dest_h),
    )


def _out_meta_resize(x: Any, attrs: Dict[str, Any]) -> Any:
    """Geometry policy ``resize``: the rows and columns are ``out_rows`` and
    ``out_cols``. The result is its own canvas at origin ``(0, 0)``."""
    out_rows = int(attrs["out_rows"])
    out_cols = int(attrs["out_cols"])
    if min(out_rows, out_cols) < 1:
        raise ValueError(
            f"resize: the output size {(out_rows, out_cols)} must be at least 1 "
            "on each axis"
        )
    result = x.meta.with_size(
        height=out_rows,
        width=out_cols,
        origin=(0, 0),
        canvas=(0, 0, out_cols, out_rows),
    )
    _raise_if_empty_grows("resize", x, result)
    if (attrs.get("scale_rows") is None) != (attrs.get("scale_cols") is None):
        raise ValueError("resize: set both scale_rows and scale_cols, or neither")
    return result


# TIFF orientation code → (swap H and W, flip x, flip y) of the map from
# dest to source.
_ORIENTATION = {
    1: (False, False, False),
    2: (False, True, False),
    3: (False, True, True),
    4: (False, False, True),
    5: (True, False, False),
    6: (True, False, True),
    7: (True, True, True),
    8: (True, True, False),
}


def _orient_rect(
    code: int, rect: Tuple[int, int, int, int], src_w: int, src_h: int
) -> Tuple[int, int, int, int]:
    """Map ``rect`` in source coordinates to dest coordinates."""
    swap, flip_x, flip_y = _ORIENTATION[code]
    x0, y0, w, h = rect
    if flip_x:
        x0 = src_w - x0 - w
    if flip_y:
        y0 = src_h - y0 - h
    return (y0, x0, h, w) if swap else (x0, y0, w, h)


def _out_meta_orientation(x: Any, attrs: Dict[str, Any]) -> Any:
    """Geometry policy ``orientation``: swap H×W for TIFF codes 5–8.

    Canvas is remapped in dest space, then stored back in the shared
    system (dest ``(0, 0)`` is ``origin``).
    """
    code = int(attrs["orientation"])
    if code not in _ORIENTATION:
        raise ValueError(f"orientation: invalid TIFF code {code} (expected 1–8)")
    swap = _ORIENTATION[code][0]
    height = x.meta.width if swap else x.meta.height
    width = x.meta.height if swap else x.meta.width
    origin_row, origin_col = x.meta.origin
    cx, cy, cw, ch = x.meta.canvas
    local = (cx - origin_col, cy - origin_row, cw, ch)
    mx, my, mw, mh = _orient_rect(code, local, x.meta.width, x.meta.height)
    return x.meta.with_size(
        height=height,
        width=width,
        ndim=2 if x.meta.is_1d and swap else x.meta.ndim,
        canvas=(mx + origin_col, my + origin_row, mw, mh),
    )


def _out_meta_transpose(x: Any, attrs: Dict[str, Any]) -> Any:
    """Geometry policy ``transpose``: axis ``i`` of the output is axis
    ``axes[i]`` of the 3-axis input, and the channel axis moves with it.

    Origin and canvas describe the rows and the columns. When the rows and
    the columns trade places, they are remapped as by ``orientation`` 5.
    """
    axes = tuple(int(axis) for axis in attrs["axes"])
    meta = x.meta
    if meta.ndim != 3 or sorted(axes) != [0, 1, 2]:
        raise ValueError(
            f"transpose: axes {list(axes)} is not a permutation of the axes of shape {x.shape}"
        )
    rows_axis, cols_axis = meta.spatial_axes
    canvas = meta.canvas
    if axes.index(rows_axis) > axes.index(cols_axis):
        origin_row, origin_col = meta.origin
        cx, cy, cw, ch = canvas
        canvas = (cy - origin_row + origin_col, cx - origin_col + origin_row, ch, cw)
    result = meta.copy(
        shape=tuple(meta.shape[axis] for axis in axes),
        channel_axis=axes.index(meta.channel_axis),
        canvas=canvas,
    )
    check_engine_layout(result)
    return result


def _out_meta_reshape(x: Any, attrs: Dict[str, Any]) -> Any:
    """Geometry policy ``reshape``: the same samples as ``shape``, as
    ``np.reshape``. A 3-axis result has its channels on the last axis.
    """
    shape = tuple(int(axis) for axis in attrs["shape"])
    return reshaped_meta(x.meta, shape)


def _out_meta_broadcast(x: Any, attrs: Dict[str, Any], *more: Any) -> Any:
    """Geometry policy ``broadcast``: NumPy's broadcast shape of every input.

    The inputs have one dtype and the same number of axes. The result is
    the meta of the first input that already has the broadcast shape, or a
    whole canvas with ``x``'s channel axis when none does.
    """
    inputs = (x, *more)
    if all(inp.shape == x.shape for inp in more):
        return x.meta
    shape = np.broadcast_shapes(*(inp.shape for inp in inputs))
    for inp in inputs:
        if inp.shape == shape:
            return inp.meta
    return _meta_from_shape(shape, x.dtype, x.meta.channel_axis)


def _convert_colormodel_channels(model: str) -> int:
    """The channel count of an image in ``model``."""
    if model == "GRAY":
        return 1
    return 3


def _kept_placement(meta: Any, x: Any) -> Any:
    """``meta`` with the origin, canvas, and ``oob_valid`` of ``x``."""
    return meta.copy(
        origin=x.meta.origin, canvas=x.meta.canvas, oob_valid=x.meta.oob_valid
    )


def _out_meta_convert_colormodel(x: Any, attrs: Dict[str, Any]) -> Any:
    """Geometry policy ``convert_colormodel``.

    A gray result drops the channel axis: an ``(H, W, 3)`` image becomes
    ``(H, W)``, and a stack ``(N, H, W, 3)`` becomes ``(N, H, W)`` with
    its frames on axis 0. A 3-channel result of gray writes three
    channels last, and of a 3-channel image keeps its layout. The rows,
    columns, origin, and canvas stay. A 3-channel result of a
    channels-first image raises ``NotImplementedError``.
    """
    src = attrs["src_model"]
    dst = attrs["dst_model"]
    if x.meta.is_1d:
        raise NotImplementedError(
            f"convert_colormodel of shape {x.shape} is not supported; "
            "pass an (H, W) image or one with a channel axis"
        )
    need = _convert_colormodel_channels(src)
    if x.meta.channels != need:
        noun = "channel" if need == 1 else "channels"
        raise NotImplementedError(
            f"convert_colormodel from {src} reads {need} {noun}, got {x.meta.channels}"
        )
    if dst == "GRAY":
        if x.meta.ndim == 4:
            meta = _meta_from_shape(
                (x.meta.frames, x.meta.height, x.meta.width), x.dtype, 0
            )
            return _kept_placement(meta, x)
        return x.meta.with_size(channels=1, ndim=2)
    if need == 1 and (
        x.meta.ndim == 2 or (x.meta.ndim == 3 and x.meta.channel_axis == 0)
    ):
        meta = _meta_from_shape((x.meta.height, x.meta.width, 3), x.dtype, -1)
        return _kept_placement(meta, x)
    if x.meta.ndim == 3 and x.meta.channel_axis == 0:
        raise NotImplementedError(
            f"convert_colormodel from {src} to {dst} of shape {x.shape} with "
            "channel_axis 0 is not supported; move the channels last with "
            "mu.moveaxis(x, 0, -1), and back with mu.moveaxis(y, -1, 0)"
        )
    return x.meta.with_size(channels=3)


_GEOMETRY = {
    "view": _out_meta_view,
    "pad": _out_meta_pad,
    "tile": _out_meta_tile,
    "take": _out_meta_take,
    "resize": _out_meta_resize,
    "orientation": _out_meta_orientation,
    "transpose": _out_meta_transpose,
    "reshape": _out_meta_reshape,
    "broadcast": _out_meta_broadcast,
    "convert_colormodel": _out_meta_convert_colormodel,
}


def infer_out_meta(
    spec: CatalogOp, x: Any, attrs: Optional[Mapping[str, Any]], *more: Any
) -> Any:
    """The result meta of ``spec`` on ``x`` and ``more``.

    A geometry policy builds the whole meta, and the dtype rule replaces
    its dtype when they differ. Without a geometry, the result keeps
    ``x``'s shape and takes the channel and dtype rules.
    """
    if spec.geometry is not None:
        policy = _GEOMETRY.get(spec.geometry)
        if policy is None:
            raise NotImplementedError(
                f"op {spec.meta.name!r}: geometry {spec.geometry!r} is not supported"
            )
        meta = (
            policy(x, attrs, *more)
            if spec.geometry == "broadcast"
            else policy(x, attrs)
        )
        dtype = out_dtype(spec, x, attrs, *more)
        return meta if meta.dtype == dtype else meta.copy(dtype=dtype)
    return x.meta.with_size(
        channels=out_channels(spec, x, attrs),
        dtype=out_dtype(spec, x, attrs, *more),
    )


def _orientation_flip(spec: CatalogOp, x: Any, attrs: Dict[str, Any]) -> Any:
    """TIFF orientation 2, 3 or 4 of ``x``, as a view with negative steps.

    These codes keep each row a row, so a view runs them as a span op;
    ``orientation`` is a tile op for the sake of codes 5–8, and is about
    three times slower on the same flip. The view moves the origin to its
    first sample, so the result is given the meta ``orientation`` gives,
    which keeps the input's origin. The canvas relative to the origin is the
    same in both.
    """
    from .._array import Array, _with_meta
    from .._ops.axes import flip

    x = Array(x)
    _, flip_cols, flip_rows = _ORIENTATION[int(attrs["orientation"])]
    if x.meta.is_1d:
        axes: Tuple[int, ...] = (0,) if flip_cols else ()
    else:
        rows_axis, cols_axis = x.meta.spatial_axes
        axes = ((rows_axis,) if flip_rows else ()) + ((cols_axis,) if flip_cols else ())
    if not axes:
        return x
    return _with_meta(flip(x, axes), infer_out_meta(spec, x, attrs))


def check_engine_layout(meta: Any) -> None:
    """Raise when the engine cannot read an array of ``meta``.

    The engine reads the channels of a 3-axis array last, ``(H, W, C)``, or
    first, ``(C, H, W)``, never on axis 1. A 4-axis stack is ``(N, H, W, C)``.
    An empty array is never sent to the engine, so it may have any layout.
    """
    ndim = len(meta.shape)
    if ndim < 3:
        return
    axis = meta.channel_axis
    if (axis != 1 if ndim == 3 else axis == 3) or meta.size == 0:
        return
    if ndim == 3:
        raise NotImplementedError(
            f"shape {meta.shape} with channel_axis 1 is not supported; put the "
            "channels last, (H, W, C), or first, (C, H, W), with mu.moveaxis"
        )
    raise NotImplementedError(
        f"shape {meta.shape} with channel_axis {axis} is not supported; "
        "a 4-axis stack is (N, H, W, C)"
    )


def _check_input(
    op_meta: OpMeta, in_channels: Optional[int], x: Any, index: int = 0
) -> None:
    """Raise when ``x`` is not input ``index`` of the op ``op_meta``.

    An ``rgb_`` op mixes the channels of each pixel, so it needs them on the
    last axis. A ``cfa_`` op reads a mono mosaic, ``(H, W)`` or ``(H, W, 1)``.
    ``in_channels`` is the channel count the op needs, or ``None`` for any.
    """
    name = op_meta.name
    check_engine_layout(x.meta)
    channel_axis = x.meta.channel_axis
    if op_meta.requires_2d and x.meta.is_1d:
        raise ValueError(f"op {name!r} requires a 2D input, got shape {x.shape}")
    if op_meta.is_rgb and channel_axis not in (None, x.meta.ndim - 1):
        raise ValueError(
            f"op {name!r} needs the channels on the last axis, as (H, W, 3); got "
            f"shape {x.shape} with channel_axis {channel_axis}. Move them with "
            f"mu.moveaxis(x, {channel_axis}, -1)"
        )
    if op_meta.is_cfa and x.meta.ndim == 4:
        raise NotImplementedError(
            f"op {name!r} on a 4-axis stack {x.shape} is not supported; run it on "
            "each frame"
        )
    if op_meta.is_cfa and channel_axis not in (None, 2):
        raise ValueError(
            f"op {name!r} needs a mono (H, W) or (H, W, 1) array; got shape {x.shape} "
            f"with channel_axis {channel_axis}"
        )
    if in_channels is not None and x.meta.channels != in_channels:
        raise ValueError(
            f"op {name!r} input[{index}]: expected {in_channels} channel(s), "
            f"got {x.meta.channels}"
        )


_SCALAR_FLOAT = {"f32": np.float32, "f64": np.float64}
_ARRAY_DTYPE = {
    "f32_array": np.float32,
    "f64_array": np.float64,
    "i32_array": np.int32,
}


def _coerce_attr(spec: Dict[str, Any], value: Any) -> Any:
    """Coerce a Python attr value to the catalog wire form."""
    key = spec["key"]
    typ = spec["type"]
    count = spec.get("count", 1)
    if typ in _SCALAR_FLOAT:
        if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
            raise TypeError(f"attr {key!r} must be a float")
        return _SCALAR_FLOAT[typ](value)
    if typ == "i32":
        if isinstance(value, bool):
            raise TypeError(f"attr {key!r} must be an int")
        try:
            return operator.index(value)
        except TypeError as e:
            raise TypeError(f"attr {key!r} must be an int") from e
    if typ == "bool":
        if not isinstance(value, (bool, np.bool_, int)):
            raise TypeError(f"attr {key!r} must be a bool")
        return int(bool(value))
    if typ == "string":
        if not isinstance(value, str):
            raise TypeError(f"attr {key!r} must be a str")
        allowed = spec.get("values")
        if allowed is not None and value not in allowed:
            raise ValueError(
                f"attr {key!r} must be one of {list(allowed)}, got {value!r}"
            )
        return value
    if typ in _ARRAY_DTYPE:
        arr = np.ascontiguousarray(value, dtype=_ARRAY_DTYPE[typ]).reshape(-1)
        if count and arr.size != count:
            raise ValueError(f"{key} must have {count} elements, got {arr.size}")
        if arr.size < 1:
            raise ValueError(f"{key} must be non-empty")
        return arr
    raise ValueError(f"attr {key!r}: unsupported catalog type {typ!r}")


def _validate_attrs(
    name: str, specs: Tuple[Dict[str, Any], ...], attrs: Dict[str, Any]
) -> Dict[str, Any]:
    """Validate/coerce attrs against the op's attr specs; reject unknown keys."""
    by_key = {s["key"]: s for s in specs}
    unknown = set(attrs) - set(by_key)
    if unknown:
        raise ValueError(f"op {name!r}: unknown attrs {sorted(unknown)}")
    required = {k for k, s in by_key.items() if not s.get("optional")}
    missing = required - set(attrs)
    if missing:
        raise ValueError(f"op {name!r}: missing attrs {sorted(missing)}")
    out: Dict[str, Any] = {}
    for k, v in attrs.items():
        if v is None and by_key[k].get("optional"):
            continue
        out[k] = _coerce_attr(by_key[k], v)
    return out


def _check_input_count(spec: CatalogOp, count: int) -> None:
    """Raise when ``spec`` does not take ``count`` inputs."""
    expected = spec.n_inputs
    if spec.variable_input:
        if count < expected:
            raise ValueError(
                f"op {spec.meta.name!r}: expected at least {expected} "
                f"input(s), got {count}"
            )
    elif count != expected:
        raise ValueError(
            f"op {spec.meta.name!r}: expected {expected} input(s), got {count}"
        )


def _engine_reads(meta: Any) -> bool:
    """True when the engine reads an array of ``meta`` from its shape alone.

    A rank below 3 has no channel axis. A 3-axis array is channels-last or
    channels-first. A 4-axis stack is ``(N, H, W, C)``. An empty array is
    not decided here: ``check_engine_layout`` allows one of any layout.
    """
    ndim = len(meta.shape)
    if ndim < 3:
        return True
    axis = meta.channel_axis
    if ndim == 3:
        return axis != 1
    return axis == 3


def _same_shape_result(
    spec: CatalogOp, x: Any, inputs: Tuple[Any, ...], attrs: Mapping[str, Any]
) -> bool:
    """True when this op's result meta is ``x.meta``.

    A broadcast op called with no attrs, all of which are optional, writes
    that meta when every input has ``x``'s shape and dtype, the op's
    result dtype is that dtype, and the engine reads every input.
    """
    if (
        attrs
        or not all(item.get("optional") for item in spec.attr_specs)
        or spec.geometry != "broadcast"
    ):
        return False
    shape = x.shape
    dtype = x.dtype
    for inp in inputs:
        if inp.shape != shape or inp.dtype is not dtype or not _engine_reads(inp.meta):
            return False
    if spec.dtype.rsplit("|", 1)[-1] in ("same", "promoted"):
        return True
    return out_dtype(spec, x, None, *inputs[1:]) is dtype


def _channels_at(spec: CatalogOp, index: int) -> Optional[int]:
    """The channel count of input ``index``.

    A variable op's last entry is the count of every input from there on.
    """
    counts = spec.in_channels
    if index < len(counts):
        return counts[index]
    return counts[-1]


def _checks_its_inputs(spec: CatalogOp) -> bool:
    """True when the op restricts an input beyond the layout the engine reads.

    An ``rgb_`` or ``cfa_`` op, an op that requires a 2D input, or an op
    with a fixed channel count. ``add`` has none of these.
    """
    meta = spec.meta
    if meta.requires_2d or meta.is_rgb or meta.is_cfa:
        return True
    return any(count is not None for count in spec.in_channels)


_HUE_SAT_DTYPES = (np.dtype(np.uint16), np.dtype(np.float16), np.dtype(np.float32))


def _check_hue_sat_models(
    name: str, x: Any, attrs: Optional[Mapping[str, Any]], result: np.dtype
) -> None:
    """Raise for an HSV side the core engine does not convert.

    The engine converts an HSV image's dtype only between float16 and
    float32: a uint16 hue is in 65536ths of a turn, a uint8 one in half
    degrees, and a float one in degrees. So it reads and writes HSV in
    uint16, float16 or float32, and runs an HSV input of one of them to
    an HSV output of another only between the floats.
    """
    attrs = attrs or {}
    src_hsv = attrs.get("src_model") == "HSV"
    dst_hsv = attrs.get("dst_model") == "HSV"
    source = np.dtype(x.dtype)
    for side, hsv, dtype in (("reads", src_hsv, source), ("writes", dst_hsv, result)):
        if hsv and dtype not in _HUE_SAT_DTYPES:
            raise NotImplementedError(
                f"{name} {side} HSV of uint16, float16 or float32, not {dtype}; "
                "map RGB instead, converting with mu.convert_colormodel before "
                "or after the map"
            )
    if (
        src_hsv
        and dst_hsv
        and source != result
        and not (source.kind == "f" and result.kind == "f")
    ):
        raise NotImplementedError(
            f"{name} from an HSV image of {source} to an HSV result of {result} is "
            f"not supported; leave dtype {source}, or write RGB "
            "(dst_model='RGB') and convert that with mu.convert_colormodel"
        )


_ENGINE_CHECKS = {
    "rgb_apply_hue_sat_map": _check_hue_sat_models,
    "rgb_apply_hue_sat_val_map": _check_hue_sat_models,
}


def emit(spec: CatalogOp, x: Any, /, *more: Any, **attrs: Any) -> Any:
    """Ask ``spec`` for its result meta and build a lazy node.

    ``x`` is input 0 and ``more`` are the inputs after it. An op with no
    inputs takes only ``x``, as the meta of its output.

    A source input is checked against the layout the engine reads. A node
    whose shape is already that layout keeps the check from when it was
    built. A node with its channels on axis 1 is checked here.

    An ``rgb_`` or ``cfa_`` op, an op that requires a 2D input, and an op
    with a fixed channel count check those too, and an op in
    ``_ENGINE_CHECKS`` the limits of its attrs on the core engine. A result with a zero axis
    is an empty array, with no node. An op with no attributes stores
    ``None``.

    A broadcast op whose inputs share ``x``'s shape and dtype, and whose
    result dtype is that dtype, keeps ``x.meta``. The new object is the node.
    """
    from .._array import Array, _empty_array

    name = spec.meta.name
    if spec.n_inputs == 0:
        if more:
            raise ValueError(f"op {name!r}: takes no inputs, got {1 + len(more)}")
        if spec.meta.requires_2d and x.meta.is_1d:
            raise ValueError(f"op {name!r} writes a 2D array, got shape {x.shape}")
        inputs: Tuple[Any, ...] = ()
    else:
        inputs = (x, *more)
        _check_input_count(spec, len(inputs))
        if _same_shape_result(spec, x, inputs, attrs):
            if 0 in x.shape:
                return _empty_array(x.meta)
            return Array(
                _meta=x.meta,
                _node=OpNode(spec.meta.op, inputs, None, x.meta),
            )
        if _checks_its_inputs(spec):
            for index, inp in enumerate(inputs):
                _check_input(spec.meta, _channels_at(spec, index), inp, index)
        else:
            for inp in inputs:
                if inp._node is None or not _engine_reads(inp.meta):
                    check_engine_layout(inp.meta)
    if attrs or spec.attr_specs:
        coerced: Optional[Mapping[str, Any]] = MappingProxyType(
            _validate_attrs(name, spec.attr_specs, attrs)
        )
    else:
        coerced = None
    out_meta = infer_out_meta(spec, x, coerced, *more)
    engine_check = _ENGINE_CHECKS.get(name)
    if engine_check is not None:
        engine_check(name, x, coerced, np.dtype(out_meta.dtype))
    if 0 in out_meta.shape:
        return _empty_array(out_meta)
    wire = resolve_wire(spec, inputs, coerced)
    return Array(
        _meta=out_meta,
        _node=OpNode(spec.meta.op, inputs, coerced, out_meta, wire),
    )


def _from_shape(
    spec: CatalogOp, shape: Any, /, *more: Any, dtype: Any = None, **attrs: Any
) -> Any:
    """An op with no inputs, called as ``np.zeros`` is: with the shape of
    its output and a ``dtype``, float32 when not set. Where the catalog
    fixes the output's channel count or dtype, ``shape`` and ``dtype``
    must already have them."""
    from .._array import Array

    name = spec.meta.name
    if isinstance(shape, Array):
        raise TypeError(
            f"op {name!r} takes the shape of its output, such as x.shape, not an array"
        )
    if more:
        raise ValueError(f"op {name!r}: takes no inputs, got {1 + len(more)}")
    requested = np.dtype(np.float32) if dtype is None else supported_dtype(dtype)
    x = Array(_meta=_meta_from_shape(_as_shape(shape), requested))
    if spec.meta.requires_2d and x.meta.is_1d:
        raise ValueError(f"op {name!r} writes a 2D array, got shape {x.shape}")
    coerced = _validate_attrs(name, spec.attr_specs, attrs)
    result = infer_out_meta(spec, x, coerced)
    if result.shape != x.shape:
        channels = result.channels
        example = "(height, width)" if channels == 1 else f"(height, width, {channels})"
        raise ValueError(
            f"op {name!r} writes {channels} channel(s); got shape {x.shape}. "
            f"Pass a shape such as {example}"
        )
    if dtype is not None and result.dtype != requested:
        raise ValueError(f"op {name!r} writes {result.dtype}; got dtype {requested}")
    return emit(spec, Array(_meta=x.meta.copy(dtype=result.dtype)), **attrs)


def call_op(spec: CatalogOp, x: Any, /, *more: Any, **attrs: Any) -> Any:
    """Run ``spec`` the way a catalog callable does.

    An op with no inputs takes a shape. TIFF orientation 1 returns ``x``.
    Codes 2, 3 and 4 are a view with negative steps.
    """
    if spec.n_inputs == 0:
        return _from_shape(spec, x, *more, **attrs)
    if spec.meta.op is Op.orientation:
        code = int(attrs.get("orientation", 0))
        # TIFF orientation 1 is identity; skip the node.
        if code == 1:
            return x
        if code in (2, 3, 4) and not more:
            return _orientation_flip(spec, x, attrs)
    return emit(spec, x, *more, **attrs)
