#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 mu-files

"""The DNG HueSatMap in float32 array code that runs on NumPy or mufusion.

A DNG camera profile's HueSatMap (the ProfileHueSatMapDims and
ProfileHueSatMapData tags) and its LookTable (ProfileLookTableDims and
ProfileLookTableData) change each pixel's hue, saturation and value by
amounts read from a table. The table is indexed by hue and saturation, and
also by value when it has more than one value division. Each entry holds
a hue shift in degrees, a saturation scale and a value scale, and a pixel
between entries blends its corners: bilinearly in hue and saturation, or
trilinearly with value. This script computes the map as the DNG SDK's
reference code does, in float32:

1. RGB to HSV, with the hue in sixths of a turn, 0 to 6.
2. Each pixel's place in the table, and the blend of the entries around it.
3. The hue shifted, the saturation scaled and held at 1, and the value
   scaled and held in 0 to 1.
4. HSV back to RGB.

Every function takes the array library as its first argument, ``lib``:
``numpy``, or ``mufusion`` imported as ``mu``. The image and the table are
arrays of that library, made by the caller, and the functions call
nothing else, so the same code runs on either. It is written as NumPy
code, with no thought for what mufusion supports today.

``mu.rgb_apply_hue_sat_map`` and ``mu.rgb_apply_hue_sat_val_map`` are this
computation as one op, and the script checks its result against theirs.

Usage:
    python hue_sat_map.py                      # NumPy, a 90x30 HueSatMap
    python hue_sat_map.py --divs 36,8,16       # a 3D LookTable
    python hue_sat_map.py --lib mufusion       # the same code on mufusion
    python hue_sat_map.py --bench              # time it, and mufusion's op
"""

import argparse
import time

import numpy as np

import mufusion as mu

# The hue of each RGB channel, in sixths of a turn.
_CHANNEL_HUES = np.array([0, 2, 4], dtype=np.float32)


def rgb_to_hsv(lib, rgb):
    """H, S and V of each pixel of ``rgb``, with H in sixths of a turn.

    V is the largest channel, S is the gap between the largest and the
    smallest over V, and H places the pixel in the sector of its largest
    channel: red at 0, green at 2 and blue at 4, a tie going to red and
    then to green. A gray pixel has a hue and a saturation of 0. A NaN
    sample gives a NaN hue, saturation and value.
    """
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    v = lib.max(rgb, axis=-1)
    gap = v - lib.min(rgb, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = lib.where(
            r == v,
            (g - b) / gap,
            lib.where(g == v, 2 + (b - r) / gap, 4 + (r - g) / gap),
        )
        s = gap / v
    h = lib.where(gap == 0, 0, h % 6)
    s = lib.where(gap == 0, 0, s)
    return h, s, v


def _table_position(lib, x, scale, last):
    """The index of the table division at or below ``x * scale``, held in
    0 to ``last``, and the fraction of the way from it to the next one. A
    NaN reads division 0, with a NaN fraction."""
    scaled = x * np.float32(scale)
    with np.errstate(invalid="ignore"):
        index = scaled.astype(np.int32)
    index = lib.clip(index, 0, last)
    return index, scaled - index.astype(np.float32)


def _lerp(a, b, fraction):
    """``a`` and ``b`` blended, ``fraction`` of the way from ``a`` to ``b``."""
    return (1 - fraction) * a + fraction * b


def look_up(lib, table, h, s, v):
    """The hue shift in degrees, the saturation scale and the value scale
    that ``table`` gives each pixel.

    ``table`` has the shape (value divisions, hue divisions, saturation
    divisions, 3): the DNG table, value-major, with a value axis of 1 for a
    HueSatMap that has none. The hue divisions cover one turn, and the
    division after the last is the first; the saturation and value
    divisions run from 0 to 1, both ends included.
    """
    val_divs, hue_divs, sat_divs, _ = table.shape
    hue_scale = np.float32(hue_divs) * np.float32(1 / 6) if hue_divs > 1 else 0
    h_index, h_fraction = _table_position(lib, h, hue_scale, hue_divs - 1)
    s_index, s_fraction = _table_position(lib, s, sat_divs - 1, sat_divs - 2)
    h_next = (h_index + 1) % hue_divs
    h_fraction, s_fraction = h_fraction[..., None], s_fraction[..., None]

    if val_divs == 1:
        plane = table[0]
        s0 = _lerp(plane[h_index, s_index], plane[h_next, s_index], h_fraction)
        s1 = _lerp(plane[h_index, s_index + 1], plane[h_next, s_index + 1], h_fraction)
    else:
        v_index, v_fraction = _table_position(lib, v, val_divs - 1, val_divs - 2)
        v_fraction = v_fraction[..., None]

        def corner_pair(s_at):
            """The entries at saturation index ``s_at``, blended in hue and
            then in value."""
            v0 = _lerp(
                table[v_index, h_index, s_at], table[v_index, h_next, s_at], h_fraction
            )
            v1 = _lerp(
                table[v_index + 1, h_index, s_at],
                table[v_index + 1, h_next, s_at],
                h_fraction,
            )
            return _lerp(v0, v1, v_fraction)

        s0, s1 = corner_pair(s_index), corner_pair(s_index + 1)

    deltas = _lerp(s0, s1, s_fraction)
    return deltas[..., 0], deltas[..., 1], deltas[..., 2]


def apply_deltas(lib, h, s, v, hue_shift, sat_scale, val_scale):
    """H shifted by ``hue_shift`` degrees, S scaled and held at 1, and V
    scaled and held in 0 to 1."""
    h = (h + hue_shift * np.float32(6 / 360)) % 6
    s = lib.minimum(s * sat_scale, 1)
    v = lib.clip(v * val_scale, 0, 1)
    return h, s, v


def hsv_to_rgb(lib, h, s, v):
    """RGB from H in sixths of a turn, S and V.

    Each channel is V less V * S times the channel's weight, which is 0
    within a sixth of a turn of the channel's own hue, 1 from two sixths
    on, and a ramp between. This is the DNG SDK's six sectors of p, q and
    t, as one formula for the three channels.
    """
    apart = lib.abs(h[..., None] - _CHANNEL_HUES)
    distance = lib.minimum(apart, 6 - apart)
    weight = lib.clip(distance - 1, 0, 1)
    return v[..., None] - (v * s)[..., None] * weight


def hue_sat_map(lib, rgb, table):
    """``rgb``, a float32 image of shape (rows, columns, 3) in 0 to 1, with
    the HueSatMap ``table`` applied (look_up says its shape)."""
    h, s, v = rgb_to_hsv(lib, rgb)
    hue_shift, sat_scale, val_scale = look_up(lib, table, h, s, v)
    h, s, v = apply_deltas(lib, h, s, v, hue_shift, sat_scale, val_scale)
    return hsv_to_rgb(lib, h, s, v)


def make_table(hue_divs, sat_divs, val_divs):
    """A smooth table of the given divisions, shaped as look_up reads it.

    Gray reads the identity, and the shift and the scales grow with
    saturation and vary around the hue circle, as a camera profile's do.
    """
    hue = np.arange(hue_divs) * (2 * np.pi / hue_divs)
    sat = np.linspace(0, 1, sat_divs)
    val = np.linspace(0, 1, val_divs) if val_divs > 1 else np.zeros(1)
    val, hue, sat = np.meshgrid(val, hue, sat, indexing="ij")
    hue_shift = 8 * np.sin(hue) * sat
    sat_scale = 1 + 0.15 * np.cos(2 * hue) * sat
    val_scale = 1 + 0.1 * np.sin(hue + 1) * sat * (1 - 0.5 * val)
    return np.stack([hue_shift, sat_scale, val_scale], axis=-1).astype(np.float32)


def make_image(rows, columns, seed=0):
    """A float32 RGB image of uniform noise, which holds every hue."""
    return np.random.default_rng(seed).random((rows, columns, 3), dtype=np.float32)


def mu_op(rgb, table, precision):
    """mufusion's own op for ``table``, applied to the NumPy image ``rgb``."""
    val_divs, hue_divs, sat_divs, _ = table.shape
    attrs = dict(
        map_data=table.reshape(-1),
        hue_divs=hue_divs,
        sat_divs=sat_divs,
        precision=precision,
    )
    if val_divs == 1:
        return mu.rgb_apply_hue_sat_map(mu.Array(rgb), **attrs)
    return mu.rgb_apply_hue_sat_val_map(mu.Array(rgb), val_divs=val_divs, **attrs)


# The array library each --lib name runs on, and how it makes an array.
_LIBS = {"numpy": (np, np.asarray), "mufusion": (mu, mu.Array)}


def _run_model(lib_name, rgb, table):
    lib, make_array = _LIBS[lib_name]
    return np.asarray(hue_sat_map(lib, make_array(rgb), make_array(table)))


def _best_time(run, repeat):
    """The shortest of ``repeat`` runs of ``run``, in milliseconds, after
    one run to warm up."""
    run()
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    return min(times) * 1e3


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lib", choices=sorted(_LIBS), default="numpy")
    parser.add_argument(
        "--size", default="2000x3000", help="rows x columns (default 2000x3000)"
    )
    parser.add_argument(
        "--divs",
        default="90,30,1",
        help="hue, saturation and value divisions (default 90,30,1)",
    )
    parser.add_argument("--bench", action="store_true", help="time each run")
    parser.add_argument("--repeat", type=int, default=5, help="timed runs (default 5)")
    args = parser.parse_args()

    rows, columns = (int(n) for n in args.size.lower().split("x"))
    hue_divs, sat_divs, val_divs = (int(n) for n in args.divs.split(","))
    rgb = make_image(rows, columns)
    table = make_table(hue_divs, sat_divs, val_divs)

    result = _run_model(args.lib, rgb, table)
    reference = mu_op(rgb, table, "high").realize()
    print(
        f"{args.lib} model vs mu op at precision high: "
        f"largest difference {np.max(np.abs(result - reference)):.2e}"
    )

    if args.bench:
        runs = {
            f"{args.lib} model": lambda: _run_model(args.lib, rgb, table),
            "mu op, precision high": lambda: mu_op(rgb, table, "high").realize(),
            "mu op, precision default": lambda: mu_op(rgb, table, "default").realize(),
        }
        print(f"{rows}x{columns} float32, table {hue_divs}x{sat_divs}x{val_divs}")
        for name, run in runs.items():
            print(f"  {name:26} {_best_time(run, args.repeat):8.1f} ms")


if __name__ == "__main__":
    main()
