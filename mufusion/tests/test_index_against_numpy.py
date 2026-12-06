"""Indexing with generated keys against NumPy.

Every key either gives NumPy's result or raises ``NotImplementedError``,
and a key whose result is empty and has at most 4 axes gives it. When NumPy raises, ``mu``
raises the same exception type. Assigning to each key raises
``NotImplementedError``, since an Array is never written, or NumPy's
exception where NumPy rejects the key or the value. Keys are drawn
from a fixed seed: slices with steps, ints, negative and out-of-range
indices, lists, int arrays, boolean masks, ``None``, ``...`` and
``np.ix_`` meshes, on every layout ``mu`` holds. A key of an int for every
axis gives a zero-dimensional array where NumPy gives a scalar of the same
dtype and value, and a zero-dimensional source takes the keys NumPy
accepts for one, ``()``, ``...``, ``None`` and a bool, and raises NumPy's
error for the rest.
"""

from __future__ import annotations

import numpy as np
import pytest

import mufusion as mu
from mufusion._array import Array

LAYOUTS = {
    "hw": ((5, 6), None),
    "hwc": ((4, 5, 3), 2),
    "chw": ((3, 4, 5), 0),
    "stack": ((2, 4, 5, 3), 3),
    "1d": ((7,), None),
    "hw_no_rows": ((0, 6), None),
    "hwc_no_channels": ((4, 5, 0), 2),
    "chw_no_columns": ((3, 4, 0), 0),
    "stack_no_frames": ((0, 4, 5, 3), 3),
    "1d_empty": ((0,), None),
    "0d": ((), None),
}
CASES_PER_LAYOUT = 400


def _index(lib, x, key):
    """``x[key]``."""
    return x[key]


def _slice(rng, size):
    def bound():
        return None if rng.random() < 0.3 else int(rng.integers(-size - 1, size + 2))

    step = [None, 1, 2, 3, -1, -2][rng.integers(6)]
    return slice(bound(), bound(), step)


def _index_list(rng, size):
    if size == 0 or rng.random() < 0.05:
        return [] if rng.random() < 0.5 else np.zeros(0, np.intp)
    count = int(rng.integers(1, 5))
    low = -size - (1 if rng.random() < 0.1 else 0)
    high = size + (1 if rng.random() < 0.1 else 0)
    values = rng.integers(low, high, count)
    return values.tolist() if rng.random() < 0.5 else values


def _mask(rng, size):
    length = size + (int(rng.integers(-1, 2)) if rng.random() < 0.1 else 0)
    return rng.random(max(length, 0)) < 0.6


def _item(rng, size):
    kind = rng.integers(10)
    if kind < 4:
        return _slice(rng, size)
    if kind < 6:
        low = -size - (rng.random() < 0.1)
        high = size + (rng.random() < 0.1)
        return int(rng.integers(low, high)) if low < high else 0
    if kind < 8:
        return _index_list(rng, size)
    if kind < 9:
        return _mask(rng, size)
    return slice(None)


# Items a key of a zero-dimensional array may end with: NumPy takes a
# bool, which gives one axis, and raises IndexError for an index.
_ZERO_DIM_ITEMS = (True, False, np.True_, 0, -1, [0], [True], np.zeros(0, np.intp))


def _key(rng, shape):
    """One key for an array of ``shape``."""
    ndim = len(shape)
    if ndim and rng.random() < 0.1:
        # An int for every axis, which selects one sample.
        items = [int(rng.integers(-size, size)) if size else 0 for size in shape]
        if rng.random() < 0.3:
            items.insert(int(rng.integers(0, ndim + 1)), None)
        return tuple(items)
    items = [_item(rng, size) for size in shape]
    if not ndim and rng.random() < 0.4:
        items.append(_ZERO_DIM_ITEMS[rng.integers(len(_ZERO_DIM_ITEMS))])
    if ndim >= 2 and rng.random() < 0.2:
        count = int(rng.integers(2, ndim + 1))
        first = int(rng.integers(0, ndim - count + 1))
        lists = [np.asarray(_index_list(rng, shape[first + k])) for k in range(count)]
        items[first : first + count] = np.ix_(*lists)
    if rng.random() < 0.3:
        items = items[: int(rng.integers(0, ndim + 1))]
    if items and rng.random() < 0.2:
        start = int(rng.integers(0, len(items)))
        stop = int(rng.integers(start, len(items) + 1))
        items[start:stop] = [Ellipsis]
    if rng.random() < 0.15:
        items.insert(int(rng.integers(0, len(items) + 1)), None)
    return tuple(items)


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_index_matches_numpy_or_raises_not_implemented(layout):
    shape, channel_axis = LAYOUTS[layout]
    rng = np.random.default_rng(sorted(LAYOUTS).index(layout))
    x = rng.random(shape).astype(np.float32)
    source = Array(x) if channel_axis is None else Array(x, channel_axis=channel_axis)
    mismatches = []
    for _ in range(CASES_PER_LAYOUT):
        key = _key(rng, shape)
        try:
            expect = _index(np, x, key)
        except Exception as numpy_error:
            try:
                _index(mu, source, key)
            except type(numpy_error):
                continue
            except Exception as error:
                mismatches.append(
                    f"{key!r}: NumPy raises {numpy_error!r}, mu {error!r}"
                )
                continue
            mismatches.append(f"{key!r}: NumPy raises {numpy_error!r}, mu does not")
            continue
        try:
            got = np.asarray(_index(mu, source, key))
        except NotImplementedError as error:
            if expect.size == 0 and expect.ndim <= 4:
                mismatches.append(
                    f"{key!r}: NumPy gives empty {expect.shape}, mu {error!r}"
                )
            continue
        except Exception as error:
            mismatches.append(
                f"{key!r}: NumPy gives shape {expect.shape}, mu raises {error!r}"
            )
            continue
        if got.shape != expect.shape or not np.array_equal(got, expect):
            mismatches.append(
                f"{key!r}: NumPy gives shape {expect.shape}, mu {got.shape}"
            )
    assert not mismatches, f"{len(mismatches)} keys differ:\n" + "\n".join(
        mismatches[:40]
    )


def _assign(lib, x, key, value):
    """``x[key] = value``."""
    x[key] = value


# The values assigned: a number, a list that broadcasts to some selections
# and not others, text that does not convert to float32, and an mu.Array,
# whose NumPy counterpart is the same values as an ndarray.
_VALUES = {
    "float": 0.5,
    "three floats": [0.25, 0.5, 0.75],
    "text": "a",
    "three-sample mu.Array": np.array([0.25, 0.5, 0.75], np.float32),
}


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_assignment_raises_numpy_s_error_or_not_implemented(layout):
    shape, channel_axis = LAYOUTS[layout]
    rng = np.random.default_rng(100 + sorted(LAYOUTS).index(layout))
    x = rng.random(shape).astype(np.float32)
    source = Array(x) if channel_axis is None else Array(x, channel_axis=channel_axis)
    names = sorted(_VALUES)
    mismatches = []
    for _ in range(CASES_PER_LAYOUT):
        key = _key(rng, shape)
        name = names[int(rng.integers(len(names)))]
        value = _VALUES[name]
        mu_value = mu.Array(value) if name.endswith("mu.Array") else value
        try:
            _assign(np, x.copy(), key, value)
            expected = NotImplementedError
        except Exception as numpy_error:
            expected = type(numpy_error)
        try:
            _assign(mu, source, key, mu_value)
        except expected:
            continue
        except Exception as error:
            mismatches.append(
                f"{key!r} = {name}: expected {expected.__name__}, mu {error!r}"
            )
            continue
        mismatches.append(f"{key!r} = {name}: mu assigns")
    assert not mismatches, f"{len(mismatches)} keys differ:\n" + "\n".join(
        mismatches[:40]
    )
