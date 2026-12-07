"""A caller's ndarray that an Array reads is read-only while an Array can
read it, so a write raises rather than change a result, and writable
again once none can. A constant of at most 64 bytes, at the dtype the node
reads it, is copied instead, and stays writable as NumPy leaves it."""

from __future__ import annotations

import numpy as np
import pytest

import mufusion as mu

_SHAPE = (8, 10, 3)


def _image(dtype) -> mu.Array:
    return mu.Array(np.ones(_SHAPE, dtype=dtype))


def _misaligned() -> np.ndarray:
    """A writable float32 array that starts one byte into its buffer, which
    ``mu.Array`` copies."""
    raw = np.zeros(np.prod(_SHAPE) * 4 + 1, dtype=np.uint8)
    return raw[1:].view(np.float32).reshape(_SHAPE)


def _floats(dtype=np.float64) -> np.ndarray:
    return np.linspace(0.5, 2.0, np.prod(_SHAPE)).reshape(_SHAPE).astype(dtype)


def _integers(dtype) -> np.ndarray:
    return (np.arange(np.prod(_SHAPE)) % 7).reshape(_SHAPE).astype(dtype)


# Each case makes an ndarray of more than 64 bytes and builds an Array that
# reads it. The graph reads the ndarray itself in "mu.Array", "multiply",
# "less" and "add of an ndarray and a number", and in the other cases a new
# array made from it: a copy, a cast, the bounds a comparison answers the
# same for, or NumPy's bool of it. A view of a larger buffer is reshaped
# to one row, a view whose .base skips the caller's view.
_CASES = {
    "mu.Array": (lambda: np.ones(_SHAPE, np.float32), mu.Array),
    "mu.Array, copied": (_misaligned, mu.Array),
    "mu.Array, a 1-D view": (lambda: np.ones(40, np.float32)[2:30], mu.Array),
    "mu.Array, a zero-dimensional view": (
        lambda: np.ones(10, np.float32)[3, ...],
        mu.Array,
    ),
    "multiply": (
        lambda: _floats(np.float32),
        lambda constant: _image(np.float32) * constant,
    ),
    "multiply, cast": (_floats, lambda constant: _image(np.float32) * constant),
    "subtract, reversed and cast": (
        _floats,
        lambda constant: constant - _image(np.float32),
    ),
    "add with dtype=, cast": (
        lambda: _integers(np.uint8),
        lambda constant: mu.add(_image(np.uint8), constant, dtype=np.float32),
    ),
    "add of an ndarray and a number": (
        lambda: _floats(np.float32),
        lambda constant: mu.add(constant, 1.0),
    ),
    "clip, cast": (
        _floats,
        lambda constant: mu.clip(_image(np.float32), 0.0, constant),
    ),
    "less": (
        lambda: _floats(np.float32),
        lambda constant: _image(np.float32) < constant,
    ),
    "less, by bounds": (
        lambda: _integers(np.int64),
        lambda constant: _image(np.uint8) < constant,
    ),
    "power, cast": (
        _floats,
        lambda constant: mu.power(_image(np.float32), constant),
    ),
    "logical_and, made bool": (
        _floats,
        lambda constant: mu.logical_and(_image(np.float32), constant),
    ),
}


@pytest.mark.parametrize("name", list(_CASES))
def test_an_ndarray_is_read_only_while_an_array_reads_it(name):
    make_ndarray, build = _CASES[name]
    ndarray = make_ndarray()
    built = build(ndarray)
    with pytest.raises(ValueError, match="read-only"):
        ndarray[...] = 0
    del built
    ndarray[...] = 0


def _scaled(lib, image, gains):
    return image * gains


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_constant_of_64_bytes_is_copied_as_numpy_reads_it_at_the_call(dtype):
    """Sixteen gains are 64 bytes as the float32 the node reads, whatever
    the caller's dtype. A write after the call changes neither result."""
    image = np.ones((4, 16), np.float32)
    gains = np.arange(1, 17, dtype=dtype)
    got = _scaled(mu, mu.Array(image), gains)
    expected = _scaled(np, image, gains)
    gains[...] = 0
    np.testing.assert_array_equal(got.realize(), expected)


def test_a_constant_of_68_bytes_is_read_only():
    image = np.ones((4, 17), np.float32)
    gains = np.arange(1, 18, dtype=np.float32)
    got = _scaled(mu, mu.Array(image), gains)
    with pytest.raises(ValueError, match="read-only"):
        gains[...] = 0
    del got
    gains[...] = 0


def test_an_array_computed_from_the_source_keeps_the_lock():
    buffer = np.ones(_SHAPE, np.float32)
    source = mu.Array(buffer)
    scaled = source * 2
    del source
    with pytest.raises(ValueError, match="read-only"):
        buffer[...] = 0
    del scaled
    buffer[...] = 0


def test_two_arrays_of_one_buffer_release_it_when_both_are_gone():
    buffer = np.ones(_SHAPE, np.float32)
    first, second = mu.Array(buffer), mu.Array(buffer)
    del first
    with pytest.raises(ValueError, match="read-only"):
        buffer[...] = 0
    del second
    buffer[...] = 0


def test_views_of_one_buffer_are_writable_once_every_array_is_gone():
    """A view whose Array is gone stays read-only while another Array holds
    their base, since NumPy makes a view writable only with its base."""
    base = np.ones(10, np.float32)
    left, right = base[0:4], base[2:8]
    left_array, right_array = mu.Array(left), mu.Array(right)
    del left_array
    with pytest.raises(ValueError, match="read-only"):
        left[...] = 0
    del right_array
    left[...] = 0
    right[...] = 0
    base[...] = 0


def test_an_ndarray_read_only_before_stays_read_only():
    buffer = np.ones(_SHAPE, np.float32)
    buffer.flags.writeable = False
    array = mu.Array(buffer)
    del array
    assert not buffer.flags.writeable


def test_a_call_that_raises_leaves_the_constant_writable():
    """NumPy refuses shapes that do not broadcast, and the Array made for
    the constant is gone with the call."""
    constant = np.ones((7, 9, 3), np.float32)
    with pytest.raises(ValueError):
        _image(np.float32) * constant
    constant[...] = 0
